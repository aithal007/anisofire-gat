"""Reusable neural blocks for AnisoFire-GAT.

The graph layer is a GATv2-style anisotropic attention layer with an explicit,
physics-derived edge bias. The bias is not a free learned embedding: it is a
linear combination of interpretable edge terms (wind alignment, crosswind,
upslope alignment, barrier, ring-2 skip). A single learned scale controls how
strongly the physics prior acts, and can be ablated to zero.
"""

from __future__ import annotations

import math
from typing import Mapping, Sequence

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.utils import softmax


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int | None = None,
        *,
        dropout: float = 0.0,
        layers: int = 2,
        activate_last: bool = False,
    ):
        super().__init__()
        out_dim = int(out_dim if out_dim is not None else hidden_dim)
        mods: list[nn.Module] = []
        d = int(in_dim)
        for _ in range(max(1, layers - 1)):
            mods += [nn.Linear(d, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU()]
            if dropout > 0:
                mods.append(nn.Dropout(dropout))
            d = hidden_dim
        mods.append(nn.Linear(d, out_dim))
        if activate_last:
            mods.append(nn.GELU())
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FourierTimeEncoding(nn.Module):
    """Log-spaced Fourier features for a positive time delta in hours.

    Frequencies span roughly one cycle per ``max_period`` hours up to one cycle
    per hour. The encoding is deterministic and does not depend on the batch.
    """

    def __init__(self, dim: int = 16, max_period_hours: float = 240.0):
        super().__init__()
        self.dim = int(dim)
        half = max(1, self.dim // 2)
        freqs = torch.exp(
            -math.log(max(2.0, float(max_period_hours)))
            * torch.arange(half, dtype=torch.float32)
            / max(1, half - 1)
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, hours: torch.Tensor) -> torch.Tensor:
        t = torch.as_tensor(hours, dtype=self.freqs.dtype, device=self.freqs.device)
        if t.ndim == 0:
            t = t.expand(1)
        args = 2.0 * math.pi * t.reshape(-1, 1) * self.freqs.reshape(1, -1)
        enc = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if enc.size(-1) < self.dim:
            enc = F.pad(enc, (0, self.dim - enc.size(-1)))
        return enc[:, : self.dim]


class FiLM(nn.Module):
    """Feature-wise linear modulation conditioned on a per-node vector."""

    def __init__(self, cond_dim: int, hidden_dim: int):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.to_gb = nn.Linear(int(cond_dim), 2 * self.hidden_dim)
        nn.init.zeros_(self.to_gb.weight)
        with torch.no_grad():
            self.to_gb.bias.zero_()
            self.to_gb.bias[: self.hidden_dim] = 1.0

    def forward(self, h: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        gb = self.to_gb(cond)
        gamma, beta = gb[:, : self.hidden_dim], gb[:, self.hidden_dim :]
        return gamma * h + beta


class NodeEncoder(nn.Module):
    """Encode static terrain/fuel context, fuel identity, and dynamic history."""

    def __init__(
        self,
        static_dim: int,
        dynamic_dim: int,
        hidden_dim: int,
        *,
        fuel_vocab_size: int = 15,
        fuel_embedding_dim: int = 8,
        gru_layers: int = 1,
        dropout: float = 0.1,
        use_history: bool = True,
        history_valid_index: int = 17,
    ):
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.use_history = bool(use_history)
        self.history_valid_index = int(history_valid_index)

        self.static_mlp = MLP(
            static_dim, hidden_dim, hidden_dim, dropout=dropout, layers=2
        )
        self.fuel_embedding = nn.Embedding(int(fuel_vocab_size), int(fuel_embedding_dim))
        self.fuel_proj = nn.Linear(int(fuel_embedding_dim), hidden_dim)
        self.dynamic_proj = nn.Linear(int(dynamic_dim), hidden_dim)
        self.gru = nn.GRU(
            hidden_dim,
            hidden_dim,
            num_layers=max(1, int(gru_layers)),
            batch_first=True,
            dropout=float(dropout) if int(gru_layers) > 1 else 0.0,
        )
        self.fuse = nn.Linear(2 * hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x_static: torch.Tensor,
        fuel_id: torch.Tensor,
        x_dyn: torch.Tensor,
    ) -> torch.Tensor:
        if x_dyn.dim() == 2:
            x_dyn = x_dyn.unsqueeze(1)
        if fuel_id.dim() > 1:
            fuel_id = fuel_id.reshape(-1)
        fuel_id = fuel_id.clamp(0, self.fuel_embedding.num_embeddings - 1)

        static = self.static_mlp(x_static)
        static = static + self.fuel_proj(self.fuel_embedding(fuel_id))

        # history_valid is a 0/1 channel preserved by normalization. Padded
        # steps are zeroed so they do not masquerade as real observations.
        if x_dyn.size(-1) > self.history_valid_index:
            valid = x_dyn[:, :, self.history_valid_index : self.history_valid_index + 1]
        else:
            valid = torch.ones_like(x_dyn[:, :, :1])
        dyn = self.dynamic_proj(x_dyn) * valid

        if self.use_history and dyn.size(1) > 1:
            _, hn = self.gru(dyn)
            dyn_last = hn[-1]
        else:
            dyn_last = dyn[:, -1]

        h = self.fuse(torch.cat([static, dyn_last], dim=-1))
        return self.dropout(self.norm(h))


class PhysicsGATv2Layer(nn.Module):
    """Anisotropic GATv2 layer with a physics edge bias.

    For edge ``i -> j`` with source features ``x_i`` and destination ``x_j``:

    .. math::
        e_{ij} = a^T \\mathrm{LeakyReLU}(W_s x_i + W_t x_j + W_e e_{ij})
                 + s \\, b^T p_{ij}

    where ``p_ij`` is the five-term physics vector and ``s`` is a learned
    non-negative scale. Attention is softmax-normalized over incoming edges.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        heads: int = 4,
        *,
        edge_dim: int = 11,
        phys_dim: int = 5,
        physics_bias: Sequence[float] | Mapping[str, float] | None = None,
        dropout: float = 0.1,
        residual: bool = True,
        negative_slope: float = 0.2,
        learnable_bias: bool = False,
    ):
        super().__init__()
        if out_dim % heads != 0:
            raise ValueError(f"out_dim={out_dim} must be divisible by heads={heads}")
        self.out_dim = int(out_dim)
        self.heads = int(heads)
        self.head_dim = self.out_dim // self.heads
        self.edge_dim = int(edge_dim)
        self.phys_dim = int(phys_dim)
        self.negative_slope = float(negative_slope)

        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_val = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.att = nn.Parameter(torch.empty(1, self.heads, self.head_dim))
        nn.init.xavier_uniform_(self.att)

        bias = _physics_bias_vector(physics_bias, phys_dim)
        if learnable_bias:
            # Start from the hand-set physics prior and let training move it;
            # the learned values are saved in the checkpoint for inspection.
            self.physics_bias = nn.Parameter(bias)
        else:
            self.register_buffer("physics_bias", bias)
        self.physics_scale = nn.Parameter(torch.tensor(1.0))

        self.residual = bool(residual)
        self.res = (
            nn.Linear(in_dim, out_dim, bias=False)
            if self.residual and in_dim != out_dim
            else nn.Identity()
        )
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        edge_phys: torch.Tensor,
    ) -> torch.Tensor:
        n = x.size(0)
        if edge_index.numel() == 0:
            out = self.lin_src(x)
            return self.norm(out) if not self.residual else self.norm(out + self.res(x))

        src, dst = edge_index[0], edge_index[1]
        e = edge_index.size(1)
        x_src = self.lin_src(x)[src].view(e, self.heads, self.head_dim)
        x_dst = self.lin_dst(x)[dst].view(e, self.heads, self.head_dim)
        eattr = self.lin_edge(edge_attr).view(e, self.heads, self.head_dim)

        z = x_src + x_dst + eattr
        logits = (F.leaky_relu(z, self.negative_slope) * self.att).sum(dim=-1)
        if edge_phys.numel() > 0 and self.physics_bias.numel() > 0:
            k = min(self.physics_bias.numel(), edge_phys.size(-1))
            phys = (edge_phys[:, :k] * self.physics_bias[:k]).sum(dim=-1, keepdim=True)
            logits = logits + self.physics_scale * phys

        alpha = softmax(logits, dst, num_nodes=n, dim=0)
        value = self.lin_val(x)[src].view(e, self.heads, self.head_dim)
        out = x.new_zeros((n, self.heads, self.head_dim))
        out.index_add_(0, dst, alpha.unsqueeze(-1) * value)
        out = out.reshape(n, self.out_dim)

        if self.residual:
            out = out + self.res(x)
        return self.dropout(self.norm(out))


def _physics_bias_vector(
    physics_bias: Sequence[float] | Mapping[str, float] | None,
    phys_dim: int,
) -> torch.Tensor:
    """Normalize a bias mapping/sequence into a fixed-length float vector.

    Mapping keys are the five names in feature_layout.EDGE_PHYSICS_NAMES. Unknown
    keys are ignored; missing terms default to zero.
    """
    names = ("wind_align", "crosswind", "upslope_align", "barrier", "ring2")
    if physics_bias is None:
        values = [0.0] * phys_dim
    elif isinstance(physics_bias, Mapping):
        values = [float(physics_bias.get(name, 0.0)) for name in names]
    else:
        values = [float(v) for v in physics_bias]
    values = values[:phys_dim]
    values += [0.0] * (phys_dim - len(values))
    return torch.tensor(values, dtype=torch.float32)


def add_self_loops(
    edge_index: torch.Tensor,
    edge_attr: torch.Tensor,
    edge_phys: torch.Tensor,
    *,
    num_nodes: int,
    edge_dim: int,
    phys_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Append one zero-feature self-loop per node."""
    n = int(num_nodes)
    if n == 0:
        return edge_index, edge_attr, edge_phys
    loops = torch.arange(n, device=edge_index.device, dtype=edge_index.dtype)
    self_index = torch.stack([loops, loops], dim=0)
    edge_index = torch.cat([edge_index, self_index], dim=1)
    edge_attr = torch.cat(
        [edge_attr, edge_attr.new_zeros((n, edge_dim))], dim=0
    )
    edge_phys = torch.cat(
        [edge_phys, edge_phys.new_zeros((n, phys_dim))], dim=0
    )
    return edge_index, edge_attr, edge_phys
