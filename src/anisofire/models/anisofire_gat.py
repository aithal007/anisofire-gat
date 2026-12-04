"""AnisoFire-GAT: anisotropic, physics-conditioned graph attention for spread.

The model consumes one PyG ``Data`` object per growth interval (or a batched
``Data`` from ``torch_geometric.loader.DataLoader``) and predicts a spread
probability for every node. Training should mask the loss to candidate nodes
(``data.target_mask``); evaluation reports closed-set metrics on the same mask.

Ablation switches are first-class constructor arguments so that every benchmark
variant uses identical code paths and only changes one factor at a time.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch
from torch import nn

from ..feature_layout import (
    DYNAMIC_INDEX,
    EDGE_INDEX,
    FEATURE_STATIC,
    FEATURE_DYNAMIC,
    FEATURE_EDGE,
    ROS_DYNAMIC,
    ROS_EDGE,
    SLOPE_DYNAMIC,
    SLOPE_EDGE,
    SLOPE_STATIC,
    WIND_DYNAMIC,
    WIND_EDGE,
    indices,
)
from .blocks import (
    FiLM,
    FourierTimeEncoding,
    MLP,
    NodeEncoder,
    PhysicsGATv2Layer,
    add_self_loops,
)


class AnisoFireGAT(nn.Module):
    def __init__(
        self,
        static_dim: int = len(FEATURE_STATIC),
        dynamic_dim: int = len(FEATURE_DYNAMIC),
        edge_dim: int = len(FEATURE_EDGE),
        phys_dim: int = 5,
        *,
        hidden_dim: int = 64,
        heads: int = 4,
        layers: int = 3,
        dropout: float = 0.1,
        fuel_vocab_size: int = 15,
        fuel_embedding_dim: int = 8,
        gru_layers: int = 1,
        time_dim: int = 16,
        use_physics: bool = True,
        use_wind_features: bool = True,
        use_slope_features: bool = True,
        use_ros_features: bool = True,
        use_history: bool = True,
        use_two_ring: bool = True,
        physics_bias: Mapping[str, float] | Sequence[float] | None = None,
        history_valid_index: int = DYNAMIC_INDEX["history_valid"],
        learnable_bias: bool = False,
    ):
        super().__init__()
        self.static_dim = int(static_dim)
        self.dynamic_dim = int(dynamic_dim)
        self.edge_dim = int(edge_dim)
        self.phys_dim = int(phys_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_physics = bool(use_physics)
        self.use_wind_features = bool(use_wind_features)
        self.use_slope_features = bool(use_slope_features)
        self.use_ros_features = bool(use_ros_features)
        self.use_history = bool(use_history)
        self.use_two_ring = bool(use_two_ring)
        if not self.use_physics:
            physics_bias = None

        self.encoder = NodeEncoder(
            static_dim=self.static_dim,
            dynamic_dim=self.dynamic_dim,
            hidden_dim=self.hidden_dim,
            fuel_vocab_size=fuel_vocab_size,
            fuel_embedding_dim=fuel_embedding_dim,
            gru_layers=gru_layers,
            dropout=dropout,
            use_history=use_history,
            history_valid_index=history_valid_index,
        )
        self.time_encoding = FourierTimeEncoding(time_dim)
        self.films = nn.ModuleList(
            [FiLM(time_dim, self.hidden_dim) for _ in range(max(1, int(layers)))]
        )
        self.layers = nn.ModuleList(
            [
                PhysicsGATv2Layer(
                    self.hidden_dim,
                    self.hidden_dim,
                    heads=heads,
                    edge_dim=self.edge_dim,
                    phys_dim=self.phys_dim,
                    physics_bias=physics_bias,
                    dropout=dropout,
                    learnable_bias=bool(learnable_bias) and self.use_physics,
                )
                for _ in range(max(1, int(layers)))
            ]
        )
        self.head = MLP(
            self.hidden_dim,
            self.hidden_dim,
            1,
            dropout=dropout,
            layers=2,
            activate_last=False,
        )
        self.aux_ros = nn.Linear(self.hidden_dim, 1)

        # Resolve fixed indices once. They are shared with the dataset builder.
        self._wind_dyn = indices(FEATURE_DYNAMIC, WIND_DYNAMIC)
        self._wind_edge = indices(FEATURE_EDGE, WIND_EDGE)
        self._slope_stat = indices(FEATURE_STATIC, SLOPE_STATIC)
        self._slope_dyn = indices(FEATURE_DYNAMIC, SLOPE_DYNAMIC)
        self._slope_edge = indices(FEATURE_EDGE, SLOPE_EDGE)
        self._ros_dyn = indices(FEATURE_DYNAMIC, ROS_DYNAMIC)
        self._ros_edge = indices(FEATURE_EDGE, ROS_EDGE)

    # ------------------------------------------------------------------
    # Feature ablation helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _zero(t: torch.Tensor | None, dims: Sequence[int]) -> torch.Tensor | None:
        if t is None or not dims or t.numel() == 0:
            return t
        last = t.size(-1)
        keep = [i for i in dims if 0 <= i < last]
        if not keep:
            return t
        out = t.clone()
        out[..., keep] = 0.0
        return out

    def _condition(
        self,
        x_static: torch.Tensor | None,
        x_dyn: torch.Tensor | None,
        edge_attr: torch.Tensor | None,
    ):
        if not self.use_wind_features:
            x_dyn = self._zero(x_dyn, self._wind_dyn)
            edge_attr = self._zero(edge_attr, self._wind_edge)
        if not self.use_slope_features:
            x_static = self._zero(x_static, self._slope_stat)
            x_dyn = self._zero(x_dyn, self._slope_dyn)
            edge_attr = self._zero(edge_attr, self._slope_edge)
        if not self.use_ros_features:
            x_dyn = self._zero(x_dyn, self._ros_dyn)
            edge_attr = self._zero(edge_attr, self._ros_edge)
        return x_static, x_dyn, edge_attr

    @staticmethod
    def _fit(t: torch.Tensor, width: int) -> torch.Tensor:
        if t.size(-1) == width:
            return t
        if t.size(-1) > width:
            return t[..., :width]
        return torch.nn.functional.pad(t, (0, width - t.size(-1)))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, data, *, return_aux: bool = False, return_hidden: bool = False):
        """Return spread logits ``[N]`` or an auxiliary-output dict.

        ``data`` may be a single ``torch_geometric.data.Data`` or a batched Data
        object. Required fields: ``x_static``, ``fuel_id``, ``x_dyn``,
        ``edge_index``, ``edge_attr``, ``edge_phys``. ``dt_hours`` is optional
        and defaults to one hour per node.
        """
        x_static = data.x_static
        x_dyn = data.x_dyn
        fuel_id = data.fuel_id
        edge_index = data.edge_index
        edge_attr = self._fit(data.edge_attr, self.edge_dim)
        edge_phys = getattr(data, "edge_phys", None)
        if edge_phys is None:
            edge_phys = edge_attr.new_zeros((edge_attr.size(0), self.phys_dim))
        else:
            edge_phys = self._fit(edge_phys, self.phys_dim)

        x_static, x_dyn, edge_attr = self._condition(x_static, x_dyn, edge_attr)

        n = x_static.size(0)
        dt = getattr(data, "dt_hours", None)
        if dt is None:
            dt = x_static.new_ones(n)
        else:
            dt = dt.reshape(-1)
            if dt.numel() == 1:
                dt = dt.expand(n)
            elif dt.numel() != n:
                # A batched Data can carry one dt per graph; expand by node count.
                dt = dt.repeat_interleave(
                    torch.bincount(
                        getattr(data, "batch", torch.zeros(n, dtype=torch.long)),
                        minlength=dt.numel(),
                    )
                )[:n]

        if not self.use_two_ring and edge_phys.size(-1) >= 5:
            keep = edge_phys[:, 4] < 0.5
            edge_index = edge_index[:, keep]
            edge_attr = edge_attr[keep]
            edge_phys = edge_phys[keep]

        edge_index, edge_attr, edge_phys = add_self_loops(
            edge_index,
            edge_attr,
            edge_phys,
            num_nodes=n,
            edge_dim=self.edge_dim,
            phys_dim=self.phys_dim,
        )

        h = self.encoder(x_static, fuel_id, x_dyn)
        cond = self.time_encoding(dt)
        for film, layer in zip(self.films, self.layers):
            h = film(h, cond)
            h = layer(h, edge_index, edge_attr, edge_phys)

        if return_hidden:  # node embeddings for self-supervised pretraining (ssl.py)
            return h
        logits = self.head(h).squeeze(-1)
        if return_aux:
            return {"logits": logits, "aux_ros": self.aux_ros(h).squeeze(-1)}
        return logits

    @torch.no_grad()
    def predict_proba(self, data) -> torch.Tensor:
        return torch.sigmoid(self.forward(data))


class IsotropicGAT(AnisoFireGAT):
    """Same backbone, no physics bias and no ring-2 skip edges.

    This is the architectural control for the anisotropy/physics ablation. It
    still receives the same edge attributes, so the comparison isolates the
    explicit physics bias rather than feature availability.
    """

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("use_physics", False)
        kwargs.setdefault("use_two_ring", False)
        super().__init__(*args, **kwargs)
        # Zero the bias buffer, including if a mapping was passed.
        for layer in self.layers:
            with torch.no_grad():
                layer.physics_bias.zero_()
                layer.physics_scale.fill_(0.0)


def build_graph_model(
    kind: str,
    *,
    static_dim: int,
    dynamic_dim: int,
    edge_dim: int,
    phys_dim: int,
    model_cfg,
    **overrides,
) -> AnisoFireGAT:
    """Build a graph model from the ``model`` config section.

    ``kind`` is one of ``anisofire_gat``, ``isotropic_gat``, ``no_physics``,
    ``no_wind``, ``no_slope``, ``no_ros``, ``no_history``, ``no_two_ring``.
    """
    kind = str(kind).lower()
    physics_bias = model_cfg.get("physics_bias", {})
    if hasattr(physics_bias, "as_dict"):
        physics_bias = physics_bias.as_dict()

    kwargs = dict(
        static_dim=static_dim,
        dynamic_dim=dynamic_dim,
        edge_dim=edge_dim,
        phys_dim=phys_dim,
        hidden_dim=int(model_cfg.hidden_dim),
        heads=int(model_cfg.heads),
        layers=int(model_cfg.layers),
        dropout=float(model_cfg.dropout),
        fuel_embedding_dim=int(model_cfg.fuel_embedding_dim),
        gru_layers=int(model_cfg.gru_layers),
        physics_bias=physics_bias,
        use_physics=bool(model_cfg.get("use_physics", True)),
        use_wind_features=bool(model_cfg.get("use_wind_features", True)),
    )

    flags = {
        "no_physics": {"use_physics": False},
        "no_wind": {"use_wind_features": False},
        "no_slope": {"use_slope_features": False},
        "no_ros": {"use_ros_features": False},
        "no_history": {"use_history": False},
        "no_two_ring": {"use_two_ring": False},
    }
    if kind in flags:
        kwargs.update(flags[kind])
    elif kind == "isotropic_gat":
        kwargs.update({"use_physics": False, "use_two_ring": False})
    elif kind != "anisofire_gat":
        raise ValueError(f"Unknown graph model kind: {kind}")
    kwargs.update(overrides)
    if kind == "isotropic_gat":
        return IsotropicGAT(**kwargs)
    return AnisoFireGAT(**kwargs)
