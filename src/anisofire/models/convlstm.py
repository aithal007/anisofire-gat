"""ConvLSTM baseline for rasterized spread prediction.

The raster sample layout is fixed by ``dataset.build_raster_samples``:

    [static (9)] [burn history (T)] [weather scalars (5)] [ROS maps (3)]

The ConvLSTM consumes one step at a time; the static, weather, and ROS channels
are repeated at each step, while the burn-history channel advances.
"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.hidden_channels = int(hidden_channels)
        self.conv = nn.Conv2d(
            int(in_channels) + int(hidden_channels),
            4 * int(hidden_channels),
            kernel_size=3,
            padding=1,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if state is None:
            h = x.new_zeros(
                (x.size(0), self.hidden_channels, x.size(-2), x.size(-1))
            )
            c = torch.zeros_like(h)
        else:
            h, c = state
        gates = self.conv(torch.cat([x, h], dim=1))
        i, f, o, g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c = f * c + i * g
        h = o * torch.tanh(c)
        return h, c


class ConvLSTMSegmenter(nn.Module):
    def __init__(
        self,
        in_channels: int,
        *,
        static_channels: int = 9,
        weather_channels: int = 5,
        ros_channels: int = 3,
        hidden_channels: int = 32,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.static_channels = int(static_channels)
        self.weather_channels = int(weather_channels)
        self.ros_channels = int(ros_channels)
        self.history_steps = int(in_channels) - (
            self.static_channels + self.weather_channels + self.ros_channels
        )
        if self.history_steps < 1:
            raise ValueError(
                "in_channels is too small for the declared static/weather/ROS "
                f"channels: {in_channels}"
            )
        step_channels = (
            self.static_channels + 1 + self.weather_channels + self.ros_channels
        )
        self.input_proj = nn.Conv2d(step_channels, hidden_channels, 3, padding=1)
        self.cells = nn.ModuleList(
            [
                ConvLSTMCell(hidden_channels, hidden_channels)
                for _ in range(max(1, int(num_layers)))
            ]
        )
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, 1, 1),
        )

    def _split(self, x: torch.Tensor):
        s = self.static_channels
        t = self.history_steps
        w = self.weather_channels
        return (
            x[:, :s],
            x[:, s : s + t],
            x[:, s + t : s + t + w],
            x[:, s + t + w :],
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"ConvLSTM expects [B,C,H,W], got {tuple(x.shape)}")
        static, burn, weather, ros = self._split(x)
        if weather.size(1) != self.weather_channels or ros.size(1) != self.ros_channels:
            raise ValueError("Raster channel layout does not match ConvLSTM configuration")

        states: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(self.cells)
        layer_input = None
        for t in range(self.history_steps):
            step = torch.cat([static, burn[:, t : t + 1], weather, ros], dim=1)
            layer_input = self.input_proj(step)
            for i, cell in enumerate(self.cells):
                h, c = cell(layer_input, states[i])
                states[i] = (h, c)
                layer_input = self.dropout(h)
        if layer_input is None:
            raise RuntimeError("ConvLSTM received no history steps")
        return self.head(layer_input)
