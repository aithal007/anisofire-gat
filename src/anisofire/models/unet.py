"""2D U-Net baseline for rasterized spread prediction."""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0):
        super().__init__()
        mods: list[nn.Module] = [
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        ]
        if dropout > 0:
            mods.append(nn.Dropout2d(dropout))
        mods += [
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        ]
        self.net = nn.Sequential(*mods)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class UNet(nn.Module):
    """Small U-Net with bilinear upsampling and skip connections.

    Input is padded internally to a multiple of ``2**depth`` and cropped back,
    so arbitrary raster-window sizes work without preprocessing.
    """

    def __init__(
        self,
        in_channels: int,
        *,
        base_channels: int = 32,
        depth: int = 4,
        out_channels: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.depth = max(1, int(depth))
        self.in_channels = int(in_channels)
        chans = [int(base_channels) * (2**i) for i in range(self.depth + 1)]

        self.stem = DoubleConv(self.in_channels, chans[0], dropout=0.0)
        self.downs = nn.ModuleList(
            [
                nn.Sequential(
                    nn.MaxPool2d(2),
                    DoubleConv(chans[i], chans[i + 1], dropout=dropout),
                )
                for i in range(self.depth)
            ]
        )
        self.ups = nn.ModuleList(
            [
                nn.ConvTranspose2d(
                    chans[i + 1], chans[i], kernel_size=2, stride=2
                )
                for i in range(self.depth)
            ]
        )
        self.decoders = nn.ModuleList(
            [
                DoubleConv(chans[i] * 2, chans[i], dropout=dropout)
                for i in range(self.depth)
            ]
        )
        self.head = nn.Conv2d(chans[0], int(out_channels), kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"UNet expects [B,C,H,W], got {tuple(x.shape)}")
        multiple = 2**self.depth
        h, w = x.shape[-2:]
        pad_h = (multiple - h % multiple) % multiple
        pad_w = (multiple - w % multiple) % multiple
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")

        feats = [self.stem(x)]
        for down in self.downs:
            feats.append(down(feats[-1]))

        hcur = feats[-1]
        for i in range(self.depth - 1, -1, -1):
            hcur = self.ups[i](hcur)
            skip = feats[i]
            if hcur.shape[-2:] != skip.shape[-2:]:
                hcur = F.interpolate(
                    hcur, size=skip.shape[-2:], mode="bilinear", align_corners=False
                )
            hcur = self.decoders[i](torch.cat([hcur, skip], dim=1))

        out = self.head(hcur)
        return out[..., :h, :w]
