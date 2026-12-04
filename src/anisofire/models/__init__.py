"""Model zoo: physics-conditioned graph attention plus raster baselines."""

from __future__ import annotations

from .anisofire_gat import AnisoFireGAT, IsotropicGAT, build_graph_model
from .blocks import FiLM, FourierTimeEncoding, NodeEncoder, PhysicsGATv2Layer
from .convlstm import ConvLSTMCell, ConvLSTMSegmenter
from .unet import UNet

__all__ = [
    "AnisoFireGAT",
    "IsotropicGAT",
    "build_graph_model",
    "FiLM",
    "FourierTimeEncoding",
    "NodeEncoder",
    "PhysicsGATv2Layer",
    "ConvLSTMCell",
    "ConvLSTMSegmenter",
    "UNet",
]
