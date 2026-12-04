"""Loss functions for highly imbalanced spread segmentation."""

from __future__ import annotations

from typing import Mapping

import torch
from torch import nn
import torch.nn.functional as F


def _masked_mean(loss: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    loss = loss.reshape(-1)
    if mask is None:
        return loss.mean()
    m = mask.reshape(-1).to(loss.dtype)
    return (loss * m).sum() / m.sum().clamp_min(1.0)


def sigmoid_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.75,
    gamma: float = 2.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Binary focal loss with logits.

    ``alpha`` weights the positive class; with a positive prevalence near 1-5%
    an alpha around 0.75 is a reasonable starting point, not a law.
    """
    target = target.to(logits.dtype)
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    pt = p * target + (1.0 - p) * (1.0 - target)
    alpha_t = float(alpha) * target + (1.0 - float(alpha)) * (1.0 - target)
    loss = alpha_t * (1.0 - pt).clamp_min(0.0).pow(float(gamma)) * ce
    return _masked_mean(loss, mask)


def tversky_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float = 0.3,
    beta: float = 0.7,
    smooth: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Tversky loss; ``alpha`` penalizes false positives, ``beta`` false negatives."""
    p = torch.sigmoid(logits)
    t = target.to(p.dtype)
    if mask is not None:
        m = mask.to(p.dtype).reshape(-1)
        p = p.reshape(-1) * m
        t = t.reshape(-1) * m
    else:
        p = p.reshape(-1)
        t = t.reshape(-1)
    tp = (p * t).sum()
    fp = (p * (1.0 - t)).sum()
    fn = ((1.0 - p) * t).sum()
    score = (tp + smooth) / (tp + float(alpha) * fp + float(beta) * fn + smooth)
    return 1.0 - score


def dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    smooth: float = 1.0,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    return tversky_loss(logits, target, alpha=0.5, beta=0.5, smooth=smooth, mask=mask)


class SegmentationLoss(nn.Module):
    """Focal + Tversky + optional auxiliary log-ROS regression.

    The auxiliary head predicts ``log1p(projected ROS)``. It is only used where
    a GRASS ROS map exists (``ros_valid``), so the model does not learn a fake
    zero target for fires without ROS.
    """

    def __init__(
        self,
        *,
        focal_alpha: float = 0.75,
        focal_gamma: float = 2.0,
        tversky_alpha: float = 0.3,
        tversky_beta: float = 0.7,
        tversky_weight: float = 0.5,
        aux_ros_weight: float = 0.1,
        bce_weight: float = 0.0,
    ):
        super().__init__()
        self.focal_alpha = float(focal_alpha)
        self.focal_gamma = float(focal_gamma)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.tversky_weight = float(tversky_weight)
        self.aux_ros_weight = float(aux_ros_weight)
        self.bce_weight = float(bce_weight)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        aux_ros: torch.Tensor | None = None,
        ros_target: torch.Tensor | None = None,
        ros_valid: torch.Tensor | None = None,
        return_parts: bool = False,
    ):
        focal = sigmoid_focal_loss(
            logits,
            target,
            alpha=self.focal_alpha,
            gamma=self.focal_gamma,
            mask=mask,
        )
        tversky = tversky_loss(
            logits,
            target,
            alpha=self.tversky_alpha,
            beta=self.tversky_beta,
            mask=mask,
        )
        total = focal + self.tversky_weight * tversky
        parts: dict[str, torch.Tensor] = {"focal": focal, "tversky": tversky}

        if self.bce_weight > 0:
            bce = F.binary_cross_entropy_with_logits(
                logits, target.to(logits.dtype), reduction="none"
            )
            bce = _masked_mean(bce, mask)
            total = total + self.bce_weight * bce
            parts["bce"] = bce

        if (
            self.aux_ros_weight > 0
            and aux_ros is not None
            and ros_target is not None
        ):
            ros_loss = F.mse_loss(
                aux_ros, torch.log1p(ros_target.clamp_min(0.0)), reduction="none"
            )
            valid = ros_valid
            if valid is None:
                valid = torch.ones_like(ros_target, dtype=torch.bool)
            if mask is not None:
                valid = valid & mask
            ros_loss = _masked_mean(ros_loss, valid)
            total = total + self.aux_ros_weight * ros_loss
            parts["aux_ros"] = ros_loss

        parts["total"] = total
        return parts if return_parts else total


def loss_from_config(cfg, **overrides) -> SegmentationLoss:
    """Build a SegmentationLoss from the ``train`` config section."""
    t = cfg.train
    kwargs = dict(
        focal_alpha=float(t.focal_alpha),
        focal_gamma=float(t.focal_gamma),
        tversky_alpha=float(t.tversky_alpha),
        tversky_beta=float(t.tversky_beta),
        tversky_weight=float(t.tversky_weight),
        aux_ros_weight=float(cfg.model.get("aux_ros_weight", 0.1)),
    )
    kwargs.update(overrides)
    return SegmentationLoss(**kwargs)
