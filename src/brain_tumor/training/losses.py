"""Segmentation losses (BCE + soft Dice, and BCE + focal Tversky)."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss averaged over the batch. ``logits``/``target``: ``B x 1 x H x W``."""
    probs = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    inter = (probs * target).sum(1)
    union = probs.sum(1) + target.sum(1)
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


def bce_dice_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Binary cross-entropy + soft Dice (used by the from-scratch U-Net, notebook 06)."""
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


def tversky_index(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, eps: float = 1e-6
) -> torch.Tensor:
    """Per-image Tversky index. ``alpha`` weights false positives, ``beta`` false negatives."""
    probs = torch.sigmoid(logits).flatten(1)
    target = target.flatten(1)
    tp = (probs * target).sum(1)
    fp = (probs * (1 - target)).sum(1)
    fn = ((1 - probs) * target).sum(1)
    return (tp + eps) / (tp + alpha * fp + beta * fn + eps)


def focal_tversky_loss(
    logits: torch.Tensor, target: torch.Tensor, alpha: float = 0.3, beta: float = 0.7, gamma: float = 0.75
) -> torch.Tensor:
    """Focal Tversky loss ``mean((1 - TI) ** gamma)``; ``beta > alpha`` favours recall."""
    tv = tversky_index(logits, target, alpha, beta)
    return ((1 - tv) ** gamma).mean()


def combined_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """``0.5 * BCE + focal Tversky`` (used by the ResNet34 U-Net, notebook 07)."""
    return 0.5 * F.binary_cross_entropy_with_logits(logits, target) + focal_tversky_loss(logits, target)


#: Loss names usable from the YAML config.
SEGMENTATION_LOSSES = {"bce_dice": bce_dice_loss, "bce_focal_tversky": combined_loss}
