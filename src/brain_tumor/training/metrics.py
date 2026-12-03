"""Classification and segmentation metrics."""

from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ..constants import NUM_CLASSES


@torch.no_grad()
def seg_metrics(
    logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, eps: float = 1e-6
) -> tuple[float, float, float, float]:
    """Batch-mean ``(dice, iou, pixel_precision, pixel_recall)`` for binary segmentation."""
    pred = (torch.sigmoid(logits) > threshold).float().flatten(1)
    target = target.flatten(1)
    tp = (pred * target).sum(1)
    fp = (pred * (1 - target)).sum(1)
    fn = ((1 - pred) * target).sum(1)
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return dice.mean().item(), iou.mean().item(), precision.mean().item(), recall.mean().item()


def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Accuracy and macro precision/recall/F1 plus one-vs-rest ROC-AUC from class probabilities.

    ROC-AUC is ``nan`` (instead of raising) when it is undefined, e.g. when a class is
    absent from ``y_true``.
    """
    y_true = np.asarray(y_true)
    pred = np.asarray(probs).argmax(1)
    try:
        auc = float(roc_auc_score(y_true, probs, multi_class="ovr", labels=list(range(probs.shape[1]))))
    except ValueError:
        auc = float("nan")
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision_macro": float(precision_score(y_true, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, pred, average="macro", zero_division=0)),
        "roc_auc_ovr": auc,
    }


def confusion(y_true: np.ndarray, probs: np.ndarray, n_classes: int = NUM_CLASSES) -> np.ndarray:
    """``n_classes x n_classes`` confusion matrix (rows = true class, columns = predicted)."""
    return confusion_matrix(y_true, np.asarray(probs).argmax(1), labels=list(range(n_classes)))
