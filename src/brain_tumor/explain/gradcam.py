"""Grad-CAM explainability and heat-map-vs-tumour-mask localisation metrics.

Implements standard Grad-CAM (Selvaraju et al., 2017): weight each feature-map channel
of a chosen convolutional layer by its spatially averaged gradient, sum, ReLU, upsample
to the input size and normalise to ``[0, 1]``.

Two improvements over the notebook/app implementation:

* hooks are **removed** when the explainer is closed (use it as a context manager).
  The original registered new hooks on every call and never removed them, so on a
  cached model in the Streamlit app hooks accumulated with every rerun;
* gradients are captured with a tensor hook on the layer output rather than
  ``register_full_backward_hook``, which is more robust to in-place operations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn


class GradCAM:
    """Grad-CAM for one ``(model, target_layer)`` pair.

    Example::

        with GradCAM(model, layer) as cam_fn:
            cam, logits, class_idx = cam_fn(x)   # x: (B, C, H, W)

    The model must be in ``eval()`` mode and ``x`` must be on the model's device.
    """

    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handle = target_layer.register_forward_hook(self._on_forward)

    def _on_forward(self, module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
        self.activations = output.detach()
        if output.requires_grad:
            output.register_hook(lambda grad: setattr(self, "gradients", grad.detach()))

    def remove(self) -> None:
        """Detach the forward hook. Safe to call more than once."""
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def __enter__(self) -> GradCAM:
        return self

    def __exit__(self, *exc: object) -> None:
        self.remove()

    def __call__(
        self, x: torch.Tensor, class_idx: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute heat maps.

        Args:
            x: input batch ``(B, C, H, W)``.
            class_idx: ``(B,)`` class index per image, or ``None`` to explain each image's
                predicted (arg-max) class.

        Returns:
            ``(cam, logits, class_idx)`` on the CPU: ``cam`` is ``(B, H, W)`` in ``[0, 1]``.

        Raises:
            RuntimeError: if the hook has been removed, or the target layer was not part
                of the forward pass (so no activations/gradients were captured).
        """
        if self._handle is None:
            raise RuntimeError("This GradCAM has been closed (its hook was removed)")
        self.activations = self.gradients = None
        self.model.zero_grad()
        with torch.enable_grad():
            logits = self.model(x)
            if class_idx is None:
                class_idx = logits.argmax(1)
            class_idx = class_idx.to(logits.device)
            score = logits.gather(1, class_idx.view(-1, 1)).sum()
            score.backward()
        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Grad-CAM captured no activations/gradients; the target layer is probably "
                "not part of the model's forward pass."
            )
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # GAP over the gradients
        cam = F.relu((weights * self.activations).sum(dim=1))
        cam = F.interpolate(cam.unsqueeze(1), size=x.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
        cam = cam - cam.amin(dim=(1, 2), keepdim=True)
        cam = cam / (cam.amax(dim=(1, 2), keepdim=True) + 1e-8)
        return cam.detach().cpu(), logits.detach().cpu(), class_idx.detach().cpu()


# --------------------------------------------------------------------------- #
# Localisation metrics (notebook 08 v2.1)
# --------------------------------------------------------------------------- #
def binarize(cam: np.ndarray, mode: str = "fixed", threshold: float = 0.5, percentile: float = 90) -> np.ndarray:
    """Binarise a heat map: ``fixed`` (``cam > threshold``) or per-image ``percentile``."""
    if mode == "fixed":
        return cam > threshold
    if mode == "percentile":
        return cam > np.percentile(cam, percentile)
    raise ValueError(f"mode must be 'fixed' or 'percentile', got '{mode}'")


def heatmap_metrics(
    cam: np.ndarray,
    mask: np.ndarray,
    mode: str = "fixed",
    threshold: float = 0.5,
    percentile: float = 90,
) -> tuple[float, float, bool, float]:
    """Compare a Grad-CAM heat map with the ground-truth tumour mask.

    Returns:
        ``(iou, chance_iou, pointing_hit, binarized_area_fraction)``

        * ``iou``: IoU between the binarised heat map and the mask.
        * ``chance_iou``: expected IoU if a region of the *same size* were placed at
          random: ``p*m / (p + m - p*m)`` with ``p``/``m`` the predicted/true area fractions.
        * ``pointing_hit``: whether the single hottest pixel lies inside the tumour mask.
    """
    cam_bin = binarize(cam, mode, threshold, percentile).astype(np.float32)
    mask_bin = (mask > 0).astype(np.float32)
    n_px = cam_bin.size

    inter = float((cam_bin * mask_bin).sum())
    union = float(np.clip(cam_bin + mask_bin, 0, 1).sum())
    iou = inter / (union + 1e-8)

    p_area = float(cam_bin.sum()) / n_px
    m_area = float(mask_bin.sum()) / n_px
    exp_inter = p_area * m_area
    chance_iou = exp_inter / (p_area + m_area - exp_inter + 1e-8)

    py, px = np.unravel_index(cam.argmax(), cam.shape)
    return iou, chance_iou, bool(mask_bin[py, px] > 0), p_area


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, ci: float = 95, seed: int = 0) -> tuple[float, float]:
    """Percentile-bootstrap confidence interval of the mean of ``values`` (NaNs if empty)."""
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo, hi = np.percentile(boots, [(100 - ci) / 2, 100 - (100 - ci) / 2])
    return float(lo), float(hi)


def evaluate_localization(
    model: nn.Module,
    target_layer: nn.Module,
    images_u8: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    to_input,
    device: torch.device,
    mode: str = "fixed",
    correct_only: bool = True,
    threshold: float = 0.5,
    percentile: float = 90,
) -> pd.DataFrame:
    """Per-image Grad-CAM localisation metrics against the tumour masks.

    Args:
        images_u8 / masks / labels: test arrays ``(N, H, W)``, ``(N, H, W)``, ``(N,)``.
        to_input: function mapping one ``uint8`` image to the model's input tensor
            ``(C, H, W)`` (e.g. ``lambda im: to_model_input(im, channels=3)``).
        correct_only: evaluate only correctly classified images (as notebook 08 v1 did).
            ``False`` evaluates every image.

    Returns:
        DataFrame with columns ``idx, label, pred, correct, iou, chance_iou, pointing_hit, area_frac``.
    """
    model.eval()
    rows = []
    with GradCAM(model, target_layer) as cam_fn:
        for i in range(len(images_u8)):
            x = to_input(images_u8[i]).unsqueeze(0).to(device)
            cam, _logits, pred = cam_fn(x)
            pred_i = int(pred.item())
            correct = pred_i == int(labels[i])
            if correct_only and not correct:
                continue
            iou, chance, hit, area = heatmap_metrics(
                cam[0].numpy(), masks[i], mode=mode, threshold=threshold, percentile=percentile
            )
            rows.append(
                {
                    "idx": i,
                    "label": int(labels[i]),
                    "pred": pred_i,
                    "correct": correct,
                    "iou": iou,
                    "chance_iou": chance,
                    "pointing_hit": hit,
                    "area_frac": area,
                }
            )
    return pd.DataFrame(
        rows, columns=["idx", "label", "pred", "correct", "iou", "chance_iou", "pointing_hit", "area_frac"]
    )
