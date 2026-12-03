"""Image overlays used by the Streamlit app and the evaluation scripts."""

from __future__ import annotations

import matplotlib
import numpy as np


def overlay_heatmap(image_u8: np.ndarray, cam_2d: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Blend a ``[0, 1]`` Grad-CAM map (jet colour map) onto a grayscale ``uint8`` image.

    Returns an ``(H, W, 3)`` float array in ``[0, 1]``.
    """
    base = np.stack([image_u8] * 3, axis=-1).astype(np.float32) / 255
    heat = matplotlib.colormaps["jet"](np.clip(cam_2d, 0, 1))[:, :, :3]
    return np.clip((1 - alpha) * base + alpha * heat, 0, 1)


def overlay_mask(
    image_u8: np.ndarray, mask_2d: np.ndarray, color: tuple[float, float, float] = (1.0, 0.2, 0.2), alpha: float = 0.4
) -> np.ndarray:
    """Tint the pixels where ``mask_2d > 0.5`` with ``color``. Returns ``(H, W, 3)`` in ``[0, 1]``."""
    base = np.stack([image_u8] * 3, axis=-1).astype(np.float32) / 255
    overlay = base.copy()
    for c in range(3):
        overlay[..., c] = np.where(mask_2d > 0.5, (1 - alpha) * base[..., c] + alpha * color[c], base[..., c])
    return overlay
