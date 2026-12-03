"""Inference helpers used by the Streamlit app (kept free of Streamlit so they can be tested).

The ``APP_*`` tables map the names shown in the app to model registry keys and the checkpoint
filenames to look for. Checkpoints are searched in, in order: ``$BTDL_MODELS_DIR``, ``<repo>/models``
and the legacy ``<repo>/app/models`` folder.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import ENV_MODELS_DIR, REPO_ROOT
from .data.preprocessing import to_model_input
from .explain import GradCAM
from .models import build_model, get_spec
from .utils import find_checkpoint, load_checkpoint

#: display name -> (registry key, checkpoint filename candidates in priority order).
#: ``custom_cnn.pt`` is what notebook 03 saves; ``custom_cnn_v2.pt`` is the name the original
#: app expected (no committed notebook produces it) and is kept as a fallback.
APP_CLASSIFIERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "Custom CNN": ("custom_cnn", ("custom_cnn_v2.pt", "custom_cnn.pt")),
    "CNN-ANN Hybrid": ("cnn_ann_hybrid", ("cnn_ann_hybrid.pt",)),
    "ResNet50 (transfer)": ("resnet50", ("resnet50_ft.pt",)),
    "EfficientNet-B0": ("efficientnet_b0", ("efficientnet_b0_ft.pt",)),
    "MobileNetV2": ("mobilenet_v2", ("mobilenet_v2_ft.pt",)),
}
APP_SEGMENTERS: dict[str, tuple[str, tuple[str, ...]]] = {
    "U-Net (from scratch)": ("unet", ("unet_v1.pt",)),
    "U-Net (ResNet34 encoder)": ("unet_resnet34", ("unet_resnet34_ft.pt",)),
}


def models_search_dirs() -> list[Path]:
    """Folders searched for checkpoints, highest priority first."""
    dirs: list[Path] = []
    env = os.environ.get(ENV_MODELS_DIR)
    if env:
        dirs.append(Path(env).expanduser())
    dirs += [REPO_ROOT / "models", REPO_ROOT / "app" / "models"]
    return dirs


def available_checkpoint(candidates: tuple[str, ...]) -> Path | None:
    """First existing checkpoint among ``candidates`` or ``None`` (never raises)."""
    try:
        return find_checkpoint(models_search_dirs(), candidates)
    except FileNotFoundError:
        return None


def load_trained_model(
    registry_key: str,
    candidates: tuple[str, ...],
    device: torch.device | str = "cpu",
    search_dirs: list[Path] | None = None,
) -> tuple[nn.Module, Path]:
    """Build the architecture, find its checkpoint and load it strictly.

    Returns:
        ``(model_in_eval_mode, checkpoint_path)``.

    Raises:
        CheckpointNotFoundError: no candidate file exists (message lists every place tried).
        CheckpointMismatchError: the file does not fit the architecture.
    """
    path = find_checkpoint(search_dirs if search_dirs is not None else models_search_dirs(), candidates)
    model = build_model(registry_key, pretrained=False)
    load_checkpoint(model, path, device)
    return model.to(device).eval(), path


def _input(image_u8: np.ndarray, registry_key: str, device: torch.device | str) -> torch.Tensor:
    return to_model_input(image_u8, get_spec(registry_key).input_channels).unsqueeze(0).to(device)


@torch.no_grad()
def classify(
    model: nn.Module, image_u8: np.ndarray, registry_key: str, device: torch.device | str = "cpu"
) -> np.ndarray:
    """Class probabilities ``(3,)`` for a preprocessed ``uint8`` image."""
    model.eval()
    return torch.softmax(model(_input(image_u8, registry_key, device)), 1)[0].cpu().numpy()


def explain(
    model: nn.Module, image_u8: np.ndarray, registry_key: str, class_idx: int, device: torch.device | str = "cpu"
) -> np.ndarray:
    """Grad-CAM heat map ``(H, W)`` in ``[0, 1]`` for ``class_idx``. Hooks are always removed afterwards.

    Raises:
        ValueError: if the model has no convolutional layers.
    """
    spec = get_spec(registry_key)
    if spec.gradcam_layer is None:
        raise ValueError(f"Grad-CAM is not available for '{registry_key}' (no convolutional layers)")
    model.eval()
    with GradCAM(model, spec.gradcam_layer(model)) as cam_fn:
        cam, _logits, _idx = cam_fn(_input(image_u8, registry_key, device), torch.tensor([class_idx]))
    return cam[0].numpy()


@torch.no_grad()
def segment(
    model: nn.Module, image_u8: np.ndarray, registry_key: str, device: torch.device | str = "cpu"
) -> np.ndarray:
    """Per-pixel tumour probability map ``(H, W)`` in ``[0, 1]``."""
    model.eval()
    return torch.sigmoid(model(_input(image_u8, registry_key, device)))[0, 0].cpu().numpy()
