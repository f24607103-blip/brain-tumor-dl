"""Single place that maps a model name to its builder, input channels and Grad-CAM layer."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from torch import nn

from .ann import ANN
from .cnn import CustomCNN
from .hybrid import CNNANNHybrid
from .transfer import TransferModel
from .unet import ResNetUNet, UNet


@dataclass(frozen=True)
class ModelSpec:
    """Static description of a model."""

    key: str
    task: str  # "classification" | "segmentation"
    input_channels: int  # 1 = grayscale, 3 = grayscale repeated to RGB
    builder: Callable[[bool], nn.Module]  # builder(pretrained) -> model
    description: str
    #: Returns the conv layer Grad-CAM should hook, or ``None`` if the model has no conv layers.
    gradcam_layer: Callable[[nn.Module], nn.Module] | None = None
    uses_pretrained_weights: bool = False


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "ann": ModelSpec("ann", "classification", 1, lambda p: ANN(), "MLP baseline (no convolutions)"),
    "custom_cnn": ModelSpec(
        "custom_cnn",
        "classification",
        1,
        lambda p: CustomCNN(),
        "From-scratch CNN",
        gradcam_layer=lambda m: m.features[-1],
    ),
    "cnn_ann_hybrid": ModelSpec(
        "cnn_ann_hybrid",
        "classification",
        1,
        lambda p: CNNANNHybrid(),
        "CNN encoder + ANN head",
        gradcam_layer=lambda m: m.encoder.features[-1],
    ),
    "resnet50": ModelSpec(
        "resnet50",
        "classification",
        3,
        lambda p: TransferModel("resnet50", pretrained=p),
        "ResNet50 (ImageNet transfer learning)",
        gradcam_layer=lambda m: m.net.layer4[-1],
        uses_pretrained_weights=True,
    ),
    "efficientnet_b0": ModelSpec(
        "efficientnet_b0",
        "classification",
        3,
        lambda p: TransferModel("efficientnet_b0", pretrained=p),
        "EfficientNet-B0 (ImageNet transfer learning)",
        gradcam_layer=lambda m: m.net.features[-1],
        uses_pretrained_weights=True,
    ),
    "mobilenet_v2": ModelSpec(
        "mobilenet_v2",
        "classification",
        3,
        lambda p: TransferModel("mobilenet_v2", pretrained=p),
        "MobileNetV2 (ImageNet transfer learning)",
        gradcam_layer=lambda m: m.net.features[-1],
        uses_pretrained_weights=True,
    ),
    "unet": ModelSpec("unet", "segmentation", 1, lambda p: UNet(), "U-Net trained from scratch"),
    "unet_resnet34": ModelSpec(
        "unet_resnet34",
        "segmentation",
        3,
        lambda p: ResNetUNet(pretrained=p),
        "U-Net with ResNet34 encoder",
        uses_pretrained_weights=True,
    ),
}


def get_spec(key: str) -> ModelSpec:
    """Return the :class:`ModelSpec` for ``key`` or raise ``ValueError`` listing valid keys."""
    try:
        return MODEL_REGISTRY[key]
    except KeyError:
        raise ValueError(f"Unknown model '{key}'. Available models: {', '.join(sorted(MODEL_REGISTRY))}") from None


def build_model(key: str, pretrained: bool = False) -> nn.Module:
    """Instantiate a model by registry key.

    Args:
        key: registry key, e.g. ``"resnet50"``.
        pretrained: load ImageNet weights for backbones that support it. Defaults to
            ``False`` because inference/evaluation loads a checkpoint anyway; the
            training CLI passes ``True`` for transfer-learning experiments.
    """
    return get_spec(key).builder(pretrained)
