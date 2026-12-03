"""ImageNet-pretrained backbones: ResNet50, EfficientNet-B0, MobileNetV2 (notebook 04)."""

from __future__ import annotations

import torch
import torchvision.models as tvm
from torch import nn

from ..constants import IMAGENET_MEAN, IMAGENET_STD, NUM_CLASSES

SUPPORTED_ARCHS = ("resnet50", "efficientnet_b0", "mobilenet_v2")


class TransferModel(nn.Module):
    """Pretrained backbone with a new 3-class head.

    Inputs are expected in ``[-1, 1]`` with 3 channels (grayscale repeated); they are
    converted to ImageNet mean/std normalisation inside :meth:`forward`.

    Args:
        arch: one of :data:`SUPPORTED_ARCHS`.
        n_classes: size of the new classification head.
        pretrained: load ImageNet weights (downloaded by torchvision on first use).
            Use ``False`` when you are going to load your own checkpoint, or in tests.

    Note:
        ``self.head`` is an alias of the replaced classification layer(s). Aliasing is
        kept on purpose: it duplicates the head parameters under ``head.*`` in
        ``state_dict()``, exactly like the checkpoints produced by notebook 04.
        :func:`brain_tumor.utils.load_checkpoint` therefore loads them strictly.
    """

    #: ``state_dict`` key prefixes that merely duplicate other keys (see the class note).
    #: ``load_checkpoint`` tolerates these being absent from, or extra in, a checkpoint.
    ALIAS_STATE_PREFIXES = ("head.",)

    def __init__(self, arch: str, n_classes: int = NUM_CLASSES, pretrained: bool = True):
        super().__init__()
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"Unknown architecture '{arch}'. Supported: {', '.join(SUPPORTED_ARCHS)}")
        self.arch = arch
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        try:
            if arch == "resnet50":
                w = tvm.ResNet50_Weights.DEFAULT if pretrained else None
                self.net = tvm.resnet50(weights=w)
                self.net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(2048, n_classes))
                self.head = self.net.fc
            elif arch == "efficientnet_b0":
                w = tvm.EfficientNet_B0_Weights.DEFAULT if pretrained else None
                self.net = tvm.efficientnet_b0(weights=w)
                self.net.classifier[1] = nn.Linear(1280, n_classes)
                self.head = self.net.classifier
            else:  # mobilenet_v2
                w = tvm.MobileNet_V2_Weights.DEFAULT if pretrained else None
                self.net = tvm.mobilenet_v2(weights=w)
                self.net.classifier[1] = nn.Linear(1280, n_classes)
                self.head = self.net.classifier
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    f"Could not load pretrained ImageNet weights for {arch} ({exc}). "
                    "Check your internet connection, or construct the model with "
                    "pretrained=False and load a checkpoint instead."
                ) from exc
            raise

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = ((x + 1) / 2 - self.mean) / self.std  # [-1, 1] -> ImageNet normalisation
        return self.net(x)

    def set_backbone_trainable(self, trainable: bool) -> None:
        """Freeze/unfreeze the backbone. The classification head always stays trainable."""
        for p in self.net.parameters():
            p.requires_grad = trainable
        for p in self.head.parameters():
            p.requires_grad = True
