"""From-scratch convolutional classifier and its reusable feature encoder."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import NUM_CLASSES


def conv_block(cin: int, cout: int) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers followed by 2x2 max-pooling (halves the resolution)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(nn.Module):
    """Four conv blocks + global average pooling + small dense classifier (notebook 03)."""

    def __init__(
        self,
        in_ch: int = 1,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.4,
        n_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        blocks, prev = [], in_ch
        for w in widths:
            blocks.append(conv_block(prev, w))
            prev = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(prev, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.pool(self.features(x)))


class CNNEncoder(nn.Module):
    """The :class:`CustomCNN` convolutional stack used purely as a feature extractor."""

    def __init__(self, in_ch: int = 1, widths: tuple[int, ...] = (32, 64, 128, 256)):
        super().__init__()
        blocks, prev = [], in_ch
        for w in widths:
            blocks.append(conv_block(prev, w))
            prev = w
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_features = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.flatten(self.pool(self.features(x)), 1)  # deep feature vector
