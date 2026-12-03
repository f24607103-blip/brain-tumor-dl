"""Fully connected (MLP) baseline: ignores spatial structure by design."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import IMG_SIZE, NUM_CLASSES


class ANN(nn.Module):
    """Flatten the image and pass it through dense layers with batch-norm and dropout.

    Matches notebook 02 (``net.*`` parameter names are kept for checkpoint compatibility).
    """

    def __init__(
        self,
        in_features: int = IMG_SIZE * IMG_SIZE,
        hidden: tuple[int, ...] = (512, 256),
        dropout: float = 0.5,
        n_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
