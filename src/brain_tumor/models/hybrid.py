"""CNN encoder + ANN (dense) head hybrid classifier (notebook 05)."""

from __future__ import annotations

import torch
from torch import nn

from ..constants import NUM_CLASSES
from .cnn import CNNEncoder


class ANNHead(nn.Module):
    """Dense layers with batch-norm and dropout, in the style of the ANN baseline."""

    def __init__(
        self,
        in_features: int,
        hidden: tuple[int, ...] = (256, 128),
        dropout: float = 0.5,
        n_classes: int = NUM_CLASSES,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_features
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.BatchNorm1d(h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CNNANNHybrid(nn.Module):
    """MRI -> CNN encoder -> deep feature vector -> ANN head -> tumour class.

    Parameter names are ``encoder.*`` and ``head.net.*``, exactly as saved by notebook 05.
    (The pre-refactor Streamlit app declared the conv layers directly on the hybrid as
    ``features.*``, which did not match these checkpoints.)
    """

    def __init__(self, n_classes: int = NUM_CLASSES, in_ch: int = 1):
        super().__init__()
        self.encoder = CNNEncoder(in_ch=in_ch)
        self.head = ANNHead(self.encoder.out_features, n_classes=n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder(x))
