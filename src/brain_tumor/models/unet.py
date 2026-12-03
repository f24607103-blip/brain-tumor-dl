"""U-Net segmentation models: from-scratch (notebook 06) and ResNet34 encoder (notebook 07)."""

from __future__ import annotations

import torch
import torchvision.models as tvm
from torch import nn

from ..constants import IMAGENET_MEAN, IMAGENET_STD


def double_conv(cin: int, cout: int) -> nn.Sequential:
    """Two 3x3 conv-BN-ReLU layers (no pooling)."""
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Standard 4-level U-Net. Outputs one *logit* per pixel (apply ``sigmoid`` outside).

    Input height/width must be divisible by 16.
    """

    def __init__(self, in_ch: int = 1, out_ch: int = 1, widths: tuple[int, ...] = (32, 64, 128, 256, 512)):
        super().__init__()
        w1, w2, w3, w4, w5 = widths
        self.enc1, self.enc2 = double_conv(in_ch, w1), double_conv(w1, w2)
        self.enc3, self.enc4 = double_conv(w2, w3), double_conv(w3, w4)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(w4, w5)
        self.up4 = nn.ConvTranspose2d(w5, w4, 2, stride=2)
        self.dec4 = double_conv(w5, w4)
        self.up3 = nn.ConvTranspose2d(w4, w3, 2, stride=2)
        self.dec3 = double_conv(w4, w3)
        self.up2 = nn.ConvTranspose2d(w3, w2, 2, stride=2)
        self.dec2 = double_conv(w3, w2)
        self.up1 = nn.ConvTranspose2d(w2, w1, 2, stride=2)
        self.dec1 = double_conv(w2, w1)
        self.out = nn.Conv2d(w1, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out(d1)  # logits


class DecoderBlock(nn.Module):
    """Upsample by 2 (transposed conv), optionally concatenate a skip tensor, then double-conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = double_conv(out_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNetUNet(nn.Module):
    """U-Net with a ResNet34 encoder (ImageNet weights optional).

    Expects **3-channel** input in ``[-1, 1]`` (grayscale repeated), converted to ImageNet
    normalisation internally. Outputs one logit per pixel at the input resolution.
    """

    def __init__(self, out_ch: int = 1, pretrained: bool = True):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        try:
            backbone = tvm.resnet34(weights=tvm.ResNet34_Weights.DEFAULT if pretrained else None)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(
                    f"Could not load pretrained ResNet34 weights ({exc}). Check your internet "
                    "connection, or use pretrained=False and load a checkpoint."
                ) from exc
            raise
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # /2,  64 ch
        self.pool = backbone.maxpool  # /4
        self.layer1 = backbone.layer1  # /4,  64 ch
        self.layer2 = backbone.layer2  # /8,  128 ch
        self.layer3 = backbone.layer3  # /16, 256 ch
        self.layer4 = backbone.layer4  # /32, 512 ch
        self.encoder_modules = [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]

        self.dec4 = DecoderBlock(512, 256, 256)  # /32 -> /16
        self.dec3 = DecoderBlock(256, 128, 128)  # /16 -> /8
        self.dec2 = DecoderBlock(128, 64, 64)  # /8  -> /4
        self.dec1 = DecoderBlock(64, 64, 32)  # /4  -> /2
        self.dec0 = DecoderBlock(32, 0, 16)  # /2  -> /1 (no skip)
        self.out = nn.Conv2d(16, out_ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] != 3:
            raise ValueError(f"ResNetUNet expects 3-channel input, got {x.shape[1]} channel(s)")
        x = ((x + 1) / 2 - self.mean) / self.std
        s0 = self.stem(x)
        p0 = self.pool(s0)
        e1 = self.layer1(p0)
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)
        d4 = self.dec4(e4, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, s0)
        d0 = self.dec0(d1, None)
        return self.out(d0)

    def set_encoder_trainable(self, trainable: bool) -> None:
        """Freeze/unfreeze the pretrained encoder; the decoder always stays trainable."""
        for m in self.encoder_modules:
            for p in m.parameters():
                p.requires_grad = trainable
