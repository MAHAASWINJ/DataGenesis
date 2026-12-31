"""Architectures. Each returns (logits, embedding); the final layer is always ``head``."""

from __future__ import annotations

import torch
from torch import nn
from torchvision.models import efficientnet_b0
from torchvision.models.resnet import BasicBlock

from ..config import TrainConfig


class ResNet18(nn.Module):
    """ResNet-18 with the usual 3x3 stem for small images. ``width=64`` is the standard network."""

    def __init__(self, channels: int, classes: int, width: int = 64) -> None:
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(channels, width, 3, 1, 1, bias=False), nn.BatchNorm2d(width), nn.ReLU(True))
        layers: list[nn.Module] = []
        c = width
        for i in range(4):
            out, stride = width * 2**i, 1 if i == 0 else 2
            down = None if stride == 1 and c == out else nn.Sequential(
                nn.Conv2d(c, out, 1, stride, bias=False), nn.BatchNorm2d(out))
            layers += [BasicBlock(c, out, stride, down), BasicBlock(out, out)]
            c = out
        self.layers = nn.Sequential(*layers)
        self.head = nn.Linear(c, classes)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.layers(self.stem(x)).mean((2, 3))
        return self.head(h), h


class EfficientNet(nn.Module):
    """torchvision EfficientNet-B0 with a stride-1 stem, trained from scratch."""

    def __init__(self, channels: int, classes: int) -> None:
        super().__init__()
        net = efficientnet_b0(weights=None)
        net.features[0][0] = nn.Conv2d(channels, 32, 3, 1, 1, bias=False)  # type: ignore[index]
        self.features = net.features
        self.head = nn.Linear(1280, classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.features(x).mean((2, 3))
        return self.head(h), h


class TinyViT(nn.Module):
    """Small Vision Transformer: patch 4, width 128, 4 blocks, mean pooling."""

    def __init__(self, channels: int, classes: int, size: tuple[int, int], dim: int = 128, depth: int = 4) -> None:
        super().__init__()
        self.patch = nn.Conv2d(channels, dim, 4, 4)
        self.pos = nn.Parameter(torch.randn(1, (size[0] // 4) * (size[1] // 4), dim) * 0.02)
        block = nn.TransformerEncoderLayer(dim, 4, dim * 2, 0.0, "gelu", batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(block, depth, nn.LayerNorm(dim), enable_nested_tensor=False)
        self.head = nn.Linear(dim, classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.blocks(self.patch(x).flatten(2).transpose(1, 2) + self.pos).mean(1)
        return self.head(h), h


def build(cfg: TrainConfig, shape: list[int], classes: int) -> nn.Module:
    h, w, c = shape
    if cfg.arch == "resnet18":
        return ResNet18(c, classes, cfg.width)
    if cfg.arch == "efficientnet_b0":
        return EfficientNet(c, classes)
    return TinyViT(c, classes, (h, w))
