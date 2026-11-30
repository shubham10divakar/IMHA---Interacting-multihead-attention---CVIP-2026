"""Residual-SE multi-scale CNN backbone (paper Eq. 1, ~1.23M parameters).

Four residual stages (32, 64, 128, 256 channels; strides 2, 2, 2, 1). The last stage
uses dilation 2 to enlarge the receptive field without further downsampling.
Stage-2 and stage-3 maps are resized to the stage-4 resolution and concatenated,
giving a 448 x 28 x 28 map for a 224 x 224 input (N = 784 tokens).

Layer hyper-parameters (BatchNorm momentum/eps, Glorot init) follow the Keras defaults
of the original notebook.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

BACKBONE_CHANNELS = 64 + 128 + 256  # channels of the fused multi-scale map


def keras_bn(c: int) -> nn.BatchNorm2d:
    # Keras BatchNormalization(momentum=0.99, epsilon=1e-3) == torch momentum 0.01
    return nn.BatchNorm2d(c, eps=1e-3, momentum=0.01)


def init_keras_(module: nn.Module) -> None:
    """Glorot-uniform weights and zero biases for every Conv/Linear (Keras defaults)."""
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


class SEBlock(nn.Module):
    def __init__(self, filters: int, reduction: int = 16):
        super().__init__()
        self.fc1 = nn.Linear(filters, max(filters // reduction, 1))
        self.fc2 = nn.Linear(max(filters // reduction, 1), filters)

    def forward(self, x):
        s = x.mean(dim=(2, 3))
        s = torch.sigmoid(self.fc2(F.relu(self.fc1(s))))
        return x * s[:, :, None, None]


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, filters: int, stride: int = 1, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, filters, 3, stride=stride, padding=dilation, dilation=dilation)
        self.bn1 = keras_bn(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, padding=dilation, dilation=dilation)
        self.bn2 = keras_bn(filters)
        self.se = SEBlock(filters)
        self.skip = nn.Conv2d(in_ch, filters, 1, stride=stride) if (in_ch != filters or stride != 1) else None

    def forward(self, x):
        identity = x if self.skip is None else self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.se(self.bn2(self.conv2(out)))
        return F.relu(out + identity)


class OptimizedBackbone(nn.Module):
    out_channels = BACKBONE_CHANNELS

    def __init__(self):
        super().__init__()
        self.stage1 = ResidualBlock(3, 32, stride=2)
        self.stage2 = ResidualBlock(32, 64, stride=2)
        self.stage3 = ResidualBlock(64, 128, stride=2)
        self.stage4 = ResidualBlock(128, 256, stride=1, dilation=2)

    def forward(self, x):
        f2 = self.stage2(self.stage1(x))
        f3 = self.stage3(f2)
        f4 = self.stage4(f3)
        size = f4.shape[-2:]
        # tf.image.resize(bilinear) == interpolate(bilinear, align_corners=False, antialias=False)
        f2_up = F.interpolate(f2, size=size, mode="bilinear", align_corners=False)
        f3_up = F.interpolate(f3, size=size, mode="bilinear", align_corners=False)
        return torch.cat([f2_up, f3_up, f4], dim=1)
