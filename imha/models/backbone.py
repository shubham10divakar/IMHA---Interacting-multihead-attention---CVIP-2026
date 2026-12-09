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


# --------------------------------------------------------------------------- #
# ImageNet-pretrained torchvision backbones (optional replacement for the CNN above)
# --------------------------------------------------------------------------- #
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

# name -> (torchvision constructor, nodes at strides 8 / 16 / 32). The three maps are resized to
# the stride-8 resolution and concatenated, so a 224 x 224 input again gives 28 x 28 = 784 tokens.
PRETRAINED_BACKBONES = {
    "ResNet18": ("resnet18", ("layer2", "layer3", "layer4")),
    "ResNet34": ("resnet34", ("layer2", "layer3", "layer4")),
    "ResNet50": ("resnet50", ("layer2", "layer3", "layer4")),
    "ResNet101": ("resnet101", ("layer2", "layer3", "layer4")),
    "DenseNet121": ("densenet121", ("features.denseblock2", "features.denseblock3", "features.norm5")),
    "DenseNet169": ("densenet169", ("features.denseblock2", "features.denseblock3", "features.norm5")),
    "DenseNet201": ("densenet201", ("features.denseblock2", "features.denseblock3", "features.norm5")),
    "MobileNetV2": ("mobilenet_v2", ("features.6", "features.13", "features.18")),
    "EfficientNetB0": ("efficientnet_b0", ("features.3", "features.5", "features.7")),
    "ConvNeXtTiny": ("convnext_tiny", ("features.3", "features.5", "features.7")),
    "ConvNeXtSmall": ("convnext_small", ("features.3", "features.5", "features.7")),
}


class PretrainedBackbone(nn.Module):
    """torchvision CNN (ImageNet weights by default) with the same multi-scale fusion as
    OptimizedBackbone. Inputs are RGB in [0, 1]; ImageNet normalisation happens here."""

    def __init__(self, arch: str = "ResNet50", weights: str | None = "imagenet", trainable: bool = True):
        super().__init__()
        import torchvision
        from torchvision.models.feature_extraction import create_feature_extractor

        if arch not in PRETRAINED_BACKBONES:
            raise ValueError(f"Unknown backbone arch {arch!r}; choose 'custom' or one of {sorted(PRETRAINED_BACKBONES)}")
        ctor, nodes = PRETRAINED_BACKBONES[arch]
        w = "DEFAULT" if weights in ("imagenet", "DEFAULT", True) else None
        self.arch, self.pretrained = arch, w is not None
        net = getattr(torchvision.models, ctor)(weights=w)
        self.body = create_feature_extractor(net, return_nodes={n: str(i) for i, n in enumerate(nodes)})
        if not trainable:
            for p in self.body.parameters():
                p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.body.eval()
        with torch.no_grad():
            self.out_channels = sum(f.shape[1] for f in self.body(torch.zeros(1, 3, 64, 64)).values())
        self.body.train()

    def forward(self, x):
        feats = list(self.body((x - self.mean) / self.std).values())
        size = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=False) for f in feats[1:]]
        return torch.cat(feats, dim=1)


def build_backbone(arch: str = "custom", weights: str | None = "imagenet", trainable: bool = True) -> nn.Module:
    """'custom' = the paper's Residual-SE CNN (trained from scratch); otherwise a torchvision arch."""
    if arch in (None, "custom"):
        return OptimizedBackbone()
    return PretrainedBackbone(arch, weights=weights, trainable=trainable)
