"""ImageNet-pretrained torchvision baselines (DenseNet / ResNet / ConvNeXt / ViT / ...).

Used for the hard-class comparison (paper Table 3). Inputs are RGB in [0, 1] like IMHA;
ImageNet normalisation happens inside the model. The forward pass returns the same dict
as IMHANet (with a zero auxiliary loss) so the training loop is model-agnostic.
"""
from __future__ import annotations

import torch
from torch import nn

# name -> (torchvision constructor, attribute path of the final classifier layer)
_ARCHS = {
    "DenseNet121": ("densenet121", "classifier"),
    "DenseNet169": ("densenet169", "classifier"),
    "DenseNet201": ("densenet201", "classifier"),
    "ResNet50": ("resnet50", "fc"),
    "ResNet101": ("resnet101", "fc"),
    "MobileNetV2": ("mobilenet_v2", "classifier.1"),
    "EfficientNetB0": ("efficientnet_b0", "classifier.1"),
    "ConvNeXtTiny": ("convnext_tiny", "classifier.2"),
    "ConvNeXtSmall": ("convnext_small", "classifier.2"),
    "ViT-B16": ("vit_b_16", "heads.head"),
    "SwinT": ("swin_t", "head"),
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _set_module(root: nn.Module, path: str, new: nn.Module):
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = new
    else:
        setattr(parent, last, new)


def _get_module(root: nn.Module, path: str) -> nn.Module:
    m = root
    for p in path.split("."):
        m = m[int(p)] if p.isdigit() else getattr(m, p)
    return m


class TorchvisionBaseline(nn.Module):
    def __init__(self, num_classes: int, arch: str = "DenseNet201", weights: str | None = "imagenet",
                 dropout: float = 0.5, trainable: bool = True):
        super().__init__()
        import torchvision

        if arch not in _ARCHS:
            raise ValueError(f"Unknown keras_app/torchvision arch {arch!r}; choose from {sorted(_ARCHS)}")
        ctor_name, head_path = _ARCHS[arch]
        w = "DEFAULT" if weights in ("imagenet", "DEFAULT", True) else None
        self.net = getattr(torchvision.models, ctor_name)(weights=w)
        if not trainable:
            for p in self.net.parameters():
                p.requires_grad_(False)
        old = _get_module(self.net, head_path)
        new = nn.Linear(old.in_features, num_classes)
        _set_module(self.net, head_path, nn.Sequential(nn.Dropout(dropout), new) if dropout > 0 else new)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        logits = self.net((x - self.mean) / self.std).float()
        return {"logits": logits, "aux_loss": logits.new_zeros(()), "attentions": [], "entropies": []}


ARCHS = sorted(_ARCHS)
