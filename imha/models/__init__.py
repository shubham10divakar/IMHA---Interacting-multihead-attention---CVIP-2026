"""Model factory."""
from __future__ import annotations

from .imha import VARIANTS, IMHANet  # noqa: F401


def build_model(cfg: dict, num_classes: int):
    """Build the model described by ``cfg['model']``."""
    m = cfg["model"]
    name = m.get("name", "imha")
    if name == "imha":
        return IMHANet(
            num_classes=num_classes,
            variant=m.get("variant", "full"),
            num_heads=int(m.get("num_heads", 4)),
            num_iterations=int(m.get("num_iterations", 3)),
            feature_dim=int(m.get("feature_dim", 256)),
            temperature=float(m.get("temperature", 1.0)),
            beta=float(m.get("beta", 0.1)),
            lambda_div=float(m.get("lambda_div", 0.05)),
            entropy_reduction=m.get("entropy_reduction", "sum"),
            diversity_reduction=m.get("diversity_reduction", "mean"),
            diversity_on=m.get("diversity_on", "last"),
            dropout=float(m.get("dropout", 0.0)),
            backbone=m.get("backbone"),
        )
    if name in ("torchvision", "keras_app"):  # "keras_app" kept as an alias for old configs
        from .baselines import TorchvisionBaseline

        k = m.get("torchvision") or m.get("keras_app") or {}
        return TorchvisionBaseline(num_classes, arch=k.get("arch", "DenseNet201"), weights=k.get("weights", "imagenet"),
                                   dropout=float(k.get("dropout", 0.5)), trainable=bool(k.get("trainable", True)))
    raise ValueError(f"Unknown model.name {name!r} (expected 'imha' or 'torchvision')")


def count_params(model) -> dict:
    """Parameter counts. ``total`` also includes BatchNorm running statistics, matching
    Keras' ``count_params()`` used for the numbers in the paper."""
    def n(mod, trainable_only=False):
        ps = sum(p.numel() for p in mod.parameters() if p.requires_grad or not trainable_only)
        if not trainable_only:
            ps += sum(b.numel() for name, b in mod.named_buffers()
                      if name.endswith(("running_mean", "running_var")))
        return int(ps)

    out = {"total": n(model), "trainable": n(model, True)}
    bb = getattr(model, "backbone", None)
    if bb is not None:
        out["backbone"] = n(bb)
        out["head"] = out["total"] - out["backbone"]
    return out
