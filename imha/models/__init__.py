"""Model factory."""
from __future__ import annotations

from .imha import VARIANTS, IMHANet  # noqa: F401


def build_model(cfg: dict, num_classes: int):
    """Build (and materialise the weights of) the model described by ``cfg['model']``."""
    import tensorflow as tf

    m = cfg["model"]
    size = int(cfg["data"].get("image_size", 224))
    name = m.get("name", "imha")
    if name == "imha":
        model = IMHANet(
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
            name="imha",
        )
        model(tf.zeros((1, size, size, 3)), training=False)  # build weights
        return model
    if name == "keras_app":
        from .baselines import build_keras_app

        k = m.get("keras_app", {}) or {}
        return build_keras_app(num_classes, size, arch=k.get("arch", "DenseNet201"),
                               weights=k.get("weights", "imagenet"), dropout=float(k.get("dropout", 0.5)),
                               trainable=bool(k.get("trainable", True)))
    raise ValueError(f"Unknown model.name {name!r} (expected 'imha' or 'keras_app')")


def count_params(model) -> dict:
    import numpy as np

    total = int(sum(np.prod(w.shape) for w in model.weights))
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    out = {"total": total, "trainable": trainable}
    bb = getattr(model, "backbone", None)
    if bb is not None:
        out["backbone"] = int(sum(np.prod(w.shape) for w in bb.weights))
        out["head"] = total - out["backbone"]
    return out
