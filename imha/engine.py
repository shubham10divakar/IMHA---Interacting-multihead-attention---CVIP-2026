"""Training / evaluation engine shared by every script.

A *run directory* contains everything needed to reproduce or re-evaluate a result:

    config.yaml           resolved config
    class_names.json      label index -> class folder name
    split.csv             path, class_name, label, split
    best.weights.h5       weights with the best validation score
    last.weights.h5       weights after the final epoch
    history.json / .csv   per-epoch logs
    accuracy_curve.png, loss_curve.png
    test_metrics.json, test_classification_report.csv, test_confusion_matrix.png,
    test_macro_roc.png, test_per_class_f1.png, test_hard_classes.csv, test_predictions.npz
    summary.json          headline numbers (also used by ablation / sweep / multi-seed scripts)
"""
from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import get_by_dotted, load_yaml, save_config

log = logging.getLogger("imha")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def set_seed(seed: int, deterministic: bool = False):
    import keras
    import tensorflow as tf

    keras.utils.set_random_seed(int(seed))  # python, numpy and tf
    if deterministic:
        tf.config.experimental.enable_op_determinism()


def configure_hardware(cfg: dict):
    import keras
    import tensorflow as tf

    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass
    if get_by_dotted(cfg, "train.mixed_precision", False):
        keras.mixed_precision.set_global_policy("mixed_float16")
    gpus = tf.config.list_physical_devices("GPU")
    log.info("TensorFlow %s | GPUs: %s", tf.__version__, [g.name for g in gpus] or "none (CPU)")


def make_run_dir(cfg: dict) -> Path:
    out = cfg.get("output", {})
    if out.get("run_dir"):  # exact location (used by multi-run studies)
        run_dir = Path(out["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    base = Path(out.get("dir", "runs")) / cfg["data"].get("name", "dataset")
    name = out.get("run_name") or f"{cfg['model'].get('name', 'imha')}-{cfg['model'].get('variant', '')}".rstrip("-")
    if out.get("timestamp", True):
        name = f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir = base / name
    run_dir.mkdir(parents=True, exist_ok=bool(out.get("overwrite", False)) or not out.get("timestamp", True))
    return run_dir


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def prepare_data(cfg: dict, run_dir: Path | None = None):
    from . import data as D

    data_cfg = cfg["data"]
    split_seed = int(data_cfg.get("split_seed", 42))
    df, class_names = D.build_split(data_cfg, split_seed)
    counts = df["split"].value_counts().to_dict()
    log.info("Dataset %s: %d classes | %s", data_cfg.get("name"), len(class_names), counts)
    if run_dir is not None:
        df.to_csv(run_dir / "split.csv", index=False)
        D.summarize_split(df).to_csv(run_dir / "split_summary.csv")
        with open(run_dir / "class_names.json", "w") as f:
            json.dump(class_names, f, indent=2)
    seed = int(cfg.get("seed", 42))
    C = len(class_names)
    ds = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        ds[split] = D.make_dataset(part, C, data_cfg, training=(split == "train"), seed=seed) if len(part) else None
    return df, class_names, ds


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def compile_model(model, cfg: dict, steps_per_epoch: int | None = None):
    import keras

    t = cfg["train"]
    lr = float(t.get("lr", 1e-4))
    sched = t.get("lr_schedule", "constant")
    if sched == "cosine" and steps_per_epoch:
        lr = keras.optimizers.schedules.CosineDecay(lr, decay_steps=steps_per_epoch * int(t["epochs"]),
                                                    warmup_target=None, alpha=float(t.get("min_lr_ratio", 0.01)))
    opt_name = t.get("optimizer", "adam").lower()
    wd = float(t.get("weight_decay", 0.0) or 0.0)
    if opt_name == "adam":
        opt = keras.optimizers.Adam(lr)
    elif opt_name == "adamw":
        opt = keras.optimizers.AdamW(lr, weight_decay=wd or 1e-4)
    elif opt_name == "sgd":
        opt = keras.optimizers.SGD(lr, momentum=0.9, nesterov=True)
    else:
        raise ValueError(f"Unknown optimizer {opt_name}")
    model.compile(
        optimizer=opt,
        loss=keras.losses.CategoricalCrossentropy(from_logits=True, label_smoothing=float(t.get("label_smoothing", 0.0))),
        metrics=["accuracy", keras.metrics.TopKCategoricalAccuracy(k=3, name="top3")],
        jit_compile=t.get("jit_compile", "auto"),
    )
    return model


def _callbacks(cfg: dict, run_dir: Path, has_val: bool):
    import keras

    t = cfg["train"]
    monitor = t.get("monitor", "val_accuracy") if has_val else t.get("monitor", "val_accuracy").replace("val_", "")
    mode = "min" if "loss" in monitor else "max"
    cbs = [
        keras.callbacks.ModelCheckpoint(str(run_dir / "best.weights.h5"), monitor=monitor, mode=mode,
                                        save_best_only=True, save_weights_only=True, verbose=1),
        keras.callbacks.CSVLogger(str(run_dir / "history.csv")),
        keras.callbacks.TerminateOnNaN(),
    ]
    if t.get("early_stopping_patience"):
        cbs.append(keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, restore_best_weights=False,
                                                 patience=int(t["early_stopping_patience"]), verbose=1))
    if t.get("reduce_lr_patience") and t.get("lr_schedule", "constant") == "constant":
        cbs.append(keras.callbacks.ReduceLROnPlateau(monitor=monitor, mode=mode, factor=0.5, verbose=1,
                                                     patience=int(t["reduce_lr_patience"]), min_lr=1e-7))
    if t.get("tensorboard"):
        cbs.append(keras.callbacks.TensorBoard(str(run_dir / "tb")))
    return cbs


def class_weights(df, num_classes: int) -> dict:
    counts = np.bincount(df.loc[df["split"] == "train", "label"], minlength=num_classes).astype(float)
    w = counts.sum() / (num_classes * np.clip(counts, 1, None))
    return {i: float(v) for i, v in enumerate(w)}


# --------------------------------------------------------------------------- #
# Inference helpers
# --------------------------------------------------------------------------- #
def predict_dataset(model, ds):
    """Return (y_true, probs). Labels are read from the dataset stream, so they stay aligned."""
    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def step(x):
        return tf.nn.softmax(tf.cast(model(x, training=False), tf.float32), axis=-1)

    ys, ps = [], []
    for x, y in ds:
        ps.append(step(x).numpy())
        ys.append(np.argmax(y.numpy(), axis=-1))
    return np.concatenate(ys), np.concatenate(ps)


def evaluate_split(model, ds, df_split, class_names, cfg, run_dir: Path, prefix: str) -> dict:
    from . import metrics as M

    y_true, probs = predict_dataset(model, ds)
    if len(y_true) != len(df_split):
        log.warning("%s: %d of %d images could not be decoded and were skipped",
                    prefix, len(df_split) - len(y_true), len(df_split))
    hard = get_by_dotted(cfg, "eval.hard_classes", []) or []
    m = M.save_all(y_true, probs, class_names, run_dir, hard_classes=hard, prefix=prefix)
    log.info("%s | acc %.4f | macro-F1 %.4f | macro-AUC %s", prefix, m["accuracy"], m["macro_f1"],
             f"{m.get('macro_roc_auc', float('nan')):.4f}")
    return m


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def run_experiment(cfg: dict) -> dict:
    """Train, select the best checkpoint on val, evaluate on val + test. Returns summary dict."""
    import keras

    from . import metrics as M
    from .models import build_model, count_params

    setup_logging()
    configure_hardware(cfg)
    set_seed(int(cfg.get("seed", 42)), bool(get_by_dotted(cfg, "train.deterministic", False)))

    run_dir = make_run_dir(cfg)
    save_config(cfg, run_dir / "config.yaml")
    log.info("Run directory: %s", run_dir)

    df, class_names, ds = prepare_data(cfg, run_dir)
    C = len(class_names)
    model = build_model(cfg, C)
    params = count_params(model)
    log.info("Model params: %s", params)

    steps = None
    try:
        steps = int(ds["train"].cardinality().numpy()) if ds["train"] is not None else None
    except Exception:  # noqa: BLE001  (cardinality is unknown after ignore_errors)
        steps = None
    if steps is None or steps < 0:
        n_train = int((df["split"] == "train").sum())
        steps = int(np.ceil(n_train / int(cfg["data"].get("batch_size", 32))))
    compile_model(model, cfg, steps_per_epoch=steps)

    t = cfg["train"]
    cw = class_weights(df, C) if t.get("class_weight") else None
    t0 = time.time()
    hist = model.fit(ds["train"], validation_data=ds["val"], epochs=int(t.get("epochs", 15)),
                     callbacks=_callbacks(cfg, run_dir, ds["val"] is not None), class_weight=cw,
                     shuffle=False,  # the tf.data pipeline already reshuffles every epoch
                     verbose=int(t.get("verbose", 1)))
    train_time = time.time() - t0
    model.save_weights(str(run_dir / "last.weights.h5"))
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    M.plot_history(history, run_dir)

    if t.get("restore_best", True) and (run_dir / "best.weights.h5").exists():
        model.load_weights(str(run_dir / "best.weights.h5"))
        log.info("Restored best checkpoint for evaluation")

    summary = {"run_dir": str(run_dir), "dataset": cfg["data"].get("name"), "num_classes": C,
               "model": cfg["model"].get("name"), "variant": cfg["model"].get("variant"),
               "seed": cfg.get("seed"), "params": params, "train_time_s": round(train_time, 1),
               "epochs_run": len(history.get("loss", []))}
    for split in ("val", "test"):
        if ds[split] is not None:
            summary[split] = evaluate_split(model, ds[split], df[df["split"] == split], class_names, cfg,
                                            run_dir, prefix=split)
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    keras.backend.clear_session()
    return summary


def load_run(run_dir: str | os.PathLike, weights: str = "best"):
    """Rebuild the model of a finished run and load its weights. Returns (model, cfg, class_names)."""
    from .models import build_model

    run_dir = Path(run_dir)
    cfg = load_yaml(run_dir / "config.yaml")
    with open(run_dir / "class_names.json") as f:
        class_names = json.load(f)
    model = build_model(cfg, len(class_names))
    w = run_dir / f"{weights}.weights.h5"
    if not w.exists():
        w = run_dir / "last.weights.h5"
    model.load_weights(str(w))
    return model, cfg, class_names
