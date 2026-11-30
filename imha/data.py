"""Dataset discovery, reproducible stratified splitting and tf.data pipelines.

Supported on-disk layouts (``data.layout``):

* ``folder`` - ``root/<class>/<image>`` (PlantVillage ``raw/color``). A stratified
  train/val/test split is generated with ``data.split_seed``.
* ``split``  - ``root/train/<class>/...`` plus optional ``root/{val,valid,validation}``
  and ``root/test`` (PlantDoc). Missing val/test subsets are carved out of train.
* ``auto``   - ``split`` if ``root/train`` exists, otherwise ``folder``.
* ``manifest`` - a CSV given by ``data.manifest`` with columns ``path,label[,split]``.

The resolved split is written to ``<run_dir>/split.csv`` so every result can be
traced back to the exact images it was computed on. Passing ``data.split_file``
re-uses an existing split (used by multi-seed / ablation runs).
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
VAL_DIR_NAMES = ("val", "valid", "validation")
TEST_DIR_NAMES = ("test", "testing")


# --------------------------------------------------------------------------- #
# Discovery
# --------------------------------------------------------------------------- #
def _list_class_dir(root: Path) -> list[tuple[str, str]]:
    items = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.rglob("*")):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                items.append((str(f), cls_dir.name))
    return items


def _find_subdir(root: Path, names: tuple[str, ...]) -> Path | None:
    for n in names:
        for cand in (root / n, root / n.capitalize(), root / n.upper()):
            if cand.is_dir():
                return cand
    return None


def discover(data_cfg: dict) -> pd.DataFrame:
    """Return a DataFrame with columns ``path, class_name`` and optionally ``split``."""
    layout = data_cfg.get("layout", "auto")
    if layout == "manifest" or data_cfg.get("manifest"):
        df = pd.read_csv(data_cfg["manifest"])
        df = df.rename(columns={"label": "class_name"})
        base = Path(data_cfg.get("root") or ".")
        df["path"] = [str(p if Path(p).is_absolute() else base / p) for p in df["path"]]
        return df

    root = Path(data_cfg["root"]).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(
            f"Dataset root not found: {root}\n"
            "Download the data (see scripts/download_data.sh) or override with --set data.root=..."
        )
    train_dir = _find_subdir(root, ("train", "training"))
    if layout == "auto":
        layout = "split" if train_dir is not None else "folder"

    if layout == "folder":
        df = pd.DataFrame(_list_class_dir(root), columns=["path", "class_name"])
    elif layout == "split":
        if train_dir is None:
            raise FileNotFoundError(f"layout=split but no train/ directory in {root}")
        frames = [pd.DataFrame(_list_class_dir(train_dir), columns=["path", "class_name"]).assign(split="train")]
        val_dir, test_dir = _find_subdir(root, VAL_DIR_NAMES), _find_subdir(root, TEST_DIR_NAMES)
        if val_dir is not None:
            frames.append(pd.DataFrame(_list_class_dir(val_dir), columns=["path", "class_name"]).assign(split="val"))
        if test_dir is not None:
            frames.append(pd.DataFrame(_list_class_dir(test_dir), columns=["path", "class_name"]).assign(split="test"))
        df = pd.concat(frames, ignore_index=True)
    else:
        raise ValueError(f"Unknown data.layout: {layout}")

    if df.empty:
        raise RuntimeError(f"No images found under {root} (layout={layout})")
    return df


def filter_classes(df: pd.DataFrame, data_cfg: dict) -> pd.DataFrame:
    pattern = data_cfg.get("class_filter")
    if pattern:
        keep = df["class_name"].str.contains(pattern, regex=True, flags=re.IGNORECASE)
        df = df[keep]
        if df.empty:
            raise RuntimeError(f"class_filter {pattern!r} removed every class")
    exclude = data_cfg.get("exclude_classes") or []
    if exclude:
        df = df[~df["class_name"].isin(exclude)]
    min_n = int(data_cfg.get("min_images_per_class") or 1)
    if min_n > 1:
        train_like = df[df["split"] == "train"] if "split" in df else df
        counts = train_like["class_name"].value_counts()
        drop = counts[counts < min_n].index.tolist()
        if drop:
            log.warning("Dropping %d classes with < %d training images: %s", len(drop), min_n, drop)
            df = df[~df["class_name"].isin(drop)]
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def stratified_split(labels: np.ndarray, fractions: dict, seed: int) -> np.ndarray:
    """Per-class shuffle-and-cut split. Robust to tiny classes (never empties train)."""
    names = [k for k in ("train", "val", "test") if fractions.get(k, 0) > 0]
    fr = np.array([float(fractions[k]) for k in names])
    fr = fr / fr.sum()
    rng = np.random.default_rng(seed)
    out = np.empty(len(labels), dtype=object)
    for cls in np.unique(labels):
        idx = np.flatnonzero(labels == cls)
        rng.shuffle(idx)
        n = len(idx)
        counts = np.floor(fr * n).astype(int)
        # distribute the remainder to the subsets with the largest fractional parts
        rem = n - counts.sum()
        order = np.argsort(-(fr * n - counts))
        counts[order[:rem]] += 1
        # guarantee at least one training image; give val/test one each if n allows
        if counts[0] == 0:
            donor = int(np.argmax(counts))
            counts[donor] -= 1
            counts[0] += 1
        start = 0
        for name, c in zip(names, counts):
            out[idx[start:start + c]] = name
            start += c
    return out


def build_split(data_cfg: dict, seed: int) -> tuple[pd.DataFrame, list[str]]:
    """Discover, filter and split. Returns (df[path,class_name,label,split], class_names)."""
    split_file = data_cfg.get("split_file")
    if split_file and Path(split_file).is_file():
        df = pd.read_csv(split_file)
        log.info("Re-using split from %s", split_file)
    else:
        df = filter_classes(discover(data_cfg), data_cfg)
        fr = data_cfg.get("split", {"train": 0.8, "val": 0.1, "test": 0.1})
        if "split" not in df.columns:
            df["split"] = stratified_split(df["class_name"].to_numpy(), fr, seed)
        else:
            # pre-split dataset (e.g. PlantDoc): carve missing subsets from train
            df["split"] = df["split"].fillna("train")
            have = set(df["split"].unique())
            need = {k: fr.get(k, 0) for k in ("val", "test") if k not in have and fr.get(k, 0) > 0}
            if need:
                tr = df["split"] == "train"
                sub_fr = {"train": fr.get("train", 0.8), **need}
                df.loc[tr, "split"] = stratified_split(df.loc[tr, "class_name"].to_numpy(), sub_fr, seed)

    if data_cfg.get("drop_classes_missing_in_test") and (df["split"] == "test").any():
        in_test = set(df.loc[df["split"] == "test", "class_name"])
        drop = sorted(set(df["class_name"]) - in_test)
        if drop:
            log.warning("Dropping %d classes with no test images: %s", len(drop), drop)
            df = df[df["class_name"].isin(in_test)]

    class_names = sorted(df.loc[df["split"] == "train", "class_name"].unique().tolist())
    unknown = ~df["class_name"].isin(class_names)
    if unknown.any():
        log.warning("Dropping %d val/test images whose class has no training images: %s",
                    int(unknown.sum()), sorted(df.loc[unknown, "class_name"].unique()))
        df = df[~unknown].reset_index(drop=True)
    lut = {c: i for i, c in enumerate(class_names)}
    df["label"] = df["class_name"].map(lut).astype(int)
    for s in ("val", "test"):
        missing = set(class_names) - set(df.loc[df["split"] == s, "class_name"])
        if missing and (df["split"] == s).any():
            log.warning("%d classes have no %s images: %s", len(missing), s, sorted(missing))
    return df[["path", "class_name", "label", "split"]], class_names


def summarize_split(df: pd.DataFrame) -> pd.DataFrame:
    return df.pivot_table(index="class_name", columns="split", values="path", aggfunc="count", fill_value=0)


# --------------------------------------------------------------------------- #
# tf.data
# --------------------------------------------------------------------------- #
def _augmenter(aug_cfg: dict, seed: int):
    import keras

    layers = []
    if aug_cfg.get("hflip"):
        layers.append(keras.layers.RandomFlip("horizontal", seed=seed))
    if aug_cfg.get("vflip"):
        layers.append(keras.layers.RandomFlip("vertical", seed=seed))
    rot = float(aug_cfg.get("rotation_deg", 0) or 0)
    if rot > 0:  # ImageDataGenerator(rotation_range=20) == +/-20 degrees
        layers.append(keras.layers.RandomRotation(rot / 360.0, fill_mode="nearest", seed=seed))
    zoom = float(aug_cfg.get("zoom", 0) or 0)
    if zoom > 0:  # ImageDataGenerator(zoom_range=0.2) == scale in [0.8, 1.2]
        layers.append(keras.layers.RandomZoom((-zoom, zoom), fill_mode="nearest", seed=seed))
    if aug_cfg.get("brightness"):
        layers.append(keras.layers.RandomBrightness(float(aug_cfg["brightness"]), value_range=(0, 1), seed=seed))
    if aug_cfg.get("contrast"):
        layers.append(keras.layers.RandomContrast(float(aug_cfg["contrast"]), seed=seed))
    if not layers:
        return None
    return keras.Sequential(layers, name="augment")


def load_image(path, image_size: int):
    import tensorflow as tf

    raw = tf.io.read_file(path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, (image_size, image_size), method="bilinear")
    img = tf.cast(img, tf.float32) / 255.0  # model inputs are always RGB in [0, 1]
    img.set_shape((image_size, image_size, 3))
    return img


def make_dataset(df: pd.DataFrame, num_classes: int, data_cfg: dict, training: bool, seed: int):
    import tensorflow as tf

    size = int(data_cfg.get("image_size", 224))
    bs = int(data_cfg.get("batch_size", 32))
    paths = df["path"].astype(str).to_numpy()
    labels = df["label"].to_numpy().astype(np.int32)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(lambda p, y: (load_image(p, size), tf.one_hot(y, num_classes)),
                num_parallel_calls=tf.data.AUTOTUNE, deterministic=not training)
    # A corrupt file should not kill a 3h run. Labels travel with images, so dropping a
    # sample never misaligns evaluation. evaluate.py warns if fewer samples come back
    # than were listed; run `scripts/prepare_data.py --verify` to find the culprits.
    ds = ds.ignore_errors()
    if data_cfg.get("cache"):
        ds = ds.cache(data_cfg["cache"] if isinstance(data_cfg["cache"], str) else "")
    ds = ds.batch(bs, drop_remainder=False)
    if training:
        aug = _augmenter(data_cfg.get("augment") or {}, seed)
        if aug is not None:
            ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def verify_images(paths, max_workers: int = 8) -> list[str]:
    """Return paths PIL cannot open. Used by scripts/prepare_data.py."""
    from concurrent.futures import ThreadPoolExecutor

    from PIL import Image

    def bad(p):
        try:
            with Image.open(p) as im:
                im.verify()
            return None
        except Exception:  # noqa: BLE001
            return p

    with ThreadPoolExecutor(max_workers) as ex:
        return [p for p in ex.map(bad, paths) if p]
