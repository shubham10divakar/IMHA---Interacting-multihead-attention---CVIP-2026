"""Dataset discovery, reproducible stratified splitting and PyTorch data loaders.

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
WINDOWS_MAX_PATH = 260


def _list_class_dir(root: Path) -> list[tuple[str, str]]:
    """List images by name with os.walk. Unlike Path.is_file(), this does not silently skip
    files whose full path exceeds the Windows 260-character limit; those are caught below."""
    import os

    items = []
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for dirpath, _, files in os.walk(cls_dir, followlinks=True):
            for name in sorted(files):
                if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                    items.append((os.path.join(dirpath, name), cls_dir.name))
    items.sort()
    _check_path_lengths([p for p, _ in items])
    return items


def _check_path_lengths(paths: list[str]) -> None:
    import os
    import sys

    if sys.platform != "win32" or not paths:
        return
    try:
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\FileSystem") as k:
            if winreg.QueryValueEx(k, "LongPathsEnabled")[0] == 1:
                return
    except (OSError, ImportError):
        pass
    too_long = [p for p in paths if len(os.path.abspath(p)) >= WINDOWS_MAX_PATH]
    if too_long:
        raise RuntimeError(
            f"{len(too_long)} of {len(paths)} image paths are longer than {WINDOWS_MAX_PATH - 1} characters, which "
            f"Windows cannot open while long paths are disabled (e.g. {too_long[0]!r}). Point data.root at a "
            "shorter location, or enable long paths: "
            "https://learn.microsoft.com/windows/win32/fileio/maximum-file-path-limitation")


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
# PyTorch Dataset / DataLoader
# --------------------------------------------------------------------------- #
def build_transform(data_cfg: dict, training: bool):
    """PIL image -> float tensor (3,H,W) in [0, 1]. Augmentation only for training.

    Mirrors ImageDataGenerator(rotation_range=20, zoom_range=0.2): rotation in [-20, 20] deg
    and isotropic scale in [0.8, 1.2]. Out-of-image pixels are filled with black.
    """
    from torchvision import transforms as T

    size = int(data_cfg.get("image_size", 224))
    ops = [T.Resize((size, size), interpolation=T.InterpolationMode.BILINEAR, antialias=True)]
    if training:
        aug = data_cfg.get("augment") or {}
        if aug.get("hflip"):
            ops.append(T.RandomHorizontalFlip())
        if aug.get("vflip"):
            ops.append(T.RandomVerticalFlip())
        rot, zoom = float(aug.get("rotation_deg", 0) or 0), float(aug.get("zoom", 0) or 0)
        if rot > 0 or zoom > 0:
            ops.append(T.RandomAffine(degrees=rot, scale=(1 - zoom, 1 + zoom) if zoom > 0 else None,
                                      interpolation=T.InterpolationMode.BILINEAR))
        if aug.get("brightness") or aug.get("contrast"):
            ops.append(T.ColorJitter(brightness=float(aug.get("brightness") or 0),
                                     contrast=float(aug.get("contrast") or 0)))
    ops.append(T.ToTensor())
    return T.Compose(ops)


def load_image(path, image_size: int):
    """Load one image exactly like the evaluation pipeline: RGB, resized, (3,H,W) in [0, 1]."""
    from PIL import Image

    with Image.open(path) as im:
        return build_transform({"image_size": image_size}, training=False)(im.convert("RGB"))


class ImageDataset:
    """(image, label) pairs from a split DataFrame. Unreadable files yield None and are
    dropped by `collate_skip_none`, so labels always stay aligned with their images."""

    def __init__(self, df: pd.DataFrame, transform):
        self.paths = df["path"].astype(str).tolist()
        self.labels = df["label"].astype(int).tolist()
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        from PIL import Image

        try:
            with Image.open(self.paths[i]) as im:
                x = self.transform(im.convert("RGB"))
        except Exception as e:  # noqa: BLE001
            log.warning("Skipping unreadable image %s (%s)", self.paths[i], e)
            return None
        return x, self.labels[i]


def collate_skip_none(batch):
    import torch

    batch = [b for b in batch if b is not None]
    if not batch:
        return torch.empty(0, 3, 1, 1), torch.empty(0, dtype=torch.long)
    xs, ys = zip(*batch)
    return torch.stack(xs), torch.tensor(ys, dtype=torch.long)


def _worker_init(worker_id):
    import random

    import torch

    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def make_dataset(df: pd.DataFrame, num_classes: int, data_cfg: dict, training: bool, seed: int):
    """Return a DataLoader yielding (x: float (B,3,H,W) in [0,1], y: long (B,))."""
    import os

    import torch
    from torch.utils.data import DataLoader

    workers = data_cfg.get("num_workers")
    if workers is None or workers == "auto":
        workers = min(8, os.cpu_count() or 1)
    workers = int(workers)
    g = torch.Generator()
    g.manual_seed(int(seed))
    bs = int(data_cfg.get("batch_size", 32)) if training else int(data_cfg.get("eval_batch_size") or
                                                                    data_cfg.get("batch_size", 32))
    return DataLoader(
        ImageDataset(df, build_transform(data_cfg, training)),
        batch_size=bs,
        shuffle=training,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        worker_init_fn=_worker_init,
        generator=g,
        collate_fn=collate_skip_none,
        drop_last=False,
    )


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
