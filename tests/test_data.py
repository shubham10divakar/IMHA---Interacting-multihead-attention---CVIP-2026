import numpy as np
import pandas as pd

from imha.config import apply_overrides, load_config
from imha.data import build_split, make_dataset, stratified_split
from conftest import ROOT


def test_stratified_split_proportions_and_determinism():
    labels = np.repeat(np.arange(4), [100, 50, 7, 1])
    a = stratified_split(labels, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=3)
    b = stratified_split(labels, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=3)
    assert (a == b).all()
    df = pd.DataFrame({"y": labels, "s": a})
    c = df.groupby(["y", "s"]).size().unstack(fill_value=0)
    assert c.loc[0, "train"] == 80 and c.loc[0, "val"] == 10 and c.loc[0, "test"] == 10
    assert (c["train"] >= 1).all()  # a 1-image class still trains
    assert c.loc[3].sum() == 1


def test_folder_layout(folder_dataset):
    df, names = build_split({"root": str(folder_dataset), "layout": "auto",
                             "split": {"train": 0.7, "val": 0.15, "test": 0.15}}, seed=0)
    assert names == ["Apple___healthy", "Apple___rust", "Corn___blight"]
    assert len(df) == 60  # notes.txt ignored, .JPG picked up
    assert set(df["split"]) == {"train", "val", "test"}
    assert (df.groupby("class_name")["split"].apply(lambda s: (s == "test").sum()) == 3).all()


def test_class_filter(folder_dataset):
    df, names = build_split({"root": str(folder_dataset), "class_filter": "^Apple___"}, seed=0)
    assert names == ["Apple___healthy", "Apple___rust"]


def test_split_layout_carves_val_and_drops_unseen(split_dataset):
    cfg = {"root": str(split_dataset), "layout": "auto", "split": {"train": 0.9, "val": 0.1},
           "drop_classes_missing_in_test": True}
    df, names = build_split(cfg, seed=0)
    assert names == ["leaf a", "leaf b", "leaf c"]
    assert (df["split"] == "test").sum() == 15
    assert (df["split"] == "val").sum() > 0
    df2, names2 = build_split({**cfg, "drop_classes_missing_in_test": False}, seed=0)
    assert "train only" in names2


def test_split_file_reuse(folder_dataset, tmp_path):
    df, _ = build_split({"root": str(folder_dataset)}, seed=0)
    p = tmp_path / "split.csv"
    df.to_csv(p, index=False)
    df2, _ = build_split({"root": "does/not/matter", "split_file": str(p)}, seed=123)
    assert df["path"].tolist() == df2["path"].tolist() and df["split"].tolist() == df2["split"].tolist()


def test_dataset_batches(folder_dataset):
    df, names = build_split({"root": str(folder_dataset)}, seed=0)
    dcfg = {"image_size": 32, "batch_size": 4, "num_workers": 0, "augment": {"rotation_deg": 20, "zoom": 0.2}}
    x, y = next(iter(make_dataset(df[df.split == "train"], len(names), dcfg, training=True, seed=0)))
    assert x.shape == (4, 3, 32, 32) and y.shape == (4,)
    assert 0.0 <= float(x.min()) and float(x.max()) <= 1.0
    # eval pipeline: no augmentation, deterministic order, labels aligned with the manifest
    part = df[df.split == "test"]
    ys = np.concatenate([b[1].numpy() for b in make_dataset(part, len(names), dcfg, False, 0)])
    assert ys.tolist() == part["label"].tolist()


def test_config_inheritance_and_overrides():
    cfg = load_config(ROOT / "configs" / "plantdoc.yaml", ["train.epochs=3", "model.temperature=0.5", "train.lr=1e-3"])
    assert cfg["data"]["name"] == "plantdoc" and cfg["data"]["layout"] == "split"
    assert cfg["model"]["num_heads"] == 4  # inherited from default.yaml
    assert cfg["train"]["epochs"] == 3 and cfg["model"]["temperature"] == 0.5
    assert isinstance(cfg["train"]["lr"], float) and cfg["train"]["lr"] == 1e-3
    assert apply_overrides({}, ["a.b=[1, 2]"]) == {"a": {"b": [1, 2]}}


def test_unreadable_image_is_skipped(folder_dataset, tmp_path):
    df, names = build_split({"root": str(folder_dataset)}, seed=0)
    part = df[df.split == "test"].copy()
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not a jpeg")
    part = pd.concat([part, part.iloc[[0]].assign(path=str(bad))], ignore_index=True)
    dcfg = {"image_size": 32, "batch_size": 4, "num_workers": 0}
    ys = np.concatenate([b[1].numpy() for b in make_dataset(part, len(names), dcfg, False, 0)])
    assert ys.tolist() == part["label"].tolist()[:-1]  # broken file dropped, the rest aligned


def test_long_windows_paths_fail_loudly(folder_dataset, monkeypatch):
    """Paths over MAX_PATH used to be skipped silently on Windows; now they raise."""
    import sys

    import pytest

    import imha.data as D

    if sys.platform != "win32":
        pytest.skip("Windows-only check")
    monkeypatch.setattr(D, "WINDOWS_MAX_PATH", 10)
    monkeypatch.setitem(sys.modules, "winreg", None)  # behave as if long paths are disabled
    with pytest.raises(RuntimeError, match="longer than"):
        build_split({"root": str(folder_dataset)}, seed=0)
