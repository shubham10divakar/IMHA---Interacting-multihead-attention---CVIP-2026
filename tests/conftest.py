import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")


def _write_images(folder: Path, n: int, color, rng):
    from PIL import Image

    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        arr = np.clip(rng.normal(color, 25, size=(48, 48, 3)), 0, 255).astype("uint8")
        ext = ".JPG" if i % 2 else ".png"  # mixed case / formats like the real datasets
        Image.fromarray(arr).save(folder / f"img_{i}{ext}")


@pytest.fixture(scope="session")
def folder_dataset(tmp_path_factory):
    """root/<class>/<img>, 3 easily separable colour classes (PlantVillage-style)."""
    root = tmp_path_factory.mktemp("folder_ds")
    rng = np.random.default_rng(0)
    for name, color in {"Apple___healthy": (40, 160, 40), "Apple___rust": (180, 90, 20),
                        "Corn___blight": (120, 120, 120)}.items():
        _write_images(root / name, 20, color, rng)
    (root / "Apple___rust" / "notes.txt").write_text("not an image")
    return root


@pytest.fixture(scope="session")
def split_dataset(tmp_path_factory):
    """root/train/<class>, root/test/<class> with one train-only class (PlantDoc-style)."""
    root = tmp_path_factory.mktemp("split_ds")
    rng = np.random.default_rng(1)
    classes = {"leaf a": (40, 160, 40), "leaf b": (180, 90, 20), "leaf c": (30, 30, 200)}
    for name, color in classes.items():
        _write_images(root / "train" / name, 16, color, rng)
        _write_images(root / "test" / name, 5, color, rng)
    _write_images(root / "train" / "train only", 2, (250, 250, 250), rng)
    return root


def tiny_cfg(root, tmp_path, **data):
    from imha.config import load_config

    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["data"].update({"name": "tiny", "root": str(root), "image_size": 64, "batch_size": 8, **data})
    cfg["model"].update({"feature_dim": 32})
    cfg["train"].update({"epochs": 2, "verbose": 0, "jit_compile": False})
    cfg["output"].update({"dir": str(tmp_path / "runs")})
    return cfg
