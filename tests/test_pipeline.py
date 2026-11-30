"""End-to-end: train -> checkpoint -> evaluate -> reload -> attention maps -> ablation study."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from conftest import ROOT, tiny_cfg
from imha.analysis import attention_maps, head_similarity, load_images
from imha.engine import load_run, run_experiment

EXPECTED_FILES = ["config.yaml", "class_names.json", "split.csv", "best.pt", "last.pt",
                  "history.json", "accuracy_curve.png", "loss_curve.png", "summary.json", "test_metrics.json",
                  "test_confusion_matrix.png", "test_macro_roc.png", "test_per_class_f1.png",
                  "test_classification_report.csv", "test_hard_classes.csv", "test_predictions.npz"]


@pytest.fixture(scope="module")
def trained_run(folder_dataset, tmp_path_factory):
    cfg = tiny_cfg(folder_dataset, tmp_path_factory.mktemp("e2e"))
    cfg["eval"]["hard_classes"] = ["rust"]
    cfg["train"]["epochs"] = 4
    cfg["train"]["lr"] = 1e-3
    return run_experiment(cfg)


def test_run_outputs(trained_run):
    run = Path(trained_run["run_dir"])
    for f in EXPECTED_FILES:
        assert (run / f).exists(), f
    hist = json.loads((run / "history.json").read_text())
    assert {"loss", "accuracy", "val_loss", "val_accuracy", "ent_loss", "div_loss"} <= set(hist)
    assert trained_run["test"]["n_samples"] == 6  # 10% of 3 x 20 images
    assert trained_run["params"]["total"] > 0


def test_learns_separable_colours(trained_run):
    assert trained_run["test"]["accuracy"] >= 0.66


def test_reload_reproduces_metrics(trained_run):
    from imha.data import make_dataset
    from imha.engine import predict_dataset

    run = Path(trained_run["run_dir"])
    model, cfg, names = load_run(run, device="cpu")
    df = pd.read_csv(run / "split.csv")
    y, p = predict_dataset(model, make_dataset(df[df.split == "test"], len(names), cfg["data"], False, 0))
    assert (p.argmax(1) == y).mean() == pytest.approx(trained_run["test"]["accuracy"])


def test_attention_maps(trained_run):
    run = Path(trained_run["run_dir"])
    model, cfg, _ = load_run(run, device="cpu")
    df = pd.read_csv(run / "split.csv")
    x = load_images(df["path"].head(3), cfg["data"]["image_size"])
    maps = attention_maps(model, x)
    assert len(maps["attentions"]) == 3 and maps["attentions"][0].shape == (3, 4, 8, 8)
    assert head_similarity(maps["attentions"][-1]).shape == (4, 4)


def test_cli_scripts(trained_run):
    run = trained_run["run_dir"]
    img = pd.read_csv(Path(run) / "split.csv")["path"].iloc[0]
    for args in (["evaluate.py", "--run", run], ["predict.py", "--run", run, img],
                 ["visualize_attention.py", "--run", run, "--n", "2"]):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / args[0]), *args[1:]],
                           capture_output=True, text=True, cwd=ROOT)
        assert r.returncode == 0, r.stderr[-2000:]
    assert any((Path(run) / "attention").glob("*.png"))


def test_ablation_study(split_dataset, tmp_path):
    from imha.experiments import ablation

    cfg = tiny_cfg(split_dataset, tmp_path, layout="split", split={"train": 0.85, "val": 0.15},
                   drop_classes_missing_in_test=True)
    cfg["train"]["epochs"] = 1
    df = ablation(cfg, variants=["baseline", "mha", "full"])
    assert len(df) == 3 and df["macro_f1"].notna().all()
    study = Path(df["run_dir"].iloc[0]).parents[1]
    assert (study / "ablation.csv").exists() and (study / "split.csv").exists()
    # every run in the study used the same frozen split
    splits = [pd.read_csv(Path(r) / "split.csv") for r in df["run_dir"]]
    assert all(s.equals(splits[0]) for s in splits)
