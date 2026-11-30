"""Resuming interrupted training runs and multi-run studies."""
import copy
import json
from pathlib import Path

import pytest

import imha.engine as engine
from conftest import tiny_cfg
from imha.engine import run_experiment


class Interrupt(Exception):
    pass


def _interrupt_after(monkeypatch, n_epochs):
    """Make training 'crash' right after the n-th epoch checkpoint has been written."""
    real = engine.save_checkpoint
    calls = {"n": 0}

    def wrapper(path, state):
        real(path, state)
        calls["n"] += 1
        if calls["n"] == n_epochs:
            raise Interrupt

    monkeypatch.setattr(engine, "save_checkpoint", wrapper)


def _cfg(root, tmp, epochs=4):
    cfg = tiny_cfg(root, tmp)
    cfg["train"].update({"epochs": epochs, "lr": 1e-3})
    return cfg


def test_interrupted_run_resumes_identically(folder_dataset, tmp_path, monkeypatch):
    ref = run_experiment(_cfg(folder_dataset, tmp_path / "ref"))
    ref_hist = json.loads((Path(ref["run_dir"]) / "history.json").read_text())

    cfg = _cfg(folder_dataset, tmp_path / "res")
    _interrupt_after(monkeypatch, 2)
    with pytest.raises(Interrupt):
        run_experiment(copy.deepcopy(cfg))
    monkeypatch.undo()
    runs = list((tmp_path / "res" / "runs" / "tiny").iterdir())
    assert len(runs) == 1 and (runs[0] / "checkpoint.pt").exists() and not (runs[0] / "summary.json").exists()

    out = run_experiment(copy.deepcopy(cfg))  # same command again -> resumes
    assert out["resumed"] and Path(out["run_dir"]) == runs[0]
    assert out["epochs_run"] == 4
    hist = json.loads((runs[0] / "history.json").read_text())
    for k in ("loss", "accuracy", "val_loss", "val_accuracy"):
        assert hist[k] == pytest.approx(ref_hist[k], rel=1e-4, abs=1e-6), k
    assert out["test"]["accuracy"] == pytest.approx(ref["test"]["accuracy"])
    lines = (runs[0] / "history.csv").read_text().strip().splitlines()
    assert len(lines) == 5 and lines[0].startswith("epoch,")  # header + 4 epochs, no duplicates


def test_changed_config_or_no_resume_starts_fresh(folder_dataset, tmp_path, monkeypatch):
    cfg = _cfg(folder_dataset, tmp_path)
    _interrupt_after(monkeypatch, 1)
    with pytest.raises(Interrupt):
        run_experiment(copy.deepcopy(cfg))
    monkeypatch.undo()
    base = tmp_path / "runs" / "tiny"
    first = next(base.iterdir())

    other = copy.deepcopy(cfg)
    other["train"]["lr"] = 5e-4  # different experiment -> must not continue the old run
    other["output"]["run_name"] = "imha-full"
    s = run_experiment(other)
    assert not s["resumed"] and Path(s["run_dir"]) != first

    fresh = copy.deepcopy(cfg)
    fresh["train"]["resume"] = False
    s = run_experiment(fresh)
    assert not s["resumed"] and Path(s["run_dir"]) != first
    assert (first / "checkpoint.pt").exists() and not (first / "summary.json").exists()  # untouched


def test_extend_finished_run(folder_dataset, tmp_path):
    s = run_experiment(_cfg(folder_dataset, tmp_path, epochs=2))
    cfg = engine.load_yaml(Path(s["run_dir"]) / "config.yaml")
    cfg["train"].update({"resume": s["run_dir"], "epochs": 3})
    s2 = run_experiment(cfg)
    assert s2["resumed"] and s2["run_dir"] == s["run_dir"] and s2["epochs_run"] == 3


def test_finished_run_is_not_resumed(folder_dataset, tmp_path):
    a = run_experiment(_cfg(folder_dataset, tmp_path, epochs=1))
    b = run_experiment(_cfg(folder_dataset, tmp_path, epochs=1))
    assert not b["resumed"] and a["run_dir"] != b["run_dir"]


def test_study_resumes_and_skips_finished_members(split_dataset, tmp_path, monkeypatch):
    from imha.experiments import ablation

    cfg = tiny_cfg(split_dataset, tmp_path, layout="split", split={"train": 0.85, "val": 0.15},
                   drop_classes_missing_in_test=True)
    cfg["train"]["epochs"] = 2

    calls = []
    real_run = engine.run_experiment

    def counting(c):
        calls.append(c["output"]["run_dir"])
        return real_run(c)

    import imha.experiments as E

    monkeypatch.setattr(E, "run_experiment", counting)
    real_ckpt = engine.save_checkpoint
    n = {"saves": 0}

    def crash_in_second_member(path, state):  # member 1: 2 saves; crash on member 2, epoch 1
        real_ckpt(path, state)
        n["saves"] += 1
        if n["saves"] == 3:
            raise Interrupt

    monkeypatch.setattr(engine, "save_checkpoint", crash_in_second_member)
    with pytest.raises(Interrupt):
        ablation(copy.deepcopy(cfg), variants=["baseline", "full"])
    monkeypatch.setattr(engine, "save_checkpoint", real_ckpt)

    study = next((tmp_path / "runs" / "tiny").glob("ablation_*"))
    assert not (study / "DONE").exists()
    calls.clear()
    df = ablation(copy.deepcopy(cfg), variants=["baseline", "full"])
    assert len(df) == 2 and (study / "DONE").exists()
    assert len(list((tmp_path / "runs" / "tiny").glob("ablation_*"))) == 1  # same study folder
    assert [Path(c).name for c in calls] == ["full"]  # baseline was skipped, full resumed
    full = json.loads((study / "runs" / "full" / "summary.json").read_text())
    assert full["resumed"] and full["epochs_run"] == 2
