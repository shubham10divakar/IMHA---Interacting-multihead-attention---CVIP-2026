"""Multi-run studies from the paper: ablation (Table 1), sensitivity (Fig. 5), multi-seed (Table 5).

Every study first freezes one data split (``<study_dir>/split.csv``) and passes it to all of
its runs, so differences between runs come from the model, not from the split.

Studies are resumable: re-running the same command reuses the latest unfinished study folder
(one without a DONE file), skips child runs that already finished and resumes the interrupted one.
"""
from __future__ import annotations

import copy
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

from .config import load_yaml, save_config, set_by_dotted
from .engine import _comparable, run_experiment, setup_logging

log = logging.getLogger("imha")

ABLATION_ROWS = [
    ("baseline", "Baseline CNN backbone", "-", "-", "-"),
    ("mha", "+ Standard multi-head aggregation", "-", "-", "-"),
    ("entropy", "+ Entropy-guided weighting", "Y", "-", "-"),
    ("iterative", "+ Iterative refinement", "Y", "Y", "-"),
    ("full", "+ Diversity regularisation (full IMHA)", "Y", "Y", "Y"),
]
SENSITIVITY_GRID = {"temperature": [0.1, 0.5, 1.0, 2.0, 5.0], "num_iterations": [1, 2, 3, 4, 5],
                    "num_heads": [2, 4, 6, 8]}


def study_dir(cfg: dict, study: str, request: dict | None = None) -> Path:
    """Latest unfinished study of this kind with the same config + arguments, else a new folder."""
    base = Path(cfg.get("output", {}).get("dir", "runs")) / cfg["data"].get("name", "dataset")
    req = {"config": _comparable(cfg), "args": request or {}}
    if base.is_dir() and cfg.get("train", {}).get("resume", "auto") not in (False, "false", "no", "never"):
        old = sorted((d for d in base.glob(f"{study}_*") if d.is_dir()), key=lambda d: d.stat().st_mtime, reverse=True)
        for d in old:
            if (d / "DONE").exists() or not (d / "request.yaml").exists():
                continue
            if load_yaml(d / "request.yaml") == req:
                log.info("Resuming %s study in %s", study, d)
                return d
    d = base / f"{study}_{datetime.now():%Y%m%d-%H%M%S}"
    d.mkdir(parents=True, exist_ok=False)
    save_config(req, d / "request.yaml")
    return d


def _run(child_cfg: dict) -> dict:
    """Run one study member, or load its result if it already finished."""
    done = Path(child_cfg["output"]["run_dir"]) / "summary.json"
    if done.exists():
        log.info("Already finished, skipping: %s", done.parent)
        return json.loads(done.read_text())
    return run_experiment(child_cfg)


def _finish(out_dir: Path) -> None:
    (out_dir / "DONE").write_text(datetime.now().isoformat())


def freeze_split(cfg: dict, out_dir: Path) -> dict:
    from .data import build_split

    cfg = copy.deepcopy(cfg)
    if (out_dir / "split.csv").exists() and not cfg["data"].get("split_file"):  # resumed study
        cfg["data"]["split_file"] = str(out_dir / "split.csv")
    if not cfg["data"].get("split_file"):
        df, _ = build_split(cfg["data"], int(cfg["data"].get("split_seed", 42)))
        path = out_dir / "split.csv"
        df.to_csv(path, index=False)
        cfg["data"]["split_file"] = str(path)
    return cfg


def _child(cfg: dict, out_dir: Path, run_name: str, **overrides) -> dict:
    c = copy.deepcopy(cfg)
    for k, v in overrides.items():
        set_by_dotted(c, k, v)
    c.setdefault("output", {})["run_dir"] = str(out_dir / "runs" / run_name.replace("=", "-"))
    return c


def _row(summary: dict, split: str = "test") -> dict:
    m = summary.get(split) or {}
    return {"accuracy": m.get("accuracy"), "macro_f1": m.get("macro_f1"), "macro_roc_auc": m.get("macro_roc_auc"),
            "params": summary["params"]["total"], "run_dir": summary["run_dir"]}


def _write(df: pd.DataFrame, out_dir: Path, name: str):
    df.to_csv(out_dir / f"{name}.csv", index=False)
    try:
        (out_dir / f"{name}.md").write_text(df.to_markdown(index=False, floatfmt=".4f"), encoding="utf-8")
    except ImportError:  # tabulate missing
        (out_dir / f"{name}.md").write_text(df.to_string(index=False), encoding="utf-8")
    log.info("\n%s", df.to_string(index=False))


# --------------------------------------------------------------------------- #
def ablation(cfg: dict, variants: list[str] | None = None) -> pd.DataFrame:
    setup_logging()
    out = study_dir(cfg, "ablation", {"variants": variants})
    cfg = freeze_split(cfg, out)
    save_config(cfg, out / "base_config.yaml")
    rows = []
    for key, label, ent, it, div in ABLATION_ROWS:
        if variants and key not in variants:
            continue
        s = _run(_child(cfg, out, key, **{"model.name": "imha", "model.variant": key}))
        rows.append({"variant": label, "entropy": ent, "iterative": it, "diversity": div, **_row(s)})
        _write(pd.DataFrame(rows), out, "ablation")
    _finish(out)
    return pd.DataFrame(rows)


def sensitivity(cfg: dict, grid: dict | None = None, split: str = "val") -> pd.DataFrame:
    """One-at-a-time sweep around the defaults; scores on the validation split like the paper."""
    from .analysis import plot_sensitivity

    setup_logging()
    grid = grid or SENSITIVITY_GRID
    out = study_dir(cfg, "sensitivity", {"grid": grid, "split": split})
    cfg = freeze_split(cfg, out)
    cfg["model"]["variant"] = "full"
    save_config(cfg, out / "base_config.yaml")
    defaults = {p: cfg["model"][p] for p in grid}
    rows, curves = [], {p: [] for p in grid}
    for p, values in grid.items():
        for v in values:
            s = _run(_child(cfg, out, f"{p}={v}", **{f"model.{p}": v}))
            r = {"param": p, "value": v, **_row(s, split)}
            rows.append(r)
            curves[p].append((v, r["macro_f1"]))
            _write(pd.DataFrame(rows), out, "sensitivity")
            plot_sensitivity({k: c for k, c in curves.items() if c}, defaults, out / "sensitivity_analysis.png",
                             metric_label=f"{split} macro-F1 (%)")
    _finish(out)
    return pd.DataFrame(rows)


def multiseed(cfg: dict, seeds: list[int], compare_cfg: dict | None = None) -> dict:
    """Train ``cfg`` (and optionally ``compare_cfg``) once per seed; paired t-test on test macro-F1."""
    import numpy as np
    from scipy import stats

    setup_logging()
    out = study_dir(cfg, "multiseed", {"seeds": list(seeds),
                                       "compare": _comparable(compare_cfg) if compare_cfg else None})
    cfg = freeze_split(cfg, out)
    save_config(cfg, out / "base_config.yaml")
    models = {"imha": cfg}
    if compare_cfg is not None:
        cc = copy.deepcopy(compare_cfg)
        cc["data"]["split_file"] = cfg["data"]["split_file"]
        models["baseline"] = cc
        save_config(cc, out / "compare_config.yaml")

    rows = []
    for seed in seeds:
        for tag, c in models.items():
            s = _run(_child(c, out, f"{tag}_seed{seed}", seed=int(seed)))
            rows.append({"model": tag, "seed": seed, **_row(s)})
            _write(pd.DataFrame(rows), out, "multiseed_runs")

    df = pd.DataFrame(rows)
    agg = df.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    result = {"seeds": seeds, "summary": {m: {f"{k}_{s}": float(agg.loc[m, (k, s)]) for k in ("accuracy", "macro_f1")
                                              for s in ("mean", "std")} for m in agg.index}}
    if "baseline" in models and len(seeds) > 1:
        a = df[df.model == "imha"].sort_values("seed")
        b = df[df.model == "baseline"].sort_values("seed")
        for k in ("macro_f1", "accuracy"):
            t, p = stats.ttest_rel(a[k].to_numpy(), b[k].to_numpy())
            result[f"paired_ttest_{k}"] = {"t": float(t), "p": float(p),
                                           "mean_diff": float(np.mean(a[k].to_numpy() - b[k].to_numpy()))}
    with open(out / "multiseed_summary.json", "w") as f:
        json.dump(result, f, indent=2)
    log.info("Multi-seed summary: %s", json.dumps(result, indent=2))
    _finish(out)
    return result
