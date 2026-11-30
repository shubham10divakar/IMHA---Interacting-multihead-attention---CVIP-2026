"""Re-evaluate a finished run (optionally on another split or with the last-epoch weights).

    python scripts/evaluate.py --run runs/plantvillage/imha-full_20261130-120000
    python scripts/evaluate.py --run <dir> --split val --weights last
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from imha.data import make_dataset
from imha.engine import evaluate_split, load_run, setup_logging

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--weights", default="best", choices=["best", "last"])
    p.add_argument("--split-file", default=None, help="defaults to <run>/split.csv")
    p.add_argument("--out", default=None, help="output dir (default: <run>/eval_<split>_<weights>)")
    a = p.parse_args()
    setup_logging()
    run = Path(a.run)
    model, cfg, class_names = load_run(run, a.weights)
    df = pd.read_csv(a.split_file or run / "split.csv")
    part = df[df["split"] == a.split]
    out = Path(a.out or run / f"eval_{a.split}_{a.weights}")
    out.mkdir(parents=True, exist_ok=True)
    ds = make_dataset(part, len(class_names), cfg["data"], training=False, seed=0)
    m = evaluate_split(model, ds, part, class_names, cfg, out, prefix=a.split)
    print(json.dumps(m, indent=2))
