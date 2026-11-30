"""Train + evaluate one model.

    python scripts/train.py --config configs/plantvillage.yaml
    python scripts/train.py --config configs/plantdoc.yaml --set train.epochs=80 model.variant=full
    python scripts/train.py --config configs/plantvillage.yaml --set model.name=torchvision model.torchvision.arch=DenseNet201

Interrupted runs resume automatically: re-run the same command and training continues after the
last completed epoch. Use --no-resume to start fresh, or --resume <run_dir> to continue a specific
run (combine with --set train.epochs=N to train a finished run for longer).
"""
import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401

from imha.config import load_config
from imha.engine import run_experiment

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="YAML config, e.g. configs/plantvillage.yaml (not needed with --resume)")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="dotted overrides, e.g. --set train.epochs=5 data.batch_size=16")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", metavar="RUN_DIR", help="continue this run directory")
    g.add_argument("--no-resume", action="store_true", help="always start a new run")
    a = p.parse_args()

    if a.resume:
        run = Path(a.resume)
        cfg = load_config(run / "config.yaml", a.set)
        cfg["train"]["resume"] = str(run)
    elif a.config:
        cfg = load_config(a.config, a.set)
        if a.no_resume:
            cfg["train"]["resume"] = False
    else:
        p.error("--config is required unless --resume is given")

    summary = run_experiment(cfg)
    print(json.dumps({k: summary[k] for k in ("run_dir", "val", "test") if k in summary}, indent=2))
