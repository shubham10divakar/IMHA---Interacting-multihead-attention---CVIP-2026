"""Train + evaluate one model.

    python scripts/train.py --config configs/plantvillage.yaml
    python scripts/train.py --config configs/plantdoc.yaml --set train.epochs=80 model.variant=full
    python scripts/train.py --config configs/plantvillage.yaml --set model.name=torchvision model.torchvision.arch=DenseNet201
"""
import argparse
import json

import _bootstrap

from imha.config import load_config
from imha.engine import run_experiment

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args = _bootstrap.add_config_args(parser).parse_args()
    summary = run_experiment(load_config(args.config, args.set))
    print(json.dumps({k: summary[k] for k in ("run_dir", "val", "test") if k in summary}, indent=2))
