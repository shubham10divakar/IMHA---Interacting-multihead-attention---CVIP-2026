"""One-at-a-time hyper-parameter sensitivity (paper Fig. 5), scored on validation macro-F1.

    python scripts/sensitivity.py --config configs/plantvillage.yaml            # paper grid
    python scripts/sensitivity.py --config configs/plantvillage.yaml --temperature 0.5 1 2

Pass any of --temperature / --iterations / --heads to sweep only those parameters.
Paper grid: tau in {0.1, 0.5, 1, 2, 5}, T in {1..5}, K in {2, 4, 6, 8}.
"""
import argparse

import _bootstrap

from imha.config import load_config
from imha.experiments import SENSITIVITY_GRID, sensitivity

if __name__ == "__main__":
    p = _bootstrap.add_config_args(argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--temperature", type=float, nargs="+", default=None)
    p.add_argument("--iterations", type=int, nargs="+", default=None)
    p.add_argument("--heads", type=int, nargs="+", default=None)
    p.add_argument("--split", default="val", choices=["val", "test"])
    a = p.parse_args()
    given = {"temperature": a.temperature, "num_iterations": a.iterations, "num_heads": a.heads}
    grid = {k: v for k, v in given.items() if v} or SENSITIVITY_GRID
    sensitivity(load_config(a.config, a.set), grid, split=a.split)
