"""Component ablation (paper Table 1): baseline -> +MHA -> +entropy -> +iterative -> +diversity.

    python scripts/ablation.py --config configs/plantvillage.yaml
    python scripts/ablation.py --config configs/apple.yaml --variants baseline full
"""
import argparse

import _bootstrap

from imha.config import load_config
from imha.experiments import ablation
from imha.models import VARIANTS

if __name__ == "__main__":
    p = _bootstrap.add_config_args(argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--variants", nargs="*", choices=VARIANTS, default=None)
    a = p.parse_args()
    ablation(load_config(a.config, a.set), a.variants)
