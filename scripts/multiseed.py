"""Multi-seed reproducibility + paired t-test (paper Table 5).

    python scripts/multiseed.py --config configs/plantvillage.yaml --seeds 0 1 2 3 4

Compare against another model trained on the same split with the same seeds:

    python scripts/multiseed.py --config configs/plantvillage.yaml \
        --compare-config configs/plantvillage.yaml \
        --compare-set model.name=torchvision model.torchvision.arch=DenseNet201
"""
import argparse

import _bootstrap

from imha.config import load_config
from imha.experiments import multiseed

if __name__ == "__main__":
    p = _bootstrap.add_config_args(argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--compare-config", default=None)
    p.add_argument("--compare-set", nargs="*", default=[])
    a = p.parse_args()
    cmp_cfg = load_config(a.compare_config, a.compare_set) if a.compare_config else None
    multiseed(load_config(a.config, a.set), a.seeds, cmp_cfg)
