"""Parameter count and inference latency for the backbone and IMHA with T = 1..3 (paper Table 4).

    python scripts/profile_model.py --config configs/plantvillage.yaml --num-classes 38
"""
import argparse
import copy

import _bootstrap
import pandas as pd

from imha.analysis import profile_latency
from imha.config import load_config
from imha.engine import describe_device, get_device, setup_logging
from imha.models import build_model, count_params

if __name__ == "__main__":
    p = _bootstrap.add_config_args(argparse.ArgumentParser(description=__doc__))
    p.add_argument("--num-classes", type=int, default=38)
    p.add_argument("--iterations", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--runs", type=int, default=100)
    p.add_argument("--out", default=None, help="optional CSV path")
    a = p.parse_args()
    setup_logging()
    cfg = load_config(a.config, a.set)
    device = get_device(cfg)
    print(f"device: {describe_device(device)}")
    size = int(cfg["data"]["image_size"])
    variants = [("Backbone only (GAP + FC)", {"variant": "baseline"})]
    variants += [(f"IMHA (T={t})", {"variant": "full", "num_iterations": t}) for t in a.iterations]
    rows = []
    for label, over in variants:
        c = copy.deepcopy(cfg)
        c["model"].update({"name": "imha", **over})
        m = build_model(c, a.num_classes).to(device)
        pc = count_params(m)
        lat = profile_latency(m, size, a.batch_size, runs=a.runs)
        rows.append({"model": label, "params_M": round(pc["total"] / 1e6, 3),
                     "backbone_M": round(pc.get("backbone", 0) / 1e6, 3),
                     **{k: round(v, 2) if isinstance(v, float) else v for k, v in lat.items()}})
    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)
