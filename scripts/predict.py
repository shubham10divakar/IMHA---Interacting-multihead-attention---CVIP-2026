"""Top-k predictions for individual images (RGB, same preprocessing as training).

    python scripts/predict.py --run <run_dir> path/to/leaf1.jpg path/to/leaf2.jpg --topk 3
"""
import argparse
import json

import _bootstrap  # noqa: F401
import numpy as np

from imha.analysis import load_images
from imha.engine import load_run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("images", nargs="+")
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--weights", default="best", choices=["best", "last"])
    a = p.parse_args()
    model, cfg, names = load_run(a.run, a.weights)
    x = load_images(a.images, int(cfg["data"]["image_size"]))
    logits = np.asarray(model.predict(x, verbose=0), dtype=np.float64)
    probs = np.exp(logits - logits.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    out = []
    for path, pr in zip(a.images, probs):
        top = np.argsort(-pr)[: a.topk]
        out.append({"image": path, "predictions": [{"class": names[i], "prob": round(float(pr[i]), 5)} for i in top]})
    print(json.dumps(out, indent=2))
