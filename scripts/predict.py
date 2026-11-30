"""Top-k predictions for individual images (RGB, same preprocessing as evaluation).

    python scripts/predict.py --run <run_dir> path/to/leaf1.jpg path/to/leaf2.jpg --topk 3
"""
import argparse
import json

import _bootstrap  # noqa: F401
import torch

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
    x = load_images(a.images, int(cfg["data"]["image_size"])).to(next(model.parameters()).device)
    with torch.inference_mode():
        probs = torch.softmax(model(x)["logits"].float(), -1).cpu()
    out = []
    for path, pr in zip(a.images, probs):
        top = torch.topk(pr, min(a.topk, len(names)))
        out.append({"image": path, "predictions": [{"class": names[int(i)], "prob": round(float(v), 5)}
                                                   for v, i in zip(top.values, top.indices)]})
    print(json.dumps(out, indent=2))
