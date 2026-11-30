"""Overlay the entropy-guided attention maps of every head / iteration on test images.

    python scripts/visualize_attention.py --run <run_dir> --n 8
    python scripts/visualize_attention.py --run <run_dir> --images leaf.jpg

Also writes head_similarity.csv: mean cosine similarity between the head maps of the last
iteration (off-diagonal close to 0 = heads attend to different regions).
"""
import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import numpy as np
import pandas as pd

from imha.analysis import attention_maps, ensure_dir, head_similarity, load_images, plot_attention, to_hwc
from imha.engine import load_run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--images", nargs="*", default=None)
    p.add_argument("--n", type=int, default=6, help="random test images if --images is not given")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    run = Path(a.run)
    model, cfg, names = load_run(run)
    if cfg["model"].get("name") != "imha" or cfg["model"].get("variant") == "baseline":
        raise SystemExit("Attention maps exist only for IMHA variants other than 'baseline'.")
    if a.images:
        paths, labels = a.images, [None] * len(a.images)
    else:
        df = pd.read_csv(run / "split.csv")
        df = df[df["split"] == "test"]
        df = df.sample(n=min(a.n, len(df)), random_state=a.seed)
        paths, labels = df["path"].tolist(), df["class_name"].tolist()
    out = ensure_dir(a.out or run / "attention")
    x = load_images(paths, int(cfg["data"]["image_size"]))
    maps = attention_maps(model, x)
    for i, (path, lab) in enumerate(zip(paths, labels)):
        pred = names[int(np.argmax(maps["probs"][i]))]
        title = f"pred: {pred} ({maps['probs'][i].max():.3f})" + (f"   true: {lab}" if lab else "")
        plot_attention(to_hwc(x[i]), maps, i, title, out / f"{i:02d}_{Path(path).stem}.png")
    sim = head_similarity(maps["attentions"][-1])
    K = sim.shape[0]
    heads = [f"head{k + 1}" for k in range(K)]
    pd.DataFrame(sim, index=heads, columns=heads).to_csv(out / "head_similarity.csv")
    off = sim[~np.eye(K, dtype=bool)].mean()
    print(f"Wrote {len(paths)} figures to {out}\nMean off-diagonal head cosine similarity: {off:.4f}")
