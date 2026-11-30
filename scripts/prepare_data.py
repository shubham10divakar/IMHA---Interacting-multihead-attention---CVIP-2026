"""Inspect a dataset before training: class counts per split, optional corrupt-image scan.

    python scripts/prepare_data.py --config configs/plantdoc.yaml --verify
    python scripts/prepare_data.py --config configs/plantvillage.yaml --save splits/plantvillage.csv
"""
import argparse
from pathlib import Path

import _bootstrap

from imha.config import load_config
from imha.data import build_split, summarize_split, verify_images
from imha.engine import setup_logging

if __name__ == "__main__":
    p = _bootstrap.add_config_args(argparse.ArgumentParser(description=__doc__,
                                   formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--verify", action="store_true", help="open every image with PIL and report failures")
    p.add_argument("--save", default=None, help="write the split CSV (pass it later via data.split_file)")
    a = p.parse_args()
    setup_logging()
    cfg = load_config(a.config, a.set)
    df, names = build_split(cfg["data"], int(cfg["data"].get("split_seed", 42)))
    print(summarize_split(df).to_string())
    counts = " | ".join(f"{k}: {v}" for k, v in df["split"].value_counts().items())
    print(f"\n{len(names)} classes | {len(df)} images | {counts}")
    if a.verify:
        bad = verify_images(df["path"].tolist())
        print(f"\n{len(bad)} unreadable images")
        for b in bad[:50]:
            print("  ", b)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.save, index=False)
        print(f"Saved split to {a.save}")
