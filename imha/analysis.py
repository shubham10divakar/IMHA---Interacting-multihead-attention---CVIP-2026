"""Attention-map visualisation, head-diversity statistics and latency profiling."""
from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def attention_maps(model, images):
    """images: (B,3,H,W) tensor in [0,1]. Returns per-iteration maps (B,K,H',W'), entropies, probs."""
    import torch

    device = next(model.parameters()).device
    model.eval()
    with torch.inference_mode():
        out = model(images.to(device))
    gh, gw = out["grid"]
    att = [a.float().cpu().numpy().reshape(a.shape[0], a.shape[1], gh, gw) for a in out["attentions"]]
    ent = [e.float().cpu().numpy().reshape(e.shape[0], e.shape[1], gh, gw) for e in out["entropies"]]
    probs = torch.softmax(out["logits"].float(), -1).cpu().numpy()
    return {"attentions": att, "entropies": ent, "probs": probs, "grid": (gh, gw)}


def head_similarity(attention: np.ndarray) -> np.ndarray:
    """Mean pairwise cosine similarity between head maps. attention: (B,K,...) -> (K,K)."""
    a = attention.reshape(attention.shape[0], attention.shape[1], -1)
    a = a / (np.linalg.norm(a, axis=-1, keepdims=True) + 1e-8)
    return np.einsum("bkn,bjn->bkj", a, a).mean(0)


def _upsample(m: np.ndarray, size) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    t = torch.from_numpy(np.ascontiguousarray(m, dtype=np.float32))[None, None]
    return F.interpolate(t, size=size, mode="bilinear", align_corners=False)[0, 0].numpy()


def plot_attention(image: np.ndarray, maps: dict, idx: int, title: str, path):
    """image: (H,W,3) in [0,1]. One row per refinement iteration: image, K head maps, mean entropy."""
    T = len(maps["attentions"])
    K = maps["attentions"][0].shape[1]
    has_ent = bool(maps["entropies"])
    cols = 1 + K + int(has_ent)
    fig, axes = plt.subplots(T, cols, figsize=(2.4 * cols, 2.5 * T), squeeze=False)
    H, W = image.shape[:2]
    for t in range(T):
        axes[t, 0].imshow(image)
        axes[t, 0].set_title("input" if t == 0 else "", fontsize=9)
        axes[t, 0].set_ylabel(f"iter {t + 1}", fontsize=9)
        for k in range(K):
            ax = axes[t, 1 + k]
            ax.imshow(image)
            ax.imshow(_upsample(maps["attentions"][t][idx, k], (H, W)), cmap="jet", alpha=0.5)
            ax.set_title(f"head {k + 1}", fontsize=9)
        if has_ent:
            axes[t, -1].imshow(_upsample(maps["entropies"][t][idx].mean(0), (H, W)), cmap="magma_r")
            axes[t, -1].set_title("entropy (mean)", fontsize=9)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def profile_latency(model, image_size: int = 224, batch_size: int = 1, warmup: int = 10, runs: int = 100,
                    device=None) -> dict:
    """Average forward latency (ms / image) in eval mode."""
    import torch

    device = device or next(model.parameters()).device
    model.eval().to(device)
    x = torch.rand(batch_size, 3, image_size, image_size, device=device)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)
        sync()
        times = []
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x)
            sync()
            times.append(time.perf_counter() - t0)
    times = np.array(times) * 1000 / batch_size
    return {"ms_per_img_mean": float(times.mean()), "ms_per_img_std": float(times.std()),
            "ms_per_img_p50": float(np.median(times)), "batch_size": batch_size, "device": device.type}


def plot_sensitivity(results: dict, defaults: dict, path, metric_label="Val macro-F1 (%)"):
    """results: {param: [(value, score), ...]} -> one panel per parameter (paper Fig. 5)."""
    labels = {"temperature": r"(a) temperature $\tau$", "num_iterations": "(b) iterations $T$",
              "num_heads": "(c) heads $K$"}
    params = list(results)
    fig, axes = plt.subplots(1, len(params), figsize=(4.2 * len(params), 3.4), squeeze=False)
    for ax, p in zip(axes[0], params):
        xs, ys = zip(*sorted(results[p]))
        ys = [100 * y for y in ys]
        pos = np.arange(len(xs)) if p == "temperature" else np.array(xs, dtype=float)
        ax.plot(pos, ys, "o-", color="C0")
        if p == "temperature":
            ax.set_xticks(pos, [str(x) for x in xs])
        if defaults.get(p) in xs:
            i = list(xs).index(defaults[p])
            ax.plot(pos[i], ys[i], "s", color="red", ms=9, zorder=5)
        ax.set_title(labels.get(p, p))
        ax.set_ylabel(metric_label)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def load_images(paths, image_size: int):
    """Stack images into a (B,3,H,W) tensor in [0,1] using the evaluation preprocessing."""
    import torch

    from .data import load_image

    return torch.stack([load_image(str(p), image_size) for p in paths])


def to_hwc(x) -> np.ndarray:
    """(3,H,W) tensor -> (H,W,3) numpy for plotting."""
    return x.permute(1, 2, 0).cpu().numpy()


def ensure_dir(p) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p
