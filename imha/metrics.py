"""Evaluation metrics and the figures reported in the paper.

All functions take ``y_true`` (int labels), ``probs`` (N x C softmax) and ``class_names``.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    top_k_accuracy_score,
)


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: list[str]) -> dict:
    C = len(class_names)
    labels = np.arange(C)
    y_pred = probs.argmax(1)
    present = np.unique(y_true)  # classes that actually occur in this split
    out = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        # macro scores are computed over the classes present in the split, so a class that
        # has no test images (possible on PlantDoc) does not count as a zero-F1 class.
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=present, average="weighted", zero_division=0)),
    }
    for k in (2, 3, 5):
        if k < C:
            out[f"top{k}_accuracy"] = float(top_k_accuracy_score(y_true, probs, k=k, labels=labels))
    if len(present) == 2:  # sklearn's multi-class path rejects the binary case
        out["macro_roc_auc"] = float(roc_auc_score(y_true == present[1], probs[:, present[1]]))
    elif len(present) > 2:
        try:
            out["macro_roc_auc"] = float(roc_auc_score(
                y_true, probs[:, present] / probs[:, present].sum(1, keepdims=True),
                multi_class="ovr", average="macro", labels=present))
        except ValueError:
            pass
    return out


def per_class_report(y_true, probs, class_names) -> pd.DataFrame:
    rep = classification_report(y_true, probs.argmax(1), labels=np.arange(len(class_names)),
                                target_names=class_names, output_dict=True, zero_division=0)
    df = pd.DataFrame(rep).transpose()
    df.index.name = "class"
    return df


def hard_class_table(report: pd.DataFrame, queries: list[str]) -> pd.DataFrame:
    """F1 of the paper's 'hard' classes. Queries match class names case-insensitively by substring."""
    rows = []
    cls = report.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg") if i in report.index])
    for q in queries or []:
        hit = [c for c in cls.index if q.lower() in c.lower()]
        for c in hit:
            rows.append({"query": q, "class": c, **cls.loc[c, ["precision", "recall", "f1-score", "support"]].to_dict()})
        if not hit:
            rows.append({"query": q, "class": None})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _short(names, n=28):
    return [s if len(s) <= n else s[: n - 1] + "…" for s in names]


def plot_confusion(y_true, probs, class_names, path, normalize=True):
    C = len(class_names)
    cm = confusion_matrix(y_true, probs.argmax(1), labels=np.arange(C)).astype(float)
    if normalize:
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1, None)
    size = max(6, 0.32 * C + 3)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(C), _short(class_names), rotation=90, fontsize=7 if C > 15 else 9)
    ax.set_yticks(range(C), _short(class_names), fontsize=7 if C > 15 else 9)
    if C <= 15:
        for i in range(C):
            for j in range(C):
                ax.text(j, i, f"{cm[i, j]:.2f}" if normalize else int(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > 0.5 * cm.max() else "black", fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix" + (" (row-normalised)" if normalize else ""))
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_macro_roc(y_true, probs, class_names, path):
    """Macro-average one-vs-rest ROC (mean of per-class TPR on a common FPR grid)."""
    present = np.unique(y_true)
    grid = np.linspace(0, 1, 1001)
    tprs, aucs = [], []
    for c in present:
        fpr, tpr, _ = roc_curve((y_true == c).astype(int), probs[:, c])
        tprs.append(np.interp(grid, fpr, tpr))
        aucs.append(auc(fpr, tpr))
    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[0] = 0.0
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for t in tprs:
        ax.plot(grid, t, color="0.8", lw=0.6)
    ax.plot(grid, mean_tpr, color="C0", lw=2.2, label=f"Macro-average (AUC = {auc(grid, mean_tpr):.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(f"Macro-average ROC ({len(present)} classes, one-vs-rest)")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class_f1(report: pd.DataFrame, path, hardest: int = 10):
    cls = report.drop(index=[i for i in ("accuracy", "macro avg", "weighted avg") if i in report.index])
    cls = cls[cls["support"] > 0].sort_values("f1-score")
    fig, axes = plt.subplots(1, 2, figsize=(14, max(4, 0.22 * len(cls) + 1)),
                             gridspec_kw={"width_ratios": [2, 1]})
    axes[0].barh(_short(cls.index, 40), cls["f1-score"], color="C0")
    axes[0].set_xlabel("F1")
    axes[0].set_title("Per-class F1")
    axes[0].tick_params(axis="y", labelsize=7)
    lo = max(0.0, cls["f1-score"].min() - 0.05)
    axes[0].set_xlim(lo, 1.0)
    hard = cls.head(hardest)
    axes[1].barh(_short(hard.index, 34), hard["f1-score"], color="C3")
    axes[1].set_xlim(lo, 1.0)
    axes[1].set_title(f"{len(hard)} hardest classes")
    axes[1].tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_history(history: dict, out_dir):
    out_dir = Path(out_dir)
    for key, title in (("accuracy", "Accuracy"), ("loss", "Loss")):
        if key not in history:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ep = np.arange(1, len(history[key]) + 1)
        ax.plot(ep, history[key], label=f"Train {title.lower()}")
        if f"val_{key}" in history:
            ax.plot(ep, history[f"val_{key}"], label=f"Val {title.lower()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"{title} curve")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / f"{key}_curve.png", dpi=200)
        plt.close(fig)


def save_all(y_true, probs, class_names, out_dir, hard_classes=None, prefix="test") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    m = compute_metrics(y_true, probs, class_names)
    rep = per_class_report(y_true, probs, class_names)
    rep.to_csv(out_dir / f"{prefix}_classification_report.csv")
    if hard_classes:
        hard_class_table(rep, hard_classes).to_csv(out_dir / f"{prefix}_hard_classes.csv", index=False)
    plot_confusion(y_true, probs, class_names, out_dir / f"{prefix}_confusion_matrix.png")
    plot_confusion(y_true, probs, class_names, out_dir / f"{prefix}_confusion_matrix_counts.png", normalize=False)
    plot_macro_roc(y_true, probs, class_names, out_dir / f"{prefix}_macro_roc.png")
    plot_per_class_f1(rep, out_dir / f"{prefix}_per_class_f1.png")
    np.savez_compressed(out_dir / f"{prefix}_predictions.npz", y_true=y_true, probs=probs)
    with open(out_dir / f"{prefix}_metrics.json", "w") as f:
        json.dump(m, f, indent=2)
    return m
