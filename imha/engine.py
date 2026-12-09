"""Training / evaluation engine shared by every script (PyTorch).

A *run directory* contains everything needed to reproduce or re-evaluate a result:

    config.yaml           resolved config
    class_names.json      label index -> class folder name
    split.csv             path, class_name, label, split
    best.pt / last.pt     model state_dict with the best validation score / after the last epoch
    checkpoint.pt         full training state after the latest epoch (used to resume)
    history.json / .csv   per-epoch logs (loss, accuracy, top3, ent_loss, div_loss, val_*, lr)
    accuracy_curve.png, loss_curve.png
    {val,test}_metrics.json, _classification_report.csv, _confusion_matrix.png, _macro_roc.png,
    _per_class_f1.png, _hard_classes.csv, _predictions.npz
    summary.json          headline numbers (also used by ablation / sweep / multi-seed scripts)
"""
from __future__ import annotations

import csv
import json
import logging
import math
import os
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from .config import get_by_dotted, load_yaml, save_config

log = logging.getLogger("imha")


def setup_logging(level=logging.INFO):
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s", datefmt="%H:%M:%S")


def set_seed(seed: int, deterministic: bool = False):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(cfg: dict | None = None):
    import torch

    want = (get_by_dotted(cfg or {}, "train.device", "auto") or "auto").lower()
    if want != "auto":
        return torch.device(want)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def describe_device(device) -> str:
    import torch

    if device.type == "cuda":
        return f"cuda ({torch.cuda.get_device_name(device)})"
    return device.type


def _run_base_and_name(cfg: dict) -> tuple[Path, str]:
    out = cfg.get("output", {})
    base = Path(out.get("dir", "runs")) / cfg["data"].get("name", "dataset")
    m = cfg["model"]
    if out.get("run_name"):
        name = out["run_name"]
    elif m.get("name", "imha") == "imha":
        name = f"imha-{m.get('variant', 'full')}"
        arch = (m.get("backbone") or {}).get("arch", "custom")
        if arch not in (None, "custom"):
            name += f"-{arch}"
    else:
        name = str((m.get("torchvision") or m.get("keras_app") or {}).get("arch", "baseline"))
    return base, name


def make_run_dir(cfg: dict) -> Path:
    out = cfg.get("output", {})
    if out.get("run_dir"):  # exact location (used by multi-run studies)
        run_dir = Path(out["run_dir"])
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    base, name = _run_base_and_name(cfg)
    if not out.get("timestamp", True):
        run_dir = base / name
        run_dir.mkdir(parents=True, exist_ok=True)
        return run_dir
    stem = f"{name}_{datetime.now():%Y%m%d-%H%M%S}"
    run_dir, i = base / stem, 1
    while run_dir.exists():  # two runs started within the same second
        i += 1
        run_dir = base / f"{stem}-{i}"
    run_dir.mkdir(parents=True)
    return run_dir


# --------------------------------------------------------------------------- #
# Resuming
# --------------------------------------------------------------------------- #
CHECKPOINT = "checkpoint.pt"
# keys that may differ between an interrupted run and the command that resumes it
_RESUME_IGNORED = ("output", "train.resume", "train.verbose", "train.epochs", "train.device",
                   "data.num_workers", "data.eval_batch_size", "data.split_file")


def _comparable(cfg: dict) -> dict:
    import copy

    from .config import set_by_dotted

    c = copy.deepcopy(cfg)
    for key in _RESUME_IGNORED:
        if get_by_dotted(c, key, None) is not None:
            set_by_dotted(c, key, None)
    return c


def find_resumable(cfg: dict) -> Path | None:
    """Most recent unfinished run (checkpoint.pt, no summary.json) whose config matches ``cfg``."""
    out = cfg.get("output", {})
    if out.get("run_dir"):
        cands = [Path(out["run_dir"])]
    else:
        base, name = _run_base_and_name(cfg)
        if not base.is_dir():
            return None
        cands = sorted((d for d in base.iterdir() if d.is_dir() and (d.name == name or d.name.startswith(name + "_"))),
                       key=lambda d: d.stat().st_mtime, reverse=True)
    want = _comparable(cfg)
    for d in cands:
        if not (d / CHECKPOINT).exists() or (d / "summary.json").exists() or not (d / "config.yaml").exists():
            continue
        if _comparable(load_yaml(d / "config.yaml")) == want:
            return d
        log.info("Not resuming %s: its config differs from the current one", d)
    return None


def resolve_resume(cfg: dict) -> Path | None:
    """train.resume: auto (default) | false | <run_dir>."""
    r = get_by_dotted(cfg, "train.resume", "auto")
    if r in (False, None, "false", "no", "never"):
        return None
    if r in (True, "auto"):
        return find_resumable(cfg)
    d = Path(r)
    if not (d / CHECKPOINT).exists():
        raise FileNotFoundError(f"Cannot resume: {d / CHECKPOINT} does not exist")
    return d


def save_checkpoint(path: Path, state: dict) -> None:
    """Atomic write: an interruption during saving never corrupts the previous checkpoint."""
    import torch

    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def _rng_state(train_loader) -> dict:
    import torch

    gen = getattr(train_loader, "generator", None)
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
          "loader": gen.get_state() if gen is not None else None}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st: dict, train_loader) -> None:
    import torch

    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if st.get("cuda") is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(st["cuda"])
        except RuntimeError:  # different number of GPUs
            pass
    gen = getattr(train_loader, "generator", None)
    if st.get("loader") is not None and gen is not None:
        gen.set_state(st["loader"])


def _write_history_csv(path: Path, history: dict) -> None:
    keys = list(history)
    n = len(history[keys[0]]) if keys else 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", *keys])
        for i in range(n):
            w.writerow([i + 1, *(history[k][i] for k in keys)])


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def prepare_data(cfg: dict, run_dir: Path | None = None):
    from . import data as D

    data_cfg = cfg["data"]
    df, class_names = D.build_split(data_cfg, int(data_cfg.get("split_seed", 42)))
    log.info("Dataset %s: %d classes | %s", data_cfg.get("name"), len(class_names), df["split"].value_counts().to_dict())
    if run_dir is not None:
        df.to_csv(run_dir / "split.csv", index=False)
        D.summarize_split(df).to_csv(run_dir / "split_summary.csv")
        with open(run_dir / "class_names.json", "w") as f:
            json.dump(class_names, f, indent=2)
    seed = int(cfg.get("seed", 42))
    loaders = {}
    for split in ("train", "val", "test"):
        part = df[df["split"] == split]
        loaders[split] = D.make_dataset(part, len(class_names), data_cfg, split == "train", seed) if len(part) else None
    return df, class_names, loaders


# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
def make_optimizer(model, cfg: dict):
    import torch

    t = cfg["train"]
    lr = float(t.get("lr", 1e-4))
    wd = float(t.get("weight_decay", 0.0) or 0.0)
    params = [p for p in model.parameters() if p.requires_grad]
    name = t.get("optimizer", "adam").lower()
    if name == "adam":  # eps=1e-7 = Keras Adam default used in the paper
        return torch.optim.Adam(params, lr=lr, eps=1e-7, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, eps=1e-7, weight_decay=wd or 1e-4)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    raise ValueError(f"Unknown optimizer {name}")


def make_scheduler(opt, cfg: dict, steps_per_epoch: int):
    import torch

    t = cfg["train"]
    if t.get("lr_schedule", "constant") == "cosine":
        total = max(1, steps_per_epoch * int(t.get("epochs", 15)))
        min_ratio = float(t.get("min_lr_ratio", 0.01))
        return "step", torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    if t.get("reduce_lr_patience"):
        mode = "min" if "loss" in t.get("monitor", "val_accuracy") else "max"
        return "plateau", torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode=mode, factor=0.5, patience=int(t["reduce_lr_patience"]), min_lr=1e-7)
    return None, None


def class_weights(df, num_classes: int):
    counts = np.bincount(df.loc[df["split"] == "train", "label"], minlength=num_classes).astype(float)
    return counts.sum() / (num_classes * np.clip(counts, 1, None))


# --------------------------------------------------------------------------- #
# Epoch loops
# --------------------------------------------------------------------------- #
def _autocast(device, enabled: bool):
    import torch

    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=enabled)


def run_epoch(model, loader, device, criterion, optimizer=None, scaler=None, scheduler=None,
              amp: bool = False, verbose: bool = False, desc: str = "") -> dict:
    """One pass over ``loader``. Trains when ``optimizer`` is given. Returns averaged metrics."""
    import torch

    train = optimizer is not None
    model.train(train)
    sums = {"loss": 0.0, "accuracy": 0.0, "top3": 0.0, "ent_loss": 0.0, "div_loss": 0.0}
    n = 0
    it = loader
    if verbose:
        from tqdm.auto import tqdm

        it = tqdm(loader, desc=desc, leave=False, dynamic_ncols=True)
    for x, y in it:
        if len(y) == 0:
            continue
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), _autocast(device, amp):
            out = model(x)
            logits = out["logits"].float()
            loss = criterion(logits, y) + out["aux_loss"]
        if train:
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
        b = len(y)
        n += b
        with torch.no_grad():
            sums["loss"] += float(loss) * b
            sums["accuracy"] += float((logits.argmax(1) == y).float().sum())
            k = min(3, logits.shape[1])
            sums["top3"] += float((logits.topk(k, 1).indices == y[:, None]).any(1).float().sum())
            for key in ("ent_loss", "div_loss"):
                if key in out:
                    sums[key] += float(out[key]) * b
        if verbose:
            it.set_postfix(loss=f"{sums['loss'] / n:.4f}", acc=f"{sums['accuracy'] / n:.4f}")
    return {k: v / max(n, 1) for k, v in sums.items()}


def predict_dataset(model, loader, device=None, amp: bool = False):
    """Return (y_true, probs). Labels come from the loader, so they stay aligned with images."""
    import torch

    device = device or next(model.parameters()).device
    model.eval()
    ys, ps = [], []
    with torch.inference_mode(), _autocast(device, amp):
        for x, y in loader:
            if len(y) == 0:
                continue
            logits = model(x.to(device, non_blocking=True))["logits"].float()
            ps.append(torch.softmax(logits, -1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def evaluate_split(model, loader, df_split, class_names, cfg, run_dir: Path, prefix: str, device=None) -> dict:
    from . import metrics as M

    y_true, probs = predict_dataset(model, loader, device, bool(get_by_dotted(cfg, "train.amp", False)))
    if len(y_true) != len(df_split):
        log.warning("%s: %d of %d images could not be decoded and were skipped",
                    prefix, len(df_split) - len(y_true), len(df_split))
    hard = get_by_dotted(cfg, "eval.hard_classes", []) or []
    m = M.save_all(y_true, probs, class_names, run_dir, hard_classes=hard, prefix=prefix)
    log.info("%s | acc %.4f | macro-F1 %.4f | macro-AUC %s", prefix, m["accuracy"], m["macro_f1"],
             f"{m.get('macro_roc_auc', float('nan')):.4f}")
    return m


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #
def run_experiment(cfg: dict) -> dict:
    """Train, keep the best checkpoint on val, evaluate it on val + test. Returns summary dict.

    A full checkpoint is written after every epoch; re-running an interrupted experiment resumes
    it automatically (see ``train.resume``)."""
    import torch

    from . import metrics as M
    from .models import build_model, count_params

    setup_logging()
    t = cfg["train"]
    set_seed(int(cfg.get("seed", 42)), bool(t.get("deterministic", False)))
    device = get_device(cfg)
    amp = bool(t.get("amp", False)) and device.type == "cuda"
    log.info("PyTorch %s | device: %s | amp: %s", torch.__version__, describe_device(device), amp)

    resume_dir = resolve_resume(cfg)
    ckpt = None
    if resume_dir is not None:
        run_dir = resume_dir
        ckpt = torch.load(run_dir / CHECKPOINT, map_location="cpu", weights_only=False)  # our own file
        cfg["data"]["split_file"] = str(run_dir / "split.csv")  # identical images in every split
        log.info("Resuming %s after epoch %d", run_dir, ckpt["epoch"])
    else:
        run_dir = make_run_dir(cfg)
        log.info("Run directory: %s", run_dir)
    save_config(cfg, run_dir / "config.yaml")

    df, class_names, loaders = prepare_data(cfg, run_dir)
    C = len(class_names)
    model = build_model(cfg, C).to(device)
    params = count_params(model)
    log.info("Model params: %s", params)

    weight = torch.tensor(class_weights(df, C), dtype=torch.float32, device=device) if t.get("class_weight") else None
    criterion = torch.nn.CrossEntropyLoss(weight=weight, label_smoothing=float(t.get("label_smoothing", 0.0)))
    optimizer = make_optimizer(model, cfg)
    sched_kind, scheduler = make_scheduler(optimizer, cfg, len(loaders["train"]))
    scaler = torch.amp.GradScaler("cuda") if amp else None

    has_val = loaders["val"] is not None
    monitor = t.get("monitor", "val_accuracy")
    if not has_val:
        monitor = monitor.replace("val_", "")
    mode_min = "loss" in monitor
    best, best_epoch, bad_epochs = (math.inf if mode_min else -math.inf), 0, 0
    patience = t.get("early_stopping_patience")
    epochs = int(t.get("epochs", 15))
    verbose = int(t.get("verbose", 1)) > 0
    history: dict[str, list[float]] = {}
    start_epoch, stopped, train_time = 1, False, 0.0

    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        if scheduler is not None and ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        if scaler is not None and ckpt.get("scaler") is not None:
            scaler.load_state_dict(ckpt["scaler"])
        best, best_epoch, bad_epochs = ckpt["best"], ckpt["best_epoch"], ckpt["bad_epochs"]
        history, train_time = ckpt["history"], ckpt.get("train_time", 0.0)
        start_epoch = ckpt["epoch"] + 1
        # an early-stopped run only continues if it was explicitly given more epochs
        stopped = bool(ckpt.get("stopped", False)) and epochs <= int(ckpt.get("epochs", epochs))
        if stopped is False and ckpt.get("stopped"):
            bad_epochs = 0  # extended run: give early stopping a fresh patience window
        _set_rng_state(ckpt["rng"], loaders["train"])

    if t.get("compile"):
        model = torch.compile(model)

    t0 = time.time()
    for epoch in range(start_epoch, epochs + 1):
        if stopped:
            break
        te = time.time()
        logs = run_epoch(model, loaders["train"], device, criterion, optimizer, scaler,
                         scheduler if sched_kind == "step" else None, amp, verbose, f"epoch {epoch}/{epochs}")
        if has_val:
            v = run_epoch(model, loaders["val"], device, criterion, amp=amp, verbose=False)
            logs.update({f"val_{k}": val for k, val in v.items()})
        logs["lr"] = optimizer.param_groups[0]["lr"]
        if not math.isfinite(logs["loss"]):
            log.error("Loss is %s at epoch %d; stopping", logs["loss"], epoch)
            break
        for k, val in logs.items():
            history.setdefault(k, []).append(float(val))
        _write_history_csv(run_dir / "history.csv", history)

        score = logs[monitor]
        improved = score < best if mode_min else score > best
        if improved:
            best, best_epoch, bad_epochs = score, epoch, 0
            torch.save(_state_dict(model), run_dir / "best.pt")
        else:
            bad_epochs += 1
        if sched_kind == "plateau":
            scheduler.step(score)
        msg = " - ".join(f"{k}: {v:.4f}" for k, v in logs.items() if k != "lr")
        log.info("Epoch %d/%d (%.0fs) - %s - lr: %.2e%s", epoch, epochs, time.time() - te, msg, logs["lr"],
                 f"  * best {monitor}" if improved else "")
        if patience and bad_epochs >= int(patience):
            log.info("Early stopping: no %s improvement for %d epochs", monitor, bad_epochs)
            stopped = True
        save_checkpoint(run_dir / CHECKPOINT, {
            "epoch": epoch, "epochs": epochs, "stopped": stopped, "model": _state_dict(model),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict() if scheduler else None,
            "scaler": scaler.state_dict() if scaler else None, "best": best, "best_epoch": best_epoch,
            "bad_epochs": bad_epochs, "history": history, "train_time": train_time + time.time() - t0,
            "rng": _rng_state(loaders["train"]),
        })
        if stopped:
            break

    train_time += time.time() - t0
    torch.save(_state_dict(model), run_dir / "last.pt")
    with open(run_dir / "history.json", "w") as f:
        json.dump(history, f, indent=2)
    M.plot_history(history, run_dir)

    if t.get("restore_best", True) and (run_dir / "best.pt").exists():
        _unwrap(model).load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
        log.info("Restored best checkpoint (epoch %d, %s = %.4f)", best_epoch, monitor, best)

    summary = {"run_dir": str(run_dir), "dataset": cfg["data"].get("name"), "num_classes": C,
               "model": cfg["model"].get("name"), "variant": cfg["model"].get("variant"),
               "seed": cfg.get("seed"), "params": params, "device": describe_device(device),
               "train_time_s": round(train_time, 1), "epochs_run": len(history.get("loss", [])),
               "best_epoch": best_epoch, "resumed": resume_dir is not None}
    for split in ("val", "test"):
        if loaders[split] is not None:
            summary[split] = evaluate_split(model, loaders[split], df[df["split"] == split], class_names, cfg,
                                            run_dir, prefix=split, device=device)
    with open(run_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def _unwrap(model):
    return getattr(model, "_orig_mod", model)  # torch.compile wrapper


def _state_dict(model):
    return _unwrap(model).state_dict()


def load_run(run_dir: str | os.PathLike, weights: str = "best", device=None):
    """Rebuild the model of a finished run and load its weights. Returns (model, cfg, class_names)."""
    import torch

    from .models import build_model

    run_dir = Path(run_dir)
    cfg = load_yaml(run_dir / "config.yaml")
    with open(run_dir / "class_names.json") as f:
        class_names = json.load(f)
    device = device or get_device(cfg)
    model = build_model(cfg, len(class_names))
    w = run_dir / f"{weights}.pt"
    if not w.exists():
        w = run_dir / "last.pt"
    model.load_state_dict(torch.load(w, map_location="cpu"))
    return model.to(device).eval(), cfg, class_names
