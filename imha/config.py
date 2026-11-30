"""YAML config loading with `_base_` inheritance and dotted CLI overrides."""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Iterable

import yaml


def deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_yaml(path: str | os.PathLike) -> dict:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        bases = [base] if isinstance(base, str) else list(base)
        merged: dict = {}
        for b in bases:
            merged = deep_merge(merged, load_yaml(path.parent / b))
        cfg = deep_merge(merged, cfg)
    return cfg


def set_by_dotted(cfg: dict, key: str, value: Any) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        if p not in node or not isinstance(node[p], dict):
            node[p] = {}
        node = node[p]
    node[parts[-1]] = value


def get_by_dotted(cfg: dict, key: str, default: Any = None) -> Any:
    node = cfg
    for p in key.split("."):
        if not isinstance(node, dict) or p not in node:
            return default
        node = node[p]
    return node


def apply_overrides(cfg: dict, overrides: Iterable[str] | None) -> dict:
    """Apply `a.b.c=value` overrides; values are parsed as YAML (so 1e-4, true, [1,2] work)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        set_by_dotted(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def load_config(path: str | os.PathLike, overrides: Iterable[str] | None = None) -> dict:
    cfg = apply_overrides(load_yaml(path), overrides)
    # YAML parses "1e-4" as a string; normalise common numeric fields.
    lr = get_by_dotted(cfg, "train.lr")
    if isinstance(lr, str):
        set_by_dotted(cfg, "train.lr", float(lr))
    return cfg


def save_config(cfg: dict, path: str | os.PathLike) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
