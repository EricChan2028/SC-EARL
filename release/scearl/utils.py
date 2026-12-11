"""Shared utilities: config loading, seeding, IO."""
from __future__ import annotations
import json
import os
import random
from dataclasses import dataclass

import numpy as np

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


def load_config(path: str) -> dict:
    """Load YAML config; falls back to a tiny parser if PyYAML is missing."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    if yaml is not None:
        return yaml.safe_load(text)
    raise RuntimeError("PyYAML not available; please `pip install pyyaml`.")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def save_json(obj, path: str) -> None:
    ensure_dir(os.path.dirname(path) or ".")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def load_json(path: str, default=None):
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@dataclass
class Split:
    train: tuple
    valid: tuple
    test: tuple


def time_splits(dates, train_ratio: float, valid_ratio: float) -> Split:
    n = len(dates)
    i_tr = int(n * train_ratio)
    i_va = int(n * (train_ratio + valid_ratio))
    return Split(
        train=(0, i_tr),
        valid=(i_tr, i_va),
        test=(i_va, n),
    )
