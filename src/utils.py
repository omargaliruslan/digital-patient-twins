"""Shared helpers: configuration, seeding, logging, JSON I/O."""
from __future__ import annotations

import json
import logging
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "reports" / "figures"
RES_DIR = ROOT / "results"
MODEL_DIR = ROOT / "models"


def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int) -> None:
    """Fix every random number generator we use."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:  # the API image does not ship torch
        pass


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )
    return logging.getLogger(name)


def _default(o: Any):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def save_json(obj: Any, name: str) -> Path:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    p = RES_DIR / name
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_default)
    return p


def load_json(name: str) -> Any:
    with open(RES_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def mean_std(values) -> dict:
    a = np.asarray(values, dtype=float)
    return {"mean": float(a.mean()), "std": float(a.std(ddof=1)) if len(a) > 1 else 0.0, "n": int(len(a))}


def fmt(ms: dict, d: int = 3) -> str:
    return f"{ms['mean']:.{d}f} ± {ms['std']:.{d}f}"
