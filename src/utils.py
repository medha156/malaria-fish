"""Small shared helpers: config loading, seeding, timing, proportions."""
from __future__ import annotations

import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | os.PathLike = "config.yaml", overrides: str | os.PathLike | None = None) -> dict:
    """Load config.yaml; optionally deep-merge a second YAML file on top.

    Input: path to the main YAML, optional path to an override YAML (e.g. config.smoke.yaml).
    Output: nested dict.
    """
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        with open(overrides, encoding="utf-8") as f:
            _deep_update(cfg, yaml.safe_load(f) or {})
    return cfg


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def set_seed(seed: int) -> None:
    """Seed random, numpy and torch (if installed); make cuDNN deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


@contextmanager
def timer(label: str):
    """Context manager that prints the elapsed wall time in seconds."""
    t0 = time.time()
    yield
    print(f"[{label}] {time.time() - t0:.1f} s")


def wilson_ci(k: float, n: float, alpha: float = 0.05) -> tuple[float, float, float]:
    """Proportion k/n with a Wilson interval. Returns (p, lo, hi); NaNs if n == 0.

    k and n may be non-integer (effective counts from weighted data).
    """
    from statsmodels.stats.proportion import proportion_confint

    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    lo, hi = proportion_confint(k, n, alpha=alpha, method="wilson")
    return k / n, float(lo), float(hi)


def weighted_wilson(success: np.ndarray, weight: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Weighted proportion with a Wilson interval on the Kish effective sample size.

    Inputs: boolean array `success`, positive `weight` of the same length.
    Output: (p, lo, hi, n_eff).
    """
    success = np.asarray(success, bool)
    w = np.asarray(weight, float)
    if len(w) == 0 or w.sum() == 0:
        return float("nan"), float("nan"), float("nan"), 0.0
    p = float((w * success).sum() / w.sum())
    n_eff = float(w.sum() ** 2 / (w ** 2).sum())
    _, lo, hi = wilson_ci(p * n_eff, n_eff, alpha)
    return p, lo, hi, n_eff


def ensure_dir(p: str | os.PathLike) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def to_jsonable(obj: Any) -> Any:
    """Convert numpy scalars / arrays / Paths so json.dump accepts them."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj
