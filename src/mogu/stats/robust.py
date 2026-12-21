"""Robust statistical helpers: weighted median, MAD, quantiles, n_eff, outliers, shrinkage."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray([max(0.0, float(x)) for x in weights], dtype=np.float64)
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    v, w = v[mask], w[mask]
    if v.size == 0:
        return 0.0
    order = np.argsort(v)
    v, w = v[order], w[order]
    cdf = np.cumsum(w) / np.sum(w)
    return float(np.interp(q, cdf, v))


def weighted_median(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    if not values:
        return 0.0
    w = [1.0] * len(values) if weights is None else list(weights)
    return weighted_quantile(values, w, 0.5)


def weighted_mad(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    if not values:
        return 0.0
    w = [1.0] * len(values) if weights is None else list(weights)
    med = weighted_median(values, w)
    abs_dev = [abs(float(x) - med) for x in values]
    return weighted_median(abs_dev, w)


def robust_summary(values: Sequence[float], weights: Sequence[float] | None = None) -> dict[str, float]:
    if not values:
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "n": 0, "n_eff": 0.0}
    w = [1.0] * len(values) if weights is None else list(weights)
    return {
        "median": round(weighted_median(values, w), 4),
        "mad": round(weighted_mad(values, w), 4),
        "q10": round(weighted_quantile(values, w, 0.10), 4),
        "q90": round(weighted_quantile(values, w, 0.90), 4),
        "n": len(values),
        "n_eff": round(effective_sample_size(w), 3),
    }


def robust_z_scores(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    if not values:
        return []
    w = [1.0] * len(values) if weights is None else list(weights)
    med = weighted_median(values, w)
    mad = weighted_mad(values, w)
    scale = max(1e-6, 1.4826 * mad)
    return [abs(float(x) - med) / scale for x in values]


def empirical_bayes_shrink(
    observed_val: float,
    prior_val: float,
    n_eff: float,
    prior_strength: float = 25.0,
) -> tuple[float, float]:
    """Shrink small-sample estimate toward category prior: w = n_eff / (n_eff + prior_strength)."""
    n_pos = max(0.0, float(n_eff))
    w = n_pos / (n_pos + max(1e-6, float(prior_strength)))
    val = w * float(observed_val) + (1.0 - w) * float(prior_val)
    if not math.isfinite(val):
        return float(prior_val), 0.0
    return round(val, 4), round(w, 4)
