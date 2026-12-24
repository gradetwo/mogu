"""Robust statistical helpers: weighted median, MAD, quantiles, n_eff, outliers, shrinkage."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from mogu._native import robust_summary_native


def _clean_vw(
    values: Sequence[float],
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return v, v
    if weights is None:
        mask = np.isfinite(v)
        v_c = v[mask]
        return v_c, np.ones(v_c.shape, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    return v[mask], w[mask]


def effective_sample_size(weights: Sequence[float]) -> float:
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0
    w = np.maximum(0.0, w)
    s1 = float(np.sum(w))
    s2 = float(np.dot(w, w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return (s1 * s1) / s2


def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    if len(values) == 0:
        return 0.0
    v, w = _clean_vw(values, weights)
    if v.size == 0:
        return 0.0
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cdf = np.cumsum(w_s) / float(np.sum(w_s))
    return float(np.interp(q, cdf, v_s))


def weighted_median(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    if len(values) == 0:
        return 0.0
    v, w = _clean_vw(values, weights)
    if v.size == 0:
        return 0.0
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    cdf = np.cumsum(w_s) / float(np.sum(w_s))
    return float(np.interp(0.5, cdf, v_s))


def weighted_mad(values: Sequence[float], weights: Sequence[float] | None = None) -> float:
    if len(values) == 0:
        return 0.0
    v, w = _clean_vw(values, weights)
    if v.size == 0:
        return 0.0
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    w_sum = float(np.sum(w_s))
    cdf = np.cumsum(w_s) / w_sum
    med = float(np.interp(0.5, cdf, v_s))
    abs_dev = np.abs(v - med)
    d_order = np.argsort(abs_dev)
    d_s, dw_s = abs_dev[d_order], w[d_order]
    d_cdf = np.cumsum(dw_s) / w_sum
    return float(np.interp(0.5, d_cdf, d_s))


def robust_summary(values: Sequence[float], weights: Sequence[float] | None = None) -> dict[str, float]:
    """Single-sort C99/vectorized robust summary (median, MAD, q10, q90, n, n_eff)."""
    n_raw = len(values)
    if n_raw == 0:
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "n": 0, "n_eff": 0.0}
    native = robust_summary_native(values, weights)
    if native is not None:
        return native
    v, w = _clean_vw(values, weights)
    if v.size == 0:
        w_raw = np.ones(n_raw, dtype=np.float64) if weights is None else np.maximum(0.0, np.asarray(weights, dtype=np.float64))
        s1 = float(np.sum(w_raw))
        s2 = float(np.dot(w_raw, w_raw))
        n_eff = (s1 * s1) / s2 if (s1 > 0.0 and s2 > 0.0) else 0.0
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "n": n_raw, "n_eff": round(n_eff, 3)}

    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    w_sum = float(np.sum(w_s))
    cdf = np.cumsum(w_s) / w_sum
    q10, med, q90 = np.interp([0.10, 0.50, 0.90], cdf, v_s)

    abs_dev = np.abs(v_s - med)
    d_order = np.argsort(abs_dev)
    d_cdf = np.cumsum(w_s[d_order]) / w_sum
    mad = float(np.interp(0.5, d_cdf, abs_dev[d_order]))

    if weights is None:
        n_eff = float(n_raw)
    else:
        w_pos = np.maximum(0.0, np.asarray(weights, dtype=np.float64))
        s1 = float(np.sum(w_pos))
        s2 = float(np.dot(w_pos, w_pos))
        n_eff = (s1 * s1) / s2 if (s1 > 0.0 and s2 > 0.0) else 0.0

    return {
        "median": round(float(med), 4),
        "mad": round(mad, 4),
        "q10": round(float(q10), 4),
        "q90": round(float(q90), 4),
        "n": n_raw,
        "n_eff": round(n_eff, 3),
    }


def robust_z_scores(values: Sequence[float], weights: Sequence[float] | None = None) -> list[float]:
    if len(values) == 0:
        return []
    v, w = _clean_vw(values, weights)
    if v.size == 0:
        return [0.0] * len(values)
    order = np.argsort(v)
    v_s, w_s = v[order], w[order]
    w_sum = float(np.sum(w_s))
    cdf = np.cumsum(w_s) / w_sum
    med = float(np.interp(0.5, cdf, v_s))
    abs_dev = np.abs(v_s - med)
    d_order = np.argsort(abs_dev)
    mad = float(np.interp(0.5, np.cumsum(w_s[d_order]) / w_sum, abs_dev[d_order]))
    scale = max(1e-6, 1.4826 * mad)
    v_all = np.asarray(values, dtype=np.float64)
    return (np.abs(v_all - med) / scale).tolist()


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
