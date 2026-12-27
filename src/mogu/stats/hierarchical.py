"""Hierarchical / multivariate small-sample statistical primitives (non-neural, deterministic).

Implements the lightweight, auditable pieces of the structured Bayesian layer:
- one-way random-effects variance components + ICC-derived adaptive shrinkage strength;
- weighted covariance with Ledoit-Wolf-style diagonal shrinkage;
- closed-form Gaussian posterior with per-glyph missing-dimension masks;
- hierarchical Dirichlet-Multinomial posterior for discrete entry/exit/corner styles;
- Bradley-Terry-Luce (BTL) fitting of style-fit energy weights from blind pairwise comparisons;
- finite-sample split-conformal quantiles for confidence-tiered acceptance.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize


def estimate_variance_components(groups: Sequence[Sequence[float]], *, fallback_tau: float = 25.0) -> dict[str, float]:
    """One-way random-effects ANOVA (method-of-moments) -> between/within variance and ICC.

    ``groups`` are observations grouped by master/work (each inner sequence is one group).
    Returns ``n_groups``, ``n_obs``, ``sigma2_between``, ``sigma2_within``, ``icc`` and
    ``tau_star = (1 - icc) / icc`` clipped to a safe shrinkage range [2, 100].
    With <2 non-empty groups or degenerate variance, falls back to ``fallback_tau`` (default 25,
    matching the configured empirical-Bayes prior strength) instead of pretending ICC is known.
    """
    clean = [np.asarray([float(x) for x in g if math.isfinite(float(x))], dtype=np.float64) for g in groups]
    clean = [g for g in clean if g.size > 0]
    k = len(clean)
    n = int(sum(g.size for g in clean))
    if k < 2 or n <= k:
        return {
            "n_groups": k,
            "n_obs": n,
            "sigma2_between": 0.0,
            "sigma2_within": 0.0,
            "icc": 0.5,
            "tau_star": float(np.clip(fallback_tau, 2.0, 100.0)),
            "fallback": 1.0,
        }
    grand = float(np.mean(np.concatenate(clean)))
    ss_between = float(sum(g.size * (float(np.mean(g)) - grand) ** 2 for g in clean))
    ss_within = float(sum(float(np.sum((g - float(np.mean(g))) ** 2)) for g in clean))
    ms_between = ss_between / max(1, k - 1)
    ms_within = ss_within / max(1, n - k)
    n0 = float(n - sum(g.size * g.size for g in clean) / max(1, n)) / max(1, k - 1)
    sigma2_b = max(0.0, (ms_between - ms_within) / max(1e-9, n0))
    sigma2_w = max(0.0, ms_within)
    total = sigma2_b + sigma2_w
    icc = sigma2_b / total if total > 1e-12 else 0.5
    icc = float(min(0.98, max(0.02, icc)))
    tau = float(np.clip((1.0 - icc) / icc, 2.0, 100.0))
    return {
        "n_groups": k,
        "n_obs": n,
        "sigma2_between": round(sigma2_b, 6),
        "sigma2_within": round(sigma2_w, 6),
        "icc": round(icc, 4),
        "tau_star": round(tau, 4),
        "fallback": 0.0,
    }


def weighted_mean_covariance(
    samples: np.ndarray,
    weights: Sequence[float] | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Weighted sample mean and (biased, MLE) covariance with finite-sample guard."""
    X = np.asarray(samples, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    if n == 0:
        return np.zeros(p), np.eye(p) * 1e-4, 0.0
    if weights is None:
        w = np.ones(n, dtype=np.float64)
    else:
        w = np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
        if w.size != n:
            w = np.ones(n, dtype=np.float64)
    total = float(np.sum(w))
    if total <= 0.0:
        w = np.ones(n, dtype=np.float64)
        total = float(n)
    n_eff = float((total * total) / max(1e-12, float(np.sum(w * w))))
    w_norm = w / total
    # Handle NaN rows by pairwise-available estimation (keeps missing-dimension semantics).
    valid = np.isfinite(X)
    means = np.zeros(p, dtype=np.float64)
    for j in range(p):
        m = valid[:, j]
        if np.any(m):
            ww = w_norm[m]
            means[j] = float(np.sum(X[m, j] * ww) / max(1e-12, float(np.sum(ww))))
    Xc = np.where(valid, X - means[None, :], 0.0)
    if bool(valid.all()):
        denom = max(1e-9, 1.0 - float(np.sum(w_norm * w_norm)))
        cov = ((Xc.T * w_norm) @ Xc) / denom
    else:
        V = valid.astype(np.float64)
        W_mat = V * w_norm[:, None]
        w_sum_mat = W_mat.T @ V
        w_sq_mat = (V * (w_norm * w_norm)[:, None]).T @ V
        num_mat = (Xc * w_norm[:, None]).T @ Xc
        denom_mat = w_sum_mat - np.divide(w_sq_mat, w_sum_mat, out=np.zeros_like(w_sq_mat), where=w_sum_mat > 1e-12)
        pair_denom = np.divide(denom_mat, w_sum_mat, out=np.zeros_like(denom_mat), where=w_sum_mat > 1e-12)
        ok = (w_sum_mat > 1e-12) & (pair_denom > 1e-9)
        cov = np.divide(num_mat, denom_mat, out=np.zeros((p, p), dtype=np.float64), where=ok)
    cov = 0.5 * (cov + cov.T)
    return means, cov, n_eff


def shrink_covariance(
    samples: np.ndarray,
    weights: Sequence[float] | None = None,
    *,
    alpha: float | None = None,
    min_scale: float = 1e-3,
) -> dict[str, Any]:
    """Ledoit-Wolf-style covariance shrinkage toward a scaled diagonal target.

    The shrinkage coefficient uses the finite-sample ratio ``p / (p + n_eff)`` (clamped
    to [0.05, 0.95]) unless explicitly supplied, avoiding singular covariance with N << P.
    """
    X = np.asarray(samples, dtype=np.float64)
    if X.ndim == 1:
        X = X[:, None]
    n, p = X.shape
    means, cov, n_eff = weighted_mean_covariance(X, weights)
    a = float(np.clip(p / max(1.0, p + n_eff), 0.05, 0.95)) if alpha is None else float(np.clip(alpha, 0.0, 1.0))
    # Heavy shrinkage target: diagonal with average variance, positive floor for unseen dims.
    diag = np.diag(cov).copy()
    floor = max(min_scale, float(np.nanmean(diag)) * 0.05 if np.any(diag > 0) else min_scale)
    diag = np.maximum(diag, floor)
    target = np.diag(diag)
    shrunk = (1.0 - a) * cov + a * target
    # Ensure strict positive definiteness and symmetry.
    shrunk = 0.5 * (shrunk + shrunk.T)
    try:
        eigmin = float(np.min(np.linalg.eigvalsh(shrunk)))
    except np.linalg.LinAlgError:
        eigmin = 0.0
    if not math.isfinite(eigmin) or eigmin <= 1e-9:
        jitter = max(1e-4, float(np.trace(shrunk)) / max(1, p) * 1e-3)
        shrunk = shrunk + np.eye(p) * jitter
    return {
        "mean": means,
        "cov": shrunk,
        "raw_cov": cov,
        "shrinkage_alpha": round(a, 4),
        "n": int(n),
        "p": int(p),
        "n_eff": round(n_eff, 4),
    }


def gaussian_posterior_with_missing(
    observations: np.ndarray,
    *,
    prior_mean: np.ndarray,
    prior_cov: np.ndarray,
    noise_var: float | Sequence[float] = 1.0,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Closed-form Gaussian posterior with per-observation missing dimensions (NaN).

    Each row of ``observations`` is a noisy observation of a subset of the P-dimensional
    latent style vector; NaN entries are treated as missing-at-random. Cross-dimension
    correlations in ``prior_cov`` propagate information to never-observed dimensions via the
    Schur complement, while unobserved dimensions retain larger posterior variance.
    """
    Y = np.asarray(observations, dtype=np.float64)
    if Y.ndim == 1:
        Y = Y[None, :]
    n, p = Y.shape
    mu0 = np.asarray(prior_mean, dtype=np.float64).reshape(p)
    Sigma0 = np.asarray(prior_cov, dtype=np.float64).reshape(p, p)
    Sigma0 = 0.5 * (Sigma0 + Sigma0.T)
    try:
        Sigma0_inv = np.linalg.inv(Sigma0)
    except np.linalg.LinAlgError:
        Sigma0_inv = np.linalg.pinv(Sigma0)
    nv = np.asarray(noise_var, dtype=np.float64)
    if nv.ndim == 0:
        nv = np.full(p, float(nv))
    nv = np.maximum(nv.reshape(p) if nv.size == p else np.full(p, float(np.mean(nv))), 1e-6)
    w = np.ones(n, dtype=np.float64) if weights is None else np.clip(np.asarray(weights, dtype=np.float64), 0.0, None)
    if w.size != n:
        w = np.ones(n, dtype=np.float64)

    precision = Sigma0_inv.copy()
    rhs = Sigma0_inv @ mu0
    obs_mask = np.isfinite(Y) & (w[:, None] > 0.0)
    observed = np.any(obs_mask, axis=0)
    if np.any(observed):
        w_eff = np.where(obs_mask, w[:, None], 0.0)
        diag_add = w_eff.sum(axis=0) / nv
        precision[np.arange(p), np.arange(p)] += diag_add
        rhs += (w_eff * np.where(obs_mask, Y, 0.0)).sum(axis=0) / nv
    precision = 0.5 * (precision + precision.T)
    try:
        post_cov = np.linalg.inv(precision)
    except np.linalg.LinAlgError:
        post_cov = np.linalg.pinv(precision)
    post_cov = 0.5 * (post_cov + post_cov.T)
    post_mean = post_cov @ rhs
    return {
        "mean": post_mean,
        "cov": post_cov,
        "sd": np.sqrt(np.maximum(1e-12, np.diag(post_cov))),
        "observed_dims": [int(i) for i in np.flatnonzero(observed)],
        "missing_dims": [int(i) for i in np.flatnonzero(~observed)],
    }


def dirichlet_multinomial_posterior(
    counts: dict[str, float],
    prior_probs: dict[str, float] | None,
    alpha: float = 8.0,
) -> dict[str, Any]:
    """Closed-form Dirichlet-Multinomial posterior mean/variance for discrete style choices."""
    keys = sorted(set(counts) | set(prior_probs or {}))
    if not keys:
        return {"mean": {}, "variance": {}, "total": 0.0, "alpha": float(alpha), "support": []}
    n = {k: max(0.0, float(counts.get(k, 0.0) or 0.0)) for k in keys}
    total_n = float(sum(n.values()))
    pp = np.asarray([max(0.0, float((prior_probs or {}).get(k, 0.0) or 0.0)) for k in keys], dtype=np.float64)
    if float(np.sum(pp)) <= 0.0:
        pp = np.ones(len(keys), dtype=np.float64) / len(keys)
    else:
        pp = pp / float(np.sum(pp))
    # Slight uniform floor prevents zero-probability support from being excluded.
    pp = 0.95 * pp + 0.05 / len(keys)
    a = max(1e-3, float(alpha))
    prior_alpha = a * pp
    post_alpha = prior_alpha + np.asarray([n[k] for k in keys], dtype=np.float64)
    total_a = float(np.sum(post_alpha))
    mean = post_alpha / total_a
    var = mean * (1.0 - mean) / (total_a + 1.0)
    return {
        "mean": {k: round(float(v), 4) for k, v in zip(keys, mean)},
        "variance": {k: round(float(v), 6) for k, v in zip(keys, var)},
        "total": round(total_n, 4),
        "alpha": round(a, 4),
        "support": keys,
    }


def fit_bradley_terry_weights(
    energy_diffs: np.ndarray,
    labels: Sequence[int] | Sequence[bool],
    *,
    reg_lambda: float = 1.0,
    prior_weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Fit non-negative energy weights from pairwise blind preferences via BTL.

    ``energy_diffs[k] = e(A_k) - e(B_k)`` and ``labels[k] = 1`` means A_k is preferred to
    B_k (lower energy should win); the model uses ``P(A > B) = sigmoid(w^T (e(B) - e(A)))``
    with L2 regularization toward ``prior_weights`` (or uniform). Strictly convex when
    regularized; L-BFGS-B with box bounds enforces non-negativity.
    """
    D = np.asarray(energy_diffs, dtype=np.float64)
    if D.ndim == 1:
        D = D[:, None]
    y = np.asarray(labels, dtype=np.float64).reshape(-1)
    if D.shape[0] != y.shape[0]:
        raise ValueError(f"energy_diffs rows ({D.shape[0]}) != labels length ({y.shape[0]})")
    valid_bt = np.all(np.isfinite(D), axis=1) & np.isfinite(y)
    D = D[valid_bt]
    y = y[valid_bt]
    if D.shape[0] == 0:
        p = D.shape[1] if D.ndim == 2 else 1
        w0 = np.ones(p) / max(1, p)
        return {"weights": w0.tolist(), "converged": False, "n_pairs": 0, "loss": 0.0}
    p = D.shape[1]
    w_prior = np.full(p, 1.0 / max(1, p)) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64).reshape(p)
    if float(np.sum(w_prior)) <= 0:
        w_prior = np.full(p, 1.0 / p)
    lam = max(1e-6, float(reg_lambda)) * 0.01
    # Use signed margin: label=1 => A better => lower e(A)-e(B) should be penalized when positive.
    s = 2.0 * y - 1.0

    def loss(w: np.ndarray) -> float:
        # z = s * w^T(e_A - e_B); P(label) = sigmoid(-z), so minimize softplus(z).
        z = s * (D @ w)
        val = float(np.sum(np.logaddexp(0.0, z)))
        reg = 0.5 * lam * float(np.sum((w - w_prior) ** 2))
        return val / len(y) + reg

    def grad(w: np.ndarray) -> np.ndarray:
        z = s * (D @ w)
        probs = 1.0 / (1.0 + np.exp(-np.clip(z, -50.0, 50.0)))
        g = (D.T @ (s * probs)) / len(y) + lam * (w - w_prior)
        return g

    res = minimize(loss, w_prior.copy(), jac=grad, bounds=[(0.0, None)] * p, method="L-BFGS-B")
    w = np.asarray(res.x, dtype=np.float64)
    total = float(np.sum(w))
    normalized = w / total if total > 1e-12 else w_prior / max(1e-12, float(np.sum(w_prior)))
    return {
        "weights": normalized.tolist(),
        "raw_weights": w.tolist(),
        "converged": bool(res.success),
        "n_pairs": int(len(y)),
        "loss": round(float(res.fun), 6),
        "prior_weights": (w_prior / max(1e-12, float(np.sum(w_prior)))).tolist(),
    }


def conformal_quantile(scores: Sequence[float], alpha: float = 0.1) -> float:
    """Finite-sample split-conformal quantile with the (n+1)/n correction."""
    vals = sorted(float(s) for s in scores if math.isfinite(float(s)))
    n = len(vals)
    if n == 0:
        return float("inf")
    level = min(1.0, max(0.0, (1.0 - float(alpha)) * (n + 1) / n))
    import bisect

    pos = int(math.ceil(level * n)) - 1
    pos = max(0, min(n - 1, pos))
    return float(vals[pos])


def stratified_conformal_thresholds(
    scores_by_tier: dict[str, Sequence[float]],
    *,
    alpha: float = 0.1,
    min_calibration: int = 5,
) -> dict[str, Any]:
    """Per-tier conformal thresholds; tiers below ``min_calibration`` pool conservatively."""
    pooled = [float(s) for vals in scores_by_tier.values() for s in vals if math.isfinite(float(s))]
    pooled_q = conformal_quantile(pooled, alpha)
    out: dict[str, Any] = {"alpha": float(alpha), "pooled_threshold": pooled_q, "tiers": {}}
    for tier, vals in scores_by_tier.items():
        clean = [float(s) for s in vals if math.isfinite(float(s))]
        if len(clean) >= min_calibration:
            out["tiers"][str(tier)] = {
                "threshold": conformal_quantile(clean, alpha),
                "n": len(clean),
                "source": "tier_specific",
            }
        else:
            out["tiers"][str(tier)] = {
                "threshold": pooled_q,
                "n": len(clean),
                "source": "pooled_fallback",
            }
    return out