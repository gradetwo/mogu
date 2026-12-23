"""Stroke resampling (K=16 arc-length), aspect-preserving slot normalization, and PCA modes."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment


def resample_centerline(
    points: Sequence[Sequence[float]],
    widths: Sequence[float] | None = None,
    k: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample a polyline to K equal arc-length samples."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 2:
        p0 = pts[0] if pts.shape[0] >= 1 else np.array([500.0, 500.0])
        out_p = np.repeat(p0[None, :], k, axis=0)
        w0 = float(widths[0]) if widths else 24.0
        return out_p, np.full((k,), w0, dtype=np.float64)

    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total <= 1e-6:
        out_p = np.repeat(pts[0:1], k, axis=0)
        w_arr = np.asarray(widths, dtype=np.float64) if widths is not None else np.full((pts.shape[0],), 24.0)
        return out_p, np.full((k,), float(np.mean(w_arr)), dtype=np.float64)

    s_norm = cum / total
    t_grid = np.linspace(0.0, 1.0, k)
    xs = np.interp(t_grid, s_norm, pts[:, 0])
    ys = np.interp(t_grid, s_norm, pts[:, 1])
    if widths is not None and len(widths) == pts.shape[0]:
        ws = np.interp(t_grid, s_norm, np.asarray(widths, dtype=np.float64))
    else:
        ws = np.full((k,), 24.0, dtype=np.float64)
    return np.stack([xs, ys], axis=1), ws


def normalize_component_box(points: np.ndarray, em_size: float = 1000.0) -> dict[str, Any]:
    """Normalize points inside component bbox preserving original aspect ratio."""
    x0, y0 = float(np.min(points[:, 0])), float(np.min(points[:, 1]))
    x1, y1 = float(np.max(points[:, 0])), float(np.max(points[:, 1]))
    bw = max(1.0, x1 - x0)
    bh = max(1.0, y1 - y0)
    scale = max(bw, bh)
    norm_pts = np.stack([(points[:, 0] - x0) / scale, (points[:, 1] - y0) / scale], axis=1)
    return {
        "bbox_em": [round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2)],
        "width_ratio": round(bw / em_size, 4),
        "height_ratio": round(bh / em_size, 4),
        "aspect_ratio": round(bw / bh, 4),
        "norm_pts": norm_pts,
    }


def match_strokes_hungarian(
    ref_strokes: Sequence[np.ndarray],
    cand_strokes: Sequence[np.ndarray],
    *,
    ref_kinds: Sequence[str] | None = None,
    cand_kinds: Sequence[str] | None = None,
    kind_penalty: float = 250.0,
    order_weight: float = 80.0,
) -> list[tuple[int, int, float]]:
    """Optimal 1-to-1 stroke correspondence via Hungarian algorithm weighted by kind, order, and centerline distance."""
    n, m = len(ref_strokes), len(cand_strokes)
    if n == 0 or m == 0:
        return []
    cost = np.zeros((n, m), dtype=np.float64)
    for i in range(n):
        rel_i = i / float(max(1, n - 1))
        for j in range(m):
            diff = ref_strokes[i] - cand_strokes[j]
            geom = float(np.mean(np.hypot(diff[:, 0], diff[:, 1])))
            rel_j = j / float(max(1, m - 1))
            ord_pen = order_weight * abs(rel_i - rel_j) if order_weight > 0.0 else 0.0
            k_pen = 0.0
            if ref_kinds is not None and cand_kinds is not None:
                if str(ref_kinds[i]) != str(cand_kinds[j]):
                    k_pen = kind_penalty
            cost[i, j] = geom + ord_pen + k_pen
    r_ind, c_ind = linear_sum_assignment(cost)
    return [(int(r), int(c), float(cost[r, c])) for r, c in zip(r_ind, c_ind)]


def compute_pca_modes(
    curves: Sequence[np.ndarray],
    max_modes: int = 4,
    var_target: float = 0.90,
    weights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute (optionally provenance-weighted) mean centerline + top PCA modes explaining >= var_target variance."""
    if not curves:
        return {"mean": [], "std": 0.0, "pca_modes": []}
    mat = np.asarray([c.reshape(-1) for c in curves], dtype=np.float64)
    if weights is not None and len(weights) == mat.shape[0]:
        w = np.asarray(weights, dtype=np.float64)
        w = np.clip(w, 1e-6, None)
        w_norm = w / float(np.sum(w))
    else:
        w_norm = np.full(mat.shape[0], 1.0 / mat.shape[0], dtype=np.float64)

    mean_vec = np.sum(mat * w_norm[:, None], axis=0)
    centered = mat - mean_vec[None, :]
    per_sample_mse = np.sum(centered * centered, axis=1) / max(1, mat.shape[1] // 2)
    std_em = float(np.sqrt(np.sum(w_norm * per_sample_mse)))
    if mat.shape[0] < 2:
        return {
            "mean": mean_vec.reshape(-1, 2).round(2).tolist(),
            "std": round(std_em, 3),
            "pca_modes": [],
        }
    weighted_centered = centered * np.sqrt(w_norm)[:, None]
    _, s_vals, vt = np.linalg.svd(weighted_centered, full_matrices=False)
    eig = s_vals * s_vals
    tot_var = float(np.sum(eig))
    modes = []
    cum = 0.0
    if tot_var > 1e-9:
        for idx in range(min(max_modes, len(eig))):
            ratio = float(eig[idx] / tot_var)
            modes.append({"mode": idx, "var": round(ratio, 4), "basis": vt[idx].round(4).tolist()})
            cum += ratio
            if cum >= var_target and len(modes) >= 2:
                break
    return {
        "mean": mean_vec.reshape(-1, 2).round(2).tolist(),
        "std": round(std_em, 3),
        "pca_modes": modes,
    }


def stroke_geometry_tokens(stroke: dict[str, Any]) -> dict[str, float]:
    """Extract geometric tokens (chord angle, arc/chord ratio, thick/thin, entry/exit width ratios)."""
    pts = np.asarray(stroke["centerline_em"], dtype=np.float64)
    ws = np.asarray(stroke["widths_em"], dtype=np.float64)
    dx, dy = float(pts[-1, 0] - pts[0, 0]), float(pts[-1, 1] - pts[0, 1])
    chord = math.hypot(dx, dy)
    diffs = np.diff(pts, axis=0)
    arc = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1]))) if len(diffs) else 0.0
    ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-3 else 0.0
    mean_w = max(1.0, float(np.mean(ws)))
    p90 = float(np.percentile(ws, 90))
    p10 = max(1.0, float(np.percentile(ws, 10)))
    return {
        "chord_angle_deg": round(ang, 3),
        "arc_chord_ratio": round(arc / max(1.0, chord), 4),
        "thick_thin_ratio": round(p10 / max(1.0, p90), 4),
        "entry_width_ratio": round(float(ws[0]) / mean_w, 4),
        "exit_width_ratio": round(float(ws[-1]) / mean_w, 4),
        "width_mean_em": round(mean_w, 3),
    }


# Deterministic cursive / running-script radical ligature topologies (Stroke-Group Hypergraph)
ALLOGRAPH_LIGATURE_RULES: dict[str, list[list[str]]] = {
    "氵": [["dian", "dian", "ti"], ["dian", "wan"], ["wan"]],
    "言": [["dian", "heng", "heng", "heng", "shu", "zhe", "heng"], ["dian", "zhe", "wan"]],
    "讠": [["dian", "zhe"], ["wan"]],
    "辶": [["dian", "zhe", "na"], ["dian", "wan"]],
    "門": [["shu", "zhe", "heng", "heng", "shu", "zhe", "heng", "heng"], ["shu", "wan", "gou"]],
    "糸": [["zhe", "zhe", "dian", "shu", "pie", "dian"], ["wan", "ti"]],
    "口": [["shu", "zhe", "heng"], ["shu", "wan"], ["wan"]],
    "心": [["dian", "wan", "dian", "dian"], ["dian", "wan"]],
    "艹": [["heng", "shu", "shu"], ["heng", "wan"], ["wan"]],
    "木": [["heng", "shu", "pie", "na"], ["heng", "shu", "wan"]],
    "日": [["shu", "zhe", "heng", "heng"], ["shu", "zhe", "wan"]],
    "月": [["pie", "zhe", "heng", "heng"], ["pie", "zhe", "wan"]],
}


def strokes_to_continuous_trajectory(
    strokes: list[dict[str, Any]],
    *,
    points_per_stroke: int = 8,
    air_points: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate strokes + airborne transitions into continuous Gamma(t) with pen-down mask m(t)."""
    coords: list[list[float]] = []
    pen_down: list[float] = []
    prev_end: list[float] | None = None

    for st in strokes:
        raw = st.get("centerline_em") or st.get("centerline_mean_em") or []
        if len(raw) < 2:
            continue
        rs, _ = resample_centerline(raw, k=points_per_stroke)
        if prev_end is not None and air_points > 0:
            for k in range(1, air_points + 1):
                t = k / (air_points + 1)
                coords.append([
                    prev_end[0] * (1.0 - t) + rs[0][0] * t,
                    prev_end[1] * (1.0 - t) + rs[0][1] * t,
                ])
                pen_down.append(0.0)
        for p in rs:
            coords.append([float(p[0]), float(p[1])])
            pen_down.append(1.0)
        prev_end = [float(rs[-1][0]), float(rs[-1][1])]

    if not coords:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    return np.asarray(coords, dtype=np.float64), np.asarray(pen_down, dtype=np.float64)


def align_strokes_curve_dtw(
    strokes_a: list[dict[str, Any]],
    strokes_b: list[dict[str, Any]],
    *,
    pen_penalty: float = 120.0,
) -> dict[str, Any]:
    """Many-to-one 2D Curve-DTW alignment with pen-down mask penalty for running/cursive scripts."""
    ga, ma = strokes_to_continuous_trajectory(strokes_a)
    gb, mb = strokes_to_continuous_trajectory(strokes_b)
    na, nb = len(ga), len(gb)
    if na == 0 or nb == 0:
        return {"distance": float("inf"), "path": [], "consensus_points": [], "consensus_pen_down": []}

    dp = np.full((na + 1, nb + 1), float("inf"), dtype=np.float64)
    dp[0, 0] = 0.0
    for i in range(1, na + 1):
        for j in range(1, nb + 1):
            d_xy = float(math.hypot(ga[i - 1, 0] - gb[j - 1, 0], ga[i - 1, 1] - gb[j - 1, 1]))
            d_pen = pen_penalty * abs(float(ma[i - 1] - mb[j - 1]))
            cost = d_xy + d_pen
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])

    # Backtrack warping path
    path: list[tuple[int, int]] = []
    i, j = na, nb
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        prev = min(
            (dp[i - 1, j - 1], i - 1, j - 1),
            (dp[i - 1, j], i - 1, j),
            (dp[i, j - 1], i, j - 1),
            key=lambda x: x[0],
        )
        i, j = prev[1], prev[2]
    path.reverse()

    consensus_pts = [[round(float(0.5 * (ga[ia, 0] + gb[ib, 0])), 2), round(float(0.5 * (ga[ia, 1] + gb[ib, 1])), 2)] for ia, ib in path]
    consensus_pen = [1 if (ma[ia] + mb[ib]) >= 1.0 else 0 for ia, ib in path]
    norm_dist = float(dp[na, nb] / max(1, len(path)))
    return {
        "distance": round(norm_dist, 3),
        "dtw_distance": round(norm_dist, 3),
        "path_length": len(path),
        "path": path,
        "consensus_points": consensus_pts,
        "consensus_pen_down": consensus_pen,
    }
