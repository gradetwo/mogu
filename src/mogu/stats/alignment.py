"""Stroke resampling (K=16 arc-length), aspect-preserving slot normalization, and PCA modes."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment
from mogu._native import curve_dtw_native, resample_polyline_native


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
        w0 = float(widths[0]) if (widths is not None and len(widths) > 0) else 24.0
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
    allow_reverse: bool = False,
) -> list[tuple[int, int, float]] | list[tuple[int, int, float, bool]]:
    """Optimal 1-to-1 stroke correspondence via Hungarian algorithm weighted by kind, order, and centerline distance.

    When ``allow_reverse=True``, evaluates both forward and reversed candidate orientations
    per ``(i, j)`` cell inside the original ``n x m`` matrix (preserving true ``rel_j``
    order weights and strict 1-to-1 physical stroke assignment) and returns
    ``(r_idx, c_idx, cost, is_reversed)`` tuples.
    """
    n, m = len(ref_strokes), len(cand_strokes)
    if n == 0 or m == 0:
        return []
    rev_mask = np.zeros((n, m), dtype=bool)
    ref_lens = {len(s) for s in ref_strokes}
    cand_lens = {len(s) for s in cand_strokes}
    uniform = len(ref_lens) == 1 and len(cand_lens) == 1 and ref_lens == cand_lens and next(iter(ref_lens)) > 0
    if uniform:
        ref_arr = np.asarray(ref_strokes, dtype=np.float64)
        cand_arr = np.asarray(cand_strokes, dtype=np.float64)
    else:
        ref_arr = np.empty((0,), dtype=np.float64)
        cand_arr = np.empty((0,), dtype=np.float64)
    if uniform and ref_arr.ndim == 3 and cand_arr.ndim == 3 and ref_arr.shape[1] == cand_arr.shape[1]:
        diff = ref_arr[:, None, :, :] - cand_arr[None, :, :, :]
        cost = np.mean(np.hypot(diff[..., 0], diff[..., 1]), axis=-1)
        if allow_reverse:
            diff_rev = ref_arr[:, None, :, :] - cand_arr[None, :, ::-1, :]
            cost_rev = np.mean(np.hypot(diff_rev[..., 0], diff_rev[..., 1]), axis=-1)
            rev_mask = cost_rev < cost
            cost = np.minimum(cost, cost_rev)
    else:
        cost = np.zeros((n, m), dtype=np.float64)
        for i in range(n):
            ri_raw = np.asarray(ref_strokes[i], dtype=np.float64)
            for j in range(m):
                cj_raw = np.asarray(cand_strokes[j], dtype=np.float64)
                if ri_raw.shape != cj_raw.shape:
                    k_pair = max(2, min(32, max(len(ri_raw), len(cj_raw))))
                    ri, _ = resample_centerline(ri_raw, k=k_pair)
                    cj, _ = resample_centerline(cj_raw, k=k_pair)
                else:
                    ri, cj = ri_raw, cj_raw
                diff = ri - cj
                c_fwd = float(np.mean(np.hypot(diff[:, 0], diff[:, 1])))
                if allow_reverse:
                    diff_r = ri - cj[::-1]
                    c_rev = float(np.mean(np.hypot(diff_r[:, 0], diff_r[:, 1])))
                    if c_rev < c_fwd:
                        cost[i, j] = c_rev
                        rev_mask[i, j] = True
                    else:
                        cost[i, j] = c_fwd
                else:
                    cost[i, j] = c_fwd
    if order_weight > 0.0:
        rel_i = np.arange(n, dtype=np.float64) / float(max(1, n - 1))
        rel_j = np.arange(m, dtype=np.float64) / float(max(1, m - 1))
        cost = cost + order_weight * np.abs(rel_i[:, None] - rel_j[None, :])
    if ref_kinds is not None and cand_kinds is not None:
        rk = np.asarray([str(k) for k in ref_kinds])
        ck = np.asarray([str(k) for k in cand_kinds])
        cost = cost + np.where(rk[:, None] != ck[None, :], kind_penalty, 0.0)
    r_ind, c_ind = linear_sum_assignment(cost)
    if allow_reverse:
        return [(int(r), int(c), float(cost[r, c]), bool(rev_mask[r, c])) for r, c in zip(r_ind, c_ind)]
    return [(int(r), int(c), float(cost[r, c])) for r, c in zip(r_ind, c_ind)]


def compute_pca_modes(
    curves: Sequence[np.ndarray],
    max_modes: int = 4,
    var_target: float = 0.90,
    weights: Sequence[float] | None = None,
    center: np.ndarray | None = None,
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

    mean_vec = np.asarray(center, dtype=np.float64).reshape(-1) if center is not None else np.sum(mat * w_norm[:, None], axis=0)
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


def _linear_percentile_sorted(srt: list[float], q: float) -> float:
    n = len(srt)
    if n == 1:
        return srt[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = lo + 1 if lo + 1 < n else lo
    return srt[lo] + (pos - lo) * (srt[hi] - srt[lo])


def stroke_geometry_tokens(stroke: dict[str, Any]) -> dict[str, float]:
    """Extract geometric tokens (chord angle, arc/chord ratio, thick/thin, entry/exit width ratios)."""
    pts = stroke.get("centerline_em")
    if pts is None:
        pts = []
    ws_raw = stroke.get("widths_em")
    if ws_raw is None:
        ws_raw = []
    n_check = int(pts.shape[0]) if isinstance(pts, np.ndarray) else len(pts)
    if n_check == 0:
        return {
            "chord_angle_deg": 0.0,
            "arc_chord_ratio": 1.0,
            "thick_thin_ratio": 1.0,
            "entry_width_ratio": 1.0,
            "exit_width_ratio": 1.0,
            "width_mean_em": 0.0,
        }
    if isinstance(pts, np.ndarray):
        n_pts = int(pts.shape[0])
        dx = float(pts[-1, 0] - pts[0, 0])
        dy = float(pts[-1, 1] - pts[0, 1])
        if n_pts > 1:
            diffs = np.diff(pts, axis=0)
            arc = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))
        else:
            arc = 0.0
    else:
        n_pts = len(pts)
        p0 = pts[0]
        p_last = pts[-1]
        dx = float(p_last[0]) - float(p0[0])
        dy = float(p_last[1]) - float(p0[1])
        arc = 0.0
        _hypot = math.hypot
        if n_pts > 1:
            px, py = float(p0[0]), float(p0[1])
            for i in range(1, n_pts):
                q = pts[i]
                qx, qy = float(q[0]), float(q[1])
                arc += _hypot(qx - px, qy - py)
                px, py = qx, qy
    chord = math.hypot(dx, dy)
    ang = math.degrees(math.atan2(dy, dx)) if chord > 1e-3 else 0.0
    ws = [float(v) for v in ws_raw if not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(float(v))]
    n_w = len(ws)
    if n_w == 0:
        ws = [1.0]
        n_w = 1
    mean_w = max(1.0, sum(ws) / n_w)
    srt = sorted(ws)
    p90 = _linear_percentile_sorted(srt, 0.90)
    p10 = max(1.0, _linear_percentile_sorted(srt, 0.10))
    return {
        "chord_angle_deg": round(ang, 3),
        "arc_chord_ratio": round(arc / max(1.0, chord), 4),
        "thick_thin_ratio": round(p10 / max(1.0, p90), 4),
        "entry_width_ratio": round(ws[0] / mean_w, 4),
        "exit_width_ratio": round(ws[-1] / mean_w, 4),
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
    resampled: list[np.ndarray] = []
    for st in strokes:
        raw = st.get("centerline_em")
        if raw is None or len(raw) == 0:
            raw = st.get("centerline_mean_em")
        if raw is None:
            raw = []
        if len(raw) < 2:
            continue
        arr = np.asarray(raw, dtype=np.float64)
        rs = resample_polyline_native(arr, points_per_stroke)
        if rs is None:
            rs, _ = resample_centerline(raw, k=points_per_stroke)
        resampled.append(rs)

    n_st = len(resampled)
    if n_st == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=np.float64)
    total_pts = n_st * points_per_stroke + max(0, n_st - 1) * max(0, air_points)
    coords = np.empty((total_pts, 2), dtype=np.float64)
    pen = np.ones(total_pts, dtype=np.float64)
    air_t = (
        np.arange(1, air_points + 1, dtype=np.float64)[:, None] / float(air_points + 1)
        if air_points > 0 else None
    )
    pos = 0
    for idx, rs in enumerate(resampled):
        if idx > 0 and air_points > 0 and air_t is not None:
            prev_end = resampled[idx - 1][-1]
            coords[pos : pos + air_points] = prev_end * (1.0 - air_t) + rs[0] * air_t
            pen[pos : pos + air_points] = 0.0
            pos += air_points
        coords[pos : pos + points_per_stroke] = rs
        pos += points_per_stroke
    return coords, pen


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

    native_res = curve_dtw_native(ga, ma, gb, mb, pen_penalty)
    if native_res is not None:
        total_cost, path = native_res
    else:
        dx = ga[:, None, 0] - gb[None, :, 0]
        dy = ga[:, None, 1] - gb[None, :, 1]
        cost_mat = np.hypot(dx, dy) + pen_penalty * np.abs(ma[:, None] - mb[None, :])
        dp = np.full((na + 1, nb + 1), float("inf"), dtype=np.float64)
        dp[0, 0] = 0.0
        for s in range(2, na + nb + 1):
            i_min = max(1, s - nb)
            i_max = min(na, s - 1)
            idx_i = np.arange(i_min, i_max + 1)
            idx_j = s - idx_i
            prev_min = np.minimum(
                np.minimum(dp[idx_i - 1, idx_j], dp[idx_i, idx_j - 1]),
                dp[idx_i - 1, idx_j - 1],
            )
            dp[idx_i, idx_j] = cost_mat[idx_i - 1, idx_j - 1] + prev_min
        total_cost = float(dp[na, nb])
        path = []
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

    idx_a = [ia for ia, _ in path]
    idx_b = [ib for _, ib in path]
    consensus_pts = np.round(0.5 * (ga[idx_a] + gb[idx_b]), 2).tolist()
    consensus_pen = ((ma[idx_a] + mb[idx_b]) >= 1.0).astype(int).tolist()
    norm_dist = float(total_cost / max(1, len(path)))
    return {
        "distance": round(norm_dist, 3),
        "dtw_distance": round(norm_dist, 3),
        "path_length": len(path),
        "path": path,
        "consensus_points": consensus_pts,
        "consensus_pen_down": consensus_pen,
    }
