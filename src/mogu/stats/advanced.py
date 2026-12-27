"""Eight-dimensional explicit calligraphy style features (classical geometry, no learning).

Dimensions implemented (all deterministic, scale-relative where possible):
1. macro-silhouette / posture: 8-direction support vector, PCA visual axis angle, heng shoulder tilt;
2. layout / interlocking: component bbox & convex-hull intrusion ratios + alignment anchor offsets;
3. negative space: parallel-stroke gap CV & trend + internal/external white ratio & black-white centroid;
4. functional stroke kinematics: Legendre(degree 4) projections of curvature, log-width and asymmetry;
5. hierarchy: vertical/horizontal log width contrast + primary stroke dominance;
6. tip/corner micro-geometry: entry/exit width slope + corner overshoot/turn;
7. aerial kinematics: cubic Hermite bend energy + exit/entry pointing cosines between adjacent strokes;
8. observation policy helper for authentic vs rubbing/copy sources (used by L2 aggregation).
"""

from __future__ import annotations

import math
from collections import defaultdict
from functools import lru_cache
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import ConvexHull
from mogu._native import raster_ribbon_native

# Fixed feature layout used by the multivariate Gaussian posterior and serialized style packs.
ADVANCED_FEATURE_KEYS: list[str] = (
    [f"macro_support_{i}" for i in range(8)]
    + ["macro_axis_angle_deg", "macro_shoulder_tilt_deg"]
    + [
        "layout_intrusion_box",
        "layout_intrusion_hull",
        "layout_align_dy_top",
        "layout_align_dy_mid",
        "layout_align_dy_bot",
    ]
    + [
        "ns_parallel_gap_cv",
        "ns_parallel_gap_slope",
        "ns_internal_external_white_ratio",
        "ns_bw_centroid_dx",
        "ns_bw_centroid_dy",
    ]
    + ["hierarchy_stroke_contrast_vh_log", "hierarchy_primary_dominance"]
    + [
        "tip_entry_slope",
        "tip_exit_decay",
        "tip_corner_overshoot",
        "tip_max_turn_deg",
    ]
    + ["aerial_energy_mean", "aerial_cos_out_mean", "aerial_cos_in_mean"]
    + [f"kin_curv_legendre_{i}" for i in range(5)]
    + [f"kin_logw_legendre_{i}" for i in range(5)]
    + [f"kin_asym_legendre_{i}" for i in range(5)]
)

# Source observation policy. Rubbings preserve geometry/layout/white-space reliably, but
# brush-pressure/moisture/dry-brush information is blurred by stone erosion; copies also
# carry provenance weight loss. These are covariance-inflation / missingness hints, not hard rules.
OBSERVATION_POLICY: dict[str, dict[str, Any]] = {
    "unknown": {"geometry_scale": 1.05, "width_scale": 1.15, "ink_missing": False, "label": "unknown_carrier"},
    "authentic_ink": {"geometry_scale": 1.0, "width_scale": 1.0, "ink_missing": False, "label": "authentic_ink"},
    "rubbing": {"geometry_scale": 1.15, "width_scale": 1.8, "ink_missing": True, "label": "rubbing"},
    "tracing_copy": {"geometry_scale": 1.15, "width_scale": 1.35, "ink_missing": False, "label": "tracing_copy"},
    "later_copy": {"geometry_scale": 1.35, "width_scale": 1.8, "ink_missing": True, "label": "later_copy"},
}


def _pts(stroke: dict[str, Any]) -> np.ndarray:
    raw = stroke.get("centerline_em") or stroke.get("centerline") or []
    arr = np.asarray([[float(p[0]), float(p[1])] for p in raw if isinstance(p, (list, tuple)) and len(p) >= 2], dtype=np.float64)
    return arr


def _arr(raw: Any) -> np.ndarray:
    if not isinstance(raw, (list, tuple)):
        return np.zeros(0, dtype=np.float64)
    out: list[float] = []
    for x in raw:
        if isinstance(x, (int, float)) and math.isfinite(float(x)):
            out.append(float(x))
    return np.asarray(out, dtype=np.float64)


def _stroke_widths(stroke: dict[str, Any], n_pts: int) -> np.ndarray:
    ws = _arr(stroke.get("widths_em"))
    if ws.size == 0:
        wl = _arr(stroke.get("width_left_em"))
        wr = _arr(stroke.get("width_right_em"))
        if wl.size and wr.size and min(wl.size, wr.size) > 0:
            m = min(wl.size, wr.size, n_pts)
            ws = wl[:m] + wr[:m]
    if ws.size == 0:
        return np.zeros(n_pts, dtype=np.float64)
    if ws.size == n_pts:
        return ws
    if ws.size == 1:
        return np.full(n_pts, float(ws[0]))
    src_x = np.linspace(0.0, 1.0, ws.size)
    dst_x = np.linspace(0.0, 1.0, n_pts)
    return np.interp(dst_x, src_x, ws)


def _asymmetry_samples(stroke: dict[str, Any], n_pts: int) -> np.ndarray:
    wl = _arr(stroke.get("width_left_em"))
    wr = _arr(stroke.get("width_right_em"))
    if wl.size == 0 or wr.size == 0:
        return np.zeros(n_pts, dtype=np.float64)
    m = min(wl.size, wr.size)
    wl, wr = wl[:m], wr[:m]
    if m != n_pts:
        wl = np.interp(np.linspace(0, 1, n_pts), np.linspace(0, 1, m), wl)
        wr = np.interp(np.linspace(0, 1, n_pts), np.linspace(0, 1, m), wr)
    return (wl - wr) / (np.maximum(1e-6, wl + wr))


@lru_cache(maxsize=128)
def _unit_linspace(n: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n, dtype=np.float64)


def _grad1d_unit(a: np.ndarray) -> np.ndarray:
    out = np.empty_like(a)
    out[0] = a[1] - a[0]
    out[-1] = a[-1] - a[-2]
    out[1:-1] = 0.5 * (a[2:] - a[:-2])
    return out


def _resample_curve(values: np.ndarray, n: int = 17) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    sz = arr.size
    if sz == 0:
        return np.zeros(n, dtype=np.float64)
    if sz == 1:
        return np.full(n, float(arr[0]))
    if sz == n:
        return arr
    return np.interp(_unit_linspace(n), _unit_linspace(sz), arr)


_LINSPACE_17 = np.linspace(0.0, 1.0, 17, dtype=np.float64)
_HERMITE_U17 = _LINSPACE_17
_HERMITE_H00 = 2.0 * _HERMITE_U17**3 - 3.0 * _HERMITE_U17**2 + 1.0
_HERMITE_H10 = _HERMITE_U17**3 - 2.0 * _HERMITE_U17**2 + _HERMITE_U17
_HERMITE_H01 = -2.0 * _HERMITE_U17**3 + 3.0 * _HERMITE_U17**2
_HERMITE_H11 = _HERMITE_U17**3 - _HERMITE_U17**2
_HERMITE_BASIS_17 = np.stack([_HERMITE_H00, _HERMITE_H10, _HERMITE_H01, _HERMITE_H11], axis=1)
_HERMITE_D2_MAT_17 = np.ascontiguousarray(
    np.gradient(np.gradient(_HERMITE_BASIS_17, _HERMITE_U17, axis=0), _HERMITE_U17, axis=0),
    dtype=np.float64,
)
_TRAPZ_W17 = np.full(17, 1.0 / 16.0, dtype=np.float64)
_TRAPZ_W17[0] = _TRAPZ_W17[-1] = 0.5 / 16.0
_SUPPORT8_COS = np.cos(np.arange(8, dtype=np.float64) * (math.pi / 4.0))
_SUPPORT8_SIN = np.sin(np.arange(8, dtype=np.float64) * (math.pi / 4.0))


@lru_cache(maxsize=64)
def _legendre_weighted_pinv(n: int, degree: int) -> np.ndarray:
    s = np.linspace(0.0, 1.0, n, dtype=np.float64)
    x = 2.0 * s - 1.0
    basis = [np.ones_like(x), x]
    for k in range(2, degree + 1):
        pk = ((2 * k - 1) * x * basis[-1] - (k - 1) * basis[-2]) / k
        basis.append(pk)
    B = np.stack(basis[: degree + 1], axis=1)
    pinv = np.linalg.pinv(B)
    scales = (2.0 * np.arange(degree + 1, dtype=np.float64) + 1.0)[:, None]
    return np.ascontiguousarray(pinv * scales, dtype=np.float64)


def legendre_coefficients(samples: Sequence[float], degree: int = 4) -> list[float]:
    """Project f(s), s in [0,1], onto shifted-Legendre-like orthogonalized polynomials via LSQ."""
    y = np.asarray(samples, dtype=np.float64)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return [float("nan")] * (degree + 1)
    n = max(int(y.size), degree + 1)
    if y.size != n:
        s = np.linspace(0.0, 1.0, n, dtype=np.float64)
        s_y = np.linspace(0.0, 1.0, y.size, dtype=np.float64)
        y = np.interp(s, s_y, y)
    wpinv = _legendre_weighted_pinv(n, degree)
    coeff = wpinv @ y
    return [round(float(c), 5) for c in coeff.tolist()]


def _stroke_kinematics(
    stroke: dict[str, Any],
    *,
    pts: np.ndarray | None = None,
    ws: np.ndarray | None = None,
) -> dict[str, list[float]]:
    if pts is None:
        pts = _pts(stroke)
    if pts.shape[0] < 2:
        nan5 = [float("nan")] * 5
        return {"curvature": nan5, "log_width": nan5, "asymmetry": nan5}
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    arc = np.empty(pts.shape[0], dtype=np.float64)
    arc[0] = 0.0
    np.cumsum(seg_len, out=arc[1:])
    total = float(arc[-1])
    if total <= 1e-6:
        nan5 = [float("nan")] * 5
        return {"curvature": nan5, "log_width": nan5, "asymmetry": nan5}
    s_uniform = _LINSPACE_17 * total
    x = np.interp(s_uniform, arc, pts[:, 0])
    y = np.interp(s_uniform, arc, pts[:, 1])
    dx = _grad1d_unit(x)
    dy = _grad1d_unit(y)
    theta = np.unwrap(np.arctan2(dy, dx))
    curv = _grad1d_unit(theta) * 16.0
    curv_c = legendre_coefficients(curv, 4)
    ws_arr = ws if ws is not None else _stroke_widths(stroke, pts.shape[0])
    ws_u = _resample_curve(ws_arr, 17)
    w_mean = max(1e-6, float(np.mean(ws_u)))
    logw_c = legendre_coefficients(np.log(np.maximum(1e-6, ws_u / w_mean)), 4)
    asym_c = legendre_coefficients(_resample_curve(_asymmetry_samples(stroke, pts.shape[0]), 17), 4)
    return {"curvature": curv_c, "log_width": logw_c, "asymmetry": asym_c}


def _polygon_area(poly: np.ndarray) -> float:
    if poly is None or len(poly) < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return float(0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _convex_hull_poly(points: np.ndarray) -> np.ndarray:
    if len(points) < 3:
        return points
    try:
        hull = ConvexHull(points)
        return points[hull.vertices]
    except Exception:  # noqa: BLE001
        return np.zeros((0, 2), dtype=np.float64)


def _clip_convex_polygon(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman convex polygon clipping (works for either winding)."""
    def inside(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> bool:
        return float((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])) >= 0.0

    def intersect(p1: np.ndarray, p2: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        r = p2 - p1
        s = b - a
        den = float(r[0] * s[1] - r[1] * s[0])
        if abs(den) < 1e-12:
            return p1
        t = float(((a[0] - p1[0]) * s[1] - (a[1] - p1[1]) * s[0]) / den)
        return p1 + t * r

    out = np.asarray(subject, dtype=np.float64)
    clip_arr = np.asarray(clip, dtype=np.float64)
    if len(out) < 3 or len(clip_arr) < 3:
        return np.zeros((0, 2))
    # Normalize clip orientation to counter-clockwise for inside test.
    clip_arr = clip_arr.copy()
    area = 0.5 * float(np.dot(clip_arr[:, 0], np.roll(clip_arr[:, 1], -1)) - np.dot(clip_arr[:, 1], np.roll(clip_arr[:, 0], -1)))
    if area < 0:
        clip_arr = clip_arr[::-1]
    for i in range(len(clip_arr)):
        a = clip_arr[i]
        b = clip_arr[(i + 1) % len(clip_arr)]
        if len(out) == 0:
            return out
        new_pts: list[np.ndarray] = []
        for j in range(len(out)):
            p1 = out[j]
            p2 = out[(j + 1) % len(out)]
            i1, i2 = inside(p1, a, b), inside(p2, a, b)
            if i1 and i2:
                new_pts.append(p2)
            elif i1 and not i2:
                new_pts.append(intersect(p1, p2, a, b))
            elif not i1 and i2:
                new_pts.append(intersect(p1, p2, a, b))
                new_pts.append(p2)
        out = np.asarray(new_pts, dtype=np.float64) if new_pts else np.zeros((0, 2))
    return out


def _bbox(points: np.ndarray) -> np.ndarray:
    return np.asarray([float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 0].max()), float(points[:, 1].max())])


def _component_groups(strokes: list[dict[str, Any]]) -> list[tuple[str, np.ndarray]]:
    groups: dict[str, list[np.ndarray]] = defaultdict(list)
    for st in strokes:
        pts = _pts(st)
        if pts.shape[0] == 0:
            continue
        slot = str(st.get("component_slot", "single"))
        cid = str(st.get("component_id") or slot)
        groups[f"{cid}@{slot}"].append(pts)
    out: list[tuple[str, np.ndarray]] = []
    for key, arrs in sorted(groups.items()):
        out.append((key, np.concatenate(arrs, axis=0)))
    return out


def _raster_topology_white(
    strokes: list[dict[str, Any]],
    size: int = 64,
    *,
    pts_list: list[np.ndarray] | None = None,
    ws_list: list[np.ndarray] | None = None,
) -> dict[str, float]:
    """Low-res deterministic ribbon raster for internal white ratio & black/white centroids."""
    if pts_list is None:
        pts_list = [_pts(s) for s in strokes]
    non_empty = [p for p in pts_list if p.shape[0] > 0]
    if not non_empty:
        return {"white_ratio": float("nan"), "bw_dx": float("nan"), "bw_dy": float("nan")}
    all_pts = np.concatenate(non_empty, axis=0)
    x0, y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    x1, y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    scale = max(bw, bh)
    margin = scale * 0.12
    canvas_half = scale * 0.5 + margin
    mid_x = (x0 + x1) * 0.5
    mid_y = (y0 + y1) * 0.5
    scale_to_px = (size - 1) / (2.0 * canvas_half)

    valid_pts: list[np.ndarray] = []
    offsets: list[int] = [0]
    radii: list[int] = []
    default_w = max(8.0, scale * 0.03)
    for idx, st in enumerate(strokes):
        pts = pts_list[idx]
        if pts.shape[0] < 2:
            continue
        ws = ws_list[idx] if ws_list is not None else _stroke_widths(st, pts.shape[0])
        width_em = float(np.median(ws)) if ws.size else default_w
        rad = max(1, int(round(width_em * 0.5 * scale_to_px)))
        valid_pts.append(pts)
        offsets.append(offsets[-1] + pts.shape[0])
        radii.append(rad)

    if valid_pts:
        pts_flat = np.concatenate(valid_pts, axis=0)
        grid = raster_ribbon_native(
            pts_flat,
            np.asarray(offsets, dtype=np.int32),
            np.asarray(radii, dtype=np.int32),
            mid_x,
            mid_y,
            scale_to_px,
            size,
        )
    else:
        grid = np.zeros((size, size), dtype=bool)

    if grid is None:
        grid = np.zeros((size, size), dtype=bool)
        half_sz = (size - 1) * 0.5
        disk_cache: dict[int, np.ndarray] = {}
        for pts, rad in zip(valid_pts, radii):
            disk = disk_cache.get(rad)
            if disk is None:
                yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
                disk = xx * xx + yy * yy <= rad * rad
                disk_cache[rad] = disk
            pxs = np.clip(np.rint((pts[:, 0] - mid_x) * scale_to_px + half_sz).astype(np.int32), 0, size - 1)
            pys = np.clip(np.rint((pts[:, 1] - mid_y) * scale_to_px + half_sz).astype(np.int32), 0, size - 1)
            for i in range(pts.shape[0] - 1):
                p0x, p0y = int(pxs[i]), int(pys[i])
                p1x, p1y = int(pxs[i + 1]), int(pys[i + 1])
                steps = max(abs(p1x - p0x), abs(p1y - p0y), 1)
                for step in range(steps + 1):
                    t = step / steps
                    cx = int(round(p0x + (p1x - p0x) * t))
                    cy = int(round(p0y + (p1y - p0y) * t))
                    ys0, ys1 = max(0, cy - rad), min(size, cy + rad + 1)
                    xs0, xs1 = max(0, cx - rad), min(size, cx + rad + 1)
                    if ys0 < ys1 and xs0 < xs1:
                        grid[ys0:ys1, xs0:xs1] |= disk[ys0 - (cy - rad) : ys1 - (cy - rad), xs0 - (cx - rad) : xs1 - (cx - rad)]
    if not np.any(grid):
        return {"white_ratio": float("nan"), "bw_dx": float("nan"), "bw_dy": float("nan")}
    ys, xs = np.where(grid)
    bx0, bx1, by0, by1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    crop = grid[by0:by1, bx0:bx1]
    filled = binary_fill_holes(crop)
    inner = filled & (~crop)
    ink_n = int(crop.sum())
    inner_n = int(inner.sum())
    total_white = max(1, crop.size - ink_n)
    white_ratio = float(inner_n) / float(total_white)
    ink_cy, ink_cx = float(ys.mean()), float(xs.mean())
    if inner_n > 0:
        wy, wx = np.where(filled & (~crop))
        white_cy = float(wy.mean() + by0)
        white_cx = float(wx.mean() + bx0)
    else:
        white_cx, white_cy = ink_cx, ink_cy
    return {
        "white_ratio": round(white_ratio, 5),
        "bw_dx": round((white_cx - ink_cx) / size, 5),
        "bw_dy": round((white_cy - ink_cy) / size, 5),
    }


def _parallel_gap_stats(strokes: list[dict[str, Any]]) -> dict[str, float]:
    groups: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
    for st in strokes:
        kind = str(st.get("kind") or "heng")
        pts = _pts(st)
        if pts.shape[0] < 2:
            continue
        if kind == "heng":
            angle_deg, center, length = 0.0, float(pts[:, 1].mean()), float(pts[:, 0].max() - pts[:, 0].min())
        elif kind == "shu":
            angle_deg, center, length = 90.0, float(pts[:, 0].mean()), float(pts[:, 1].max() - pts[:, 1].min())
        else:
            continue
        groups[kind].append((angle_deg, center, length))
    cvs: list[float] = []
    slopes: list[float] = []
    for kind, items in groups.items():
        if len(items) < 3:
            continue
        items.sort(key=lambda x: x[1])
        gaps = np.diff([x[1] for x in items])
        gaps = gaps[gaps > 1e-6]
        if gaps.size < 2:
            continue
        mean_g = max(1e-6, float(np.mean(gaps)))
        cvs.append(float(np.std(gaps) / mean_g))
        norm = gaps / mean_g
        idx = np.arange(gaps.size, dtype=np.float64)
        slope = float(np.cov(idx, norm, bias=True)[0, 1] / max(1e-12, float(np.var(idx)))) if gaps.size >= 2 else 0.0
        slopes.append(slope)
    return {
        "gap_cv": round(float(np.mean(cvs)), 5) if cvs else float("nan"),
        "gap_slope": round(float(np.mean(slopes)), 5) if slopes else float("nan"),
    }


def _tip_corner(
    stroke: dict[str, Any],
    *,
    pts: np.ndarray | None = None,
    ws: np.ndarray | None = None,
) -> dict[str, float]:
    if pts is None:
        pts = _pts(stroke)
    if pts.shape[0] < 2:
        return {"entry_slope": float("nan"), "exit_decay": float("nan"), "corner_overshoot": float("nan"), "max_turn_deg": float("nan")}
    if ws is None:
        ws = _stroke_widths(stroke, pts.shape[0])
    w_mean = max(1e-6, float(np.mean(ws))) if ws.size else 1.0
    n = max(1, ws.size - 1)
    entry_slope = float((ws[1] - ws[0]) / w_mean * n) if ws.size >= 2 else 0.0
    exit_decay = float((ws[-1] - ws[-2]) / w_mean * n) if ws.size >= 2 else 0.0
    max_turn = 0.0
    overshoot = 0.0
    if pts.shape[0] >= 3:
        a = pts[1:-1] - pts[:-2]
        b = pts[2:] - pts[1:-1]
        la = np.hypot(a[:, 0], a[:, 1])
        lb = np.hypot(b[:, 0], b[:, 1])
        valid = (la >= 1e-6) & (lb >= 1e-6)
        if np.any(valid):
            av, bv = a[valid], b[valid]
            denom = la[valid] * lb[valid]
            cos_t = np.clip((av[:, 0] * bv[:, 0] + av[:, 1] * bv[:, 1]) / denom, -1.0, 1.0)
            max_turn = float(np.degrees(np.arccos(cos_t)).max())
            chord = pts[2:][valid] - pts[:-2][valid]
            lc = np.hypot(chord[:, 0], chord[:, 1])
            c_ok = lc > 1e-6
            if np.any(c_ok):
                ch_ok = chord[c_ok]
                rel_ok = av[c_ok]
                dist = np.abs(ch_ok[:, 0] * rel_ok[:, 1] - ch_ok[:, 1] * rel_ok[:, 0]) / lc[c_ok]
                if ws.size:
                    idx_all = np.arange(1, pts.shape[0] - 1)[valid][c_ok]
                    local_w = np.maximum(1.0, ws[np.minimum(idx_all, ws.size - 1)])
                else:
                    local_w = 1.0
                overshoot = float(np.max(dist / local_w))
    return {
        "entry_slope": round(entry_slope, 5),
        "exit_decay": round(exit_decay, 5),
        "corner_overshoot": round(overshoot, 5),
        "max_turn_deg": round(max_turn, 4),
    }


def _aerial_stats(
    strokes: list[dict[str, Any]],
    *,
    pts_list: list[np.ndarray] | None = None,
) -> dict[str, float]:
    energies: list[float] = []
    cos_outs: list[float] = []
    cos_ins: list[float] = []
    ordered = sorted(enumerate(strokes), key=lambda kv: (int(kv[1].get("stroke_index", kv[0] + 1)), kv[0]))
    seq_pts = [pts_list[i] if pts_list is not None else _pts(s) for i, s in ordered]
    for k in range(len(seq_pts) - 1):
        p_prev, p_next = seq_pts[k], seq_pts[k + 1]
        if p_prev.shape[0] < 2 or p_next.shape[0] < 2:
            continue
        p0 = p_prev[-1] * 0.001
        p1 = p_next[0] * 0.001
        d = p1 - p0
        chord = float(math.hypot(float(d[0]), float(d[1])))
        if chord < 1e-6:
            continue
        t0 = p_prev[-1] - p_prev[-2]
        t1 = p_next[1] - p_next[0]
        n0 = float(math.hypot(float(t0[0]), float(t0[1])))
        n1 = float(math.hypot(float(t1[0]), float(t1[1])))
        if n0 < 1e-9 or n1 < 1e-9:
            continue
        t0 = t0 / n0
        t1 = t1 / n1
        dhat = d / chord
        cos_outs.append(float(t0[0] * dhat[0] + t0[1] * dhat[1]))
        cos_ins.append(float(t1[0] * dhat[0] + t1[1] * dhat[1]))
        m0, m1 = t0 * chord, t1 * chord
        ctrl4 = np.array([p0, m0, p1, m1], dtype=np.float64)
        d2 = _HERMITE_D2_MAT_17 @ ctrl4
        integrand = d2[:, 0] * d2[:, 0] + d2[:, 1] * d2[:, 1]
        energies.append(chord * float(np.dot(integrand, _TRAPZ_W17)))
    return {
        "energy_mean": round(float(np.mean(energies)), 6) if energies else float("nan"),
        "cos_out_mean": round(float(np.mean(cos_outs)), 5) if cos_outs else float("nan"),
        "cos_in_mean": round(float(np.mean(cos_ins)), 5) if cos_ins else float("nan"),
    }


def extract_glyph_advanced_features(ir: dict[str, Any]) -> dict[str, Any]:
    """Extract all explicit style dimensions for one GlyphIR."""
    strokes: list[dict[str, Any]] = []
    pts_list: list[np.ndarray] = []
    ws_list: list[np.ndarray] = []
    for s in ir.get("strokes") or []:
        p = _pts(s)
        if p.shape[0] > 0:
            strokes.append(s)
            pts_list.append(p)
            ws_list.append(_stroke_widths(s, p.shape[0]))
    if not strokes:
        return {"scalars": {k: float("nan") for k in ADVANCED_FEATURE_KEYS}, "by_stroke_kind": {}, "support8": []}

    all_pts = np.concatenate(pts_list, axis=0)
    xs, ys = all_pts[:, 0], all_pts[:, 1]
    bw, bh = max(1.0, float(xs.max() - xs.min())), max(1.0, float(ys.max() - ys.min()))
    cx, cy = float(xs.mean()), float(ys.mean())
    span = max(bw, bh)
    dx_c = xs - cx
    dy_c = ys - cy
    proj8 = dx_c[:, None] * _SUPPORT8_COS[None, :] + dy_c[:, None] * _SUPPORT8_SIN[None, :]
    support = [round(float(v) / span, 5) for v in np.max(proj8, axis=0).tolist()]
    # Visual principal axis from covariance of points (degrees; y down in em space).
    centered = np.stack([xs - cx, ys - cy], axis=1)
    cov = np.cov(centered.T) if len(xs) >= 2 else np.eye(2)
    try:
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, int(np.argmax(eigvals))]
        axis_deg = math.degrees(math.atan2(float(major[1]), float(major[0])))
        if axis_deg > 90:
            axis_deg -= 180
        if axis_deg <= -90:
            axis_deg += 180
    except Exception:  # noqa: BLE001
        axis_deg = 0.0
    heng_angles: list[float] = []
    for st, pts in zip(strokes, pts_list):
        if str(st.get("kind")) == "heng" and pts.shape[0] >= 2:
            dx_h = float(pts[-1, 0] - pts[0, 0])
            dy_h = float(pts[-1, 1] - pts[0, 1])
            if math.hypot(dx_h, dy_h) > 1e-6:
                heng_angles.append(math.degrees(math.atan2(dy_h, dx_h)))
    shoulder_tilt = float(np.median(heng_angles)) if heng_angles else float("nan")

    # Layout coupling: adjacent component boxes / convex hulls.
    comps = _component_groups(strokes)
    intrusion_box = intrusion_hull = float("nan")
    align_top = align_mid = align_bot = float("nan")
    if len(comps) >= 2:
        comps_sorted = sorted(comps, key=lambda kv: float(kv[1][:, 0].mean()))
        # Choose horizontally adjacent pair with greatest x separation first.
        pa, pb = comps_sorted[0][1], comps_sorted[-1][1]
        ba, bb = _bbox(pa), _bbox(pb)
        area_a = max(1.0, (ba[2] - ba[0]) * (ba[3] - ba[1]))
        area_b = max(1.0, (bb[2] - bb[0]) * (bb[3] - bb[1]))
        ix = max(0.0, min(ba[2], bb[2]) - max(ba[0], bb[0]))
        iy = max(0.0, min(ba[3], bb[3]) - max(ba[1], bb[1]))
        intrusion_box = ix * iy / min(area_a, area_b)
        ha, hb = _convex_hull_poly(pa), _convex_hull_poly(pb)
        inter = _clip_convex_polygon(ha, hb)
        hull_area = min(max(1.0, _polygon_area(ha)), max(1.0, _polygon_area(hb)))
        intrusion_hull = _polygon_area(inter) / hull_area if len(inter) >= 3 else 0.0
        ha_top, ha_bot = float(pa[:, 1].min()), float(pa[:, 1].max())
        hb_top, hb_bot = float(pb[:, 1].min()), float(pb[:, 1].max())
        align_top = (ha_top - hb_top) / 1000.0
        align_mid = ((ha_top + ha_bot) * 0.5 - (hb_top + hb_bot) * 0.5) / 1000.0
        align_bot = (ha_bot - hb_bot) / 1000.0

    gaps = _parallel_gap_stats(strokes)
    white = _raster_topology_white(strokes, pts_list=pts_list, ws_list=ws_list)

    kinds_widths: dict[str, list[float]] = defaultdict(list)
    chord_lengths: list[tuple[float, float, str]] = []
    for st, pts, ws in zip(strokes, pts_list, ws_list):
        kind = str(st.get("kind") or "")
        if ws.size:
            pos_ws = ws[ws > 0]
            if pos_ws.size:
                kinds_widths[kind].extend(pos_ws.tolist())
        chord = float(math.hypot(float(pts[-1, 0] - pts[0, 0]), float(pts[-1, 1] - pts[0, 1])))
        chord_lengths.append((chord, float(np.mean(ws)) if ws.size else 0.0, kind))
    med_heng = float(np.median(kinds_widths.get("heng", []))) if kinds_widths.get("heng") else float("nan")
    med_shu = float(np.median(kinds_widths.get("shu", []))) if kinds_widths.get("shu") else float("nan")
    contrast_vh = math.log(max(1e-6, med_shu) / max(1e-6, med_heng)) if math.isfinite(med_heng) and math.isfinite(med_shu) else float("nan")
    all_w_flat = [w for ws in kinds_widths.values() for w in ws]
    mean_w = float(np.mean(all_w_flat)) if all_w_flat else float("nan")
    primary_dom = float("nan")
    if chord_lengths and math.isfinite(mean_w):
        longest = max(chord_lengths, key=lambda x: x[0])
        primary_dom = (longest[0] / span) * (longest[1] / max(1e-6, mean_w)) if max(1e-6, mean_w) > 0 else float("nan")

    tip_entries, tip_exits, tip_over, tip_turn = [], [], [], []
    kin_by_kind: dict[str, dict[str, list[list[float]]]] = defaultdict(lambda: {"curvature": [], "log_width": [], "asymmetry": []})
    for st, pts, ws in zip(strokes, pts_list, ws_list):
        tip = _tip_corner(st, pts=pts, ws=ws)
        if math.isfinite(tip["entry_slope"]):
            tip_entries.append(tip["entry_slope"])
        if math.isfinite(tip["exit_decay"]):
            tip_exits.append(tip["exit_decay"])
        if math.isfinite(tip["corner_overshoot"]):
            tip_over.append(tip["corner_overshoot"])
        if math.isfinite(tip["max_turn_deg"]):
            tip_turn.append(tip["max_turn_deg"])
        kin = _stroke_kinematics(st, pts=pts, ws=ws)
        kind = str(st.get("kind") or "other")
        for key in ("curvature", "log_width", "asymmetry"):
            kin_by_kind[kind][key].append(kin[key])

    aerial = _aerial_stats(strokes, pts_list=pts_list)

    # Global kinematics = mean Legendre coefficient curve across all strokes (ignore NaN per coeff).
    def median_coeffs(key: str) -> list[float]:
        rows = [vals for per_kind in kin_by_kind.values() for vals in per_kind[key]]
        if not rows:
            return [float("nan")] * 5
        mat = np.asarray(rows, dtype=np.float64)
        if np.all(np.isfinite(mat)):
            meds = np.median(mat, axis=0)
            return [round(float(v), 5) for v in meds.tolist()]
        out: list[float] = []
        for i in range(5):
            col = mat[:, i]
            col = col[np.isfinite(col)]
            out.append(round(float(np.median(col)), 5) if col.size else float("nan"))
        return out

    kin_curv = median_coeffs("curvature")
    kin_logw = median_coeffs("log_width")
    kin_asym = median_coeffs("asymmetry")

    by_kind: dict[str, Any] = {}
    for kind, data in sorted(kin_by_kind.items()):
        entry: dict[str, Any] = {}
        for dim in ("curvature", "log_width", "asymmetry"):
            rows = data[dim]
            if rows:
                mat = np.asarray(rows, dtype=np.float64)
                meds = []
                for ci in range(mat.shape[1]):
                    col = mat[:, ci]
                    col = col[np.isfinite(col)]
                    meds.append(round(float(np.median(col)), 5) if col.size else float("nan"))
                entry[f"{dim}_legendre"] = meds
            else:
                entry[f"{dim}_legendre"] = [float("nan")] * 5
            entry[f"{dim}_n"] = len(rows)
        by_kind[kind] = entry

    scalars: dict[str, float] = {}
    for i, v in enumerate(support):
        scalars[f"macro_support_{i}"] = v
    scalars.update({
        "macro_axis_angle_deg": round(float(axis_deg), 4),
        "macro_shoulder_tilt_deg": round(float(shoulder_tilt), 4) if math.isfinite(shoulder_tilt) else float("nan"),
        "layout_intrusion_box": round(float(intrusion_box), 5) if math.isfinite(intrusion_box) else float("nan"),
        "layout_intrusion_hull": round(float(intrusion_hull), 5) if math.isfinite(intrusion_hull) else float("nan"),
        "layout_align_dy_top": round(float(align_top), 5) if math.isfinite(align_top) else float("nan"),
        "layout_align_dy_mid": round(float(align_mid), 5) if math.isfinite(align_mid) else float("nan"),
        "layout_align_dy_bot": round(float(align_bot), 5) if math.isfinite(align_bot) else float("nan"),
        "ns_parallel_gap_cv": gaps["gap_cv"],
        "ns_parallel_gap_slope": gaps["gap_slope"],
        "ns_internal_external_white_ratio": white["white_ratio"],
        "ns_bw_centroid_dx": white["bw_dx"],
        "ns_bw_centroid_dy": white["bw_dy"],
        "hierarchy_stroke_contrast_vh_log": round(float(contrast_vh), 5) if math.isfinite(contrast_vh) else float("nan"),
        "hierarchy_primary_dominance": round(float(primary_dom), 5) if math.isfinite(primary_dom) else float("nan"),
        "tip_entry_slope": round(float(np.mean(tip_entries)), 5) if tip_entries else float("nan"),
        "tip_exit_decay": round(float(np.mean(tip_exits)), 5) if tip_exits else float("nan"),
        "tip_corner_overshoot": round(float(np.mean(tip_over)), 5) if tip_over else float("nan"),
        "tip_max_turn_deg": round(float(np.mean(tip_turn)), 4) if tip_turn else float("nan"),
        "aerial_energy_mean": aerial["energy_mean"],
        "aerial_cos_out_mean": aerial["cos_out_mean"],
        "aerial_cos_in_mean": aerial["cos_in_mean"],
    })
    for prefix, coeffs in (("kin_curv_legendre", kin_curv), ("kin_logw_legendre", kin_logw), ("kin_asym_legendre", kin_asym)):
        for i, v in enumerate(coeffs):
            scalars[f"{prefix}_{i}"] = v
    return {"scalars": {k: float(scalars.get(k, float("nan"))) for k in ADVANCED_FEATURE_KEYS}, "by_stroke_kind": by_kind, "support8": support}


def flatten_advanced_features(features: dict[str, Any]) -> np.ndarray:
    scalars = features.get("scalars") or {}
    return np.asarray([float(scalars.get(k, float("nan"))) for k in ADVANCED_FEATURE_KEYS], dtype=np.float64)


def observation_policy_for_ir(ir: dict[str, Any]) -> dict[str, Any]:
    """Resolve carrier / provenance observation policy without assuming missing metadata is authentic."""
    prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
    grade = str(prov.get("provenance_grade") or "authentic")
    carrier_raw = " ".join(
        str(x).lower()
        for x in (
            prov.get("carrier"),
            prov.get("source_kind"),
            prov.get("medium"),
            prov.get("work_type"),
            (ir.get("source") or {}).get("carrier") if isinstance(ir.get("source"), dict) else "",
        )
        if x
    )
    if grade in ("tracing_copy", "later_copy") or any(t in carrier_raw for t in ("rubbing", "stele", "bei", "stone", "拓")):
        if grade == "later_copy":
            return dict(OBSERVATION_POLICY["later_copy"])
        if grade == "tracing_copy":
            return dict(OBSERVATION_POLICY["tracing_copy"])
        return dict(OBSERVATION_POLICY["rubbing"])
    if any(t in carrier_raw for t in ("ink", "paper", "silk", "xuan", "墨", "纸", "绢")) or any(t in str(prov.get("medium", "")).lower() for t in ("ink", "paper", "silk")):
        return dict(OBSERVATION_POLICY["authentic_ink"])
    # Missing carrier/medium metadata: keep a mildly conservative observation scale instead of
    # silently treating an unknown plate as pristine ink.
    return dict(OBSERVATION_POLICY["unknown"])


def aggregate_advanced_features(
    feature_docs: Sequence[dict[str, Any]],
    weights: Sequence[float],
    *,
    observation_scales: Sequence[tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Aggregate per-glyph advanced features into robust distributions for a StylePack.

    ``observation_scales`` optionally supplies per-sample (geometry_scale, width_scale):
    geometric tokens use the provenance weight directly; width/tip/kinematics tokens are
    divided by the source width noise scale so eroded rubbing widths shrink toward priors.
    """
    from mogu.stats.robust import robust_summary

    n = len(feature_docs)
    if n == 0:
        return {"feature_keys": list(ADVANCED_FEATURE_KEYS), "scalars": {}, "by_stroke_kind": {}, "n": 0}
    w_base = np.clip(np.asarray([float(x) for x in weights], dtype=np.float64), 0.0, None)
    if w_base.size != n:
        w_base = np.ones(n, dtype=np.float64)
    scales = list(observation_scales) if observation_scales is not None else [(1.0, 1.0)] * n
    width_keys = {
        "hierarchy_stroke_contrast_vh_log", "hierarchy_primary_dominance",
        "tip_entry_slope", "tip_exit_decay", "tip_corner_overshoot", "tip_max_turn_deg",
        "ns_bw_centroid_dx", "ns_bw_centroid_dy",
    } | {f"kin_logw_legendre_{i}" for i in range(5)} | {f"kin_asym_legendre_{i}" for i in range(5)}
    per_key: dict[str, list[float]] = {k: [] for k in ADVANCED_FEATURE_KEYS}
    per_key_w: dict[str, list[float]] = {k: [] for k in ADVANCED_FEATURE_KEYS}
    for doc, w, (geom_scale, width_scale) in zip(feature_docs, w_base, scales):
        scalars = doc.get("scalars") or {}
        for k in ADVANCED_FEATURE_KEYS:
            v = scalars.get(k)
            if v is None or not math.isfinite(float(v)):
                continue
            per_key[k].append(float(v))
            # Downweight noisy width/kinematics dims on rubbings/copies.
            w_eff = float(w) / (max(1.0, float(width_scale)) if k in width_keys else max(1.0, float(geom_scale)))
            per_key_w[k].append(max(1e-6, w_eff))
    summaries: dict[str, Any] = {}
    for k in ADVANCED_FEATURE_KEYS:
        if per_key[k]:
            s = robust_summary(per_key[k], per_key_w[k])
            s["missing_ratio"] = round(1.0 - len(per_key[k]) / n, 4)
            summaries[k] = s

    # Per-stroke-kind Legendre distributions.
    kind_keys: dict[str, set[str]] = defaultdict(set)
    for doc in feature_docs:
        for kind, entry in (doc.get("by_stroke_kind") or {}).items():
            kind_keys[kind].update(k for k in entry if not k.endswith("_n"))
    by_kind: dict[str, Any] = {}
    for kind, entries in sorted(kind_keys.items()):
        kdoc: dict[str, Any] = {}
        for entry_key in sorted(entries):
            vals_per_coeff: list[list[float]] = [[] for _ in range(5)]
            wts_per_coeff: list[list[float]] = [[] for _ in range(5)]
            is_width_dim = entry_key.startswith("log_width") or entry_key.startswith("asymmetry")
            for doc, w, (geom_scale, width_scale) in zip(feature_docs, w_base, scales):
                arr = ((doc.get("by_stroke_kind") or {}).get(kind) or {}).get(entry_key)
                if not isinstance(arr, list):
                    continue
                for i, val in enumerate(arr[:5]):
                    if val is not None and math.isfinite(float(val)):
                        vals_per_coeff[i].append(float(val))
                        wts_per_coeff[i].append(
                            max(1e-6, float(w) / max(1.0, float(width_scale if is_width_dim else geom_scale)))
                        )
            kdoc[entry_key] = [robust_summary(vals_per_coeff[i], wts_per_coeff[i]) if vals_per_coeff[i] else {} for i in range(5)]
        by_kind[kind] = kdoc
    return {
        "feature_keys": list(ADVANCED_FEATURE_KEYS),
        "scalars": summaries,
        "by_stroke_kind": by_kind,
        "n": n,
    }



def advanced_feature_summary_scalar(adv: dict[str, Any], key: str) -> float | None:
    entry = ((adv.get("scalars") or {}).get(key) or {}) if isinstance(adv, dict) else {}
    med = entry.get("median") if isinstance(entry, dict) else None
    try:
        return float(med) if med is not None and math.isfinite(float(med)) else None
    except (TypeError, ValueError):
        return None