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
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import binary_fill_holes
from scipy.spatial import ConvexHull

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


def _resample_curve(values: np.ndarray, n: int = 17) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return np.zeros(n, dtype=np.float64)
    if arr.size == 1:
        return np.full(n, float(arr[0]))
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, arr.size), arr)


def legendre_coefficients(samples: Sequence[float], degree: int = 4) -> list[float]:
    """Project f(s), s in [0,1], onto shifted-Legendre-like orthogonalized polynomials via LSQ."""
    y = np.asarray(list(samples), dtype=np.float64)
    if y.size == 0 or not np.all(np.isfinite(y)):
        return [float("nan")] * (degree + 1)
    n = max(y.size, degree + 1)
    s = np.linspace(0.0, 1.0, n)
    if y.size != n:
        s_y = np.linspace(0.0, 1.0, y.size)
        y = np.interp(s, s_y, y)
    # Shifted Legendre basis P_k(2s-1) is orthogonal on [0,1] with integral 1/(2k+1).
    x = 2.0 * s - 1.0
    basis = []
    p0 = np.ones_like(x)
    p1 = x
    basis.extend([p0, p1])
    for k in range(2, degree + 1):
        pk = ((2 * k - 1) * x * basis[-1] - (k - 1) * basis[-2]) / k
        basis.append(pk)
    B = np.stack(basis[: degree + 1], axis=1)
    coeff, *_ = np.linalg.lstsq(B, y, rcond=None)
    # Weighting by (2k+1) gives the standard functional expansion coefficient.
    return [round(float(float(coeff[k]) * (2 * k + 1)), 5) for k in range(degree + 1)]


def _stroke_kinematics(stroke: dict[str, Any]) -> dict[str, list[float]]:
    pts = _pts(stroke)
    if pts.shape[0] < 2:
        nan5 = [float("nan")] * 5
        return {"curvature": nan5, "log_width": nan5, "asymmetry": nan5}
    seg = np.diff(pts, axis=0)
    seg_len = np.hypot(seg[:, 0], seg[:, 1])
    arc = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(arc[-1])
    if total <= 1e-6:
        nan5 = [float("nan")] * 5
        return {"curvature": nan5, "log_width": nan5, "asymmetry": nan5}
    s_uniform = np.linspace(0.0, 1.0, 17) * total
    x = np.interp(s_uniform, arc, pts[:, 0])
    y = np.interp(s_uniform, arc, pts[:, 1])
    # Unwrap tangent angle and take derivative w.r.t normalized arc length.
    dx = np.gradient(x)
    dy = np.gradient(y)
    theta = np.unwrap(np.arctan2(dy, dx))
    curv = np.gradient(theta, np.linspace(0.0, 1.0, 17))
    curv_c = legendre_coefficients(curv, 4)
    ws_u = _resample_curve(_stroke_widths(stroke, pts.shape[0]), 17)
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
        return points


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


def _raster_topology_white(strokes: list[dict[str, Any]], size: int = 64) -> dict[str, float]:
    """Low-res deterministic ribbon raster for internal white ratio & black/white centroids."""
    all_pts = np.concatenate([_pts(s) for s in strokes if _pts(s).shape[0] > 0], axis=0) if strokes else np.zeros((0, 2))
    if all_pts.shape[0] == 0:
        return {"white_ratio": float("nan"), "bw_dx": float("nan"), "bw_dy": float("nan")}
    x0, y0 = float(all_pts[:, 0].min()), float(all_pts[:, 1].min())
    x1, y1 = float(all_pts[:, 0].max()), float(all_pts[:, 1].max())
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    scale = max(bw, bh)
    margin = scale * 0.12
    canvas_half = scale * 0.5 + margin
    grid = np.zeros((size, size), dtype=bool)

    def to_px(p: np.ndarray) -> tuple[int, int]:
        px = int(round((p[0] - (x0 + x1) * 0.5) / (2 * canvas_half) * (size - 1) + (size - 1) * 0.5))
        py = int(round((p[1] - (y0 + y1) * 0.5) / (2 * canvas_half) * (size - 1) + (size - 1) * 0.5))
        return max(0, min(size - 1, px)), max(0, min(size - 1, py))

    for st in strokes:
        pts = _pts(st)
        if pts.shape[0] < 2:
            continue
        ws = _stroke_widths(st, pts.shape[0])
        width_em = float(np.median(ws)) if ws.size else max(8.0, scale * 0.03)
        rad = max(1, int(round(width_em * 0.5 / (2 * canvas_half) * (size - 1))))
        for i in range(pts.shape[0] - 1):
            p0, p1 = to_px(pts[i]), to_px(pts[i + 1])
            steps = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1]), 1)
            for step in range(steps + 1):
                t = step / steps
                cx = int(round(p0[0] + (p1[0] - p0[0]) * t))
                cy = int(round(p0[1] + (p1[1] - p0[1]) * t))
                yy, xx = np.ogrid[-rad : rad + 1, -rad : rad + 1]
                disk = xx * xx + yy * yy <= rad * rad
                ys0, ys1 = max(0, cy - rad), min(size, cy + rad + 1)
                xs0, xs1 = max(0, cx - rad), min(size, cx + rad + 1)
                if ys0 < ys1 and xs0 < xs1:
                    sub = disk[ys0 - (cy - rad) : ys1 - (cy - rad), xs0 - (cx - rad) : xs1 - (cx - rad)]
                    grid[ys0:ys1, xs0:xs1] |= sub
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


def _tip_corner(stroke: dict[str, Any]) -> dict[str, float]:
    pts = _pts(stroke)
    if pts.shape[0] < 2:
        return {"entry_slope": float("nan"), "exit_decay": float("nan"), "corner_overshoot": float("nan"), "max_turn_deg": float("nan")}
    ws = _stroke_widths(stroke, pts.shape[0])
    w_mean = max(1e-6, float(np.mean(ws))) if ws.size else 1.0
    n = max(1, ws.size - 1)
    entry_slope = float((ws[1] - ws[0]) / w_mean * n) if ws.size >= 2 else 0.0
    exit_decay = float((ws[-1] - ws[-2]) / w_mean * n) if ws.size >= 2 else 0.0
    max_turn = 0.0
    overshoot = 0.0
    for i in range(1, pts.shape[0] - 1):
        a = pts[i] - pts[i - 1]
        b = pts[i + 1] - pts[i]
        la, lb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        if la < 1e-6 or lb < 1e-6:
            continue
        cos_t = float(np.clip(np.dot(a, b) / (la * lb), -1.0, 1.0))
        turn = math.degrees(math.acos(cos_t))
        max_turn = max(max_turn, turn)
        chord = pts[i + 1] - pts[i - 1]
        lc = float(np.linalg.norm(chord))
        if lc > 1e-6:
            rel = pts[i] - pts[i - 1]
            dist = abs(float(chord[0] * rel[1] - chord[1] * rel[0])) / lc
            local_w = max(1.0, float(ws[min(i, ws.size - 1)]) if ws.size else 1.0)
            overshoot = max(overshoot, dist / local_w)
    return {
        "entry_slope": round(entry_slope, 5),
        "exit_decay": round(exit_decay, 5),
        "corner_overshoot": round(overshoot, 5),
        "max_turn_deg": round(max_turn, 4),
    }


def _aerial_stats(strokes: list[dict[str, Any]]) -> dict[str, float]:
    energies: list[float] = []
    cos_outs: list[float] = []
    cos_ins: list[float] = []
    ordered = sorted(enumerate(strokes), key=lambda kv: (int(kv[1].get("stroke_index", kv[0] + 1)), kv[0]))
    seq = [s for _, s in ordered]
    for k in range(len(seq) - 1):
        p_prev, p_next = _pts(seq[k]), _pts(seq[k + 1])
        if p_prev.shape[0] < 2 or p_next.shape[0] < 2:
            continue
        p0 = p_prev[-1] / 1000.0
        p1 = p_next[0] / 1000.0
        d = p1 - p0
        chord = float(np.linalg.norm(d))
        if chord < 1e-6:
            continue
        t0 = p_prev[-1] - p_prev[-2]
        t1 = p_next[1] - p_next[0]
        n0, n1 = float(np.linalg.norm(t0)), float(np.linalg.norm(t1))
        if n0 < 1e-9 or n1 < 1e-9:
            continue
        t0, t1 = t0 / n0, t1 / n1
        dhat = d / chord
        cos_outs.append(float(t0 @ dhat))
        cos_ins.append(float(t1 @ dhat))
        # Cubic Hermite with tangent magnitudes scaled by chord length; estimate ∫|γ''|² du.
        m0, m1 = t0 * chord, t1 * chord
        u = np.linspace(0.0, 1.0, 17)
        h00 = 2 * u**3 - 3 * u**2 + 1
        h10 = u**3 - 2 * u**2 + u
        h01 = -2 * u**3 + 3 * u**2
        h11 = u**3 - u**2
        gamma = h00[:, None] * p0 + h10[:, None] * m0 + h01[:, None] * p1 + h11[:, None] * m1
        d2 = np.gradient(np.gradient(gamma, u, axis=0), u, axis=0)
        integrand = np.sum(d2 * d2, axis=1)
        integral = float(np.trapz(integrand, u)) if not hasattr(np, "trapezoid") else float(np.trapezoid(integrand, u))
        energies.append(chord * integral)
    return {
        "energy_mean": round(float(np.mean(energies)), 6) if energies else float("nan"),
        "cos_out_mean": round(float(np.mean(cos_outs)), 5) if cos_outs else float("nan"),
        "cos_in_mean": round(float(np.mean(cos_ins)), 5) if cos_ins else float("nan"),
    }


def extract_glyph_advanced_features(ir: dict[str, Any]) -> dict[str, Any]:
    """Extract all explicit style dimensions for one GlyphIR."""
    strokes = [s for s in (ir.get("strokes") or []) if _pts(s).shape[0] > 0]
    if not strokes:
        return {"scalars": {k: float("nan") for k in ADVANCED_FEATURE_KEYS}, "by_stroke_kind": {}, "support8": []}

    all_pts = np.concatenate([_pts(s) for s in strokes], axis=0)
    xs, ys = all_pts[:, 0], all_pts[:, 1]
    bw, bh = max(1.0, float(xs.max() - xs.min())), max(1.0, float(ys.max() - ys.min()))
    cx, cy = float(xs.mean()), float(ys.mean())
    span = max(bw, bh)
    support: list[float] = []
    for j in range(8):
        phi = j * math.pi / 4.0
        proj = (xs - cx) * math.cos(phi) + (ys - cy) * math.sin(phi)
        support.append(round(float(np.max(proj)) / span, 5))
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
    for st in strokes:
        if str(st.get("kind")) == "heng":
            pts = _pts(st)
            if pts.shape[0] >= 2:
                chord = float(np.linalg.norm(pts[-1] - pts[0]))
                if chord > 1e-6:
                    ang = math.degrees(math.atan2(float(pts[-1, 1] - pts[0, 1]), float(pts[-1, 0] - pts[0, 0])))
                    heng_angles.append(ang)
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
    white = _raster_topology_white(strokes)

    kinds_widths: dict[str, list[float]] = defaultdict(list)
    chord_lengths: list[tuple[float, float, str]] = []
    for st in strokes:
        kind = str(st.get("kind") or "")
        pts = _pts(st)
        ws = _stroke_widths(st, pts.shape[0])
        if ws.size:
            kinds_widths[kind].extend([float(v) for v in ws if v > 0])
        chord = float(np.linalg.norm(pts[-1] - pts[0]))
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
    for st in strokes:
        tip = _tip_corner(st)
        if math.isfinite(tip["entry_slope"]):
            tip_entries.append(tip["entry_slope"])
        if math.isfinite(tip["exit_decay"]):
            tip_exits.append(tip["exit_decay"])
        if math.isfinite(tip["corner_overshoot"]):
            tip_over.append(tip["corner_overshoot"])
        if math.isfinite(tip["max_turn_deg"]):
            tip_turn.append(tip["max_turn_deg"])
        kin = _stroke_kinematics(st)
        kind = str(st.get("kind") or "other")
        for key in ("curvature", "log_width", "asymmetry"):
            kin_by_kind[kind][key].append(kin[key])

    aerial = _aerial_stats(strokes)

    # Global kinematics = mean Legendre coefficient curve across all strokes (ignore NaN per coeff).
    def median_coeffs(key: str) -> list[float]:
        rows = [vals for per_kind in kin_by_kind.values() for vals in per_kind[key]]
        out: list[float] = []
        for i in range(5):
            v = [r[i] for r in rows if i < len(r) and math.isfinite(float(r[i]))]
            out.append(round(float(np.median(v)), 5) if v else float("nan"))
        return out

    kin_curv = median_coeffs("curvature")
    kin_logw = median_coeffs("log_width")
    kin_asym = median_coeffs("asymmetry")

    by_kind: dict[str, Any] = {}
    for kind, data in sorted(kin_by_kind.items()):
        entry: dict[str, Any] = {}
        for dim in ("curvature", "log_width", "asymmetry"):
            rows = data[dim]
            entry[f"{dim}_legendre"] = [round(float(np.median([r[i] for r in rows])), 5) if rows else float("nan") for i in range(5)]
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
    } | {f"kin_curv_legendre_{i}" for i in range(5)} | {f"kin_logw_legendre_{i}" for i in range(5)} | {f"kin_asym_legendre_{i}" for i in range(5)}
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