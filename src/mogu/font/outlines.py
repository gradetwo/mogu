"""Convert GlyphIR strokes into high-density closed ribbon polygons in em-square coordinates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from mogu._native import fit_quad_bezier_ring_native


def _densify_polyline(
    pts: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    max_chord_em: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subdivide polyline segments so every chord length is <= max_chord_em."""
    if len(pts) < 2:
        return pts, w_left, w_right

    out_pts = [pts[0]]
    out_wl = [float(w_left[0])]
    out_wr = [float(w_right[0])]

    for i in range(len(pts) - 1):
        p0, p1 = pts[i], pts[i + 1]
        dist = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(dist / max(1.0, max_chord_em))))
        for s in range(1, steps + 1):
            t = s / float(steps)
            out_pts.append(p0 * (1.0 - t) + p1 * t)
            out_wl.append(float(w_left[i]) * (1.0 - t) + float(w_left[i + 1]) * t)
            out_wr.append(float(w_right[i]) * (1.0 - t) + float(w_right[i + 1]) * t)

    return (
        np.asarray(out_pts, dtype=np.float64),
        np.asarray(out_wl, dtype=np.float64),
        np.asarray(out_wr, dtype=np.float64),
    )


def _interpolate_widths(values: list[float] | None, n_pts: int, default_half: float = 28.0) -> np.ndarray:
    if not values:
        return np.full(n_pts, default_half, dtype=np.float64)
    clean_vals = [max(2.0, float(v)) for v in values if math.isfinite(float(v))]
    if not clean_vals:
        return np.full(n_pts, default_half, dtype=np.float64)
    arr = np.asarray(clean_vals, dtype=np.float64)
    if len(arr) == n_pts:
        return arr
    if len(arr) == 1:
        return np.full(n_pts, float(arr[0]), dtype=np.float64)
    src_x = np.linspace(0.0, 1.0, len(arr))
    dst_x = np.linspace(0.0, 1.0, n_pts)
    return np.interp(dst_x, src_x, arr)


def _cap_points(
    center: np.ndarray,
    tangent: np.ndarray,
    p_left: np.ndarray,
    p_right: np.ndarray,
    style: str,
    *,
    is_exit: bool,
) -> list[np.ndarray]:
    """Generate endcap vertices between p_left and p_right (or vice versa)."""
    direction = tangent if is_exit else -tangent
    half_w = 0.5 * float(np.linalg.norm(p_left - p_right))
    if half_w < 1e-3:
        return []

    s = style.strip().lower().replace("-", "_")
    pointed_styles = {
        "tapered", "pressed_tail", "pointed",
        # yanshi EntryStyle / ExitStyle 实际序列化枚举：露锋、出锋、悬针、燕尾
        "lu_feng", "lufeng", "exposed",
        "chu_feng", "chufeng", "flick",
        "xuan_zhen", "xuanzhen", "needle",
        "yan_wei", "yanwei", "swallowtail",
    }
    square_styles = {"square", "exposed_tip", "chisel", "qie_feng", "qiefeng"}
    if s in pointed_styles:
        tip = center + direction * (half_w * 1.35)
        return [tip]

    if s in square_styles:
        ext = direction * (half_w * 0.35)
        if is_exit:
            return [p_left + ext, p_right + ext]
        return [p_right + ext, p_left + ext]

    # Default: rounded arc approximation (5 intermediate points)
    start_vec = (p_left - center) if is_exit else (p_right - center)
    end_vec = (p_right - center) if is_exit else (p_left - center)
    a0 = math.atan2(float(start_vec[1]), float(start_vec[0]))
    a1 = math.atan2(float(end_vec[1]), float(end_vec[0]))
    mid_dir = math.atan2(float(direction[1]), float(direction[0]))

    def _angle_diff(a: float, b: float) -> float:
        return (b - a + math.pi) % (2 * math.pi) - math.pi

    d_to_mid = _angle_diff(a0, mid_dir)
    d_total = _angle_diff(a0, a1)
    if (d_to_mid > 0 and d_total < 0) or (d_to_mid < 0 and d_total > 0):
        d_total = d_total + (2 * math.pi if d_to_mid > 0 else -2 * math.pi)

    arc_pts: list[np.ndarray] = []
    for k in range(1, 5):
        ang = a0 + d_total * (k / 5.0)
        arc_pts.append(center + np.array([math.cos(ang), math.sin(ang)], dtype=np.float64) * half_w)
    return arc_pts


def _sample_bezier_centerline(
    stroke: dict[str, Any],
    raw_pts: np.ndarray,
    w_left: np.ndarray,
    w_right: np.ndarray,
    max_chord_em: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample stored cubic Bézier segments and carry width samples by arc fraction."""
    bez = stroke.get("centerline_bezier")
    if not isinstance(bez, list) or not bez or len(raw_pts) < 2:
        return None
    segs: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for seg in bez:
        if not isinstance(seg, dict):
            return None
        try:
            p0 = np.asarray(seg["p0"], dtype=np.float64)
            c1 = np.asarray(seg["c1"], dtype=np.float64)
            c2 = np.asarray(seg["c2"], dtype=np.float64)
            p1 = np.asarray(seg["p1"], dtype=np.float64)
        except Exception:
            return None
        if min(len(p0), len(c1), len(c2), len(p1)) < 2:
            return None
        segs.append((p0, c1, c2, p1))
    if not segs:
        return None

    pts: list[np.ndarray] = []
    for si, (p0, c1, c2, p1) in enumerate(segs):
        approx_len = float(np.linalg.norm(c1 - p0) + np.linalg.norm(c2 - c1) + np.linalg.norm(p1 - c2))
        steps = max(2, int(math.ceil(approx_len / max(2.0, max_chord_em))))
        for k in range(steps + 1):
            t = k / float(steps)
            mt = 1.0 - t
            q = (mt ** 3) * p0 + 3.0 * (mt ** 2) * t * c1 + 3.0 * mt * (t ** 2) * c2 + (t ** 3) * p1
            if pts and float(np.linalg.norm(q - pts[-1])) < 1e-3:
                continue
            pts.append(q)
    if len(pts) < 2:
        return None
    arr = np.asarray(pts, dtype=np.float64)

    # Map cumulative arc fraction of the fitted curve onto the original control-point widths.
    orig_len = [0.0]
    for i in range(1, len(raw_pts)):
        orig_len.append(orig_len[-1] + float(np.linalg.norm(raw_pts[i] - raw_pts[i - 1])))
    total_orig = orig_len[-1] if orig_len[-1] > 1e-9 else 1.0
    orig_u = np.asarray([v / total_orig for v in orig_len], dtype=np.float64)

    cur_len = [0.0]
    for i in range(1, len(arr)):
        cur_len.append(cur_len[-1] + float(np.linalg.norm(arr[i] - arr[i - 1])))
    total_cur = cur_len[-1] if cur_len[-1] > 1e-9 else 1.0
    cur_u = np.asarray([v / total_cur for v in cur_len], dtype=np.float64)

    wl = np.interp(cur_u, orig_u, w_left)
    wr = np.interp(cur_u, orig_u, w_right)
    return arr, wl, wr


def stroke_ir_to_polygon(stroke: dict[str, Any], *, max_chord_em: float = 8.0) -> list[tuple[float, float]]:
    """Convert a single StrokeIR dictionary to a closed polygon in em-square coordinates.

    Honors asymmetric brushwork fields `width_left_em` / `width_right_em` (falling back
    to legacy `width_left` / `width_right`, then symmetric `widths_em / 2`).
    """
    raw_pts = np.asarray(stroke.get("centerline_em") or stroke.get("centerline") or [], dtype=np.float64)
    if len(raw_pts) < 2:
        return []

    half_w = [float(w) * 0.5 for w in stroke["widths_em"]] if stroke.get("widths_em") else None
    left_src = stroke.get("width_left_em") or stroke.get("width_left") or half_w
    right_src = stroke.get("width_right_em") or stroke.get("width_right") or half_w
    w_left_raw = _interpolate_widths(left_src, len(raw_pts))
    w_right_raw = _interpolate_widths(right_src, len(raw_pts))
    sampled = _sample_bezier_centerline(stroke, raw_pts, w_left_raw, w_right_raw, max_chord_em)
    if sampled is not None:
        pts, wl, wr = sampled
    else:
        pts, wl, wr = _densify_polyline(raw_pts, w_left_raw, w_right_raw, max_chord_em=max_chord_em)

    n = len(pts)
    tangents = np.zeros_like(pts)
    for i in range(n):
        if i == 0:
            v = pts[1] - pts[0]
        elif i == n - 1:
            v = pts[-1] - pts[-2]
        else:
            v = pts[i + 1] - pts[i - 1]
        norm = float(np.linalg.norm(v))
        if norm < 1e-6:
            v = np.array([1.0, 0.0], dtype=np.float64)
            norm = 1.0
        tangents[i] = v / norm

    # Apply asymmetric corner widening/narrowing only for genuinely angular corner styles.
    # yanshi serializes CornerStyle as round / square_chisel / auto / zhuan_uniform; round and
    # zhuan_uniform (seal-script even thickness) must NOT invent hard brush corners.
    corner_style = str(stroke.get("corner_style", "none")).strip().lower().replace("-", "_")
    corner_widen_styles = {
        "square_chisel", "square", "chisel", "fangzhe", "folded", "sharp", "auto",
    }
    if corner_style in corner_widen_styles and n >= 3:
        for i in range(1, n - 1):
            t_prev = tangents[i - 1]
            t_next = tangents[i + 1]
            cross = float(t_prev[0] * t_next[1] - t_prev[1] * t_next[0])
            dot = float(np.clip(np.dot(t_prev, t_next), -1.0, 1.0))
            turn = math.acos(dot)
            if turn > 0.45:  # noticeable corner (> ~25 deg)
                boost = min(0.35, turn * 0.2)
                if cross > 0:
                    wl[i] *= 1.0 + boost
                    wr[i] *= max(0.65, 1.0 - boost * 0.5)
                else:
                    wr[i] *= 1.0 + boost
                    wl[i] *= max(0.65, 1.0 - boost * 0.5)

    # Left normal = (-ty, tx), Right normal = (ty, -tx)
    normals_l = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
    left_edge = pts + normals_l * wl[:, None]
    right_edge = pts - normals_l * wr[:, None]

    entry_style = str(stroke.get("entry_style", "round"))
    exit_style = str(stroke.get("exit_style", "round"))

    exit_cap = _cap_points(pts[-1], tangents[-1], left_edge[-1], right_edge[-1], exit_style, is_exit=True)
    entry_cap = _cap_points(pts[0], tangents[0], left_edge[0], right_edge[0], entry_style, is_exit=False)

    poly_arr: list[np.ndarray] = []
    poly_arr.extend(left_edge)
    poly_arr.extend(exit_cap)
    poly_arr.extend(right_edge[::-1])
    poly_arr.extend(entry_cap)

    return [(round(float(p[0]), 2), round(float(p[1]), 2)) for p in poly_arr]


def glyph_ir_to_stroke_polygons(ir_doc: dict[str, Any], *, max_chord_em: float = 8.0) -> list[list[tuple[float, float]]]:
    """Convert all strokes in a GlyphIR to closed ribbon polygons."""
    polys: list[list[tuple[float, float]]] = []
    for stroke in ir_doc.get("strokes", []):
        poly = stroke_ir_to_polygon(stroke, max_chord_em=max_chord_em)
        if len(poly) >= 3:
            polys.append(poly)
    return polys


def _point_to_seg_dist(pt: tuple[float, float], a: tuple[float, float], b: tuple[float, float]) -> float:
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = dx * dx + dy * dy
    if l2 <= 1e-12:
        return math.hypot(pt[0] - a[0], pt[1] - a[1])
    t = max(0.0, min(1.0, ((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy) / l2))
    return math.hypot(pt[0] - (a[0] + t * dx), pt[1] - (a[1] + t * dy))


def fit_quadratic_bezier_contours(
    contours: list[list[list[float]]],
    *,
    cusp_angle_deg: float = 55.0,
    max_err_upm: float = 0.8,
) -> list[list[tuple[float, float, bool]]]:
    """Convert dense polygon contours into cusp-preserving TrueType quadratic B-spline points.

    Returns contours of ``(x, y, on_curve)`` tuples. Sharp corners / brush tips (> cusp_angle_deg)
    are locked as on-curve anchor knots; smooth interior runs are fitted with quadratic control
    points within ``max_err_upm``.
    """
    fitted: list[list[tuple[float, float, bool]]] = []
    for ring in contours:
        native_ring = fit_quad_bezier_ring_native(ring, cusp_angle_deg=cusp_angle_deg, max_err_upm=max_err_upm)
        if native_ring is not None:
            if len(native_ring) >= 3:
                fitted.append(native_ring)
            continue
        arr = np.asarray(ring, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 3 or arr.shape[1] < 2:
            continue
        arr = arr[:, :2]
        # Vectorized consecutive deduplication (> 0.25 UPM)
        diffs0 = np.diff(arr, axis=0)
        keep = np.empty(arr.shape[0], dtype=bool)
        keep[0] = True
        keep[1:] = (diffs0[:, 0] * diffs0[:, 0] + diffs0[:, 1] * diffs0[:, 1]) > 0.0625
        arr = arr[keep]
        if arr.shape[0] >= 2:
            d0 = arr[0] - arr[-1]
            if float(d0[0] * d0[0] + d0[1] * d0[1]) <= 0.0625:
                arr = arr[:-1]
        n = arr.shape[0]
        if n < 3:
            continue

        # 1. Vectorized cusp / sharp corner & X/Y extrema detection
        prev_arr = np.roll(arr, 1, axis=0)
        next_arr = np.roll(arr, -1, axis=0)
        v1 = arr - prev_arr
        v2 = next_arr - arr
        l1 = np.hypot(v1[:, 0], v1[:, 1])
        l2 = np.hypot(v2[:, 0], v2[:, 1])
        denom = l1 * l2
        valid = denom > 1e-12
        cos_a = np.ones(n, dtype=np.float64)
        cos_a[valid] = np.clip((v1[valid, 0] * v2[valid, 0] + v1[valid, 1] * v2[valid, 1]) / denom[valid], -1.0, 1.0)
        cos_thresh = math.cos(math.radians(cusp_angle_deg))
        is_cusp = valid & (cos_a <= cos_thresh)
        is_ext = (
            ((arr[:, 0] > prev_arr[:, 0]) & (arr[:, 0] >= next_arr[:, 0]))
            | ((arr[:, 0] < prev_arr[:, 0]) & (arr[:, 0] <= next_arr[:, 0]))
            | ((arr[:, 1] > prev_arr[:, 1]) & (arr[:, 1] >= next_arr[:, 1]))
            | ((arr[:, 1] < prev_arr[:, 1]) & (arr[:, 1] <= next_arr[:, 1]))
        )
        corners = np.flatnonzero(is_cusp | is_ext).tolist()
        if not corners:
            corners = [0, n // 3, (2 * n) // 3]
        dedup = list(zip(arr[:, 0].tolist(), arr[:, 1].tolist()))

        # 2. Fit each span between consecutive anchor knots with quadratic off-curve control points
        out_ring: list[tuple[float, float, bool]] = []
        m = len(corners)
        for ci in range(m):
            i0 = corners[ci]
            i1 = corners[(ci + 1) % m]
            span: list[tuple[float, float]] = [dedup[i0]]
            idx = (i0 + 1) % n
            while idx != i1:
                span.append(dedup[idx])
                idx = (idx + 1) % n
            span.append(dedup[i1])

            out_ring.append((round(span[0][0], 2), round(span[0][1], 2), True))
            if len(span) <= 2:
                continue

            # Recursive midpoint quadratic fit
            stack = [span]
            while stack:
                seg = stack.pop()
                if len(seg) <= 2:
                    continue
                p0, p2 = seg[0], seg[-1]
                mid = seg[len(seg) // 2]
                # Quadratic Bezier passing through mid at t=0.5 has control point C = 2*mid - 0.5*(p0+p2)
                cx = 2.0 * mid[0] - 0.5 * (p0[0] + p2[0])
                cy = 2.0 * mid[1] - 0.5 * (p0[1] + p2[1])
                # Measure max deviation along seg
                max_err = 0.0
                worst_k = len(seg) // 2
                s_len = len(seg) - 1
                for k in range(1, s_len):
                    t = k / s_len
                    bx = (1 - t) * (1 - t) * p0[0] + 2 * (1 - t) * t * cx + t * t * p2[0]
                    by = (1 - t) * (1 - t) * p0[1] + 2 * (1 - t) * t * cy + t * t * p2[1]
                    err = math.hypot(seg[k][0] - bx, seg[k][1] - by)
                    if err > max_err:
                        max_err = err
                        worst_k = k
                if max_err <= max_err_upm or len(seg) <= 3:
                    # Emit off-curve control point (skip if collinear)
                    if _point_to_seg_dist((cx, cy), p0, p2) > 0.35:
                        out_ring.append((round(cx, 2), round(cy, 2), False))
                    if p2 != span[-1]:
                        out_ring.append((round(p2[0], 2), round(p2[1], 2), True))
                else:
                    # Subdivide at worst_k (push right half first so left half pops first)
                    stack.append(seg[worst_k:])
                    stack.append(seg[: worst_k + 1])

        if len(out_ring) >= 3:
            fitted.append(out_ring)
    return fitted
