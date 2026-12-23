"""Convert GlyphIR strokes into high-density closed ribbon polygons in em-square coordinates."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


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
