"""Convert GlyphIR strokes into high-density closed ribbon polygons in em-square coordinates."""

from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np
from mogu._native import fit_quad_bezier_ring_native, stroke_ribbon_sweep_native
from mogu.font.recording import compute_corner_dwell_gauss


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


def _interpolate_widths(values: Any, n_pts: int, default_half: float = 28.0) -> np.ndarray:
    if values is None or len(values) == 0:
        return np.full(n_pts, default_half, dtype=np.float64)
    arr = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.all(finite):
        arr = arr[finite]
    if arr.size == 0:
        return np.full(n_pts, default_half, dtype=np.float64)
    arr = np.maximum(2.0, arr)
    if arr.size == n_pts:
        return arr
    if arr.size == 1:
        return np.full(n_pts, float(arr[0]), dtype=np.float64)
    return np.interp(np.linspace(0.0, 1.0, n_pts), np.linspace(0.0, 1.0, arr.size), arr)


def _cap_points(
    center: np.ndarray,
    tangent: np.ndarray,
    p_left: np.ndarray,
    p_right: np.ndarray,
    style: str,
    *,
    is_exit: bool,
    tip_micro: dict[str, Any] | None = None,
    upem: float = 1000.0,
) -> list[np.ndarray]:
    """Generate endcap vertices between p_left and p_right (or vice versa).

    When ``tip_micro`` (7-parameter ``TipMicroContourIr`` from ``callig-ir/2.1``)
    is present, synthesizes a continuous calligraphy tip contour (protrusion,
    lateral apex offset, sharpness, oblique chisel bevel, and asymmetric
    shoulder bulges). Falls back to discrete 2.0 style enums otherwise.
    """
    dx_t, dy_t = (float(tangent[0]), float(tangent[1])) if is_exit else (-float(tangent[0]), -float(tangent[1]))
    direction = np.array([dx_t, dy_t], dtype=np.float64)
    n_left = np.array([-float(tangent[1]), float(tangent[0])], dtype=np.float64)
    half_w = 0.5 * math.hypot(float(p_left[0] - p_right[0]), float(p_left[1] - p_right[1]))
    if half_w < 1e-3:
        return []

    if isinstance(tip_micro, dict) and "protrusion_em" in tip_micro:
        try:
            raw_prot = float(tip_micro.get("protrusion_em", half_w * 0.8))
            if 0.0 < raw_prot <= 1.0:
                raw_prot *= float(upem)
            prot = max(0.15 * half_w, min(2.6 * half_w, raw_prot))
            lat_off = max(-1.2, min(1.2, float(tip_micro.get("apex_lateral_offset", 0.0))))
            sharp = max(0.0, min(1.0, float(tip_micro.get("apex_sharpness", 0.5))))
            cut_deg = max(-65.0, min(65.0, float(tip_micro.get("cut_angle_deg", 0.0))))
            bevel = max(0.0, min(1.0, float(tip_micro.get("bevel_flatness", 0.0))))
            l_bulge = max(-0.45, min(0.8, float(tip_micro.get("shoulder_bulge_left", tip_micro.get("left_shoulder_bulge", 0.0)))))
            r_bulge = max(-0.45, min(0.8, float(tip_micro.get("shoulder_bulge_right", tip_micro.get("right_shoulder_bulge", 0.0)))))
        except (TypeError, ValueError):
            tip_micro = None
        else:
            # Asymmetric shoulder control points
            sh_l = p_left + n_left * (l_bulge * half_w * 0.45) + direction * (0.22 * prot)
            sh_r = p_right - n_left * (r_bulge * half_w * 0.45) + direction * (0.22 * prot)
            apex = center + direction * prot + n_left * (lat_off * half_w)

            if bevel > 0.12:
                # Chisel / oblique knife-edge flat bevel (Wei-stele / Tang Kai)
                tan_cut = math.tan(math.radians(cut_deg))
                b_half = half_w * (0.25 + 0.65 * bevel)
                p_bl = center + direction * (prot + b_half * tan_cut * 0.45) + n_left * b_half
                p_br = center + direction * (prot - b_half * tan_cut * 0.45) - n_left * b_half
                pts_cap = [sh_l, p_bl, p_br, sh_r] if is_exit else [sh_r, p_br, p_bl, sh_l]
                return pts_cap

            if sharp >= 0.45:
                # Exposed pointed / needle / swallowtail tip with sharp on-curve apex
                pts_cap = [sh_l, apex, sh_r] if is_exit else [sh_r, apex, sh_l]
                return pts_cap

            # Smooth rounded / cangfeng (hidden-tip) Bezier-sampled contour
            p_start, p_end = (p_left, p_right) if is_exit else (p_right, p_left)
            c1, c2 = (sh_l, sh_r) if is_exit else (sh_r, sh_l)
            c1 = c1 + direction * (0.55 * prot)
            c2 = c2 + direction * (0.55 * prot)
            curve_pts: list[np.ndarray] = []
            for k in range(1, 5):
                t = k / 5.0
                mt = 1.0 - t
                q = (mt**3) * p_start + 3.0 * (mt**2) * t * c1 + 3.0 * mt * (t**2) * c2 + (t**3) * p_end
                curve_pts.append(q)
            return curve_pts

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

    chunks: list[np.ndarray] = []
    denom_c = max(2.0, float(max_chord_em))
    for p0, c1, c2, p1 in segs:
        approx_len = (
            math.hypot(float(c1[0] - p0[0]), float(c1[1] - p0[1]))
            + math.hypot(float(c2[0] - c1[0]), float(c2[1] - c1[1]))
            + math.hypot(float(p1[0] - c2[0]), float(p1[1] - c2[1]))
        )
        steps = max(2, int(math.ceil(approx_len / denom_c)))
        t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float64)[:, None]
        mt = 1.0 - t
        q = (mt**3) * p0 + 3.0 * (mt**2) * t * c1 + 3.0 * mt * (t**2) * c2 + (t**3) * p1
        if chunks and math.hypot(float(q[0, 0] - chunks[-1][-1, 0]), float(q[0, 1] - chunks[-1][-1, 1])) < 1e-3:
            q = q[1:]
        if len(q) > 0:
            chunks.append(q)
    if not chunks:
        return None
    arr = np.concatenate(chunks, axis=0)
    if len(arr) >= 2:
        step_d = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        keep = np.empty(len(arr), dtype=bool)
        keep[0] = True
        keep[1:] = step_d >= 1e-3
        arr = arr[keep]
    if len(arr) < 2:
        return None

    orig_d = np.hypot(np.diff(raw_pts[:, 0]), np.diff(raw_pts[:, 1]))
    orig_cum = np.empty(len(raw_pts), dtype=np.float64)
    orig_cum[0] = 0.0
    np.cumsum(orig_d, out=orig_cum[1:])
    orig_u = orig_cum / (float(orig_cum[-1]) if orig_cum[-1] > 1e-9 else 1.0)

    cur_d = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
    cur_cum = np.empty(len(arr), dtype=np.float64)
    cur_cum[0] = 0.0
    np.cumsum(cur_d, out=cur_cum[1:])
    cur_u = cur_cum / (float(cur_cum[-1]) if cur_cum[-1] > 1e-9 else 1.0)

    wl = np.interp(cur_u, orig_u, w_left)
    wr = np.interp(cur_u, orig_u, w_right)
    return arr, wl, wr



def _apply_corner_pivots_to_edges(
    pts: np.ndarray,
    left_edge: np.ndarray,
    right_edge: np.ndarray,
    corner_pivots: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply 6-param ``CornerPivotMicroAction`` outer shoulder ridges and inner corner fillets."""
    if not isinstance(corner_pivots, list) or not corner_pivots or len(pts) < 4:
        return left_edge, right_edge

    seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.empty(len(pts), dtype=np.float64)
    cum[0] = 0.0
    np.cumsum(seg_d, out=cum[1:])
    total = float(cum[-1])
    if total <= 1e-4:
        return left_edge, right_edge

    le = left_edge.copy()
    re = right_edge.copy()
    n = len(pts)
    for pv in corner_pivots:
        if not isinstance(pv, dict):
            continue
        try:
            s_norm = float(pv.get("s_norm", -1.0))
        except (TypeError, ValueError):
            continue
        if not (0.05 <= s_norm <= 0.95):
            continue
        idx = int(np.argmin(np.abs(cum / total - s_norm)))
        idx = max(1, min(n - 2, idx))

        # Outer ridge expansion (sculpting raised calligraphic fold shoulder)
        ridge = pv.get("outer_ridge_offset_em")
        if isinstance(ridge, (list, tuple)) and len(ridge) >= 2:
            rx, ry = float(ridge[0]), float(ridge[1])
            if math.isfinite(rx) and math.isfinite(ry) and math.hypot(rx, ry) > 0.5:
                rvec = np.array([rx, ry], dtype=np.float64)
                # Apply ridge shift to the edge on the same side as rvec
                dl = float(np.dot(le[idx] - pts[idx], rvec))
                dr = float(np.dot(re[idx] - pts[idx], rvec))
                if dl >= dr:
                    le[idx] = le[idx] + rvec * 0.65
                else:
                    re[idx] = re[idx] + rvec * 0.65
                # Smooth inner corner slightly to avoid self-intersection
                inner_r = pv.get("inner_fillet_radius_em")
                if inner_r is not None and float(inner_r) > 1.0:
                    if dl >= dr:
                        re[idx] = 0.5 * re[idx] + 0.25 * (re[idx - 1] + re[idx + 1])
                    else:
                        le[idx] = 0.5 * le[idx] + 0.25 * (le[idx - 1] + le[idx + 1])
    return le, re


def stroke_ir_to_polygon(
    stroke: dict[str, Any],
    *,
    max_chord_em: float = 8.0,
    corner_dwell_gain: float = 0.0,
    chisel: Any = None,
    decarve: Any = None,
    upem: float = 1000.0,
    stroke_index: int = 0,
) -> list[tuple[float, float]]:
    """Convert a single StrokeIR dictionary to a closed polygon in em-square coordinates.

    Honors asymmetric brushwork fields `width_left_em` / `width_right_em` (falling back
    to legacy `width_left` / `width_right`, then symmetric `widths_em / 2`).
    """
    if chisel is not None:
        from .chisel import apply_chisel_physics_to_stroke_ir, resolve_chisel_profile

        resolved_chisel = resolve_chisel_profile(chisel)
        if resolved_chisel is not None:
            stroke = apply_chisel_physics_to_stroke_ir(stroke, resolved_chisel, stroke_index=stroke_index)
    if decarve is not None:
        from .chisel import decarve_stroke_ir, resolve_decarve_profile

        resolved_decarve = resolve_decarve_profile(decarve)
        if resolved_decarve is not None:
            stroke = decarve_stroke_ir(stroke, resolved_decarve)

    def _first_nonempty(*candidates: Any) -> Any:
        for cand in candidates:
            if cand is None:
                continue
            try:
                if len(cand) > 0:
                    return cand
            except TypeError:
                return cand
        return None

    cl_src = _first_nonempty(stroke.get("centerline_em"), stroke.get("centerline"))
    raw_pts = np.asarray(cl_src if cl_src is not None else [], dtype=np.float64)
    if len(raw_pts) < 2:
        return []

    raw_w = _first_nonempty(stroke.get("widths_em"))
    half_w = np.asarray(raw_w, dtype=np.float64) * 0.5 if raw_w is not None else None
    left_src = _first_nonempty(stroke.get("width_left_em"), stroke.get("width_left"), half_w)
    right_src = _first_nonempty(stroke.get("width_right_em"), stroke.get("width_right"), half_w)
    w_left_raw = _interpolate_widths(left_src, len(raw_pts))
    w_right_raw = _interpolate_widths(right_src, len(raw_pts))
    corner_style = str(stroke.get("corner_style", "none")).strip().lower().replace("-", "_")
    corner_widen = corner_style in {
        "square_chisel", "square", "chisel", "fangzhe", "folded", "sharp", "auto",
    }

    sampled = _sample_bezier_centerline(stroke, raw_pts, w_left_raw, w_right_raw, max_chord_em)
    if sampled is not None:
        in_pts, in_wl, in_wr = sampled
        do_densify = False
    else:
        in_pts, in_wl, in_wr = raw_pts, w_left_raw, w_right_raw
        do_densify = True

    gain = max(0.0, float(corner_dwell_gain or 0.0))
    if gain > 0.0 and len(in_pts) >= 3:
        # Consume Hanmo corner-dwell weights from recording.py: pause-and-press pressure
        # at 折/钩 turns pools ink locally, so widen the ribbon around those corners.
        # Use the same default corner/sigma parameters as ink-recording synthesis so
        # glyph outlines and exported recordings agree on where dwell pressure peaks.
        g = compute_corner_dwell_gauss(in_pts[:, :2])
        if np.any(g > 0.0):
            factor = 1.0 + gain * g
            in_wl = np.asarray(in_wl, dtype=np.float64) * factor
            in_wr = np.asarray(in_wr, dtype=np.float64) * factor

    swept = stroke_ribbon_sweep_native(
        in_pts, in_wl, in_wr, max_chord_em,
        do_densify=do_densify,
        corner_widen=corner_widen,
    )
    if swept is not None:
        pts, tangents, left_edge, right_edge = swept
    else:
        if do_densify:
            pts, wl, wr = _densify_polyline(in_pts, in_wl, in_wr, max_chord_em=max_chord_em)
        else:
            pts, wl, wr = in_pts, in_wl.copy(), in_wr.copy()
        n = len(pts)
        v = np.empty_like(pts)
        v[0] = pts[1] - pts[0]
        v[-1] = pts[-1] - pts[-2]
        if n > 2:
            v[1:-1] = pts[2:] - pts[:-2]
        norms = np.hypot(v[:, 0], v[:, 1])
        small = norms < 1e-6
        v[small] = (1.0, 0.0)
        norms[small] = 1.0
        tangents = v / norms[:, None]

        if corner_widen and n >= 3:
            t_prev = tangents[:-2]
            t_next = tangents[2:]
            cross = t_prev[:, 0] * t_next[:, 1] - t_prev[:, 1] * t_next[:, 0]
            dot = np.clip(t_prev[:, 0] * t_next[:, 0] + t_prev[:, 1] * t_next[:, 1], -1.0, 1.0)
            turn = np.arccos(dot)
            mask = turn > 0.45
            if np.any(mask):
                idx = np.nonzero(mask)[0] + 1
                boost = np.minimum(0.35, turn[mask] * 0.2)
                shrink = np.maximum(0.65, 1.0 - boost * 0.5)
                pos = cross[mask] > 0.0
                wl_m = wl[idx]
                wr_m = wr[idx]
                wl[idx] = np.where(pos, wl_m * (1.0 + boost), wl_m * shrink)
                wr[idx] = np.where(pos, wr_m * shrink, wr_m * (1.0 + boost))

        normals_l = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)
        left_edge = pts + normals_l * wl[:, None]
        right_edge = pts - normals_l * wr[:, None]

    left_edge, right_edge = _apply_corner_pivots_to_edges(
        pts, left_edge, right_edge, stroke.get("corner_pivots")
    )

    entry_style = str(stroke.get("entry_style", "round"))
    exit_style = str(stroke.get("exit_style", "round"))
    tips_obj = stroke.get("tips") if isinstance(stroke.get("tips"), dict) else {}
    entry_micro = tips_obj.get("entry_micro") if isinstance(tips_obj, dict) else None
    exit_micro = tips_obj.get("exit_micro") if isinstance(tips_obj, dict) else None

    exit_cap = _cap_points(
        pts[-1], tangents[-1], left_edge[-1], right_edge[-1], exit_style,
        is_exit=True, tip_micro=exit_micro, upem=float(upem),
    )
    entry_cap = _cap_points(
        pts[0], tangents[0], left_edge[0], right_edge[0], entry_style,
        is_exit=False, tip_micro=entry_micro, upem=float(upem),
    )

    parts = [left_edge]
    if exit_cap:
        parts.append(np.asarray(exit_cap, dtype=np.float64))
    parts.append(right_edge[::-1])
    if entry_cap:
        parts.append(np.asarray(entry_cap, dtype=np.float64))
    poly_all = np.round(np.concatenate(parts, axis=0), 2)
    return list(zip(poly_all[:, 0].tolist(), poly_all[:, 1].tolist()))


def estimate_glyph_ink_coverage(ir_doc: dict[str, Any]) -> float:
    """Estimate raw stroke ink coverage (sum of centerline length x mean width / em^2).

    This is a cheap, ordering-independent proxy for how close a glyph already is to the
    raster QA ink-density limits. Overlapping strokes make it an upper-ish estimate; it
    is only used to dampen corner-dwell widening on already dense glyphs.
    """
    total = 0.0
    max_abs = 0.0
    for stroke in ir_doc.get("strokes") or []:
        pts = np.asarray(stroke.get("centerline_em") or stroke.get("centerline") or [], dtype=np.float64)
        if len(pts) < 2:
            continue
        xy = pts[:, :2]
        max_abs = max(max_abs, float(np.max(np.abs(xy))))
        widths = stroke.get("widths_em") or stroke.get("widths")
        if widths:
            mean_w = float(np.mean(np.asarray(widths, dtype=np.float64)))
        else:
            wl = stroke.get("width_left_em") or stroke.get("width_left")
            wr = stroke.get("width_right_em") or stroke.get("width_right")
            if not wl or not wr:
                continue
            mean_w = float(np.mean(np.asarray(wl, dtype=np.float64)) + np.mean(np.asarray(wr, dtype=np.float64)))
        seg = np.diff(xy, axis=0)
        length = float(np.hypot(seg[:, 0], seg[:, 1]).sum())
        total += length * mean_w
    scale = 1000.0 if max_abs > 2.5 else 1.0
    return float(total / max(scale * scale, 1e-9))


def effective_corner_dwell_gain(ir_doc: dict[str, Any], corner_dwell_gain: float) -> float:
    """Return per-glyph corner-dwell gain with a density guard for already-dense glyphs.

    Raster QA flags glyphs whose em ink ratio exceeds 0.72 (or 2-D bodies above ~0.85 bbox
    fill). Unconditional corner widening can push a borderline glyph such as 粗 over that
    hard gate, so fade the gain out between 55% and 75% estimated coverage: normal glyphs
    keep 100% of the impression, dense glyphs receive progressively less until zero.
    """
    gain = max(0.0, float(corner_dwell_gain or 0.0))
    if gain <= 0.0:
        return 0.0
    coverage = estimate_glyph_ink_coverage(ir_doc)
    guard = float(np.clip((0.75 - coverage) / 0.20, 0.0, 1.0))
    return gain * guard


def _smoothstep01(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def _interp_profile(values: Any, n_pts: int, default: float = 0.0) -> np.ndarray:
    if values is None:
        return np.full(n_pts, default, dtype=np.float64)
    try:
        arr = np.asarray(values, dtype=np.float64)
    except (TypeError, ValueError):
        return np.full(n_pts, default, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        return np.full(n_pts, default, dtype=np.float64)
    finite = np.isfinite(arr)
    if not np.all(finite):
        arr = arr[finite]
    if arr.size == 0:
        return np.full(n_pts, default, dtype=np.float64)
    if arr.size == n_pts:
        return arr
    if arr.size == 1:
        return np.full(n_pts, float(arr[0]), dtype=np.float64)
    return np.interp(np.linspace(0.0, 1.0, n_pts), np.linspace(0.0, 1.0, arr.size), arr)


def _dry_brush_band_strokes(
    stroke: dict[str, Any],
    *,
    seed: int = 0,
    dry_threshold: float = 0.18,
    min_total_width_em: float = 26.0,
    min_length_em: float = 80.0,
) -> list[dict[str, Any]] | None:
    """Split a dry high-speed stroke into parallel bristle ribbons (飞白/枯笔).

    The source profile carries per-sample ink ``dryness`` (0..1). High-dryness interior
    samples are rendered as 2-3 longitudinal ribbons separated by narrow white channels
    that follow the stroke normal, while the entry/exit envelope closes the gaps so the
    recorded terminal cap and brush-tip shape remain intact. The returned band strokes
    reuse the regular ribbon sweep / tip micro-contour path unchanged.
    """
    dry_src = stroke.get("dryness_profile")
    if not isinstance(dry_src, list) or len(dry_src) < 3:
        return None
    pts = np.asarray(stroke.get("centerline_em") or stroke.get("centerline") or [], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 4 or pts.shape[1] < 2:
        return None
    pts = pts[:, :2]
    n = pts.shape[0]
    dry = _interp_profile(dry_src, n, 0.0)
    if float(np.max(dry)) <= dry_threshold + 0.03:
        return None

    half = None
    raw_w = stroke.get("widths_em")
    if raw_w is not None and len(raw_w) > 0:
        half = np.asarray(raw_w, dtype=np.float64) * 0.5
    wl = _interpolate_widths(stroke.get("width_left_em", stroke.get("width_left", half)), n)
    wr = _interpolate_widths(stroke.get("width_right_em", stroke.get("width_right", half)), n)
    total = wl + wr
    mean_w = float(np.mean(total))
    if mean_w < float(min_total_width_em):
        return None

    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    length = float(cum[-1])
    if length < float(min_length_em):
        return None
    s = cum / length

    env = np.clip(
        (dry - dry_threshold) / max(0.08, max(0.46, float(np.max(dry))) - dry_threshold),
        0.0,
        1.0,
    )
    # Only true wide brush sweeps separate into bristle ribbons; hairline thread bodies
    # (e.g. Shoujin heng/shu <~24 UPM) remain clean and connected.
    env *= _smoothstep01((total - 24.0) / 12.0)
    # Keep the recorded entry/exit terminal shape coherent: close the slits at both ends.
    env *= _smoothstep01(s / 0.12) * _smoothstep01((1.0 - s) / 0.12)
    # 侧锋铺毫 (flattened nib) spreads bristles wider and dries faster; consume the
    # measured nib-flatness profile when the IR carries it.
    flat = _interp_profile(stroke.get("nib_flatness_profile"), n, 0.3)
    # Side-brush (侧锋) contact patch spreads ink unevenly across the nib; use the
    # measured left/right asymmetry profile as an additional flat-nib proxy when the
    # per-sample nib flatness is absent or mild.
    face = _interp_profile(stroke.get("brush_face_profile"), n, 0.0)
    side = np.abs(face)
    flat_eff = np.clip(flat + 0.30 * side, 0.0, 1.0)
    env *= np.clip(0.85 + 0.35 * (flat_eff - 0.3), 0.70, 1.25)
    # Faster travel carries less ink (飞白 stronger); heavy pressure presses more ink
    # out of the nib and closes the dry channels slightly.
    speed = _interp_profile(stroke.get("speed_profile"), n, 0.5)
    press = _interp_profile(stroke.get("pressure_profile"), n, 0.7)
    env *= np.clip(0.84 + 0.30 * speed, 0.80, 1.16)
    env *= np.clip(1.08 - 0.30 * (press - 0.5), 0.80, 1.15)
    # Consume measured edge_mode: dry/rough/feathered edges open the bristle
    # channels further, crisp/smooth edges keep the ribbon tighter.
    edge_mode = str(stroke.get("edge_mode") or "").strip().lower()
    edge_gain = {"dry": 1.18, "rough": 1.12, "feathered": 1.06, "crisp": 0.94, "smooth": 0.88}
    if edge_mode in edge_gain:
        env *= edge_gain[edge_mode]
    env = np.clip(env, 0.0, 1.0)
    env = np.convolve(np.pad(env, (1, 1), mode="edge"), np.array([0.20, 0.60, 0.20]), mode="valid")
    if float(np.max(env)) < 0.18:
        return None

    n_bands = 3 if (mean_w >= 38.0 and float(np.max(dry)) >= 0.26) else 2
    # Deterministic multi-frequency bristle noise: real 飞白 breaks into irregular
    # dry streaks (not a regular sinusoid), but font builds must stay reproducible.
    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    ph = rng.uniform(0.0, 2.0 * math.pi, 3)
    fine_noise = (
        0.50 * np.sin(s * length * 0.055 + ph[0])
        + 0.30 * np.sin(s * length * 0.117 + ph[1])
        + 0.20 * np.sin(s * length * 0.023 + ph[2])
    )
    fine_noise = 0.5 + 0.5 * np.clip(fine_noise / 0.85, -1.0, 1.0)
    phase = (float(len(pts)) * 0.61 + mean_w * 0.13)
    pulse = 0.35 + 0.65 * (0.5 + 0.5 * np.sin(s * length * 0.16 + phase))
    env *= pulse * (0.86 + 0.28 * fine_noise)
    env = np.clip(env, 0.0, 1.0)
    gap = env * (0.045 if n_bands == 3 else 0.065) * (0.86 + 0.28 * fine_noise)
    gap = np.maximum(gap, env * 0.014)
    band_u = (2.0 - float(n_bands - 1) * 2.0 * gap) / float(n_bands)

    v = np.empty_like(pts)
    v[0] = pts[1] - pts[0]
    v[-1] = pts[-1] - pts[-2]
    if n > 2:
        v[1:-1] = pts[2:] - pts[:-2]
    norms = np.hypot(v[:, 0], v[:, 1])
    norms[norms < 1e-6] = 1.0
    tangents = v / norms[:, None]
    normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=1)

    def _signed_radius(u: np.ndarray) -> np.ndarray:
        return np.where(u >= 0.0, u * wl, u * wr)

    out: list[dict[str, Any]] = []
    for k in range(n_bands):
        u0 = -1.0 + float(k) * (band_u + 2.0 * gap)
        u1 = u0 + band_u
        lo = _signed_radius(u0)
        hi = _signed_radius(u1)
        wob = (
            0.018 * np.sin(s * length * 0.085 + float(k) * 1.9 + 0.7)
            + 0.010 * np.sin(s * length * 0.173 + float(k) * 1.3 + ph[1])
        ) * env * total
        if k > 0:
            lo = lo + wob
        if k < n_bands - 1:
            hi = hi - wob
        center_off = 0.5 * (lo + hi)
        band_wl = np.maximum(1.2, hi - center_off)
        band_wr = np.maximum(1.2, center_off - lo)
        band_pts = pts + normals * center_off[:, None]
        bstroke = {key: val for key, val in stroke.items() if key not in ("centerline_bezier", "centerline_mean_em")}
        bstroke["centerline_em"] = [[round(float(x), 2), round(float(y), 2)] for x, y in band_pts]
        bstroke["width_left_em"] = [round(float(x), 2) for x in band_wl]
        bstroke["width_right_em"] = [round(float(x), 2) for x in band_wr]
        bstroke["widths_em"] = [round(float(x + y), 2) for x, y in zip(band_wl, band_wr)]
        out.append(bstroke)
    return out


def glyph_ir_to_stroke_polygons(
    ir_doc: dict[str, Any],
    *,
    max_chord_em: float = 8.0,
    corner_dwell_gain: float = 0.0,
    chisel: Any = None,
    decarve: Any = None,
    upem: float = 1000.0,
) -> list[list[tuple[float, float]]]:
    """Convert all strokes in a GlyphIR to closed ribbon polygons.

    Optionally applies ``chisel`` (single-blade stone carving) and/or ``decarve``
    (analytical rubbing-to-brush restoration with density-guarded ink-meat recovery).
    """
    work_doc = ir_doc
    if chisel is not None:
        from .chisel import apply_chisel_physics_to_glyph_ir

        work_doc = apply_chisel_physics_to_glyph_ir(work_doc, chisel)
    if decarve is not None:
        from .chisel import decarve_glyph_ir

        work_doc = decarve_glyph_ir(work_doc, decarve)

    gain = effective_corner_dwell_gain(work_doc, corner_dwell_gain)
    glyph_seed = zlib.crc32(
        str(work_doc.get("glyph_id") or work_doc.get("char") or "").encode("utf-8")
    ) & 0xFFFFFFFF
    polys: list[list[tuple[float, float]]] = []
    for idx, stroke in enumerate(work_doc.get("strokes", [])):
        dry_bands = _dry_brush_band_strokes(
            stroke, seed=(glyph_seed ^ (idx * 0x9E3779B1)) & 0xFFFFFFFF
        )
        if dry_bands:
            for band in dry_bands:
                poly = stroke_ir_to_polygon(
                    band,
                    max_chord_em=max_chord_em,
                    corner_dwell_gain=gain,
                    upem=upem,
                    stroke_index=idx,
                )
                if len(poly) >= 3:
                    polys.append(poly)
            continue
        poly = stroke_ir_to_polygon(
            stroke,
            max_chord_em=max_chord_em,
            corner_dwell_gain=gain,
            upem=upem,
            stroke_index=idx,
        )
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


def _fitted_ring_bbox_ok(fitted_ring: list[tuple[float, float, bool]], ring: Any, tol: float = 0.75) -> bool:
    """Guard against quadratic control-point overshoot.

    A quadratic off-curve control point may extrapolate far outside the source
    polygon for tight cusp spans (e.g. ``C = 2*mid - 0.5*(p0+p2)``), inflating the
    glyf bounding box well past the em-safe box even though the curve itself is
    close to the polygon.  Reject any fitted ring whose control points leave the
    source contour bbox by more than ``tol`` UPM so the caller can fall back to a
    plain polygon outline for that ring.
    """
    src = np.asarray(ring, dtype=np.float64)
    if src.ndim != 2 or src.shape[0] < 3:
        return True
    x0, y0 = float(np.min(src[:, 0])), float(np.min(src[:, 1]))
    x1, y1 = float(np.max(src[:, 0])), float(np.max(src[:, 1]))
    for px, py, _on in fitted_ring:
        if px < x0 - tol or px > x1 + tol or py < y0 - tol or py > y1 + tol:
            return False
    return True


def _polygon_ring_points(ring: Any) -> list[tuple[float, float, bool]]:
    """Emit a contour ring as on-curve polygon points (deduped, rounded)."""
    arr = np.asarray(ring, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 3:
        return []
    pts: list[tuple[float, float, bool]] = []
    for x, y in arr[:, :2].tolist():
        p = (round(float(x), 2), round(float(y), 2), True)
        if not pts or (pts[-1][0], pts[-1][1]) != (p[0], p[1]):
            pts.append(p)
    if len(pts) > 1 and (pts[0][0], pts[0][1]) == (pts[-1][0], pts[-1][1]):
        pts.pop()
    return pts


def fit_quadratic_bezier_contours(
    contours: list[list[list[float]]],
    *,
    cusp_angle_deg: float = 55.0,
    max_err_upm: float = 0.8,
) -> list[list[tuple[float, float, bool]]]:
    """Convert dense polygon contours into cusp-preserving TrueType quadratic B-spline points.

    Returns contours of ``(x, y, on_curve)`` tuples. Sharp corners / brush tips (> cusp_angle_deg)
    are locked as on-curve anchor knots; smooth interior runs are fitted with quadratic control
    points within ``max_err_upm``. Any ring whose fitted control points overshoot the source
    contour bounding box is emitted as a plain polygon ring instead (no bbox inflation).
    """
    fitted: list[list[tuple[float, float, bool]]] = []
    for ring in contours:
        native_ring = fit_quad_bezier_ring_native(ring, cusp_angle_deg=cusp_angle_deg, max_err_upm=max_err_upm)
        if native_ring is not None:
            if len(native_ring) >= 3:
                if _fitted_ring_bbox_ok(native_ring, ring):
                    fitted.append(native_ring)
                else:
                    poly_ring = _polygon_ring_points(ring)
                    if len(poly_ring) >= 3:
                        fitted.append(poly_ring)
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
            stack = [(span, True)]
            while stack:
                seg, is_last = stack.pop()
                if len(seg) <= 2:
                    if not is_last and len(seg) == 2:
                        out_ring.append((round(seg[-1][0], 2), round(seg[-1][1], 2), True))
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
                    if not is_last:
                        out_ring.append((round(p2[0], 2), round(p2[1], 2), True))
                else:
                    # Subdivide at worst_k (push right half first so left half pops first)
                    stack.append((seg[worst_k:], is_last))
                    stack.append((seg[: worst_k + 1], False))

        if len(out_ring) >= 3:
            if _fitted_ring_bbox_ok(out_ring, ring):
                fitted.append(out_ring)
            else:
                poly_ring = _polygon_ring_points(ring)
                if len(poly_ring) >= 3:
                    fitted.append(poly_ring)
    return fitted


def _legacy_enum_cap_commands(
    neck_center: tuple[float, float],
    outward_tangent: tuple[float, float],
    w_left: float,
    w_right: float,
    fallback_style: str = "round",
) -> list[tuple]:
    tx, ty = outward_tangent
    nx, ny = -ty, tx
    w_bar = 0.5 * (w_left + w_right)
    p_right = (neck_center[0] - nx * w_right, neck_center[1] - ny * w_right)
    p_left = (neck_center[0] + nx * w_left, neck_center[1] + ny * w_left)
    s = fallback_style.strip().lower().replace("-", "_")
    if s in {"tapered", "pressed_tail", "pointed", "lu_feng", "lufeng", "exposed", "chu_feng", "chufeng", "flick", "xuan_zhen", "xuanzhen", "needle", "yan_wei", "yanwei", "swallowtail"}:
        tip = (neck_center[0] + tx * (1.35 * w_bar), neck_center[1] + ty * (1.35 * w_bar))
        return [("line", tip), ("line", p_left)]
    if s in {"square", "exposed_tip", "chisel", "qie_feng", "qiefeng"}:
        ext = 0.35 * w_bar
        return [
            ("line", (p_right[0] + tx * ext, p_right[1] + ty * ext)),
            ("line", (p_left[0] + tx * ext, p_left[1] + ty * ext)),
            ("line", p_left),
        ]
    k = 0.55228475
    c1 = (p_right[0] + tx * (k * w_right), p_right[1] + ty * (k * w_right))
    c2 = (p_left[0] + tx * (k * w_left), p_left[1] + ty * (k * w_left))
    return [("cubic", c1, c2, p_left)]


def build_micro_tip_cap_commands(
    neck_center: tuple[float, float],
    outward_tangent: tuple[float, float],
    w_left: float,
    w_right: float,
    micro: dict[str, Any] | None,
    fallback_style: str = "round",
    upem: float = 1000.0,
) -> list[tuple]:
    """Build TrueType/CFF cubic+line endcap commands from 7-param ``TipMicroContourIr``.

    Sweeps from right neck ``P_R`` to left neck ``P_L``. Supports sharp ``C^0``
    on-curve cusps, oblique knife-edge flat bevels (``bevel_flatness > 0.12``),
    and asymmetric shoulder bulges/waists.
    """
    if not isinstance(micro, dict) or not micro:
        return _legacy_enum_cap_commands(neck_center, outward_tangent, w_left, w_right, fallback_style)

    tx, ty = float(outward_tangent[0]), float(outward_tangent[1])
    t_norm = math.hypot(tx, ty)
    if t_norm > 1e-9:
        tx /= t_norm
        ty /= t_norm
    nx, ny = -ty, tx
    w_bar = 0.5 * (w_left + w_right)

    p_right = (neck_center[0] - nx * w_right, neck_center[1] - ny * w_right)
    p_left = (neck_center[0] + nx * w_left, neck_center[1] + ny * w_left)

    raw_prot = float(micro.get("protrusion_em", 0.03))
    prot = max(0.0, raw_prot * upem if raw_prot <= 1.0 else raw_prot)
    lat_off = float(micro.get("apex_lateral_offset", 0.0)) * w_bar
    sharpness = min(1.0, max(0.0, float(micro.get("apex_sharpness", 0.4))))
    bulge_l = float(micro.get("shoulder_bulge_left", micro.get("left_shoulder_bulge", 0.0)))
    bulge_r = float(micro.get("shoulder_bulge_right", micro.get("right_shoulder_bulge", 0.0)))
    bevel_flat = min(1.0, max(0.0, float(micro.get("bevel_flatness", 0.0))))
    cut_rad = math.radians(float(micro.get("cut_angle_deg", 0.0)))

    apex = (
        neck_center[0] + tx * prot + nx * lat_off,
        neck_center[1] + ty * prot + ny * lat_off,
    )
    tip_handle_scale = (1.0 - sharpness) * 0.55 * w_bar

    if bevel_flat <= 0.12:
        c1_r = (
            p_right[0] + tx * (0.48 * prot) - nx * (bulge_r * w_right),
            p_right[1] + ty * (0.48 * prot) - ny * (bulge_r * w_right),
        )
        c2_r = (
            apex[0] - nx * tip_handle_scale - tx * (0.15 * tip_handle_scale),
            apex[1] - ny * tip_handle_scale - ty * (0.15 * tip_handle_scale),
        )
        c1_l = (
            apex[0] + nx * tip_handle_scale - tx * (0.15 * tip_handle_scale),
            apex[1] + ny * tip_handle_scale - ty * (0.15 * tip_handle_scale),
        )
        c2_l = (
            p_left[0] + tx * (0.48 * prot) + nx * (bulge_l * w_left),
            p_left[1] + ty * (0.48 * prot) + ny * (bulge_l * w_left),
        )
        return [
            ("cubic", c1_r, c2_r, apex),
            ("cubic", c1_l, c2_l, p_left),
        ]

    ux = -tx * math.sin(cut_rad) + nx * math.cos(cut_rad)
    uy = -ty * math.sin(cut_rad) + ny * math.cos(cut_rad)
    half_facet = 0.5 * bevel_flat * (w_left + w_right)

    apex_r = (apex[0] - ux * half_facet, apex[1] - uy * half_facet)
    apex_l = (apex[0] + ux * half_facet, apex[1] + uy * half_facet)

    c1_r = (
        p_right[0] + tx * (0.55 * prot) - nx * (bulge_r * w_right),
        p_right[1] + ty * (0.55 * prot) - ny * (bulge_r * w_right),
    )
    c2_r = (
        apex_r[0] - tx * (0.25 * prot * (1.0 - sharpness)),
        apex_r[1] - ty * (0.25 * prot * (1.0 - sharpness)),
    )
    c1_l = (
        apex_l[0] - tx * (0.25 * prot * (1.0 - sharpness)),
        apex_l[1] - ty * (0.25 * prot * (1.0 - sharpness)),
    )
    c2_l = (
        p_left[0] + tx * (0.55 * prot) + nx * (bulge_l * w_left),
        p_left[1] + ty * (0.55 * prot) + ny * (bulge_l * w_left),
    )
    return [
        ("cubic", c1_r, c2_r, apex_r),
        ("line", apex_l),
        ("cubic", c1_l, c2_l, p_left),
    ]
