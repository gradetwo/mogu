"""6-DoF Calligraphic Organ Bank, Role-Conditioned Stroke Distributions,
Arch Bowing (内擫/外拓), and 8-DoF Global Posture Cage extraction.

All algorithms are deterministic, zero-DL computational geometry + robust statistics.
"""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np

from mogu.stats.robust import robust_summary

ORGAN_BANK_SCHEMA_VERSION = "organ-bank/1.0"
ORGAN_RESAMPLE_N = 6


def _extract_stroke_arrays(
    stroke: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (pts [N,2], width_left [N], width_right [N], nib_angle_deg)."""
    raw_pts = stroke.get("centerline_em") or []
    pts = np.asarray(
        [[float(p[0]), float(p[1])] for p in raw_pts if isinstance(p, (list, tuple)) and len(p) >= 2],
        dtype=np.float64,
    )
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0), np.zeros(0), 45.0

    def _resample_1d(vals: list[Any], fallback: float) -> np.ndarray:
        clean = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
        if not clean:
            return np.full(n, fallback, dtype=np.float64)
        if len(clean) == n:
            return np.asarray(clean, dtype=np.float64)
        xs = np.linspace(0.0, 1.0, len(clean))
        xq = np.linspace(0.0, 1.0, n)
        return np.interp(xq, xs, clean)

    full_w = stroke.get("widths_em")
    if full_w is None or len(full_w) == 0:
        full_w = stroke.get("width_profile_em")
    has_wl = stroke.get("width_left_em") is not None and len(stroke.get("width_left_em")) > 0
    has_wr = stroke.get("width_right_em") is not None and len(stroke.get("width_right_em")) > 0
    wl_raw = stroke.get("width_left_em") if has_wl else (full_w if full_w is not None else [])
    wr_raw = stroke.get("width_right_em") if has_wr else (full_w if full_w is not None else [])
    default_half = max(5.0, float(stroke.get("brush_size_em") or stroke.get("width_em") or 40.0) * 0.5)
    wl = _resample_1d(wl_raw, default_half)
    wr = _resample_1d(wr_raw, default_half)
    if not has_wl and full_w is not None and len(full_w) > 0:
        wl = wl * 0.5
    if not has_wr and full_w is not None and len(full_w) > 0:
        wr = wr * 0.5

    nib_angle = float(stroke.get("nib_angle_deg") or 45.0)
    if not math.isfinite(nib_angle):
        nib_angle = 45.0
    return pts, np.maximum(wl, 1.0), np.maximum(wr, 1.0), nib_angle


def _arc_lengths(pts: np.ndarray) -> np.ndarray:
    if len(pts) <= 1:
        return np.zeros(len(pts), dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seglens = np.hypot(diffs[:, 0], diffs[:, 1])
    return np.concatenate([[0.0], np.cumsum(seglens)])


def _sample_frenet_segment(
    pts: np.ndarray,
    wl: np.ndarray,
    wr: np.ndarray,
    s0: float,
    s1: float,
    k: int = ORGAN_RESAMPLE_N,
) -> tuple[list[list[float]], list[float], list[float]] | None:
    """Sample stroke sub-interval [s0, s1] in local Frenet-Serret chord frame."""
    if len(pts) < 2 or s1 <= s0 + 1e-4:
        return None
    cum = _arc_lengths(pts)
    total_len = float(cum[-1])
    if total_len < 15.0:
        return None
    s_norm = cum / total_len
    # Chord frame of the full stroke
    chord_vec = pts[-1] - pts[0]
    chord_len = float(math.hypot(chord_vec[0], chord_vec[1]))
    if chord_len < 10.0:
        return None
    ux, uy = chord_vec[0] / chord_len, chord_vec[1] / chord_len
    # Normal vector (-uy, ux)
    nx, ny = -uy, ux

    med_w = float(np.median(wl + wr))
    if med_w <= 1e-3:
        med_w = 20.0

    sq = np.linspace(s0, s1, k)
    px = np.interp(sq, s_norm, pts[:, 0])
    py = np.interp(sq, s_norm, pts[:, 1])
    wli = np.interp(sq, s_norm, wl)
    wri = np.interp(sq, s_norm, wr)

    # Anchor local origin at segment start (or midpoint for corners)
    ox, oy = float(px[0]), float(py[0])
    seg_scale = max(10.0, chord_len * (s1 - s0))
    delta_uv: list[list[float]] = []
    wl_ratios: list[float] = []
    wr_ratios: list[float] = []
    for i in range(k):
        dx = float(px[i]) - ox
        dy = float(py[i]) - oy
        u = (dx * ux + dy * uy) / seg_scale
        v = (dx * nx + dy * ny) / seg_scale
        delta_uv.append([round(u, 4), round(v, 4)])
        wl_ratios.append(round(float(wli[i] / (med_w * 0.5)), 4))
        wr_ratios.append(round(float(wri[i] / (med_w * 0.5)), 4))
    return delta_uv, wl_ratios, wr_ratios


def _detect_corner_s(pts: np.ndarray, min_turn_deg: float = 35.0) -> float | None:
    """Return normalized arc position s_c of the sharpest interior corner >= min_turn_deg."""
    if len(pts) < 3:
        return None
    cum = _arc_lengths(pts)
    total = float(cum[-1])
    if total < 20.0:
        return None
    best_turn = 0.0
    best_s = None
    for i in range(1, len(pts) - 1):
        v1 = pts[i] - pts[i - 1]
        v2 = pts[i + 1] - pts[i]
        l1 = float(math.hypot(v1[0], v1[1]))
        l2 = float(math.hypot(v2[0], v2[1]))
        if l1 < 1e-3 or l2 < 1e-3:
            continue
        cos_a = max(-1.0, min(1.0, float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))))
        turn = math.degrees(math.acos(cos_a))
        s = float(cum[i] / total)
        if 0.12 <= s <= 0.88 and turn >= min_turn_deg and turn > best_turn:
            best_turn = turn
            best_s = s
    return best_s


def extract_organ_bank(
    irs: list[dict[str, Any]],
    weights: list[float] | None = None,
    *,
    max_prototypes: int = 36,
) -> list[dict[str, Any]]:
    """Extract 6-DoF calligraphic organ prototypes (entry / corner / exit) in Frenet frame."""
    if not irs:
        return []
    wts = weights if weights and len(weights) == len(irs) else [1.0] * len(irs)

    buckets: dict[tuple[str, str, str], list[tuple[list[list[float]], list[float], list[float], float, float]]] = defaultdict(list)

    for ir, w in zip(irs, wts):
        if w <= 0.0:
            continue
        for st in ir.get("strokes") or []:
            kind = str(st.get("kind") or "heng")
            pts, wl, wr, nib_angle = _extract_stroke_arrays(st)
            if len(pts) < 2:
                continue
            entry_style = str(st.get("entry_style") or "round")
            exit_style = str(st.get("exit_style") or "round")
            corner_style = str(st.get("corner_style") or "round")

            entry_seg = _sample_frenet_segment(pts, wl, wr, 0.0, 0.18)
            if entry_seg is not None:
                buckets[("entry", kind, entry_style)].append((*entry_seg, nib_angle, float(w)))

            exit_seg = _sample_frenet_segment(pts, wl, wr, 0.80, 1.0)
            if exit_seg is not None:
                buckets[("exit", kind, exit_style)].append((*exit_seg, nib_angle, float(w)))

            sc = _detect_corner_s(pts)
            if sc is not None:
                c0 = max(0.0, sc - 0.12)
                c1 = min(1.0, sc + 0.12)
                corner_seg = _sample_frenet_segment(pts, wl, wr, c0, c1)
                if corner_seg is not None:
                    buckets[("corner", kind, corner_style)].append((*corner_seg, nib_angle, float(w)))

    prototypes: list[dict[str, Any]] = []
    for (organ_class, kind, style_label), samples in buckets.items():
        if not samples:
            continue
        sample_w = [s[4] for s in samples]
        k = ORGAN_RESAMPLE_N
        med_uv: list[list[float]] = []
        med_wl: list[float] = []
        med_wr: list[float] = []
        for idx in range(k):
            us = [s[0][idx][0] for s in samples]
            vs = [s[0][idx][1] for s in samples]
            wls = [s[1][idx] for s in samples]
            wrs = [s[2][idx] for s in samples]
            med_uv.append([
                round(float(robust_summary(us, sample_w)["median"]), 4),
                round(float(robust_summary(vs, sample_w)["median"]), 4),
            ])
            med_wl.append(round(max(0.25, min(2.5, float(robust_summary(wls, sample_w)["median"]))), 4))
            med_wr.append(round(max(0.25, min(2.5, float(robust_summary(wrs, sample_w)["median"]))), 4))
        nib_summary = robust_summary([s[3] for s in samples], sample_w)
        nib_med = float(nib_summary["median"])
        prototypes.append({
            "schema_version": ORGAN_BANK_SCHEMA_VERSION,
            "organ_class": organ_class,
            "stroke_kind": kind,
            "style_label": style_label,
            "delta_uv": med_uv,
            "width_left_ratio": med_wl,
            "width_right_ratio": med_wr,
            "nib_angle_deg": round(nib_med, 2),
            "sample_count": len(samples),
            "n_eff": round(float(nib_summary.get("n_eff", len(samples))), 3),
        })

    prototypes.sort(key=lambda p: (-int(p["sample_count"]), p["organ_class"], p["stroke_kind"], p["style_label"]))
    return prototypes[:max_prototypes]


def _infer_stroke_role(
    stroke: dict[str, Any],
    idx: int,
    glyph_bbox: tuple[float, float, float, float],
    chassis_row: dict[str, Any] | None,
) -> str:
    """Resolve structural role (primary / frame / secondary) from stroke metadata, L0 chassis, or geometry."""
    explicit = str(stroke.get("structural_role") or stroke.get("role") or "").strip().lower()
    if explicit in ("primary", "frame", "secondary"):
        return explicit

    if chassis_row:
        roles = chassis_row.get("stroke_roles") or chassis_row.get("roles") or []
        if isinstance(roles, list) and idx < len(roles):
            r = str(roles[idx] or "").strip().lower()
            if r in ("primary", "frame", "secondary"):
                return r

    pts = stroke.get("centerline_em") or []
    if len(pts) < 2:
        return "secondary"
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    gx0, gy0, gx1, gy1 = glyph_bbox
    gw = max(1.0, gx1 - gx0)
    gh = max(1.0, gy1 - gy0)
    sw = max(xs) - min(xs)
    sh = max(ys) - min(ys)
    kind = str(stroke.get("kind") or "")
    # Long spanning horizontal / vertical / na are primary structural spines
    if kind in ("heng", "na") and sw / gw >= 0.72:
        return "primary"
    if kind in ("shu", "pie", "gou") and sh / gh >= 0.72:
        return "primary"
    # Outer left/right/top/bottom boundary pillars act as frame
    cx = sum(xs) / len(xs)
    cy = sum(ys) / len(ys)
    nx = (cx - gx0) / gw
    ny = (cy - gy0) / gh
    if kind == "shu" and sh / gh >= 0.35 and (nx <= 0.25 or nx >= 0.75):
        return "frame"
    if kind == "heng" and sw / gw >= 0.45 and (ny <= 0.22 or ny >= 0.78):
        return "frame"
    return "secondary"


def extract_role_conditioned_distributions(
    irs: list[dict[str, Any]],
    weights: list[float] | None = None,
    chassis_map: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Aggregate (stroke_kind, structural_role) distributions with overhang, width, and chord angle."""
    if not irs:
        return {}
    wts = weights if weights and len(weights) == len(irs) else [1.0] * len(irs)
    cmap = chassis_map or {}

    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    bucket_w: dict[str, list[float]] = defaultdict(list)

    for ir, w in zip(irs, wts):
        if w <= 0.0:
            continue
        strokes = ir.get("strokes") or []
        all_pts = [
            (float(p[0]), float(p[1]))
            for st in strokes
            for p in (st.get("centerline_em") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        if not all_pts:
            continue
        gx0 = min(p[0] for p in all_pts)
        gx1 = max(p[0] for p in all_pts)
        gy0 = min(p[1] for p in all_pts)
        gy1 = max(p[1] for p in all_pts)
        gw = max(10.0, gx1 - gx0)
        gh = max(10.0, gy1 - gy0)
        bbox = (gx0, gy0, gx1, gy1)
        cr = cmap.get(str(ir.get("char") or ""))

        # Compute glyph median stroke width for normalized width_ratio (cache parsed arrays)
        parsed_strokes = [_extract_stroke_arrays(st) for st in strokes]
        stroke_widths: list[float] = []
        for _, wl, wr, _ in parsed_strokes:
            if len(wl):
                stroke_widths.append(float(np.median(wl + wr)))
        glyph_med_w = float(np.median(stroke_widths)) if stroke_widths else 40.0
        glyph_med_w = max(4.0, glyph_med_w)

        for idx, (st, (pts, wl, wr, _)) in enumerate(zip(strokes, parsed_strokes)):
            if len(pts) < 2:
                continue
            kind = str(st.get("kind") or "heng")
            role = _infer_stroke_role(st, idx, bbox, cr)
            key = f"{kind}:{role}"
            dx = float(pts[-1, 0] - pts[0, 0])
            dy = float(pts[-1, 1] - pts[0, 1])
            chord = math.hypot(dx, dy)
            if chord < 5.0:
                continue
            angle = math.degrees(math.atan2(dy, dx))
            med_w = float(np.median(wl + wr))
            span_ref = gw if abs(dx) >= abs(dy) else gh
            overhang_ratio = chord / max(10.0, span_ref)

            buckets[key]["width_em"].append(med_w)
            buckets[key]["width_ratio"].append(med_w / glyph_med_w)
            buckets[key]["overhang_ratio"].append(overhang_ratio)
            buckets[key]["chord_angle_deg"].append(angle)
            buckets[key]["length_em"].append(chord)
            bucket_w[key].append(float(w))

    out: dict[str, dict[str, Any]] = {}
    for key, metrics in sorted(buckets.items()):
        kind, role = key.split(":", 1)
        ws = bucket_w[key]
        out[key] = {
            "kind": kind,
            "role": role,
            "width_em": robust_summary(metrics["width_em"], ws),
            "width_ratio": robust_summary(metrics["width_ratio"], ws),
            "overhang_ratio": robust_summary(metrics["overhang_ratio"], ws),
            "chord_angle_deg": robust_summary(metrics["chord_angle_deg"], ws),
            "length_em": robust_summary(metrics["length_em"], ws),
        }
    return out


def compute_arch_bowing_coeff(
    irs: list[dict[str, Any]],
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Quantify inward (内擫 < 0) vs outward (外拓 > 0) bowing of left/right vertical frame pillars."""
    if not irs:
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "sample_count": 0, "rejected_outliers": 0, "n_eff": 0.0}
    wts = weights if weights and len(weights) == len(irs) else [1.0] * len(irs)
    vals: list[float] = []
    vw: list[float] = []

    for ir, w in zip(irs, wts):
        if w <= 0.0:
            continue
        strokes = ir.get("strokes") or []
        all_xs = [float(p[0]) for st in strokes for p in (st.get("centerline_em") or []) if len(p) >= 2]
        if not all_xs:
            continue
        gx0, gx1 = min(all_xs), max(all_xs)
        g_mid_x = 0.5 * (gx0 + gx1)
        gw = max(20.0, gx1 - gx0)

        for st in strokes:
            if str(st.get("kind") or "") != "shu":
                continue
            pts, _, _, _ = _extract_stroke_arrays(st)
            if len(pts) < 3:
                continue
            dy = float(pts[-1, 1] - pts[0, 1])
            if dy < 120.0:
                continue
            cx = float(np.mean(pts[:, 0]))
            # Only consider left/right frame pillars away from central spine
            offset_norm = (cx - g_mid_x) / (0.5 * gw)
            if abs(offset_norm) < 0.25:
                continue
            chord_mid_x = 0.5 * float(pts[0, 0] + pts[-1, 0])
            mid_idx = len(pts) // 2
            actual_mid_x = float(pts[mid_idx, 0])
            # Outward sign: for left pillar (offset_norm < 0), bowing left (actual < chord_mid) is outward (+)
            # For right pillar (offset_norm > 0), bowing right (actual > chord_mid) is outward (+)
            sign = 1.0 if offset_norm > 0.0 else -1.0
            bowing = sign * (actual_mid_x - chord_mid_x) / dy
            vals.append(float(max(-0.25, min(0.25, bowing))))
            vw.append(float(w))

    if not vals:
        return {"median": 0.0, "mad": 0.0, "q10": 0.0, "q90": 0.0, "sample_count": 0, "rejected_outliers": 0, "n_eff": 0.0}
    return robust_summary(vals, vw)


def compute_posture_cage(
    irs: list[dict[str, Any]],
    weights: list[float] | None = None,
) -> dict[str, Any]:
    """Compute 8-DoF global posture cage (4 normalized corner offsets + taper & tilt summary)."""
    default = {
        "tl": [0.0, 0.0],
        "tr": [0.0, 0.0],
        "br": [0.0, 0.0],
        "bl": [0.0, 0.0],
        "top_bottom_ratio": 1.0,
        "left_right_taper": 1.0,
        "global_tilt_deg": 0.0,
        "sample_count": 0,
    }
    if not irs:
        return default
    wts = weights if weights and len(weights) == len(irs) else [1.0] * len(irs)

    corner_samples: dict[str, list[float]] = defaultdict(list)
    ratios_tb: list[float] = []
    ratios_lr: list[float] = []
    tilts: list[float] = []
    sw: list[float] = []

    for ir, w in zip(irs, wts):
        if w <= 0.0:
            continue
        pts = np.asarray(
            [
                [float(p[0]), float(p[1])]
                for st in (ir.get("strokes") or [])
                for p in (st.get("centerline_em") or [])
                if isinstance(p, (list, tuple)) and len(p) >= 2
            ],
            dtype=np.float64,
        )
        if len(pts) < 4:
            continue
        x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
        bw, bh = max(20.0, x1 - x0), max(20.0, y1 - y0)
        u = (pts[:, 0] - x0) / bw
        v = (pts[:, 1] - y0) / bh

        top_mask = v <= 0.40
        bot_mask = v >= 0.60
        left_mask = u <= 0.40
        right_mask = u >= 0.60
        if not (np.any(top_mask) and np.any(bot_mask) and np.any(left_mask) and np.any(right_mask)):
            continue

        top_x0, top_x1 = float(np.min(u[top_mask])), float(np.max(u[top_mask]))
        bot_x0, bot_x1 = float(np.min(u[bot_mask])), float(np.max(u[bot_mask]))
        left_y0, left_y1 = float(np.min(v[left_mask])), float(np.max(v[left_mask]))
        right_y0, right_y1 = float(np.min(v[right_mask])), float(np.max(v[right_mask]))

        # Normalized 4-corner offsets relative to unit square [(0,0), (1,0), (1,1), (0,1)]
        corner_samples["tl_x"].append(max(-0.20, min(0.20, top_x0 - 0.0)))
        corner_samples["tl_y"].append(max(-0.20, min(0.20, left_y0 - 0.0)))
        corner_samples["tr_x"].append(max(-0.20, min(0.20, top_x1 - 1.0)))
        corner_samples["tr_y"].append(max(-0.20, min(0.20, right_y0 - 0.0)))
        corner_samples["br_x"].append(max(-0.20, min(0.20, bot_x1 - 1.0)))
        corner_samples["br_y"].append(max(-0.20, min(0.20, right_y1 - 1.0)))
        corner_samples["bl_x"].append(max(-0.20, min(0.20, bot_x0 - 0.0)))
        corner_samples["bl_y"].append(max(-0.20, min(0.20, left_y1 - 1.0)))

        top_w = max(0.1, top_x1 - top_x0)
        bot_w = max(0.1, bot_x1 - bot_x0)
        left_h = max(0.1, left_y1 - left_y0)
        right_h = max(0.1, right_y1 - right_y0)
        ratios_tb.append(top_w / bot_w)
        ratios_lr.append(left_h / right_h)
        # Positive global_tilt_deg = top-right lifted relative to top-left (kangjian posture)
        tilts.append(math.degrees(math.atan2(right_y0 - left_y0, 1.0)))
        sw.append(float(w))

    if not sw:
        return default

    def _med(k: str) -> float:
        return round(float(robust_summary(corner_samples[k], sw)["median"]), 4)

    return {
        "tl": [_med("tl_x"), _med("tl_y")],
        "tr": [_med("tr_x"), _med("tr_y")],
        "br": [_med("br_x"), _med("br_y")],
        "bl": [_med("bl_x"), _med("bl_y")],
        "top_bottom_ratio": round(float(robust_summary(ratios_tb, sw)["median"]), 4),
        "left_right_taper": round(float(robust_summary(ratios_lr, sw)["median"]), 4),
        "global_tilt_deg": round(float(robust_summary(tilts, sw)["median"]), 3),
        "sample_count": len(sw),
    }
