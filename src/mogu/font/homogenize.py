"""Stage 6 Optical Face-Size Equalization, Hybrid Gravity Centering, and Exemplar/Synth Homogenization.

Aligns Tier A authentic exemplars and Tier C style-transferred glyphs into a cohesive typographic
rhythm without flattening calligraphic personality.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
from typing import Any

import cv2
import numpy as np


@lru_cache(maxsize=8)
def _coord_ramp(grid_size: int) -> np.ndarray:
    return np.arange(grid_size, dtype=np.float32)


def _signed_area_np(arr: np.ndarray) -> float:
    """Compute signed shoelace area (>0 CCW outer contour, <0 CW interior hole)."""
    x = arr[:, 0]
    y = arr[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _prepare_contours(
    contours: list[list[list[float]]],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Convert contours into 2D float64 arrays and a single stacked point matrix."""
    arrs: list[np.ndarray] = []
    valid_parts: list[np.ndarray] = []
    for c in contours:
        if not c:
            arrs.append(np.empty((0, 2), dtype=np.float64))
            continue
        pts_c = [p[:2] for p in c if len(p) >= 2]
        if not pts_c:
            arrs.append(np.empty((0, 2), dtype=np.float64))
            continue
        arr = np.asarray(pts_c, dtype=np.float64)
        arrs.append(arr)
        valid_parts.append(arr)
    if not valid_parts:
        return arrs, np.empty((0, 2), dtype=np.float64)
    return arrs, np.vstack(valid_parts)


def compute_enclosure_ratio(contours: list[list[list[float]]]) -> float:
    """Estimate how closely the glyph outer boundary hugs its bounding box (high for 口/日/国)."""
    _, pts = _prepare_contours(contours)
    if len(pts) < 3:
        return 0.0
    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    bbox_area = max(1.0, (x1 - x0) * (y1 - y0))
    hull = cv2.convexHull(pts.astype(np.float32))
    hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else 0.0
    return float(max(0.0, min(1.0, hull_area / bbox_area)))


def optical_face_scale(
    stroke_count: int,
    enclosure_ratio: float,
    *,
    alpha_base: float = 1.0,
    beta_density: float = 0.032,
    beta_enclose: float = 0.065,
) -> float:
    """Power-law optical face-size compensation.

    Compact enclosed glyphs (口/日/回) gently shrink ~5-7%; dense 18+ stroke glyphs expand ~2-4%.
    """
    n = max(1, int(stroke_count))
    enc = max(0.0, min(1.0, float(enclosure_ratio)))
    raw = alpha_base * (1.0 + beta_density * math.log(n / 8.0) - beta_enclose * max(0.0, enc - 0.55))
    return float(max(0.88, min(1.08, raw)))


def _compute_hybrid_optical_gravity_prepared(
    arrs: list[np.ndarray],
    pts: np.ndarray,
    hull: np.ndarray,
    *,
    upm: float = 1000.0,
    grid_size: int = 64,
) -> tuple[float, float]:
    # 1. Convex hull centroid
    m_hull = cv2.moments(hull)
    if abs(m_hull["m00"]) > 1e-6:
        hx = float(m_hull["m10"] / m_hull["m00"])
        hy = float(m_hull["m01"] / m_hull["m00"])
    else:
        hx, hy = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))

    # 2. Hole-aware Gaussian-blurred ink mass centroid
    # Outer contours have signed area > 0 (CCW in IR space) and interior holes have area < 0 (CW).
    # Drawing largest |area| first ensures outer contours, holes, and nested islands (e.g. 回/国)
    # composite cleanly. If all contours have negative area (unoriented/reversed input), treat all as ink.
    scale = grid_size / max(1.0, float(upm))
    canvas = np.zeros((grid_size, grid_size), dtype=np.float32)
    polys: list[tuple[float, np.ndarray]] = []
    for arr in arrs:
        if len(arr) < 3:
            continue
        polys.append((_signed_area_np(arr), arr))

    polys.sort(key=lambda item: abs(item[0]), reverse=True)
    outer_positive = bool(polys and polys[0][0] > 0.0)
    for area, arr in polys:
        poly_px = np.rint(arr * scale).astype(np.int32)
        fill_val = 0.0 if (outer_positive and area < 0.0) else 1.0
        cv2.fillPoly(canvas, [poly_px], fill_val)

    blurred = cv2.GaussianBlur(canvas, (7, 7), 1.8)
    col_mass = blurred.sum(axis=0)
    total_mass = float(col_mass.sum())
    if total_mass > 1e-6:
        ramp = _coord_ramp(grid_size)
        row_mass = blurred.sum(axis=1)
        ix = float(np.dot(col_mass, ramp) / total_mass) / scale
        iy = float(np.dot(row_mass, ramp) / total_mass) / scale
    else:
        ix, iy = hx, hy

    return (0.45 * hx + 0.55 * ix, 0.45 * hy + 0.55 * iy)


def compute_hybrid_optical_gravity(
    contours: list[list[list[float]]],
    *,
    upm: float = 1000.0,
    grid_size: int = 64,
) -> tuple[float, float]:
    """Compute hybrid optical gravity center: 0.45 * g_convex_hull + 0.55 * g_(G_sigma * I)."""
    arrs, pts = _prepare_contours(contours)
    if len(pts) < 3:
        return (upm * 0.5, upm * 0.5)
    hull = cv2.convexHull(pts.astype(np.float32))
    return _compute_hybrid_optical_gravity_prepared(
        arrs, pts, hull, upm=upm, grid_size=grid_size
    )


def clamp_contours_to_safe_box(
    contours: list[list[list[float]]],
    *,
    x_bounds: tuple[float, float] = (40.0, 960.0),
    y_bounds: tuple[float, float] = (40.0, 960.0),
    upm: float = 1000.0,
) -> list[list[list[float]]]:
    """Uniformly fit glyph contours inside a typographic safe box.

    Observed calligraphy IRs are normalised so their tight ink box spans the full
    0..1000 em frame; ribbon stroke widths and optical centering can then push
    coordinates past the em box (x<0 / x>1000, y>ascender / y<descender).  This
    final guard scales (never enlarges) and centres every glyph so all points stay
    inside ``x_bounds`` x ``y_bounds``.  IR coordinates are y-down (0..1000), so the
    TTF-safe box x in [40, 960], y_ttf in [-80, 840] maps to y_ir in [40, 960] for
    the default 880 / -120 hhea metrics (y_ttf = ascender - y_ir).
    """
    if not contours:
        return contours
    arrs, pts = _prepare_contours(contours)
    if len(pts) < 3 or not np.all(np.isfinite(pts)):
        return contours
    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    bw, bh = max(1e-6, x1 - x0), max(1e-6, y1 - y0)
    bx0, bx1 = float(x_bounds[0]), float(x_bounds[1])
    by0, by1 = float(y_bounds[0]), float(y_bounds[1])
    bw_box, bh_box = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
    scale = min(1.0, bw_box / bw, bh_box / bh)
    src_cx, src_cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    dst_cx, dst_cy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    # If the glyph already fits the safe box we still snap its ink centre to the
    # em visual centre so vertical position is consistent across the whole font.
    out: list[list[list[float]]] = []
    for arr in arrs:
        if len(arr) == 0:
            out.append([])
            continue
        scaled = np.empty_like(arr)
        scaled[:, 0] = np.round((arr[:, 0] - src_cx) * scale + dst_cx, 2)
        scaled[:, 1] = np.round((arr[:, 1] - src_cy) * scale + dst_cy, 2)
        nxt = scaled.tolist()
        if nxt and len(nxt) > 1 and nxt[0] == nxt[-1]:
            nxt = nxt[:-1]
        out.append(nxt)
    return out


def homogenize_glyph_contours(
    contours: list[list[list[float]]],
    *,
    char: str,
    stroke_count: int = 8,
    is_authentic: bool = False,
    target_centroid: tuple[float, float] = (500.0, 500.0),
    exemplar_taming: float = 0.45,
    synth_rhythm: float = 0.35,
    aspect_bounds: tuple[float, float] = (0.68, 1.42),
    upm: float = 1000.0,
) -> list[list[list[float]]]:
    """Apply optical face equalization, hybrid gravity alignment, and bidirectional homogenization."""
    if not contours:
        return contours
    arrs, pts = _prepare_contours(contours)
    if len(pts) < 3 or not np.all(np.isfinite(pts)):
        return contours

    x0, y0 = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
    x1, y1 = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    ar = bw / bh

    # 1. Soft Winsorizing for extreme authentic exemplar aspect ratios
    sx, sy = 1.0, 1.0
    if is_authentic and exemplar_taming > 0.0:
        lo_ar, hi_ar = aspect_bounds
        if ar < lo_ar:
            target_ar = ar + (lo_ar - ar) * min(1.0, exemplar_taming)
            sx = math.sqrt(target_ar / ar)
            sy = 1.0 / sx
        elif ar > hi_ar:
            target_ar = ar - (ar - hi_ar) * min(1.0, exemplar_taming)
            sx = math.sqrt(target_ar / ar)
            sy = 1.0 / sx

    # 2. Optical face-size equalization (reuse single convex hull for enclosure & gravity)
    hull = cv2.convexHull(pts.astype(np.float32))
    bbox_area = max(1.0, (x1 - x0) * (y1 - y0))
    hull_area = float(cv2.contourArea(hull)) if len(hull) >= 3 else 0.0
    enc = float(max(0.0, min(1.0, hull_area / bbox_area)))
    face_s = optical_face_scale(stroke_count, enc)
    strength = exemplar_taming if is_authentic else 1.0
    eff_s = 1.0 + (face_s - 1.0) * strength

    # 3. Deterministic organic rhythm micro-jitter for synthetic glyphs
    rhythm_dx, rhythm_dy, rhythm_s = 0.0, 0.0, 1.0
    if not is_authentic and synth_rhythm > 0.0:
        h = int(hashlib.sha1(char.encode("utf-8")).hexdigest()[:8], 16)
        u1 = ((h & 0xFF) / 255.0 - 0.5) * 2.0
        u2 = (((h >> 8) & 0xFF) / 255.0 - 0.5) * 2.0
        u3 = (((h >> 16) & 0xFF) / 255.0 - 0.5) * 2.0
        rhythm_dx = u1 * 12.0 * synth_rhythm
        rhythm_dy = u2 * 12.0 * synth_rhythm
        rhythm_s = 1.0 + u3 * 0.025 * synth_rhythm

    gx, gy = _compute_hybrid_optical_gravity_prepared(arrs, pts, hull, upm=upm)
    tx, ty = float(target_centroid[0]) + rhythm_dx, float(target_centroid[1]) + rhythm_dy
    align_w = exemplar_taming if is_authentic else 0.75
    dx = (tx - gx) * align_w
    dy = (ty - gy) * align_w

    scale_x = sx * eff_s * rhythm_s
    scale_y = sy * eff_s * rhythm_s
    off_x = gx * (1.0 - scale_x) + dx
    off_y = gy * (1.0 - scale_y) + dy

    out: list[list[list[float]]] = []
    for arr in arrs:
        if len(arr) == 0:
            out.append([])
            continue
        scaled = np.empty_like(arr)
        np.multiply(arr[:, 0], scale_x, out=scaled[:, 0])
        scaled[:, 0] += off_x
        np.round(scaled[:, 0], 2, out=scaled[:, 0])
        np.multiply(arr[:, 1], scale_y, out=scaled[:, 1])
        scaled[:, 1] += off_y
        np.round(scaled[:, 1], 2, out=scaled[:, 1])
        out.append(scaled.tolist())
    return clamp_contours_to_safe_box(out, upm=upm)
