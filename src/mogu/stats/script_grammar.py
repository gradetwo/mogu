"""Book-script geometric grammar post-processing for L1 category skeletons.

``assembled`` skeletons are stitched from generic component templates, which can
produce kai/running-like proportions even for seal (vertically tall, symmetric,
rounded) and clerical (horizontally wide, flattened) scripts.  This module applies a
lightweight, deterministic aspect/symmetry prior to assembled/mixed skeletons so the
category corpus carries the defining proportions of each script.  Observed skeletons
are left untouched because they already encode real brush geometry.
"""

from __future__ import annotations

import math
from typing import Any

# target bounds for ink bounding-box aspect (width / height)
SCRIPT_ASPECT_BOUNDS: dict[str, tuple[float, float]] = {
    "seal": (0.62, 0.88),      # 篆书纵长、左右对称
    "clerical": (1.10, 1.55),  # 隶书扁宽、波磔舒展
}
SCRIPT_CENTER_WEIGHT: dict[str, float] = {"seal": 0.35, "clerical": 0.0}
MIN_POINT = 40.0
MAX_POINT = 960.0


def _stroke_points(st: dict[str, Any]) -> list[list[float]]:
    pts = []
    for p in st.get("centerline_mean_em") or []:
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            pts.append([x, y])
    return pts


def apply_script_geometry_grammar(rec: dict[str, Any]) -> dict[str, Any]:
    """Apply script-specific aspect/symmetry grammar in place and return ``rec``."""
    script = str(rec.get("script") or "").strip().lower()
    source = str(rec.get("source") or "").strip().lower()
    if script not in SCRIPT_ASPECT_BOUNDS or source not in ("assembled", "mixed"):
        return rec
    strokes = rec.get("strokes") or []
    pts_all: list[tuple[int, int, int, int]] = []
    xs: list[float] = []
    ys: list[float] = []
    for si, st in enumerate(strokes):
        pts = _stroke_points(st)
        for pi, (x, y) in enumerate(pts):
            pts_all.append((si, pi, 0, 0))
            xs.append(x)
            ys.append(y)
    if len(xs) < 2 or len(strokes) < 2:
        return rec
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    if (x1 - x0) < 40.0 or (y1 - y0) < 40.0:
        return rec
    w = max(1.0, x1 - x0)
    h = max(1.0, y1 - y0)
    lo, hi = SCRIPT_ASPECT_BOUNDS[script]
    aspect = w / h
    target_aspect = aspect
    if aspect < lo:
        target_aspect = lo
    elif aspect > hi:
        target_aspect = hi
    if abs(target_aspect - aspect) < 1e-3:
        return rec
    # Scale around bbox center; seal also pulls the whole glyph mildly toward the em center.
    factor = target_aspect / aspect
    if factor > 1.0:
        factor = min(factor, 1.60)
    else:
        factor = max(factor, 0.62)
    cx = 0.5 * (x0 + x1)
    cw = SCRIPT_CENTER_WEIGHT.get(script, 0.0)
    for st in strokes:
        pts = _stroke_points(st)
        if not pts:
            continue
        new_pts = []
        for x, y in pts:
            nx = cx + (x - cx) * factor
            if cw > 0:
                nx = nx + (500.0 - nx) * cw
            nx = max(MIN_POINT, min(MAX_POINT, nx))
            new_pts.append([round(nx, 2), round(max(MIN_POINT, min(MAX_POINT, y)), 2)])
        st["centerline_mean_em"] = new_pts
        # Width follows the horizontal stretch modestly so vertical strokes do not smear.
        if "width_mean_em" in st and isinstance(st["width_mean_em"], (int, float)):
            st["width_mean_em"] = round(max(1.0, float(st["width_mean_em"]) * (1.0 + 0.35 * (factor - 1.0))), 2)
    layout = rec.setdefault("layout", {})
    boxes = layout.get("component_boxes_em")
    if isinstance(boxes, list):
        new_boxes = []
        for b in boxes:
            if not isinstance(b, (list, tuple)) or len(b) < 4:
                continue
            try:
                bx0, by0, bx1, by1 = map(float, b[:4])
            except (TypeError, ValueError):
                new_boxes.append(b)
                continue
            nbx0 = cx + (bx0 - cx) * factor
            nbx1 = cx + (bx1 - cx) * factor
            if cw > 0:
                nbx0 = nbx0 + (500.0 - nbx0) * cw
                nbx1 = nbx1 + (500.0 - nbx1) * cw
            new_boxes.append([round(nbx0, 2), round(by0, 2), round(nbx1, 2), round(by1, 2)])
        layout["component_boxes_em"] = new_boxes
    ev = rec.setdefault("evidence", {})
    ev["script_grammar"] = {
        "script": script,
        "aspect_before": round(aspect, 4),
        "aspect_after": round(target_aspect, 4),
        "x_scale": round(factor, 4),
        "center_pull": cw,
    }
    return rec
