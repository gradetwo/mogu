"""Shared geometry/provenance quality checks for synthetic L1 skeletons.

A skeleton assembled from a poisoned component template can have full component
coverage while its geometry collapses into a few tiny disconnected fragments (for
example cursive ``犭``).  Likewise, placeholder component labels such as ``{24}``
must never reuse a real character's template (for example running ``飞`` borrowing
``艮`` strokes).  Keeping these checks in one place lets L1 construction,
corpus-canonical lookup and font compilation agree on what is unusable.
"""

from __future__ import annotations

import math
from typing import Any


def _stroke_points(stroke: Any) -> list[tuple[float, float]]:
    if not isinstance(stroke, dict):
        return []
    for key in ("centerline_em", "centerline_mean_em", "centerline", "pts", "points"):
        raw = stroke.get(key)
        if not isinstance(raw, (list, tuple)) or not raw:
            continue
        pts: list[tuple[float, float]] = []
        for p in raw:
            if not isinstance(p, (list, tuple)) or len(p) < 2:
                continue
            try:
                x, y = float(p[0]), float(p[1])
            except (TypeError, ValueError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        if pts:
            return pts
    return []


def skeleton_stroke_geometry(strokes: Any) -> dict[str, float]:
    """Return total centerline length, longest stroke and bounding-box span."""
    total_len = 0.0
    max_len = 0.0
    xs: list[float] = []
    ys: list[float] = []
    valid_strokes = 0
    for st in (strokes or []) if isinstance(strokes, (list, tuple)) else []:
        pts = _stroke_points(st)
        if len(pts) < 2:
            continue
        valid_strokes += 1
        xs.extend(p[0] for p in pts)
        ys.extend(p[1] for p in pts)
        seg_len = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:]))
        total_len += seg_len
        if seg_len > max_len:
            max_len = seg_len
    span = (max(xs) - min(xs) if xs else 0.0)
    span = max(span, (max(ys) - min(ys) if ys else 0.0))
    return {
        "strokes": float(valid_strokes),
        "total_len": float(total_len),
        "max_len": float(max_len),
        "span": float(span),
    }


def is_degenerate_skeleton_strokes(
    strokes: Any,
    *,
    min_total_span_ratio: float = 0.55,
    max_single_span_ratio: float = 0.30,
) -> bool:
    """True when all strokes are tiny scattered fragments across a large bbox.

    Legitimate sparse glyphs such as ``一``/``二``/``八`` have a long stroke or
    several medium strokes relative to their overall span, so they pass.  A
    four-fragment collapse (total length < 55% of span *and* every stroke shorter
    than 30% of span) is rejected.
    """
    geo = skeleton_stroke_geometry(strokes)
    n = int(geo["strokes"])
    if n <= 0:
        return bool(strokes)
    if n == 1:
        return geo["total_len"] <= 0.0
    span = geo["span"]
    if span <= 0.0:
        return True
    return (
        geo["total_len"] < min_total_span_ratio * span
        and geo["max_len"] < max_single_span_ratio * span
    )


def is_placeholder_radical(radical: Any) -> bool:
    s = str(radical or "").strip()
    return len(s) >= 3 and s.startswith("{") and s.endswith("}")


def has_placeholder_template_hit(row: dict[str, Any] | None) -> bool:
    """True when an assembled L1 row borrowed from a placeholder radical key."""
    if not isinstance(row, dict):
        return False
    ev = row.get("evidence")
    if not isinstance(ev, dict):
        return False
    for hit in ev.get("template_hits") or []:
        if isinstance(hit, dict) and is_placeholder_radical(hit.get("radical")):
            return True
    return False


def skeleton_row_quality_issue(row: dict[str, Any] | None) -> str | None:
    """Return a machine-readable quality issue for a synthetic L1 skeleton row."""
    if not isinstance(row, dict):
        return None
    source = str(row.get("source") or "").strip().lower()
    if source == "observed":
        return None
    if has_placeholder_template_hit(row):
        return "placeholder_component_template"
    if is_degenerate_skeleton_strokes(row.get("strokes") or []):
        return "degenerate_skeleton_geometry"
    return None
