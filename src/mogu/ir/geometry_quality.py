"""Geometry-quality gates shared by corpus bridge, L1 skeleton assembly and font builds.

Stage 1 already computes a deterministic ``geometry_confidence`` score for every
extracted skeleton (stroke-count agreement with the chassis, merge discipline,
curve-fit residual, dropped-fragment ratio and geometry completeness).  This module
turns that signal into conservative routing metadata so low-quality binarisation /
skeleton noise cannot silently enter L1 skeletons or compiled fonts.
"""

from __future__ import annotations

import math
from typing import Any

DEFAULT_MIN_GEOMETRY_SCORE = 0.62
_LOW_LEVEL = "low"
# Keep observed glyphs whose chassis stroke-count disagrees by a few strokes as long as
# the rest of the geometry evidence is not clearly weak (lower than this -> L1 fallback).
_COUNT_MISMATCH_MIN_SCORE = 0.55
STRICT_COUNT_SCRIPTS = ("kai", "kaishu", "clerical", "lishu", "seal", "zhuanshu", "weibei")


def _finite(value: Any, default: float | None = None) -> float | None:
    if isinstance(value, bool):
        return default
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return f


def _clamp(value: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(value)))


def geometry_metrics_from_structural(structural: dict[str, Any] | None) -> dict[str, Any]:
    """Project Stage 1's ``geometry_confidence`` block into compact GlyphIR metrics.

    Custom ``geometry_*`` keys are intentionally used instead of yanshi's
    ``expected_strokes`` / ``topology_count_ok`` contract: running/cursive ligatures
    legitimately change stroke counts, and existing raster/Yanshi QA treats those
    contract keys as hard flags.  Geometry metadata therefore ranks and gates corpus
    extraction without changing the yanshi-fit quality contract.
    """
    if not isinstance(structural, dict):
        return {}
    gc = structural.get("geometry_confidence")
    if not isinstance(gc, dict):
        return {}
    score = _finite(gc.get("score"))
    if score is None:
        return {}
    level = str(gc.get("level") or "").strip().lower()
    if level not in ("high", "medium", "low"):
        level = "high" if score >= 0.78 else ("medium" if score >= 0.58 else "low")
    expected = gc.get("expected_strokes")
    actual = gc.get("actual_strokes")
    try:
        expected_i = int(expected) if expected is not None else None
    except (TypeError, ValueError):
        expected_i = None
    try:
        actual_i = int(actual) if actual is not None else None
    except (TypeError, ValueError):
        actual_i = None
    reasons = gc.get("reasons") if isinstance(gc.get("reasons"), list) else []
    out: dict[str, Any] = {
        "geometry_score": round(_clamp(score), 4),
        "geometry_level": level,
    }
    if expected_i is not None and expected_i > 0 and actual_i is not None:
        out["geometry_expected_strokes"] = expected_i
        out["geometry_actual_strokes"] = actual_i
        out["geometry_stroke_count_ok"] = bool(actual_i == expected_i)
        out["geometry_stroke_count_delta"] = int(actual_i - expected_i)
    if reasons:
        out["geometry_reasons"] = [str(r) for r in reasons[:8]]
    return out


def effective_confidence(grade_confidence: float, geometry_metrics: dict[str, Any] | None) -> float:
    """Blend Stage-0 grade confidence with Stage-1 geometry confidence.

    A grade-A source (0.92) with a clean geometry score (>=0.78) stays >=0.77, while a
    low geometry score (<0.58) falls below the 0.65 skeleton gate (0.92 * 0.46 < 0.65).
    """
    _gcf = _finite(grade_confidence, 0.80)
    base = _clamp(0.80 if _gcf is None else _gcf)
    if not isinstance(geometry_metrics, dict):
        return base
    score = _finite(geometry_metrics.get("geometry_score"))
    if score is None:
        return base
    factor = 0.25 + 0.75 * _clamp(score)
    return _clamp(min(base, base * factor))


def ir_geometry_metrics(ir_doc: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(ir_doc, dict):
        return {}
    quality = ir_doc.get("quality") if isinstance(ir_doc.get("quality"), dict) else {}
    metrics = quality.get("metrics") if isinstance(quality.get("metrics"), dict) else {}
    if metrics.get("geometry_score") is not None:
        return metrics
    # Fall back to top-level metrics for older or hand-built IR documents.
    top_metrics = ir_doc.get("metrics") if isinstance(ir_doc.get("metrics"), dict) else {}
    if top_metrics.get("geometry_score") is not None:
        return top_metrics
    return {}


def ir_geometry_score(ir_doc: dict[str, Any] | None) -> float | None:
    metrics = ir_geometry_metrics(ir_doc)
    return _finite(metrics.get("geometry_score"))


def ir_geometry_level(ir_doc: dict[str, Any] | None) -> str | None:
    metrics = ir_geometry_metrics(ir_doc)
    level = metrics.get("geometry_level")
    if level:
        return str(level).strip().lower()
    score = ir_geometry_score(ir_doc)
    if score is None:
        return None
    return "high" if score >= 0.78 else ("medium" if score >= 0.58 else "low")


def is_low_geometry(ir_doc: dict[str, Any] | None) -> bool:
    return ir_geometry_level(ir_doc) == _LOW_LEVEL


def is_geometry_acceptable(
    ir_doc: dict[str, Any] | None,
    *,
    min_score: float = DEFAULT_MIN_GEOMETRY_SCORE,
) -> bool:
    """Return False only when explicit geometry metadata proves the glyph is bad.

    Legacy IRs without geometry metadata remain acceptable for backward compatibility.
    """
    metrics = ir_geometry_metrics(ir_doc)
    if not metrics:
        return True
    if str(metrics.get("geometry_level") or "").strip().lower() == _LOW_LEVEL:
        return False
    score = _finite(metrics.get("geometry_score"))
    if score is None:
        return True
    return score >= float(min_score)


def is_geometry_acceptable_for_font(
    ir_doc: dict[str, Any] | None,
    *,
    script: str | None = None,
    min_score: float = DEFAULT_MIN_GEOMETRY_SCORE,
) -> bool:
    """Font-build gate: reject geometry noise; keep observed glyphs whenever possible.

    Running/cursive ligatures legitimately alter stroke counts, so only kai/clerical/seal
    are sensitive to chassis stroke-count agreement.  A ±1 mismatch is routine in
    calligraphy (ligature / split strokes / worn stele), and rejecting such a glyph
    sends the character to the synthetic L1 category skeleton, which is visually far
    less faithful than the observed glyph.  Only keep the count-based veto when the
    overall geometry evidence is weak (score below _COUNT_MISMATCH_MIN_SCORE).
    """
    if not is_geometry_acceptable(ir_doc, min_score=min_score):
        return False
    sc = str(script or (ir_doc or {}).get("script") or "").strip().lower()
    if sc not in STRICT_COUNT_SCRIPTS:
        return True
    metrics = ir_geometry_metrics(ir_doc)
    if not metrics or metrics.get("geometry_stroke_count_ok", True) is not False:
        return True
    score = _finite(metrics.get("geometry_score"), 0.0) or 0.0
    return score >= _COUNT_MISMATCH_MIN_SCORE