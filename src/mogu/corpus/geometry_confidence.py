"""Deterministic geometry-confidence scoring for Stage 1 skeletons.

This is intentionally a *ranking / routing* signal rather than a truth label: high scores
mean the deterministic skeleton graph extraction was clean and matches the character's
expected stroke topology; low scores select a small subset for optional yanshi-fit
single-glyph refinement instead of replacing the corpus-scale main path.
"""

from __future__ import annotations

import math
from typing import Any, Sequence


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(x)))


def _num(v: Any, default: float = 0.0) -> float:
    if isinstance(v, bool):
        return default
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def score_stage1_geometry(
    stroke_keypoints: Sequence[dict[str, Any]],
    structural_keypoints: dict[str, Any] | None = None,
    *,
    skeleton_stats: dict[str, Any] | None = None,
    expected_strokes: int | None = None,
) -> dict[str, Any]:
    """Return ``{score, level, expected_strokes, actual_strokes, components, reasons}``.

    Components (weights sum to 1.0):
      - stroke_count_fit (0.40): deviation from chassis expected stroke count;
      - merge_discipline (0.15): how aggressively the graph had to merge chains;
      - curve_fit (0.15): max Bezier residual relative to the script tolerance;
      - fragment_drop (0.15): fraction of raw branches dropped as noise;
      - legacy_geometry (0.15): penalty when sparse centerline/Bezier fields are absent.
    """
    structural = structural_keypoints or {}
    if expected_strokes is None:
        raw = structural.get("benchmark_stroke_count")
        try:
            expected_strokes = int(raw) if raw is not None else None
        except (TypeError, ValueError):
            expected_strokes = None
    strokes = list(stroke_keypoints or [])
    actual = len(strokes)
    if actual == 0:
        return {
            "score": 0.0,
            "level": "low",
            "expected_strokes": expected_strokes,
            "actual_strokes": 0,
            "components": {
                "stroke_count_fit": 0.0,
                "merge_discipline": 0.0,
                "curve_fit": 0.0,
                "fragment_drop": 0.0,
                "geometry_completeness": 0.0,
            },
            "reasons": ["no_strokes_extracted"],
        }
    geom = dict((skeleton_stats or {}).get("stroke_geometry") or {})

    # 1) Stroke count agreement. Missing chassis expectation carries a moderate penalty (0.35).
    if expected_strokes and expected_strokes > 0:
        count_pen = _clamp(abs(actual - expected_strokes) / max(1.0, float(expected_strokes)))
    else:
        # Unknown chassis expectation: cannot claim a confident topology match.
        count_pen = 0.35

    # 2) Merge discipline: heavy chain collapse can hide a mis-merged junction.
    before = int(geom.get("chains_before_normalize") or 0)
    merges = int(geom.get("merges") or 0)
    if before > 0:
        merge_pen = _clamp(merges / max(1.0, float(before)) * 1.5)
    else:
        # Legacy rows have no geometry meta; neutral-small penalty so they can still be ranked.
        merge_pen = 0.25

    # 3) Curve fit residual relative to tolerance.
    fit_ratios: list[float] = []
    missing_curve = 0
    for st in strokes:
        fit = st.get("centerline_fit") if isinstance(st, dict) else None
        if not isinstance(fit, dict):
            missing_curve += 1
            continue
        tol = max(1.0, _num(fit.get("bezier_error_em"), 16.0))
        fit_ratios.append(_clamp(_num(fit.get("max_error_em"), 0.0) / tol))
    fit_pen = max(fit_ratios) if fit_ratios else 0.0

    # 4) Fragment drop / spur fraction.
    drops = int(geom.get("drops") or 0)
    spurs = int(geom.get("spurs_pruned") or 0)
    branches = int(geom.get("branches") or 0)
    denom = max(1.0, float(actual or branches or before or 1))
    drop_pen = _clamp((drops + 0.5 * spurs) / denom)

    # 5) Legacy geometry (old Hough rows lack sparse centerline/fit metadata).
    legacy_pen = 1.0 if (actual > 0 and missing_curve == actual) else 0.0

    score = 1.0 - (
        0.40 * count_pen
        + 0.15 * merge_pen
        + 0.15 * fit_pen
        + 0.15 * drop_pen
        + 0.15 * legacy_pen
    )
    score = round(_clamp(score), 4)
    reasons: list[str] = []
    if expected_strokes and actual != expected_strokes:
        reasons.append(f"stroke_count_mismatch:{actual}/{expected_strokes}")
    if before > 0 and merges >= max(2, before // 2):
        reasons.append(f"heavy_merge:{merges}/{before}")
    if fit_pen >= 0.75:
        reasons.append(f"high_curve_fit_error:{fit_pen:.2f}")
    if drop_pen >= 0.35:
        reasons.append(f"many_dropped_fragments:{drops}drop/{spurs}spur")
    if legacy_pen > 0:
        reasons.append("legacy_dense_geometry")
    level = "high" if score >= 0.78 else ("medium" if score >= 0.58 else "low")
    return {
        "score": score,
        "level": level,
        "expected_strokes": expected_strokes,
        "actual_strokes": actual,
        "components": {
            "stroke_count_fit": round(1.0 - count_pen, 4),
            "merge_discipline": round(1.0 - merge_pen, 4),
            "curve_fit": round(1.0 - fit_pen, 4),
            "fragment_drop": round(1.0 - drop_pen, 4),
            "geometry_completeness": round(1.0 - legacy_pen, 4),
        },
        "reasons": reasons,
    }