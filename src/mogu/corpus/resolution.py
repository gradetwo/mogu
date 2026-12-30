"""Resolution metadata and tiering shared by Stage 0, Stage 1 and GlyphIR gates.

Native source resolution is kept as metadata (never overwritten by the normalisation
canvas).  Low-resolution crops still contribute topology/skeleton data, but their
detail confidence is reduced and they are excluded from fine style/font priors.
"""

from __future__ import annotations

from typing import Any

# Native crop longest-side thresholds (pixels on the source crop).
HIGH_DETAIL_MIN_SIDE = 384
MEDIUM_DETAIL_MIN_SIDE = 192
LOW_DETAIL_MIN_SIDE = 96

# Native stroke width thresholds (estimated full brush width in source pixels).
FINE_STROKE_MIN_PX = 3.0
TOPOLOGY_STROKE_MIN_PX = 1.5

RESOLUTION_TIERS = ("high_detail", "medium_detail", "low_detail", "coarse_only")
_TIER_INDEX = {t: i for i, t in enumerate(RESOLUTION_TIERS)}
TIER_WEIGHTS = {
    "high_detail": 1.0,
    "medium_detail": 0.75,
    "low_detail": 0.45,
    "coarse_only": 0.15,
}
_TIER_DETAIL_CONF = {
    "high_detail": 1.0,
    "medium_detail": 0.75,
    "low_detail": 0.45,
    "coarse_only": 0.15,
}


def classify_resolution_tier(native_max_side: float | int | None, native_stroke_px: float | None = None) -> str:
    """Classify native crop resolution and refine by estimated native stroke width.

    - >=384 px: high_detail
    - 192..383 px: medium_detail
    - 96..191 px: low_detail
    - <96 px: coarse_only

    Stroke-width refinement: <1.5 px demotes to coarse_only; 1.5..3 px demotes one
    tier (high -> medium, medium -> low) so thin, low-sampled strokes never drive fine
    pressure/entry/exit priors.
    """
    side = float(native_max_side or 0.0)
    if side >= HIGH_DETAIL_MIN_SIDE:
        tier = "high_detail"
    elif side >= MEDIUM_DETAIL_MIN_SIDE:
        tier = "medium_detail"
    elif side >= LOW_DETAIL_MIN_SIDE:
        tier = "low_detail"
    else:
        tier = "coarse_only"
    if native_stroke_px is not None:
        try:
            sp = float(native_stroke_px)
        except (TypeError, ValueError):
            sp = 0.0
        if sp > 0.0:
            if sp < TOPOLOGY_STROKE_MIN_PX:
                tier = "coarse_only"
            elif sp < FINE_STROKE_MIN_PX and tier in ("high_detail", "medium_detail"):
                tier = RESOLUTION_TIERS[_TIER_INDEX[tier] + 1]
    return tier


def resolution_weight(tier: str | None) -> float:
    return float(TIER_WEIGHTS.get(str(tier or "").strip().lower(), 1.0))


def detail_confidence(tier: str | None) -> float:
    return float(_TIER_DETAIL_CONF.get(str(tier or "").strip().lower(), 1.0))


def build_resolution_meta(
    native_max_side: float | int | None,
    native_min_side: float | int | None = None,
    *,
    native_stroke_px: float | None = None,
    upscale_factor: float | None = None,
) -> dict[str, Any]:
    tier = classify_resolution_tier(native_max_side, native_stroke_px)
    side = int(round(float(native_max_side or 0.0)))
    min_side = int(round(float(native_min_side))) if native_min_side is not None else side
    out: dict[str, Any] = {
        "native_max_side": side,
        "native_min_side": int(min_side),
        "native_px_per_em": side,
        "resolution_tier": tier,
        "resolution_weight": round(resolution_weight(tier), 3),
        "detail_confidence": round(detail_confidence(tier), 3),
    }
    if native_stroke_px is not None:
        out["native_stroke_px"] = round(float(native_stroke_px), 3)
    if upscale_factor is not None:
        out["upscale_factor"] = round(float(upscale_factor), 3)
    return out
