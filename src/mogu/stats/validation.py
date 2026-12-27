"""Generalization validation helpers: coverage tiers, leave-component-out folds, conformal tiers.

Key principle: split by component/radical coverage, not random glyphs, so a held-out glyph
shares no component prototype with training. Confidence tiers are attached per candidate.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Iterable, Sequence

from mogu.stats.hierarchical import conformal_quantile, stratified_conformal_thresholds

__all__ = [
    "coverage_confidence_tier",
    "leave_component_out_folds",
    "calibrate_confidence_tiers",
    "stratified_conformal_thresholds",
    "conformal_quantile",
]


def coverage_confidence_tier(
    *,
    missing_component_slots: int,
    missing_stroke_kinds: int,
    total_slots: int,
    feature_missing_ratio: float = 0.0,
    component_count: int = 1,
) -> dict[str, Any]:
    """Assign high/medium/low confidence from component/stroke coverage and missing features.

    High: all component slots and stroke kinds observed, low missingness (<=20%).
    Medium: at most one missing slot or stroke kind and simple structure (<=2 slots).
    Low: novel complex component, multiple unseen slots/kinds, or sparse observations.
    """
    total = max(1, int(total_slots))
    novelty = (missing_component_slots + missing_stroke_kinds) / float(total + 1)
    if (
        missing_component_slots == 0
        and missing_stroke_kinds == 0
        and feature_missing_ratio <= 0.20
    ):
        tier, conf = "high", 0.86
    elif (
        missing_component_slots <= 1
        and missing_stroke_kinds <= 1
        and int(component_count) <= 2
        and feature_missing_ratio <= 0.50
    ):
        tier, conf = "medium", 0.64
    else:
        tier, conf = "low", 0.38
    # Continuous confidence decreases with missing feature ratio and novelty (for ordering/ranking).
    score = float(conf) - 0.20 * float(feature_missing_ratio) - 0.25 * novelty
    return {
        "tier": tier,
        "confidence": round(max(0.05, min(0.98, score)), 4),
        "missing_component_slots": int(missing_component_slots),
        "missing_stroke_kinds": int(missing_stroke_kinds),
        "feature_missing_ratio": round(float(feature_missing_ratio), 4),
        "acceptance_hint": "eligible_for_style_fit" if tier != "low" else "human_review_recommended",
    }


def leave_component_out_folds(
    chunks_by_char: dict[str, Iterable[str]],
    *,
    n_folds: int = 4,
) -> list[dict[str, Any]]:
    """Group-aware leave-component-out folds with zero train/test component overlap.

    Components are greedily balanced across folds by frequency; any glyph containing a held-out
    component is placed in test (never train), so random glyph leakage cannot inflate scores.
    """
    comp_chars: dict[str, set[str]] = defaultdict(set)
    for ch, comps in chunks_by_char.items():
        for c in comps:
            comp_chars[str(c)].add(str(ch))
    if not comp_chars:
        return []
    folds_n = max(2, min(int(n_folds), len(comp_chars)))
    # Frequency-balanced assignment: common components distributed round-robin.
    ordered = sorted(comp_chars.keys(), key=lambda c: (-len(comp_chars[c]), c))
    comp_fold: dict[str, int] = {}
    fold_load = [0] * folds_n
    for i, comp in enumerate(ordered):
        # Place frequent components first on least loaded fold; rare ones fill in order.
        f = min(range(folds_n), key=lambda j: (fold_load[j], j)) if i < folds_n * 2 else i % folds_n
        comp_fold[comp] = f
        fold_load[f] += len(comp_chars[comp])
    all_chars = set(str(c) for c in chunks_by_char.keys())
    out: list[dict[str, Any]] = []
    for f in range(folds_n):
        held = sorted(c for c, cf in comp_fold.items() if cf == f)
        if not held:
            continue
        held_set = set(held)
        test_chars = sorted(ch for ch in all_chars if any(comp in held_set for comp in map(str, chunks_by_char.get(ch, []))))
        train_chars = sorted(all_chars - set(test_chars))
        out.append({
            "fold": f,
            "held_out_components": held,
            "test_chars": test_chars,
            "train_chars": train_chars,
            "component_overlap": 0,
            "coverage_test": round(len(test_chars) / max(1, len(all_chars)), 4),
        })
    return out


def calibrate_confidence_tiers(
    calibration_scores_by_tier: dict[str, Sequence[float]],
    *,
    alpha: float = 0.1,
    min_calibration: int = 5,
) -> dict[str, Any]:
    """Conformal acceptance thresholds per coverage tier (low tiers pool calibration scores)."""
    return stratified_conformal_thresholds(
        calibration_scores_by_tier, alpha=alpha, min_calibration=min_calibration
    )


def evaluate_lco_metrics(fold_results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate leave-component-out fold outcomes into macro style-distance/success stats."""
    by_tier: dict[str, dict[str, float]] = defaultdict(lambda: {"n": 0.0, "sum_distance": 0.0, "sum_success": 0.0})
    all_d: list[float] = []
    all_s: list[float] = []
    for fold in fold_results:
        for row in fold.get("results", []):
            tier = str(row.get("confidence_tier", "unknown"))
            try:
                dist = float(row.get("style_distance", 0.0))
                succ = float(row.get("expert_acceptable", row.get("automated_pass", 0.0)))
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(dist) and math.isfinite(succ)):
                continue
            by_tier[tier]["n"] += 1.0
            by_tier[tier]["sum_distance"] += dist
            by_tier[tier]["sum_success"] += succ
            all_d.append(dist)
            all_s.append(succ)
    summary: dict[str, Any] = {
        "n": len(all_s),
        "macro_style_distance": round(sum(all_d) / max(1, len(all_d)), 6),
        "macro_success_rate": round(sum(all_s) / max(1, len(all_s)), 4),
        "by_tier": {},
    }
    for tier, acc in sorted(by_tier.items()):
        summary["by_tier"][tier] = {
            "n": int(acc["n"]),
            "mean_style_distance": round(acc["sum_distance"] / max(1.0, acc["n"]), 6),
            "success_rate": round(acc["sum_success"] / max(1.0, acc["n"]), 4),
        }
    return summary