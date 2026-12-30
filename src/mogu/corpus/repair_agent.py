"""Agent-assisted Stage 0 repair helpers.

Provides the deterministic triage that decides when a Stage 0 row needs visual
review, runs the Vision Noise Curator to nominate connected-component erasures,
and verifies any candidate repair with the Repair Critic.  Callers remain
responsible for re-running Stage 0 metrics on candidate masks and enforcing the
final gate; this module never mutates corpus rows on its own.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from mogu.vision.roles.noise_curator import needs_noise_review, run_noise_curator
from mogu.vision.roles.repair_critic import run_repair_critic


def stage0_defects(fields: dict[str, Any]) -> list[str]:
    try:
        raw = fields.get("defect_tags_json") or "[]"
        arr = json.loads(raw) if isinstance(raw, str) else raw
        return [str(x) for x in arr] if isinstance(arr, list) else []
    except Exception:
        return []


def should_run_stage0_repair_agent(
    *,
    base_fields: dict[str, Any],
    repair_changed: bool,
    prior_decision: dict[str, Any] | None = None,
    geometry_confidence: dict[str, Any] | None = None,
    repair_action: str | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic triage for Stage 0 agent review / repair."""
    defects = set(stage0_defects(base_fields))
    reasons: list[str] = []
    if repair_changed:
        reasons.append("deterministic_repair_candidate")
    if str(base_fields.get("quality_grade") or "A").upper() != "A":
        reasons.append("stage0_grade_non_A")
    if defects & {"edge_clipping", "bbox_partial_clip", "prior_protected_over_budget_conflict"}:
        reasons.append("risk_defect:" + ",".join(sorted(defects & {"edge_clipping", "bbox_partial_clip", "prior_protected_over_budget_conflict"})))
    if repair_action:
        reasons.append(f"repair_action:{repair_action}")
    try:
        ink_comp = int(base_fields.get("ink_components") or 0)
    except (TypeError, ValueError):
        ink_comp = 0
    try_ok, triage_reasons = needs_noise_review(
        quality_grade=base_fields.get("quality_grade"),
        ink_components_total=ink_comp,
        geometry_confidence=geometry_confidence,
        prior_decision=prior_decision,
    )
    if try_ok:
        reasons.extend(str(x) for x in triage_reasons)
    if prior_decision and prior_decision.get("prior_decision") == "protected_over_budget_conflict":
        reasons.append("prior_conflict")
    reasons = sorted(set(reasons))
    return bool(reasons), reasons


def run_stage0_noise_curator(
    provider: Any,
    *,
    image_path: Path,
    mask: np.ndarray,
    char: str,
    script: str | None,
    out_dir: Path,
    glyph_id: str,
    char_prior: dict[str, Any] | None,
    prior_decision: dict[str, Any] | None,
    binarization: str | None = None,
    allow_protected_override: bool = False,
) -> dict[str, Any] | None:
    """Run noise curator; return result dict or None if provider is unavailable."""
    if provider is None:
        return None
    try:
        benchmark = int((char_prior or {}).get("stroke_count")) if (char_prior or {}).get("stroke_count") is not None else None
    except (TypeError, ValueError):
        benchmark = None
    try:
        return run_noise_curator(
            provider,
            image_path=Path(image_path),
            mask=mask,
            char=char,
            script=script,
            out_dir=Path(out_dir),
            glyph_id=glyph_id,
            char_prior=char_prior,
            benchmark_stroke_count=benchmark,
            prior_decision=prior_decision,
            binarization=binarization,
            prior_protected_component_ids=(prior_decision or {}).get("prior_protected_component_ids") or [],
            allow_protected_override=bool(allow_protected_override),
        )
    except Exception as exc:  # noqa: BLE001 - agent failure must never crash corpus scan
        return {"error": f"{type(exc).__name__}: {exc}"[:300], "mask": mask, "verdict": {}, "audit": {}}


def review_stage0_candidate(
    provider: Any,
    *,
    image_path: Path,
    baseline_mask: np.ndarray,
    candidate_mask: np.ndarray,
    char: str,
    script: str | None,
    action: str,
    out_dir: Path,
    glyph_id: str,
    before_metrics: dict[str, Any] | None = None,
    after_metrics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Run Repair Critic visual verification; return None when provider is unavailable."""
    if provider is None:
        return None
    try:
        return run_repair_critic(
            provider,
            image_path=Path(image_path),
            baseline_mask=baseline_mask,
            candidate_mask=candidate_mask,
            char=char,
            script=script,
            action=action,
            out_dir=Path(out_dir),
            glyph_id=glyph_id,
            before_metrics=before_metrics,
            after_metrics=after_metrics,
        )
    except Exception as exc:  # noqa: BLE001
        return {
            "verdict": {"verdict": "review", "reason": "agent_error"},
            "audit": {"role": "repair_critic", "error": f"{type(exc).__name__}: {exc}"[:300]},
        }


def agent_verdict_accepted(result: dict[str, Any] | None) -> bool:
    if not result or result.get("error"):
        return False
    v = result.get("verdict") or {}
    return str(v.get("verdict") or "").lower() == "accept"
