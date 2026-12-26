"""Strict verdict validation, hard-veto enforcement, and metric-flag re-review logic."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from mogu.config import GatesConfig
from mogu.ir.validate import validate_verdict

HARD_VETO_CODES = (
    "wrong_char",
    "missing_stroke",
    "extra_stroke",
    "merged_strokes",
    "broken_stroke",
    "reversed_direction",
    "component_misplaced",
    "unreadable",
    "severe_style_mismatch",
)


class VerdictConsistencyError(ValueError):
    """Raised when a VLM verdict is structurally invalid or self-contradictory."""


@dataclass
class GateDecision:
    action: str  # "pass" | "revise" | "reject" | "re_review" | "human_queue"
    reason: str
    metric_flag: bool = False
    needs_second_review: bool = False


def validate_verdict_consistency(verdict: dict[str, Any]) -> None:
    """Validate schema and hard-veto vs verdict consistency."""
    try:
        validate_verdict(verdict)
    except Exception as exc:  # noqa: BLE001
        raise VerdictConsistencyError(str(exc)) from exc
    checklist = verdict.get("checklist") or {}
    hard_veto = list(verdict.get("hard_veto") or [])
    flagged_from_checklist = [code for code in HARD_VETO_CODES if checklist.get(code) is True]
    all_vetoes = sorted(set(hard_veto) | set(flagged_from_checklist))
    if all_vetoes and verdict.get("verdict") == "pass":
        raise VerdictConsistencyError(
            f"Self-contradictory verdict: verdict='pass' while hard_veto={all_vetoes}"
        )


def evaluate_fit_verdict(
    verdict: dict[str, Any],
    gates: GatesConfig,
    *,
    max_hotspot_residual: float = 0.0,
    hotspot_trigger: float = 0.35,
    prev_overall: float | None = None,
    topology_report: dict[str, Any] | None = None,
) -> GateDecision:
    """Apply Section 7.3.2 gating rules without letting metrics auto-pass or auto-veto."""
    validate_verdict_consistency(verdict)

    # Deterministic hard topological guard runs before trusting a visual PASS.
    # Severe mechanical failures (empty render / collapsed counters / gross illegal crossings)
    # route to human review; they can never be overridden by a high VLM score.
    if isinstance(topology_report, dict) and topology_report.get("severe"):
        codes = ",".join(str(c) for c in (topology_report.get("severe_codes") or ["severe_topology_violation"]))
        return GateDecision(
            action="human_queue",
            reason=f"topology_guard_severe:{codes}",
            metric_flag=True,
            needs_second_review=True,
        )

    checklist = verdict.get("checklist") or {}
    hard_vetoes = sorted(
        set(verdict.get("hard_veto") or []) | {c for c in HARD_VETO_CODES if checklist.get(c) is True}
    )
    scores = verdict.get("scores") or {}
    overall = float(scores.get("overall", 0.0))
    structure = float(scores.get("structure", 0.0))
    brushwork = float(scores.get("brushwork", 0.0))
    style = float(scores.get("style", 0.0))
    confidence = float(verdict.get("confidence", 0.0))
    raw_verdict = str(verdict.get("verdict"))
    defects = list(verdict.get("defects") or [])
    topo_actions = list(verdict.get("topology_actions") or [])
    has_repair_action = any(d.get("param_hint") for d in defects) or len(topo_actions) > 0

    if verdict.get("needs_human"):
        return GateDecision(action="human_queue", reason="agent_requested_human_review")

    if hard_vetoes:
        if raw_verdict == "revise" and has_repair_action:
            return GateDecision(action="revise", reason=f"hard_veto_repairable:{','.join(hard_vetoes)}")
        if not has_repair_action:
            return GateDecision(action="human_queue", reason=f"hard_veto_without_repair_action:{','.join(hard_vetoes)}")
        return GateDecision(action="reject", reason=f"hard_veto:{','.join(hard_vetoes)}")

    if confidence < gates.fit_min_confidence:
        return GateDecision(
            action="re_review",
            reason=f"low_confidence:{confidence:.2f}<{gates.fit_min_confidence:.2f}",
            needs_second_review=True,
        )

    meets_pass_bar = (
        raw_verdict == "pass"
        and overall >= gates.fit_pass_overall
        and structure >= gates.fit_pass_structure
        and brushwork >= gates.fit_pass_min_dimension
        and style >= gates.fit_pass_min_dimension
    )
    if meets_pass_bar:
        if max_hotspot_residual >= hotspot_trigger:
            return GateDecision(
                action="re_review",
                reason=f"metric_flag_hotspot_residual:{max_hotspot_residual:.3f}",
                metric_flag=True,
                needs_second_review=True,
            )
        return GateDecision(action="pass", reason="visual_pass_all_dimensions")

    if raw_verdict == "reject":
        return GateDecision(action="reject", reason=f"explicit_vlm_reject:{overall:.1f}")

    if overall >= 70.0 and (raw_verdict == "revise" or defects):
        if prev_overall is not None and overall <= prev_overall:
            return GateDecision(
                action="human_queue",
                reason=f"no_improvement_across_rounds:{prev_overall:.1f}->{overall:.1f}",
            )
        return GateDecision(action="revise", reason="below_pass_threshold_with_defects")

    if overall >= 70.0 and not defects:
        return GateDecision(action="re_review", reason="borderline_score_without_defects", needs_second_review=True)

    return GateDecision(action="reject", reason=f"low_overall_score:{overall:.1f}")
