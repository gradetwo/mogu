"""Calibration & drift monitoring: human-vs-Agent agreement and Kendall tau."""

from __future__ import annotations

from typing import Any

from scipy.stats import kendalltau


def compute_calibration_metrics(
    pairs: list[dict[str, Any]],
    *,
    min_agreement: float = 0.85,
) -> dict[str, Any]:
    """Compute pass/veto agreement, score correlation, and drift alert status.

    Each pair expects:
      {"human_verdict": "pass"|"reject"|"revise", "agent_verdict": ...,
       "human_score": float (opt), "agent_score": float (opt),
       "human_vetoes": list[str] (opt), "agent_vetoes": list[str] (opt)}
    """
    n = len(pairs)
    if n == 0:
        return {
            "sample_count": 0,
            "pass_veto_agreement": 0.0,
            "kendall_tau": None,
            "auto_pass_allowed": False,
            "drift_alert": True,
            "reason": "empty_calibration_set",
        }

    agree = 0
    human_scores: list[float] = []
    agent_scores: list[float] = []
    tp = fp = fn = 0

    for row in pairs:
        hv = str(row.get("human_verdict", ""))
        av = str(row.get("agent_verdict", ""))
        if (hv == "pass") == (av == "pass"):
            agree += 1
        if row.get("human_score") is not None and row.get("agent_score") is not None:
            human_scores.append(float(row["human_score"]))
            agent_scores.append(float(row["agent_score"]))
        h_veto = set(row.get("human_vetoes") or [])
        a_veto = set(row.get("agent_vetoes") or [])
        tp += len(h_veto & a_veto)
        fp += len(a_veto - h_veto)
        fn += len(h_veto - a_veto)

    agreement = agree / float(n)
    tau_val: float | None = None
    if len(human_scores) >= 3:
        tau, _ = kendalltau(human_scores, agent_scores)
        if tau == tau:  # not NaN
            tau_val = round(float(tau), 4)

    recall = tp / float(tp + fn) if (tp + fn) > 0 else None
    precision = tp / float(tp + fp) if (tp + fp) > 0 else None
    auto_pass_allowed = agreement >= min_agreement

    return {
        "sample_count": n,
        "pass_veto_agreement": round(agreement, 4),
        "kendall_tau": tau_val,
        "hard_veto_recall": round(recall, 4) if recall is not None else None,
        "hard_veto_precision": round(precision, 4) if precision is not None else None,
        "min_agreement_threshold": min_agreement,
        "auto_pass_allowed": auto_pass_allowed,
        "drift_alert": not auto_pass_allowed,
    }
