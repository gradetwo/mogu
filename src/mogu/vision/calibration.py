"""Calibration & drift monitoring: human-vs-Agent agreement and Kendall tau."""

from __future__ import annotations

import math
from typing import Any

from scipy.stats import kendalltau


def compute_calibration_metrics(
    pairs: list[dict[str, Any]],
    *,
    min_agreement: float = 0.85,
    min_samples: int = 20,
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
        hs_raw, as_raw = row.get("human_score"), row.get("agent_score")
        if (
            hs_raw is not None
            and as_raw is not None
            and not isinstance(hs_raw, bool)
            and not isinstance(as_raw, bool)
        ):
            try:
                hs_f, as_f = float(hs_raw), float(as_raw)
                if math.isfinite(hs_f) and math.isfinite(as_f):
                    human_scores.append(hs_f)
                    agent_scores.append(as_f)
            except (TypeError, ValueError):
                pass
        def _veto_set(raw_v: Any) -> set[str]:
            if isinstance(raw_v, str):
                return {raw_v} if raw_v.strip() else set()
            if isinstance(raw_v, (list, tuple, set)):
                return {str(x) for x in raw_v if isinstance(x, str) and x.strip()}
            return set()
        h_veto = _veto_set(row.get("human_vetoes"))
        a_veto = _veto_set(row.get("agent_vetoes"))
        tp += len(h_veto & a_veto)
        fp += len(a_veto - h_veto)
        fn += len(h_veto - a_veto)

    agreement = agree / float(n)
    tau_val: float | None = None
    if len(human_scores) >= 3:
        tau, _ = kendalltau(human_scores, agent_scores)
        if math.isfinite(tau):
            tau_val = round(float(tau), 4)

    recall = tp / float(tp + fn) if (tp + fn) > 0 else None
    precision = tp / float(tp + fp) if (tp + fp) > 0 else None
    auto_pass_allowed = (n >= max(1, int(min_samples))) and (agreement >= min_agreement)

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
