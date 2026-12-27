"""Fit Critic role: per-glyph visual adjudication with hard-veto and metric-flag re-review."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import json
import uuid
from pathlib import Path
from typing import Any

from mogu.config import GatesConfig
from mogu.vision.panels import generate_fit_critic_panel
from mogu.vision.provider import VLMProvider
from mogu.vision.verdicts import GateDecision, evaluate_fit_verdict
from mogu.vision.topology_guard import evaluate_topology_guard

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "fit_critic_1.0.md"
PROMPT_VERSION = "fit_critic_1.0"


def run_fit_critic(
    provider: VLMProvider,
    *,
    glyph_id: str,
    ir_doc: dict[str, Any],
    target_path: Path,
    render_path: Path,
    out_dir: Path,
    gates: GatesConfig,
    round_num: int = 1,
    residual_summary: dict[str, Any] | None = None,
    prev_overall: float | None = None,
    reference_ir: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], GateDecision, dict[str, Any]]:
    """Generate 4-up evidence panel, run deterministic topology guard, invoke Fit Critic, gate."""
    topology_report = evaluate_topology_guard(
        ir_doc,
        render_path=render_path,
        target_path=target_path,
        reference_ir=reference_ir,
    )
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]

    panel_info = generate_fit_critic_panel(target_path, render_path, ir_doc, out_dir, yanshi_hotspots=(residual_summary or {}).get('hotspots'))
    image_paths = [Path(panel_info["panel_path"])] + [Path(z["path"]) for z in panel_info["zooms"]]

    context = {
        "glyph_id": glyph_id,
        "text": ir_doc.get("char", ""),
        "script": ir_doc.get("script", ""),
        "master": (ir_doc.get("provenance") or {}).get("master_id") or ir_doc.get("master", ""),
        "round": round_num,
        "stroke_count": len(ir_doc.get("strokes", [])),
        "residual_hint_only": residual_summary or {},
        "topology_guard": {
            "severe": topology_report.get("severe"),
            "severe_codes": topology_report.get("severe_codes", []),
            "warning_codes": topology_report.get("warning_codes", []),
            "render_betti": {
                "beta0": (topology_report.get("render") or {}).get("beta0"),
                "beta1": (topology_report.get("render") or {}).get("beta1"),
            },
            "target_betti": {
                "beta0": (topology_report.get("target") or {}).get("beta0"),
                "beta1": (topology_report.get("target") or {}).get("beta1"),
            },
        },
    }
    prompt = f"{rubric_text}\n\n## Task Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"

    resp = provider.complete_json(
        role="fit_critic",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=image_paths,
        extra_context={"glyph_id": glyph_id, "round": round_num, "rubric_hash": rubric_hash},
    )
    verdict = dict(resp.parsed_json)
    verdict.setdefault("schema_version", "agent-verdict/1.0")
    verdict.setdefault("verdict_id", f"va_{uuid.uuid4().hex[:12]}")
    verdict["role"] = "fit_critic"
    verdict.setdefault("task", {"glyph_id": glyph_id, "round": round_num, "script": ir_doc.get("script", ""), "text": ir_doc.get("char", "")})
    verdict["inputs"] = {
        "panel_sha256": panel_info["panel_sha256"],
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "model": resp.model,
        "provider": resp.provider,
        "cache_hit": resp.cache_hit,
        "elapsed_ms": resp.elapsed_ms,
        "topology_guard": {
            "severe": topology_report.get("severe"),
            "severe_codes": topology_report.get("severe_codes", []),
            "warning_codes": topology_report.get("warning_codes", []),
            "render_beta0": (topology_report.get("render") or {}).get("beta0"),
            "render_beta1": (topology_report.get("render") or {}).get("beta1"),
        },
    }

    def _finite_nonneg(val: Any) -> float:
        if isinstance(val, bool) or val is None:
            return 0.0
        try:
            fv = float(val)
        except (TypeError, ValueError):
            return 0.0
        return fv if math.isfinite(fv) and fv > 0.0 else 0.0

    rs = residual_summary or {}
    yanshi_hotspot = _finite_nonneg(rs.get("max_hotspot_residual", 0.0))
    if yanshi_hotspot <= 0.0 and isinstance(rs.get("hotspots"), list):
        scores = [_finite_nonneg(h.get("score", 0.0)) for h in rs["hotspots"] if isinstance(h, dict) and h.get("score") is not None]
        if scores:
            yanshi_hotspot = max(scores)
    max_hotspot = max(
        _finite_nonneg(panel_info.get("max_hotspot_residual", 0.0)),
        yanshi_hotspot,
    )
    decision = evaluate_fit_verdict(
        verdict,
        gates,
        max_hotspot_residual=max_hotspot,
        prev_overall=prev_overall,
        topology_report=topology_report,
    )
    return verdict, decision, panel_info
