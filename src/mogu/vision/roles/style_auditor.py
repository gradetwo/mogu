"""Style Auditor role: batch-level drift inspection against authentic master references."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from mogu.vision.panels import generate_style_audit_sheet
from mogu.vision.provider import VLMProvider
from mogu.vision.verdicts import validate_verdict_consistency

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "style_auditor_1.0.md"
PROMPT_VERSION = "style_auditor_1.0"


def run_style_auditor(
    provider: VLMProvider,
    *,
    master_id: str,
    script: str,
    sample_paths: list[Path],
    reference_paths: list[Path],
    factual_stats: dict[str, Any],
    out_dir: Path,
    round_num: int = 1,
) -> dict[str, Any]:
    """Compare accepted samples against authentic references and emit style audit verdict."""
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]

    sheet_info = generate_style_audit_sheet(
        sample_paths,
        reference_paths,
        title=f"{master_id}/{script}",
        out_path=out_dir / f"style_audit_{master_id}_{script}.png",
    )
    context = {
        "master_id": master_id,
        "script": script,
        "factual_stats": factual_stats,
    }
    prompt = f"{rubric_text}\n\n## Batch Factual Summary\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="style_auditor",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=[Path(sheet_info["sheet_path"])],
        extra_context={"master_id": master_id, "script": script, "rubric_hash": rubric_hash},
    )
    verdict = dict(resp.parsed_json)
    verdict.setdefault("schema_version", "agent-verdict/1.0")
    verdict.setdefault("verdict_id", f"vs_{uuid.uuid4().hex[:12]}")
    verdict["role"] = "style_auditor"
    task = dict(verdict.get("task") or {})
    task.setdefault("glyph_id", f"style_audit:{master_id}:{script}")
    task.setdefault("master_id", master_id)
    task.setdefault("script", script)
    task.setdefault("round", int(round_num))
    verdict["task"] = task
    verdict["inputs"] = {
        "panel_sha256": sheet_info["sheet_sha256"],
        "sheet_sha256": sheet_info["sheet_sha256"],
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "model": resp.model,
        "provider": resp.provider,
    }
    validate_verdict_consistency(verdict)
    return verdict
