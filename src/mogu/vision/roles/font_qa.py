"""Font QA role: release-level visual inspection of compiled TTF specimens and coverage."""

from __future__ import annotations

import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

from mogu.vision.provider import VLMProvider
from mogu.vision.verdicts import validate_verdict_consistency

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "font_qa_1.0.md"
PROMPT_VERSION = "font_qa_1.0"


def run_font_qa(
    provider: VLMProvider,
    *,
    build_id: str,
    master_id: str,
    specimen_paths: list[Path],
    coverage_report: dict[str, Any],
    manifest_summary: dict[str, Any],
) -> dict[str, Any]:
    """Run Font QA VLM over rendered font specimens and factual coverage report."""
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]

    context = {
        "build_id": build_id,
        "master_id": master_id,
        "coverage_report": coverage_report,
        "manifest_summary": manifest_summary,
    }
    prompt = f"{rubric_text}\n\n## Font Build Factual Report\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="font_qa",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=specimen_paths,
        extra_context={"build_id": build_id, "master_id": master_id, "rubric_hash": rubric_hash},
    )
    verdict = dict(resp.parsed_json)
    verdict.setdefault("schema_version", "agent-verdict/1.0")
    verdict.setdefault("verdict_id", f"vf_{uuid.uuid4().hex[:12]}")
    verdict["role"] = "font_qa"
    verdict.setdefault("task", {"build_id": build_id, "master_id": master_id})
    verdict["inputs"] = {
        "panel_sha256": hashlib.sha256(",".join(str(p) for p in specimen_paths).encode()).hexdigest(),
        "specimen_count": len(specimen_paths),
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "model": resp.model,
        "provider": resp.provider,
    }
    validate_verdict_consistency(verdict)
    return verdict
