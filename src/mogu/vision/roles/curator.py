"""Vision Curator role: pre-fit plate review and crop_manifest.json emission."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mogu.ir.validate import validate_crop_manifest
from mogu.vision.panels import generate_curator_overlay
from mogu.vision.provider import VLMProvider

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "curator_1.0.md"
PROMPT_VERSION = "curator_1.0"


def run_vision_curator(
    provider: VLMProvider,
    *,
    plate_id: str,
    plate_image: Path,
    out_dir: Path,
    auto_boxes: list[dict[str, Any]] | None = None,
    draft_transcription: list[str] | None = None,
) -> dict[str, Any]:
    """Run Vision Curator on a plate image and return a validated crop-manifest/1.0 dict."""
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]

    overlay_info = generate_curator_overlay(
        plate_image,
        auto_boxes or [],
        out_dir / f"{plate_id}_curator_overlay.png",
    )
    context = {
        "plate_id": plate_id,
        "auto_boxes": auto_boxes or [],
        "draft_transcription": draft_transcription or [],
    }
    prompt = f"{rubric_text}\n\n## Input Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="curator",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=[Path(overlay_info["overlay_path"])],
        extra_context={"plate_id": plate_id, "rubric_hash": rubric_hash},
    )
    manifest = dict(resp.parsed_json)
    manifest.setdefault("schema_version", "crop-manifest/1.0")
    manifest.setdefault("plate_id", plate_id)
    validate_crop_manifest(manifest)

    manifest["_trace"] = {
        "provider": resp.provider,
        "model": resp.model,
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "overlay_sha256": overlay_info["overlay_sha256"],
        "cache_hit": resp.cache_hit,
        "elapsed_ms": resp.elapsed_ms,
    }
    return manifest
