"""Vision Curator role: pre-fit plate review and crop_manifest.json emission."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from mogu.ir.validate import validate_crop_manifest
from mogu.vision.panels import detect_auto_crop_boxes, generate_curator_overlay
from mogu.vision.provider import VLMProvider

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "curator_1.0.md"
PROMPT_VERSION = "curator_1.0"


def scale_crop_boxes_to_original(
    manifest: dict[str, Any],
    *,
    orig_width: int,
    orig_height: int,
    scale: float,
    boxes_in_overlay_coords: bool = False,
) -> dict[str, Any]:
    """Ensure every crop_box in a crop_manifest is in original plate pixel coordinates."""
    inv_scale = (1.0 / scale) if (boxes_in_overlay_coords and 0.0 < scale < 1.0) else 1.0
    for item in (manifest.get("chars") or manifest.get("glyphs") or []):
        box = item.get("crop_box")
        if not isinstance(box, dict):
            continue
        x = int(round(float(box.get("x", 0)) * inv_scale))
        y = int(round(float(box.get("y", 0)) * inv_scale))
        w = int(round(float(box.get("w", 1)) * inv_scale))
        h = int(round(float(box.get("h", 1)) * inv_scale))
        x = max(0, min(orig_width - 1, x))
        y = max(0, min(orig_height - 1, y))
        w = max(1, min(orig_width - x, w))
        h = max(1, min(orig_height - y, h))
        item["crop_box"] = {"x": x, "y": y, "w": w, "h": h}
    return manifest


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

    boxes = auto_boxes if auto_boxes is not None else detect_auto_crop_boxes(plate_image)
    overlay_info = generate_curator_overlay(
        plate_image,
        boxes,
        out_dir / f"{plate_id}_curator_overlay.png",
    )
    context = {
        "plate_id": plate_id,
        "original_image_size": {"width": overlay_info["orig_width"], "height": overlay_info["orig_height"]},
        "overlay_image_size": {"width": overlay_info["overlay_width"], "height": overlay_info["overlay_height"]},
        "overlay_scale": round(float(overlay_info["scale"]), 6),
        "coordinate_space": "original_plate_px",
        "auto_boxes": boxes,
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
    in_overlay_coords = str(manifest.pop("coordinate_space", "")).lower() in ("overlay", "overlay_px")
    scale_crop_boxes_to_original(
        manifest,
        orig_width=int(overlay_info["orig_width"]),
        orig_height=int(overlay_info["orig_height"]),
        scale=float(overlay_info["scale"]),
        boxes_in_overlay_coords=in_overlay_coords,
    )
    validate_crop_manifest(manifest)

    manifest["_trace"] = {
        "provider": resp.provider,
        "model": resp.model,
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "overlay_sha256": overlay_info["overlay_sha256"],
        "auto_box_count": len(boxes),
        "overlay_scale": overlay_info["scale"],
        "cache_hit": resp.cache_hit,
        "elapsed_ms": resp.elapsed_ms,
    }
    return manifest
