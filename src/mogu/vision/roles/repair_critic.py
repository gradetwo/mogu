"""Stage 0 Repair Critic: visual verification of deterministic mask repair candidates.

The deterministic guard is authoritative: a candidate cannot be accepted if it loses
too much baseline ink, collapses the main component ratio, or the visual agent reports
lost strokes / merged strokes / topology damage.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mogu.vision.provider import VLMProvider

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "repair_critic_1.0.md"
PROMPT_VERSION = "repair_critic_1.0"
SCHEMA_VERSION = "agent-verdict/1.0"
MAX_LOST_INK_RATIO = 0.18
MAX_COMPONENT_RATIO_DROP = 0.15


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _largest_ratio(mask: np.ndarray) -> float:
    m = (mask > 0).astype(np.uint8)
    total = int(m.sum())
    if total <= 0:
        return 0.0
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return 0.0
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / float(total)


def _safe_float(x: Any, default: float = 0.0) -> float:
    if isinstance(x, bool) or x is None:
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _normalize_verdict(raw: dict[str, Any]) -> dict[str, Any]:
    v = dict(raw or {})
    verdict = str(v.get("verdict") or "").strip().lower()
    if verdict not in ("accept", "reject", "review"):
        verdict = "review"
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "confidence": max(0.0, min(1.0, _safe_float(v.get("confidence"), 0.0))),
        "topology_preserved": bool(v.get("topology_preserved", False)),
        "lost_true_strokes": bool(v.get("lost_true_strokes", False)),
        "merged_distinct_strokes": bool(v.get("merged_distinct_strokes", False)),
        "removed_real_ink": bool(v.get("removed_real_ink", False)),
        "reason": str(v.get("reason") or "")[:300],
    }


def generate_repair_panel(
    image_path: Path,
    baseline_mask: np.ndarray,
    candidate_mask: np.ndarray,
    out_path: Path,
) -> dict[str, Any]:
    with Image.open(image_path) as im:
        src = im.convert("RGB")
    h, w = baseline_mask.shape[:2]
    if src.size != (w, h):
        src = src.resize((w, h), Image.Resampling.BILINEAR)
    scale = max(1, min(int(round(300.0 / max(1, min(h, w)))), max(1, 640 // max(1, max(h, w)))))
    pw, ph = max(1, w * scale), max(1, h * scale)
    src_r = src.resize((pw, ph), Image.Resampling.NEAREST if scale <= 3 else Image.Resampling.BILINEAR)
    base = (baseline_mask > 0).astype(np.uint8) * 255
    cand = (candidate_mask > 0).astype(np.uint8) * 255
    diff = np.zeros((h, w, 3), dtype=np.uint8)
    diff[..., 0] = ((baseline_mask > 0) & (candidate_mask <= 0)).astype(np.uint8) * 255
    diff[..., 1] = ((baseline_mask <= 0) & (candidate_mask > 0)).astype(np.uint8) * 255
    diff[..., 2] = ((baseline_mask > 0) & (candidate_mask > 0)).astype(np.uint8) * 90

    def _tile(arr: np.ndarray) -> Image.Image:
        im2 = Image.fromarray(arr).resize((pw, ph), Image.Resampling.NEAREST)
        return im2.convert("RGB") if im2.mode != "RGB" else im2

    tiles = [
        ("original", src_r),
        ("baseline", _tile(base)),
        ("candidate", _tile(cand)),
        ("diff (red=removed green=added)", _tile(diff)),
    ]
    panel = Image.new("RGB", (pw * 4 + 36, ph + 22), (250, 250, 250))
    draw = ImageDraw.Draw(panel)
    for i, (label, tile) in enumerate(tiles):
        x = i * (pw + 12)
        panel.paste(tile, (x, 0))
        draw.text((x + 2, ph + 4), label, fill=(20, 20, 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)
    return {"panel_path": str(out_path), "panel_sha256": _sha256(out_path), "scale": scale, "size": list(panel.size)}


def run_repair_critic(
    provider: VLMProvider,
    *,
    image_path: Path,
    baseline_mask: np.ndarray,
    candidate_mask: np.ndarray,
    char: str,
    script: str | None,
    action: str,
    out_dir: Path,
    glyph_id: str = "",
    before_metrics: dict[str, Any] | None = None,
    after_metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = baseline_mask > 0
    c = candidate_mask > 0
    if b.shape != c.shape:
        c = cv2.resize(c.astype(np.uint8), (b.shape[1], b.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    base_px = max(1, int(b.sum()))
    cand_px = int(c.sum())
    removed_px = int((b & ~c).sum())
    added_px = int((c & ~b).sum())
    lost_ratio = float(removed_px) / float(base_px)
    gained_ratio = float(added_px) / float(base_px)
    ink_retention = float(cand_px) / float(base_px)
    largest_before = _largest_ratio(b)
    largest_after = _largest_ratio(c)
    guard_reasons: list[str] = []
    if cand_px <= 0:
        guard_reasons.append("candidate_empty")
    if lost_ratio > MAX_LOST_INK_RATIO:
        guard_reasons.append("lost_ink_ratio_exceeded")
    if ink_retention < 0.70:
        guard_reasons.append("ink_retention_below_0.70")
    if largest_after < largest_before - MAX_COMPONENT_RATIO_DROP:
        guard_reasons.append("main_component_ratio_collapsed")
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", glyph_id or f"{char}_{action}")[:48] or "glyph"
    panel = generate_repair_panel(image_path, b, c, out_dir / f"repair_critic_{safe}.png")
    context = {
        "glyph_id": glyph_id, "char": char, "script": script or "unknown", "action": action,
        "diff": {"removed_px": removed_px, "added_px": added_px, "lost_ink_ratio": round(lost_ratio, 4),
                 "gained_ink_ratio": round(gained_ratio, 4), "ink_retention": round(ink_retention, 4)},
        "largest_component_ratio_before": round(largest_before, 4),
        "largest_component_ratio_after": round(largest_after, 4),
        "before_metrics": before_metrics or {}, "after_metrics": after_metrics or {},
        "deterministic_guard_reasons": guard_reasons,
    }
    prompt = f"{rubric_text}\n\n## Task Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="repair_critic", prompt=prompt, prompt_version=PROMPT_VERSION,
        image_paths=[Path(panel["panel_path"])],
        extra_context={"glyph_id": glyph_id, "action": action, "rubric_hash": rubric_hash},
    )
    verdict = _normalize_verdict(resp.parsed_json)
    model_verdict = verdict["verdict"]
    if verdict["lost_true_strokes"] or verdict["merged_distinct_strokes"] or verdict["removed_real_ink"] or not verdict["topology_preserved"]:
        guard_reasons.append("agent_reported_topology_or_ink_damage")
    if guard_reasons:
        verdict["verdict"] = "reject" if model_verdict == "reject" or "candidate_empty" in guard_reasons or "lost_ink_ratio_exceeded" in guard_reasons else "review"
    elif model_verdict != "accept":
        verdict["verdict"] = model_verdict
    verdict_id = hashlib.sha256(json.dumps({"model": model_verdict, "final": verdict, "action": action, "panel": panel["panel_sha256"]}, sort_keys=True).encode()).hexdigest()[:16]
    return {
        "verdict": verdict,
        "audit": {
            "role": "repair_critic", "verdict_id": verdict_id, "rubric_hash": rubric_hash,
            "prompt_version": PROMPT_VERSION, "model": resp.model, "provider": resp.provider,
            "cache_hit": bool(resp.cache_hit), "panel_path": panel["panel_path"],
            "panel_sha256": panel["panel_sha256"],
            "guard": {"reasons": sorted(set(guard_reasons)), "lost_ink_ratio": round(lost_ratio, 4),
                      "gained_ink_ratio": round(gained_ratio, 4), "ink_retention": round(ink_retention, 4),
                      "largest_before": round(largest_before, 4), "largest_after": round(largest_after, 4)},
            "input_image_sha256": _sha256(image_path) if image_path.exists() else "",
        },
    }
