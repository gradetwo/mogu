"""Vision Noise Curator role: mask-level non-stroke defense with hard constraints.

The VLM only *nominates* connected components to erase.  This module enforces the
deterministic contract: never erase the main ink, never erase prior-protected dots,
never reduce largest-component ratio, and never delete >= 8% of total ink in one
verdict.  Any conflict downgrades the verdict to ``review`` and keeps the mask intact.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import math
import re
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw

from mogu.corpus.char_prior import SCRIPT_PRIOR_LIMITS
from mogu.vision.provider import VLMProvider

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "noise_curator_1.0.md"
PROMPT_VERSION = "noise_curator_1.0"
SCHEMA_VERSION = "agent-verdict/1.0"
ALLOWED_LABELS = {"paper_grain", "ink_splatter", "seal", "neighbor", "border", "attached_noise"}
MAX_ERASE_INK_RATIO = 0.08


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _component_table_with_ccl(
    mask: np.ndarray,
    char_prior: dict[str, Any] | None,
    protected_ids: list[int],
) -> tuple[dict[int, dict[str, Any]], int, int, np.ndarray, np.ndarray, int]:
    u = (mask > 0).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(u, 8)
    total_px = int(stats[1:, cv2.CC_STAT_AREA].sum()) if n > 1 else 0
    if n <= 1 or total_px <= 0:
        return {}, 0, total_px, labels, stats, n
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    main_idx = int(np.argmax(areas)) + 1
    dist = cv2.distanceTransform((labels != main_idx).astype(np.uint8), cv2.DIST_L2, 3) if n > 2 else None
    h, w = mask.shape[:2]
    shorter = max(1, min(h, w))
    boxes = (char_prior or {}).get("component_boxes") or []
    pset = set(int(i) for i in protected_ids)
    table: dict[int, dict[str, Any]] = {}
    for idx in range(1, n):
        x, y, ww, hh, area = [int(v) for v in stats[idx]]
        cx, cy = float(cents[idx][0]), float(cents[idx][1])
        cx_n, cy_n = cx / max(1, w) * 1000.0, cy / max(1, h) * 1000.0
        in_box = False
        for b in boxes:
            if isinstance(b, (list, tuple)) and len(b) >= 4:
                if float(b[0]) - 40 <= cx_n <= float(b[2]) + 40 and float(b[1]) - 40 <= cy_n <= float(b[3]) + 40:
                    in_box = True
                    break
        if dist is None or idx == main_idx:
            gap_px = 0.0
        else:
            sub_lbl = labels[y : y + hh, x : x + ww]
            sub_dist = dist[y : y + hh, x : x + ww]
            sub_hit = sub_lbl == idx
            gap_px = float(sub_dist[sub_hit].min()) if sub_hit.any() else 0.0
        table[idx] = {
            "component": idx,
            "area_px": int(area),
            "area_ratio": round(float(area) / max(1.0, float(total_px)), 5),
            "bbox": [x, y, ww, hh],
            "centroid_norm": [round(cx_n, 1), round(cy_n, 1)],
            "gap_to_main_px": round(gap_px, 2),
            "gap_to_main_frac": round(gap_px / shorter, 4),
            "in_prior_box": bool(in_box),
            "touches_border": bool(x <= 0 or y <= 0 or x + ww >= w or y + hh >= h),
            "is_main": bool(idx == main_idx),
            "prior_protected": bool(idx in pset),
        }
    return table, main_idx, total_px, labels, stats, n


def _component_table(mask: np.ndarray, char_prior: dict[str, Any] | None, protected_ids: list[int]) -> tuple[dict[int, dict[str, Any]], int, int]:
    table, main_idx, total_px, _labels, _stats, _n = _component_table_with_ccl(mask, char_prior, protected_ids)
    return table, main_idx, total_px


def generate_noise_curator_panel(
    image_path: Path,
    mask: np.ndarray,
    out_path: Path,
    *,
    char_prior: dict[str, Any] | None = None,
    protected_ids: list[int] | None = None,
    precomputed_table: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Render a side-by-side original crop + numbered mask overlay panel."""
    with Image.open(image_path) as _im:
        src = _im.convert("RGB")
    h, w = mask.shape[:2]
    if src.size != (w, h):
        src = src.resize((w, h), Image.Resampling.BILINEAR)
    scale = max(1, int(round(320.0 / max(1, min(h, w)))))
    scale = min(scale, max(1, 640 // max(1, max(h, w))))
    pw, ph = max(1, w * scale), max(1, h * scale)
    left = src.resize((pw, ph), Image.Resampling.NEAREST if scale <= 3 else Image.Resampling.BILINEAR)
    m8 = (mask.astype(np.uint8) * 255)
    right = Image.fromarray(np.stack([m8, m8, m8], axis=-1), mode="RGB").resize((pw, ph), Image.Resampling.NEAREST)
    panel = Image.new("RGB", (pw * 2 + 12, ph), (255, 255, 255))
    panel.paste(left, (0, 0))
    panel.paste(right, (pw + 12, 0))
    draw = ImageDraw.Draw(panel)
    off = pw + 12
    if precomputed_table is not None:
        table = precomputed_table
    else:
        table, _main_idx, _ = _component_table(mask, char_prior, protected_ids or [])
    # prior boxes (blue)
    for b in (char_prior or {}).get("component_boxes") or []:
        if isinstance(b, (list, tuple)) and len(b) >= 4:
            x0, y0, x1, y1 = [float(v) / 1000.0 for v in b[:4]]
            draw.rectangle([off + x0 * pw, y0 * ph, off + x1 * pw, y1 * ph], outline=(37, 99, 235), width=2)
    for idx, ft in table.items():
        x, y, ww, hh = ft["bbox"]
        color = (22, 163, 74) if ft["is_main"] else ((13, 148, 136) if ft["prior_protected"] else (220, 38, 38))
        draw.rectangle([off + x * scale, y * scale, off + (x + ww) * scale, y * scale + hh * scale], outline=color, width=2)
        cx, cy = ft["centroid_norm"]
        draw.text((off + cx / 1000.0 * pw + 3, cy / 1000.0 * ph + 1), str(idx), fill=color)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(out_path)
    return {"panel_path": str(out_path), "panel_sha256": _sha256_file(out_path), "scale": scale, "size": [panel.size[0], panel.size[1]]}


def _normalize_verdict(raw: dict[str, Any]) -> dict[str, Any]:
    v = dict(raw or {})
    verdict = str(v.get("verdict") or "").strip().lower()
    if verdict not in ("clean", "erase", "review"):
        verdict = "review"
    def _safe_int(x: Any, default: int | None = None) -> int | None:
        if isinstance(x, bool) or x is None:
            return default
        try:
            fv = float(x)
            if not math.isfinite(fv):
                return default
            return int(fv)
        except (TypeError, ValueError):
            return default

    def _safe_unit_float(x: Any) -> float:
        if isinstance(x, bool) or x is None:
            return 0.0
        try:
            fv = float(x)
        except (TypeError, ValueError):
            return 0.0
        if not math.isfinite(fv):
            return 0.0
        return round(max(0.0, min(1.0, fv)), 4)

    def _ints(key: str) -> list[int]:
        vals = v.get(key)
        out: list[int] = []
        if isinstance(vals, list):
            for x in vals:
                iv = _safe_int(x)
                if iv is not None:
                    out.append(iv)
        return sorted(set(out))
    reasons: list[dict[str, Any]] = []
    for r in v.get("reasons") or []:
        if not isinstance(r, dict):
            continue
        comp = _safe_int(r.get("component", 0), 0)
        assert comp is not None
        label = str(r.get("label") or "attached_noise")
        if label not in ALLOWED_LABELS:
            label = "attached_noise"
        reasons.append({"component": comp, "label": label, "confidence": _safe_unit_float(r.get("confidence", 0.0))})
    confidence = _safe_unit_float(v.get("confidence", 0.0))
    return {
        "schema_version": SCHEMA_VERSION,
        "verdict": verdict,
        "keep_components": _ints("keep_components"),
        "erase_components": _ints("erase_components"),
        "erase_mask_hint": str(v.get("erase_mask_hint") or ""),
        "reasons": reasons,
        "protected_dots": _ints("protected_dots"),
        "confidence": confidence,
    }


def run_noise_curator(
    provider: VLMProvider,
    *,
    image_path: Path,
    mask: np.ndarray,
    char: str,
    script: str | None,
    out_dir: Path,
    glyph_id: str = "",
    char_prior: dict[str, Any] | None = None,
    benchmark_stroke_count: int | None = None,
    prior_decision: dict[str, Any] | None = None,
    geometry_confidence: dict[str, Any] | None = None,
    binarization: str | None = None,
    prior_protected_component_ids: list[int] | None = None,
    allow_protected_override: bool = False,
    max_protected_overrides: int = 2,
) -> dict[str, Any]:
    """Run the vision noise curator and deterministically enforce mask hard constraints.

    Returns ``{"verdict": dict, "mask": cleaned_mask, "audit": dict}``.
    """
    image_path = Path(image_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]
    input_image_sha256 = _sha256_file(image_path) if image_path.exists() else ""
    prior_decision = dict(prior_decision or {})
    protected_ids = list(prior_protected_component_ids or prior_decision.get("prior_protected_component_ids") or [])
    table, main_idx, total_px, labels, stats, n = _component_table_with_ccl(mask, char_prior, protected_ids)
    mask_u = (mask > 0).astype(np.uint8)
    protected_ids = sorted(set(int(i) for i in protected_ids if 1 <= int(i) < n))
    protected_ids = sorted(set(protected_ids + ([main_idx] if main_idx else [])))
    raw_tag = glyph_id or f"{char}_{hashlib.sha256(f'{char}|{script}'.encode()).hexdigest()[:8]}"
    tag = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw_tag)).strip("._")[:64] or hashlib.sha256(str(raw_tag).encode("utf-8", errors="replace")).hexdigest()[:12]
    panel = generate_noise_curator_panel(
        image_path, mask, out_dir / f"noise_curator_{tag}.png",
        char_prior=char_prior, protected_ids=protected_ids,
        precomputed_table=table,
    )
    context = {
        "glyph_id": glyph_id,
        "char": char,
        "script": script or "unknown",
        "benchmark_stroke_count": benchmark_stroke_count,
        "char_prior": char_prior or {},
        "prior_decision": prior_decision,
        "binarization": binarization,
        "geometry_confidence": geometry_confidence or {},
        "mask_shape": [int(mask.shape[0]), int(mask.shape[1])],
        "main_component": main_idx,
        "protected_components": protected_ids,
        "components": list(table.values()),
    }
    prompt = f"{rubric_text}\n\n## Input Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="noise_curator",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=[Path(panel["panel_path"])],
        extra_context={
            "glyph_id": glyph_id,
            "char": char,
            "script": script,
            "image_sha256": input_image_sha256,
            "rubric_hash": rubric_hash,
        },
    )
    model_verdict = _normalize_verdict(resp.parsed_json)
    verdict = dict(model_verdict)
    model_verdict_snapshot = dict(model_verdict)
    requested = list(model_verdict["erase_components"])
    rejected: list[dict[str, Any]] = []
    conflict_reasons: list[str] = []
    allowed: list[int] = []
    protected_overrides: list[int] = []
    for cid in requested:
        if cid == main_idx or cid not in table:
            rejected.append({"component": cid, "reason": "main_or_unknown_component"})
            conflict_reasons.append("requested_main_or_unknown_component")
        elif cid in protected_ids:
            if allow_protected_override and len(protected_overrides) < max(1, int(max_protected_overrides)):
                allowed.append(cid)
                protected_overrides.append(cid)
            else:
                rejected.append({"component": cid, "reason": "prior_protected_dot"})
                conflict_reasons.append("requested_prior_protected_dot")
        else:
            allowed.append(cid)
    erase_px = int(sum(int(stats[cid, cv2.CC_STAT_AREA]) for cid in allowed))
    erase_ratio = float(erase_px) / max(1.0, float(total_px))
    if allowed and erase_ratio >= MAX_ERASE_INK_RATIO:
        rejected.extend({"component": cid, "reason": "erase_ink_ratio_limit"} for cid in allowed)
        conflict_reasons.append("erase_ink_ratio_limit")
        allowed = []
        erase_px = 0
        erase_ratio = 0.0
    if model_verdict["verdict"] != "erase":
        allowed = []
        erase_px = 0
        erase_ratio = 0.0
    if conflict_reasons:
        verdict["verdict"] = "review"
        verdict["erase_components"] = []
    else:
        verdict["erase_components"] = sorted(allowed)
    if model_verdict["verdict"] == "erase" and not requested and not conflict_reasons:
        verdict["verdict"] = "review"
        conflict_reasons.append("erase_without_components")
    erase_mask = np.zeros_like(mask_u, dtype=np.uint8)
    for cid in verdict["erase_components"]:
        erase_mask[labels == cid] = 1
    cleaned_mask = (mask_u > 0) & (erase_mask == 0)
    erased_px = int(erase_mask.sum())
    erase_delta = float(erased_px) / max(1.0, float(total_px))
    before_largest = float(stats[1:, cv2.CC_STAT_AREA].max()) / max(1, total_px) if len(stats) > 1 else 0.0
    if verdict["erase_components"] and erased_px > 0:
        after_stats = cv2.connectedComponentsWithStats(cleaned_mask.astype(np.uint8), 8)[2]
        after_total = int(cleaned_mask.sum())
        after_largest = float(after_stats[1:, cv2.CC_STAT_AREA].max()) / max(1, after_total) if after_total > 0 and len(after_stats) > 1 else 0.0
        # Enforce deterministic invariant: erasing noise must never empty the mask or decrease largest-component ratio
        if after_total <= 0 or after_largest < before_largest - 1e-6:
            conflict_reasons.append("largest_component_ratio_decreased")
            verdict["verdict"] = "review"
            verdict["erase_components"] = []
            erase_mask = np.zeros_like(mask_u, dtype=np.uint8)
            cleaned_mask = mask_u > 0
            erased_px = 0
            erase_delta = 0.0
            after_largest = before_largest
    else:
        after_largest = before_largest
    erase_source = "vision" if verdict["erase_components"] and erased_px > 0 else "none"
    verdict_id = hashlib.sha256(
        json.dumps(
            {
                "verdict": model_verdict_snapshot,
                "final": verdict,
                "image_sha256": input_image_sha256,
                "rubric_hash": rubric_hash,
                "char": char,
                "glyph_id": glyph_id,
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()[:16]
    verdict.update(
        {
            "role": "noise_curator",
            "verdict_id": verdict_id,
            "rubric_hash": rubric_hash,
            "input_image_sha256": input_image_sha256,
            "panel_sha256": panel["panel_sha256"],
            "erase_source": erase_source,
            "erase_ink_ratio_delta": round(erase_delta, 6),
            "protected_overrides": protected_overrides,
            "rejected_components": rejected,
            "conflicts": sorted(set(conflict_reasons)),
            "inputs": {
                "char": char,
                "script": script,
                "benchmark_stroke_count": benchmark_stroke_count,
                "prior_decision": prior_decision,
                "geometry_confidence": geometry_confidence or {},
                "binarization": binarization,
                "prompt_version": PROMPT_VERSION,
                "model": resp.model,
                "provider": resp.provider,
                "cache_hit": bool(resp.cache_hit),
                "panel_path": panel["panel_path"],
            },
        }
    )
    audit = {
        "erase_source": erase_source,
        "erase_components": verdict["erase_components"],
        "erase_ink_ratio_delta": round(erase_delta, 6),
        "largest_component_ratio_before": round(before_largest, 5),
        "largest_component_ratio_after": round(after_largest, 5),
        "verdict_id": verdict_id,
        "rubric_hash": rubric_hash,
        "input_image_sha256": input_image_sha256,
        "prompt_version": PROMPT_VERSION,
        "model": resp.model,
        "provider": resp.provider,
        "cache_hit": bool(resp.cache_hit),
        "prior_protected_dots": len([i for i in protected_ids if i != main_idx]),
        "protected_overrides": protected_overrides,
        "allow_protected_override": bool(allow_protected_override),
        "rejected_components": rejected,
    }
    return {"verdict": verdict, "mask": cleaned_mask, "audit": audit, "erase_mask": erase_mask.astype(bool)}


def needs_noise_review(
    *,
    quality_grade: str | None = None,
    ink_components_total: int | None = None,
    geometry_confidence: dict[str, Any] | None = None,
    prior_decision: dict[str, Any] | None = None,
    script: str | None = None,
    stroke_count: int | None = None,
    benchmark_stroke_count: int | None = None,
) -> tuple[bool, list[str]]:
    """Deterministic high-risk triage for tiered vision review (doc §4.2)."""
    reasons: list[str] = []
    if quality_grade and str(quality_grade).upper() != "A":
        reasons.append("stage0_grade_non_A")
    if ink_components_total is not None and int(ink_components_total) >= 20:
        reasons.append("ink_components_total_ge_20")
    if isinstance(geometry_confidence, dict):
        lvl = str(geometry_confidence.get("level") or "").lower()
        raw_sc = geometry_confidence.get("score", 1.0)
        if isinstance(raw_sc, bool) or raw_sc is None:
            score = 0.0
        else:
            try:
                score = float(raw_sc)
            except (TypeError, ValueError):
                score = 0.0
        if lvl == "low" or (not math.isfinite(score)) or score < 0.5:
            reasons.append("stage1_geometry_low")
    pd = prior_decision or {}
    if str(pd.get("prior_decision") or "") == "protected_over_budget_conflict":
        reasons.append("prior_conflict")
    if str(pd.get("prior_decision") or "") == "prior_under_stroke" or bool(pd.get("stage1_under_stroke", False)):
        reasons.append("prior_under_stroke")
    sc = str(script or "").strip().lower()
    strength = SCRIPT_PRIOR_LIMITS.get(sc, (1, 1, "medium"))[2]
    if (
        strength == "strict"
        and stroke_count is not None
        and benchmark_stroke_count is not None
        and int(stroke_count) != int(benchmark_stroke_count)
    ):
        reasons.append("strict_script_stroke_count_mismatch")
    return bool(reasons), reasons