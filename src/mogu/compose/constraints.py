"""Translate Fit Critic parameter hints into validated agent_constraints.json and 512x512 weight map."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mogu.ir.validate import validate_constraints

ALLOWED_PARAM_ACTIONS = frozenset(
    {
        "extend_exit",
        "shorten_exit",
        "extend_entry",
        "shorten_entry",
        "widen_stroke",
        "narrow_stroke",
        "shift_stroke",
        "adjust_corner",
        "increase_pressure",
        "decrease_pressure",
        "adjust_tilt",
    }
)

ALLOWED_TOPOLOGY_ACTIONS = frozenset(
    {
        "add_stroke",
        "delete_stroke",
        "split_stroke",
        "merge_strokes",
        "reverse_stroke",
        "reorder_strokes",
    }
)

MAX_DELTA_EM = 250.0


def _clamp(val: float, lo: float, hi: float) -> tuple[float, bool]:
    if val < lo:
        return lo, True
    if val > hi:
        return hi, True
    return val, False


def rasterize_weight_map(
    bboxes_em: list[list[float]],
    out_path: Path,
    *,
    size: int = 512,
    base_weight: int = 64,
    defect_weight: int = 255,
) -> Path:
    """Deterministically rasterize defect bbox_em regions onto a 512x512 uint8 weight map."""
    grid = np.full((size, size), base_weight, dtype=np.uint8)
    scale = size / 1000.0
    for bbox in bboxes_em:
        if len(bbox) != 4:
            continue
        x0 = max(0, min(size - 1, int(round(bbox[0] * scale))))
        y0 = max(0, min(size - 1, int(round(bbox[1] * scale))))
        x1 = max(x0 + 1, min(size, int(round(bbox[2] * scale))))
        y1 = max(y0 + 1, min(size, int(round(bbox[3] * scale))))
        grid[y0:y1, x0:x1] = defect_weight
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid, mode="L").save(out_path)
    return out_path


def build_agent_constraints(
    verdict: dict[str, Any],
    ir_doc: dict[str, Any],
    weight_map_path: Path,
) -> tuple[dict[str, Any], bool]:
    """Validate hints from Fit Critic verdict and emit agent_constraints.json + weight map.

    Returns (constraints_doc, needs_review_flag).
    """
    valid_stroke_ids = {int(s.get("stroke_index", s.get("stroke_id", i))) for i, s in enumerate(ir_doc.get("strokes", []))}
    stroke_constraints: list[dict[str, Any]] = []
    dropped_hints: list[dict[str, Any]] = []
    defect_bboxes: list[list[float]] = []

    for defect in verdict.get("defects", []):
        bbox = defect.get("bbox_em")
        if isinstance(bbox, list) and len(bbox) == 4:
            defect_bboxes.append([float(v) for v in bbox])
        hint = defect.get("param_hint")
        if not hint:
            continue
        sid = int(defect.get("stroke_id", -1))
        action = str(hint.get("action", ""))
        if sid not in valid_stroke_ids:
            dropped_hints.append({"stroke_id": sid, "action": action, "reason": "unknown_stroke_id"})
            continue
        if action not in ALLOWED_PARAM_ACTIONS:
            dropped_hints.append({"stroke_id": sid, "action": action, "reason": "action_not_in_whitelist"})
            continue

        clamped = False
        delta = hint.get("delta_em")
        clean_delta: list[float] | None = None
        if isinstance(delta, list) and len(delta) == 2:
            dx, c1 = _clamp(float(delta[0]), -MAX_DELTA_EM, MAX_DELTA_EM)
            dy, c2 = _clamp(float(delta[1]), -MAX_DELTA_EM, MAX_DELTA_EM)
            clamped = clamped or c1 or c2
            clean_delta = [round(dx, 3), round(dy, 3)]

        scale_val = hint.get("scale")
        clean_scale: float | None = None
        if scale_val is not None:
            sc, c3 = _clamp(float(scale_val), 0.25, 3.0)
            clamped = clamped or c3
            clean_scale = round(sc, 4)

        item: dict[str, Any] = {
            "stroke_id": sid,
            "action": action,
            "clamped": clamped,
        }
        if clean_delta is not None:
            item["delta_em"] = clean_delta
        if clean_scale is not None:
            item["scale"] = clean_scale
        stroke_constraints.append(item)

    rasterize_weight_map(defect_bboxes, weight_map_path)

    constraints_doc: dict[str, Any] = {
        "schema_version": "agent-constraints/1.0",
        "source_verdict_id": str(verdict.get("verdict_id", "unknown")),
        "glyph_id": str(verdict.get("task", {}).get("glyph_id", ir_doc.get("glyph_id", "unknown"))),
        "weight_map_path": str(weight_map_path),
        "stroke_constraints": stroke_constraints,
        "dropped_hints": dropped_hints,
    }
    validate_constraints(constraints_doc)
    needs_review = len(dropped_hints) > 0
    return constraints_doc, needs_review
