"""Translate Fit Critic parameter hints into validated agent_constraints.json and 512x512 weight map."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from mogu.ir.validate import validate_constraints

_SCHEMA_PATH = Path(__file__).resolve().parent.parent / "ir" / "schema" / "agent_constraints_v1.schema.json"
_SCHEMA_DOC = json.loads(_SCHEMA_PATH.read_text(encoding="utf-8"))

# Single source of truth: action whitelists derived directly from agent_constraints_v1.schema.json
ALLOWED_PARAM_ACTIONS: frozenset[str] = frozenset(
    _SCHEMA_DOC["properties"]["stroke_constraints"]["items"]["properties"]["action"]["enum"]
)
ALLOWED_TOPOLOGY_ACTIONS: frozenset[str] = frozenset(
    _SCHEMA_DOC["properties"]["topology_actions"]["items"]["properties"]["action"]["enum"]
)

# Convenience aliases from legacy/LLM synonyms to canonical schema actions
_ACTION_ALIASES: dict[str, str] = {
    "widen_stroke": "widen",
    "widen_body": "widen",
    "narrow_stroke": "narrow",
    "narrow_body": "narrow",
    "thin": "narrow",
    "shift_stroke": "shift_anchor",
    "nudge": "shift_anchor",
    "adjust_corner": "sharpen_corner",
    "shorten": "shorten_exit",
}

MAX_DELTA_EM = 250.0
SCALE_MIN = 0.5
SCALE_MAX = 2.0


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
    *,
    global_hints: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """Validate hints from Fit Critic verdict and emit schema-aligned agent_constraints.json + weight map.

    Returns (constraints_doc, needs_review_flag).
    """
    valid_stroke_ids = {
        int(s.get("stroke_index", s.get("stroke_id", i))) for i, s in enumerate(ir_doc.get("strokes", []))
    }
    stroke_constraints: list[dict[str, Any]] = []
    topology_actions: list[dict[str, Any]] = []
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
        raw_action = str(hint.get("action", ""))
        action = _ACTION_ALIASES.get(raw_action, raw_action)
        if sid not in valid_stroke_ids:
            dropped_hints.append({"stroke_id": sid, "action": raw_action, "reason": "unknown_stroke_id"})
            continue
        if action in ALLOWED_TOPOLOGY_ACTIONS:
            topo_item: dict[str, Any] = {"action": action, "stroke_id": sid}
            extra_params = {k: v for k, v in hint.items() if k != "action"}
            if extra_params:
                topo_item["params"] = extra_params
            topology_actions.append(topo_item)
            continue
        if action not in ALLOWED_PARAM_ACTIONS:
            dropped_hints.append({"stroke_id": sid, "action": raw_action, "reason": "action_not_in_whitelist"})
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
            sc, c3 = _clamp(float(scale_val), SCALE_MIN, SCALE_MAX)
            clamped = clamped or c3
            clean_scale = round(sc, 4)

        angle_val = hint.get("angle_delta_deg")
        clean_angle: float | None = None
        if angle_val is not None:
            ang, c4 = _clamp(float(angle_val), -45.0, 45.0)
            clamped = clamped or c4
            clean_angle = round(ang, 3)

        item: dict[str, Any] = {
            "stroke_id": sid,
            "action": action,
            "clamped": clamped,
        }
        if clean_delta is not None:
            item["delta_em"] = clean_delta
        if clean_scale is not None:
            item["scale"] = clean_scale
        if clean_angle is not None:
            item["angle_delta_deg"] = clean_angle
        if "value" in hint:
            item["value"] = hint["value"]
        stroke_constraints.append(item)

    for act in verdict.get("topology_actions", []):
        action = str(act.get("action", ""))
        if action not in ALLOWED_TOPOLOGY_ACTIONS:
            dropped_hints.append({"action": action, "reason": "topology_action_not_in_whitelist"})
            continue
        topology_actions.append(dict(act))

    rasterize_weight_map(defect_bboxes, weight_map_path)

    verdict_id = str(verdict.get("verdict_id", "unknown"))
    round_num = max(1, int(verdict.get("task", {}).get("round", 1)))
    constraints_doc: dict[str, Any] = {
        "schema_version": "agent-constraints/1.0",
        "source_verdict_id": verdict_id,
        "from_verdict_id": verdict_id,
        "round": round_num,
        "glyph_id": str(verdict.get("task", {}).get("glyph_id", ir_doc.get("glyph_id", "unknown"))),
        "weight_map_path": str(weight_map_path),
        "hard_veto": list(verdict.get("hard_veto") or []),
        "global_hints": dict(global_hints or {}),
        "stroke_constraints": stroke_constraints,
        "topology_actions": topology_actions,
        "dropped_hints": dropped_hints,
    }
    validate_constraints(constraints_doc)
    needs_review = len(dropped_hints) > 0
    return constraints_doc, needs_review
