"""Translate Fit Critic parameter hints into validated agent_constraints.json and 512x512 weight map."""

from __future__ import annotations

import json
import math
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
    "widen_body": "widen_stroke",
    "widen": "widen_stroke",
    "narrow_body": "narrow_stroke",
    "thin": "narrow_stroke",
    "nudge": "shift_stroke",
    "shorten": "shorten_exit",
    "set_nib": "rotate_nib",
    "curve": "adjust_arch",
    "shift": "shift_stroke",
}

MAX_DELTA_EM = 250.0
SCALE_MIN = 0.5
SCALE_MAX = 2.0


def _clamp(val: float, lo: float, hi: float) -> tuple[float, bool]:
    if not math.isfinite(val):
        return lo, True
    if val < lo:
        return lo, True
    if val > hi:
        return hi, True
    return val, False

def normalize_nib_ar(val: float) -> tuple[float, bool]:
    """Normalize nib aspect ratio into yanshi's canonical minor/major [0.25, 1.0] range.

    Values > 1.0 (major/minor aspect ratio, e.g. 2.2) are inverted to 1.0 / val so flat nibs
    are never silently clipped to a circular 1.0 brush by yanshi.
    """
    if isinstance(val, bool):
        return 1.0, True
    v = float(val)
    if not math.isfinite(v) or v <= 0.0:
        return 1.0, True
    changed = False
    if v > 1.0:
        v = 1.0 / v
        changed = True
    clamped_v, was_clamped = _clamp(v, 0.25, 1.0)
    return round(clamped_v, 4), (changed or was_clamped)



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
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in bbox):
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
        if hint.get("nib_angle_deg") is not None:
            na, c5 = _clamp(float(hint["nib_angle_deg"]), -180.0, 180.0)
            clamped = clamped or c5
            item["nib_angle_deg"] = round(na, 3)
            item["clamped"] = clamped
        if hint.get("nib_ar") is not None:
            nar, c6 = normalize_nib_ar(float(hint["nib_ar"]))
            clamped = clamped or c6
            item["nib_ar"] = nar
            item["clamped"] = clamped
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


# Canonical stroke actions accepted by yanshi@next callig_fit_refine.rs
YANSHI_SUPPORTED_STROKE_ACTIONS: frozenset[str] = frozenset({
    "extend_entry",
    "shorten_entry",
    "extend_exit",
    "shorten_exit",
    "shift_stroke",
    "shift_anchor",
    "widen_stroke",
    "narrow_stroke",
    "narrow",
    "set_entry_style",
    "set_exit_style",
    "set_corner_style",
    "set_edge_mode",
    "sharpen_corner",
    "adjust_corner",
    "adjust_arch",
    "rotate_nib",
    "adjust_nib",
    "fix_stroke",
    "extend",
    "shorten",
    "shift",
    "widen",
    "curve",
    "set_nib",
})

_MOGU_TO_YANSHI_ACTION: dict[str, str] = {
    "widen": "widen_stroke",
    "widen_body": "widen_stroke",
    "narrow": "narrow_stroke",
    "narrow_body": "narrow_stroke",
    "thin": "narrow_stroke",
    "shorten": "shorten_exit",
    "shift": "shift_stroke",
    "shift_anchor": "shift_stroke",
    "curve": "adjust_arch",
    "set_nib": "rotate_nib",
}


def translate_constraints_for_yanshi(
    constraints_doc: dict[str, Any],
    *,
    ir_doc: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Convert canonical mogu agent_constraints.json into strict yanshi-fit AgentConstraints serde layout.

    Returns `(yanshi_payload, dropped_constraints)` where `yanshi_payload` strictly matches
    `yanshi` `callig_fit_ir.rs` structs (`AgentConstraints`, `StrokeHint`, `GlobalHint`, `TopologyAction`):
      - `widen` / `thin`: uses `ratio` (default 1.2 / 0.8), NOT `scale`
      - `set_nib`: uses `nib_angle_deg` / `nib_ar` (resolved from `ir_doc` + `angle_delta_deg` when available)
      - `set_corner_style`: ensures `value` is populated (default `"sharp"`)
      - `shorten`: normalizes `delta_em` sign convention so yanshi's `-1 * delta_em` always shortens
      - `global_hints`: emits `GlobalHint { action, delta_em }` objects; unsupported keys go to `dropped_constraints`
      - `topology_actions`: flattens `other_stroke_id` / `at_s` (including `split_ratio -> at_s`)
    """
    dropped: list[dict[str, Any]] = []
    stroke_by_id: dict[int, dict[str, Any]] = {}
    if isinstance(ir_doc, dict):
        for i, st in enumerate(ir_doc.get("strokes") or []):
            sid = int(st.get("stroke_index", st.get("stroke_id", i)))
            stroke_by_id[sid] = st

    stroke_hints: list[dict[str, Any]] = []
    for item in constraints_doc.get("stroke_constraints") or []:
        raw_act = str(item.get("action", ""))
        y_act = _MOGU_TO_YANSHI_ACTION.get(raw_act, raw_act)
        sid = int(item.get("stroke_id", 0))
        hint: dict[str, Any] = {
            "stroke_id": sid,
            "action": y_act,
        }

        if y_act not in YANSHI_SUPPORTED_STROKE_ACTIONS:
            dropped.append({"kind": "stroke_hint", "stroke_id": sid, "action": raw_act, "reason": "unsupported_yanshi_action"})
            continue

        if y_act in ("widen_stroke", "narrow_stroke", "narrow"):
            scale_v = item.get("scale", item.get("ratio"))
            if scale_v is not None:
                hint["ratio"] = round(float(scale_v), 4)
            else:
                hint["ratio"] = 1.2 if y_act == "widen_stroke" else 0.8
        elif y_act in ("rotate_nib", "adjust_nib"):
            base_ang = stroke_by_id.get(sid, {}).get("nib_angle_deg")
            if base_ang is None and isinstance(ir_doc, dict):
                mat = ir_doc.get("material") or {}
                base_ang = mat.get("fitted_nib_angle_deg")
            if item.get("nib_angle_deg") is not None:
                hint["nib_angle_deg"] = round(float(item["nib_angle_deg"]), 3)
            elif item.get("angle_delta_deg") is not None:
                delta_ang = float(item["angle_delta_deg"])
                if base_ang is not None:
                    hint["nib_angle_deg"] = round(float(base_ang) + delta_ang, 3)
                    hint["angle_delta_deg"] = round(delta_ang, 3)
                else:
                    dropped.append({
                        "kind": "stroke_hint",
                        "stroke_id": sid,
                        "action": raw_act,
                        "angle_delta_deg": delta_ang,
                        "reason": "missing_base_nib_angle",
                    })
                    if item.get("nib_ar") is None and item.get("scale") is None:
                        continue
            if item.get("nib_ar") is not None:
                hint["nib_ar"], _ = normalize_nib_ar(float(item["nib_ar"]))
            elif item.get("scale") is not None:
                hint["nib_ar"], _ = normalize_nib_ar(float(item["scale"]))
            if "nib_angle_deg" not in hint and "nib_ar" not in hint:
                dropped.append({"kind": "stroke_hint", "stroke_id": sid, "action": raw_act, "reason": "missing_nib_params"})
                continue
        elif y_act in ("set_corner_style", "sharpen_corner", "adjust_corner"):
            val = item.get("value")
            hint["value"] = str(val) if val is not None and str(val).strip() else "sharp"
        elif y_act in ("shorten_entry", "shorten_exit", "extend_entry", "extend_exit"):
            if "delta_em" in item and isinstance(item["delta_em"], list) and len(item["delta_em"]) == 2:
                dx = float(item["delta_em"][0])
                dy = float(item["delta_em"][1])
                hint["delta_em"] = [round(0.0 if dx == 0.0 else dx, 3), round(0.0 if dy == 0.0 else dy, 3)]
            elif "value" in item and item["value"] is not None:
                v = item["value"]
                hint["value"] = ("true" if v else "false") if isinstance(v, bool) else str(v)
        else:
            if "delta_em" in item and isinstance(item["delta_em"], list) and len(item["delta_em"]) == 2:
                hint["delta_em"] = [round(float(item["delta_em"][0]), 3), round(float(item["delta_em"][1]), 3)]
            if "scale" in item and item["scale"] is not None:
                hint["ratio"] = round(float(item["scale"]), 4)
            if "value" in item and item["value"] is not None:
                v = item["value"]
                hint["value"] = ("true" if v else "false") if isinstance(v, bool) else str(v)

        stroke_hints.append(hint)

    topology_actions: list[dict[str, Any]] = []
    for raw_topo in constraints_doc.get("topology_actions") or []:
        if not isinstance(raw_topo, dict):
            continue
        act_name = str(raw_topo.get("action", "")).strip()
        if not act_name:
            dropped.append({"kind": "topology_action", "raw": raw_topo, "reason": "missing_action"})
            continue
        params = raw_topo.get("params") if isinstance(raw_topo.get("params"), dict) else {}
        t_out: dict[str, Any] = {"action": act_name}
        if "stroke_id" in raw_topo and raw_topo["stroke_id"] is not None:
            t_out["stroke_id"] = int(raw_topo["stroke_id"])
        other_sid = raw_topo.get("other_stroke_id", params.get("other_stroke_id", params.get("target_stroke_id")))
        if other_sid is not None:
            t_out["other_stroke_id"] = int(other_sid)
        at_s = raw_topo.get("at_s", params.get("at_s", params.get("split_ratio")))
        if at_s is not None:
            t_out["at_s"] = round(float(at_s), 4)
        comp_slot = raw_topo.get("component_slot", raw_topo.get("target_slot", params.get("component_slot", params.get("target_slot"))))
        if comp_slot is not None:
            try:
                t_out["component_slot"] = int(comp_slot)
            except (TypeError, ValueError):
                dropped.append({"kind": "topology_action_fields", "action": act_name, "fields": {"component_slot": comp_slot}, "reason": "non_integer_component_slot"})
        kind_val = raw_topo.get("kind", params.get("kind"))
        if kind_val is not None:
            t_out["kind"] = str(kind_val)
        approx_poly = raw_topo.get("approx_polyline_em", params.get("approx_polyline_em"))
        if isinstance(approx_poly, list) and approx_poly:
            t_out["approx_polyline_em"] = [[round(float(pt[0]), 3), round(float(pt[1]), 3)] for pt in approx_poly if isinstance(pt, (list, tuple)) and len(pt) >= 2]
        order_val = raw_topo.get("order", params.get("order"))
        if isinstance(order_val, list) and order_val:
            t_out["order"] = [int(x) for x in order_val]
        extra_unsupported = {
            k: v
            for k, v in {**raw_topo, **params}.items()
            if k not in (
                "action", "stroke_id", "other_stroke_id", "target_stroke_id", "at_s", "split_ratio",
                "component_slot", "target_slot", "kind", "approx_polyline_em", "order", "params",
            )
        }
        if extra_unsupported:
            dropped.append({"kind": "topology_action_fields", "action": act_name, "fields": extra_unsupported, "reason": "unsupported_by_yanshi"})
        topology_actions.append(t_out)

    def _global_action(raw_action: Any) -> str:
        act = str(raw_action)
        return {
            "shift": "shift_all",
            "translate": "translate_all",
            "widen": "widen_all",
            "narrow": "narrow_all",
        }.get(act, act)

    raw_global = constraints_doc.get("global_hints")
    global_hints_arr: list[dict[str, Any]] = []
    if isinstance(raw_global, dict):
        for k, v in raw_global.items():
            if k in ("shift", "delta_em", "global_shift") and isinstance(v, (list, tuple)) and len(v) == 2:
                global_hints_arr.append({"action": "shift_all", "delta_em": [round(float(v[0]), 3), round(float(v[1]), 3)]})
            elif isinstance(v, dict) and "action" in v:
                gh: dict[str, Any] = {"action": _global_action(v["action"])}
                if "delta_em" in v and isinstance(v["delta_em"], (list, tuple)) and len(v["delta_em"]) == 2:
                    gh["delta_em"] = [round(float(v["delta_em"][0]), 3), round(float(v["delta_em"][1]), 3)]
                global_hints_arr.append(gh)
            else:
                dropped.append({"kind": "global_hint", "key": str(k), "value": v, "reason": "unsupported_global_hint_schema"})
    elif isinstance(raw_global, list):
        for g_item in raw_global:
            if isinstance(g_item, dict) and g_item.get("action"):
                gh = {"action": _global_action(g_item["action"])}
                if "delta_em" in g_item and isinstance(g_item["delta_em"], (list, tuple)) and len(g_item["delta_em"]) == 2:
                    gh["delta_em"] = [round(float(g_item["delta_em"][0]), 3), round(float(g_item["delta_em"][1]), 3)]
                global_hints_arr.append(gh)
            else:
                dropped.append({"kind": "global_hint", "raw": g_item, "reason": "missing_required_action"})

    payload: dict[str, Any] = {
        "schema_version": str(constraints_doc.get("schema_version", "agent-constraints/1.0")),
        "glyph_id": str(constraints_doc.get("glyph_id", "")),
        "round": int(constraints_doc.get("round", 1)),
        "weight_map": constraints_doc.get("weight_map_path") or constraints_doc.get("weight_map"),
        "hard_veto": list(constraints_doc.get("hard_veto") or []),
        "stroke_hints": stroke_hints,
        "topology_actions": topology_actions,
        "global_hints": global_hints_arr,
    }
    verdict_id = constraints_doc.get("from_verdict_id") or constraints_doc.get("source_verdict_id")
    if verdict_id:
        payload["from_verdict_id"] = str(verdict_id)
    return payload, dropped


def to_yanshi_agent_constraints(
    constraints_doc: dict[str, Any],
    *,
    ir_doc: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert canonical mogu agent_constraints.json into yanshi-fit AgentConstraints serde layout."""
    payload, _dropped = translate_constraints_for_yanshi(constraints_doc, ir_doc=ir_doc)
    return payload
