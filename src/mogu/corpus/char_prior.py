"""Character-prior conditional mask cleaning (non-stroke noise defense v2).

The geometric cleaners in :mod:`mogu.corpus.stage01` answer "does this blob look
like noise?".  This module adds the complementary, character-aware question:
"should this character have an extra detached mark at all?", using an *exogenous*
stroke-count anchor (L0 chassis / benchmark stroke count) and optional frozen
component-box priors (from a clean stage3 snapshot).  Polluted statistical
stroke-count means are recorded for diagnostics only and never used as hard bounds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# (up_tolerance, down_tolerance, strength) keyed by normalized script name.
SCRIPT_PRIOR_LIMITS: dict[str, tuple[int, int, str]] = {
    "kai": (1, 1, "strict"),
    "kaishu": (1, 1, "strict"),
    "clerical": (1, 1, "strict"),
    "lishu": (1, 1, "strict"),
    "seal": (1, 1, "strict"),
    "zhuanshu": (1, 1, "strict"),
    "weibei": (1, 1, "strict"),
    "running": (2, 0, "medium"),
    "xingshu": (2, 0, "medium"),
    "cursive": (2, 0, "weak"),
    "caoshu": (2, 0, "weak"),
}

DEFAULT_INFO: dict[str, Any] = {
    "char_prior_applied": False,
    "prior_stroke_count": None,
    "prior_script_strength": None,
    "prior_n_components": None,
    "prior_n_max": None,
    "prior_n_min": None,
    "prior_protected_dots": 0,
    "prior_removed_noise": 0,
    "prior_removed_area_ratio": 0.0,
    "prior_decision": "no_prior",
    "prior_protected_component_ids": [],
}


def load_char_prior_snapshot(path: str | Path | None) -> dict[str, dict[str, Any]]:
    """Load a frozen JSONL prior snapshot keyed by ``char`` (optionally ``char|script``).

    Each line may contain ``char``, ``script`` (or ``script_category``), ``stroke_count``,
    ``component_boxes`` (list of ``[x0, y0, x1, y1]`` in [0,1000] glyph coordinates) or
    stage3-style ``component_slots`` with ``box_mean``/``box_var``, and optional
    ``stat_stroke_prior`` (marked polluted when sourced from an uncleaned round).
    """
    out: dict[str, dict[str, Any]] = {}
    if not path:
        return out
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        ch = str(row.get("char") or "")
        if not ch:
            continue
        sc = str(row.get("script") or row.get("script_category") or "").strip().lower()
        normalized = _normalize_snapshot_row(row)
        out[ch] = normalized
        if sc:
            out[f"{ch}|{sc}"] = normalized
    return out


def _normalize_snapshot_row(row: dict[str, Any]) -> dict[str, Any]:
    boxes: list[list[float]] = []
    raw_boxes = row.get("component_boxes")
    if isinstance(raw_boxes, list):
        for b in raw_boxes:
            if isinstance(b, (list, tuple)) and len(b) == 4:
                try:
                    boxes.append([float(v) for v in b])
                except (TypeError, ValueError):
                    pass
    if not boxes:
        slots = row.get("component_slots") or row.get("component_slots_json")
        if isinstance(slots, str):
            try:
                slots = json.loads(slots)
            except json.JSONDecodeError:
                slots = []
        if isinstance(slots, list):
            for s in slots:
                if not isinstance(s, dict):
                    continue
                mean = s.get("box_mean")
                if not (isinstance(mean, list) and len(mean) == 4):
                    continue
                var = s.get("box_var") if isinstance(s.get("box_var"), list) else [0, 0, 0, 0]
                try:
                    pad = [max(0.0, 1.5 * math.sqrt(max(0.0, float(v or 0.0)))) for v in var[:4]]
                    boxes.append([
                        float(mean[0]) - pad[0],
                        float(mean[1]) - pad[1],
                        float(mean[2]) + pad[2],
                        float(mean[3]) + pad[3],
                    ])
                except (TypeError, ValueError):
                    continue
    stat_prior = row.get("stat_stroke_prior") or row.get("stroke_count_prior")
    if isinstance(stat_prior, str):
        try:
            stat_prior = json.loads(stat_prior)
        except json.JSONDecodeError:
            stat_prior = None
    stroke_count = row.get("stroke_count")
    return {
        "char": row.get("char"),
        "script": row.get("script") or row.get("script_category"),
        "stroke_count": int(stroke_count) if stroke_count is not None else None,
        "component_boxes": boxes,
        "stat_stroke_prior": stat_prior if isinstance(stat_prior, dict) else None,
        "stat_prior_polluted": bool(row.get("stat_prior_polluted", True)),
        "source": str(row.get("source") or "snapshot"),
    }


def build_char_prior(
    char: str,
    script: str | None,
    chassis_entry: dict[str, Any] | None = None,
    snapshot_entry: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Assemble an exogenous character prior (anchor stroke count + component boxes).

    Priority for the stroke-count anchor: chassis / benchmark count (exogenous) first,
    frozen snapshot count second.  A snapshot's statistical stroke-count distribution is
    retained only as ``polluted_stat_reference`` and never used as an upper/lower bound.
    """
    sc = str(script or "").strip().lower()
    up_tol, down_tol, strength = SCRIPT_PRIOR_LIMITS.get(sc, (1, 1, "medium"))
    chassis_sc = None
    if chassis_entry and chassis_entry.get("stroke_count") is not None:
        try:
            chassis_sc = int(chassis_entry["stroke_count"])
        except (TypeError, ValueError):
            chassis_sc = None
    snap_sc = None
    if snapshot_entry and snapshot_entry.get("stroke_count") is not None:
        try:
            snap_sc = int(snapshot_entry["stroke_count"])
        except (TypeError, ValueError):
            snap_sc = None
    anchor = chassis_sc if (chassis_sc is not None and chassis_sc > 0) else snap_sc
    if anchor is None or anchor <= 0:
        return None
    boxes = list((snapshot_entry or {}).get("component_boxes") or [])
    return {
        "char": char,
        "script": sc or "unknown",
        "stroke_count": int(anchor),
        "stroke_count_source": "chassis_anchor" if chassis_sc else "snapshot_anchor",
        "up_tolerance": int(up_tol),
        "down_tolerance": int(down_tol),
        "strength": strength,
        "n_max": int(anchor + up_tol),
        "n_min": max(1, int(anchor - down_tol)),
        "component_boxes": boxes,
        "polluted_stat_reference": (snapshot_entry or {}).get("stat_stroke_prior"),
        "stat_prior_polluted": bool((snapshot_entry or {}).get("stat_prior_polluted", True)),
        "chassis_ids_operator": (chassis_entry or {}).get("ids_operator") or "single",
        "stroke_order_priors": (chassis_entry or {}).get("stroke_order_priors") or [],
    }


def apply_char_prior_cleanup(mask: np.ndarray, char_prior: dict[str, Any] | None) -> tuple[np.ndarray, dict[str, Any]]:
    """Apply character-prior double-sided constraints to a cleaned binary mask.

    - Protection (anti-over-cleaning): detached marks that sit inside a prior component
      box (or inside the main glyph's padded bbox when no box prior exists) and are close
      to the main ink are protected as genuine dots.
    - Noise trimming (anti-under-cleaning): only when component count exceeds the
      exogenous upper budget ``N0 + up_tolerance``, remove the most suspicious
      unprotected isolated small components until the budget is met.  Weak-script
      (cursive) candidates are only removed when far from the main ink.
    """
    info = dict(DEFAULT_INFO)
    info["prior_protected_component_ids"] = []
    if not char_prior or not mask.any():
        return mask, info
    try:
        n0 = int(char_prior.get("stroke_count"))
    except (TypeError, ValueError):
        return mask, info
    if n0 <= 0:
        return mask, info
    up_tol = int(char_prior.get("up_tolerance", 1))
    down_tol = int(char_prior.get("down_tolerance", 1))
    strength = str(char_prior.get("strength") or "medium")
    n_max = int(char_prior.get("n_max") or (n0 + up_tol))
    n_min = max(1, int(char_prior.get("n_min") or (n0 - down_tol)))
    info.update({
        "char_prior_applied": True,
        "prior_stroke_count": n0,
        "prior_script_strength": strength,
        "prior_n_max": n_max,
        "prior_n_min": n_min,
        "prior_up_tolerance": up_tol,
        "prior_down_tolerance": down_tol,
        "prior_stroke_count_source": char_prior.get("stroke_count_source"),
    })
    u = mask.astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(u, 8)
    if n <= 1:
        info["prior_n_components"] = 0
        info["prior_decision"] = "empty_mask"
        return mask, info
    total_px = int(stats[1:, cv2.CC_STAT_AREA].sum())
    areas = stats[1:, cv2.CC_STAT_AREA].astype(float)
    n_comp = int(len(areas))
    info["prior_n_components"] = n_comp
    if n_comp <= 1:
        info["prior_decision"] = "within_budget" if n_comp <= n_max else "protected_over_budget_conflict"
        return mask, info
    main_idx = int(np.argmax(areas)) + 1
    h, w = mask.shape[:2]
    shorter = max(1, min(h, w))
    # Multi-radical core: main component plus any major radical (>= 12% of glyph ink)
    # so detached dots near a secondary radical (e.g. 林/明/川) are measured to the nearest radical core.
    core_lut = np.zeros(n, dtype=bool)
    core_ids: list[int] = []
    for cid in range(1, n):
        if cid == main_idx or float(stats[cid, cv2.CC_STAT_AREA]) / max(1.0, float(total_px)) >= 0.12:
            core_lut[cid] = True
            core_ids.append(cid)
    if len(core_ids) == 1:
        dist_to_core = cv2.distanceTransform((labels != main_idx).astype(np.uint8), cv2.DIST_L2, 3)
    else:
        dist_to_core = cv2.distanceTransform((~core_lut[labels]).astype(np.uint8), cv2.DIST_L2, 3)
    pad_scale = 0.10 if len(core_ids) == 1 else 0.05
    main_pad = pad_scale * shorter
    core_bboxes = [
        (
            int(stats[cid, cv2.CC_STAT_LEFT]) - main_pad,
            int(stats[cid, cv2.CC_STAT_TOP]) - main_pad,
            int(stats[cid, cv2.CC_STAT_LEFT]) + int(stats[cid, cv2.CC_STAT_WIDTH]) + main_pad,
            int(stats[cid, cv2.CC_STAT_TOP]) + int(stats[cid, cv2.CC_STAT_HEIGHT]) + main_pad,
        )
        for cid in core_ids
    ]
    boxes = char_prior.get("component_boxes") or []
    features: dict[int, dict[str, Any]] = {}
    protected_ids: list[int] = []
    for idx in range(1, n):
        if idx == main_idx:
            continue
        x, y, ww, hh, area = [int(v) for v in stats[idx]]
        cx = float(cents[idx][0])
        cy = float(cents[idx][1])
        cx_n = cx / max(1, w) * 1000.0
        cy_n = cy / max(1, h) * 1000.0
        area_ratio = float(area) / max(1.0, float(total_px))
        if core_lut[idx]:
            gap = 0.0
        else:
            sub_lbl = labels[y : y + hh, x : x + ww]
            sub_dist = dist_to_core[y : y + hh, x : x + ww]
            sub_hit = sub_lbl == idx
            gap = float(sub_dist[sub_hit].min()) if sub_hit.any() else 0.0
        gap_frac = gap / shorter
        if boxes:
            in_prior_box = False
            for b in boxes:
                if len(b) < 4:
                    continue
                try:
                    b0, b1, b2, b3 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
                except (TypeError, ValueError):
                    continue
                if not all(math.isfinite(v) for v in (b0, b1, b2, b3, cx_n, cy_n)):
                    continue
                pad = 40.0
                if b0 - pad <= cx_n <= b2 + pad and b1 - pad <= cy_n <= b3 + pad:
                    in_prior_box = True
                    break
            protected = in_prior_box and gap_frac <= (0.25 if strength == "strict" else 0.34)
        else:
            in_prior_box = any(b0 <= cx <= b2 and b1 <= cy <= b3 for b0, b1, b2, b3 in core_bboxes)
            gap_cap = (0.30 if strength == "strict" else 0.36) if len(core_ids) == 1 else (0.16 if strength == "strict" else 0.24)
            protected = bool(core_lut[idx] or (in_prior_box and gap_frac <= gap_cap))
        if protected:
            protected_ids.append(idx)
        suspicion = (
            (0.0 if in_prior_box else 2.0)
            + 1.5 * gap_frac
            + max(0.0, 0.12 - area_ratio) * 6.0
            - min(area_ratio, 0.12)
        )
        features[idx] = {
            "area_ratio": area_ratio,
            "gap_frac": gap_frac,
            "in_prior_box": bool(in_prior_box),
            "protected": protected,
            "suspicion": suspicion,
            "touches_border": x <= 0 or y <= 0 or x + ww >= w or y + hh >= h,
        }
    info["prior_protected_dots"] = len(protected_ids)
    info["prior_protected_component_ids"] = [int(i) for i in protected_ids]
    remove_ids: list[int] = []
    if n_comp > n_max:
        budget = n_comp - n_max
        candidates = []
        for idx, ft in features.items():
            if ft["protected"]:
                continue
            if ft["area_ratio"] > 0.15:
                continue
            # Cursive is weak: only remove clearly isolated outer specks.
            if strength == "weak" and ft["gap_frac"] < 0.12 and ft["in_prior_box"]:
                continue
            candidates.append(idx)
        candidates.sort(key=lambda i: features[i]["suspicion"], reverse=True)
        remove_ids = candidates[:budget]
    if remove_ids:
        lut = np.ones(n, dtype=bool)
        lut[0] = False
        for idx in remove_ids:
            lut[idx] = False
        cleaned = lut[labels]
        removed_px = sum(int(stats[idx, cv2.CC_STAT_AREA]) for idx in remove_ids)
        info.update({
            "prior_removed_noise": int(len(remove_ids)),
            "prior_removed_area_ratio": round(float(removed_px) / max(1, total_px), 5),
            "prior_decision": "removed_over_budget",
        })
        return cleaned, info
    if n_comp > n_max:
        info["prior_decision"] = "protected_over_budget_conflict"
    elif protected_ids:
        info["prior_decision"] = "kept_dot_protected"
    else:
        info["prior_decision"] = "within_budget"
    return mask, info


def stage1_prior_status(prior_decision: dict[str, Any] | None, actual_strokes: int) -> dict[str, Any]:
    """Annotate Stage-0 prior decision with Stage-1 stroke count for audit/triage."""
    out = dict(prior_decision or {})
    n0 = out.get("prior_stroke_count")
    strength = out.get("prior_script_strength")
    if n0 is None:
        out.setdefault("stage1_actual_strokes", int(actual_strokes))
        out.setdefault("stage1_under_stroke", False)
        return out
    try:
        n0i = int(n0)
        down = int(out.get("prior_down_tolerance") or (1 if strength == "strict" else 0))
        under = bool(strength == "strict" and actual_strokes < max(1, n0i - down))
    except (TypeError, ValueError):
        under = False
    out["stage1_actual_strokes"] = int(actual_strokes)
    out["stage1_under_stroke"] = under
    if under:
        out["prior_decision"] = "prior_under_stroke"
    return out