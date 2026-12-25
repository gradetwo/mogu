"""L1 5-category full-charset skeleton builder (observed + mixed + assembled) & degeneracy auditor."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import is_allowed_in_category_skeleton, provenance_weight
from mogu.ir import fast_json
from mogu.ir.canonical import atomic_write_json, canonical_script, sha256_json
from mogu.ir.geometry_quality import ir_geometry_metrics, is_low_geometry
from mogu.stats.alignment import (
    compute_pca_modes,
    match_strokes_hungarian,
    resample_centerline,
    stroke_geometry_tokens,
)
from mogu.stats.robust import robust_summary
from mogu.stats.advanced import (
    aggregate_advanced_features,
    extract_glyph_advanced_features,
    flatten_advanced_features,
    observation_policy_for_ir,
    ADVANCED_FEATURE_KEYS,
)
from mogu.stats.hierarchical import estimate_variance_components, shrink_covariance
from mogu.stats.component_templates import (
    adapt_component_cross_slot,
    extract_component_templates,
    load_chassis_map,
    map_template_to_box,
    normalize_ir_for_components,
    select_component_template,
)
from mogu.store.repository import Repository

# Canonical slot bounding boxes in 1000x1000 em square for each IDS operator
OP_SLOT_LAYOUTS: dict[str, list[list[float]]] = {
    "single": [[120.0, 110.0, 880.0, 890.0]],
    "⿰": [[95.0, 110.0, 465.0, 890.0], [495.0, 110.0, 905.0, 890.0]],
    "⿱": [[120.0, 95.0, 880.0, 465.0], [120.0, 495.0, 880.0, 905.0]],
    "⿲": [[80.0, 115.0, 340.0, 885.0], [365.0, 115.0, 635.0, 885.0], [660.0, 115.0, 920.0, 885.0]],
    "⿳": [[120.0, 85.0, 880.0, 340.0], [120.0, 365.0, 880.0, 635.0], [120.0, 660.0, 880.0, 915.0]],
    "⿴": [[100.0, 100.0, 900.0, 900.0], [260.0, 260.0, 740.0, 740.0]],
    "⿵": [[100.0, 100.0, 900.0, 900.0], [250.0, 290.0, 750.0, 860.0]],
    "⿶": [[100.0, 100.0, 900.0, 900.0], [250.0, 140.0, 750.0, 720.0]],
    "⿷": [[100.0, 100.0, 900.0, 900.0], [290.0, 240.0, 860.0, 760.0]],
    "⿸": [[100.0, 100.0, 900.0, 900.0], [310.0, 310.0, 870.0, 870.0]],
    "⿹": [[100.0, 100.0, 900.0, 900.0], [130.0, 310.0, 690.0, 870.0]],
    "⿺": [[100.0, 100.0, 900.0, 900.0], [320.0, 140.0, 870.0, 700.0]],
    "⿻": [[120.0, 120.0, 880.0, 880.0], [180.0, 180.0, 820.0, 820.0]],
}

_STROKE_FIELDS = ("chord_angle_deg", "arc_chord_ratio", "thick_thin_ratio", "width_mean_em")
_ADV_WIDTH_KEYS = {
    "hierarchy_stroke_contrast_vh_log", "hierarchy_primary_dominance",
    "tip_entry_slope", "tip_exit_decay", "tip_corner_overshoot", "tip_max_turn_deg",
    "ns_bw_centroid_dx", "ns_bw_centroid_dy",
} | {f"kin_curv_legendre_{i}" for i in range(5)} | {f"kin_logw_legendre_{i}" for i in range(5)} | {f"kin_asym_legendre_{i}" for i in range(5)}

SCRIPT_ZHONGGONG_PRIOR = {
    "kai": 0.36,
    "running": 0.38,
    "clerical": 0.42,
    "seal": 0.34,
    "cursive": 0.35,
}


def _default_stroke_centerline(kind: str, box: list[float], idx: int, total: int) -> list[list[float]]:
    x0, y0, x1, y1 = box
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    frac = (idx + 1) / (total + 1)
    if kind in ("heng", "ti"):
        y = y0 + bh * frac
        dy = -0.06 * bh if kind == "heng" else -0.18 * bh
        return [[round(x0 + 0.08 * bw, 2), round(y - dy * 0.5, 2)], [round(x1 - 0.08 * bw, 2), round(y + dy * 0.5, 2)]]
    if kind == "shu":
        x = x0 + bw * frac
        return [[round(x, 2), round(y0 + 0.08 * bh, 2)], [round(x, 2), round(y1 - 0.08 * bh, 2)]]
    if kind == "pie":
        return [[round(x0 + 0.65 * bw, 2), round(y0 + 0.15 * bh, 2)], [round(x0 + 0.18 * bw, 2), round(y1 - 0.12 * bh, 2)]]
    if kind == "na":
        return [[round(x0 + 0.35 * bw, 2), round(y0 + 0.18 * bh, 2)], [round(x1 - 0.12 * bw, 2), round(y1 - 0.12 * bh, 2)]]
    return [[round(x0 + 0.42 * bw, 2), round(y0 + 0.25 * bh * (1 + frac), 2)], [round(x0 + 0.58 * bw, 2), round(y0 + 0.38 * bh * (1 + frac), 2)]]


def _load_l0_chassis(cfg: MoguConfig) -> list[dict[str, Any]]:
    chassis_path = cfg.paths.layer0_dir / "chassis_10k.jsonl"
    if not chassis_path.exists():
        raise FileNotFoundError(f"L0 chassis not found at {chassis_path}; run migrate_l0_chassis first.")
    rows: list[dict[str, Any]] = []
    with chassis_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _stroke_bbox(stroke: dict[str, Any]) -> list[float] | None:
    pts = stroke.get("centerline_em") or []
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _median_bbox(items: list[dict[str, Any]]) -> list[float] | None:
    boxes = [x["bbox_em"] for x in items if x.get("bbox_em")]
    if not boxes:
        return None
    arr = np.asarray(boxes, dtype=np.float64)
    med = np.median(arr, axis=0)
    return [round(float(v), 2) for v in med]



_CAT_WORKER_CHASSIS: dict[str, Any] = {}
_CAT_WORKER_PROV_WEIGHTS: dict[str, float] = {}


def _category_worker_init(
    chassis_map: dict[str, Any],
    prov_weights: dict[str, float],
) -> None:
    global _CAT_WORKER_CHASSIS, _CAT_WORKER_PROV_WEIGHTS
    _CAT_WORKER_CHASSIS = chassis_map
    _CAT_WORKER_PROV_WEIGHTS = prov_weights


def _category_extract_one(
    glyph_id: str,
    ir_path: str,
    prov_grade: str,
    ir: dict[str, Any],
    chassis_map: dict[str, Any],
    prov_weights: dict[str, float],
) -> tuple[Any, ...]:
    w = provenance_weight(prov_grade, prov_weights)
    char = str(ir.get("char") or "")
    chassis_entry = chassis_map.get(char)
    ir = normalize_ir_for_components(ir, chassis_entry)
    ir["_weight"] = w
    prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
    src = ir.get("source") if isinstance(ir.get("source"), dict) else {}
    group_key = (
        f"{src.get('master_id') or prov.get('master_id', '')}:"
        f"{src.get('work_id') or prov.get('work_id', '')}"
    )
    policy = observation_policy_for_ir(ir)
    geom_scale = max(1.0, float(policy.get("geometry_scale", 1.0)))
    width_scale = max(1.0, float(policy.get("width_scale", 1.0)))
    adv_doc = extract_glyph_advanced_features(ir)

    # Compact per-stroke geometry tokens + component bboxes
    stroke_tok_rows: list[tuple[str, tuple[float | None, ...]]] = []
    comp_pts: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    for st in ir["strokes"]:
        kind = st["kind"]
        tok = stroke_geometry_tokens(st)
        vals_t = tuple(
            float(tok[fn]) if (fn in tok and tok[fn] is not None) else None
            for fn in _STROKE_FIELDS
        )
        stroke_tok_rows.append((kind, vals_t))
        cid = st.get("component_radical") or st.get("component_id")
        cslot = str(st.get("component_slot_name") or st.get("component_slot", "single"))
        if cid:
            comp_pts[(str(cid), cslot)].extend(st.get("centerline_em") or [])
    comp_boxes: list[tuple[str, str, tuple[float, float, float, float]]] = []
    for (cid, cslot), pts in comp_pts.items():
        if not pts:
            continue
        xs = [float(pt[0]) for pt in pts]
        ys = [float(pt[1]) for pt in pts]
        comp_boxes.append((cid, cslot, (min(xs), min(ys), max(xs), max(ys))))

    conf_g = float(ir.get("quality", {}).get("confidence", 0.75))
    templates = list(extract_component_templates(ir, chassis_entry, weight=w, confidence=conf_g))
    return (
        glyph_id, ir_path, str(ir["char"]), float(w), group_key,
        geom_scale, width_scale, adv_doc, stroke_tok_rows, comp_boxes, templates,
    )


def _category_process_chunk(chunk: list[tuple[str, str, str]]) -> list[tuple[Any, ...]]:
    cmap = _CAT_WORKER_CHASSIS
    pw = _CAT_WORKER_PROV_WEIGHTS
    out: list[tuple[Any, ...]] = []
    for glyph_id, ir_path, prov_grade in chunk:
        ir = fast_json.loads_file(ir_path)
        out.append(_category_extract_one(glyph_id, ir_path, prov_grade, ir, cmap, pw))
    return out



_CAT_P2_STATE: dict[str, Any] = {}


def _category_pass2_worker_init(
    cat: str,
    version: str,
    chassis_map: dict[str, Any],
    learned_comp_box: dict[tuple[str, str], list[float]],
    learned_comp_any_box: dict[str, list[float]],
    template_bank: dict[str, list[dict[str, Any]]],
    stroke_stats: dict[str, Any],
) -> None:
    global _CAT_P2_STATE
    _CAT_P2_STATE = {
        "cat": cat,
        "version": version,
        "chassis_map": chassis_map,
        "learned_comp_box": learned_comp_box,
        "learned_comp_any_box": learned_comp_any_box,
        "template_bank": template_bank,
        "stroke_stats": stroke_stats,
    }


def _category_build_char_record(
    row: dict[str, Any],
    obs_locators: list[tuple[str, str, float]],
    *,
    cat: str,
    version: str,
    chassis_map: dict[str, Any],
    learned_comp_box: dict[tuple[str, str], list[float]],
    learned_comp_any_box: dict[str, list[float]],
    template_bank: dict[str, list[dict[str, Any]]],
    stroke_stats: dict[str, Any],
    load_ir_fn: Any,
) -> tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]:
    ch = row["char"]
    op = row.get("structure_op") or row.get("ids_operator") or "single"
    comps = row.get("components") or [{"slot": "single", "radical": ch}]
    priors = list(row.get("stroke_order_priors") or ["heng"] * max(1, int(row.get("stroke_count", 1))))
    obs_irs: list[dict[str, Any]] = []
    chassis_entry = chassis_map.get(ch)
    strict_count = cat in ("kai", "clerical", "seal")
    expected_count = 0
    try:
        expected_count = int(row.get("stroke_count") or 0)
    except (TypeError, ValueError):
        expected_count = 0
    for _gid, _ir_path, _w in obs_locators:
        ir0 = normalize_ir_for_components(load_ir_fn(_ir_path), chassis_entry)
        gm0 = ir_geometry_metrics(ir0)
        if gm0:
            try:
                score0 = float(gm0.get("geometry_score"))
            except (TypeError, ValueError):
                score0 = None
            if is_low_geometry(ir0) or (score0 is not None and score0 < 0.58):
                continue
        prov0 = ir0.get("provenance") if isinstance(ir0.get("provenance"), dict) else {}
        conf0 = float(ir0.get("quality", {}).get("confidence", 0.75))
        obs_irs.append({
            "char": ch,
            "provenance": {"master_id": prov0.get("master_id", "")},
            "quality": {"confidence": conf0, "metrics": dict(gm0) if gm0 else {}},
            "_weight": float(_w),
            "strokes": [
                {
                    "kind": st.get("kind"),
                    "centerline_em": st.get("centerline_em") or [],
                    "widths_em": st.get("widths_em") or [],
                    "component_slot": st.get("component_slot", 0),
                }
                for st in (ir0.get("strokes") or [])
            ],
        })
    if strict_count and expected_count > 0:
        # For kai/clerical/seal the chassis stroke count is a hard topological prior;
        # an observation whose skeleton count disagrees (extra fleck/chain or merged
        # stroke) must not become the L1 reference or a mixed single-source skeleton.
        obs_irs = [ir for ir in obs_irs if len(ir.get("strokes") or []) == expected_count]
    n_obs = len(obs_irs)
    n_masters = len({ir["provenance"]["master_id"] for ir in obs_irs})

    slot_boxes = OP_SLOT_LAYOUTS.get(op, OP_SLOT_LAYOUTS["single"])
    comp_boxes = [slot_boxes[min(i, len(slot_boxes) - 1)] for i in range(len(comps))]

    _template_hits: list[dict[str, Any]] = []
    npz_entry: tuple[str, np.ndarray, float, float] | None = None
    if n_obs >= 2:
        source = "observed"
        backoff_levels = [0] * len(comps)

        def _ref_rank(ir: dict[str, Any]) -> tuple[Any, ...]:
            gm = ((ir.get("quality") or {}).get("metrics") or {}) if isinstance(ir.get("quality"), dict) else {}
            try:
                gscore = float(gm.get("geometry_score")) if gm.get("geometry_score") is not None else 0.5
            except (TypeError, ValueError):
                gscore = 0.5
            geom_ok = 0 if str(gm.get("geometry_level") or "").lower() == "low" else 1
            count_match = 1 if (expected_count > 0 and len(ir.get("strokes") or []) == expected_count) else 0
            count_delta = abs(len(ir.get("strokes") or []) - expected_count) if expected_count > 0 else 0
            conf = float((ir.get("quality") or {}).get("confidence", 0.75))
            weight = float(ir.get("_weight", 1.0))
            if strict_count:
                return (count_match, geom_ok, round(gscore, 4), round(conf, 4), weight, -count_delta)
            # Running/cursive ligatures legitimately change stroke counts; geometry
            # confidence is the primary reference-quality signal there.
            return (geom_ok, round(gscore, 4), count_match, round(conf, 4), weight, -count_delta)

        ref_ir = max(obs_irs, key=_ref_rank)
        others = [ir for ir in obs_irs if ir is not ref_ir]
        ref_strokes = ref_ir["strokes"]
        ref_resampled = [
            resample_centerline(st["centerline_em"], st["widths_em"], k=16) for st in ref_strokes
        ]
        ref_curves = [c for c, _ in ref_resampled]
        ref_kinds = [st["kind"] for st in ref_strokes]

        aligned_curves: list[list[np.ndarray]] = [[c] for c, _ in ref_resampled]
        aligned_widths: list[list[float]] = [[float(np.mean(w))] for _, w in ref_resampled]
        aligned_weights: list[list[float]] = [
            [float(ref_ir.get("_weight", 1.0))] for _ in ref_strokes
        ]
        for ir in others:
            cand_strokes = ir["strokes"]
            if not cand_strokes:
                continue
            ir_w = max(0.05, float(ir.get("_weight", 1.0)))
            cand_resampled = [
                resample_centerline(st["centerline_em"], st["widths_em"], k=16) for st in cand_strokes
            ]
            cand_curves = [c for c, _ in cand_resampled]
            cand_kinds = [st["kind"] for st in cand_strokes]
            matches = match_strokes_hungarian(
                ref_curves,
                cand_curves,
                ref_kinds=ref_kinds,
                cand_kinds=cand_kinds,
            )
            for r_idx, c_idx, _cost in matches:
                aligned_curves[r_idx].append(cand_curves[c_idx])
                aligned_widths[r_idx].append(float(np.mean(cand_resampled[c_idx][1])))
                aligned_weights[r_idx].append(ir_w)

        out_strokes = []
        char_mean_stack = []
        char_widths = []
        char_stds = []
        for s_idx, ref_st in enumerate(ref_strokes):
            curves = aligned_curves[s_idx]
            widths = aligned_widths[s_idx]
            swts = np.asarray(aligned_weights[s_idx], dtype=np.float64)
            swts_norm = swts / max(1e-9, float(np.sum(swts)))
            pca = compute_pca_modes(curves, max_modes=4, weights=swts)
            w_mean = round(float(np.dot(np.asarray(widths, dtype=np.float64), swts_norm)), 2) if widths else 24.0
            weighted_cl = np.tensordot(swts_norm, np.stack(curves, axis=0), axes=(0, 0)) if curves else None
            cl_mean_out = (
                [[round(float(x), 2), round(float(y), 2)] for x, y in weighted_cl]
                if weighted_cl is not None
                else pca["mean"]
            )
            out_strokes.append({
                "index": s_idx + 1,
                "kind": ref_st["kind"],
                "slot": ref_st.get("component_slot", 0),
                "n": len(curves),
                "n_eff": round(float((np.sum(swts) ** 2) / max(1e-9, float(np.sum(swts ** 2)))), 3),
                "centerline_mean_em": cl_mean_out,
                "centerline_std_em": pca["std"],
                "width_mean_em": w_mean,
                "pca_modes": [
                    {
                        "mode": m["mode"],
                        "var": m["var"],
                        "basis": [round(float(v), 5) for v in m.get("basis", [])],
                    }
                    for m in pca["pca_modes"]
                ],
            })
            if cl_mean_out:
                char_mean_stack.append(np.asarray(cl_mean_out, dtype=np.float32))
                char_widths.append(w_mean)
                char_stds.append(float(pca["std"]))
        obs_wts = np.asarray([max(0.05, float(ir.get("_weight", 1.0))) for ir in obs_irs], dtype=np.float64)
        obs_confs = np.asarray([float(ir.get("quality", {}).get("confidence", 0.75)) for ir in obs_irs], dtype=np.float64)
        mean_conf = float(np.dot(obs_confs, obs_wts) / max(1e-9, float(np.sum(obs_wts))))
        confidence = round(min(0.98, 0.65 + 0.25 * (1.0 - math.exp(-n_obs / 4.0)) + 0.08 * mean_conf), 4)
        if char_mean_stack:
            npz_entry = (
                ch,
                np.mean(np.stack(char_mean_stack, axis=0), axis=0),
                float(np.mean(char_widths)),
                float(np.mean(char_stds)),
            )
    elif n_obs == 1:
        source = "mixed"
        backoff_levels = [1] * len(comps)
        ir0 = obs_irs[0]
        out_strokes = []
        for s_idx, st in enumerate(ir0["strokes"]):
            c_k, w_k = resample_centerline(st["centerline_em"], st["widths_em"], k=16)
            out_strokes.append({
                "index": s_idx + 1,
                "kind": st["kind"],
                "slot": st.get("component_slot", 0),
                "n": 1,
                "centerline_mean_em": c_k.round(2).tolist(),
                "centerline_std_em": 0.0,
                "width_mean_em": round(float(np.mean(w_k)), 2),
                "pca_modes": [],
            })
        c0 = float(ir0.get("quality", {}).get("confidence", 0.70))
        confidence = round(min(0.85, 0.55 + 0.25 * c0), 4)
    else:
        source = "assembled"
        backoff_levels = []
        comp_hits = 0
        assembled_boxes: list[list[float]] = []
        for idx_c, c_obj in enumerate(comps):
            rad = str(c_obj["radical"])
            sl = str(c_obj["slot"])
            fallback_box = comp_boxes[idx_c]
            if (rad, sl) in learned_comp_box:
                backoff_levels.append(0)
                comp_hits += 1
                assembled_boxes.append(learned_comp_box[(rad, sl)])
            elif rad in learned_comp_any_box:
                backoff_levels.append(2)
                comp_hits += 1
                lb = learned_comp_any_box[rad]
                assembled_boxes.append(
                    [
                        round(0.5 * lb[0] + 0.5 * fallback_box[0], 2),
                        round(0.5 * lb[1] + 0.5 * fallback_box[1], 2),
                        round(0.5 * lb[2] + 0.5 * fallback_box[2], 2),
                        round(0.5 * lb[3] + 0.5 * fallback_box[3], 2),
                    ]
                )
            else:
                backoff_levels.append(3)
                assembled_boxes.append(fallback_box)
        comp_boxes = [
            [max(0.0, min(1000.0, float(v))) for v in b] for b in assembled_boxes
        ]

        out_strokes = []
        total_st = max(1, len(priors))
        template_hits: list[dict[str, Any]] = []
        covered_components = 0
        prior_cursor = 0
        uncovered_left = sum(
            1 for c_obj in comps
            if select_component_template(
                template_bank.get(str(c_obj["radical"]), []),
                slot_name=str(c_obj["slot"]), op=op,
            ) is None
        )
        for idx_c, c_obj in enumerate(comps):
            rad = str(c_obj["radical"])
            sl = str(c_obj["slot"])
            tpl = select_component_template(
                template_bank.get(rad, []), slot_name=sl, op=op
            )
            if tpl is not None:
                eff_tpl = tpl
                if str(tpl.get("component_slot_name") or "single").lower() != sl.lower():
                    eff_tpl = adapt_component_cross_slot(tpl, target_slot_name=sl)
                mapped = map_template_to_box(eff_tpl, comp_boxes[idx_c], idx_c)
                if mapped:
                    out_strokes.extend(mapped)
                    covered_components += 1
                    template_hits.append({
                        "radical": rad,
                        "slot": sl,
                        "source_char": tpl.get("char"),
                        "stroke_count": len(mapped),
                    })
                    continue
            if uncovered_left > 0:
                take_n = max(1, int(round((total_st - prior_cursor) / uncovered_left)))
            else:
                take_n = 1
            take_n = min(take_n, max(1, total_st - prior_cursor))
            for j in range(take_n):
                kind = str(priors[(prior_cursor + j) % len(priors)]) if priors else "heng"
                st_stat = stroke_stats.get(kind, {})
                w_mean = float(st_stat.get("width_mean_em", {}).get("median", 24.0)) if st_stat else 24.0
                cl = _default_stroke_centerline(kind, comp_boxes[idx_c], j, take_n)
                out_strokes.append({
                    "index": len(out_strokes) + 1,
                    "kind": kind,
                    "slot": idx_c,
                    "n": int(st_stat.get("n", 0)),
                    "centerline_mean_em": cl,
                    "centerline_std_em": 8.0,
                    "width_mean_em": round(w_mean, 2),
                    "pca_modes": [],
                })
            prior_cursor += take_n
            uncovered_left -= 1
        for si_out, st_out in enumerate(out_strokes):
            st_out["index"] = si_out + 1

        mean_backoff = float(np.mean(backoff_levels)) if backoff_levels else 3.0
        hit_ratio = covered_components / max(1, len(comps))
        template_bonus = 0.12 * hit_ratio if covered_components > 0 else 0.0
        complexity_pen = min(0.12, 0.005 * max(0, len(out_strokes) - 4))
        op_bonus = 0.03 if op != "single" else 0.0
        confidence = round(
            max(
                0.18,
                min(
                    0.68,
                    0.50
                    - 0.08 * max(0.0, mean_backoff - 1.0)
                    + 0.14 * hit_ratio
                    + template_bonus
                    + op_bonus
                    - complexity_pen,
                ),
            ),
            4,
        )
        _template_hits = template_hits

    rec = {
        "char": ch,
        "script": cat,
        "ids": row.get("ids", ch),
        "ids_operator": op,
        "components": comps,
        "stroke_order_priors": priors,
        "source": source,
        "n_observed_glyphs": n_obs,
        "n_observed_masters": n_masters,
        "confidence": confidence,
        "evidence": {
            "n_glyphs": n_obs,
            "n_masters": n_masters,
            "backoff_levels": backoff_levels,
            **({"template_hits": _template_hits} if source == "assembled" else {}),
        },
        "strokes": out_strokes,
        "layout": {
            "component_boxes_em": comp_boxes,
            "zhonggong_ratio": SCRIPT_ZHONGGONG_PRIOR.get(cat, 0.36),
        },
        "builder_version": version,
    }
    try:
        from mogu.stats.script_grammar import apply_script_geometry_grammar

        rec = apply_script_geometry_grammar(rec)
    except Exception:
        pass
    return source, n_obs, json.dumps(rec, ensure_ascii=False), npz_entry


def _category_pass2_chunk(
    chunk: list[tuple[dict[str, Any], list[tuple[str, str, float]]]],
) -> list[tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]]:
    st = _CAT_P2_STATE
    return [
        _category_build_char_record(
            row,
            obs_locators,
            cat=st["cat"],
            version=st["version"],
            chassis_map=st["chassis_map"],
            learned_comp_box=st["learned_comp_box"],
            learned_comp_any_box=st["learned_comp_any_box"],
            template_bank=st["template_bank"],
            stroke_stats=st["stroke_stats"],
            load_ir_fn=fast_json.loads_file,
        )
        for row, obs_locators in chunk
    ]


def build_category_skeleton(
    cfg: MoguConfig,
    repo: Repository,
    script: str,
    *,
    full_charset: bool = True,
    version: str = "2.0.0",
    workers: int | None = None,
    skip_fresh: bool = False,
) -> dict[str, Any]:
    """Build L1 category skeleton (.jsonl, .npz, stroke_stats.json, component_stats.json)."""
    cat = canonical_script(script)
    out_dir = cfg.paths.layer1_dir / cat
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Gather accepted, high-confidence, provenance-eligible IRs for this script.
    # Push the script filter into SQLite (was loading all 100k+ rows five times and
    # filtering in Python), then load IR JSON files in bounded parallel chunks.
    all_rows = repo.query_glyphs(
        accepted=True,
        script=cat,
        min_confidence=cfg.gates.skeleton_min_confidence,
    )
    # Compact columnar accumulators keep peak RSS bounded on the 350k+ glyph corpus.
    # Python dicts per stroke/component previously drove RSS past 7 GB and OOM-killed
    # the full-charset running-script build on an 8 GB host.
    by_char_rows: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
    stroke_vals: dict[str, dict[str, array]] = {}
    stroke_wts: dict[str, array] = {}
    stroke_groups: dict[str, dict[str, dict[str, array]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(lambda: array("d")))
    )
    adv_scalar_vals: dict[str, array] = {k: array("d") for k in ADVANCED_FEATURE_KEYS}
    adv_scalar_wts: dict[str, array] = {k: array("d") for k in ADVANCED_FEATURE_KEYS}
    adv_kind_vals: dict[str, dict[str, list[array]]] = defaultdict(
        lambda: defaultdict(lambda: [array("d") for _ in range(5)])
    )
    adv_kind_wts: dict[str, dict[str, list[array]]] = defaultdict(
        lambda: defaultdict(lambda: [array("d") for _ in range(5)])
    )
    comp_flat: dict[tuple[str, str], array] = defaultdict(lambda: array("d"))
    comp_any_flat: dict[str, array] = defaultdict(lambda: array("d"))
    template_best: dict[tuple[str, str, str], tuple[tuple[float, int], dict[str, Any]]] = {}
    chassis_map = load_chassis_map(cfg)

    eligible_rows = [
        r for r in all_rows
        if canonical_script(r["script"]) == cat
        and is_allowed_in_category_skeleton(r["provenance_grade"])
        and provenance_weight(r["provenance_grade"], cfg.provenance_weights) > 0.0
    ]
    del all_rows
    n_eligible = len(eligible_rows)

    # Input fingerprint: deterministic over every glyph that feeds L1 (identity +
    # IR content hash + provenance) plus the config/chassis knobs that affect the
    # statistics.  Unchanged inputs let callers skip the expensive rebuild.
    fp = hashlib.sha256()
    fp.update(json.dumps({
        "version": version,
        "full_charset": bool(full_charset),
        "min_confidence": float(cfg.gates.skeleton_min_confidence),
        "provenance_weights": {str(k): float(v) for k, v in sorted(dict(cfg.provenance_weights).items())},
        "advanced_feature_keys": list(ADVANCED_FEATURE_KEYS),
        "script": cat,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    chassis_file = Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl"
    try:
        st = chassis_file.stat()
        fp.update(f"\nchassis:{st.st_mtime_ns}:{st.st_size}".encode("utf-8"))
    except OSError:
        fp.update(b"\nchassis:missing")
    for r in sorted(eligible_rows, key=lambda x: str(x["glyph_id"])):
        fp.update(
            f"{r['glyph_id']}\x1f{r.get('ir_sha256') or ''}\x1f"
            f"{r.get('provenance_grade') or ''}\x1f{r.get('script') or ''}\n".encode("utf-8")
        )
    input_fingerprint = fp.hexdigest()

    meta_p = out_dir / "meta.json"
    required_files = (
        out_dir / "skeleton.jsonl",
        out_dir / "stroke_stats.json",
        out_dir / "component_stats.json",
        out_dir / "advanced_stats.json",
    )
    if skip_fresh and meta_p.exists() and all(p.exists() for p in required_files):
        try:
            old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
        if old_meta.get("input_fingerprint") == input_fingerprint:
            old_meta["skipped_fresh"] = True
            return old_meta

    adv_mat = np.full((n_eligible, len(ADVANCED_FEATURE_KEYS)), np.nan, dtype=np.float64)
    adv_wts = array("d")
    def _accumulate_extracted(row_idx: int, item: tuple[Any, ...]) -> None:
        (
            glyph_id, ir_path, char_str, w, group_key,
            geom_scale, width_scale, adv_doc, stroke_tok_rows, comp_boxes, templates,
        ) = item
        adv_row = adv_mat[row_idx]
        scalars = adv_doc.get("scalars") or {}
        for j, key in enumerate(ADVANCED_FEATURE_KEYS):
            v = scalars.get(key)
            if v is None or not math.isfinite(float(v)):
                continue
            fv = float(v)
            adv_row[j] = fv
            adv_scalar_vals[key].append(fv)
            scale = width_scale if key in _ADV_WIDTH_KEYS else geom_scale
            adv_scalar_wts[key].append(max(1e-6, w / scale))
        for kind_key, entry in (adv_doc.get("by_stroke_kind") or {}).items():
            for entry_key, arr in entry.items():
                if entry_key.endswith("_n") or not isinstance(arr, (list, tuple)):
                    continue
                is_width_dim = entry_key.startswith("log_width") or entry_key.startswith("asymmetry")
                eff_w = max(1e-6, w / (width_scale if is_width_dim else geom_scale))
                val_slots = adv_kind_vals[kind_key][entry_key]
                wt_slots = adv_kind_wts[kind_key][entry_key]
                for ci, val in enumerate(arr[:5]):
                    if val is not None and math.isfinite(float(val)):
                        val_slots[ci].append(float(val))
                        wt_slots[ci].append(eff_w)
        adv_wts.append(w)

        for kind, vals_t in stroke_tok_rows:
            if kind not in stroke_vals:
                stroke_vals[kind] = {f: array("d") for f in _STROKE_FIELDS}
                stroke_wts[kind] = array("d")
            stroke_wts[kind].append(w)
            s_vals = stroke_vals[kind]
            s_grps = stroke_groups[kind]
            for field_name, fv in zip(_STROKE_FIELDS, vals_t):
                if fv is not None:
                    s_vals[field_name].append(fv)
                    s_grps[field_name][group_key].append(fv)

        for cid, cslot, box in comp_boxes:
            comp_flat[(cid, cslot)].extend(box)
            comp_any_flat[cid].extend(box)

        for tpl in templates:
            tkey = (
                str(tpl.get("radical") or ""),
                str(tpl.get("component_slot_name") or "single"),
                str(tpl.get("structure_op") or "single"),
            )
            tscore = (
                float(tpl.get("weight", 1.0)) * float(tpl.get("confidence", 0.8)),
                int(tpl.get("stroke_count", 0)),
            )
            prev_tpl = template_best.get(tkey)
            if prev_tpl is None or tscore > prev_tpl[0]:
                template_best[tkey] = (tscore, tpl)

        by_char_rows[char_str].append((glyph_id, ir_path, w))

    n_proc_workers = max(1, min(8, os.cpu_count() or 1)) if workers is None else max(1, int(workers))
    min_parallel = 64 if workers is None else 2
    can_use_proc = (
        n_proc_workers > 1
        and n_eligible >= min_parallel
        and type(repo).load_ir is Repository.load_ir
    )
    used_proc = False
    if can_use_proc:
        n_proc_workers = min(n_proc_workers, n_eligible)
        chunk_size = max(1, min(128, (n_eligible + n_proc_workers * 4 - 1) // (n_proc_workers * 4)))
        row_specs = [
            (str(r["glyph_id"]), str(r["ir_path"]), str(r["provenance_grade"]))
            for r in eligible_rows
        ]
        chunks = [row_specs[i:i + chunk_size] for i in range(0, n_eligible, chunk_size)]
        try:
            row_idx = 0
            with ProcessPoolExecutor(
                max_workers=n_proc_workers,
                initializer=_category_worker_init,
                initargs=(chassis_map, dict(cfg.provenance_weights)),
            ) as pool:
                for extracted_chunk in pool.map(_category_process_chunk, chunks):
                    for item in extracted_chunk:
                        _accumulate_extracted(row_idx, item)
                        row_idx += 1
            used_proc = True
        except Exception:
            used_proc = False

    if not used_proc:
        prov_w = dict(cfg.provenance_weights)
        for row_idx, r in enumerate(eligible_rows):
            ir = repo.load_ir(r)
            item = _category_extract_one(
                str(r["glyph_id"]), str(r["ir_path"]), str(r["provenance_grade"]),
                ir, chassis_map, prov_w,
            )
            _accumulate_extracted(row_idx, item)
    del eligible_rows

    # One best template per (radical, slot, structure_op) is sufficient: select_component_template()
    # is an argmax over those exact attributes, so pruning the bank is output-equivalent.
    template_bank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (rad, _slot, _op), (_score, tpl) in template_best.items():
        template_bank[rad].append(tpl)
    del template_best

    # 2. Aggregate stroke_stats.json & component_stats.json
    stroke_stats: dict[str, Any] = {}
    for kind in sorted(stroke_vals):
        vals_map = stroke_vals[kind]
        wts = stroke_wts.get(kind, array("d"))
        entry: dict[str, Any] = {"n": len(wts)}
        for field_name in _STROKE_FIELDS:
            entry[field_name] = robust_summary(vals_map[field_name], wts)
        # One-way random-effects variance decomposition grouped by master:work -> ICC & adaptive tau.
        for field_name in _STROKE_FIELDS:
            grouped = list(stroke_groups.get(kind, {}).get(field_name, {}).values())
            vc = estimate_variance_components(grouped)
            entry[field_name]["icc"] = vc["icc"]
            entry[field_name]["tau_star"] = vc["tau_star"]
            entry[field_name]["variance_components"] = {
                "n_groups": vc["n_groups"],
                "sigma2_between": vc["sigma2_between"],
                "sigma2_within": vc["sigma2_within"],
            }
        stroke_stats[kind] = entry

    component_stats: dict[str, Any] = {}
    learned_comp_box: dict[tuple[str, str], list[float]] = {}
    learned_comp_any_box: dict[str, list[float]] = {}
    for (cid, slot), flat in sorted(comp_flat.items()):
        arr = np.frombuffer(flat, dtype=np.float64).reshape(-1, 4)
        if arr.shape[0] == 0:
            continue
        med = np.median(arr, axis=0)
        med_box = [round(float(v), 2) for v in med]
        learned_comp_box[(cid, slot)] = med_box
        component_stats[f"{cid}@{slot}"] = {
            "component_id": cid,
            "slot": slot,
            "n": int(arr.shape[0]),
            "median_bbox_em": med_box,
        }
    for cid, flat in comp_any_flat.items():
        arr = np.frombuffer(flat, dtype=np.float64).reshape(-1, 4)
        if arr.shape[0] == 0:
            continue
        med = np.median(arr, axis=0)
        learned_comp_any_box[cid] = [round(float(v), 2) for v in med]
    del comp_flat, comp_any_flat, stroke_groups, stroke_vals, stroke_wts

    # 3. Build per-char records over L0 chassis (or observed-only)
    if full_charset:
        chassis_rows = _load_l0_chassis(cfg)
    else:
        chassis_rows = []
        for ch in sorted(by_char_rows):
            first = by_char_rows[ch][0]
            ir0 = normalize_ir_for_components(
                repo.load_ir({"ir_path": first[1]}), chassis_map.get(ch)
            )
            chassis_rows.append({
                "char": ch,
                "ids": ch,
                "structure_op": "single",
                "ids_operator": "single",
                "components": [{"slot": "single", "radical": ch}],
                "stroke_count": len(ir0.get("strokes") or []),
                "stroke_order_priors": [st.get("kind") for st in (ir0.get("strokes") or [])],
            })

    skel_jsonl = out_dir / "skeleton.jsonl"
    _fd_j, _tmp_j = tempfile.mkstemp(dir=str(out_dir), prefix=".skeleton.", suffix=".jsonl.tmp")
    os.close(_fd_j)
    tmp_jsonl = Path(_tmp_j)
    npz_chars: list[str] = []
    npz_means: list[np.ndarray] = []
    npz_widths: list[float] = []
    npz_stds: list[float] = []

    counts = {"observed": 0, "mixed": 0, "assembled": 0}
    support_sum_n_obs = 0
    support_max_n_obs = 0
    support_chars = 0
    p2_tasks = [(row, by_char_rows.pop(row["char"], [])) for row in chassis_rows]
    p2_min = 64 if workers is None else 2
    p2_use_proc = (
        n_proc_workers > 1
        and len(p2_tasks) >= p2_min
        and type(repo).load_ir is Repository.load_ir
    )
    with tmp_jsonl.open("w", encoding="utf-8") as fout:
        def _write_p2_result(res: tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]) -> None:
            nonlocal support_sum_n_obs, support_max_n_obs, support_chars
            source, n_obs, line_str, npz_entry = res
            counts[source] += 1
            support_sum_n_obs += n_obs
            support_max_n_obs = max(support_max_n_obs, n_obs)
            if n_obs > 0:
                support_chars += 1
            if npz_entry is not None:
                ch_n, mean_arr, w_m, s_m = npz_entry
                npz_chars.append(ch_n)
                npz_means.append(mean_arr)
                npz_widths.append(w_m)
                npz_stds.append(s_m)
            fout.write(line_str + "\n")

        p2_done = False
        if p2_use_proc:
            p2_workers = min(n_proc_workers, len(p2_tasks))
            p2_chunk_sz = max(1, min(128, (len(p2_tasks) + p2_workers * 4 - 1) // (p2_workers * 4)))
            p2_chunks = [p2_tasks[i:i + p2_chunk_sz] for i in range(0, len(p2_tasks), p2_chunk_sz)]
            try:
                with ProcessPoolExecutor(
                    max_workers=p2_workers,
                    initializer=_category_pass2_worker_init,
                    initargs=(
                        cat, version, chassis_map,
                        learned_comp_box, learned_comp_any_box,
                        dict(template_bank), stroke_stats,
                    ),
                ) as pool:
                    for res_chunk in pool.map(_category_pass2_chunk, p2_chunks):
                        for res in res_chunk:
                            _write_p2_result(res)
                p2_done = True
            except Exception:
                p2_done = False

        if not p2_done:
            _repo_load = lambda ir_p: repo.load_ir({"ir_path": ir_p})
            for row, obs_locators in p2_tasks:
                res = _category_build_char_record(
                    row,
                    obs_locators,
                    cat=cat,
                    version=version,
                    chassis_map=chassis_map,
                    learned_comp_box=learned_comp_box,
                    learned_comp_any_box=learned_comp_any_box,
                    template_bank=template_bank,
                    stroke_stats=stroke_stats,
                    load_ir_fn=_repo_load,
                )
                _write_p2_result(res)

    tmp_jsonl.replace(skel_jsonl)

    # Save compact .npz for observed mean curves + width & PCA std summaries
    npz_path = out_dir / "skeleton.npz"
    if npz_chars:
        np.savez_compressed(
            npz_path,
            char_ids=np.asarray(npz_chars),
            centerline_means=np.stack(npz_means, axis=0),
            width_means=np.asarray(npz_widths, dtype=np.float32),
            centerline_stds=np.asarray(npz_stds, dtype=np.float32),
        )
    else:
        np.savez_compressed(
            npz_path,
            char_ids=np.asarray([]),
            centerline_means=np.zeros((0, 16, 2), dtype=np.float32),
            width_means=np.zeros((0,), dtype=np.float32),
            centerline_stds=np.zeros((0,), dtype=np.float32),
        )

    atomic_write_json(out_dir / "stroke_stats.json", stroke_stats)
    atomic_write_json(out_dir / "component_stats.json", component_stats)

    # L1 advanced-feature prior (44-D explicit representation): robust summaries + shrunk covariance.
    advanced_stats: dict[str, Any] = {
        "feature_keys": list(ADVANCED_FEATURE_KEYS),
        "scalars": {},
        "by_stroke_kind": {},
        "n": n_eligible,
    }
    for key in ADVANCED_FEATURE_KEYS:
        vals = adv_scalar_vals[key]
        if vals:
            summary = robust_summary(vals, adv_scalar_wts[key])
            summary["missing_ratio"] = round(1.0 - len(vals) / max(1, n_eligible), 4)
            advanced_stats["scalars"][key] = summary
    for kind_key in sorted(adv_kind_vals):
        kind_doc: dict[str, Any] = {}
        for entry_key in sorted(adv_kind_vals[kind_key]):
            kind_doc[entry_key] = [
                robust_summary(adv_kind_vals[kind_key][entry_key][i], adv_kind_wts[kind_key][entry_key][i])
                if len(adv_kind_vals[kind_key][entry_key][i])
                else {}
                for i in range(5)
            ]
        advanced_stats["by_stroke_kind"][kind_key] = kind_doc
    if n_eligible:
        cov_info = shrink_covariance(adv_mat, adv_wts)
        advanced_stats["multivariate"] = {
            "feature_keys": list(ADVANCED_FEATURE_KEYS),
            "mean": [round(float(x), 6) if math.isfinite(float(x)) else None for x in cov_info["mean"]],
            "cov": [[round(float(v), 8) for v in row] for row in cov_info["cov"]],
            "shrinkage_alpha": cov_info["shrinkage_alpha"],
            "n": cov_info["n"],
            "p": cov_info["p"],
            "n_eff": cov_info["n_eff"],
        }
    del adv_mat
    atomic_write_json(out_dir / "advanced_stats.json", advanced_stats)
    atomic_write_json(out_dir / "observation_policy.json", {
        "version": "1.0",
        "policy": {
            "authentic_ink": {"geometry_scale": 1.0, "width_scale": 1.0, "ink_missing": False},
            "rubbing": {"geometry_scale": 1.15, "width_scale": 1.8, "ink_missing": True},
            "tracing_copy": {"geometry_scale": 1.15, "width_scale": 1.35, "ink_missing": False},
            "later_copy": {"geometry_scale": 1.35, "width_scale": 1.8, "ink_missing": True},
        },
    })

    total_out = max(1, sum(counts.values()))
    support_stats = {
        "chars_with_observed_support": support_chars,
        "observed_exact_chars": int(counts["observed"]),
        "mixed_chars": int(counts["mixed"]),
        "assembled_chars": int(counts["assembled"]),
        "observed_exact_ratio": round(counts["observed"] / total_out, 4),
        "observed_support_ratio": round(support_chars / total_out, 4),
        "mean_observed_glyphs_per_char": round(support_sum_n_obs / total_out, 4),
        "max_observed_glyphs_per_char": int(support_max_n_obs),
    }
    support_warnings: list[str] = []
    if total_out >= 100 and support_stats["observed_exact_ratio"] < 0.35:
        support_warnings.append(f"low_observed_exact_ratio:{support_stats['observed_exact_ratio']:.3f}<0.35")
    if total_out >= 100 and support_stats["observed_support_ratio"] < 0.5:
        support_warnings.append(f"low_observed_support_ratio:{support_stats['observed_support_ratio']:.3f}<0.50")
    meta = {
        "script": cat,
        "version": version,
        "total_chars": sum(counts.values()),
        "counts": counts,
        "observed_ratio": support_stats["observed_exact_ratio"],
        "observed_support_ratio": support_stats["observed_support_ratio"],
        "support_stats": support_stats,
        "warnings": support_warnings,
        "content_hash": sha256_json({"counts": counts, "stroke_kinds": sorted(stroke_stats.keys()), "version": version}),
        "input_fingerprint": input_fingerprint,
        "n_eligible_inputs": n_eligible,
        "skipped_fresh": False,
    }
    atomic_write_json(out_dir / "meta.json", meta)
    return meta


def audit_category_skeleton(skeleton_jsonl: Path) -> dict[str, Any]:
    """Self-audit a category skeleton JSONL to prevent v1-style field degeneracy."""
    total = 0
    null_ops = 0
    stringified_comps = 0
    empty_priors = 0
    ops_distinct: set[str] = set()
    confs_distinct: set[float] = set()
    sources: dict[str, int] = defaultdict(int)
    chars_with_observed_support = 0
    sum_n_obs = 0
    max_n_obs = 0

    with skeleton_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            op = row.get("ids_operator")
            if not op:
                null_ops += 1
            else:
                ops_distinct.add(str(op))
            comps = row.get("components", [])
            if not comps or any(not isinstance(c, dict) or "radical" not in c for c in comps):
                stringified_comps += 1
            if not row.get("stroke_order_priors"):
                empty_priors += 1
            confs_distinct.add(round(float(row.get("confidence", 0.0)), 4))
            sources[str(row.get("source", "unknown"))] += 1
            n_obs = int(row.get("n_observed_glyphs") or 0)
            sum_n_obs += n_obs
            max_n_obs = max(max_n_obs, n_obs)
            if n_obs > 0:
                chars_with_observed_support += 1

    issues: list[str] = []
    if total == 0:
        issues.append("empty_skeleton")
    if null_ops > 0:
        issues.append(f"null_ids_operator:{null_ops}")
    if stringified_comps > 0:
        issues.append(f"non_structured_components:{stringified_comps}")
    if empty_priors > 0:
        issues.append(f"empty_stroke_order_priors:{empty_priors}")
    if total >= 20 and len(confs_distinct) <= 2:
        issues.append(f"degenerate_confidence_distinct:{len(confs_distinct)}")
    if total >= 20 and len(ops_distinct) <= 1:
        issues.append(f"degenerate_ids_operator_distinct:{len(ops_distinct)}")

    observed_ratio = round(chars_with_observed_support / total, 4) if total else 0.0
    observed_exact_ratio = round(sources.get("observed", 0) / total, 4) if total else 0.0
    warnings: list[str] = []
    if total >= 100 and observed_exact_ratio < 0.35:
        warnings.append(f"low_observed_exact_ratio:{observed_exact_ratio:.3f}<0.35")
    if total >= 100 and observed_ratio < 0.5:
        warnings.append(f"low_observed_support_ratio:{observed_ratio:.3f}<0.50")

    return {
        "path": str(skeleton_jsonl),
        "total_chars": total,
        "null_ids_operator": null_ops,
        "non_structured_components": stringified_comps,
        "empty_stroke_order_priors": empty_priors,
        "distinct_ids_operators": len(ops_distinct),
        "distinct_confidences": len(confs_distinct),
        "sources": dict(sources),
        "observed_ratio": observed_ratio,
        "observed_exact_ratio": observed_exact_ratio,
        "chars_with_observed_support": chars_with_observed_support,
        "mean_observed_glyphs": round(sum_n_obs / total, 4) if total else 0.0,
        "max_observed_glyphs": max_n_obs,
        "warnings": warnings,
        "passed": len(issues) == 0,
        "issues": issues,
    }
