"""L1 5-category full-charset skeleton builder (observed + mixed + assembled) & degeneracy auditor."""

from __future__ import annotations

import json
import math
import os
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import is_allowed_in_category_skeleton, provenance_weight
from mogu.ir.canonical import atomic_write_json, canonical_script, sha256_json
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


def build_category_skeleton(
    cfg: MoguConfig,
    repo: Repository,
    script: str,
    *,
    full_charset: bool = True,
    version: str = "2.0.0",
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
    by_char: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stroke_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)
    stroke_groups: dict[str, dict[str, list[tuple[str, float]]]] = defaultdict(lambda: defaultdict(list))
    advanced_docs: list[dict[str, Any]] = []
    advanced_weights: list[float] = []
    advanced_obs_scales: list[tuple[float, float]] = []
    comp_pool: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    comp_any_slot: dict[str, list[dict[str, Any]]] = defaultdict(list)
    template_best: dict[tuple[str, str, str], tuple[tuple[float, int], dict[str, Any]]] = {}
    chassis_map = load_chassis_map(cfg)

    eligible_rows = [
        r for r in all_rows
        if canonical_script(r["script"]) == cat
        and is_allowed_in_category_skeleton(r["provenance_grade"])
        and provenance_weight(r["provenance_grade"], cfg.provenance_weights) > 0.0
    ]
    n_ir_workers = max(1, min(4, os.cpu_count() or 1))
    n_ir_workers = max(1, min(n_ir_workers, len(eligible_rows) or 1))

    def _iter_rows_with_ir(rows, chunk_size: int = 256):
        if n_ir_workers <= 1 or len(rows) < 16:
            for row in rows:
                yield row, repo.load_ir(row)
            return
        with ThreadPoolExecutor(max_workers=n_ir_workers) as pool:
            for i in range(0, len(rows), chunk_size):
                chunk = rows[i:i + chunk_size]
                loaded = list(pool.map(repo.load_ir, chunk))
                for row, ir_doc in zip(chunk, loaded):
                    yield row, ir_doc

    for r, ir in _iter_rows_with_ir(eligible_rows):
        w = provenance_weight(r["provenance_grade"], cfg.provenance_weights)
        # Repair degenerate stroke kinds / slot 255 and map strokes to real L0 component
        # radicals+slots before any L1 statistic sees them.
        ir = normalize_ir_for_components(ir, chassis_map.get(str(ir.get("char") or "")))
        ir["_weight"] = w
        prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
        src = ir.get("source") if isinstance(ir.get("source"), dict) else {}
        group_key = (
            f"{src.get('master_id') or prov.get('master_id', '')}:"
            f"{src.get('work_id') or prov.get('work_id', '')}"
        )
        adv_doc = extract_glyph_advanced_features(ir)
        advanced_docs.append(adv_doc)
        advanced_weights.append(w)
        policy = observation_policy_for_ir(ir)
        advanced_obs_scales.append((float(policy.get("geometry_scale", 1.0)), float(policy.get("width_scale", 1.0))))

        # Group strokes per component to compute observed component bboxes
        comp_pts: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
        for st in ir["strokes"]:
            tok = stroke_geometry_tokens(st)
            tok["_weight"] = w
            stroke_pool[st["kind"]].append(tok)
            for field_name in ("chord_angle_deg", "arc_chord_ratio", "thick_thin_ratio", "width_mean_em"):
                if field_name in tok and tok[field_name] is not None:
                    stroke_groups[st["kind"]][field_name].append((group_key, float(tok[field_name])))
            cid = st.get("component_radical") or st.get("component_id")
            cslot = str(st.get("component_slot_name") or st.get("component_slot", "single"))
            if cid:
                comp_pts[(str(cid), cslot)].extend(st.get("centerline_em") or [])
        for (cid, cslot), pts in comp_pts.items():
            if not pts:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            bbox = [min(xs), min(ys), max(xs), max(ys)]
            entry = {"bbox_em": bbox, "weight": w}
            comp_pool[(cid, cslot)].append(entry)
            comp_any_slot[cid].append(entry)
        # Build reusable normalized component templates from real strokes (one per glyph).
        conf_g = float(ir.get("quality", {}).get("confidence", 0.75))
        for tpl in extract_component_templates(
            ir, chassis_map.get(str(ir.get("char") or "")), weight=w, confidence=conf_g
        ):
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
        # Keep only the minimal fields consumed by the observed/mixed skeleton builders;
        # full GlyphIR documents carry large evidence/morphology blobs that caused >3.4 GB
        # peak RSS on the 51k-glyph running script under a 4 GB box.
        compact_strokes = [
            {
                "kind": st.get("kind"),
                "centerline_em": st.get("centerline_em") or [],
                "widths_em": st.get("widths_em") or [],
                "component_slot": st.get("component_slot", 0),
            }
            for st in ir.get("strokes") or []
        ]
        by_char[ir["char"]].append(
            {
                "char": ir["char"],
                "provenance": {"master_id": prov.get("master_id", "")},
                "quality": {"confidence": conf_g},
                "_weight": w,
                "strokes": compact_strokes,
            }
        )

    # One best template per (radical, slot, structure_op) is sufficient: select_component_template()
    # is an argmax over those exact attributes, so pruning the bank is output-equivalent.
    template_bank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (rad, _slot, _op), (_score, tpl) in template_best.items():
        template_bank[rad].append(tpl)
    del template_best

    # 2. Aggregate stroke_stats.json & component_stats.json
    stroke_stats: dict[str, Any] = {}
    for kind, items in sorted(stroke_pool.items()):
        wts = [x["_weight"] for x in items]
        entry: dict[str, Any] = {
            "n": len(items),
            "chord_angle_deg": robust_summary([x["chord_angle_deg"] for x in items], wts),
            "arc_chord_ratio": robust_summary([x["arc_chord_ratio"] for x in items], wts),
            "thick_thin_ratio": robust_summary([x["thick_thin_ratio"] for x in items], wts),
            "width_mean_em": robust_summary([x["width_mean_em"] for x in items], wts),
        }
        # One-way random-effects variance decomposition grouped by master:work -> ICC & adaptive tau.
        for field_name in ("chord_angle_deg", "arc_chord_ratio", "thick_thin_ratio", "width_mean_em"):
            grouped: dict[str, list[float]] = defaultdict(list)
            for gk, val in stroke_groups.get(kind, {}).get(field_name, []):
                grouped[gk].append(val)
            vc = estimate_variance_components(list(grouped.values()))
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
    for (cid, slot), items in sorted(comp_pool.items()):
        med_box = _median_bbox(items)
        if med_box:
            learned_comp_box[(cid, slot)] = med_box
        component_stats[f"{cid}@{slot}"] = {
            "component_id": cid,
            "slot": slot,
            "n": len(items),
            "median_bbox_em": med_box,
        }
    for cid, items in comp_any_slot.items():
        med_box = _median_bbox(items)
        if med_box:
            learned_comp_any_box[cid] = med_box

    # 3. Build per-char records over L0 chassis (or observed-only)
    chassis_rows = _load_l0_chassis(cfg) if full_charset else [
        {
            "char": ch,
            "ids": ch,
            "structure_op": "single",
            "ids_operator": "single",
            "components": [{"slot": "single", "radical": ch}],
            "stroke_count": len(irs[0]["strokes"]),
            "stroke_order_priors": [st["kind"] for st in irs[0]["strokes"]],
        }
        for ch, irs in sorted(by_char.items())
    ]

    skel_jsonl = out_dir / "skeleton.jsonl"
    tmp_jsonl = skel_jsonl.with_suffix(".jsonl.tmp")
    npz_chars: list[str] = []
    npz_means: list[np.ndarray] = []
    npz_widths: list[float] = []
    npz_stds: list[float] = []

    counts = {"observed": 0, "mixed": 0, "assembled": 0}
    support_sum_n_obs = 0
    support_max_n_obs = 0
    support_chars = 0
    with tmp_jsonl.open("w", encoding="utf-8") as fout:
        for row in chassis_rows:
            ch = row["char"]
            op = row.get("structure_op") or row.get("ids_operator") or "single"
            comps = row.get("components") or [{"slot": "single", "radical": ch}]
            priors = list(row.get("stroke_order_priors") or ["heng"] * max(1, int(row.get("stroke_count", 1))))
            obs_irs = by_char.get(ch, [])
            n_obs = len(obs_irs)
            n_masters = len({ir["provenance"]["master_id"] for ir in obs_irs})

            slot_boxes = OP_SLOT_LAYOUTS.get(op, OP_SLOT_LAYOUTS["single"])
            comp_boxes = [slot_boxes[min(i, len(slot_boxes) - 1)] for i in range(len(comps))]

            _template_hits: list[dict[str, Any]] = []
            if n_obs >= 2:
                source = "observed"
                backoff_levels = [0] * len(comps)
                # Align strokes across observed IRs using Hungarian matching on (kind, relative_order, K=16 centerline)
                ref_ir = obs_irs[0]
                ref_strokes = ref_ir["strokes"]
                ref_resampled = [
                    resample_centerline(st["centerline_em"], st["widths_em"], k=16) for st in ref_strokes
                ]
                ref_curves = [c for c, _ in ref_resampled]
                ref_kinds = [st["kind"] for st in ref_strokes]

                aligned_curves: list[list[np.ndarray]] = [[c] for c, _ in ref_resampled]
                aligned_widths: list[list[float]] = [[float(np.mean(w))] for _, w in ref_resampled]

                aligned_weights: list[list[float]] = [
                    [float(obs_irs[0].get("_weight", 1.0))] for _ in ref_strokes
                ]
                for ir in obs_irs[1:]:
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
                    # Provenance-weighted centerline mean & stroke width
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
                    npz_chars.append(ch)
                    npz_means.append(np.mean(np.stack(char_mean_stack, axis=0), axis=0))
                    npz_widths.append(float(np.mean(char_widths)))
                    npz_stds.append(float(np.mean(char_stds)))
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
                        # Blend learned bbox aspect with canonical slot placement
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
                # Prefer canonical IDS slot boxes for template placement; blend learned boxes
                # is already explicit above, but clamp to valid canvas bounds.
                comp_boxes = [
                    [max(0.0, min(1000.0, float(v))) for v in b] for b in assembled_boxes
                ]

                # Reuse observed radical stroke templates whenever the radical exists in the
                # training pool.  This is the core "部件复用" generalizer: actual centerlines,
                # kinds and relative widths are transplanted into target component boxes.
                out_strokes: list[dict[str, Any]] = []
                total_st = max(1, len(priors))
                template_hits: list[dict[str, Any]] = []
                covered_components = 0
                # Cursor over global chassis priors for uncovered components.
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
                    # Fallback: synthesize generic geometry from remaining chassis priors.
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
                # Store template provenance on evidence below.
                _template_hits = template_hits

            counts[source] += 1
            support_sum_n_obs += n_obs
            support_max_n_obs = max(support_max_n_obs, n_obs)
            if n_obs > 0:
                support_chars += 1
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
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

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
    advanced_stats = aggregate_advanced_features(
        advanced_docs, advanced_weights, observation_scales=advanced_obs_scales
    )
    if advanced_docs:
        mat = np.stack([flatten_advanced_features(d) for d in advanced_docs], axis=0)
        cov_info = shrink_covariance(mat, advanced_weights)
        advanced_stats["multivariate"] = {
            "feature_keys": list(ADVANCED_FEATURE_KEYS),
            "mean": [round(float(x), 6) if math.isfinite(float(x)) else None for x in cov_info["mean"]],
            "cov": [[round(float(v), 8) for v in row] for row in cov_info["cov"]],
            "shrinkage_alpha": cov_info["shrinkage_alpha"],
            "n": cov_info["n"],
            "p": cov_info["p"],
            "n_eff": cov_info["n_eff"],
        }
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
