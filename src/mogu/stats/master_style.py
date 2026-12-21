"""L2 Master StylePack builder with anti-pollution enforcement, outlier isolation, and shrinkage."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import ProvenanceGrade, is_allowed_in_style_pack, provenance_weight
from mogu.ir.canonical import atomic_write_json, canonical_script
from mogu.ir.validate import validate_style_pack
from mogu.stats.alignment import stroke_geometry_tokens
from mogu.stats.robust import effective_sample_size, empirical_bayes_shrink, robust_summary, robust_z_scores
from mogu.store.repository import Repository


def _glyph_global_metrics(ir: dict[str, Any]) -> dict[str, float]:
    xs, ys = [], []
    core = 0
    tot = 0
    for st in ir["strokes"]:
        for pt in st["centerline_em"]:
            x, y = float(pt[0]), float(pt[1])
            xs.append(x)
            ys.append(y)
            tot += 1
            if 250.0 <= x <= 750.0 and 250.0 <= y <= 750.0:
                core += 1
    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    return {
        "aspect_ratio": bw / bh,
        "zhonggong_ratio": core / max(1, tot),
        "cx": float(np.mean(xs)),
        "cy": float(np.mean(ys)),
    }


def build_master_style_pack(
    cfg: MoguConfig,
    repo: Repository,
    master_id: str,
    *,
    display_name: str | None = None,
    include_tracing_copy: bool = True,
    version: str = "2.0.0",
) -> dict[str, Any]:
    """Build schema-validated L2 style_pack.json + outliers.jsonl + exemplars.jsonl for a master."""
    out_dir = cfg.paths.layer2_dir / master_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = repo.query_glyphs(master_id=master_id, accepted=True)
    eligible: list[tuple[dict[str, Any], dict[str, Any], float]] = []
    for r in rows:
        grade = r["provenance_grade"]
        if not is_allowed_in_style_pack(grade, include_tracing_copy=include_tracing_copy):
            continue
        w = provenance_weight(grade, cfg.provenance_weights)
        if w <= 0.0:
            continue
        eligible.append((r, repo.load_ir(r), w))

    if not eligible:
        raise ValueError(f"No accepted authentic/tracing_copy glyphs found for master '{master_id}'")

    # Outlier detection on global aspect ratio & zhonggong (robust z > threshold)
    g_metrics = [_glyph_global_metrics(ir) for _, ir, _ in eligible]
    wts_all = [w for _, _, w in eligible]
    z_asp = robust_z_scores([m["aspect_ratio"] for m in g_metrics], wts_all)
    z_zg = robust_z_scores([m["zhonggong_ratio"] for m in g_metrics], wts_all)

    kept: list[tuple[dict[str, Any], dict[str, Any], float, dict[str, float]]] = []
    outliers: list[dict[str, Any]] = []
    z_thr = cfg.gates.outlier_robust_z
    for (r, ir, w), gm, za, zz in zip(eligible, g_metrics, z_asp, z_zg):
        z_max = max(za, zz)
        if len(eligible) >= 5 and z_max > z_thr:
            outliers.append({
                "glyph_id": ir["glyph_id"],
                "reason": "aspect_ratio_outlier" if za >= zz else "zhonggong_outlier",
                "z": round(float(z_max), 3),
            })
        else:
            kept.append((r, ir, w, gm))
    if not kept:
        kept = [(r, ir, w, gm) for (r, ir, w), gm in zip(eligible, g_metrics)]
        outliers = []

    scripts = sorted({canonical_script(r["script"]) for r, _, _, _ in kept})
    primary_script = scripts[0]

    # Load optional L1 category stroke_stats for empirical-Bayes shrinkage on small samples
    cat_stroke_stats: dict[str, Any] = {}
    cat_stats_p = cfg.paths.layer1_dir / primary_script / "stroke_stats.json"
    if cat_stats_p.exists():
        cat_stroke_stats = json.loads(cat_stats_p.read_text(encoding="utf-8"))

    # Material distribution
    brush_weights: dict[str, float] = defaultdict(float)
    mat_vals: dict[str, list[float]] = defaultdict(list)
    mat_wts: dict[str, list[float]] = defaultdict(list)
    for _, ir, w, _ in kept:
        mat = ir.get("material", {})
        if mat.get("brush_name"):
            brush_weights[str(mat["brush_name"])] += w
        for k in ("water_load", "dry_edge_crispness", "tip_ink", "size_scale"):
            if k in mat and mat[k] is not None:
                mat_vals[k].append(float(mat[k]))
                mat_wts[k].append(w)

    tot_bw = sum(brush_weights.values()) or 1.0
    mat_dist = {"brush_name": {k: round(v / tot_bw, 4) for k, v in sorted(brush_weights.items())}}
    mat_med = {k: robust_summary(v, mat_wts[k])["median"] for k, v in mat_vals.items()}
    mat_mad = {k: robust_summary(v, mat_wts[k])["mad"] for k, v in mat_vals.items()}
    n_eff_global = effective_sample_size([w for _, _, w, _ in kept])

    # Stroke tokens by kind + identified_rate tracking
    by_kind_raw: dict[str, list[tuple[dict[str, Any], dict[str, float], float]]] = defaultdict(list)
    for _, ir, w, _ in kept:
        for st in ir["strokes"]:
            by_kind_raw[st["kind"]].append((st, stroke_geometry_tokens(st), w))

    by_stroke_kind: dict[str, Any] = {}
    shrinkage_report: dict[str, Any] = {}
    for kind, items in sorted(by_kind_raw.items()):
        wts = [w for _, _, w in items]
        n_eff_k = effective_sample_size(wts)
        entry_counts: dict[str, float] = defaultdict(float)
        exit_counts: dict[str, float] = defaultdict(float)
        nib_angles, nib_ars, nib_a_id, nib_ar_id, tilt_id = [], [], [], [], []
        for st, _, w in items:
            if st.get("entry_style"):
                entry_counts[st["entry_style"]] += w
            if st.get("exit_style"):
                exit_counts[st["exit_style"]] += w
            ident = st.get("identified") or {}
            if "nib_angle_deg" in st:
                nib_angles.append(float(st["nib_angle_deg"]))
                nib_a_id.append(1.0 if ident.get("nib_angle_deg", True) else 0.0)
            if "nib_ar" in st:
                nib_ars.append(float(st["nib_ar"]))
                nib_ar_id.append(1.0 if ident.get("nib_ar", True) else 0.0)
            if "tilt_roll" in st:
                tilt_id.append(1.0 if ident.get("tilt_roll", False) else 0.0)

        tot_en = sum(entry_counts.values()) or 1.0
        tot_ex = sum(exit_counts.values()) or 1.0
        chord_sum = robust_summary([t["chord_angle_deg"] for _, t, _ in items], wts)
        arc_sum = robust_summary([t["arc_chord_ratio"] for _, t, _ in items], wts)
        tt_sum = robust_summary([t["thick_thin_ratio"] for _, t, _ in items], wts)
        en_w = robust_summary([t["entry_width_ratio"] for _, t, _ in items], wts)
        ex_w = robust_summary([t["exit_width_ratio"] for _, t, _ in items], wts)

        # Empirical-Bayes shrinkage to L1 when n_eff < 30
        if n_eff_k < 30.0 and kind in cat_stroke_stats:
            prior_ang = float(cat_stroke_stats[kind]["chord_angle_deg"]["median"])
            shrunk_ang, sw = empirical_bayes_shrink(
                chord_sum["median"], prior_ang, n_eff_k, cfg.gates.shrinkage_prior_strength
            )
            chord_sum["median"] = shrunk_ang
            shrinkage_report[kind] = {"n_eff": round(n_eff_k, 3), "master_weight": sw, "prior_script": primary_script}

        nib_a_rate = round(float(np.mean(nib_a_id)), 3) if nib_a_id else 0.0
        nib_ar_rate = round(float(np.mean(nib_ar_id)), 3) if nib_ar_id else 0.0
        tilt_rate = round(float(np.mean(tilt_id)), 3) if tilt_id else 0.0

        by_stroke_kind[kind] = {
            "n": len(items),
            "n_eff": round(n_eff_k, 3),
            "entry_style": {k: round(v / tot_en, 4) for k, v in sorted(entry_counts.items())},
            "exit_style": {k: round(v / tot_ex, 4) for k, v in sorted(exit_counts.items())},
            "chord_angle_deg": chord_sum,
            "arc_chord_ratio": arc_sum,
            "thick_thin_ratio": tt_sum,
            "entry_width_ratio": en_w,
            "exit_width_ratio": ex_w,
            "nib_angle_deg": {
                **robust_summary(nib_angles, wts[: len(nib_angles)]),
                "identified_rate": nib_a_rate,
            },
            "nib_ar": {
                **robust_summary(nib_ars, wts[: len(nib_ars)]),
                "identified_rate": nib_ar_rate,
            },
            "tilt_roll": {
                "identified_rate": tilt_rate,
                "weight_in_style_fit": round(min(1.0, tilt_rate * 0.5), 3),
            },
        }

    # Global layout tokens
    wts_k = [w for _, _, w, _ in kept]
    global_tokens = {
        "aspect_ratio": robust_summary([gm["aspect_ratio"] for _, _, _, gm in kept], wts_k),
        "zhonggong_ratio": robust_summary([gm["zhonggong_ratio"] for _, _, _, gm in kept], wts_k),
        "optical_centroid": {
            "median": [
                robust_summary([gm["cx"] for _, _, _, gm in kept], wts_k)["median"],
                robust_summary([gm["cy"] for _, _, _, gm in kept], wts_k)["median"],
            ],
            "mad": [
                robust_summary([gm["cx"] for _, _, _, gm in kept], wts_k)["mad"],
                robust_summary([gm["cy"] for _, _, _, gm in kept], wts_k)["mad"],
            ],
        },
    }

    grade_counts = Counter(r["provenance_grade"] for r, _, _, _ in kept)
    work_ids = {r["work_id"] for r, _, _, _ in kept}
    yanshi_vers = sorted({str(ir["provenance"].get("yanshi_version", "unknown")) for _, ir, _, _ in kept})
    soft_ious = [float(ir.get("metrics", {}).get("soft_iou", 0.0)) for _, ir, _, _ in kept if "soft_iou" in ir.get("metrics", {})]
    confs = [float(r["confidence"]) for r, _, _, _ in kept]
    agent_scores = [
        float(ir.get("quality", {}).get("agent_review", {}).get("overall_score", 0.0))
        for _, ir, _, _ in kept
        if isinstance(ir.get("quality", {}).get("agent_review"), dict)
    ]

    style_pack = {
        "schema_version": "1.0",
        "master_id": master_id,
        "display_name": display_name or master_id,
        "scripts": scripts,
        "version": version,
        "created_from": {
            "glyph_count": len(kept),
            "work_count": len(work_ids),
            "authentic_glyphs": int(grade_counts.get(ProvenanceGrade.AUTHENTIC.value, 0)),
            "tracing_copy_glyphs": int(grade_counts.get(ProvenanceGrade.TRACING_COPY.value, 0)),
            "later_copy_glyphs": 0,
            "fit_ir_version": "2.0",
            "yanshi_versions": yanshi_vers,
        },
        "material": {
            "distribution": mat_dist,
            "median": mat_med,
            "mad": mat_mad,
            "n_eff": round(n_eff_global, 3),
        },
        "style_tokens": {
            "by_stroke_kind": by_stroke_kind,
            "by_component_slot": {},
            "global": global_tokens,
        },
        "shrinkage_to_category": shrinkage_report,
        "radical_bank_ref": "radical_bank.jsonl",
        "retrieval_weights": {
            "kind_sequence": 1.0,
            "component_id": 1.0,
            "structure": 0.6,
            "aspect": 0.4,
            "width_ratio": 0.4,
            "token_distance": 0.8,
        },
        "outliers": outliers,
        "quality_summary": {
            "mean_agent_overall": round(float(np.mean(agent_scores)), 2) if agent_scores else 0.0,
            "mean_soft_iou": round(float(np.mean(soft_ious)), 4) if soft_ious else 0.0,
            "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        },
    }

    validate_style_pack(style_pack)
    atomic_write_json(out_dir / "style_pack.json", style_pack)

    # Write outliers.jsonl and exemplars.jsonl
    (out_dir / "outliers.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in outliers) + ("\n" if outliers else ""),
        encoding="utf-8",
    )
    ranked_ex = sorted(kept, key=lambda x: float(x[0]["confidence"]), reverse=True)[:12]
    (out_dir / "exemplars.jsonl").write_text(
        "\n".join(
            json.dumps({"glyph_id": r["glyph_id"], "char": r["char"], "confidence": r["confidence"]}, ensure_ascii=False)
            for r, _, _, _ in ranked_ex
        ) + "\n",
        encoding="utf-8",
    )
    return style_pack
