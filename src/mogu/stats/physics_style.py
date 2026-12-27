"""L2 master physics-prior enhancement via yanshi-fit plate fitting.

Image-space statistics in ``style_pack.json`` capture geometry/ink appearance; this module
adds a small, reproducible sample of ``yanshi-fit fit-plate`` runs on master exemplars to
estimate brush physics that pixels alone do not expose directly:
  - nib angle / nib aspect ratio / side-brush ratio;
  - pressure, speed, dwell and roll distributions;
  - water load, dry-edge crispness, tip/belly ink;
  - fitted entry/exit/corner style frequencies and fit quality.
The resulting ``physics_prior`` is persisted in ``physics_prior.json`` and optionally
embedded in the L2 style pack.  ``build_style_fit_request`` consumes it through material
bounds so yanshi-fit's material solver and candidate ranking use real fitted physics.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import sqlite3
import sys
import time
from mogu.store.db import connect as _db_connect
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

from mogu.config import MoguConfig
from mogu.ir.canonical import atomic_write_json
from mogu.corpus.bridge import safe_filename
from mogu.corpus.stage01 import crop_with_bbox, load_gray_image
from mogu.orchestrator.yanshi_cli import YanshiFitError, run_fit_plate
from mogu.stats.robust import robust_summary

SCHEMA_VERSION = "physics-prior/1.0"


def _finite(v: Any) -> float | None:
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _bump(counter: Counter, key: Any, weight: float = 1.0) -> None:
    k = str(key or "").strip()
    if k:
        counter[k] += float(weight)


def _distribution(counter: Counter) -> dict[str, dict[str, float]]:
    total = sum(counter.values())
    if total <= 0:
        return {}
    return {
        k: {"count": int(v), "ratio": round(float(v) / total, 4)}
        for k, v in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    }


def extract_physics_observation(ir_doc: dict[str, Any], *, char: str = "", record_id: str = "") -> dict[str, Any]:
    """Extract one fit-plate/fit-single IR document into a flat observation bundle."""
    glyphs = ir_doc.get("glyphs") if isinstance(ir_doc, dict) else None
    glyph_list = [g for g in glyphs if isinstance(g, dict)] if isinstance(glyphs, list) else []
    if not glyph_list and isinstance(ir_doc, dict):
        glyph_list = [ir_doc]

    obs: dict[str, Any] = {
        "record_id": record_id,
        "char": char,
        "glyph_count": len(glyph_list),
        "material": {},
        "kinematics": {},
        "quality": {},
        "styles": {"entry": {}, "exit": {}, "corner": {}, "connection": {}},
        "stroke_count": 0,
    }
    mat = ir_doc.get("material") if isinstance(ir_doc, dict) else None
    mat_sources: list[dict[str, Any]] = []
    if isinstance(mat, dict):
        mat_sources.append(mat)
    if isinstance(ir_doc, dict) and isinstance(ir_doc.get("carrier_obs"), dict):
        # split_plate_ir_to_glyph_irs keeps a top-level carrier_obs alongside the material copy.
        mat_sources.append({"carrier_obs": ir_doc["carrier_obs"]})
    for g in glyph_list:
        gm = g.get("material") if isinstance(g, dict) else None
        if isinstance(gm, dict):
            mat_sources.append(gm)
    material_out: dict[str, list[float]] = {}
    brush_names: Counter = Counter()
    for m in mat_sources:
        fm = m.get("fitted_material") if isinstance(m.get("fitted_material"), dict) else None
        sources = (m, fm) if (fm is not None and fm is not m) else (m,)
        for src in sources:
            if not isinstance(src, dict):
                continue
            for key, dst in (
                ("fitted_nib_angle_deg", "nib_angle_deg"),
                ("fitted_nib_ar", "nib_ar"),
                ("side_brush_ratio", "side_brush_ratio"),
                ("water_load", "water_load"),
                ("dry_edge_crispness", "dry_edge_crispness"),
                ("tip_ink", "tip_ink"),
                ("belly_ink", "belly_ink"),
                ("size_scale", "size_scale"),
            ):
                val = _finite(src.get(key))
                if val is not None:
                    material_out.setdefault(dst, []).append(val)
            if src.get("brush_name"):
                brush_names[str(src["brush_name"])] += 1.0
    obs["material"] = material_out
    obs["brush_names"] = dict(brush_names)

    # callig-ir/2.1: carrier degradation & continuous bristle physics with Laplace confidence
    carrier_obs_out: dict[str, Any] = {}
    bristle_out: dict[str, list[dict[str, float]]] = {}
    hair_kinds: Counter = Counter()
    for m in mat_sources:
        co = m.get("carrier_obs")
        if isinstance(co, dict) and not carrier_obs_out:
            deg = _finite(co.get("degradation_score"))
            carrier_obs_out = {
                "carrier_kind": str(co.get("carrier_kind") or "authentic_ink"),
                "degradation_score": float(deg) if deg is not None else 0.0,
                "tone_entropy": float(_finite(co.get("tone_entropy")) or 0.0),
                "boundary_step_ratio": float(_finite(co.get("boundary_step_ratio")) or 0.0),
                "stone_noise_ratio": float(_finite(co.get("stone_noise_ratio")) or 0.0),
            }
        bp = m.get("bristle_physics")
        if isinstance(bp, dict):
            if bp.get("inferred_hair_kind"):
                hair_kinds[str(bp["inferred_hair_kind"])] += 1.0
            for bkey in (
                "belly_radius_em",
                "stiffness",
                "rebound_speed",
                "split_threshold",
                "water_capacity_mul",
                "tip_sharpness",
                "depletion_scale",
                "paper_diffusivity_em2_s",
            ):
                entry = bp.get(bkey)
                if isinstance(entry, dict):
                    val = _finite(entry.get("value"))
                    se = _finite(entry.get("post_std", entry.get("std_err")))
                    cf = _finite(entry.get("confidence"))
                    if val is not None:
                        bristle_out.setdefault(bkey, []).append({
                            "value": float(val),
                            "std_err": float(se) if (se is not None and se > 1e-6) else 0.25,
                            "confidence": float(cf) if cf is not None else 0.5,
                        })
    if carrier_obs_out:
        obs["carrier_obs"] = carrier_obs_out
    if bristle_out:
        obs["bristle_physics"] = bristle_out
    if hair_kinds:
        obs["inferred_hair_kinds"] = dict(hair_kinds)

    kin_keys = (
        "pressure", "speed_em_s", "dwell_ms", "roll_deg", "z", "width_asymmetry",
        "accel_em_s2", "ink_deposition", "water_content", "feibai_ratio",
    )
    reservoir_out: dict[str, list[float]] = {
        "tip_ink_start": [], "tip_ink_end": [], "belly_ink_start": [], "water_load_start": [], "cum_flux_norm": [],
    }
    dip_resets = 0
    tip_micro_out: dict[str, list[float]] = {
        "protrusion_em": [], "apex_lateral_offset": [], "apex_sharpness": [],
        "cut_angle_deg": [], "bevel_flatness": [],
        "left_shoulder_bulge": [], "right_shoulder_bulge": [],
    }
    kin: dict[str, list[float]] = {k: [] for k in kin_keys}
    entry_c: Counter = Counter()
    exit_c: Counter = Counter()
    corner_c: Counter = Counter()
    conn_c: Counter = Counter()
    quality_metrics: list[dict[str, Any]] = []
    total_strokes = 0
    for g in glyph_list:
        q = g.get("quality") if isinstance(g, dict) else None
        if isinstance(q, dict):
            qm = q.get("metrics") if isinstance(q.get("metrics"), dict) else {}
            if qm:
                quality_metrics.append(qm)
        for st in (g.get("strokes") or []) if isinstance(g, dict) else []:
            if not isinstance(st, dict):
                continue
            total_strokes += 1
            for skey, dkey in (("opacity", "stroke_opacity"), ("water", "stroke_water"), ("dry_brush", "stroke_dry_brush")):
                sval = _finite(st.get(skey))
                if sval is not None:
                    material_out.setdefault(dkey, []).append(sval)
            _bump(entry_c, st.get("entry_style"))
            _bump(exit_c, st.get("exit_style"))
            _bump(corner_c, st.get("corner_style"))
            res = st.get("reservoir")
            if isinstance(res, dict):
                if bool(res.get("dip_reset_before")):
                    dip_resets += 1
                for rkey in ("tip_ink_start", "tip_ink_end", "belly_ink_start", "water_load_start", "cum_flux_norm"):
                    rv = _finite(res.get(rkey))
                    if rv is not None:
                        reservoir_out[rkey].append(rv)
            tips_obj = st.get("tips")
            if isinstance(tips_obj, dict):
                for side_k in ("entry_micro", "exit_micro"):
                    tm = tips_obj.get(side_k)
                    if isinstance(tm, dict):
                        for tkey, aliases in (
                            ("protrusion_em", ()),
                            ("apex_lateral_offset", ()),
                            ("apex_sharpness", ()),
                            ("cut_angle_deg", ()),
                            ("bevel_flatness", ()),
                            ("left_shoulder_bulge", ("shoulder_bulge_left",)),
                            ("right_shoulder_bulge", ("shoulder_bulge_right",)),
                        ):
                            raw_tv = tm.get(tkey)
                            if raw_tv is None:
                                for alias in aliases:
                                    if tm.get(alias) is not None:
                                        raw_tv = tm.get(alias)
                                        break
                            tv = _finite(raw_tv)
                            if tv is not None:
                                tip_micro_out[tkey].append(tv)
            conn = st.get("connection") if isinstance(st.get("connection"), dict) else {}
            _bump(conn_c, conn.get("from_prev"))
            _bump(conn_c, conn.get("to_next"))
            knots = (st.get("centerline") or {}).get("knots") or []
            for k in knots:
                if not isinstance(k, dict):
                    continue
                for key, out_key in (
                    ("pressure", "pressure"),
                    ("speed_em_s", "speed_em_s"),
                    ("dwell_ms", "dwell_ms"),
                    ("roll_deg", "roll_deg"),
                    ("z", "z"),
                    ("accel_em_s2", "accel_em_s2"),
                    ("ink_deposition", "ink_deposition"),
                    ("water_content", "water_content"),
                    ("feibai_ratio", "feibai_ratio"),
                ):
                    val = _finite(k.get(key))
                    if val is not None:
                        kin[out_key].append(val)
                wl, wr = _finite(k.get("width_left_em")), _finite(k.get("width_right_em"))
                if wl is not None and wr is not None and (wl + wr) > 1e-6:
                    kin["width_asymmetry"].append((wl - wr) / (wl + wr))
    obs["kinematics"] = kin
    if any(reservoir_out.values()):
        obs["reservoir"] = {**reservoir_out, "dip_resets": dip_resets}
    if any(tip_micro_out.values()):
        obs["tip_micro"] = tip_micro_out
    obs["stroke_count"] = total_strokes
    obs["styles"] = {
        "entry": dict(entry_c),
        "exit": dict(exit_c),
        "corner": dict(corner_c),
        "connection": dict(conn_c),
    }
    q_out: dict[str, float] = {}
    for key in ("soft_iou", "total_loss", "width_rel_err", "skeleton_dist_em", "edge_chamfer_em", "l1_fine"):
        vals = [_finite(m.get(key)) for m in quality_metrics]
        vals = [v for v in vals if v is not None]
        if vals:
            q_out[key] = float(np.mean(vals))
    if quality_metrics:
        topo = [1.0 if m.get("topology_ok") is True else 0.0 for m in quality_metrics]
        q_out["topology_ok_ratio"] = float(np.mean(topo))
    obs["quality"] = q_out
    return obs


def _collect_scalar(obs_list: list[dict[str, Any]], section: str, key: str) -> list[float]:
    vals: list[float] = []
    for o in obs_list:
        v = (o.get(section) or {}).get(key)
        if isinstance(v, list):
            vals.extend(float(x) for x in v if _finite(x) is not None)
        else:
            x = _finite(v)
            if x is not None:
                vals.append(x)
    return vals



def _precision_weighted_summary(
    entries: list[tuple[float, float, float, float]],
    *,
    carrier_sensitive: bool = False,
) -> dict[str, float]:
    """Inverse-variance precision-weighted aggregation across observations.

    Each entry is ``(value, std_err, confidence, gamma_rub)``.
    For material-sensitive parameters (water_capacity_mul, split_threshold,
    depletion_scale), stone-rubbing observations (high ``gamma_rub``) are
    strongly down-weighted so rubbings never dilute authentic-ink priors.
    """
    if not entries:
        return {}
    w_sum = 0.0
    wv_sum = 0.0
    conf_sum = 0.0
    vals: list[float] = []
    for raw_val, raw_se, raw_conf, raw_gamma in entries:
        val_f = _finite(raw_val)
        if val_f is None:
            continue
        se_f = _finite(raw_se)
        se = se_f if se_f is not None else 0.25
        conf_f = _finite(raw_conf)
        conf = conf_f if conf_f is not None else 0.5
        gamma_f = _finite(raw_gamma)
        gamma_rub = gamma_f if gamma_f is not None else 0.0
        inv_var = 1.0 / max(se * se, 1e-4)
        c_weight = max(0.02, min(1.0, conf))
        rub_factor = max(0.03, (1.0 - 0.90 * max(0.0, min(1.0, gamma_rub))) ** 2) if carrier_sensitive else max(0.20, 1.0 - 0.35 * max(0.0, min(1.0, gamma_rub)))
        w = inv_var * c_weight * rub_factor
        w_sum += w
        wv_sum += w * val_f
        conf_sum += c_weight * rub_factor
        vals.append(val_f)
    if not vals:
        return {}
    if w_sum <= 1e-9:
        mean_v = float(np.mean(vals))
        post_se = float(np.std(vals)) if len(vals) > 1 else 0.25
    else:
        mean_v = wv_sum / w_sum
        post_se = math.sqrt(1.0 / max(w_sum, 1e-6))
    return {
        "value": round(float(mean_v), 4),
        "std_err": round(float(post_se), 4),
        "median": round(float(np.median(vals)), 4),
        "n": len(vals),
        "effective_confidence": round(float(min(1.0, conf_sum / max(1.0, len(vals)))), 4),
    }


def aggregate_physics_observations(
    obs_list: Iterable[dict[str, Any]],
    *,
    master_id: str | None = None,
    script: str | None = None,
) -> dict[str, Any]:
    """Aggregate observations into a compact robust physics prior payload."""
    obs = [o for o in obs_list if isinstance(o, dict)]
    material: dict[str, Any] = {}
    for key in ("nib_angle_deg", "nib_ar", "side_brush_ratio", "water_load", "dry_edge_crispness", "tip_ink", "belly_ink", "size_scale", "stroke_opacity", "stroke_water", "stroke_dry_brush"):
        vals = _collect_scalar(obs, "material", key)
        if vals:
            material[key] = robust_summary(vals)
    brushes: Counter = Counter()
    for o in obs:
        for k, v in (o.get("brush_names") or {}).items():
            brushes[k] += float(v)
    if brushes:
        material["brush_names"] = _distribution(brushes)

    kinematics: dict[str, Any] = {}
    for key in ("pressure", "speed_em_s", "dwell_ms", "roll_deg", "z", "width_asymmetry", "accel_em_s2", "ink_deposition", "water_content", "feibai_ratio"):
        vals = _collect_scalar(obs, "kinematics", key)
        if vals:
            kinematics[key] = robust_summary(vals)

    styles: dict[str, Any] = {}
    for key in ("entry", "exit", "corner", "connection"):
        c: Counter = Counter()
        for o in obs:
            for name, count in ((o.get("styles") or {}).get(key) or {}).items():
                c[name] += float(count)
        if c:
            styles[key] = _distribution(c)

    quality: dict[str, Any] = {}
    for key in ("soft_iou", "total_loss", "width_rel_err", "skeleton_dist_em", "edge_chamfer_em", "l1_fine"):
        vals = [_finite((o.get("quality") or {}).get(key)) for o in obs]
        vals = [v for v in vals if v is not None]
        if vals:
            # Quality is a mean over fitted glyphs; robust stats still expose spread.
            quality[key] = robust_summary(vals)
    topo_vals = [_finite((o.get("quality") or {}).get("topology_ok_ratio")) for o in obs]
    topo_vals = [v for v in topo_vals if v is not None]
    if topo_vals:
        # topology_ok_ratio is already a 0..1 pass fraction; its mean is the master pass
        # ratio. A median over 6 observations collapses to 0 for 3/6 pass, so keep mean
        # explicit and only expose median/min/max as spread metadata.
        quality["topology_ok_ratio"] = {
            "mean": round(float(np.mean(topo_vals)), 4),
            "median": round(float(np.median(topo_vals)), 4),
            "min": round(float(np.min(topo_vals)), 4),
            "max": round(float(np.max(topo_vals)), 4),
            "n": len(topo_vals),
        }
    # Material hints use the same key names as Stage 2B morphology so request_builder can
    # feed them into yanshi's existing `material_bounds` consumption path.
    hints: dict[str, float] = {}
    for key, lo, hi in (
        ("water_load", 0.05, 1.0),
        ("dry_edge_crispness", 0.0, 1.0),
        ("tip_ink", 0.1, 1.0),
        ("belly_ink", 0.1, 1.0),
        ("size_scale", 0.4, 2.0),
    ):
        stat = material.get(key)
        if isinstance(stat, dict) and stat.get("n", 0) > 0:
            hints[key] = round(max(lo, min(hi, float(stat.get("median", 0.0)))), 4)
    # callig-ir/2.1: inverse-variance precision-weighted bristle physics & carrier summary
    extra_v21: dict[str, Any] = {}
    carrier_counts: Counter = Counter()
    gammas: list[float] = []
    for o in obs:
        co = o.get("carrier_obs")
        if isinstance(co, dict):
            _bump(carrier_counts, co.get("carrier_kind"))
            g = _finite(co.get("degradation_score"))
            if g is not None:
                gammas.append(g)
    if carrier_counts or gammas:
        extra_v21["carrier_summary"] = {
            "distribution": _distribution(carrier_counts),
            "mean_degradation_score": round(float(np.mean(gammas)), 4) if gammas else 0.0,
        }

    bristle_agg: dict[str, Any] = {}
    mat_sensitive = {"split_threshold", "water_capacity_mul", "depletion_scale"}
    for bkey in (
        "belly_radius_em", "stiffness", "rebound_speed", "split_threshold",
        "water_capacity_mul", "tip_sharpness", "depletion_scale", "paper_diffusivity_em2_s",
    ):
        entries: list[tuple[float, float, float, float]] = []
        for o in obs:
            g_rub = float(_finite((o.get("carrier_obs") or {}).get("degradation_score")) or 0.0)
            for e in ((o.get("bristle_physics") or {}).get(bkey) or []):
                if isinstance(e, dict):
                    val_f = _finite(e.get("value"))
                    if val_f is not None:
                        se_f = _finite(e.get("std_err"))
                        cf_f = _finite(e.get("confidence"))
                        entries.append((
                            val_f,
                            se_f if se_f is not None else 0.25,
                            cf_f if cf_f is not None else 0.5,
                            g_rub,
                        ))
        if entries:
            bristle_agg[bkey] = _precision_weighted_summary(
                entries, carrier_sensitive=(bkey in mat_sensitive)
            )
    hair_c: Counter = Counter()
    for o in obs:
        for hk, cnt in (o.get("inferred_hair_kinds") or {}).items():
            hair_c[hk] += float(cnt)
    if hair_c:
        bristle_agg["inferred_hair_kind"] = _distribution(hair_c)
    if bristle_agg:
        extra_v21["bristle_physics"] = bristle_agg

    tip_micro_agg: dict[str, Any] = {}
    for tkey in (
        "protrusion_em", "apex_lateral_offset", "apex_sharpness", "cut_angle_deg",
        "bevel_flatness", "left_shoulder_bulge", "right_shoulder_bulge",
    ):
        vals = _collect_scalar(obs, "tip_micro", tkey)
        if vals:
            tip_micro_agg[tkey] = robust_summary(vals)
    if tip_micro_agg:
        extra_v21["tip_micro"] = tip_micro_agg

    res_agg: dict[str, Any] = {}
    for rkey in ("tip_ink_start", "tip_ink_end", "belly_ink_start", "water_load_start", "cum_flux_norm"):
        vals = _collect_scalar(obs, "reservoir", rkey)
        if vals:
            res_agg[rkey] = robust_summary(vals)
    if res_agg:
        res_agg["total_dip_resets"] = int(sum(int((o.get("reservoir") or {}).get("dip_resets") or 0) for o in obs))
        extra_v21["reservoir"] = res_agg

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "master_id": master_id,
        "script": script,
        "sources": {
            "method": "yanshi-fit fit-plate",
            "sample_count": len(obs),
            "total_strokes": int(sum(int(o.get("stroke_count") or 0) for o in obs)),
            "sample_records": [o.get("record_id") for o in obs if o.get("record_id")],
            "sample_chars": [o.get("char") for o in obs if o.get("char")],
        },
        "material": material,
        "kinematics": kinematics,
        "styles": styles,
        "quality": quality,
        "material_hints": hints,
        **(extra_v21),
    }


def _load_style_pack(cfg: MoguConfig, master_id: str) -> tuple[Path, dict[str, Any]]:
    p = Path(cfg.paths.layer2_dir) / master_id / "style_pack.json"
    if not p.exists():
        raise FileNotFoundError(f"style_pack.json not found for master '{master_id}': {p}")
    return p, json.loads(p.read_text(encoding="utf-8"))


def _portable_prior_ref(prior_path: Path, sp_path: Path) -> str:
    """Prefer a relative ref (portable across machines); fall back to absolute if outside."""
    try:
        return str(Path(prior_path).resolve().relative_to(Path(sp_path).resolve().parent))
    except ValueError:
        return str(prior_path)


def _exemplar_records(db_path: Path, ids: list[str]) -> list[sqlite3.Row]:
    """Resolve exemplar ids (record_id or glyph_id) to corpus character + image rows."""
    if not ids:
        return []
    conn = _db_connect(Path(db_path))
    conn.row_factory = sqlite3.Row
    try:
        # First try direct corpus record IDs.
        sql = (
            "SELECT c.record_id, c.char, c.script, c.calligrapher, c.bbox_norm_json, c.dataset_id, im.local_relpath "
            "FROM corpus_characters c JOIN corpus_images im ON im.source_id = c.source_id "
            "WHERE c.record_id IN (%s)" % ",".join("?" for _ in ids)
        )
        rows = {r["record_id"]: r for r in conn.execute(sql, ids)}
        # Exemplar JSONL written by older style packs contains glyph_id; map via glyphs.source_plate_id.
        unresolved = [x for x in ids if x not in rows]
        if unresolved:
            try:
                gsql = "SELECT glyph_id, source_plate_id FROM glyphs WHERE glyph_id IN (%s)" % ",".join("?" for _ in unresolved)
                gmap = {r["glyph_id"]: r["source_plate_id"] for r in conn.execute(gsql, unresolved) if r["source_plate_id"]}
            except sqlite3.Error:
                gmap = {}
            rec_ids = sorted(set(gmap.values()))
            if rec_ids:
                sql2 = (
                    "SELECT c.record_id, c.char, c.script, c.calligrapher, c.bbox_norm_json, c.dataset_id, im.local_relpath "
                    "FROM corpus_characters c JOIN corpus_images im ON im.source_id = c.source_id "
                    "WHERE c.record_id IN (%s)" % ",".join("?" for _ in rec_ids)
                )
                for r in conn.execute(sql2, rec_ids):
                    rows[r["record_id"]] = r
                for gid, rid in gmap.items():
                    if rid in rows:
                        rows[gid] = rows[rid]
        return [rows[x] for x in ids if x in rows]
    finally:
        conn.close()


ADAPTIVE_EXEMPLAR_LIMITS = {
    "very_small": 6,
    "small": 7,
    "medium": 9,
    "large": 12,
}


def _style_pack_tier(style_pack: dict[str, Any]) -> str:
    tier = str(style_pack.get("sample_size_tier") or "").strip().lower()
    if not tier:
        ss = style_pack.get("sample_size")
        if isinstance(ss, dict):
            tier = str(ss.get("tier") or "").strip().lower()
    return tier


def effective_physics_exemplar_limit(style_pack: dict[str, Any], requested_limit: int) -> int:
    """Cap the requested exemplar count by the master's sample-size tier.

    Large masters get more exemplars (up to 12) for stable physics statistics,
    while genuinely small masters stay at 6 so low-support masters do not spend
    compute on noisy extra fits.  An explicit smaller request is always honored.
    """
    req = max(1, int(requested_limit))
    tier = _style_pack_tier(style_pack)
    cap = ADAPTIVE_EXEMPLAR_LIMITS.get(tier)
    if cap is None:
        return req
    return max(1, min(req, int(cap)))


def _fit_bin_token(fit_bin: str) -> str:
    p = Path(str(fit_bin))
    if not p.is_file():
        w = shutil.which(str(fit_bin))
        if w:
            p = Path(w)
    try:
        st = p.stat()
        return f"{p.resolve()}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return str(fit_bin)


def _exemplar_cache_path(
    out_root: Path,
    *,
    record_id: str,
    char: str,
    script: str,
    bbox_norm_json: str,
    image_path: Path,
    work_size: int,
    passes: int | None,
    fit_bin: str,
) -> tuple[Path, str]:
    try:
        st = image_path.stat()
        img_sig = f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        img_sig = "missing"
    payload = {
        "schema": "physics-exemplar-cache/1.0",
        "record_id": record_id,
        "char": char,
        "script": script,
        "bbox_norm_json": bbox_norm_json,
        "image_path": str(image_path),
        "image_sig": img_sig,
        "work_size": int(work_size),
        "passes": None if passes is None else int(passes),
        "fit_bin": _fit_bin_token(fit_bin),
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    path = out_root / "_exemplar_cache" / f"{safe_filename(record_id)}_{digest}.json"
    return path, digest


def physics_prior_input_fingerprint(
    record_ids: Iterable[str],
    *,
    limit: int,
    work_size: int,
    passes: int | None,
) -> str:
    """Stable hash of the selected exemplar list and fit options for idempotent skips."""
    payload = {
        "schema": SCHEMA_VERSION,
        "record_ids": [str(x) for x in record_ids],
        "limit": max(1, int(limit)),
        "work_size": int(work_size),
        "passes": None if passes is None else int(passes),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def build_physics_prior_for_style_pack(
    cfg: MoguConfig,
    *,
    master_id: str,
    db_path: str | Path,
    cache_dir: str | Path,
    limit: int = 12,
    write_style_pack: bool = False,
    fit_bin: str | None = None,
    work_size: int = 128,
    passes: int | None = 4,
    run_dir: str | Path | None = None,
    progress: bool = True,
    skip_fresh: bool = False,
) -> dict[str, Any]:
    """Fit representative master exemplars and write/embed ``physics_prior``."""
    sp_path, style_pack = _load_style_pack(cfg, master_id)
    requested_limit = max(1, int(limit))
    eff_limit = effective_physics_exemplar_limit(style_pack, requested_limit)
    sample_tier = _style_pack_tier(style_pack)
    exemplars = style_pack.get("exemplars") if isinstance(style_pack.get("exemplars"), list) else []
    record_ids = [str(e.get("record_id")) for e in exemplars if isinstance(e, dict) and e.get("record_id")][:eff_limit]
    # If embedded exemplars are absent, fall back to top scored glyphs in the pack dir.
    if not record_ids:
        ex_path = Path(cfg.paths.layer2_dir) / master_id / "exemplars.jsonl"
        if ex_path.exists():
            for line in ex_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        ex = json.loads(line)
                        gid = ex.get("record_id") or ex.get("glyph_id")
                        if gid:
                            record_ids.append(str(gid))
                    except Exception:
                        pass
        record_ids = record_ids[:eff_limit]
    fingerprint = physics_prior_input_fingerprint(
        record_ids, limit=eff_limit, work_size=work_size, passes=passes
    )
    if skip_fresh and write_style_pack and record_ids:
        existing = style_pack.get("physics_prior") if isinstance(style_pack, dict) else None
        prior_ref = str(style_pack.get("physics_prior_ref") or "")
        prior_disk_path: Path | None = None
        # Rebuilt style packs drop the embedded prior; reuse the on-disk prior if its
        # exemplar+options fingerprint still matches instead of re-running yanshi-fit.
        if not isinstance(existing, dict):
            candidates: list[Path] = []
            if prior_ref:
                p_ref = Path(prior_ref)
                candidates.append(p_ref if p_ref.is_absolute() else sp_path.parent / p_ref)
            candidates.append(Path(cfg.paths.layer2_dir) / master_id / "physics_prior_runs" / "physics_prior.json")
            for cand in candidates:
                if not cand.exists():
                    continue
                try:
                    loaded = json.loads(cand.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if isinstance(loaded, dict):
                    existing = loaded
                    prior_disk_path = cand
                    prior_ref = _portable_prior_ref(cand, sp_path)
                    break
        if isinstance(existing, dict):
            src = existing.get("sources") if isinstance(existing.get("sources"), dict) else {}
            if src.get("input_fingerprint") == fingerprint:
                embedded = style_pack.get("physics_prior")
                embedded_fresh = (
                    isinstance(embedded, dict)
                    and isinstance(embedded.get("sources"), dict)
                    and embedded["sources"].get("input_fingerprint") == fingerprint
                )
                if not embedded_fresh:
                    from mogu.ir.validate import validate_style_pack

                    sp_new = dict(style_pack)
                    sp_new["physics_prior"] = existing
                    if prior_disk_path is not None:
                        prior_ref = _portable_prior_ref(prior_disk_path, sp_path)
                    sp_new["physics_prior_ref"] = prior_ref
                    validate_style_pack(sp_new)
                    atomic_write_json(sp_path, sp_new)
                return {
                    "master_id": master_id,
                    "status": "skipped_fresh",
                    "skipped_fresh": True,
                    "reembedded": not embedded_fresh,
                    "prior_path": str(prior_disk_path) if prior_disk_path is not None else prior_ref,
                    "write_style_pack": True,
                    "sample_count": int(src.get("sample_count") or 0),
                    "failed_runs": 0,
                    "material_hints": existing.get("material_hints", {}),
                    "input_fingerprint": fingerprint,
                    "prior": existing,
                }
    rows = _exemplar_records(Path(db_path), record_ids)
    if not rows:
        raise ValueError(f"no exemplar records with images found for master '{master_id}' in {db_path}")
    cache = Path(cache_dir)
    out_root = Path(run_dir) if run_dir else (Path(cfg.paths.layer2_dir) / master_id / "physics_prior_runs")
    out_root.mkdir(parents=True, exist_ok=True)
    fit_bin = fit_bin or cfg.yanshi.fit_bin
    observations: list[dict[str, Any]] = []
    run_summaries: list[dict[str, Any]] = []
    cache_hits = 0
    for r in rows:
        rec = str(r["record_id"])
        entry: dict[str, Any] = {"record_id": rec, "char": r["char"], "script": r["script"], "status": "skipped"}
        img_path = cache / r["local_relpath"]
        cache_path, _cache_key = _exemplar_cache_path(
            out_root,
            record_id=rec,
            char=str(r["char"]),
            script=str(r["script"]),
            bbox_norm_json=str(r["bbox_norm_json"] or ""),
            image_path=img_path,
            work_size=work_size,
            passes=passes,
            fit_bin=fit_bin,
        )
        if cache_path.exists():
            try:
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                cached_obs = cached.get("observation") if isinstance(cached, dict) else None
                if isinstance(cached_obs, dict):
                    obs = cached_obs
                    observations.append(obs)
                    cache_hits += 1
                    entry.update({
                        "status": "ok",
                        "cache_hit": True,
                        "ir_path": "",
                        "material": {k: (v if not isinstance(v, list) else len(v)) for k, v in obs.get("material", {}).items()},
                        "stroke_count": obs.get("stroke_count", 0),
                    })
                    run_summaries.append(entry)
                    continue
            except (json.JSONDecodeError, OSError, TypeError, ValueError):
                pass
        gray = load_gray_image(img_path)
        if gray is None:
            entry["error"] = "image_missing"
            run_summaries.append(entry)
            continue
        try:
            bbox = json.loads(r["bbox_norm_json"]) if r["bbox_norm_json"] else None
        except (json.JSONDecodeError, TypeError):
            entry["error"] = "invalid_bbox"
            run_summaries.append(entry)
            continue
        crop, _clip, _meta = crop_with_bbox(gray, bbox)
        if crop is None or getattr(crop, "size", 0) == 0:
            entry["error"] = "crop_invalid"
            run_summaries.append(entry)
            continue
        crop_path = out_root / f"{safe_filename(str(rec))}_crop.png"
        Image.fromarray(crop).convert("RGB").save(crop_path)
        rdir = out_root / safe_filename(str(rec))
        if progress:
            print(
                f"[physics-prior] {master_id} {rec} {r['char']} ({r['script']})",
                file=sys.stderr,
                flush=True,
            )
        try:
            ir_doc = run_fit_plate(
                crop_path,
                str(r["char"]),
                str(r["script"]),
                rdir,
                fit_bin=fit_bin,
                work_size=work_size,
                passes=passes,
                master=r["calligrapher"] if "calligrapher" in r.keys() else master_id,
            )
        except (YanshiFitError, Exception) as exc:
            entry["error"] = f"{type(exc).__name__}: {exc}"[:300]
            run_summaries.append(entry)
            continue
        obs = extract_physics_observation(ir_doc, char=str(r["char"]), record_id=rec)
        observations.append(obs)
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(cache_path, {
                "schema_version": "physics-exemplar-cache/1.0",
                "cache_key": _cache_key,
                "observation": obs,
            })
        except Exception:
            pass
        entry.update({
            "status": "ok",
            "cache_hit": False,
            "ir_path": str(rdir / "plate_ir.json"),
            "material": {k: (v if not isinstance(v, list) else len(v)) for k, v in obs.get("material", {}).items()},
            "stroke_count": obs.get("stroke_count", 0),
        })
        run_summaries.append(entry)
    if not observations:
        raise ValueError(f"all yanshi-fit plate runs failed for master '{master_id}'")
    _scripts_list = style_pack.get("scripts") if isinstance(style_pack.get("scripts"), list) else []
    script = str(_scripts_list[0] if _scripts_list else style_pack.get("script", "kai"))
    prior = aggregate_physics_observations(observations, master_id=master_id, script=script)
    prior["sources"]["runs"] = run_summaries
    prior["sources"]["input_fingerprint"] = fingerprint
    prior["sources"]["fit_options"] = {
        "limit": eff_limit,
        "work_size": int(work_size),
        "passes": None if passes is None else int(passes),
    }
    prior["sources"]["exemplar_selection"] = {
        "sample_size_tier": sample_tier or None,
        "requested_limit": requested_limit,
        "effective_limit": eff_limit,
        "cache_hits": cache_hits,
    }
    prior_path = out_root / "physics_prior.json"
    atomic_write_json(prior_path, prior)
    if write_style_pack:
        sp_path, sp = _load_style_pack(cfg, master_id)
        sp["physics_prior"] = prior
        sp["physics_prior_ref"] = _portable_prior_ref(prior_path, sp_path)
        from mogu.ir.validate import validate_style_pack

        validate_style_pack(sp)
        atomic_write_json(sp_path, sp)
    return {
        "master_id": master_id,
        "status": "built",
        "skipped_fresh": False,
        "input_fingerprint": fingerprint,
        "prior_path": str(prior_path),
        "write_style_pack": bool(write_style_pack),
        "sample_count": len(observations),
        "cache_hits": cache_hits,
        "effective_limit": eff_limit,
        "sample_tier": sample_tier or None,
        "failed_runs": sum(1 for x in run_summaries if x.get("status") != "ok"),
        "material_hints": prior.get("material_hints", {}),
        "prior": prior,
    }


def build_physics_prior_job(payload: tuple[Any, ...]) -> dict[str, Any]:
    """Picklable per-master job for batch/parallel physics-prior builds."""
    (
        cfg,
        master_id,
        db_path,
        cache_dir,
        limit,
        write_style_pack,
        fit_bin,
        work_size,
        passes,
        skip_fresh,
        progress,
    ) = payload
    t0 = time.perf_counter()
    try:
        res = build_physics_prior_for_style_pack(
            cfg,
            master_id=str(master_id),
            db_path=db_path,
            cache_dir=cache_dir,
            limit=int(limit),
            write_style_pack=bool(write_style_pack),
            fit_bin=fit_bin,
            work_size=int(work_size),
            passes=passes,
            run_dir=None,
            progress=bool(progress),
            skip_fresh=bool(skip_fresh),
        )
        out = {k: v for k, v in res.items() if k != "prior"}
        out["ok"] = True
        out["master_id"] = str(master_id)
        out["elapsed_sec"] = round(time.perf_counter() - t0, 2)
        return out
    except Exception as exc:  # noqa: BLE001 - batch reports per-master failures without aborting
        return {
            "ok": False,
            "master_id": str(master_id),
            "status": "failed",
            "skipped_fresh": False,
            "error": f"{type(exc).__name__}: {exc}"[:400],
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }


def discover_physics_prior_masters(cfg: MoguConfig) -> list[str]:
    """Return master ids that currently have an L2 style_pack.json on disk."""
    root = Path(cfg.paths.layer2_dir)
    if not root.exists():
        return []
    return sorted(p.parent.name for p in root.glob("*/style_pack.json"))


def build_physics_prior_all_masters(
    cfg: MoguConfig,
    *,
    db_path: str | Path,
    cache_dir: str | Path,
    master_ids: Iterable[str] | None = None,
    limit: int = 12,
    write_style_pack: bool = True,
    fit_bin: str | None = None,
    work_size: int = 128,
    passes: int | None = 4,
    skip_fresh: bool = True,
    workers: int = 1,
    master_limit: int | None = None,
    progress: bool = False,
) -> dict[str, Any]:
    """Batch-sample and embed ``physics_prior`` for many/all L2 master style packs.

    Each master is isolated: one missing image cache or failed yanshi-fit run records an
    entry in ``errors`` and does not stop the remaining masters.  ``skip_fresh`` avoids
    re-running yanshi-fit when the embedded prior's exemplar+options fingerprint matches.
    """
    t0 = time.perf_counter()
    if master_ids is None:
        ids = discover_physics_prior_masters(cfg)
    else:
        ids = [str(x) for x in master_ids if str(x)]
    if master_limit is not None and int(master_limit) > 0:
        ids = ids[: int(master_limit)]
    effective_skip = bool(skip_fresh and write_style_pack)
    n_workers = max(1, int(workers or 1))
    payloads = [
        (
            cfg,
            mid,
            Path(db_path),
            Path(cache_dir),
            int(limit),
            bool(write_style_pack),
            fit_bin,
            int(work_size),
            passes,
            effective_skip,
            False,  # batch mode reports one progress line per master from the parent
        )
        for mid in ids
    ]
    results: list[dict[str, Any]] = []
    total = len(payloads)

    def _report(idx: int, res: dict[str, Any]) -> None:
        if not progress:
            return
        print(
            f"[physics-prior] {idx}/{total} {res.get('master_id', '')} "
            f"status={res.get('status', 'unknown')} elapsed={res.get('elapsed_sec', 0)}s",
            file=sys.stderr,
            flush=True,
        )

    if n_workers > 1 and len(payloads) > 1:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(max_workers=min(n_workers, len(payloads))) as pool:
            for idx, res in enumerate(pool.map(build_physics_prior_job, payloads, chunksize=1), start=1):
                results.append(res)
                _report(idx, res)
    else:
        for idx, payload in enumerate(payloads, start=1):
            res = build_physics_prior_job(payload)
            results.append(res)
            _report(idx, res)

    built_rows = [r for r in results if r.get("ok") and not r.get("skipped_fresh")]
    skipped_rows = [r for r in results if r.get("ok") and r.get("skipped_fresh")]
    errors = [
        {"master_id": r.get("master_id", ""), "error": r.get("error", "unknown")}
        for r in results
        if not r.get("ok")
    ]
    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "status": "built_all_physics_prior",
        "requested": len(ids),
        "built": len(built_rows),
        "skipped_fresh": len(skipped_rows),
        "failed": len(errors),
        "cache_hits": int(sum(int(r.get("cache_hits") or 0) for r in results if r.get("ok"))),
        "workers": n_workers,
        "skip_fresh": effective_skip,
        "elapsed_sec": elapsed,
        "masters_per_sec": round(len(built_rows) / max(0.001, elapsed), 2),
        "errors": errors[:50],
        "masters": [
            {k: v for k, v in r.items() if k != "ok"}
            for r in results
        ],
    }


DEFAULT_BRISTLE_PRIORS: dict[str, tuple[float, float]] = {
    "belly_radius_em": (0.048, 0.025),
    "stiffness": (0.52, 0.20),
    "rebound_speed": (0.58, 0.20),
    "split_threshold": (0.55, 0.22),
    "water_capacity_mul": (1.00, 0.30),
    "tip_sharpness": (0.68, 0.20),
    "depletion_scale": (0.85, 0.45),
    "paper_diffusivity_em2_s": (0.0012, 0.0008),
}


def aggregate_continuous_bristle_priors(
    glyph_irs: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Aggregate continuous bristle physics with net inverse-variance precision weighting.

    Uses ``delta_tau = max(0, post_prec - prior_prec) * confidence`` and strictly
    skips unobservable stone-rubbing observations (``confidence <= 0.03``) so
    authentic-ink physics priors are never diluted by rubbing samples.
    """
    aggregated: dict[str, dict[str, float]] = {}
    for key, (mu0, std0) in DEFAULT_BRISTLE_PRIORS.items():
        tau0 = 1.0 / max(std0 * std0, 1e-8)
        weighted_sum = tau0 * mu0
        total_precision = tau0
        eff_sample_weight = 0.0

        for ir in glyph_irs:
            if not isinstance(ir, dict):
                continue
            bp = (ir.get("material") or {}).get("bristle_physics") or {}
            item = bp.get(key)
            if not isinstance(item, dict):
                continue
            val = _finite(item.get("value"))
            if val is None:
                continue
            conf = float(_finite(item.get("confidence")) or 0.0)
            _pstd_f = _finite(item.get("post_std", item.get("std_err")))
            post_std = float(_pstd_f) if _pstd_f is not None else float(std0)
            if conf <= 0.03:
                continue

            post_prec = 1.0 / max(post_std * post_std, 1e-8)
            delta_tau = max(0.0, post_prec - tau0) * conf
            weighted_sum += delta_tau * val
            total_precision += delta_tau
            eff_sample_weight += conf

        post_mean = weighted_sum / total_precision
        post_std_agg = (1.0 / total_precision) ** 0.5
        aggregated[key] = {
            "mean": round(post_mean, 5),
            "std": round(post_std_agg, 5),
            "effective_samples": round(eff_sample_weight, 2),
        }
    return aggregated
