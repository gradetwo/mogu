"""Build yanshi-fit style_fit_request.json from L1 skeleton, L2 style pack, and retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.ir.canonical import canonical_sha256
from mogu.retrieve.index import retrieve_for_char
from mogu.ir.canonical import canonical_script
from mogu.compose.constraints import normalize_nib_ar
from mogu.compose.morphology_prior import build_morphology_prior, load_char_row


def load_skeleton_index(cfg: MoguConfig, script: str) -> tuple[dict[str, dict[str, Any]], str]:
    """Load the full L1 skeleton.jsonl into a char->row dict once for batch reuse."""
    cat = canonical_script(script)
    jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
    if not jsonl.exists():
        return {}, "missing"
    index: dict[str, dict[str, Any]] = {}
    version = "2.0.0"
    with jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ch = row.get("char")
            if ch:
                index[str(ch)] = row
                if row.get("version"):
                    version = str(row["version"])
    return index, version


_SKELETON_INDEX_CACHE: dict[Path, tuple[int, int, dict[str, dict[str, Any]], str]] = {}


def _find_skeleton_entry(cfg: MoguConfig, script: str, char: str) -> tuple[dict[str, Any] | None, str]:
    cat = canonical_script(script)
    jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
    if not jsonl.exists():
        return None, "missing"
    st = jsonl.stat()
    cached = _SKELETON_INDEX_CACHE.get(jsonl)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        idx, ver = cached[2], cached[3]
    else:
        idx, ver = load_skeleton_index(cfg, script)
        _SKELETON_INDEX_CACHE[jsonl] = (st.st_mtime_ns, st.st_size, idx, ver)
    row = idx.get(char)
    if row is not None:
        return row, str(row.get("version", ver))
    return None, ver


_STYLE_PACK_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _load_style_pack(cfg: MoguConfig, master_id: str) -> dict[str, Any] | None:
    sp_path = cfg.paths.layer2_dir / master_id / "style_pack.json"
    if not sp_path.exists():
        return None
    st = sp_path.stat()
    cached = _STYLE_PACK_CACHE.get(sp_path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    doc = json.loads(sp_path.read_text(encoding="utf-8"))
    if len(_STYLE_PACK_CACHE) >= 128:
        _STYLE_PACK_CACHE.clear()
    _STYLE_PACK_CACHE[sp_path] = (st.st_mtime_ns, st.st_size, doc)
    return doc




_YANSHI_SCRIPT_NAMES = {
    "kai": "kaishu",
    "kaishu": "kaishu",
    "xing": "xingshu",
    "xingshu": "xingshu",
    "running": "xingshu",
    "cao": "caoshu",
    "caoshu": "caoshu",
    "cursive": "caoshu",
    "li": "lishu",
    "lishu": "lishu",
    "clerical": "lishu",
    "zhuan": "zhuanshu",
    "zhuanshu": "zhuanshu",
    "seal": "zhuanshu",
}


def yanshi_script_name(script: str) -> str:
    """Map mogu canonical short script code to yanshi's full script name."""
    low = str(script or "kai").strip().lower()
    return _YANSHI_SCRIPT_NAMES.get(low, "kaishu")


def _robust_stat(raw: Any, *, fallback_n: int = 0) -> dict[str, Any]:
    """Convert a mogu robust_summary dict into yanshi RobustStat serde layout."""
    if not isinstance(raw, dict):
        return {
            "median": 0.0,
            "mad": 0.0,
            "q10": 0.0,
            "q90": 0.0,
            "sample_count": int(fallback_n),
            "rejected_outliers": 0,
            "n_eff": float(fallback_n),
        }
    median = raw.get("median", 0.0)
    mad = raw.get("mad", 0.0)
    q10 = raw.get("q10", median)
    q90 = raw.get("q90", median)
    sample_count = raw.get("sample_count", raw.get("n", fallback_n))
    n_eff = raw.get("n_eff", sample_count)
    try:
        sample_count = int(sample_count or 0)
    except (TypeError, ValueError):
        sample_count = 0
    return {
        "median": float(median or 0.0),
        "mad": float(mad or 0.0),
        "q10": float(q10 or 0.0),
        "q90": float(q90 or 0.0),
        "sample_count": sample_count,
        "rejected_outliers": int(raw.get("rejected_outliers", 0) or 0),
        "n_eff": float(n_eff or 0.0),
    }


def _dominant_label(raw: Any, default: str = "round") -> str:
    if isinstance(raw, dict) and raw:
        return str(max(raw.items(), key=lambda kv: float(kv[1] or 0.0))[0])
    if isinstance(raw, str) and raw:
        return raw
    return default


def _slot_id_from_key(key: Any, value: Any = None, fallback: int = 0) -> int:
    if isinstance(value, dict):
        for k in ("slot", "component_slot"):
            if k in value:
                try:
                    return int(value[k])
                except (TypeError, ValueError):
                    pass
    text = str(key)
    if "@" in text:
        suffix = text.rsplit("@", 1)[1]
        try:
            return int(suffix)
        except (TypeError, ValueError):
            text = suffix
    if text.isdigit():
        return int(text)
    low = text.lower()
    if low in ("left", "top", "outer", "single", "left_top", "左上"):
        return 0
    if low in ("right", "bottom", "inner", "right_bottom", "右下"):
        return 1
    if low in ("third", "middle", "center", "中"):
        return 2
    return int(fallback)


def convert_mogu_style_pack_to_yanshi_ir(
    style_pack: dict[str, Any] | None,
    *,
    master_id: str,
    script: str,
) -> dict[str, Any] | None:
    """Convert mogu L2 style_pack.json into a complete yanshi StylePackIr, or None if absent.

    The output matches yanshi's ``callig-style-pack/2.0`` (StylePackIr) serde schema exactly so
    ``yanshi-fit style-fit --request`` can deserialize it without lossy/unknown fields.
    """
    if not style_pack:
        return None
    sp = style_pack
    created = sp.get("created_from") or {}
    total_glyphs = int(created.get("total_glyphs", created.get("glyph_count", 0)) or 0)
    accepted_glyphs = int(created.get("accepted_glyphs", created.get("glyph_count", total_glyphs)) or 0)
    mat_section = sp.get("material") if isinstance(sp.get("material"), dict) else {}
    mat_med = mat_section.get("median") if isinstance(mat_section.get("median"), dict) else {}
    mat_dist = mat_section.get("distribution") if isinstance(mat_section.get("distribution"), dict) else {}
    mat_n_eff = float(mat_section.get("n_eff", 0.0) or 0.0)

    def _mf(key: str, default: float) -> float:
        v = mat_med.get(key, default)
        try:
            return float(v)
        except (TypeError, ValueError):
            return float(default)

    brush_name = _dominant_label(mat_dist.get("brush_name"), "maobi-jianhao")
    paper_kind = str(mat_med.get("paper_kind") or "xuan_half")
    material: dict[str, Any] = {
        "fitted_material": {
            "brush_name": brush_name,
            "paper_kind": paper_kind,
            "water_load": min(0.90, max(0.15, _mf("water_load", 0.45))),
            "dry_edge_crispness": min(1.0, max(0.0, _mf("dry_edge_crispness", 0.35))),
            "ink_floor_luma": min(1.0, max(0.0, _mf("ink_floor_luma", 0.0))),
            "tip_ink": min(1.0, max(0.25, _mf("tip_ink", 0.88))),
            "belly_ink": min(0.95, max(0.20, _mf("belly_ink", 0.72))),
            "size_scale": min(2.2, max(0.5, _mf("size_scale", 1.0))),
        },
        "fitted_nib_angle_deg": float(mat_med["fitted_nib_angle_deg"])
        if mat_med.get("fitted_nib_angle_deg") is not None
        else None,
        "fitted_nib_ar": normalize_nib_ar(float(mat_med["fitted_nib_ar"]))[0]
        if mat_med.get("fitted_nib_ar") is not None
        else None,
        "side_brush_ratio": min(1.0, max(0.0, _mf("side_brush_ratio", 0.0))),
        "confidence": min(1.0, max(0.0, mat_n_eff / (mat_n_eff + 3.0))) if mat_n_eff > 0 else 0.0,
    }

    tokens = sp.get("style_tokens") if isinstance(sp.get("style_tokens"), dict) else {}
    global_tokens = tokens.get("global") if isinstance(tokens.get("global"), dict) else {}
    by_kind = tokens.get("by_stroke_kind") if isinstance(tokens.get("by_stroke_kind"), dict) else {}
    stroke_kind_distributions: dict[str, Any] = {}
    for kind, raw in by_kind.items():
        if not isinstance(raw, dict):
            continue
        width_em = _robust_stat(raw.get("width_mean_em"))
        nib_angle = _robust_stat(raw.get("nib_angle_deg"))
        nib_ar = _robust_stat(raw.get("nib_ar"))
        stroke_kind_distributions[str(kind)] = {
            "kind": str(kind),
            "width_em": width_em,
            "length_em": _robust_stat(raw.get("length_em")),
            "nib_angle_deg": nib_angle,
            "nib_ar": nib_ar,
            "dominant_entry_style": _dominant_label(raw.get("entry_style"), "round"),
            "dominant_exit_style": _dominant_label(raw.get("exit_style"), "round"),
            "dominant_corner_style": _dominant_label(raw.get("corner_style"), "round"),
            "dominant_edge_mode": _dominant_label(raw.get("edge_mode"), "smooth"),
            "chord_angle_deg": _robust_stat(raw.get("chord_angle_deg")),
            "arc_chord_ratio": _robust_stat(raw.get("arc_chord_ratio")),
            "thick_thin_ratio": _robust_stat(raw.get("thick_thin_ratio")),
            "entry_width_ratio": _robust_stat(raw.get("entry_width_ratio")),
            "exit_width_ratio": _robust_stat(raw.get("exit_width_ratio")),
        }

    by_slot = tokens.get("by_component_slot") if isinstance(tokens.get("by_component_slot"), dict) else {}
    slot_distributions: dict[str, Any] = {}
    for idx, (key, raw) in enumerate(sorted(by_slot.items())):
        if not isinstance(raw, dict):
            continue
        slot = _slot_id_from_key(key, raw, fallback=idx)
        slot_distributions[str(slot)] = {
            "slot": slot,
            "stroke_count": _robust_stat(raw.get("stroke_count")),
            "width_ratio": _robust_stat(raw.get("width_ratio")),
            "height_ratio": _robust_stat(raw.get("height_ratio")),
            "center_x_em": _robust_stat(raw.get("center_x_em")),
            "center_y_em": _robust_stat(raw.get("center_y_em")),
        }

    radical_prototypes: list[dict[str, Any]] = []
    for idx, raw in enumerate(sp.get("radical_prototypes") or []):
        if not isinstance(raw, dict):
            continue
        centerlines = raw.get("canonical_centerlines_em")
        if not isinstance(centerlines, list) or not centerlines:
            continue
        widths = raw.get("canonical_widths_em")
        if not isinstance(widths, list):
            widths = []
        radical_prototypes.append(
            {
                "radical_key": str(raw.get("radical_key") or raw.get("radical") or raw.get("component_id") or f"rad_{idx}"),
                "component_slot": _slot_id_from_key(raw.get("component_slot", raw.get("slot", 0)), raw, fallback=idx),
                "sample_count": int(raw.get("sample_count", raw.get("n", 0)) or 0),
                "n_eff": float(raw.get("n_eff", 0.0) or 0.0),
                "mean_iou": float(raw.get("mean_iou", raw.get("mean_soft_iou", 0.0)) or 0.0),
                "stroke_kinds": [str(x) for x in (raw.get("stroke_kinds") or [])],
                "canonical_centerlines_em": [
                    [[float(p[0]), float(p[1])] for p in cl if isinstance(p, (list, tuple)) and len(p) >= 2]
                    for cl in centerlines
                    if isinstance(cl, list)
                ],
                "canonical_widths_em": [float(w) for w in widths],
            }
        )

    stroke_role_distributions: dict[str, Any] = {}
    raw_role_dists = sp.get("stroke_role_distributions")
    if isinstance(raw_role_dists, dict):
        for rkey, raw in raw_role_dists.items():
            if not isinstance(raw, dict):
                continue
            stroke_role_distributions[str(rkey)] = {
                "kind": str(raw.get("kind") or str(rkey).split(":", 1)[0]),
                "role": str(raw.get("role") or (str(rkey).split(":", 1)[1] if ":" in str(rkey) else "secondary")),
                "width_em": _robust_stat(raw.get("width_em")),
                "width_ratio": _robust_stat(raw.get("width_ratio")),
                "overhang_ratio": _robust_stat(raw.get("overhang_ratio")),
                "chord_angle_deg": _robust_stat(raw.get("chord_angle_deg")),
                "length_em": _robust_stat(raw.get("length_em")),
            }

    organ_prototypes: list[dict[str, Any]] = []
    for raw in sp.get("organ_bank") or sp.get("organ_prototypes") or []:
        if not isinstance(raw, dict):
            continue
        duv = raw.get("delta_uv") or []
        if not isinstance(duv, list) or not duv:
            continue
        organ_prototypes.append(
            {
                "organ_class": str(raw.get("organ_class") or "entry"),
                "stroke_kind": str(raw.get("stroke_kind") or "heng"),
                "style_label": str(raw.get("style_label") or "round"),
                "delta_uv": [[float(p[0]), float(p[1])] for p in duv if isinstance(p, (list, tuple)) and len(p) >= 2],
                "width_left_ratio": [float(x) for x in (raw.get("width_left_ratio") or [])],
                "width_right_ratio": [float(x) for x in (raw.get("width_right_ratio") or [])],
                "nib_angle_deg": float(raw.get("nib_angle_deg") or 45.0),
                "sample_count": int(raw.get("sample_count") or 1),
            }
        )

    arch_bowing_raw = sp.get("arch_bowing_coeff")
    arch_bowing_coeff = _robust_stat(arch_bowing_raw) if isinstance(arch_bowing_raw, dict) else None

    posture_cage_raw = sp.get("posture_cage")
    posture_cage = None
    if isinstance(posture_cage_raw, dict) and all(k in posture_cage_raw for k in ("tl", "tr", "br", "bl")):
        posture_cage = {
            "tl": [float(posture_cage_raw["tl"][0]), float(posture_cage_raw["tl"][1])],
            "tr": [float(posture_cage_raw["tr"][0]), float(posture_cage_raw["tr"][1])],
            "br": [float(posture_cage_raw["br"][0]), float(posture_cage_raw["br"][1])],
            "bl": [float(posture_cage_raw["bl"][0]), float(posture_cage_raw["bl"][1])],
            "top_bottom_ratio": float(posture_cage_raw.get("top_bottom_ratio", 1.0)),
            "left_right_taper": float(posture_cage_raw.get("left_right_taper", 1.0)),
            "global_tilt_deg": float(posture_cage_raw.get("global_tilt_deg", 0.0)),
            "sample_count": int(posture_cage_raw.get("sample_count", 0)),
        }

    n_eff = float(mat_n_eff or 0.0)
    return {
        "schema_version": "callig-style-pack/2.0",
        "style_id": f"{master_id}:{yanshi_script_name(script)}",
        "script": yanshi_script_name(script),
        "master": master_id,
        "source_plate_ids": [str(x) for x in (sp.get("source_plate_ids") or []) if x],
        "total_glyphs": total_glyphs,
        "accepted_glyphs": accepted_glyphs,
        "n_eff": n_eff,
        "zhonggong_ratio": _robust_stat(global_tokens.get("zhonggong_ratio")),
        "aspect_ratio": _robust_stat(global_tokens.get("aspect_ratio")),
        "ink_fill_ratio": _robust_stat(global_tokens.get("ink_fill_ratio")),
        "bbox_area_ratio": _robust_stat(global_tokens.get("bbox_area_ratio")),
        "material": material,
        "stroke_kind_distributions": stroke_kind_distributions,
        "slot_distributions": slot_distributions,
        "radical_prototypes": radical_prototypes,
        "stroke_role_distributions": stroke_role_distributions,
        "organ_prototypes": organ_prototypes,
        "arch_bowing_coeff": arch_bowing_coeff,
        "posture_cage": posture_cage,
        "warnings": [str(w) for w in (sp.get("warnings") or [])],
        "created_at": sp.get("created_at"),
        "input_files": [str(f) for f in (sp.get("input_files") or []) if f],
    }


def build_style_fit_request(
    cfg: MoguConfig,
    master_id: str,
    char: str,
    script: str,
    *,
    variant: str = "traditional",
    num_candidates: int = 3,
    allow_imitation: bool = False,
    skeleton_index: dict[str, dict[str, Any]] | None = None,
    skeleton_version_override: str | None = None,
    style_pack_doc: dict[str, Any] | None = None,
    seed: int | None = None,
    style_strength: float | None = 0.5,
    base_skeleton_ir: dict[str, Any] | None = None,
    generation_tier: str | None = None,
) -> dict[str, Any]:
    """Construct a deterministic style_fit_request.json payload."""
    tier_default_strength = {
        "tier2_borrowed_stylefit": 0.70,
        "tier3_l1_stylefit": 0.82,
        "tier4_canonical_stylefit": 0.90,
    }
    if generation_tier in tier_default_strength and style_strength is None:
        style_strength = tier_default_strength[generation_tier]
    if base_skeleton_ir is not None:
        ir_strokes = []
        for idx_s, st in enumerate(base_skeleton_ir.get("strokes") or []):
            pts = st.get("centerline_mean_em") or st.get("centerline_em") or st.get("pts") or []
            if len(pts) < 2:
                continue
            widths = st.get("widths_em") or []
            w_val = float(st.get("width_mean_em", st.get("width_em", (sum(widths) / len(widths) if widths else 26.0))))
            ir_strokes.append({
                "index": idx_s,
                "kind": str(st.get("kind") or "heng"),
                "slot": str(st.get("component_slot") or st.get("slot") or "body"),
                "n": 1,
                "centerline_mean_em": pts,
                "width_mean_em": w_val,
                "fallback": False,
            })
        skeleton_entry = {
            "char": char,
            "script": script,
            "strokes": ir_strokes,
            "version": str(skeleton_version_override or generation_tier or "base_ir/1.0"),
        }
        skeleton_version = str(skeleton_entry["version"])
    elif skeleton_index is not None:
        skeleton_entry = skeleton_index.get(char)
        skeleton_version = str(
            (skeleton_entry or {}).get("version") or skeleton_version_override or "2.0.0"
        )
    else:
        skeleton_entry, skeleton_version = _find_skeleton_entry(cfg, script, char)
    style_pack = style_pack_doc if style_pack_doc is not None else _load_style_pack(cfg, master_id)

    morphology_prior = build_morphology_prior(
        cfg, script=script, char=char, master_id=master_id
    )
    if skeleton_entry is None:
        # Fallback to Stage 3 corpus row (components/priors/morphology) when legacy L1
        # skeleton.jsonl has not been generated yet.
        stage3_row = load_char_row(cfg, script, char)
        if stage3_row:
            skeleton_entry = {
                k: v
                for k, v in stage3_row.items()
                if k in (
                    "char", "ids", "ids_operator", "components", "component_slots",
                    "stroke_count_prior", "stroke_order_priors", "proportion_stats",
                    "stroke_stats", "morphology_stats", "script_category", "source",
                    "exemplar_strokes",
                )
            }
            if skeleton_entry.get("exemplar_strokes"):
                # Yanshi's base skeleton contract uses ``strokes``; Stage 3 stores the
                # best exemplar's compact vector strokes under ``exemplar_strokes``.
                skeleton_entry["strokes"] = list(skeleton_entry["exemplar_strokes"])
            skeleton_entry["version"] = str(stage3_row.get("schema_version") or "corpus-stage3/1.0")
    elif morphology_prior:
        skeleton_entry = dict(skeleton_entry)
        skeleton_entry["morphology_stats"] = morphology_prior["metrics"]
        skeleton_entry["morphology_source"] = morphology_prior["sources"]

    chassis_rec = skeleton_entry or {
        "char": char,
        "ids_operator": "single",
        "components": [{"slot": "single", "radical": char}],
        "stroke_order_priors": [],
    }
    retrieval = retrieve_for_char(
        cfg,
        master_id=master_id,
        chassis_rec=chassis_rec,
        top_k=5,
        allow_imitation=allow_imitation,
        morphology_prior=morphology_prior,
        script=script,
    )

    sample_count = 0
    style_pack_version = "none"
    if style_pack:
        sample_count = int(style_pack.get("created_from", {}).get("glyph_count", 0))
        style_pack_version = str(style_pack.get("version", "unknown"))

    has_direct_radical = bool(retrieval.get("radical_available", False))
    small_sample = sample_count < cfg.gates.shrinkage_prior_strength

    weights = {
        "radical": 0.45 if has_direct_radical else 0.20,
        "stroke": 0.40 if small_sample else 0.30,
        "struct": 0.15 if small_sample else 0.30,
        "material": 0.15,
        "morphology": 0.18 if morphology_prior else 0.0,
    }
    total_w = sum(weights.values())
    weights = {k: round(v / total_w, 4) for k, v in weights.items()}

    # Downweight tokens with low identified_rate
    token_priors: dict[str, Any] = {}
    if style_pack:
        for k, v in style_pack.get("style_tokens", {}).items():
            if isinstance(v, dict):
                id_rate = float(v.get("identified_rate", 1.0))
                effective_weight = round(max(0.1, min(1.0, id_rate)), 4)
                token_priors[k] = {**v, "constraint_weight": effective_weight}

    # Material bounds (median ± 2 * MAD, never locked)
    material_bounds: dict[str, Any] = {}
    if style_pack and isinstance(style_pack.get("material"), dict):
        mat_raw = style_pack["material"]
        for k, v in mat_raw.items():
            if isinstance(v, dict) and "median" in v and isinstance(v["median"], (int, float)) and not isinstance(v["median"], bool):
                med = float(v["median"])
                raw_mad = v.get("mad", 0.1)
                mad = max(0.05, float(raw_mad) if isinstance(raw_mad, (int, float)) and not isinstance(raw_mad, bool) else 0.1)
                material_bounds[k] = {
                    "median": med,
                    "min": round(max(0.0, med - 2.0 * mad), 4),
                    "max": round(med + 2.0 * mad, 4),
                }
        nested_med = mat_raw.get("median")
        nested_mad = mat_raw.get("mad") if isinstance(mat_raw.get("mad"), dict) else {}
        if isinstance(nested_med, dict):
            for k, v in nested_med.items():
                if k in material_bounds or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                med = float(v)
                raw_mad = nested_mad.get(k, 0.1)
                mad = max(0.05, float(raw_mad) if isinstance(raw_mad, (int, float)) and not isinstance(raw_mad, bool) else 0.1)
                material_bounds[k] = {
                    "median": med,
                    "min": round(max(0.0, med - 2.0 * mad), 4),
                    "max": round(med + 2.0 * mad, 4),
                }

    # Explicit normalized multi-source prior blending (style_pack=0.45, morphology=0.25, physics=0.30).
    physics_prior = style_pack.get("physics_prior") if isinstance(style_pack, dict) else None
    morph_hints = (morphology_prior.get("material_hints") or {}) if isinstance(morphology_prior, dict) else {}
    phys_hints = (physics_prior.get("material_hints") or {}) if isinstance(physics_prior, dict) else {}
    all_mat_keys = list(dict.fromkeys([*material_bounds.keys(), *morph_hints.keys(), *phys_hints.keys()]))
    for k in all_mat_keys:
        hi_cap = 2.5 if k == "size_scale" else 1.0
        entries: list[tuple[str, float, float, float, float]] = []
        if k in material_bounds:
            b = material_bounds[k]
            pm = float(b.get("median", 0.0))
            entries.append(("style_pack", 0.45, pm, float(b.get("min", pm)), float(b.get("max", pm))))
        if k in morph_hints:
            fv = float(morph_hints[k])
            span = max(0.05, abs(fv) * 0.25)
            entries.append(("morphology_prior", 0.25, fv, max(0.0, fv - span), min(hi_cap, fv + span)))
        if k in phys_hints:
            fv = float(phys_hints[k])
            span = max(0.05, abs(fv) * 0.20)
            entries.append(("physics_prior", 0.30, fv, max(0.0, fv - span), min(hi_cap, fv + span)))
        if not entries:
            continue
        w_sum = sum(w for _, w, _, _, _ in entries)
        blended_med = sum(w * med for _, w, med, _, _ in entries) / w_sum
        blended_min = sum(w * lo for _, w, _, lo, _ in entries) / w_sum
        blended_max = sum(w * hi for _, w, _, _, hi in entries) / w_sum
        merged: dict[str, Any] = {
            "median": round(blended_med, 4),
            "min": round(min(blended_med, blended_min), 4),
            "max": round(max(blended_med, blended_max), 4),
            "source": entries[0][0] if len(entries) == 1 else ("blended_physics_prior" if any(s == "physics_prior" for s, _, _, _, _ in entries) else "blended_" + "+".join(s for s, _, _, _, _ in entries)),
        }
        for src_name, _, med, _, _ in entries:
            if src_name == "style_pack" and len(entries) > 1:
                merged["plate_median"] = round(med, 4)
            elif src_name == "morphology_prior" and len(entries) > 1:
                merged["morphology_median"] = round(med, 4)
            elif src_name == "physics_prior" and len(entries) > 1:
                merged["physics_median"] = round(med, 4)
        material_bounds[k] = merged

    yanshi_style_pack = convert_mogu_style_pack_to_yanshi_ir(style_pack, master_id=master_id, script=script)
    payload: dict[str, Any] = {
        "schema_version": "style-fit-request/1.0",
        "text": char,
        "master": master_id,
        "script": yanshi_script_name(script),
        "style_pack": yanshi_style_pack,
        "variant": variant,
        "num_candidates": num_candidates,
        "allow_imitation": allow_imitation,
        "provenance_versions": {
            "skeleton_version": skeleton_version,
            "skeleton_sha256": canonical_sha256(skeleton_entry or {}),
            "style_pack_version": style_pack_version,
            "style_pack_sha256": canonical_sha256(style_pack or {}),
            "yanshi_version": cfg.yanshi.version,
        },
        "weights": weights,
        "skeleton_prior": skeleton_entry or {},
        "token_priors": token_priors,
        "material_bounds": material_bounds,
        "retrieval": retrieval,
    }
    if isinstance(physics_prior, dict):
        phys_summary = {
            "schema_version": physics_prior.get("schema_version"),
            "source": (physics_prior.get("sources") or {}).get("method"),
            "sample_count": (physics_prior.get("sources") or {}).get("sample_count"),
            "material_hints": physics_prior.get("material_hints") or {},
            "nib_angle_deg": ((physics_prior.get("material") or {}).get("nib_angle_deg") or {}),
            "nib_ar": ((physics_prior.get("material") or {}).get("nib_ar") or {}),
            "pressure": ((physics_prior.get("kinematics") or {}).get("pressure") or {}),
            "speed_em_s": ((physics_prior.get("kinematics") or {}).get("speed_em_s") or {}),
        }
        if isinstance(payload.get("retrieval"), dict):
            payload["retrieval"]["physics_prior"] = phys_summary
    if morphology_prior:
        payload["morphology_prior"] = morphology_prior
    if seed is not None:
        payload["seed"] = int(seed)
    if style_strength is not None:
        payload["style_strength"] = round(float(style_strength), 3)
    if generation_tier is not None:
        # Store inside provenance_versions because yanshi-fit rejects unknown top-level fields.
        payload.setdefault("provenance_versions", {})["generation_tier"] = str(generation_tier)
    payload["request_sha256"] = canonical_sha256(payload)
    return payload
