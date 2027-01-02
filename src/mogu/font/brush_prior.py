"""Real-trace brush priors for synthetic L1 skeleton glyphs.

L1 category skeletons cover the full charset but their bridged GlyphIR strokes only
carry a uniform width and a centerline.  Even when a master style pack exists, the
static ``physics_prior`` path only fills terminal tips, so unseen/fallback glyphs
still ship flat monoline strokes.  This module derives a compact, data-backed brush
prior from the real corpus assets that already exist on disk:

* L2 ``style_tokens.by_stroke_kind`` for per-stroke-kind entry/exit style
  distributions and width/width-ratio measurements;
* L1 ``advanced_stats.by_stroke_kind`` for measured per-kind width profiles
  (``log_width_legendre``) and left/right asymmetry profiles
  (``asymmetry_legendre``);
* ``stroke_stats.json`` width fallbacks when no L2 style pack is available.

The prior is only applied to synthetic skeleton strokes (missing entry/exit style
with a flat width profile), never to authentic observed GlyphIRs.
"""

from __future__ import annotations

import json
import math
import zlib
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

# L1 skeleton kinds outside the canonical stroke-token vocabulary.
_KIND_ALIASES: dict[str, str] = {
    "heng": "heng",
    "shu": "shu",
    "pie": "pie",
    "na": "na",
    "dian": "dian",
    "ti": "ti",
    "zhe": "zhe",
    "wan": "zhe",
    "gou": "zhe",
    "heng_zhe": "zhe",
    "zhe_gou": "zhe",
    "heng_zhe_gou": "zhe",
    "shu_wan_gou": "zhe",
    "shu_gou": "zhe",
    "heng_gou": "zhe",
    "lian": "heng",
    "unknown": "shu",
}

_ENTRY_DOMAIN = {"lufeng", "cangfeng", "cantou", "zhufeng", "qiefeng", "xuanzhen", "chuilu"}
_EXIT_DOMAIN = {"chufeng", "huifeng", "chuilu", "xuanzhen", "yanwei", "zhuan_round", "dunbi", "qiefeng"}
# Normalise yanshi/Stage1/script-specific spellings into the canonical domains above.
# Shoujin scripts emit ``lu_feng`` / ``qie_feng`` / ``xuan_zhen`` / ``chu_feng`` with
# underscores and ``sharp_tip`` / ``needle_tip`` / ``oblique_cut_exposed`` geometry
# labels; missing these aliases silently fell back to script defaults.
_ENTRY_STYLE_ALIASES = {
    "heavy_press": "cangfeng", "tapered_light": "lufeng", "balanced": "cangfeng",
    "lu_feng": "lufeng", "qie_feng": "qiefeng", "xuan_zhen": "xuanzhen",
    "chu_feng": "lufeng", "cantou_bi": "cantou", "zhufeng_bi": "zhufeng",
    "sharp_tip": "lufeng", "needle_tip": "lufeng", "oblique_cut_exposed": "qiefeng",
    "heavy_pause_hook": "cangfeng", "tapered": "lufeng", "round": "cangfeng",
}
_EXIT_STYLE_ALIASES = {
    "heavy_press": "huifeng", "sharp_taper": "chufeng", "balanced": "huifeng",
    "lu_feng": "chufeng", "qie_feng": "qiefeng", "xuan_zhen": "xuanzhen",
    "chu_feng": "chufeng", "yan_wei": "yanwei",
    "sharp_tip": "chufeng", "needle_tip": "xuanzhen", "oblique_cut_exposed": "qiefeng",
    "heavy_pause_hook": "huifeng", "tapered": "chufeng", "round": "huifeng",
}

_SCRIPT_DEFAULT_ENTRY = {"kai": "cangfeng", "running": "lufeng", "cursive": "lufeng", "clerical": "cangfeng", "seal": "cangfeng", "shoujin": "lufeng"}
_SCRIPT_DEFAULT_EXIT = {"kai": "huifeng", "running": "chufeng", "cursive": "chufeng", "clerical": "huifeng", "seal": "huifeng", "shoujin": "chufeng"}

# Damping for higher-order Legendre terms: keeps the measured primary gesture while
# avoiding noisy interpolation ringing on 5-coefficient median profiles.
_LEGENDRE_DAMP = (1.0, 0.90, 0.70, 0.45, 0.30)


def _median(v: Any) -> float | None:
    if isinstance(v, dict):
        v = v.get("median")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _lookup_kind(mapping: Any, kind: str) -> Any:
    """Lookup a stroke-kind token across raw/canonical spellings (e.g. zhe_gou -> zhe)."""
    if not isinstance(mapping, dict):
        return None
    raw = str(kind or "").strip().lower()
    if raw in mapping and isinstance(mapping.get(raw), dict):
        return mapping.get(raw)
    canon = _KIND_ALIASES.get(raw, raw)
    if canon in mapping and isinstance(mapping.get(canon), dict):
        return mapping.get(canon)
    # Direct packs may only carry a non-canonical alias (e.g. ``zhe_gou``) when the
    # stroke kind itself is canonical ``zhe``; fall back to the first populated alias.
    for alias, target in _KIND_ALIASES.items():
        if target == canon and alias in mapping and isinstance(mapping.get(alias), dict):
            return mapping.get(alias)
    return None


def _style_dist(tok: dict[str, Any], field: str) -> dict[str, Any]:
    """Prefer the hierarchical Dirichlet posterior mean when available."""
    post = tok.get(f"{field}_posterior")
    if isinstance(post, dict):
        mean = post.get("mean")
        if isinstance(mean, dict) and mean:
            return mean
    dist = tok.get(field)
    return dist if isinstance(dist, dict) else {}


def load_style_pack_for_font(cfg: Any, master_id: str, script: str) -> dict[str, Any] | None:
    """Resolve a master style pack, aggregating same-script packs for category fonts.

    ``mogu font build --master unattributed_running`` has no per-master L2 directory;
    previously that silently left style_pack empty and fallback glyphs used hard-coded
    script constants.  Aggregate all real same-script style packs weighted by sample
    size so category fallback fonts consume measured corpus stylistics instead.
    """
    layer2 = Path(cfg.paths.layer2_dir)
    sc = str(script or "kai").strip().lower()
    direct = _load_json(layer2 / str(master_id) / "style_pack.json")
    if direct and (direct.get("style_tokens") or direct.get("physics_prior")):
        return direct
    packs: list[tuple[dict[str, Any], float]] = []
    if layer2.exists():
        for p in sorted(layer2.glob("*/style_pack.json")):
            d = _load_json(p)
            if not d:
                continue
            scripts = d.get("scripts")
            if isinstance(scripts, list) and scripts:
                if sc not in {str(s).strip().lower() for s in scripts}:
                    continue
            elif not str(d.get("master_id") or p.parent.name).lower().endswith(sc):
                continue
            ssize = d.get("sample_size")
            if isinstance(ssize, dict):
                ssize = ssize.get("effective_sample_size") or ssize.get("glyph_count")
            try:
                n = float(d.get("effective_sample_size") or ssize or 1.0)
            except (TypeError, ValueError):
                n = 1.0
            n = max(1.0, n) if math.isfinite(n) else 1.0
            packs.append((d, n))
    if not packs:
        return direct
    total = sum(n for _, n in packs)
    by_kind_out: dict[str, dict[str, Any]] = {}
    kind_acc: dict[str, dict[str, list[Any]]] = {}
    partial_acc: dict[str, list[float]] = {}
    global_acc: dict[str, list[tuple[float, float]]] = {}
    centroid_acc: list[tuple[list[float], float]] = []
    arch_acc: list[tuple[float, float]] = []
    for d, pack_w in packs:
        g = (d.get("style_tokens") or {}).get("global") if isinstance(d.get("style_tokens"), dict) else {}
        if isinstance(g, dict):
            for gk in ("aspect_ratio", "zhonggong_ratio", "ink_fill_ratio", "bbox_area_ratio"):
                gm = _median(g.get(gk))
                if gm is not None:
                    global_acc.setdefault(gk, []).append((gm, pack_w))
            oc = g.get("optical_centroid")
            oc_med = oc.get("median") if isinstance(oc, dict) else oc
            if (isinstance(oc_med, list) and len(oc_med) >= 2):
                try:
                    cx, cy = float(oc_med[0]), float(oc_med[1])
                    if math.isfinite(cx) and math.isfinite(cy):
                        centroid_acc.append(([cx, cy], pack_w))
                except (TypeError, ValueError):
                    pass
        _ab = _median(d.get("arch_bowing_coeff"))
        if _ab is not None and abs(_ab) <= 0.25:
            arch_acc.append((_ab, pack_w))
        pe = d.get("partial_evidence") if isinstance(d.get("partial_evidence"), dict) else {}
        mets = pe.get("metrics") if isinstance(pe.get("metrics"), dict) else {}
        for key in ("partial_dryness_mean", "partial_flying_silk_mean"):
            mv = mets.get(key)
            if not isinstance(mv, dict):
                continue
            try:
                mean = float(mv.get("mean"))
                neff = max(1.0, float(mv.get("n_eff") or mv.get("n") or 1.0))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(mean) or not 0.0 <= mean <= 1.0:
                continue
            acc_p = partial_acc.setdefault(key, [0.0, 0.0])
            acc_p[0] += mean * neff * pack_w
            acc_p[1] += neff * pack_w
    for d, n in packs:
        tokens = d.get("style_tokens") if isinstance(d.get("style_tokens"), dict) else {}
        by_kind = tokens.get("by_stroke_kind") if isinstance(tokens.get("by_stroke_kind"), dict) else {}
        for kind, tok in by_kind.items():
            if not isinstance(tok, dict):
                continue
            kind_key = _KIND_ALIASES.get(str(kind).strip().lower(), str(kind).strip().lower())
            acc = kind_acc.setdefault(
                kind_key,
                {
                    "w_entry": [], "w_exit": [], "width": [], "thick": [],
                    "ewr": [], "xwr": [], "dry": [], "silk": [], "face": [],
                    "face_abs": [], "corner": [], "edge": [], "nib_angle": [], "nib_ar": [],
                    "adv_logw": [], "adv_asym": [], "adv_curv": [],
                },
            )
            try:
                acc["n_total"] = acc.get("n_total", 0) + int(tok.get("n") or 0)
            except (TypeError, ValueError):
                pass
            w = n / total
            ent = _style_dist(tok, "entry_style")
            ext = _style_dist(tok, "exit_style")
            if ent:
                acc["w_entry"].append((ent, w))
            if ext:
                acc["w_exit"].append((ext, w))
            for field, key in (
                ("width_mean_em", "width"),
                ("thick_thin_ratio", "thick"),
                ("entry_width_ratio", "ewr"),
                ("exit_width_ratio", "xwr"),
                ("dryness_mean", "dry"),
                ("flying_silk_strength", "silk"),
                ("face_asymmetry_abs", "face_abs"),
                ("nib_angle_deg", "nib_angle"),
                ("nib_ar", "nib_ar"),
            ):
                raw_field = tok.get(field)
                if field in ("nib_angle_deg", "nib_ar") and isinstance(raw_field, dict):
                    if float(raw_field.get("identified_rate", 0.0) or 0.0) <= 0.0:
                        continue
                val = _median(raw_field)
                if val is not None:
                    if field == "nib_ar" and not (0.25 <= val <= 1.0):
                        continue
                    acc[key].append((val, w))
            for field, key in (("face_state", "face"), ("corner_style", "corner"), ("edge_mode", "edge")):
                dist = tok.get(field)
                if isinstance(dist, dict) and dist:
                    acc[key].append((dist, w))
            adv_map = (tokens.get("advanced") or {}).get("by_stroke_kind", {}) if isinstance(tokens.get("advanced"), dict) else {}
            adv_tok = _lookup_kind(adv_map, str(kind))
            if isinstance(adv_tok, dict):
                for adv_key, acc_key in (
                    ("log_width_legendre", "adv_logw"),
                    ("asymmetry_legendre", "adv_asym"),
                    ("curvature_legendre", "adv_curv"),
                ):
                    coeffs = _legendre_medians(adv_tok, adv_key)
                    if coeffs:
                        acc[acc_key].append((coeffs, w))
    for kind, acc in kind_acc.items():
        tok_out: dict[str, Any] = {"n": int(acc.get("n_total", 0) or 0)}
        for field, key in (("entry_style", "w_entry"), ("exit_style", "w_exit")):
            merged: dict[str, float] = {}
            for dist, w in acc[key]:
                for k, v in dist.items():
                    try:
                        fv = float(v)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fv):
                        merged[str(k)] = merged.get(str(k), 0.0) + fv * w
            if merged:
                s = sum(merged.values())
                tok_out[field] = {k: round(v / s, 4) for k, v in sorted(merged.items())} if s > 0 else merged
        for field, key in (
            ("width_mean_em", "width"),
            ("thick_thin_ratio", "thick"),
            ("entry_width_ratio", "ewr"),
            ("exit_width_ratio", "xwr"),
            ("dryness_mean", "dry"),
            ("flying_silk_strength", "silk"),
            ("face_asymmetry_abs", "face_abs"),
            ("nib_angle_deg", "nib_angle"),
            ("nib_ar", "nib_ar"),
        ):
            vals = acc[key]
            if vals:
                sw = sum(w for _, w in vals)
                med = sum(v * w for v, w in vals) / max(1e-9, sw)
                tok_out[field] = {"median": round(med, 4), "n": len(vals), "n_eff": round(sw * len(vals), 2)}
                if field in ("nib_angle_deg", "nib_ar"):
                    tok_out[field]["identified_rate"] = round(min(1.0, sw), 4)
        for field, key, valid in (
            ("face_state", "face", {"zhongfeng", "cefeng"}),
            ("corner_style", "corner", None),
            ("edge_mode", "edge", None),
        ):
            vals_dist = acc[key]
            if vals_dist:
                merged_face: dict[str, float] = {}
                for dist, w in vals_dist:
                    for lbl, prob in dist.items():
                        lbl_s = str(lbl).strip().lower()
                        if not lbl_s or (valid is not None and lbl_s not in valid):
                            continue
                        try:
                            fp = float(prob)
                        except (TypeError, ValueError):
                            continue
                        if math.isfinite(fp):
                            merged_face[lbl_s] = merged_face.get(lbl_s, 0.0) + max(0.0, fp) * w
                fs_sum = sum(merged_face.values())
                if fs_sum > 0:
                    tok_out[field] = {
                        k: round(v / fs_sum, 4) for k, v in sorted(merged_face.items())
                    }
        adv_out: dict[str, Any] = {}
        for src_key, out_key in (
            ("adv_logw", "log_width_legendre"),
            ("adv_asym", "asymmetry_legendre"),
            ("adv_curv", "curvature_legendre"),
        ):
            vals = acc[src_key]
            if vals:
                sw = sum(w for _, w in vals) or 1.0
                coef = [
                    round(sum(c[i] * w for c, w in vals) / sw, 5) for i in range(5)
                ]
                adv_out[out_key] = [
                    {"median": v, "n": len(vals), "n_eff": round(sw * len(vals), 2)}
                    for v in coef
                ]
        if adv_out:
            tok_out["_advanced"] = adv_out
        by_kind_out[kind] = tok_out
    global_out: dict[str, Any] = {}
    for gk, vals in global_acc.items():
        sw = sum(w for _, w in vals)
        if sw > 0:
            global_out[gk] = {
                "median": round(sum(v * w for v, w in vals) / sw, 4),
                "n": len(vals),
                "n_eff": round(sw * len(vals), 2),
            }
    if centroid_acc:
        sw = sum(w for _, w in centroid_acc)
        if sw > 0:
            global_out["optical_centroid"] = {
                "median": [
                    round(sum(v[0] * w for v, w in centroid_acc) / sw, 4),
                    round(sum(v[1] * w for v, w in centroid_acc) / sw, 4),
                ],
                "n": len(centroid_acc),
                "n_eff": round(sw * len(centroid_acc), 2),
            }
    adv_by_kind_out: dict[str, Any] = {}
    for kind, tok_out in list(by_kind_out.items()):
        adv_k = tok_out.pop("_advanced", None) if isinstance(tok_out, dict) else None
        if adv_k:
            adv_by_kind_out[kind] = adv_k
    style_tokens_out: dict[str, Any] = {"global": global_out, "by_stroke_kind": by_kind_out}
    if adv_by_kind_out:
        style_tokens_out["advanced"] = {"by_stroke_kind": adv_by_kind_out}
    out_pack: dict[str, Any] = {
        "schema_version": "aggregate-style-pack-for-font/1.0",
        "master_id": str(master_id),
        "scripts": [sc],
        "aggregated_master_count": len(packs),
        "style_tokens": style_tokens_out,
    }
    if arch_acc:
        _aw = sum(w for _, w in arch_acc) or 1.0
        out_pack["arch_bowing_coeff"] = {
            "median": round(sum(v * w for v, w in arch_acc) / _aw, 5),
            "n": len(arch_acc),
            "n_eff": round(_aw * len(arch_acc), 2),
            "source": "aggregate_packs",
        }
    if partial_acc:
        out_pack["partial_evidence"] = {
            "schema_version": "mogu-aggregate-partial/1.0",
            "metrics": {
                key: {"mean": round(vals[0] / max(1e-9, vals[1]), 4), "n": round(vals[1], 2)}
                for key, vals in partial_acc.items()
            },
        }
    return out_pack


def _legendre_medians(entry: dict[str, Any] | None, key: str) -> list[float]:
    """Extract 5 robust median Legendre coefficients from an L1/L2 advanced token."""
    if not isinstance(entry, dict):
        return []
    raw = entry.get(key)
    if not isinstance(raw, list) or len(raw) < 5:
        return []
    out: list[float] = []
    for item in raw[:5]:
        m = _median(item)
        if m is None:
            return []
        out.append(float(m))
    return out


def _canonicalize_style_dist(dist: dict[str, Any] | None, aliases: dict[str, str]) -> dict[str, Any]:
    """Fold L2 geometry-inferred labels into the canonical Stage1/outlines vocabulary."""
    if not isinstance(dist, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in dist.items():
        lbl = str(k).strip().lower()
        if not lbl:
            continue
        lbl = aliases.get(lbl, lbl)
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv > 0:
            out[lbl] = out.get(lbl, 0.0) + fv
    return out


def _dirichlet_choice(dist: dict[str, Any] | None, valid: set[str], default: str) -> str:
    if not isinstance(dist, dict):
        return default
    best_lbl: str | None = None
    best_p = -1.0
    for k, v in dist.items():
        lbl = str(k).strip().lower()
        if lbl not in valid:
            continue
        try:
            p = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(p) and p > best_p:
            best_p = p
            best_lbl = lbl
    return best_lbl or default


def _kind_prior(
    kind: str,
    style_pack: dict[str, Any] | None,
    advanced_by_kind: dict[str, Any],
    stroke_stats: dict[str, Any],
    script: str,
) -> dict[str, Any]:
    kind = str(kind or "unknown").strip().lower()
    token_kind = _KIND_ALIASES.get(kind, kind)
    tokens = (style_pack or {}).get("style_tokens") if isinstance(style_pack, dict) else {}
    by_kind = tokens.get("by_stroke_kind") if isinstance(tokens, dict) else {}
    tok = _lookup_kind(by_kind, kind)
    if tok is None:
        tok = _lookup_kind(by_kind, token_kind)
    tok = tok if isinstance(tok, dict) else {}
    adv = _lookup_kind(advanced_by_kind, token_kind)
    if adv is None:
        adv = _lookup_kind(advanced_by_kind, kind)
    adv = adv if isinstance(adv, dict) else {}
    st = _lookup_kind(stroke_stats, token_kind)
    if st is None:
        st = _lookup_kind(stroke_stats, kind)
    st = st if isinstance(st, dict) else {}
    entry_dist = _canonicalize_style_dist(_style_dist(tok, "entry_style"), _ENTRY_STYLE_ALIASES)
    if not entry_dist and isinstance(st.get("entry_style"), dict):
        entry_dist = _canonicalize_style_dist(st["entry_style"], _ENTRY_STYLE_ALIASES)
    exit_dist = _canonicalize_style_dist(_style_dist(tok, "exit_style"), _EXIT_STYLE_ALIASES)
    if not exit_dist and isinstance(st.get("exit_style"), dict):
        exit_dist = _canonicalize_style_dist(st["exit_style"], _EXIT_STYLE_ALIASES)
    entry_style = _dirichlet_choice(entry_dist, _ENTRY_DOMAIN, _SCRIPT_DEFAULT_ENTRY.get(script, "cangfeng"))
    exit_style = _dirichlet_choice(exit_dist, _EXIT_DOMAIN, _SCRIPT_DEFAULT_EXIT.get(script, "huifeng"))
    # Prefer the master-specific L2 advanced per-kind profiles; fall back to L1.
    adv_tokens = tokens.get("advanced") if isinstance(tokens, dict) else None
    l2_adv_kinds = adv_tokens.get("by_stroke_kind") if isinstance(adv_tokens, dict) else None
    l2_adv = _lookup_kind(l2_adv_kinds, token_kind)
    if l2_adv is None:
        l2_adv = _lookup_kind(l2_adv_kinds, kind)
    logw: list[float] = []
    asym: list[float] = []
    curv: list[float] = []
    for key, dest in (
        ("log_width_legendre", logw),
        ("asymmetry_legendre", asym),
        ("curvature_legendre", curv),
    ):
        coeffs = _legendre_medians(l2_adv if isinstance(l2_adv, dict) else None, key)
        if not coeffs:
            raw = adv.get(key)
            if isinstance(raw, list):
                for item in raw[:5]:
                    m = _median(item)
                    coeffs.append(float(m) if m is not None else 0.0)
        dest.extend(coeffs)
    arc_val = _median(tok.get("arc_chord_ratio"))
    if arc_val is None:
        arc_val = _median(st.get("arc_chord_ratio"))
    if arc_val is not None and not (1.0 <= arc_val <= 1.8):
        arc_val = None
    width_med = _median(tok.get("width_mean_em"))
    if width_med is None:
        width_med = _median(st.get("width_mean_em"))
    entry_wr = _median(tok.get("entry_width_ratio"))
    if entry_wr is None:
        entry_wr = _median(st.get("entry_width_ratio"))
    exit_wr = _median(tok.get("exit_width_ratio"))
    if exit_wr is None:
        exit_wr = _median(st.get("exit_width_ratio"))
    if entry_wr is not None and not (0.15 <= entry_wr <= 2.0):
        entry_wr = None
    if exit_wr is not None and not (0.15 <= exit_wr <= 2.0):
        exit_wr = None
    thick_thin = _median(tok.get("thick_thin_ratio"))
    if thick_thin is None:
        thick_thin = _median(st.get("thick_thin_ratio"))
    if thick_thin is not None and not (0.08 <= thick_thin <= 1.0):
        thick_thin = None
    return {
        "token_kind": token_kind,
        "entry_style": entry_style,
        "exit_style": exit_style,
        "entry_width_ratio": entry_wr,
        "exit_width_ratio": exit_wr,
        "thick_thin_ratio": thick_thin,
        "width_mean_em": width_med,
        "dryness_mean": _median(tok.get("dryness_mean")),
        "flying_silk_strength": _median(tok.get("flying_silk_strength")),
        "face_abs_asymmetry": _median(tok.get("face_asymmetry_abs")),
        "face_state": (
            ("cefeng" if float(tok["face_state"].get("cefeng", 0.0) or 0.0) > 0.5 else "zhongfeng")
            if isinstance(tok.get("face_state"), dict) and tok.get("face_state")
            else None
        ),
        "corner_style": _dirichlet_choice(
            (tok.get("corner_style") if isinstance(tok.get("corner_style"), dict) and tok.get("corner_style") else None)
            or (st.get("corner_style") if isinstance(st.get("corner_style"), dict) else None),
            {"round", "square_chisel", "auto", "zhuan_uniform"}, None,
        ),
        "edge_mode": _dirichlet_choice(
            (tok.get("edge_mode") if isinstance(tok.get("edge_mode"), dict) and tok.get("edge_mode") else None)
            or (st.get("edge_mode") if isinstance(st.get("edge_mode"), dict) else None),
            {"smooth", "rough", "crisp", "dry", "feathered"}, None,
        ),
        "nib_angle_deg": (
            _median(tok.get("nib_angle_deg"))
            if isinstance(tok.get("nib_angle_deg"), dict)
            and float(tok["nib_angle_deg"].get("identified_rate", 0.0) or 0.0) > 0.0
            else None
        ),
        "nib_ar": (
            _median(tok.get("nib_ar"))
            if isinstance(tok.get("nib_ar"), dict)
            and float(tok["nib_ar"].get("identified_rate", 0.0) or 0.0) > 0.0
            and 0.25 <= (_median(tok.get("nib_ar")) or 0.0) <= 1.0
            else None
        ),
        "logw": logw if len(logw) == 5 else [],
        "asym": asym if len(asym) == 5 else [],
        "curv": curv if len(curv) == 5 else [],
        "arc_chord_ratio": round(float(arc_val), 4) if arc_val is not None else None,
    }


def _fast_p10_p90(shape: np.ndarray) -> tuple[float, float]:
    """Equivalent to np.percentile(shape, 10/90) for 1-D float arrays, ~100x faster.

    Avoids numpy's generic quantile dispatch (issubdtype/ureduce overhead dominates
    for the tiny 8-64 element profiles reconstructed per stroke).  Uses the same
    sorted linear interpolation expression as numpy's ``_lerp`` implementation.
    """
    vals = shape.tolist()
    n = len(vals)
    if n == 1:
        return float(vals[0]), float(vals[0])
    vals.sort()

    def _q(p: float) -> float:
        vi = p * (n - 1)
        lo = int(math.floor(vi))
        if lo >= n - 1:
            return float(vals[n - 1])
        hi = lo + 1
        g = vi - lo
        a = vals[lo]
        b = vals[hi]
        diff = b - a
        # Match numpy's _lerp branch (t >= 0.5 uses b - diff*(1-t)).
        if g >= 0.5:
            return float(b - diff * (1.0 - g))
        return float(a + diff * g)

    return _q(0.10), _q(0.90)


def _match_thick_thin_contrast(shape: np.ndarray, target: float | None) -> np.ndarray:
    """Match p10/p90 width contrast to the measured L2/L1 thick-thin ratio.

    The Legendre median is heavily damped (and noisy higher orders are clipped), so
    the reconstructed profile was much flatter than the master's real strokes:
    e.g. running heng target 0.44 vs reconstructed 0.86, na 0.40 vs 0.95.  Rescale
    multiplicative deviations around the mean to the measured percentile ratio while
    preserving the profile mean width.
    """
    if target is None or shape.size < 5:
        return shape
    try:
        t = float(target)
    except (TypeError, ValueError):
        return shape
    if not math.isfinite(t) or not (0.08 <= t <= 1.0):
        return shape
    _p10, _p90 = _fast_p10_p90(shape)
    cur = float(_p10 / max(1e-9, _p90))
    if not math.isfinite(cur) or cur <= 1e-6:
        return shape
    cur = max(0.12, min(1.0, cur))
    if abs(cur - t) <= 0.03:
        return shape
    # log target / log current: >1 increases contrast, <1 flattens it.
    gamma = math.log(max(0.05, min(0.995, t))) / math.log(max(0.05, min(0.995, cur)))
    gamma = max(0.35, min(16.0, gamma))
    mean = max(1e-9, float(np.mean(shape)))
    rel = np.maximum(0.05, shape / mean)
    out = np.exp(gamma * np.log(rel))
    out = np.maximum(0.10, out)
    out *= mean / max(1e-9, float(np.mean(out)))
    return out


def _match_face_asymmetry(asym: np.ndarray, target: float | None) -> np.ndarray:
    """Rescale a reconstructed side-brush profile so its mean |asym| matches L2 ink stats."""
    if target is None:
        return asym
    try:
        t = float(target)
    except (TypeError, ValueError):
        return asym
    if not math.isfinite(t) or t <= 0.005:
        return asym
    t = max(0.0, min(0.85, t))
    cur = float(np.mean(np.abs(asym))) if asym.size else 0.0
    if cur <= 0.015:
        return asym
    factor = max(0.25, min(2.5, t / cur))
    if abs(factor - 1.0) <= 0.03:
        return asym
    return np.clip(asym * factor, -0.95, 0.95)


def derive_brush_prior(
    style_pack: dict[str, Any] | None,
    layer1_dir: str | Path,
    script: str,
) -> dict[str, Any]:
    """Build the final per-stroke-kind brush prior from L2 + L1 real statistics."""
    sc = str(script or "kai").strip().lower()
    l1 = Path(layer1_dir) / sc
    adv = _load_json(l1 / "advanced_stats.json") or {}
    sstats = _load_json(l1 / "stroke_stats.json") or {}
    adv_kinds = adv.get("by_stroke_kind") if isinstance(adv.get("by_stroke_kind"), dict) else {}
    sp_tokens = (style_pack or {}).get("style_tokens") if isinstance(style_pack, dict) else {}
    sp_kinds_raw = sp_tokens.get("by_stroke_kind") if isinstance(sp_tokens, dict) and isinstance(sp_tokens.get("by_stroke_kind"), dict) else {}
    sp_adv_raw = ((sp_tokens.get("advanced") or {}).get("by_stroke_kind")
                  if isinstance(sp_tokens, dict) and isinstance(sp_tokens.get("advanced"), dict) else {})
    sp_kinds = {_KIND_ALIASES.get(str(k).strip().lower(), str(k).strip().lower())
                for k in (*sp_kinds_raw.keys(), *(sp_adv_raw.keys() if isinstance(sp_adv_raw, dict) else ()))}
    kinds = sorted({*adv_kinds.keys(), *sstats.keys(), *sp_kinds, "dian", "heng", "pie", "na", "shu", "ti", "zhe"})
    by_kind: dict[str, Any] = {}
    for kind in kinds:
        by_kind[str(kind)] = _kind_prior(str(kind), style_pack, adv_kinds, sstats, sc)
    # Alias lookup so skeleton kinds (wan/gou/lian) reuse the mapped prior.
    resolved: dict[str, Any] = {}
    for alias, target in _KIND_ALIASES.items():
        if target in by_kind:
            resolved[alias] = by_kind[target]
    for alias in ("dian", "heng", "pie", "na", "shu", "ti", "zhe"):
        resolved.setdefault(alias, by_kind[alias])
    pe = style_pack.get("partial_evidence") if isinstance(style_pack, dict) and isinstance(style_pack.get("partial_evidence"), dict) else {}
    pmet = pe.get("metrics") if isinstance(pe.get("metrics"), dict) else {}
    dry_mean = None
    silk_mean = None
    for key in ("partial_dryness_mean", "dryness_mean"):
        mv = pmet.get(key)
        if isinstance(mv, dict):
            try:
                v = float(mv.get("mean"))
                if math.isfinite(v) and 0.0 <= v <= 1.0:
                    dry_mean = v
                    break
            except (TypeError, ValueError):
                pass
    for key in ("partial_flying_silk_mean", "flying_silk_strength"):
        mv = pmet.get(key)
        if isinstance(mv, dict):
            try:
                v = float(mv.get("mean"))
                if math.isfinite(v) and 0.0 <= v <= 1.0:
                    silk_mean = v
                    break
            except (TypeError, ValueError):
                pass
    # Fallback global dry/silk from the resolved per-kind priors when partial-glyph
    # evidence is absent (e.g. a master with only complete glyphs but measured
    # dryness/flying-silk fields).
    if dry_mean is None or silk_mean is None:
        uniq: dict[str, dict[str, Any]] = {}
        for kp in by_kind.values():
            if isinstance(kp, dict):
                uniq.setdefault(str(kp.get("token_kind") or "unknown"), kp)
        if uniq:
            dv = [float(kp["dryness_mean"]) for kp in uniq.values()
                  if isinstance(kp.get("dryness_mean"), (int, float)) and not isinstance(kp.get("dryness_mean"), bool)
                  and math.isfinite(float(kp["dryness_mean"]))]
            sv = [float(kp["flying_silk_strength"]) for kp in uniq.values()
                  if isinstance(kp.get("flying_silk_strength"), (int, float)) and not isinstance(kp.get("flying_silk_strength"), bool)
                  and math.isfinite(float(kp["flying_silk_strength"]))]
            if dry_mean is None and dv:
                dry_mean = sum(dv) / len(dv)
            if silk_mean is None and sv:
                silk_mean = sum(sv) / len(sv)
    arch_bowing_v = _median(style_pack.get("arch_bowing_coeff")) if isinstance(style_pack, dict) else None
    if arch_bowing_v is not None and abs(arch_bowing_v) > 0.25:
        arch_bowing_v = None
    return {
        "schema_version": "mogu-brush-prior/1.0",
        "script": sc,
        "arch_bowing": round(float(arch_bowing_v), 5) if arch_bowing_v is not None else None,
        "source": {
            "has_style_pack": bool(style_pack),
            "style_pack_master": (style_pack or {}).get("master_id") if isinstance(style_pack, dict) else None,
            "has_l1_advanced_stats": bool(adv_kinds),
            "has_l1_stroke_stats": bool(sstats),
            "dryness_mean": dry_mean,
            "flying_silk_mean": silk_mean,
        },
        "dryness_mean": dry_mean,
        "flying_silk_mean": silk_mean,
        "by_kind": resolved,
    }


def _legendre_basis(t: np.ndarray, degree: int = 4) -> list[np.ndarray]:
    x = 2.0 * t - 1.0
    basis = [np.ones_like(x), x]
    for k in range(2, degree + 1):
        basis.append(((2 * k - 1) * x * basis[-1] - (k - 1) * basis[-2]) / k)
    return basis[: degree + 1]


@lru_cache(maxsize=1024)
def _reconstruct_profile_cached(coeffs: tuple[float, ...], n: int, exp: bool) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)
    basis = _legendre_basis(t, 4)
    c = np.asarray(coeffs[:5], dtype=np.float64) * np.asarray(_LEGENDRE_DAMP, dtype=np.float64)
    val = np.zeros(n, dtype=np.float64)
    for k in range(5):
        val += (c[k] / float(2 * k + 1)) * basis[k]
    if exp:
        out = np.exp(np.clip(val, -0.75, 0.55))
    else:
        out = np.clip(val, -0.45, 0.45)
    out.setflags(write=False)
    return out


def _reconstruct_profile(coeffs: list[float], n: int, *, exp: bool) -> np.ndarray:
    if len(coeffs) < 5 or n < 2:
        # exp=True is a multiplicative width envelope (1.0 = neutral);
        # exp=False is a signed asymmetry profile (0.0 = centered).  Returning
        # ones for a missing asymmetry profile shifted every synthetic stroke
        # completely to the left edge.
        return np.ones(n, dtype=np.float64) if exp else np.zeros(n, dtype=np.float64)
    return _reconstruct_profile_cached(tuple(float(c) for c in coeffs[:5]), int(n), bool(exp))


def _is_synthetic_unstyled_stroke(st: dict[str, Any]) -> bool:
    if st.get("entry_style") and st.get("exit_style"):
        return False
    wl = st.get("width_left_em")
    wr = st.get("width_right_em")
    ws = st.get("widths_em")
    list_src = ws if isinstance(ws, list) and ws else None
    if list_src is None and isinstance(wl, list) and isinstance(wr, list) and wl and wr:
        m = min(len(wl), len(wr))
        list_src = [float(wl[i]) + float(wr[i]) for i in range(m)]
    if isinstance(list_src, list) and len(list_src) >= 2:
        try:
            vals = [float(v) for v in list_src]
            finite = [v for v in vals if v == v]
            if finite and (max(finite) - min(finite)) <= 1e-3:
                return True
        except (TypeError, ValueError):
            pass
    # Explicitly synthetic provenance still deserves measured brushwork even if a
    # prior pass wrote a placeholder width list.
    if st.get("entry_style") or st.get("exit_style"):
        return False
    return isinstance(ws, list) and len(ws) >= 2


def _arc_chord_ratio_of(pts: np.ndarray) -> float:
    if pts.ndim != 2 or pts.shape[0] < 2:
        return 1.0
    xs = pts[:, 0]
    ys = pts[:, 1]
    seg = np.hypot(xs[1:] - xs[:-1], ys[1:] - ys[:-1])
    length = float(seg.sum())
    chord = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0]))
    if chord <= 1e-6:
        return 1.0
    return max(1.0, length / chord)


def _curvature_prior_sign(coeffs: list[float]) -> float:
    """Sign of the measured mid-stroke curvature Legendre prior (-1/0/+1)."""
    if len(coeffs) < 5:
        return 0.0
    # Evaluate at the early-stroke quarter point (t=0.25 -> x=-0.5); at the exact
    # midpoint all odd Legendre terms vanish, so a tilted-curvature prior would be
    # misread as zero.  Basis values P_k(-0.5) for k=0..4:
    basis = (1.0, -0.5, -0.125, 0.4375, 0.2890625)
    acc = 0.0
    for k in range(5):
        acc += float(coeffs[k]) * float(_LEGENDRE_DAMP[k]) / float(2 * k + 1) * basis[k]
    if not math.isfinite(acc) or abs(acc) < 0.015:
        return 0.0
    return 1.0 if acc > 0.0 else -1.0


def _bow_centerline_to_arc_ratio(
    pts: np.ndarray,
    target_ratio: float | None,
    *,
    curvature_sign: float = 0.0,
    prefer_sign: float = 0.0,
    strength: float = 0.65,
    max_ratio: float = 1.35,
) -> tuple[np.ndarray, float | None]:
    """Bow a synthetic centerline toward the master's measured arc/chord ratio.

    Endpoints stay fixed and the bow direction follows the stroke's existing sag
    (or, when the canonical stroke is perfectly straight, the sign of the measured
    curvature Legendre prior).  Never straightens an already curvier stroke.
    """
    if pts.ndim != 2 or pts.shape[0] < 3 or target_ratio is None:
        return pts, None
    try:
        target = float(target_ratio)
    except (TypeError, ValueError):
        return pts, None
    if not math.isfinite(target) or target <= 1.0:
        return pts, None
    cur = _arc_chord_ratio_of(pts)
    if target <= cur + 0.008:
        return pts, None
    chord_vec = pts[-1] - pts[0]
    chord = float(np.hypot(chord_vec[0], chord_vec[1]))
    if chord <= 1e-6:
        return pts, None
    rel = pts - pts[0]
    cross = chord_vec[0] * rel[:, 1] - chord_vec[1] * rel[:, 0]
    sag = float(np.mean(cross)) / (chord * chord)
    if abs(sag) >= 0.008:
        sign = 1.0 if sag > 0.0 else -1.0
    elif abs(prefer_sign) > 0.0:
        # Master-level posture arch prior (内擫/外拓) directs vertical pillars.
        sign = 1.0 if prefer_sign > 0.0 else -1.0
    elif abs(curvature_sign) > 0.0:
        sign = 1.0 if curvature_sign > 0.0 else -1.0
    else:
        return pts, None
    target_eff = cur + strength * (min(target, cur * (1.0 + 0.35 * (max_ratio - 1.0) / 0.35), max_ratio) - cur)
    target_eff = min(float(target_eff), float(max_ratio))
    if target_eff <= cur + 0.004:
        return pts, None
    seg = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total <= 1e-6:
        return pts, None
    t = cum / total
    ux, uy = chord_vec[0] / chord, chord_vec[1] / chord
    perp = np.array([-uy, ux], dtype=np.float64)
    profile = 4.0 * t * (1.0 - t)

    def _build(amp: float) -> np.ndarray:
        return pts + (sign * amp * profile)[:, None] * perp[None, :]

    lo_a, hi_a = 0.0, 0.18 * chord
    if _arc_chord_ratio_of(_build(hi_a)) < target_eff:
        amp = hi_a
    else:
        for _ in range(18):
            mid = 0.5 * (lo_a + hi_a)
            if _arc_chord_ratio_of(_build(mid)) < target_eff:
                lo_a = mid
            else:
                hi_a = mid
        amp = 0.5 * (lo_a + hi_a)
    new_pts = _build(amp)
    new_pts[:, 0] = np.clip(new_pts[:, 0], 20.0, 980.0)
    new_pts[:, 1] = np.clip(new_pts[:, 1], 20.0, 980.0)
    return new_pts, _arc_chord_ratio_of(new_pts)


def apply_brush_prior_to_glyph_irs(
    glyph_irs: list[dict[str, Any]],
    prior: dict[str, Any] | None,
    allowed_chars: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Inject measured width/taper/asymmetry/terminal style into synthetic strokes.

    Only strokes that still look like bridged L1 skeletons (no entry/exit style and a
    flat width profile) are touched.  Real observed GlyphIRs already carry measured
    per-stroke brushwork and are copied through unchanged.
    """
    if not isinstance(prior, dict) or not prior.get("by_kind"):
        return glyph_irs
    by_kind = prior["by_kind"]
    out: list[dict[str, Any]] = []
    for ir in glyph_irs:
        if not isinstance(ir, dict):
            out.append(ir)
            continue
        if allowed_chars is not None and len(str(ir.get("char", ""))) == 1 and str(ir.get("char")) not in allowed_chars:
            out.append(ir)
            continue
        prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
        gen = str(prov.get("generated_from") or "")
        synthetic_ir = gen in ("mogu_l1_category_skeleton", "mogu_canonical_medians_fallback") or bool(prov.get("canonical_fallback"))
        strokes = ir.get("strokes")
        if not isinstance(strokes, list):
            out.append(ir)
            continue
        changed = False
        # Dry-brush (飞白) is an occasional per-stroke event, not applied to every
        # stroke. Use the measured global or per-kind dryness mean to pick a
        # deterministic fraction of strokes that carry dry bristle ribbons; the rest
        # stay clean so a page does not look uniformly hatched while the mean holds.
        dry_m_ir = prior.get("dryness_mean")
        silk_m_ir = prior.get("flying_silk_mean")
        try:
            dry_m_f = float(dry_m_ir) if dry_m_ir is not None else 0.0
        except (TypeError, ValueError):
            dry_m_f = 0.0
        try:
            silk_m_f = float(silk_m_ir) if silk_m_ir is not None else None
        except (TypeError, ValueError):
            silk_m_f = None
        if not math.isfinite(dry_m_f):
            dry_m_f = 0.0
        silk_valid = silk_m_f is not None and math.isfinite(silk_m_f)
        silk_v = max(0.0, min(1.0, silk_m_f)) if silk_valid else 0.0
        # Relative per-kind stroke weight prior.  Canonical/L1 skeletons carry
        # nearly uniform widths (or L1 medians), while a master's real L2 tokens
        # can be much thicker on heng/shu than pie/na/ti.  Target each kind's
        # measured width, then renormalize by total stroke length so the glyph's
        # overall ink weight is preserved (QA/ink-norm invariant) while relative
        # stroke weights follow the master pack rather than a monoline default.
        _target_width_by_stroke: dict[int, float] = {}
        _ink_weight_scale = 1.0
        if synthetic_ir:
            _raw_weight = 0.0
            _target_weight = 0.0
            for _st in strokes:
                if not isinstance(_st, dict) or not _is_synthetic_unstyled_stroke(_st):
                    continue
                _kind = str(_st.get("kind") or "unknown").strip().lower()
                _kp = _lookup_kind(by_kind, _kind) or by_kind.get("shu")
                if not isinstance(_kp, dict):
                    continue
                _ws = _st.get("widths_em")
                if not isinstance(_ws, list) or len(_ws) < 2:
                    _wl, _wr = _st.get("width_left_em"), _st.get("width_right_em")
                    if isinstance(_wl, list) and isinstance(_wr, list) and _wl and _wr:
                        _m = min(len(_wl), len(_wr))
                        _ws = [float(_wl[_i]) + float(_wr[_i]) for _i in range(_m)]
                if not isinstance(_ws, list) or len(_ws) < 2:
                    continue
                try:
                    _raw = float(np.mean(np.asarray(_ws, dtype=np.float64)))
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(_raw) or _raw <= 1e-6:
                    continue
                _tw = _raw
                try:
                    _tw_raw = _kp.get("width_mean_em")
                    if _tw_raw is not None:
                        _tw_f = float(_tw_raw)
                        if math.isfinite(_tw_f) and 8.0 <= _tw_f <= 220.0:
                            _tw = _tw_f
                except (TypeError, ValueError):
                    pass
                _target_width_by_stroke[id(_st)] = _tw
                _pts = _st.get("centerline_em") or _st.get("centerline") or []
                _length = 0.0
                if isinstance(_pts, list) and len(_pts) >= 2:
                    for _a, _b in zip(_pts, _pts[1:]):
                        try:
                            _length += math.hypot(float(_b[0]) - float(_a[0]), float(_b[1]) - float(_a[1]))
                        except (TypeError, ValueError, IndexError):
                            continue
                if _length <= 1e-6:
                    _length = 100.0
                _raw_weight += _raw * _length
                _target_weight += _tw * _length
            if _raw_weight > 1e-6 and _target_weight > 1e-6:
                _ink_weight_scale = max(0.5, min(2.0, _raw_weight / _target_weight))
        _glyph_xs = [
            float(p[0])
            for _st in strokes if isinstance(_st, dict)
            for p in (_st.get("centerline_em") or _st.get("centerline_mean_em") or _st.get("centerline") or [])
            if isinstance(p, (list, tuple)) and len(p) >= 2
        ]
        _glyph_cx = 0.5 * (min(_glyph_xs) + max(_glyph_xs)) if _glyph_xs else 500.0
        _arch_bow_v = prior.get("arch_bowing")
        try:
            _arch_bow = float(_arch_bow_v) if _arch_bow_v is not None else 0.0
        except (TypeError, ValueError):
            _arch_bow = 0.0
        if not math.isfinite(_arch_bow):
            _arch_bow = 0.0
        new_strokes: list[dict[str, Any]] = []
        for stroke_idx, st in enumerate(strokes):
            # Gate by provenance as well as stroke shape: a real observed stroke that
            # happens to lack style tags or has a flat width profile must never be
            # overwritten by synthetic L2 priors.
            if not synthetic_ir or not isinstance(st, dict) or not _is_synthetic_unstyled_stroke(st):
                new_strokes.append(st)
                continue
            kind = str(st.get("kind") or "unknown").strip().lower()
            kp = _lookup_kind(by_kind, kind) or by_kind.get("shu")
            if not isinstance(kp, dict):
                new_strokes.append(st)
                continue
            wsrc = st.get("widths_em")
            if not isinstance(wsrc, list) or len(wsrc) < 2:
                wl0, wr0 = st.get("width_left_em"), st.get("width_right_em")
                if isinstance(wl0, list) and isinstance(wr0, list) and wl0 and wr0:
                    m = min(len(wl0), len(wr0))
                    wsrc = [float(wl0[i]) + float(wr0[i]) for i in range(m)]
            if not isinstance(wsrc, list) or len(wsrc) < 2:
                new_strokes.append(st)
                continue
            try:
                base = np.asarray(wsrc, dtype=np.float64)
            except (TypeError, ValueError):
                new_strokes.append(st)
                continue
            if base.size < 2 or not np.all(np.isfinite(base)):
                new_strokes.append(st)
                continue
            pts = st.get("centerline_em") or st.get("centerline_mean_em") or st.get("centerline") or []
            n = len(pts) if isinstance(pts, list) and len(pts) >= 2 else int(base.size)
            n = max(2, min(n, 64))
            if base.size != n:
                base = np.interp(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, base.size), base)
            shape = _reconstruct_profile(kp.get("logw") or [], n, exp=True)
            shape = np.maximum(0.15, shape)
            shape = shape / max(1e-9, float(np.mean(shape)))
            shape = _match_thick_thin_contrast(shape, kp.get("thick_thin_ratio"))
            shape = shape / max(1e-9, float(np.mean(shape)))
            total = base * shape
            # Preserve stroke mean width so glyph ink weight stays within QA gates.
            mean_base = float(np.mean(base))
            total *= mean_base / max(1e-9, float(np.mean(total)))
            # Apply measured L2 per-kind terminal width ratios (entry/exit relative
            # to stroke mean width).  L1 category log-width shapes are often nearly
            # flat (e.g. running heng ~0.97..1.03), while the master's real strokes
            # have strong terminal taper (ti exit ~0.61, heng exit ~0.76).  This
            # correction keeps the stroke mean width (and ink coverage) unchanged.
            cur_mean = max(1e-9, float(np.mean(total)))
            t_lin = np.linspace(0.0, 1.0, n)
            env = np.ones(n, dtype=np.float64)
            for _ratio_raw, _at_start in (
                (kp.get("entry_width_ratio"), True),
                (kp.get("exit_width_ratio"), False),
            ):
                try:
                    _ratio = float(_ratio_raw) if _ratio_raw is not None else None
                except (TypeError, ValueError):
                    _ratio = None
                if _ratio is None or not math.isfinite(_ratio) or not (0.15 <= _ratio <= 2.0):
                    continue
                idx = 0 if _at_start else n - 1
                cur_ratio = float(total[idx]) / cur_mean
                if cur_ratio <= 1e-3:
                    continue
                factor = max(0.65, min(1.5, _ratio / cur_ratio))
                d = t_lin if _at_start else (1.0 - t_lin)
                env *= 1.0 + (factor - 1.0) * np.exp(-np.square(d / 0.20))
            if not np.allclose(env, 1.0):
                total = total * env
                total *= mean_base / max(1e-9, float(np.mean(total)))
            _tw_target = _target_width_by_stroke.get(id(st))
            if _tw_target is not None and _tw_target > 0.0:
                _cur_w = max(1e-9, float(np.mean(total)))
                _ratio_w = max(0.35, min(2.8, (_tw_target * _ink_weight_scale) / _cur_w))
                if abs(_ratio_w - 1.0) > 1e-3:
                    total = total * _ratio_w
            total = np.maximum(1.5, total)
            asym = _reconstruct_profile(kp.get("asym") or [], n, exp=False)
            asym = _match_face_asymmetry(asym, kp.get("face_abs_asymmetry"))
            wl = total * (1.0 + asym) * 0.5
            wr = total * (1.0 - asym) * 0.5
            wl = np.maximum(1.0, wl)
            wr = np.maximum(1.0, wr)
            new_st = dict(st)
            # Centerline curvature / arc-chord prior: L1/canonical skeletons are
            # nearly straight or bear another script's bow.  Consume the master's
            # measured arc_chord_ratio (bounded, endpoint-preserving) and use the
            # curvature Legendre prior as the orientation prior for straight strokes.
            _curv_sign = _curvature_prior_sign(kp.get("curv") or [])
            _arc_tgt = kp.get("arc_chord_ratio")
            if _arc_tgt is not None and isinstance(pts, list) and len(pts) >= 3:
                _cl_key = (
                    "centerline_em"
                    if "centerline_em" in st
                    else ("centerline_mean_em" if "centerline_mean_em" in st else "centerline")
                )
                try:
                    _cl_arr = np.asarray(pts, dtype=np.float64)
                    if _cl_arr.ndim == 2 and _cl_arr.shape[0] >= 3 and _cl_arr.shape[1] >= 2:
                        _arc_before = _arc_chord_ratio_of(_cl_arr[:, :2])
                        _prefer_sign = 0.0
                        if abs(_arch_bow) >= 0.002 and _cl_arr.shape[0] >= 3:
                            _dx_c = float(_cl_arr[-1, 0] - _cl_arr[0, 0])
                            _dy_c = float(_cl_arr[-1, 1] - _cl_arr[0, 1])
                            if abs(_dy_c) > abs(_dx_c) * 1.2 and abs(_dy_c) > 20.0:
                                _stroke_cx = float(np.mean(_cl_arr[:, 0]))
                                _side = 1.0 if _stroke_cx >= _glyph_cx else -1.0
                                _want_x = _side * (1.0 if _arch_bow > 0.0 else -1.0)
                                _uy = _dy_c / max(1e-9, math.hypot(_dx_c, _dy_c))
                                _prefer_sign = 1.0 if (-_want_x * _uy) >= 0.0 else -1.0
                        _cl_bowed, _arc_after = _bow_centerline_to_arc_ratio(
                            _cl_arr[:, :2], _arc_tgt, curvature_sign=_curv_sign, prefer_sign=_prefer_sign,
                        )
                        if _arc_after is not None:
                            new_st[_cl_key] = [
                                [round(float(x), 2), round(float(y), 2)] for x, y in _cl_bowed
                            ]
                            new_st["arc_chord_ratio_before"] = round(float(_arc_before), 4)
                            new_st["arc_chord_ratio_after"] = round(float(_arc_after), 4)
                            new_st["arc_chord_prior"] = round(float(_arc_tgt), 4)
                            if _curv_sign != 0.0:
                                new_st["curvature_prior_sign"] = int(_curv_sign)
                            if _prefer_sign != 0.0:
                                new_st["arch_bowing_prior"] = round(float(_arch_bow), 5)
                                new_st["arch_bowing_sign"] = int(_prefer_sign)
                except (TypeError, ValueError):
                    pass
            new_st["widths_em"] = [round(float(v), 2) for v in total]
            new_st["width_left_em"] = [round(float(v), 2) for v in wl]
            new_st["width_right_em"] = [round(float(v), 2) for v in wr]
            new_st["width_mean_em"] = round(float(np.mean(total)), 2)
            # Normalised pressure envelope consumed by outlines/chisel pressure terms.
            press = total / max(1e-9, float(np.mean(total)))
            # Keep schema-valid [0, 1] pressure envelope (bridge/outlines interpret
            # relative width strength; >1 previously caused GlyphIR schema failures).
            new_st["pressure_profile"] = [round(float(v), 3) for v in np.clip(0.5 * press, 0.15, 1.0)]
            if not new_st.get("entry_style"):
                new_st["entry_style"] = kp.get("entry_style") or "cangfeng"
            if not new_st.get("exit_style"):
                new_st["exit_style"] = kp.get("exit_style") or "huifeng"
            if kp.get("entry_width_ratio") is not None and new_st.get("entry_width_ratio") is None:
                new_st["entry_width_ratio"] = round(float(kp["entry_width_ratio"]), 3)
            if kp.get("exit_width_ratio") is not None and new_st.get("exit_width_ratio") is None:
                new_st["exit_width_ratio"] = round(float(kp["exit_width_ratio"]), 3)
            face_state = kp.get("face_state") or ("cefeng" if float(np.mean(np.abs(asym))) > 0.10 else "zhongfeng")
            new_st["face_state"] = face_state
            new_st["face_asymmetry"] = round(float(np.mean(asym)), 4)
            new_st["face_abs_asymmetry"] = round(float(np.mean(np.abs(asym))), 4)
            if kp.get("corner_style") and not new_st.get("corner_style"):
                new_st["corner_style"] = str(kp["corner_style"])
            if kp.get("edge_mode") and not new_st.get("edge_mode"):
                new_st["edge_mode"] = str(kp["edge_mode"])
            if kp.get("nib_angle_deg") is not None and new_st.get("nib_angle_deg") is None:
                try:
                    na = float(kp["nib_angle_deg"])
                    if math.isfinite(na):
                        new_st["nib_angle_deg"] = round(na, 2)
                except (TypeError, ValueError):
                    pass
            if kp.get("nib_ar") is not None and new_st.get("nib_ar") is None:
                try:
                    nar = float(kp["nib_ar"])
                    if math.isfinite(nar) and 0.25 <= nar <= 1.0:
                        new_st["nib_ar"] = round(nar, 4)
                except (TypeError, ValueError):
                    pass
            # Outline-level profiles consumed by font/outlines.py (dry-brush bristle
            # ribbons & side-brush flattening). Previously only scalar face_asymmetry
            # was injected, leaving these profile channels at defaults on fallback IRs.
            new_st["brush_face_profile"] = [round(float(max(-1.0, min(1.0, v))), 4) for v in asym]
            _nib_ar_v = new_st.get("nib_ar")
            _nib_flat_base = (
                max(0.0, min(1.0, 1.0 - float(_nib_ar_v)))
                if isinstance(_nib_ar_v, (int, float)) and not isinstance(_nib_ar_v, bool)
                else 0.0
            )
            new_st["nib_flatness_profile"] = [
                round(float(max(0.0, min(1.0, max(abs(v) * 1.5, _nib_flat_base)))), 4) for v in asym
            ]
            kp_dry_raw = kp.get("dryness_mean")
            try:
                dry_m_s = float(kp_dry_raw) if kp_dry_raw is not None else dry_m_f
            except (TypeError, ValueError):
                dry_m_s = dry_m_f
            if not math.isfinite(dry_m_s):
                dry_m_s = dry_m_f
            kp_silk_raw = kp.get("flying_silk_strength")
            try:
                silk_s = float(kp_silk_raw) if kp_silk_raw is not None else silk_v
            except (TypeError, ValueError):
                silk_s = silk_v
            if not math.isfinite(silk_s):
                silk_s = silk_v
            silk_s = max(0.0, min(1.0, silk_s))
            dry_peak_s = max(0.0, min(0.65, 0.42 + silk_s * 1.2))
            dry_frac_s = 0.0
            if dry_m_s > 0.01 and dry_peak_s > 0:
                dry_frac_s = max(0.0, min(0.65, dry_m_s / max(0.01, dry_peak_s * 0.70)))
            _dry_key = f"{prior.get('script')}|{ir.get('char')}|{stroke_idx}|{kind}|brush_dry".encode("utf-8")
            dry_selected = (zlib.crc32(_dry_key) & 0xFFFFFFFF) / 4294967296.0 < dry_frac_s
            if dry_selected:
                tt = np.linspace(0.0, 1.0, n)
                # Wet terminals, drier interior: keeps caps clean and creates only
                # gentle bristle separation on wide strokes when measured dryness is real.
                env_d = 0.25 + 0.75 * np.power(np.sin(np.pi * tt), 0.7)
                new_st["dryness_profile"] = [round(float(v), 4) for v in np.clip(dry_peak_s * env_d, 0.0, 1.0)]
                if silk_valid or kp_silk_raw is not None:
                    new_st["flying_silk_strength"] = round(float(silk_s), 4)
            new_st["brush_prior_applied"] = True
            new_strokes.append(new_st)
            changed = True
        if changed:
            ir2 = dict(ir)
            ir2["strokes"] = new_strokes
            prov2 = dict(prov)
            prov2["brush_prior_injected"] = True
            prov2["brush_prior_version"] = str(prior.get("schema_version") or "mogu-brush-prior/1.0")
            ir2["provenance"] = prov2
            out.append(ir2)
        else:
            out.append(ir)
    return out
