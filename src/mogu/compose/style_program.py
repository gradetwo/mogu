"""Compact executable style program ('reflex cache') and residual adaptation.

Inspired by heuristic program search: compile a bulky master style_pack.json
(1-2 MB) into a compact deterministic JSON program (typically a few KB) capturing
the actionable stroke/posture/curvature/advanced-shape primitives, and adapt
small-sample masters by computing residual deltas against a large same-script base program.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

_CORE_STROKE_KINDS = ("dian", "heng", "na", "pie", "shu", "ti", "zhe")
_KIND_ALIASES = {
    "wan": "zhe", "gou": "zhe", "heng_zhe": "zhe", "zhe_gou": "zhe",
    "heng_zhe_gou": "zhe", "shu_wan_gou": "zhe", "shu_gou": "zhe",
    "heng_gou": "zhe", "lian": "heng",
}
# Numeric brush primitives carried in the compact program.  Existing four
# fields keep their short names for backward compatibility; the rest preserve
# measured width/dryness/silk/nib/arc information that request_builder and
# brush_prior already consume from full style packs.
_NUMERIC_FIELDS: tuple[tuple[str, str], ...] = (
    ("thick_thin", "thick_thin_ratio"),
    ("entry_w", "entry_width_ratio"),
    ("exit_w", "exit_width_ratio"),
    ("angle", "chord_angle_deg"),
    ("width", "width_mean_em"),
    ("length", "length_em"),
    ("arc", "arc_chord_ratio"),
    ("dry", "dryness_mean"),
    ("silk", "flying_silk_strength"),
    ("face_asym", "face_asymmetry_abs"),
    ("nib_angle", "nib_angle_deg"),
    ("nib_ar", "nib_ar"),
)
_NUMERIC_KEYS: tuple[str, ...] = tuple(k for k, _ in _NUMERIC_FIELDS)
_DISTRIBUTION_FIELDS: tuple[str, ...] = (
    "entry_style", "exit_style", "corner_style", "edge_mode", "face_state",
)
_ADVANCED_FIELDS: tuple[tuple[str, str], ...] = (
    ("logw", "log_width_legendre"),
    ("asym", "asymmetry_legendre"),
    ("curv", "curvature_legendre"),
)
_GLOBAL_FIELDS: tuple[str, ...] = (
    "aspect_ratio", "zhonggong_ratio", "ink_fill_ratio", "bbox_area_ratio",
)
_PARTIAL_COUNT_KEYS: tuple[str, ...] = (
    "entry_style_counts", "exit_style_counts", "face_state_counts",
)


def _round_val(v: Any, ndigits: int = 4) -> float:
    try:
        return round(float(v), ndigits)
    except (TypeError, ValueError):
        return 0.0


def _median(v: Any) -> float | None:
    if isinstance(v, dict):
        v = v.get("median")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f else None


def _glyph_count(style_pack: dict[str, Any]) -> int:
    cf = style_pack.get("created_from")
    if not isinstance(cf, dict):
        cf = {}
    candidates = [cf.get("glyph_count"), style_pack.get("effective_sample_size")]
    ss = style_pack.get("sample_size")
    if isinstance(ss, dict):
        candidates.extend([ss.get("glyph_count"), ss.get("effective_sample_size")])
    else:
        candidates.append(ss)
    for v in candidates:
        try:
            iv = int(float(v))
            if iv > 0:
                return iv
        except (TypeError, ValueError):
            continue
    return 0


def _style_dist_mean(tok: dict[str, Any], field: str) -> dict[str, Any]:
    post = tok.get(f"{field}_posterior")
    if isinstance(post, dict):
        mean = post.get("mean")
        if isinstance(mean, dict) and mean:
            return mean
    dist = tok.get(field)
    return dist if isinstance(dist, dict) else {}


def _lookup_alias_kind(mapping: Any, raw_kind: str) -> dict[str, Any] | None:
    if not isinstance(mapping, dict):
        return None
    if isinstance(mapping.get(raw_kind), dict):
        return mapping[raw_kind]
    canon = _KIND_ALIASES.get(raw_kind.strip().lower(), raw_kind.strip().lower())
    if isinstance(mapping.get(canon), dict):
        return mapping[canon]
    for alias, target in _KIND_ALIASES.items():
        if target == canon and isinstance(mapping.get(alias), dict):
            return mapping[alias]
    return None


def compile_style_program(
    style_pack: dict[str, Any],
    *,
    master_id: str,
    script: str,
) -> dict[str, Any]:
    """Compile a full style_pack dict into a compact deterministic style_program.

    The program carries all actionable stroke/posture/curvature primitives that
    downstream request_builder/brush_prior consume (measured widths, dryness,
    flying-silk, nib angle/AR, endpoint style distributions, advanced Legendre
    profiles, global proportions and posture/bowing) so low-sample masters and
    style-pack-less builds do not silently fall back to flat script defaults.
    """
    cage = style_pack.get("posture_cage") or {}
    bow = style_pack.get("arch_bowing_coeff") or {}
    tokens_in = style_pack.get("style_tokens") if isinstance(style_pack.get("style_tokens"), dict) else {}
    bsk = tokens_in.get("by_stroke_kind") or {}

    # Merge alias stroke tokens (e.g. shoujin ``zhe_gou``) into the canonical
    # token vocabulary so primitives are not silently dropped or split.
    merged_kinds: dict[str, list[tuple[str, dict[str, Any], float]]] = {}
    for raw_kind, tok in bsk.items():
        if not isinstance(tok, dict):
            continue
        kind = _KIND_ALIASES.get(str(raw_kind).strip().lower(), str(raw_kind).strip().lower())
        if kind not in _CORE_STROKE_KINDS:
            continue
        try:
            n_tok = max(0.0, float(tok.get("n", 0) or 0))
        except (TypeError, ValueError):
            n_tok = 0.0
        merged_kinds.setdefault(kind, []).append((str(raw_kind).strip().lower(), tok, n_tok))

    def _weighted(kind: str, src_key: str) -> float | None:
        vals: list[tuple[float, float]] = []
        for _raw_kind, tok, n_tok in merged_kinds.get(kind, []):
            raw = tok.get(src_key)
            if raw is None and src_key == "chord_angle_deg":
                raw = tok.get("angle_deg")
            if raw is None:
                continue
            if src_key in ("nib_angle_deg", "nib_ar") and isinstance(raw, dict):
                try:
                    if float(raw.get("identified_rate", 1.0) or 0.0) <= 0.0:
                        continue
                except (TypeError, ValueError):
                    continue
            if isinstance(raw, dict):
                raw = raw.get("median", raw.get("angle_deg"))
            val = _median(raw)
            if val is None or not math.isfinite(val):
                continue
            if src_key == "nib_ar" and not (0.25 <= val <= 1.0):
                continue
            vals.append((val, max(1.0, n_tok)))
        if not vals:
            return None
        sw = sum(w for _, w in vals)
        return _round_val(sum(v * w for v, w in vals) / sw)

    def _weighted_dist(kind: str, field: str) -> dict[str, float] | None:
        merged: dict[str, float] = {}
        sw_sum = 0.0
        for _raw_kind, tok, n_tok in merged_kinds.get(kind, []):
            dist = _style_dist_mean(tok, field)
            if not dist:
                continue
            w = max(1.0, n_tok)
            sw_sum += w
            for raw_label, raw_prob in dist.items():
                lbl = str(raw_label).strip().lower()
                if not lbl:
                    continue
                try:
                    prob = float(raw_prob)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(prob) and prob > 0.0:
                    merged[lbl] = merged.get(lbl, 0.0) + prob * w
        total = sum(merged.values())
        if total <= 0.0:
            return None
        # Keep the dominant mass only: top-4 labels with >=1% share, renormalised.
        ranked = sorted(merged.items(), key=lambda kv: kv[1], reverse=True)[:4]
        kept = [(k, v / total) for k, v in ranked if v / total >= 0.01]
        if not kept:
            return None
        kept_sum = sum(v for _, v in kept) or 1.0
        return {k: round(v / kept_sum, 3) for k, v in kept}

    def _advanced(kind: str) -> dict[str, list[float]]:
        adv_map = (tokens_in.get("advanced") or {}).get("by_stroke_kind") if isinstance(tokens_in.get("advanced"), dict) else None
        if not isinstance(adv_map, dict):
            return {}
        out: dict[str, list[float]] = {}
        for out_key, src_key in _ADVANCED_FIELDS:
            vals_acc: list[tuple[list[float], float]] = []
            seen_raw: set[str] = set()
            candidates = [(rk, tok, n_tok) for rk, tok, n_tok in merged_kinds.get(kind, [])]
            for raw_kind, tok, n_tok in candidates:
                # Prefer the exact raw alias advanced entry; fall back to canonical.
                adv_tok = _lookup_alias_kind(adv_map, raw_kind)
                if adv_tok is None:
                    continue
                key_id = str(id(adv_tok))
                if key_id in seen_raw:
                    continue
                seen_raw.add(key_id)
                raw = adv_tok.get(src_key)
                if not isinstance(raw, list) or len(raw) < 5:
                    continue
                coefs: list[float] = []
                for item in raw[:5]:
                    m = _median(item)
                    if m is None or not math.isfinite(m):
                        coefs = []
                        break
                    coefs.append(float(m))
                if len(coefs) == 5:
                    vals_acc.append((coefs, max(1.0, n_tok)))
            if not vals_acc:
                continue
            sw = sum(w for _, w in vals_acc)
            out[out_key] = [round(sum(c[i] * w for c, w in vals_acc) / sw, 4) for i in range(5)]
        return out

    stroke_primitives: dict[str, dict[str, Any]] = {}
    for k in _CORE_STROKE_KINDS:
        entries = merged_kinds.get(k) or []
        if not entries:
            continue
        n_sum = int(sum(n for _, _, n in entries))
        prim: dict[str, Any] = {}
        for out_key, src_key in _NUMERIC_FIELDS:
            val = _weighted(k, src_key)
            if val is not None:
                prim[out_key] = val
        # Record how often nib identification actually succeeded so consumers do
        # not treat copied nib medians as fully observed when identified_rate=0.
        nib_rates: list[tuple[float, float]] = []
        for _raw_kind, tok, n_tok in entries:
            for nk in ("nib_angle_deg", "nib_ar"):
                raw = tok.get(nk)
                if isinstance(raw, dict) and _median(raw) is not None:
                    try:
                        rate = float(raw.get("identified_rate", 1.0) or 0.0)
                    except (TypeError, ValueError):
                        rate = 0.0
                    if rate > 0.0:
                        nib_rates.append((min(1.0, rate), max(1.0, n_tok)))
        if nib_rates:
            sw = sum(w for _, w in nib_rates)
            prim["nib_rate"] = round(sum(r * w for r, w in nib_rates) / sw, 4)
        for field in _DISTRIBUTION_FIELDS:
            dist = _weighted_dist(k, field)
            if dist:
                prim[field] = dist
        adv = _advanced(k)
        if adv:
            prim["advanced"] = adv
        prim["n"] = n_sum
        stroke_primitives[k] = prim

    global_out: dict[str, Any] = {}
    global_tokens = tokens_in.get("global") if isinstance(tokens_in.get("global"), dict) else {}
    for field in _GLOBAL_FIELDS:
        val = _median(global_tokens.get(field))
        if val is not None and math.isfinite(val):
            global_out[field] = round(val, 4)
    oc = global_tokens.get("optical_centroid")
    if isinstance(oc, dict):
        oc = oc.get("median")
    if isinstance(oc, (list, tuple)) and len(oc) >= 2:
        try:
            cx, cy = float(oc[0]), float(oc[1])
            if math.isfinite(cx) and math.isfinite(cy):
                global_out["optical_centroid"] = [round(cx, 4), round(cy, 4)]
        except (TypeError, ValueError):
            pass

    partial_out: dict[str, Any] = {}
    pe = style_pack.get("partial_evidence") if isinstance(style_pack.get("partial_evidence"), dict) else {}
    pe_metrics = pe.get("metrics") if isinstance(pe.get("metrics"), dict) else {}
    pe_metrics_out: dict[str, dict[str, float]] = {}
    for mkey, mval in pe_metrics.items():
        if not isinstance(mval, dict):
            continue
        try:
            mean = float(mval.get("mean"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(mean):
            continue
        try:
            n_eff = float(mval.get("n_eff", mval.get("n", 0.0)) or 0.0)
        except (TypeError, ValueError):
            n_eff = 0.0
        pe_metrics_out[str(mkey)] = {"mean": round(mean, 4), "n": round(n_eff, 2)}
    if pe_metrics_out:
        partial_out["metrics"] = pe_metrics_out
    pe_counts_out: dict[str, dict[str, float]] = {}
    for ckey in _PARTIAL_COUNT_KEYS:
        raw_counts = pe.get(ckey)
        if not isinstance(raw_counts, dict) or not raw_counts:
            continue
        clean: dict[str, float] = {}
        total = 0.0
        for lbl, val in raw_counts.items():
            try:
                fv = float(val)
            except (TypeError, ValueError):
                continue
            if math.isfinite(fv) and fv > 0.0:
                clean[str(lbl).strip().lower()] = clean.get(str(lbl).strip().lower(), 0.0) + fv
                total += fv
        if total > 0.0:
            top = sorted(clean.items(), key=lambda kv: kv[1], reverse=True)[:4]
            kept_sum = sum(v for _, v in top) or 1.0
            pe_counts_out[ckey] = {k: round(v / kept_sum, 3) for k, v in top if v / kept_sum >= 0.01}
    if pe_counts_out:
        partial_out["counts"] = pe_counts_out

    program: dict[str, Any] = {
        "schema_version": "style-program/1.0",
        "master_id": master_id,
        "display_name": str(style_pack.get("display_name") or style_pack.get("style_id") or master_id),
        "script": script,
        "glyph_count": _glyph_count(style_pack),
        "posture": {
            "top_bottom_ratio": _round_val(cage.get("top_bottom_ratio", 1.0)),
            "left_right_taper": _round_val(cage.get("left_right_taper", 1.0)),
            "global_tilt_deg": _round_val(cage.get("global_tilt_deg", 0.0), 3),
        },
        "bowing": {
            "median": _round_val(bow.get("median", 0.0)),
            "mad": _round_val(bow.get("mad", 0.0)),
        },
        "stroke_primitives": stroke_primitives,
    }
    if global_out:
        program["global"] = global_out
    if partial_out:
        program["partial"] = partial_out
    return program

def load_style_program(cache_root: Path, master_id: str) -> dict[str, Any] | None:
    """Read a cached ``<master>_style_program.json``; return None when unavailable."""
    path = Path(cache_root) / f"{master_id}_style_program.json"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(doc, dict) or not isinstance(doc.get("stroke_primitives"), dict):
        return None
    return doc


def merge_style_program_into_style_pack(
    style_pack: dict[str, Any] | None,
    program: dict[str, Any] | None,
) -> dict[str, Any]:
    """Merge compact style-program primitives into a full style pack (copy).

    For a raw compiled program, existing measured tokens win and the program
    only fills absent per-kind tokens/fields while supplying canonical alias
    kinds such as ``zhe``.  For a residual-adapted program (small-sample master
    shrunk toward a larger same-script base), its adapted numeric/style/global
    values supersede the noisy target measurements.  When no style pack exists
    at all, a minimal token-only pack is synthesized so brush priors can still
    consume the compiled program instead of falling back to flat script defaults.
    """
    if not isinstance(program, dict) or not isinstance(program.get("stroke_primitives"), dict):
        return style_pack if isinstance(style_pack, dict) else {}
    base: dict[str, Any] = {}
    if isinstance(style_pack, dict):
        base = dict(style_pack)
        tokens_in = base.get("style_tokens")
        tokens = dict(tokens_in) if isinstance(tokens_in, dict) else {}
    else:
        tokens = {}
    bsk_in = tokens.get("by_stroke_kind")
    bsk = {
        str(k): (dict(v) if isinstance(v, dict) else v)
        for k, v in (bsk_in.items() if isinstance(bsk_in, dict) else [])
    }
    program_prims = program.get("stroke_primitives") or {}
    # A residual-adapted program is a shrunk Bayesian estimate for a small-sample
    # master: its numeric/style fields must supersede the noisy raw measurements
    # already present in that master's style pack.  Raw compiled programs only
    # fill missing fields so measured values always win.
    is_adapted = (
        str(program.get("schema_version") or "").startswith("style-program-adapted")
        or program.get("base_master_id") is not None
        or program.get("shrinkage_alpha") is not None
    )
    field_map = _NUMERIC_FIELDS
    adv_in = tokens.get("advanced")
    adv_by_kind = (
        dict((adv_in or {}).get("by_stroke_kind") or {})
        if isinstance(adv_in, dict) and isinstance((adv_in or {}).get("by_stroke_kind"), dict)
        else {}
    )
    adv_changed = False
    for raw_kind, prim in program_prims.items():
        if not isinstance(prim, dict):
            continue
        kind = _KIND_ALIASES.get(str(raw_kind).strip().lower(), str(raw_kind).strip().lower())
        target = bsk.get(kind) if isinstance(bsk.get(kind), dict) else None
        matched_alias_key: str | None = None
        if target is None:
            for existing_kind, tok in bsk.items():
                alias = _KIND_ALIASES.get(existing_kind.strip().lower(), existing_kind.strip().lower())
                if alias == kind and isinstance(tok, dict):
                    target = tok
                    matched_alias_key = existing_kind
                    break
        if target is None:
            target = {}
        prog_n = int(prim.get("n", 0) or 0) if isinstance(prim.get("n", 0), (int, float)) else 0
        for prog_key, token_key in field_map:
            if target.get(token_key) is None or is_adapted:
                try:
                    val = float(prim.get(prog_key))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(val):
                    stat: dict[str, Any] = {
                        "median": round(val, 4),
                        "source": "style_program",
                        "n": prog_n,
                    }
                    if prog_key in ("nib_angle", "nib_ar"):
                        rate = prim.get("nib_rate")
                        stat["identified_rate"] = (
                            round(float(rate), 4) if isinstance(rate, (int, float)) else 1.0
                        )
                    target[token_key] = stat
        for dist_key in _DISTRIBUTION_FIELDS:
            if not is_adapted and isinstance(target.get(dist_key), dict) and target.get(dist_key):
                continue
            dist = prim.get(dist_key)
            if not isinstance(dist, dict) or not dist:
                continue
            clean: dict[str, float] = {}
            for lbl, prob in dist.items():
                try:
                    fp = float(prob)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fp) and fp > 0.0:
                    clean[str(lbl)] = round(fp, 4)
            if clean:
                target[dist_key] = clean
                # Consumers prefer the hierarchical posterior mean for entry/exit
                # styles; keep it in sync when an adapted distribution overrides.
                if is_adapted and dist_key in ("entry_style", "exit_style"):
                    post_key = f"{dist_key}_posterior"
                    post = target.get(post_key)
                    if isinstance(post, dict):
                        post = dict(post)
                        post["mean"] = clean
                        post["source"] = "style_program_adapted"
                        target[post_key] = post
        adv_prim = prim.get("advanced") if isinstance(prim.get("advanced"), dict) else {}
        if adv_prim:
            adv_tok = (
                dict(adv_by_kind.get(kind))
                if isinstance(adv_by_kind.get(kind), dict)
                else {}
            )
            adv_tok_changed = False
            for short_key, full_key in _ADVANCED_FIELDS:
                coefs = adv_prim.get(short_key)
                if not isinstance(coefs, list) or len(coefs) < 5:
                    continue
                existing = adv_tok.get(full_key)
                if not is_adapted and isinstance(existing, list) and len(existing) >= 5:
                    continue
                entries: list[dict[str, Any]] = []
                for val in coefs[:5]:
                    try:
                        fv = float(val)
                    except (TypeError, ValueError):
                        entries = []
                        break
                    if not math.isfinite(fv):
                        entries = []
                        break
                    entries.append({"median": round(fv, 4), "n": prog_n, "source": "style_program"})
                if len(entries) == 5:
                    adv_tok[full_key] = entries
                    adv_tok_changed = True
            if adv_tok_changed:
                adv_by_kind[kind] = adv_tok
                adv_changed = True
                for existing_kind in list(bsk.keys()):
                    if existing_kind == kind:
                        continue
                    if _KIND_ALIASES.get(existing_kind.strip().lower(), existing_kind.strip().lower()) == kind:
                        adv_by_kind[existing_kind] = adv_tok
        if not target.get("n"):
            target["n"] = prog_n
        bsk[kind] = target
        # Keep alias keys pointing at the same enriched token so repeated merges
        # never leave a stale alias copy behind.
        for existing_kind in list(bsk.keys()):
            if existing_kind == kind:
                continue
            if _KIND_ALIASES.get(existing_kind.strip().lower(), existing_kind.strip().lower()) == kind:
                bsk[existing_kind] = target
    tokens["by_stroke_kind"] = bsk
    if adv_changed:
        if not isinstance(adv_in, dict):
            adv_in = {}
        adv_out = dict(adv_in)
        adv_out["by_stroke_kind"] = adv_by_kind
        tokens["advanced"] = adv_out
    base["style_tokens"] = tokens
    # Fill global posture/bowing priors when the full style pack lacks them so
    # request_builder/yanshi can consume the compact program's global geometry.
    bow_prog = program.get("bowing") if isinstance(program.get("bowing"), dict) else {}
    bow_raw = base.get("arch_bowing_coeff")
    if not isinstance(bow_raw, dict):
        bow_raw = {}
    else:
        bow_raw = dict(bow_raw)
    for bk in ("median", "mad"):
        if (bow_raw.get(bk) is None or is_adapted) and bow_prog.get(bk) is not None:
            try:
                bow_raw[bk] = round(float(bow_prog[bk]), 4)
                bow_raw.setdefault("source", "style_program")
            except (TypeError, ValueError):
                pass
    if bow_raw:
        base["arch_bowing_coeff"] = bow_raw
    posture_prog = program.get("posture") if isinstance(program.get("posture"), dict) else {}
    cage_in = base.get("posture_cage")
    cage = dict(cage_in) if isinstance(cage_in, dict) else {}
    cage_changed = False
    for ck in ("tl", "tr", "br", "bl"):
        if not isinstance(cage.get(ck), (list, tuple)) or len(cage.get(ck)) < 2:
            cage[ck] = [0.0, 0.0]
            cage_changed = True
    for pk in ("top_bottom_ratio", "left_right_taper", "global_tilt_deg"):
        if (cage.get(pk) is None or is_adapted) and posture_prog.get(pk) is not None:
            try:
                cage[pk] = round(float(posture_prog[pk]), 3 if pk == "global_tilt_deg" else 4)
                cage_changed = True
            except (TypeError, ValueError):
                pass
    if cage.get("sample_count") is None:
        try:
            cage["sample_count"] = int(program.get("glyph_count") or 0)
            cage_changed = True
        except (TypeError, ValueError):
            pass
    if cage_changed:
        if "source" not in cage and not isinstance(cage_in, dict):
            cage["source"] = "style_program"
        base["posture_cage"] = cage
    global_prog = program.get("global") if isinstance(program.get("global"), dict) else {}
    if global_prog:
        tokens_now = base.get("style_tokens") if isinstance(base.get("style_tokens"), dict) else {}
        tokens_now = dict(tokens_now)
        gtokens_in = tokens_now.get("global")
        gtokens = dict(gtokens_in) if isinstance(gtokens_in, dict) else {}
        glyph_n = int(program.get("glyph_count") or 0) if isinstance(program.get("glyph_count"), (int, float)) else 0
        for gk in _GLOBAL_FIELDS:
            if gtokens.get(gk) is not None and not is_adapted:
                continue
            try:
                val = float(global_prog.get(gk))
            except (TypeError, ValueError):
                continue
            if math.isfinite(val):
                gtokens[gk] = {"median": round(val, 4), "source": "style_program", "n": glyph_n}
        oc = global_prog.get("optical_centroid")
        if (gtokens.get("optical_centroid") is None or is_adapted) and isinstance(oc, (list, tuple)) and len(oc) >= 2:
            try:
                cx, cy = float(oc[0]), float(oc[1])
                if math.isfinite(cx) and math.isfinite(cy):
                    prev_oc = gtokens.get("optical_centroid") if isinstance(gtokens.get("optical_centroid"), dict) else {}
                    gtokens["optical_centroid"] = {
                        "median": [round(cx, 4), round(cy, 4)],
                        "mad": prev_oc.get("mad") if isinstance(prev_oc.get("mad"), (list, tuple)) else [0.0, 0.0],
                        "source": "style_program",
                        "n": glyph_n or prev_oc.get("n", 0),
                    }
            except (TypeError, ValueError):
                pass
        tokens_now["global"] = gtokens
        base["style_tokens"] = tokens_now
    partial_prog = program.get("partial") if isinstance(program.get("partial"), dict) else {}
    if partial_prog:
        pe_in = base.get("partial_evidence")
        pe = dict(pe_in) if isinstance(pe_in, dict) else {}
        pe_changed = False
        p_metrics_in = pe.get("metrics")
        p_metrics = dict(p_metrics_in) if isinstance(p_metrics_in, dict) else {}
        p_metrics_prog = partial_prog.get("metrics") if isinstance(partial_prog.get("metrics"), dict) else {}
        for mkey, stat in p_metrics_prog.items():
            if p_metrics.get(mkey) is not None and not is_adapted:
                continue
            if not isinstance(stat, dict):
                continue
            try:
                mean = float(stat.get("mean"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(mean):
                continue
            try:
                n_eff = float(stat.get("n", 0.0) or 0.0)
            except (TypeError, ValueError):
                n_eff = 0.0
            p_metrics[str(mkey)] = {
                "mean": round(mean, 4),
                "n": round(n_eff, 2),
                "n_eff": round(n_eff, 2),
                "source": "style_program",
            }
            pe_changed = True
        if p_metrics:
            pe["metrics"] = p_metrics
        p_counts_prog = partial_prog.get("counts") if isinstance(partial_prog.get("counts"), dict) else {}
        for ckey, dist in p_counts_prog.items():
            if not isinstance(dist, dict) or not dist:
                continue
            if isinstance(pe.get(ckey), dict) and pe.get(ckey) and not is_adapted:
                continue
            clean: dict[str, float] = {}
            for lbl, val in dist.items():
                try:
                    fv = float(val)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(fv) and fv > 0.0:
                    clean[str(lbl)] = round(fv, 4)
            if clean:
                pe[str(ckey)] = clean
                pe_changed = True
        if pe_changed:
            pe.setdefault("schema_version", "mogu-corpus-stage3/1.0")
            pe.setdefault("consumption_mode", "style_evidence_only_excluded_from_topology")
            base["partial_evidence"] = pe
    base["style_program_master_id"] = program.get("master_id")
    try:
        payload = json.dumps(program, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        # Always overwrite: a previously merged pack may carry an older program's fp.
        base["style_program_fingerprint"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    except (TypeError, ValueError):
        pass
    return base



def resolve_base_style_program(
    *,
    master_id: str,
    script: str,
    layer2_dir: Path | None = None,
    cache_root: Path | None = None,
) -> dict[str, Any] | None:
    """Find a larger same-script reference style program for residual adaptation.

    Cache programs are preferred (raw programs before adapted proxies, and an
    adapted program's declared base is followed when its raw cache file exists).
    When the cache has no larger same-script program, the largest same-script L2
    style pack is compiled on the fly.  ``master_id`` itself is always excluded.
    """
    sc = str(script or "kai").strip().lower()

    def _script_of(doc: dict[str, Any]) -> str:
        raw = doc.get("script")
        if raw:
            return str(raw).strip().lower()
        scripts = doc.get("scripts")
        if isinstance(scripts, list) and scripts:
            return str(scripts[0]).strip().lower()
        return ""

    def _count(doc: dict[str, Any]) -> int:
        for key in ("glyph_count", "target_glyph_count", "effective_sample_size"):
            try:
                iv = int(float(doc.get(key) or 0))
                if iv > 0:
                    return iv
            except (TypeError, ValueError):
                continue
        return 0

    def _load_cache_doc(mid: str) -> dict[str, Any] | None:
        if cache_root is None:
            return None
        path = Path(cache_root) / f"{mid}_style_program.json"
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return None
        if not isinstance(d, dict) or not isinstance(d.get("stroke_primitives"), dict):
            return None
        return d

    cache_docs: list[tuple[dict[str, Any], int, bool]] = []
    if cache_root is not None and Path(cache_root).exists():
        try:
            for p in sorted(Path(cache_root).glob("*_style_program.json")):
                try:
                    doc = json.loads(p.read_text(encoding="utf-8"))
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(doc, dict) or not isinstance(doc.get("stroke_primitives"), dict):
                    continue
                if doc.get("master_id") == master_id:
                    continue
                if str(doc.get("script") or "").strip().lower() != sc:
                    continue
                n = _count(doc)
                if n <= 0:
                    continue
                is_adapted = bool(doc.get("base_master_id") or doc.get("shrinkage_alpha") is not None)
                cache_docs.append((doc, n, is_adapted))
        except Exception:  # noqa: BLE001
            pass
    # Resolve adapted proxies to their declared raw base when cached; pick the
    # candidate with the largest effective sample count (raw glyph_count).
    effective_docs: list[tuple[dict[str, Any], int]] = []
    for doc, n, is_adapted in cache_docs:
        if is_adapted:
            base_id = str(doc.get("base_master_id") or "")
            if base_id and base_id != master_id:
                base_doc = _load_cache_doc(base_id)
                if (
                    base_doc is not None
                    and base_doc.get("master_id") != master_id
                    and str(base_doc.get("script") or "").strip().lower() == sc
                ):
                    base_n = _count(base_doc)
                    if base_n >= n:
                        effective_docs.append((base_doc, base_n))
                        continue
        effective_docs.append((doc, n))
    if effective_docs:
        return max(effective_docs, key=lambda x: x[1])[0]

    # Fall back to the largest same-script L2 style pack and compile its program.
    try:
        best_pack: dict[str, Any] | None = None
        best_pid = ""
        best_pack_n = 0
        if layer2_dir is not None:
            layer2 = Path(layer2_dir)
            if layer2.exists():
                for p in sorted(layer2.glob("*/style_pack.json")):
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:  # noqa: BLE001
                        continue
                    if not isinstance(d, dict):
                        continue
                    pid = str(d.get("master_id") or p.parent.name)
                    if pid == master_id:
                        continue
                    scripts = d.get("scripts")
                    if isinstance(scripts, list) and scripts:
                        if sc not in {str(x).strip().lower() for x in scripts}:
                            continue
                    elif not str(pid).lower().endswith(sc):
                        continue
                    n_pack = _glyph_count(d)
                    if n_pack > best_pack_n:
                        best_pack, best_pid, best_pack_n = d, pid, n_pack
        if best_pack is not None:
            return compile_style_program(best_pack, master_id=best_pid, script=sc)
    except Exception:  # noqa: BLE001
        pass
    return None

def adapt_style_program_residual(
    base_program: dict[str, Any],
    target_style_pack: dict[str, Any],
    *,
    target_master_id: str,
    shrinkage_k: float = 120.0,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    """Adapt a small-sample master by computing shrunk residual deltas from a base program.

    Returns (adapted_program, residual_deltas, elapsed_ms).
    """
    t0 = time.perf_counter()
    raw_target = compile_style_program(
        target_style_pack,
        master_id=target_master_id,
        script=str(base_program.get("script") or "kai"),
    )
    n_target = max(1, int(raw_target.get("glyph_count") or 0))
    alpha = n_target / (n_target + float(shrinkage_k))

    posture_delta: dict[str, float] = {}
    adapted_posture: dict[str, float] = {}
    base_posture = base_program.get("posture") if isinstance(base_program.get("posture"), dict) else {}
    target_posture = raw_target.get("posture") if isinstance(raw_target.get("posture"), dict) else {}
    for k in sorted({*base_posture.keys(), *target_posture.keys()}):
        b_raw = base_posture.get(k, target_posture.get(k, 0.0))
        t_raw = target_posture.get(k, b_raw)
        try:
            base_v = float(b_raw)
            tgt_v = float(t_raw)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(base_v) or not math.isfinite(tgt_v):
            continue
        d = alpha * (tgt_v - base_v)
        posture_delta[k] = round(d, 4)
        adapted_posture[k] = round(base_v + d, 4)

    bow_delta: dict[str, float] = {}
    adapted_bow: dict[str, float] = {}
    for k in ("median", "mad"):
        rv = (raw_target.get("bowing") or {}).get(k)
        bv = (base_program.get("bowing") or {}).get(k, 0.0)
        try:
            target_v, base_v = float(rv), float(bv)
        except (TypeError, ValueError):
            target_v, base_v = float(bv), float(bv)
        d = alpha * (target_v - base_v)
        bow_delta[k] = round(d, 4)
        adapted_bow[k] = round(base_v + d, 4)

    def _blend_dist(base_d: Any, tgt_d: Any, a: float) -> dict[str, float] | None:
        if not isinstance(base_d, dict) or not base_d:
            if isinstance(tgt_d, dict) and tgt_d:
                return {str(k): round(float(v), 4) for k, v in tgt_d.items()}
            return None
        if not isinstance(tgt_d, dict) or not tgt_d:
            return {str(k): round(float(v), 4) for k, v in base_d.items()}
        keys = {str(k) for k in base_d} | {str(k) for k in tgt_d}
        out: dict[str, float] = {}
        total = 0.0
        for k in sorted(keys):
            try:
                bv = float(base_d.get(k, 0.0) or 0.0)
                tv = float(tgt_d.get(k, 0.0) or 0.0)
            except (TypeError, ValueError):
                continue
            val = max(0.0, (1.0 - a) * bv + a * tv)
            if math.isfinite(val) and val > 0.0:
                out[k] = val
                total += val
        if total <= 0.0:
            return None
        return {k: round(v / total, 4) for k, v in sorted(out.items())}

    def _blend_advanced(base_a: Any, tgt_a: Any, a: float) -> dict[str, list[float]]:
        if not isinstance(base_a, dict) and not isinstance(tgt_a, dict):
            return {}
        base_a = base_a if isinstance(base_a, dict) else {}
        tgt_a = tgt_a if isinstance(tgt_a, dict) else {}
        out: dict[str, list[float]] = {}
        for short_key, _full_key in _ADVANCED_FIELDS:
            bv_list = base_a.get(short_key)
            tv_list = tgt_a.get(short_key)
            b_ok = isinstance(bv_list, list) and len(bv_list) >= 5
            t_ok = isinstance(tv_list, list) and len(tv_list) >= 5
            if not b_ok and not t_ok:
                continue
            if b_ok and t_ok:
                coefs: list[float] = []
                for i in range(5):
                    try:
                        bv = float(bv_list[i])
                        tv = float(tv_list[i])
                    except (TypeError, ValueError):
                        coefs = []
                        break
                    if not math.isfinite(bv) or not math.isfinite(tv):
                        coefs = []
                        break
                    coefs.append(round(bv + a * (tv - bv), 4))
                if len(coefs) == 5:
                    out[short_key] = coefs
            else:
                src = tv_list if t_ok else bv_list
                try:
                    out[short_key] = [round(float(src[i]), 4) for i in range(5)]
                except (TypeError, ValueError):
                    pass
        return out

    base_strokes = base_program.get("stroke_primitives") or {}
    target_strokes = raw_target.get("stroke_primitives") or {}
    stroke_deltas: dict[str, dict[str, Any]] = {}
    adapted_strokes: dict[str, dict[str, Any]] = {}
    fields = _NUMERIC_KEYS
    for kind in sorted({*base_strokes.keys(), *target_strokes.keys()}):
        base_p = base_strokes.get(kind)
        tgt_p = target_strokes.get(kind)
        if base_p is None:
            # No base family prior for this kind (e.g. shoujin-only zhe_gou):
            # copy target primitives unchanged instead of dropping the kind.
            src = dict(tgt_p or {})
            d_map: dict[str, Any] = {f: 0.0 for f in fields}
            new_map: dict[str, Any] = {"n": int(src.get("n", 0) or 0)}
            for f in fields:
                if src.get(f) is not None:
                    try:
                        new_map[f] = round(float(src[f]), 4)
                    except (TypeError, ValueError):
                        pass
            if src.get("nib_rate") is not None:
                new_map["nib_rate"] = round(float(src["nib_rate"]), 4)
            for dist_key in _DISTRIBUTION_FIELDS:
                if isinstance(src.get(dist_key), dict) and src.get(dist_key):
                    new_map[dist_key] = dict(src[dist_key])
            adv = _blend_advanced({}, src.get("advanced"), 0.0)
            if adv:
                new_map["advanced"] = adv
            stroke_deltas[kind] = d_map
            adapted_strokes[kind] = new_map
            continue
        if tgt_p is None:
            tgt_p = base_p
        n_tgt_kind = max(0, int((target_strokes.get(kind) or {}).get("n", 0) or 0))
        n_k = max(0, int(tgt_p.get("n", 0) or 0))
        a_k = (n_tgt_kind / (n_tgt_kind + 40.0)) if n_tgt_kind > 0 else (
            (n_k / (n_k + 40.0)) if n_k > 0 else alpha
        )
        d_map = {}
        new_map = {"n": n_k}
        for f in fields:
            b_raw = base_p.get(f)
            t_raw = tgt_p.get(f)
            if b_raw is None and t_raw is None:
                continue
            if b_raw is None:
                # Target-only primitive: no base family prior to shrink toward.
                try:
                    new_map[f] = round(float(t_raw), 4)
                except (TypeError, ValueError):
                    pass
                continue
            try:
                bv = float(b_raw)
            except (TypeError, ValueError):
                continue
            if t_raw is None:
                new_map[f] = round(bv, 4)
                continue
            try:
                tv = float(t_raw)
            except (TypeError, ValueError):
                tv = bv
            dv = a_k * (tv - bv)
            d_map[f] = round(dv, 4)
            new_map[f] = round(bv + dv, 4)
        # Preserve nib identification confidence if either side carried it.
        if base_p.get("nib_rate") is not None or tgt_p.get("nib_rate") is not None:
            b_rate = float(base_p.get("nib_rate", 0.0) or 0.0)
            t_rate = float(tgt_p.get("nib_rate", b_rate) or 0.0)
            new_map["nib_rate"] = round(b_rate + a_k * (t_rate - b_rate), 4)
        for dist_key in _DISTRIBUTION_FIELDS:
            blended = _blend_dist(base_p.get(dist_key), tgt_p.get(dist_key), a_k)
            if blended:
                new_map[dist_key] = blended
        adv = _blend_advanced(base_p.get("advanced"), tgt_p.get("advanced"), a_k)
        if adv:
            new_map["advanced"] = adv
        stroke_deltas[kind] = d_map
        adapted_strokes[kind] = new_map

    global_delta: dict[str, float] = {}
    adapted_global: dict[str, Any] = {}
    base_glob = base_program.get("global") if isinstance(base_program.get("global"), dict) else {}
    tgt_glob = raw_target.get("global") if isinstance(raw_target.get("global"), dict) else {}
    for gk in _GLOBAL_FIELDS:
        bv_raw = base_glob.get(gk)
        tv_raw = tgt_glob.get(gk)
        if bv_raw is None and tv_raw is None:
            continue
        try:
            bv = float(bv_raw) if bv_raw is not None else None
            tv = float(tv_raw) if tv_raw is not None else None
        except (TypeError, ValueError):
            continue
        if bv is None and tv is not None and math.isfinite(tv):
            adapted_global[gk] = round(tv, 4)
        elif bv is not None and math.isfinite(bv):
            if tv is None or not math.isfinite(tv):
                adapted_global[gk] = round(bv, 4)
            else:
                d = alpha * (tv - bv)
                global_delta[gk] = round(d, 4)
                adapted_global[gk] = round(bv + d, 4)
    b_oc = base_glob.get("optical_centroid")
    t_oc = tgt_glob.get("optical_centroid")
    if isinstance(b_oc, (list, tuple)) and len(b_oc) >= 2 and isinstance(t_oc, (list, tuple)) and len(t_oc) >= 2:
        try:
            bx, by = float(b_oc[0]), float(b_oc[1])
            tx, ty = float(t_oc[0]), float(t_oc[1])
            adapted_global["optical_centroid"] = [
                round(bx + alpha * (tx - bx), 4),
                round(by + alpha * (ty - by), 4),
            ]
        except (TypeError, ValueError):
            pass
    elif isinstance(t_oc, (list, tuple)) and len(t_oc) >= 2:
        try:
            adapted_global["optical_centroid"] = [round(float(t_oc[0]), 4), round(float(t_oc[1]), 4)]
        except (TypeError, ValueError):
            pass
    elif isinstance(b_oc, (list, tuple)) and len(b_oc) >= 2:
        try:
            adapted_global["optical_centroid"] = [round(float(b_oc[0]), 4), round(float(b_oc[1]), 4)]
        except (TypeError, ValueError):
            pass

    adapted_partial: dict[str, Any] = {}
    base_part = base_program.get("partial") if isinstance(base_program.get("partial"), dict) else {}
    tgt_part = raw_target.get("partial") if isinstance(raw_target.get("partial"), dict) else {}
    b_metrics = base_part.get("metrics") if isinstance(base_part.get("metrics"), dict) else {}
    t_metrics = tgt_part.get("metrics") if isinstance(tgt_part.get("metrics"), dict) else {}
    partial_metrics_out: dict[str, dict[str, float]] = {}
    for mkey in sorted({*b_metrics.keys(), *t_metrics.keys()}):
        bm = b_metrics.get(mkey)
        tm = t_metrics.get(mkey)
        try:
            bmean = float(bm.get("mean")) if isinstance(bm, dict) else None
            tmean = float(tm.get("mean")) if isinstance(tm, dict) else None
        except (TypeError, ValueError):
            continue
        if bmean is not None and not math.isfinite(bmean):
            bmean = None
        if tmean is not None and not math.isfinite(tmean):
            tmean = None
        if bmean is None and tmean is None:
            continue
        if bmean is not None and tmean is not None:
            mean_out = bmean + alpha * (tmean - bmean)
        else:
            mean_out = tmean if tmean is not None else bmean
        src_stat = tm if isinstance(tm, dict) and tmean is not None else (bm if isinstance(bm, dict) else {})
        try:
            n_out = float(src_stat.get("n", 0.0) or 0.0)
        except (TypeError, ValueError):
            n_out = 0.0
        partial_metrics_out[str(mkey)] = {
            "mean": round(float(mean_out), 4),
            "n": round(n_out, 2),
        }
    if partial_metrics_out:
        adapted_partial["metrics"] = partial_metrics_out
    b_counts = base_part.get("counts") if isinstance(base_part.get("counts"), dict) else {}
    t_counts = tgt_part.get("counts") if isinstance(tgt_part.get("counts"), dict) else {}
    partial_counts_out: dict[str, dict[str, float]] = {}
    for ckey in sorted({*b_counts.keys(), *t_counts.keys()}):
        blended = _blend_dist(b_counts.get(ckey), t_counts.get(ckey), alpha)
        if blended:
            partial_counts_out[str(ckey)] = blended
    if partial_counts_out:
        adapted_partial["counts"] = partial_counts_out

    adapted = {
        "schema_version": "style-program-adapted/1.0",
        "master_id": target_master_id,
        "display_name": raw_target.get("display_name") or base_program.get("display_name") or target_master_id,
        "base_master_id": base_program.get("master_id"),
        "script": base_program.get("script"),
        "glyph_count": n_target,
        "target_glyph_count": n_target,
        "shrinkage_alpha": round(alpha, 4),
        "posture": adapted_posture,
        "bowing": adapted_bow,
        "stroke_primitives": adapted_strokes,
    }
    if adapted_global:
        adapted["global"] = adapted_global
    if adapted_partial:
        adapted["partial"] = adapted_partial
    deltas = {
        "posture": posture_delta,
        "bowing": bow_delta,
        "global": global_delta,
        "stroke_primitives": stroke_deltas,
    }
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return adapted, deltas, round(elapsed_ms, 3)


def program_byte_size(program: dict[str, Any]) -> int:
    return len(json.dumps(program, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# Multi-Stage (Stage 0-3) Style Program Synthesis & Radical-Bank Grafting
# ---------------------------------------------------------------------------

_CANONICAL_RADICAL_MIN_STROKES: dict[str, tuple[int, int]] = {
    "氵": (3, 4),
    "讠": (2, 3),
    "亻": (2, 3),
    "辶": (3, 4),
    "宀": (3, 4),
    "雨": (7, 9),
    "囗": (3, 4),
    "口": (3, 4),
    "亠": (2, 3),
    "木": (4, 5),
    "扌": (3, 4),
    "忄": (3, 4),
    "纟": (3, 4),
    "艹": (3, 4),
    "彳": (3, 4),
    "日": (4, 5),
    "月": (4, 5),
    "皿": (5, 6),
    "心": (4, 5),
    "火": (4, 5),
    "土": (3, 4),
    "女": (3, 4),
    "禾": (5, 6),
    "钅": (5, 6),
    "礻": (4, 5),
    "刂": (2, 3),
}


def _fit_legendre5_from_envelope(env: list[float], *, contrast_boost: float = 1.0) -> list[float]:
    """Fit 5-term Legendre polynomial coefficients to a Stage-3 pressure envelope."""
    vals: list[float] = []
    for v in env:
        try:
            fv = float(v)
            if math.isfinite(fv):
                vals.append(max(0.25, min(3.0, fv)))
        except (TypeError, ValueError):
            continue
    if len(vals) < 4:
        return [0.0, 0.0, 0.0, 0.0, 0.0]
    logs = [math.log(v) for v in vals]
    mean_l = sum(logs) / len(logs)
    ys = [mean_l + (v - mean_l) * float(contrast_boost) for v in logs]
    n = len(ys)
    xs = [-1.0 + 2.0 * i / max(1, n - 1) for i in range(n)]

    def _p(k: int, x: float) -> float:
        if k == 0:
            return 1.0
        if k == 1:
            return x
        if k == 2:
            return 0.5 * (3.0 * x * x - 1.0)
        if k == 3:
            return 0.5 * (5.0 * x * x * x - 3.0 * x)
        return 0.125 * (35.0 * x**4 - 30.0 * x * x + 3.0)

    # Normal equations for 5x5 Legendre projection
    ata = [[0.0] * 5 for _ in range(5)]
    aty = [0.0] * 5
    for x, y in zip(xs, ys):
        row = [_p(k, x) for k in range(5)]
        for i in range(5):
            aty[i] += row[i] * y
            for j in range(5):
                ata[i][j] += row[i] * row[j]

    # Solve 5x5 linear system with Gaussian elimination + partial pivoting
    aug = [ata[i] + [aty[i]] for i in range(5)]
    for col in range(5):
        piv = max(range(col, 5), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        if abs(denom) < 1e-12:
            return [0.0, 0.0, 0.0, 0.0, 0.0]
        for r in range(col + 1, 5):
            fac = aug[r][col] / denom
            for c in range(col, 6):
                aug[r][c] -= fac * aug[col][c]
    coefs = [0.0] * 5
    for r in range(4, -1, -1):
        s = aug[r][5] - sum(aug[r][c] * coefs[c] for c in range(r + 1, 5))
        coefs[r] = round(s / aug[r][r], 4)
    return coefs


def merge_stage3_master_assets(assets: list[dict[str, Any]]) -> dict[str, Any]:
    """Confidence- and glyph-weighted merge of Stage-3 master assets (e.g. calligrapher aliases)."""
    valid = [a for a in assets if isinstance(a, dict)]
    if not valid:
        return {}
    if len(valid) == 1:
        return json.loads(json.dumps(valid[0], ensure_ascii=False))
    weights = [max(1.0, float(a.get("glyph_count", 1) or 1) * float(a.get("confidence", 0.5) or 0.5)) for a in valid]
    merged = json.loads(json.dumps(valid[0], ensure_ascii=False))
    merged["glyph_count"] = sum(int(a.get("glyph_count", 0) or 0) for a in valid)
    merged["work_count"] = sum(int(a.get("work_count", 0) or 0) for a in valid)
    merged["support_chars"] = max(int(a.get("support_chars", 0) or 0) for a in valid)

    mm_keys = sorted({k for a in valid for k in (a.get("macro_metrics") or {}).keys()})
    mm_out: dict[str, float] = {}
    for k in mm_keys:
        vals = [(float(a["macro_metrics"][k]), w) for a, w in zip(valid, weights)
                if isinstance(a.get("macro_metrics"), dict) and a["macro_metrics"].get(k) is not None]
        if vals:
            mm_out[k] = round(sum(v * w for v, w in vals) / sum(w for _, w in vals), 6)
    merged["macro_metrics"] = mm_out

    morph_keys = sorted({k for a in valid for k in (a.get("morphology_macro") or {}).keys()})
    morph_out: dict[str, dict[str, float]] = {}
    for k in morph_keys:
        vals = [
            (float(a["morphology_macro"][k]["mean"]), w)
            for a, w in zip(valid, weights)
            if isinstance((a.get("morphology_macro") or {}).get(k), dict)
            and a["morphology_macro"][k].get("mean") is not None
        ]
        if vals:
            morph_out[k] = {"mean": round(sum(v * w for v, w in vals) / sum(w for _, w in vals), 6)}
    merged["morphology_macro"] = morph_out

    sa_keys = sorted({k for a in valid for k in (a.get("stroke_atoms") or {}).keys()})
    sa_out: dict[str, dict[str, Any]] = {}
    for sk in sa_keys:
        items = [
            (a["stroke_atoms"][sk], max(1.0, float(a["stroke_atoms"][sk].get("sample_count", 1) or 1)))
            for a in valid
            if isinstance((a.get("stroke_atoms") or {}).get(sk), dict)
        ]
        if not items:
            continue
        nsum = sum(n for _, n in items)
        atom = json.loads(json.dumps(items[0][0], ensure_ascii=False))
        atom["sample_count"] = int(nsum)
        for fk in ("angle_mean_deg", "arc_chord_ratio_mean", "chord_len_mean", "radius_mean_px"):
            fvals = [(float(it[fk]), n) for it, n in items if it.get(fk) is not None]
            if fvals:
                atom[fk] = round(sum(v * n for v, n in fvals) / sum(n for _, n in fvals), 4)
        envs = [(it["pressure_envelope_mean"], n) for it, n in items if isinstance(it.get("pressure_envelope_mean"), list) and it["pressure_envelope_mean"]]
        if envs and all(len(e) == len(envs[0][0]) for e, _ in envs):
            esum = sum(n for _, n in envs)
            atom["pressure_envelope_mean"] = [
                round(sum(float(e[i]) * n for e, n in envs) / esum, 4)
                for i in range(len(envs[0][0]))
            ]
        sa_out[sk] = atom
    merged["stroke_atoms"] = sa_out

    # Concatenate radical_banks from all aliases so downstream deduplication picks the cleanest prototype
    merged_rb: list[dict[str, Any]] = []
    for a in valid:
        for entry in (a.get("radical_bank") or []):
            if isinstance(entry, dict):
                merged_rb.append(entry)
    merged["radical_bank"] = merged_rb
    return merged


def extract_clean_radical_bank(
    stage3_asset: dict[str, Any],
    *,
    min_confidence: float = 0.60,
) -> dict[str, dict[str, Any]]:
    """Filter Stage-3 radical_bank prototypes by stroke-count integrity and confidence.

    Returns ``{component_char: best_prototype_dict}`` keeping the highest-weight
    authentic prototype whose stroke count falls inside the canonical range.
    """
    best: dict[str, tuple[float, dict[str, Any]]] = {}
    for entry in (stage3_asset.get("radical_bank") or []):
        if not isinstance(entry, dict):
            continue
        comp = str(entry.get("component") or "").strip()
        if not comp or len(comp) != 1:
            continue
        strokes = entry.get("strokes")
        if not isinstance(strokes, list) or not strokes:
            continue
        conf = float(entry.get("confidence", 0.0) or 0.0)
        if conf < min_confidence:
            continue
        n_st = len(strokes)
        if comp in _CANONICAL_RADICAL_MIN_STROKES:
            lo, hi = _CANONICAL_RADICAL_MIN_STROKES[comp]
            if not (lo <= n_st <= hi):
                continue
        score = float(entry.get("weight", 0.0) or 0.0) * conf + float(entry.get("count", 0) or 0) * 0.1
        if comp not in best or score > best[comp][0]:
            best[comp] = (score, entry)
    return {k: v for k, (_, v) in best.items()}


def graft_radical_prototype(
    scaffold_ir: dict[str, Any],
    radical_proto: dict[str, Any],
    *,
    target_stroke_indices: list[int],
) -> dict[str, Any] | None:
    """Affine-fit a Stage-3 authentic radical prototype into a scaffold GlyphIR's component slot.

    Replaces ``target_stroke_indices`` in ``scaffold_ir`` with the master's authentic
    ``radical-proto/2.0`` strokes mapped onto the exact target bounding box.
    """
    orig_strokes = scaffold_ir.get("strokes")
    proto_strokes = radical_proto.get("strokes")
    if not isinstance(orig_strokes, list) or not isinstance(proto_strokes, list) or not target_stroke_indices:
        return None
    if any(i < 0 or i >= len(orig_strokes) for i in target_stroke_indices):
        return None

    def _pts_of(st: dict[str, Any]) -> list[tuple[float, float]]:
        pts_raw = (
            st.get("centerline_em")
            or st.get("centerline_mean_em")
            or st.get("centerline")
            or st.get("points")
            or []
        )
        out: list[tuple[float, float]] = []
        for p in pts_raw:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                out.append((float(p[0]), float(p[1])))
            elif isinstance(p, dict) and "x" in p and "y" in p:
                out.append((float(p["x"]), float(p["y"])))
        return out

    # Target slot bbox from the scaffold strokes being replaced
    txs, tys = [], []
    ref_widths: list[float] = []
    for idx in target_stroke_indices:
        st = orig_strokes[idx]
        for x, y in _pts_of(st):
            txs.append(x)
            tys.append(y)
        for wk in ("widths_em", "widths", "half_widths"):
            warr = st.get(wk)
            if isinstance(warr, list) and warr:
                ref_widths.extend(float(w) for w in warr if isinstance(w, (int, float)))
        if isinstance(st.get("width_mean_em"), (int, float)) and float(st["width_mean_em"]) > 0:
            ref_widths.append(float(st["width_mean_em"]))
    if not txs or not tys:
        return None
    tx0, tx1, ty0, ty1 = min(txs), max(txs), min(tys), max(tys)
    # Inset inner edge by 6% when radical sits in left half so grafted strokes don't crowd right side
    if tx1 < 540.0 and (tx1 - tx0) > 40.0:
        tx1 = tx1 - 0.06 * (tx1 - tx0)
    tw, th = max(12.0, tx1 - tx0), max(12.0, ty1 - ty0)

    # Source prototype bbox
    pxs, pys = [], []
    for pst in proto_strokes:
        for x, y in _pts_of(pst):
            pxs.append(x)
            pys.append(y)
    if not pxs or not pys:
        return None
    px0, px1, py0, py1 = min(pxs), max(pxs), min(pys), max(pys)
    pw, ph = max(12.0, px1 - px0), max(12.0, py1 - py0)
    # Reject severe aspect-ratio distortion (>1.65x) so compact/closed radicals (e.g. 口 in 和)
    # are never squished into twisted hooks when mapped onto an incompatible slot.
    proto_asp = pw / ph
    slot_asp = tw / th
    if abs(math.log(max(1e-4, proto_asp / max(1e-4, slot_asp)))) > 0.50:
        return None
    rad_comp = str(radical_proto.get("component") or "")
    if rad_comp in ("口", "日", "目", "田") and len(proto_strokes) != len(target_stroke_indices):
        return None

    mean_w = sum(ref_widths) / len(ref_widths) if ref_widths else 18.0
    grafted_strokes: list[dict[str, Any]] = []
    for j, pst in enumerate(proto_strokes):
        pts = _pts_of(pst)
        if len(pts) < 2:
            continue
        mapped = [
            [
                round(tx0 + (x - px0) / pw * tw, 2),
                round(ty0 + (y - py0) / ph * th, 2),
            ]
            for x, y in pts
        ]
        # Preserve prototype pressure profile if present, scaled to scaffold width
        raw_w = pst.get("widths_em") or pst.get("widths") or pst.get("radii_em") or []
        if isinstance(raw_w, list) and len(raw_w) == len(mapped):
            rm = sum(float(v) for v in raw_w) / max(1, len(raw_w))
            scale = mean_w / max(1.0, rm)
            widths = [round(max(2.0, float(v) * scale), 2) for v in raw_w]
        else:
            widths = [round(mean_w, 2)] * len(mapped)
        w_mean_st = round(sum(widths) / max(1, len(widths)), 2)
        grafted_strokes.append({
            "stroke_id": f"rad_{j}",
            "kind": str(pst.get("kind") or "dian"),
            "centerline": mapped,
            "centerline_em": mapped,
            "centerline_mean_em": mapped,
            "widths": widths,
            "widths_em": widths,
            "width_mean_em": w_mean_st,
            "source": "stage3_radical_bank",
        })

    if not grafted_strokes:
        return None
    # Structural sanity check: ensure grafted strokes actually occupy the target radical slot
    gxs = [pt[0] for gs in grafted_strokes for pt in gs["centerline"]]
    gys = [pt[1] for gs in grafted_strokes for pt in gs["centerline"]]
    if not gxs or not gys:
        return None
    gw, gh = max(gxs) - min(gxs), max(gys) - min(gys)
    if (tw > 80.0 and gw < 0.45 * tw) or (th > 80.0 and gh < 0.45 * th):
        return None

    out_ir = json.loads(json.dumps(scaffold_ir, ensure_ascii=False))
    drop_set = set(target_stroke_indices)
    first_pos = min(target_stroke_indices)
    new_strokes: list[dict[str, Any]] = []
    inserted = False
    for idx, st in enumerate(out_ir["strokes"]):
        if idx == first_pos and not inserted:
            new_strokes.extend(grafted_strokes)
            inserted = True
        if idx in drop_set:
            continue
        new_strokes.append(st)
    if not inserted:
        new_strokes = grafted_strokes + new_strokes
    out_ir["strokes"] = new_strokes
    prov = out_ir.setdefault("provenance", {})
    prov["radical_grafted"] = str(radical_proto.get("component") or "")
    prov["radical_source_glyph_id"] = str(radical_proto.get("source_glyph_id") or "")
    return out_ir



MASTER_BUILD_PROFILES: dict[str, dict[str, Any]] = {
    "xuanhe_shoujin": {
        "script": "kai",
        "recommended_builder_ink_target": 0.078,
        "recommended_chamfer_max": 1.35,
        "brush_archetype": "shoujin",
    },
    "dongpo_running": {
        "script": "running",
        "recommended_builder_ink_target": 0.195,
        "recommended_chamfer_max": 1.18,
        "brush_archetype": "dongpo",
    },
    "jiuchenggong_oukai": {
        "script": "kai",
        "recommended_builder_ink_target": 0.142,
        "recommended_chamfer_max": 1.35,
        "brush_archetype": "stele_kai",
    },
    "lingfei_xiaokai": {
        "script": "kai",
        "recommended_builder_ink_target": 0.110,
        "recommended_chamfer_max": 1.35,
        "brush_archetype": "xiaokai",
    },
    "fushan_cursive": {
        "script": "cursive",
        "recommended_builder_ink_target": 0.190,
        "recommended_chamfer_max": 1.70,
        "brush_archetype": "wild_cursive",
    },
}

_MASTER_PROFILE_ALIASES: dict[str, str] = {
    "xuanhe_shoujin": "xuanhe_shoujin",
    "shoujin_zhao_ji": "xuanhe_shoujin",
    "dongpo_running": "dongpo_running",
    "sushi_dongpo": "dongpo_running",
    "jiuchenggong_oukai": "jiuchenggong_oukai",
    "jiuchenggong": "jiuchenggong_oukai",
    "ouyang_xun": "jiuchenggong_oukai",
    "lingfei_xiaokai": "lingfei_xiaokai",
    "lingfei": "lingfei_xiaokai",
    "zhong_shaojing": "lingfei_xiaokai",
    "fushan_cursive": "fushan_cursive",
    "fushan": "fushan_cursive",
    "fu_shan": "fushan_cursive",
}


def resolve_master_build_profile(
    master_id: str,
    *,
    script: str | None = None,
    ink_density: float | None = None,
) -> dict[str, Any]:
    """Return verified production build defaults (ink target & skeleton chamfer gate) for a master.

    Exact production presets apply to ``xuanhe_shoujin`` (target=0.078, chamfer_max=1.35)
    and ``dongpo_running`` (target=0.195, chamfer_max=1.18). Generic masters fall back to
    the continuous ink-density mapping and script-level legibility defaults.
    """
    key = _MASTER_PROFILE_ALIASES.get(str(master_id or "").strip().lower())
    if key and key in MASTER_BUILD_PROFILES:
        return dict(MASTER_BUILD_PROFILES[key])

    sc = str(script or "kai").strip().lower()
    dens = float(ink_density if ink_density is not None else 0.20)
    rec_ink = round(max(0.145, min(0.245, 0.78 * dens + 0.048)), 4)
    if sc == "running":
        rec_chamfer: float | None = 1.18
    elif sc in ("kai", "shoujin"):
        rec_chamfer = 1.35
    else:
        rec_chamfer = None
    return {
        "script": sc,
        "recommended_builder_ink_target": rec_ink,
        "recommended_chamfer_max": rec_chamfer,
    }


def should_route_skeleton_to_canonical(
    ch: str,
    strokes: list[dict[str, Any]],
    *,
    chamfer_max: float | None = None,
) -> tuple[bool, float | None]:
    """Check whether an L1 skeleton exceeds the legibility chamfer gate and should route to canonical."""
    if chamfer_max is None or not strokes:
        return False, None
    try:
        from mogu.stats.canonical_medians import canonical_chamfer_distance

        dist = canonical_chamfer_distance(ch, strokes)
    except Exception:  # noqa: BLE001
        return False, None
    if dist is None:
        return False, None
    return bool(float(dist) > float(chamfer_max)), float(dist)


def compile_multistage_style_program(
    base_style_pack: dict[str, Any],
    stage3_asset: dict[str, Any],
    category_baseline: dict[str, Any] | None = None,
    *,
    master_id: str,
    script: str,
    contrast_boost: float = 1.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fuse HF Stage 0-3 master priors into an enriched style_pack + executable style_program.

    Computes a master-aware ``recommended_builder_ink_target`` so slender masters
    (e.g. Zhao Ji Shoujin, ink ~12.9%) are not bloated by the 24% global default
    while plump masters (e.g. Su Shi Running, ink ~24.7%) preserve full weight.
    """
    sp = json.loads(json.dumps(base_style_pack, ensure_ascii=False))
    mm = stage3_asset.get("macro_metrics") or {}
    bmm = (category_baseline or {}).get("macro_metrics") or {}
    morph = stage3_asset.get("morphology_macro") or {}
    sa = stage3_asset.get("stroke_atoms") or {}

    aspect = float(mm.get("aspect_mean", 1.0) or 1.0)
    kangjian = float(mm.get("kangjian_mean", -5.0) or -5.0)
    thick_thin = float(mm.get("thick_thin_mean", 1.9) or 1.9)
    ink_density = float(mm.get("ink_density_mean", 0.20) or 0.20)
    arch = float(mm.get("arch_mean", 0.02) or 0.02)
    pointed_tip = float((morph.get("pointed_tip_ratio") or {}).get("mean", 0.40) or 0.40)
    sq_turn = float((morph.get("square_turn_ratio") or {}).get("mean", 0.75) or 0.75)

    build_profile = resolve_master_build_profile(
        master_id, script=script, ink_density=ink_density
    )
    rec_ink_target = float(build_profile["recommended_builder_ink_target"])
    rec_chamfer_max = build_profile.get("recommended_chamfer_max")
    brush_archetype = build_profile.get("brush_archetype")

    sp.setdefault("arch_bowing_coeff", {})["heng"] = round(arch, 4)
    st = sp.setdefault("style_tokens", {})
    bsk = st.setdefault("by_stroke_kind", {})
    adv = st.setdefault("advanced", {}).setdefault("by_stroke_kind", {})

    r_vals = [float(sa[k].get("radius_mean_px", 3.0)) for k in sa if isinstance(sa.get(k), dict) and sa[k].get("radius_mean_px") is not None]
    r_mean = sum(r_vals) / max(1, len(r_vals))

    is_slender = ink_density <= 0.155
    for sk in ("heng", "shu", "pie", "na", "dian", "ti"):
        atom = sa.get(sk)
        if not isinstance(atom, dict):
            continue
        tok = bsk.setdefault(sk, {})
        if sk == "heng":
            tok["chord_angle_deg"] = {"median": round(kangjian, 2)}
        tt_mul = 1.20 if is_slender else 1.0
        tok["thick_thin_ratio"] = {"median": round(thick_thin * tt_mul * (1.08 if sk in ("pie", "na") else 1.0), 3)}
        if pointed_tip >= 0.425:
            tok["entry_style"] = {"exposed_sharp": 0.62, "pressed": 0.28, "round": 0.10}
            tok["exit_style"] = {"pointed_hook": 0.58, "taper": 0.32, "round": 0.10}
        elif ink_density >= 0.23:
            tok["entry_style"] = {"pressed_heavy": 0.56, "round": 0.34, "exposed": 0.10}
            tok["exit_style"] = {"round_press": 0.54, "taper": 0.31, "hook": 0.15}
        env = atom.get("pressure_envelope_mean") or []
        if isinstance(env, list) and len(env) >= 6:
            leg = _fit_legendre5_from_envelope(env, contrast_boost=contrast_boost)
            adv_tok = adv.setdefault(sk, {})
            adv_tok["log_width_legendre"] = [{"median": c} for c in leg]

    clean_radicals = extract_clean_radical_bank(stage3_asset)
    prog = compile_style_program(sp, master_id=master_id, script=script)
    prog["multistage_priors"] = {
        "glyph_count": int(stage3_asset.get("glyph_count", 0) or 0),
        "support_chars": int(stage3_asset.get("support_chars", 0) or 0),
        "target_ink_density": round(ink_density, 4),
        "recommended_builder_ink_target": rec_ink_target,
        "recommended_chamfer_max": rec_chamfer_max,
        "brush_archetype": brush_archetype,
        "target_aspect_ratio": round(aspect, 4),
        "target_kangjian_deg": round(kangjian, 2),
        "target_thick_thin": round(thick_thin, 3),
        "target_pointed_tip": round(pointed_tip, 3),
        "target_square_turn": round(sq_turn, 3),
        "mean_radius_px": round(r_mean, 2),
        "clean_radical_count": len(clean_radicals),
        "clean_radicals": sorted(clean_radicals.keys()),
        "delta_ink_vs_cat": round(ink_density - float(bmm.get("ink_density_mean", ink_density) or ink_density), 4),
        "delta_aspect_vs_cat": round(aspect - float(bmm.get("aspect_mean", aspect) or aspect), 4),
        "delta_kangjian_vs_cat": round(kangjian - float(bmm.get("kangjian_mean", kangjian) or kangjian), 2),
    }
    return sp, prog


def normalize_glyph_optical_box(
    ir_doc: dict[str, Any],
    *,
    target_span: float = 780.0,
    target_center: tuple[float, float] = (500.0, 500.0),
    min_scale: float = 0.85,
    max_scale: float = 1.42,
) -> dict[str, Any]:
    """Uniformly scale and center a GlyphIR (e.g. authentic Tier-1/2 glyph) into a consistent optical em-box.

    Preserves the glyph's exact aspect ratio and stroke proportions while preventing
    authentic calligraphy crops from appearing visibly smaller than synthesized glyphs
    when typeset on the same line.
    """
    g = json.loads(json.dumps(ir_doc, ensure_ascii=False))
    strokes = g.get("strokes")
    if not isinstance(strokes, list) or not strokes:
        return g
    xs: list[float] = []
    ys: list[float] = []
    is_6dof_or_em = False
    for st in strokes:
        cl_em = st.get("centerline_em")
        cl = st.get("centerline")
        if isinstance(cl_em, list) and cl_em and isinstance(cl_em[0], (list, tuple)):
            is_6dof_or_em = True
            for pt in cl_em:
                if len(pt) >= 2:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
        elif isinstance(cl, dict) and isinstance(cl.get("knots"), list):
            is_6dof_or_em = True
            for k in cl["knots"]:
                if isinstance(k, dict) and "x_em" in k and "y_em" in k:
                    xs.append(float(k["x_em"]))
                    ys.append(float(k["y_em"]))
        else:
            for pt in (cl if isinstance(cl, list) else None) or st.get("points") or []:
                if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                    xs.append(float(pt[0]))
                    ys.append(float(pt[1]))
                elif isinstance(pt, dict) and "x" in pt and "y" in pt:
                    xs.append(float(pt["x"]))
                    ys.append(float(pt["y"]))
    if len(xs) < 2:
        return g
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    span = max(x1 - x0, y1 - y0)
    if span < 20.0:
        return g
    # For already em-normalized 6-DoF/canonical glyphs, only gently lift overly tiny compact boxes
    # (e.g. 口/旧/四/曰/回/田 with span < 580) without disturbing normal full-span glyphs.
    if is_6dof_or_em:
        if len(strokes) < 3 or span >= 620.0:
            return g
        eff_target = 640.0 if len(strokes) <= 5 else 680.0
        scale = max(1.0, min(1.22, eff_target / span))
    else:
        scale = max(float(min_scale), min(float(max_scale), float(target_span) / span))
    w_span, h_span = max(20.0, x1 - x0), max(20.0, y1 - y0)
    scale_x = scale
    scale_y = scale
    # Gentle optical height recovery for naturally wide authentic glyphs (e.g. 和)
    # so they keep their wide character without looking noticeably short on the same line.
    if w_span > 1.15 * h_span:
        scale_y = scale * min(1.14, (w_span / h_span) ** 0.32)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    tcx, tcy = float(target_center[0]), float(target_center[1])

    def _map_xy(x: float, y: float) -> tuple[float, float]:
        return round(tcx + (x - cx) * scale_x, 2), round(tcy + (y - cy) * scale_y, 2)

    for st in strokes:
        cl_d = st.get("centerline")
        if isinstance(cl_d, dict) and isinstance(cl_d.get("knots"), list):
            for k in cl_d["knots"]:
                if isinstance(k, dict) and "x_em" in k and "y_em" in k:
                    nx, ny = _map_xy(float(k["x_em"]), float(k["y_em"]))
                    k["x_em"] = nx
                    k["y_em"] = ny
        for ck in ("centerline", "centerline_em", "centerline_mean_em"):
            cl = st.get(ck)
            if isinstance(cl, list):
                new_cl = []
                for pt in cl:
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2:
                        nx, ny = _map_xy(float(pt[0]), float(pt[1]))
                        new_cl.append([nx, ny] + list(pt[2:]))
                    elif isinstance(pt, dict) and "x" in pt and "y" in pt:
                        nx, ny = _map_xy(float(pt["x"]), float(pt["y"]))
                        p2 = dict(pt)
                        p2["x"], p2["y"] = nx, ny
                        new_cl.append(p2)
                    else:
                        new_cl.append(pt)
                st[ck] = new_cl
        # Scale widths proportionally with optical box (with slight damping so strokes stay crisp)
        w_scale = scale ** 0.85
        for wk in ("widths", "widths_em", "width_left_em", "width_right_em", "half_widths", "radii"):
            warr = st.get(wk)
            if isinstance(warr, list):
                st[wk] = [round(max(1.0, float(w) * w_scale), 3) for w in warr]
        if isinstance(st.get("width"), (int, float)):
            st["width"] = round(max(1.0, float(st["width"]) * w_scale), 3)
        for ok in ("outline", "polygon", "contour"):
            poly = st.get(ok)
            if isinstance(poly, list) and poly and isinstance(poly[0], (list, tuple)):
                st[ok] = [list(_map_xy(float(p[0]), float(p[1]))) for p in poly if len(p) >= 2]
    prov = g.setdefault("provenance", {})
    prov["optical_box_scale"] = round(scale, 4)
    return g


def check_glyph_structural_completeness(
    cand_ir: dict[str, Any],
    ref_ir: dict[str, Any],
    *,
    min_stroke_ratio: float = 0.65,
    max_edge_recession: float = 0.22,
) -> tuple[bool, str | None]:
    """Verify a candidate GlyphIR did not drop a radical (e.g. missing top 宀 or left 氵).

    Compares stroke count and 4-edge bounding-box coverage against a canonical reference IR.
    """
    c_sts = cand_ir.get("strokes") or []
    r_sts = ref_ir.get("strokes") or []
    if not c_sts or not r_sts:
        return False, "empty_strokes"
    if len(r_sts) >= 4 and len(c_sts) < max(2, int(math.floor(len(r_sts) * min_stroke_ratio))):
        return False, f"stroke_drop:{len(c_sts)}<{len(r_sts)}"

    def _bbox(sts: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
        xs: list[float] = []
        ys: list[float] = []
        for st in sts:
            pts = (
                st.get("centerline_em")
                or st.get("centerline_mean_em")
                or st.get("centerline")
                or st.get("points")
                or []
            )
            for p in pts:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    xs.append(float(p[0]))
                    ys.append(float(p[1]))
                elif isinstance(p, dict) and "x" in p and "y" in p:
                    xs.append(float(p["x"]))
                    ys.append(float(p["y"]))
        if len(xs) < 2:
            return None
        return min(xs), max(xs), min(ys), max(ys)

    cb = _bbox(c_sts)
    rb = _bbox(r_sts)
    if cb is None or rb is None:
        return False, "degenerate_bbox"
    rx0, rx1, ry0, ry1 = rb
    cx0, cx1, cy0, cy1 = cb
    rw, rh = max(100.0, rx1 - rx0), max(100.0, ry1 - ry0)
    # Normalize both boxes to their own centers/spans? No: canonical and yanshi-fit share the 0..1000 em space.
    # A missing top radical (e.g. 宀 in 寒) leaves a large gap at the top edge (cy0 >> ry0) and shrinks height.
    if (cy0 - ry0) / rh > max_edge_recession and (cy1 - cy0) < 0.82 * rh:
        return False, f"top_component_missing:{(cy0 - ry0) / rh:.2f}"
    if (ry1 - cy1) / rh > max_edge_recession and (cy1 - cy0) < 0.82 * rh:
        return False, f"bottom_component_missing:{(ry1 - cy1) / rh:.2f}"
    if (cx0 - rx0) / rw > max_edge_recession and (cx1 - cx0) < 0.82 * rw:
        return False, f"left_component_missing:{(cx0 - rx0) / rw:.2f}"
    if (rx1 - cx1) / rw > max_edge_recession and (cx1 - cx0) < 0.82 * rw:
        return False, f"right_component_missing:{(rx1 - cx1) / rw:.2f}"
    return True, None


def apply_master_calligraphy_calibration(
    ir_doc: dict[str, Any],
    style_program: dict[str, Any],
    *,
    aspect_scale_x: float = 1.0,
    aspect_scale_y: float = 1.0,
    kangjian_shear_deg: float | None = None,
    width_scale: float = 1.0,
) -> dict[str, Any]:
    """Transfer Stage-3 master posture (horizontal-only kangjian shear) and corner-aware brush dynamics.

    Supports both simple list ``centerline``/``widths`` IRs and ``yanshi-fit`` 6-DoF
    ``polyline_6dof`` IRs (``centerline.knots`` + ``centerline_em`` + ``widths_em``/``width_left_em``/``width_right_em``).
    """
    g = json.loads(json.dumps(ir_doc, ensure_ascii=False))
    strokes = g.get("strokes")
    if not isinstance(strokes, list) or not strokes:
        return g

    mp = (style_program.get("multistage_priors") or {}) if isinstance(style_program, dict) else {}
    ink_density = float(mp.get("target_ink_density", 0.20) or 0.20)
    archetype = str(mp.get("brush_archetype") or "").strip().lower()
    is_stele_kai = archetype == "stele_kai"
    is_xiaokai = archetype == "xiaokai"
    is_wild_cursive = archetype == "wild_cursive"
    is_slender = (not is_stele_kai and not is_xiaokai and not is_wild_cursive) and (archetype == "shoujin" or ink_density <= 0.155)
    is_plump = (not is_stele_kai and not is_xiaokai and not is_wild_cursive) and (archetype == "dongpo" or ink_density >= 0.22)

    eff_sx = float(aspect_scale_x)
    eff_sy = float(aspect_scale_y)
    if len(strokes) <= 3 and eff_sy < 1.0:
        eff_sy = 1.0

    if kangjian_shear_deg is None:
        raw_kj = float(mp.get("target_kangjian_deg", -4.0) or -4.0)
        if is_slender:
            kangjian_shear_deg = max(-9.2, min(2.0, raw_kj * 0.85))
        elif is_stele_kai:
            kangjian_shear_deg = max(-6.5, min(1.0, raw_kj * 0.82))
        elif is_xiaokai:
            kangjian_shear_deg = max(-4.5, min(1.0, raw_kj * 0.72))
        elif is_wild_cursive:
            kangjian_shear_deg = max(-4.0, min(2.0, raw_kj * 0.65))
        elif is_plump:
            kangjian_shear_deg = max(-4.0, min(1.5, raw_kj * 0.78))
        else:
            kangjian_shear_deg = max(-7.5, min(2.0, raw_kj * 0.60))

    tan_kj = math.tan(math.radians(float(kangjian_shear_deg)))

    def _extract_pts(st: dict[str, Any]) -> list[list[float]]:
        cl_em = st.get("centerline_em")
        if isinstance(cl_em, list) and len(cl_em) >= 2 and isinstance(cl_em[0], (list, tuple)):
            return [[float(p[0]), float(p[1])] for p in cl_em if len(p) >= 2]
        cl = st.get("centerline")
        if isinstance(cl, dict) and isinstance(cl.get("knots"), list) and len(cl["knots"]) >= 2:
            out = []
            for k in cl["knots"]:
                if isinstance(k, dict) and "x_em" in k and "y_em" in k:
                    out.append([float(k["x_em"]), float(k["y_em"])])
            if len(out) >= 2:
                return out
        if isinstance(cl, list) and len(cl) >= 2:
            if isinstance(cl[0], (list, tuple)):
                return [[float(p[0]), float(p[1])] for p in cl if len(p) >= 2]
            if isinstance(cl[0], dict) and "x" in cl[0] and "y" in cl[0]:
                return [[float(p["x"]), float(p["y"])] for p in cl if "x" in p and "y" in p]
        cl_m = st.get("centerline_mean_em")
        if isinstance(cl_m, list) and len(cl_m) >= 2 and isinstance(cl_m[0], (list, tuple)):
            return [[float(p[0]), float(p[1])] for p in cl_m if len(p) >= 2]
        return []

    def _extract_widths(st: dict[str, Any], n_pts: int) -> tuple[list[float] | None, list[float] | None]:
        """Return (left_widths, right_widths) aligned to n_pts."""
        wl = st.get("width_left_em")
        wr = st.get("width_right_em")
        if isinstance(wl, list) and isinstance(wr, list) and len(wl) == n_pts and len(wr) == n_pts:
            return [float(v) for v in wl], [float(v) for v in wr]
        cl = st.get("centerline")
        if isinstance(cl, dict) and isinstance(cl.get("knots"), list) and len(cl["knots"]) == n_pts:
            if all(isinstance(k, dict) and "width_left_em" in k and "width_right_em" in k for k in cl["knots"]):
                return [float(k["width_left_em"]) for k in cl["knots"]], [float(k["width_right_em"]) for k in cl["knots"]]
        for wk in ("widths_em", "widths"):
            warr = st.get(wk)
            if isinstance(warr, list) and len(warr) == n_pts:
                half = [float(v) * 0.5 for v in warr]
                return half, list(half)
        hw = st.get("half_widths")
        if isinstance(hw, list) and len(hw) == n_pts:
            vals = [float(v) for v in hw]
            return vals, list(vals)
        return None, None

    xs: list[float] = []
    ys: list[float] = []
    for st in strokes:
        for pt in _extract_pts(st):
            xs.append(pt[0])
            ys.append(pt[1])
    if len(xs) < 2:
        return g
    w_raw = max(1.0, max(xs) - min(xs))
    h_raw = max(1.0, max(ys) - min(ys))
    # Auto-align unseen glyph proportions to authentic master posture when caller leaves aspect scales at 1.0
    raw_aspect = w_raw / max(1.0, h_raw)
    if eff_sx == 1.0 and eff_sy == 1.0 and len(strokes) >= 3:
        if is_slender and raw_aspect > 0.84:
            # Zhao Ji Shoujin: tall, aristocratic slender posture (dense glyphs breathe +4% fuller)
            eff_sx = max(0.85, min(0.93, 0.87 / raw_aspect))
            if len(strokes) >= 10:
                eff_sx = min(0.96, eff_sx * 1.04)
                eff_sy = 1.04
        elif is_stele_kai and raw_aspect > 0.84:
            # Ouyang Xun Jiuchenggong: tall, erect, dignified Tang-stele posture
            eff_sx = max(0.84, min(0.92, 0.87 / raw_aspect))
        elif is_xiaokai and raw_aspect < 1.04 and len(strokes) >= 4:
            # Zhong Shaojing Lingfei: graceful, slightly broad & airy Tang small-regular posture
            eff_sx = min(1.06, max(1.01, 1.02 / max(0.80, raw_aspect)))
            if h_raw >= 700.0:
                eff_sy = 0.95
        elif is_wild_cursive:
            # Fu Shan wild cursive (宁拙毋巧、大小参差、倾侧跌宕):
            # Preserve organic size contrast (small nimble connectors vs bold expansive anchors)
            # and expressive axis tilt rather than Kai-style uniform centering.
            ch_val = str(g.get("char") or "")
            h_seed = sum((idx + 1) * ord(c) for idx, c in enumerate(ch_val)) * 2654435761
            u_size = ((h_seed >> 8) & 0xFFFF) / 65535.0   # [0, 1]
            u_tilt = ((h_seed >> 16) & 0xFFFF) / 65535.0  # [0, 1]
            u_asp = ((h_seed >> 4) & 0xFF) / 255.0        # [0, 1]
            n_st = len(strokes)
            if n_st <= 4:
                org_scale = 0.82 + 0.15 * u_size   # compact nimble 0.82..0.97 (小字灵动不失度)
            elif n_st <= 8:
                org_scale = 0.86 + 0.26 * u_size   # expressive mid 0.86..1.12
            else:
                org_scale = 0.98 + 0.24 * u_size   # bold anchor 0.98..1.22 (大字撑格)
            asp_jitter = 0.88 + 0.26 * u_asp       # dramatic tall-whip vs sprawling sway 0.88..1.14
            eff_sx = max(0.78, org_scale * asp_jitter)
            eff_sy = max(0.78, org_scale / math.sqrt(asp_jitter))
            # Override kangjian_shear_deg with organic alternating Fu Shan shear (-9.5°..+9.5°)
            kangjian_shear_deg = -9.5 + 19.0 * u_tilt
        elif is_plump and raw_aspect < 0.98 and len(strokes) >= 4:
            # Su Shi Dongpo: grounded, slightly broad-settled posture
            eff_sx = min(1.07, max(1.02, 0.99 / max(0.75, raw_aspect)))
            if h_raw >= 720.0:
                eff_sy = 0.96
    # Never squash already-compact glyphs vertically below safe canonical height bounds
    if not is_wild_cursive and eff_sy < 1.0 and (h_raw < 680.0 or h_raw < 0.80 * w_raw):
        eff_sy = 1.0
    cx, cy = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))

    rot_cos, rot_sin, shift_x, shift_y = 1.0, 0.0, 0.0, 0.0
    if is_wild_cursive:
        ch_val = str(g.get("char") or "")
        h_rot = sum((idx + 3) * ord(c) for idx, c in enumerate(ch_val)) * 2246822519
        u_rot = ((h_rot >> 8) & 0xFFFF) / 65535.0
        u_sx = ((h_rot >> 16) & 0xFF) / 255.0
        u_sy = ((h_rot >> 24) & 0xFF) / 255.0
        rot_rad = math.radians(-10.5 + 21.0 * u_rot)
        rot_cos = math.cos(rot_rad)
        rot_sin = math.sin(rot_rad)
        shift_x = -32.0 + 64.0 * u_sx
        shift_y = -28.0 + 56.0 * u_sy

    def _xform_xy(x: float, y: float) -> tuple[float, float]:
        dx = (x - cx) * eff_sx
        dy = (y - cy) * eff_sy + dx * tan_kj
        if rot_sin != 0.0:
            rx = dx * rot_cos - dy * rot_sin
            ry = dx * rot_sin + dy * rot_cos
            return cx + rx + shift_x, cy + ry + shift_y
        return cx + dx, cy + dy

    def _resample_poly_lr(
        pts: list[list[float]],
        wl: list[float] | None,
        wr: list[float] | None,
        knots_orig: list[dict[str, Any]] | None,
        target_n: int,
    ) -> tuple[list[list[float]], list[float] | None, list[float] | None, list[dict[str, Any]] | None]:
        if len(pts) >= target_n or len(pts) < 2:
            return pts, wl, wr, knots_orig
        dists = [0.0]
        for a, b in zip(pts, pts[1:]):
            dists.append(dists[-1] + math.hypot(b[0] - a[0], b[1] - a[1]))
        total = dists[-1]
        if total < 1e-6:
            return pts, wl, wr, knots_orig
        out_p: list[list[float]] = []
        out_wl: list[float] | None = [] if (wl is not None and len(wl) == len(pts)) else None
        out_wr: list[float] | None = [] if (wr is not None and len(wr) == len(pts)) else None
        out_k: list[dict[str, Any]] | None = [] if (knots_orig is not None and len(knots_orig) == len(pts)) else None
        for k in range(target_n):
            u = total * (k / (target_n - 1))
            seg = 0
            while seg + 1 < len(dists) - 1 and dists[seg + 1] < u:
                seg += 1
            seg_len = max(1e-6, dists[seg + 1] - dists[seg])
            alpha = max(0.0, min(1.0, (u - dists[seg]) / seg_len))
            nx = pts[seg][0] + (pts[seg + 1][0] - pts[seg][0]) * alpha
            ny = pts[seg][1] + (pts[seg + 1][1] - pts[seg][1]) * alpha
            out_p.append([round(nx, 2), round(ny, 2)])
            if out_wl is not None and wl is not None:
                out_wl.append(round(wl[seg] + (wl[seg + 1] - wl[seg]) * alpha, 3))
            if out_wr is not None and wr is not None:
                out_wr.append(round(wr[seg] + (wr[seg + 1] - wr[seg]) * alpha, 3))
            if out_k is not None and knots_orig is not None:
                base_k = dict(knots_orig[seg])
                base_k["x_em"] = round(nx, 2)
                base_k["y_em"] = round(ny, 2)
                if out_wl is not None and out_wr is not None:
                    base_k["width_left_em"] = out_wl[-1]
                    base_k["width_right_em"] = out_wr[-1]
                out_k.append(base_k)
        return out_p, out_wl, out_wr, out_k

    def _find_corner_indices(pts: list[list[float]], min_turn_deg: float = 38.0) -> list[tuple[int, float, float, float]]:
        n = len(pts)
        if n < 5:
            return []
        corners: list[tuple[int, float, float, float]] = []
        win = 1 if n <= 10 else 2
        for i in range(win, n - win):
            v1x = pts[i][0] - pts[i - win][0]
            v1y = pts[i][1] - pts[i - win][1]
            v2x = pts[i + win][0] - pts[i][0]
            v2y = pts[i + win][1] - pts[i][1]
            l1 = math.hypot(v1x, v1y)
            l2 = math.hypot(v2x, v2y)
            if l1 < 18.0 or l2 < 18.0:
                continue
            cos_t = max(-1.0, min(1.0, (v1x * v2x + v1y * v2y) / (l1 * l2)))
            turn = math.degrees(math.acos(cos_t))
            if turn >= min_turn_deg:
                corners.append((i, turn, v1x / l1, v2y / l2))
        kept: list[tuple[int, float, float, float]] = []
        for item in sorted(corners, key=lambda c: c[1], reverse=True):
            if all(abs(item[0] - k[0]) > 2 for k in kept):
                kept.append(item)
        return sorted(kept, key=lambda c: c[0])

    for st in strokes:
        kind = str(st.get("kind") or "").lower()
        raw_pts = _extract_pts(st)
        if len(raw_pts) < 2:
            continue
        pts = [[round(_xform_xy(p[0], p[1])[0], 2), round(_xform_xy(p[0], p[1])[1], 2)] for p in raw_pts]
        wl, wr = _extract_widths(st, len(pts))
        cl_dict = st.get("centerline") if isinstance(st.get("centerline"), dict) else None
        knots_orig = cl_dict.get("knots") if (cl_dict and isinstance(cl_dict.get("knots"), list) and len(cl_dict["knots"]) == len(pts)) else None

        target_n = 11 if is_slender else 9
        if len(pts) < target_n:
            pts, wl, wr, knots_orig = _resample_poly_lr(pts, wl, wr, knots_orig, target_n)

        corners = _find_corner_indices(pts, min_turn_deg=38.0)
        corner_map = {c[0]: c for c in corners}
        chord_dx = pts[-1][0] - pts[0][0]
        chord_dy = pts[-1][1] - pts[0][1]
        chord_len = math.hypot(chord_dx, chord_dy)

        # Detect terminal silver-hook (银钩) geometrically or by stroke kind
        hook_corner_idx: int | None = None
        if is_slender and len(pts) >= 6:
            tail_corners = [c for c in corners if c[0] >= int(len(pts) * 0.64)]
            if tail_corners:
                last_ci, last_turn, _in_dx, last_out_dy = tail_corners[-1]
                # Acute flick (upward/inward hook or explicit gou/zhe_gou)
                if "gou" in kind or last_out_dy < -0.15 or last_turn >= 58.0:
                    hook_corner_idx = last_ci
            elif "gou" in kind:
                hook_corner_idx = max(1, len(pts) - 3)

        if is_slender:
            if kind == "heng" and len(pts) >= 7 and chord_len >= 150.0 and chord_dx > 0 and not corners:
                # Authentic Zhao Ji oblique entry tick (兰叶起笔) + crisp exit downward pause (收笔回顿)
                pts[0][1] = round(pts[0][1] - min(6.0, chord_len * 0.013), 2)
                pts[-2][1] = round(pts[-2][1] + min(15.0, chord_len * 0.030), 2)
                pts[-1][1] = round(pts[-1][1] + min(10.0, chord_len * 0.020), 2)
            elif kind in ("pie", "na") and len(pts) >= 6 and chord_len >= 240.0 and not corners:
                # Authentic Zhao Ji graceful sweeping tail extension (长撇长捺舒展)
                tx = pts[-1][0] - pts[-2][0]
                ty = pts[-1][1] - pts[-2][1]
                tlen = math.hypot(tx, ty)
                if tlen > 1e-3:
                    ext = min(22.0, chord_len * 0.055)
                    pts[-1][0] = round(pts[-1][0] + (tx / tlen) * ext, 2)
                    pts[-1][1] = round(pts[-1][1] + (ty / tlen) * ext, 2)
            for ci, turn_deg, in_dx, out_dy in corners:
                if in_dx > 0.40 and out_dy > 0.40:
                    # Authentic Zhao Ji raised bamboo-joint shoulder (竹节折肩)
                    lift = min(22.0, 10.0 + (turn_deg - 36.0) * 0.22)
                    pts[ci][0] = round(pts[ci][0] + lift * 0.88, 2)
                    pts[ci][1] = round(pts[ci][1] - lift * 0.78, 2)
            if hook_corner_idx is not None and hook_corner_idx < len(pts) - 1:
                # Sharpen silver-hook flick (银钩出锋) slightly along outgoing vector
                vx = pts[-1][0] - pts[hook_corner_idx][0]
                vy = pts[-1][1] - pts[hook_corner_idx][1]
                vlen = math.hypot(vx, vy)
                if 14.0 <= vlen <= 180.0 and vy < 0:
                    ext = min(16.0, vlen * 0.18)
                    pts[-1][0] = round(pts[-1][0] + (vx / vlen) * ext, 2)
                    pts[-1][1] = round(pts[-1][1] + (vy / vlen) * ext, 2)
        elif is_stele_kai:
            # Ouyang Xun crisp square-chiseled stele shoulder (方折)
            for ci, turn_deg, in_dx, out_dy in corners:
                if in_dx > 0.45 and out_dy > 0.45:
                    lift = min(11.0, 5.0 + (turn_deg - 40.0) * 0.12)
                    pts[ci][0] = round(pts[ci][0] + lift * 0.72, 2)
                    pts[ci][1] = round(pts[ci][1] - lift * 0.55, 2)
        elif is_xiaokai:
            # Zhong Shaojing nimble gentle arch on long horizontals
            if kind == "heng" and len(pts) >= 7 and chord_len >= 180.0 and abs(chord_dx) > 2.2 * abs(chord_dy) and not corners:
                arch_amp = min(10.0, chord_len * 0.018)
                n_p = len(pts)
                for i in range(1, n_p - 1):
                    t = i / (n_p - 1)
                    pts[i][1] = round(pts[i][1] - arch_amp * math.sin(math.pi * t), 2)
        elif is_plump:
            if kind == "heng" and len(pts) >= 7 and chord_len >= 170.0 and abs(chord_dx) > 2.0 * abs(chord_dy) and not corners:
                arch_amp = min(16.0, chord_len * 0.026)
                n_p = len(pts)
                for i in range(1, n_p - 1):
                    t = i / (n_p - 1)
                    pts[i][1] = round(pts[i][1] - arch_amp * math.sin(math.pi * t), 2)

        # Modulate widths along stroke (both left & right)
        out_wl: list[float] | None = None
        out_wr: list[float] | None = None
        if wl is not None and wr is not None:
            n = len(wl)
            out_wl, out_wr = [], []
            for i in range(n):
                t = i / max(1, n - 1)
                if is_slender:
                    # Grounded in authentic Zhao Ji Qianziwen r(s) profiles: 铁画银钩 (compact knots, taut wire, needle tips)
                    if kind in ("pie", "ti"):
                        if t <= 0.10:
                            mod = 1.34
                        elif t <= 0.58:
                            mod = 0.56 - 0.18 * ((t - 0.10) / 0.48)
                        else:
                            mod = max(0.24, 0.38 - 0.14 * ((t - 0.58) / 0.42))
                    elif kind == "na":
                        if t <= 0.24:
                            mod = 0.38
                        elif t <= 0.74:
                            mod = 0.38 + 0.72 * ((t - 0.24) / 0.50)
                        elif t <= 0.87:
                            mod = 1.38
                        else:
                            mod = max(0.16, 1.38 - 1.22 * ((t - 0.87) / 0.13))
                    elif kind == "dian":
                        if t <= 0.20:
                            mod = 0.30
                        elif t <= 0.84:
                            mod = 0.30 + 0.86 * ((t - 0.20) / 0.64)
                        else:
                            mod = 0.58
                    elif kind == "shu" and hook_corner_idx is None:
                        if t <= 0.09:
                            mod = 1.46
                        elif t <= 0.18:
                            mod = 1.46 - 1.00 * ((t - 0.09) / 0.09)
                        elif t <= 0.78:
                            mod = 0.46
                        elif chord_len >= 220.0:
                            # Authentic Zhao Ji 悬针竖 needle-sharp exit (Qianziwen r_end/r_mid=0.30)
                            mod = max(0.16, 0.46 - 0.30 * ((t - 0.78) / 0.22))
                        else:
                            mod = 0.46 - 0.08 * ((t - 0.78) / 0.22)
                    elif kind == "heng" and not corners:
                        # Authentic Zhao Ji 铁画: compact sharp entry + long razor-thin waist + compact exit pause (1.42x)
                        if t <= 0.08:
                            mod = 1.40
                        elif t <= 0.16:
                            mod = 1.40 - 0.98 * ((t - 0.08) / 0.08)
                        elif t <= 0.84:
                            mod = 0.42
                        elif t <= 0.94:
                            mod = 1.44
                        else:
                            mod = 0.62
                    elif hook_corner_idx is not None:
                        # Authentic Zhao Ji 银钩: taut wire shaft -> crisp heel knot -> razor-sharp hook tip
                        t_hook = hook_corner_idx / max(1, n - 1)
                        if t <= 0.09:
                            mod = 1.34
                        elif i < hook_corner_idx:
                            mod = 0.44
                        elif i == hook_corner_idx:
                            mod = 1.46
                        else:
                            u = (t - t_hook) / max(1e-3, 1.0 - t_hook)
                            mod = max(0.16, 1.02 - 0.86 * u)
                    else:
                        if t <= 0.09:
                            mod = 1.30
                        elif t >= 0.88:
                            mod = max(0.24, 0.56 - 0.32 * ((t - 0.88) / 0.12))
                        else:
                            mod = 0.46
                    for ci in corner_map:
                        if hook_corner_idx is not None and ci == hook_corner_idx:
                            continue
                        dist_c = abs(i - ci)
                        if dist_c == 0:
                            mod = max(mod, 1.62)
                        elif dist_c == 1:
                            mod = max(mod, 1.02)
                elif is_plump:
                    # Grounded in authentic Su Shi Hanshi Tie r(s) profiles:
                    # smooth continuous press-lift (绵里藏针), nimble soft entry, plush resilient belly, rounded organic exit
                    if kind == "heng" and not corners:
                        # Hanshi Tie heng: 0.77 -> 1.04 (mid-arch) -> 0.83 -> 0.62
                        if t <= 0.35:
                            mod = 0.78 + 0.28 * math.sin((t / 0.35) * (math.pi * 0.5))
                        elif t <= 0.78:
                            mod = 1.06 - 0.10 * ((t - 0.35) / 0.43)
                        else:
                            mod = max(0.64, 0.96 - 0.32 * ((t - 0.78) / 0.22))
                    elif kind == "shu":
                        # Hanshi Tie shu: 0.74 -> 1.04 (meaty shaft) -> 0.74 rounded drop
                        if t <= 0.18:
                            mod = 0.78 + 0.28 * (t / 0.18)
                        elif t <= 0.82:
                            mod = 1.06 - 0.04 * abs(t - 0.50)
                        else:
                            mod = max(0.72, 1.04 - 0.32 * ((t - 0.82) / 0.18))
                    elif kind in ("pie", "ti"):
                        # Hanshi Tie pie: lush rounded sweep (0.86 -> 1.06 -> 0.72)
                        if t <= 0.20:
                            mod = 0.88 + 0.18 * (t / 0.20)
                        elif t <= 0.75:
                            mod = 1.06 - 0.16 * ((t - 0.20) / 0.55)
                        else:
                            mod = max(0.68, 0.90 - 0.22 * ((t - 0.75) / 0.25))
                    elif kind in ("na", "dian"):
                        # Hanshi Tie na/dian: grounded broad wave (0.78 -> 1.18 -> 0.74)
                        if t <= 0.45:
                            mod = 0.78 + 0.40 * math.sin((t / 0.45) * (math.pi * 0.5))
                        elif t <= 0.82:
                            mod = 1.18 - 0.14 * ((t - 0.45) / 0.37)
                        else:
                            mod = max(0.72, 1.04 - 0.32 * ((t - 0.82) / 0.18))
                    else:
                        # Smooth unhurried running-script transitions (zhe_gou: 0.92 -> 1.06 -> 0.82)
                        if t <= 0.20:
                            mod = 0.90 + 0.12 * (t / 0.20)
                        elif t <= 0.84:
                            mod = 1.02 + 0.06 * math.sin(((t - 0.20) / 0.64) * math.pi)
                        else:
                            mod = max(0.78, 1.02 - 0.24 * ((t - 0.84) / 0.16))
                    for ci in corner_map:
                        dist_c = abs(i - ci)
                        if dist_c == 0:
                            mod = max(mod, 1.18)
                        elif dist_c == 1:
                            mod = max(mod, 1.08)
                elif is_stele_kai:
                    # Grounded in authentic Ouyang Xun Jiuchenggong 54 r(s) profiles: 方峻险绝
                    if kind == "heng" and not corners:
                        if t <= 0.14:
                            mod = 1.38
                        elif t <= 0.78:
                            mod = 0.84
                        elif t <= 0.93:
                            mod = 1.26
                        else:
                            mod = 0.96
                    elif kind == "shu":
                        if t <= 0.14:
                            mod = 1.28
                        elif t <= 0.80:
                            mod = 0.94
                        else:
                            mod = max(0.42, 0.94 - 0.52 * ((t - 0.80) / 0.20))
                    elif kind in ("pie", "ti"):
                        if t <= 0.16:
                            mod = 1.24
                        elif t <= 0.68:
                            mod = 0.94 - 0.24 * ((t - 0.16) / 0.52)
                        else:
                            mod = max(0.38, 0.70 - 0.32 * ((t - 0.68) / 0.32))
                    elif kind == "na":
                        if t <= 0.24:
                            mod = 0.70
                        elif t <= 0.74:
                            mod = 0.70 + 0.78 * ((t - 0.24) / 0.50)
                        elif t <= 0.88:
                            mod = 1.48
                        else:
                            mod = max(0.36, 1.48 - 1.12 * ((t - 0.88) / 0.12))
                    else:
                        if t <= 0.14:
                            mod = 1.16
                        elif t >= 0.86:
                            mod = max(0.42, 0.96 - 0.54 * ((t - 0.86) / 0.14))
                        else:
                            mod = 0.90
                    for ci in corner_map:
                        dist_c = abs(i - ci)
                        if dist_c == 0:
                            mod = max(mod, 1.44)
                        elif dist_c == 1:
                            mod = max(mod, 1.14)
                elif is_xiaokai:
                    # Grounded in Zhong Shaojing Lingfei Jing: 清秀灵动、露锋轻盈
                    if kind == "heng" and not corners:
                        if t <= 0.10:
                            mod = 0.74 + 0.36 * (t / 0.10)
                        elif t <= 0.80:
                            mod = 0.72
                        elif t <= 0.93:
                            mod = 1.14
                        else:
                            mod = 0.72
                    elif kind == "shu":
                        if t <= 0.12:
                            mod = 1.14
                        elif t <= 0.78:
                            mod = 0.82
                        else:
                            mod = max(0.36, 0.82 - 0.46 * ((t - 0.78) / 0.22))
                    elif kind in ("pie", "ti"):
                        if t <= 0.14:
                            mod = 1.16
                        elif t <= 0.66:
                            mod = 0.82 - 0.26 * ((t - 0.14) / 0.52)
                        else:
                            mod = max(0.28, 0.56 - 0.28 * ((t - 0.66) / 0.34))
                    elif kind == "na":
                        if t <= 0.22:
                            mod = 0.58
                        elif t <= 0.74:
                            mod = 0.58 + 0.76 * ((t - 0.22) / 0.52)
                        elif t <= 0.88:
                            mod = 1.34
                        else:
                            mod = max(0.28, 1.34 - 1.06 * ((t - 0.88) / 0.12))
                    else:
                        if t <= 0.12:
                            mod = 1.06
                        elif t >= 0.86:
                            mod = max(0.34, 0.80 - 0.46 * ((t - 0.86) / 0.14))
                        else:
                            mod = 0.78
                    for ci in corner_map:
                        dist_c = abs(i - ci)
                        if dist_c == 0:
                            mod = max(mod, 1.24)
                        elif dist_c == 1:
                            mod = max(mod, 1.06)
                elif is_wild_cursive:
                    # Fu Shan wild cursive (涨墨重按 vs 游丝轻提): 3x expressive thick-thin contrast
                    if kind in ("shu", "pie", "na", "zhe", "gou", "zhe_gou"):
                        if t <= 0.18:
                            mod = 0.62 + 0.72 * (t / 0.18)
                        elif t <= 0.72:
                            mod = 1.18 + 0.30 * math.sin(((t - 0.18) / 0.54) * math.pi)
                        else:
                            mod = max(0.42, 1.18 - 0.76 * ((t - 0.72) / 0.28))
                    else:
                        if t <= 0.15:
                            mod = 0.56 + 0.48 * (t / 0.15)
                        elif t <= 0.78:
                            mod = 0.82 + 0.24 * math.sin(((t - 0.15) / 0.63) * math.pi)
                        else:
                            mod = max(0.46, 0.90 - 0.44 * ((t - 0.78) / 0.22))
                    for ci in corner_map:
                        dist_c = abs(i - ci)
                        if dist_c == 0:
                            mod = max(mod, 1.32)
                        elif dist_c == 1:
                            mod = max(mod, 1.14)
                else:
                    mod = 1.0
                out_wl.append(round(max(0.5, wl[i] * float(width_scale) * mod), 3))
                out_wr.append(round(max(0.5, wr[i] * float(width_scale) * mod), 3))

        # Write back to ALL geometry representations (6-DoF knots + flat arrays)
        if cl_dict is not None:
            if knots_orig is not None and len(knots_orig) == len(pts):
                new_knots = []
                for idx_k, k in enumerate(knots_orig):
                    nk = dict(k)
                    nk["x_em"] = pts[idx_k][0]
                    nk["y_em"] = pts[idx_k][1]
                    if out_wl is not None and out_wr is not None:
                        nk["width_left_em"] = out_wl[idx_k]
                        nk["width_right_em"] = out_wr[idx_k]
                    new_knots.append(nk)
                cl_dict["knots"] = new_knots
        elif isinstance(st.get("centerline"), list):
            st["centerline"] = pts
        if "centerline_em" in st or cl_dict is not None:
            st["centerline_em"] = pts
        if "centerline_mean_em" in st:
            st["centerline_mean_em"] = pts

        if out_wl is not None and out_wr is not None:
            full_w = [round(l + r, 3) for l, r in zip(out_wl, out_wr)]
            if "width_left_em" in st or cl_dict is not None:
                st["width_left_em"] = out_wl
            if "width_right_em" in st or cl_dict is not None:
                st["width_right_em"] = out_wr
            if "widths_em" in st or cl_dict is not None:
                st["widths_em"] = full_w
            if "widths" in st:
                st["widths"] = full_w
            if "half_widths" in st:
                st["half_widths"] = out_wl
        if isinstance(st.get("width"), (int, float)):
            st["width"] = round(max(0.8, float(st["width"]) * float(width_scale)), 3)
        for ok in ("outline", "polygon", "contour"):
            poly = st.get(ok)
            if isinstance(poly, list) and poly and isinstance(poly[0], (list, tuple)):
                st[ok] = [
                    [round(_xform_xy(float(p[0]), float(p[1]))[0], 2),
                     round(_xform_xy(float(p[0]), float(p[1]))[1], 2)]
                    for p in poly if len(p) >= 2
                ]
    # Gentle stroke-weight floor for narrow components (e.g. left 日/目 in 明/眠):
    # lift under-weighted strokes (<82% of glyph median stroke width) toward 90% of median.
    _st_means: list[tuple[dict[str, Any], float]] = []
    for st in strokes:
        warr = st.get("widths_em") or st.get("widths")
        if isinstance(warr, list) and warr:
            m_w = sum(float(v) for v in warr) / len(warr)
            if m_w > 0.5:
                _st_means.append((st, m_w))
    if not is_wild_cursive and len(_st_means) >= 4:
        _sorted_m = sorted(m for _, m in _st_means)
        _med_w = _sorted_m[len(_sorted_m) // 2]
        _floor_w = _med_w * 0.82
        _target_w = _med_w * 0.90
        for st, m_w in _st_means:
            if m_w < _floor_w:
                _boost = min(1.28, _target_w / max(1.0, m_w))
                for wk in ("widths", "widths_em", "width_left_em", "width_right_em", "half_widths"):
                    if isinstance(st.get(wk), list):
                        st[wk] = [round(float(v) * _boost, 3) for v in st[wk]]
                cl_d = st.get("centerline")
                if isinstance(cl_d, dict) and isinstance(cl_d.get("knots"), list):
                    for k in cl_d["knots"]:
                        if isinstance(k, dict):
                            if "width_left_em" in k:
                                k["width_left_em"] = round(float(k["width_left_em"]) * _boost, 3)
                            if "width_right_em" in k:
                                k["width_right_em"] = round(float(k["width_right_em"]) * _boost, 3)

    # Fu Shan wild cursive: round sharp Kai corners (篆籀圆转), add subtle organic S-wave (宁拙毋巧涩行),
    # and synthesize intra-glyph 游丝牵丝 ligatures
    if is_wild_cursive and len(strokes) >= 1:
        ch_w = str(g.get("char") or "")
        h_wave = sum((idx + 11) * ord(c) for idx, c in enumerate(ch_w)) * 1664525
        for s_idx, st in enumerate(strokes):
            pts_s = st.get("centerline_em")
            if isinstance(pts_s, list) and len(pts_s) >= 5:
                # 1. Corner rounding (篆籀圆转)
                sm = [pts_s[0]]
                for k in range(1, len(pts_s) - 1):
                    sm.append([
                        round(0.22 * pts_s[k - 1][0] + 0.56 * pts_s[k][0] + 0.22 * pts_s[k + 1][0], 2),
                        round(0.22 * pts_s[k - 1][1] + 0.56 * pts_s[k][1] + 0.22 * pts_s[k + 1][1], 2),
                    ])
                sm.append(pts_s[-1])
                # 2. Subtle organic brush wave (宁拙毋巧) on long strokes to break ruler-straight digital feel
                cdx = sm[-1][0] - sm[0][0]
                cdy = sm[-1][1] - sm[0][1]
                clen = math.hypot(cdx, cdy)
                if clen >= 135.0:
                    nx, ny = -cdy / clen, cdx / clen
                    phase = 1.0 if ((h_wave >> (s_idx % 16)) & 1) else -1.0
                    amp = min(13.5, clen * 0.026) * phase
                    n_sm = len(sm)
                    for k in range(1, n_sm - 1):
                        u = k / (n_sm - 1)
                        # Gentle S-arch + single bow so brush path feels alive on Xuan paper
                        disp = amp * (0.65 * math.sin(u * math.pi) + 0.35 * math.sin(u * 2.0 * math.pi))
                        sm[k] = [round(sm[k][0] + nx * disp, 2), round(sm[k][1] + ny * disp, 2)]
                st["centerline_em"] = sm
                if isinstance(st.get("centerline"), dict) and isinstance(st["centerline"].get("knots"), list):
                    ks = st["centerline"]["knots"]
                    if len(ks) == len(sm):
                        for k_i, k_obj in enumerate(ks):
                            k_obj["x_em"] = sm[k_i][0]
                            k_obj["y_em"] = sm[k_i][1]

        ch_val = str(g.get("char") or "")
        h_lig = sum((idx + 7) * ord(c) for idx, c in enumerate(ch_val)) * 1103515245
        max_ligs = min(5, max(1, len(strokes) // 2))
        lig_strokes: list[dict[str, Any]] = []
        for k in range(len(strokes) - 1):
            if len(lig_strokes) >= max_ligs:
                break
            p_a = strokes[k].get("centerline_em") or []
            p_b = strokes[k + 1].get("centerline_em") or []
            if len(p_a) < 2 or len(p_b) < 2:
                continue
            x0, y0 = float(p_a[-1][0]), float(p_a[-1][1])
            x1, y1 = float(p_b[0][0]), float(p_b[0][1])
            dist = math.hypot(x1 - x0, y1 - y0)
            if not (16.0 <= dist <= 265.0):
                continue
            if ((h_lig >> (k % 16)) + k) % 5 in (1, 3):
                continue
            ex = x0 - float(p_a[-2][0])
            ey = y0 - float(p_a[-2][1])
            elen = max(1e-4, math.hypot(ex, ey))
            bow = min(52.0, dist * 0.28)
            mx = 0.5 * (x0 + x1) + (ex / elen) * bow
            my = 0.5 * (y0 + y1) + (ey / elen) * bow
            lig_pts: list[list[float]] = []
            for j in range(7):
                u = j / 6.0
                inv = 1.0 - u
                bx = inv * inv * x0 + 2.0 * inv * u * mx + u * u * x1
                by = inv * inv * y0 + 2.0 * inv * u * my + u * u * y1
                lig_pts.append([round(bx, 2), round(by, 2)])
            wa_list = strokes[k].get("widths_em") or [24.0]
            base_w = float(wa_list[-1]) if wa_list else 24.0
            hair_w = max(6.8, min(14.5, base_w * 0.30))
            lig_w = [
                round(hair_w * (1.15 - 0.38 * math.sin((j / 6.0) * math.pi)), 3)
                for j in range(7)
            ]
            lig_strokes.append({
                "index": len(strokes) + len(lig_strokes),
                "kind": "ligature",
                "centerline_em": lig_pts,
                "widths_em": lig_w,
            })
        if lig_strokes:
            strokes.extend(lig_strokes)

    prov = g.setdefault("provenance", {})
    prov["master_calligraphy_calibrated"] = True
    prov["kangjian_shear_deg"] = round(float(kangjian_shear_deg), 2)
    return g


_BLOCKING_CANDIDATE_GUARD_KEYS = (
    "local_blob_downgraded",
    "trad_downgraded",
    "left_radical_downgraded",
    "canonical_structural_downgraded",
    "canonical_incomplete_downgraded",
    "vertical_spike_downgraded",
    "vertical_cluster_downgraded",
)


def candidate_has_blocking_guard_hit(manifest: dict[str, Any]) -> bool:
    """Return True if a compiled font manifest recorded any blocking candidate guard downgrade.

    Ignores benign counters such as ``near_duplicate_repaired`` or ``canonical_fallbacks_added``
    so heuristic candidate probing accurately rejects only genuinely defective glyphs (e.g. local_blob).
    """
    if not isinstance(manifest, dict):
        return False
    if manifest.get("fallback_glyphs"):
        return True
    gstats = manifest.get("candidate_guard_stats") or {}
    if not isinstance(gstats, dict):
        return False
    return any(int(gstats.get(k) or 0) > 0 for k in _BLOCKING_CANDIDATE_GUARD_KEYS)


def measure_glyph_raster_quality(
    ttf_path: Path | str,
    ch: str,
    *,
    size: int = 100,
) -> dict[str, float | int]:
    """Measure em-box ink, tight-bbox ink, local blob fraction, enclosed white counters, and box dimensions."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from scipy import ndimage

    img = Image.new("L", (size, size), 255)
    try:
        font = ImageFont.truetype(str(ttf_path), int(size * 0.78))
    except Exception:
        return {"em_ink": 0.0, "bb_ink": 0.0, "blob11": 0.0, "holes": 0, "aspect": 1.0, "bw": 0.0, "bh": 0.0}
    draw = ImageDraw.Draw(img)
    bbox = draw.textbbox((0, 0), ch, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((size - w) / 2 - bbox[0], (size - h) / 2 - bbox[1]), ch, font=font, fill=0)
    arr = np.asarray(img) < 128
    ys, xs = np.where(arr)
    if len(xs) <= 5:
        return {"em_ink": 0.0, "bb_ink": 0.0, "blob11": 0.0, "holes": 0, "aspect": 1.0, "bw": 0.0, "bh": 0.0}
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    bw, bh = float(x1 - x0 + 1), float(y1 - y0 + 1)
    crop = arr[y0:y1 + 1, x0:x1 + 1]
    em_ink = float(arr.sum()) / float((size * 0.78) ** 2)
    bb_ink = float(crop.mean())
    k = max(5, int(round(11 * (size / 120.0))))
    if k % 2 == 0:
        k += 1
    eroded = ndimage.binary_erosion(crop, structure=np.ones((k, k)))
    blob11 = float(eroded.sum()) / max(1.0, float(crop.sum()))

    # Count enclosed white counters (holes not touching tight-bbox border)
    inv = ~crop
    labeled, n_bg = ndimage.label(inv)
    border = set(labeled[0, :]) | set(labeled[-1, :]) | set(labeled[:, 0]) | set(labeled[:, -1])
    min_hole_px = max(4, int((size / 100.0) ** 2 * 5))
    holes = 0
    for lbl in range(1, n_bg + 1):
        if lbl not in border and int((labeled == lbl).sum()) >= min_hole_px:
            holes += 1

    return {
        "em_ink": round(em_ink, 4),
        "bb_ink": round(bb_ink, 4),
        "blob11": round(blob11, 4),
        "holes": int(holes),
        "aspect": round(bw / max(1.0, bh), 4),
        "bw": bw,
        "bh": bh,
    }


def evaluate_counter_preservation_penalty(
    cand_metrics: dict[str, float | int],
    ref_holes: int,
) -> float:
    """Return a strong penalty when a candidate collapses enclosed white counters (e.g. L1 泉 losing 白's counters)."""
    if ref_holes <= 0:
        return 0.0
    cand_holes = int(cand_metrics.get("holes", 0) or 0)
    if cand_holes == 0:
        return 3.5 + 0.6 * min(3, ref_holes)
    if cand_holes < ref_holes and ref_holes >= 2:
        return 0.8 * (ref_holes - cand_holes)
    return 0.0
