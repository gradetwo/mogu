"""Compact executable style program ('reflex cache') and residual adaptation.

Inspired by heuristic program search: compile a bulky master style_pack.json
(1-2 MB) into a tiny deterministic JSON program (~1-2 KB) capturing only the
actionable stroke/posture/curvature primitives, and adapt small-sample masters
by computing residual deltas against a large same-script base program.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

_CORE_STROKE_KINDS = ("dian", "heng", "na", "pie", "shu", "ti", "zhe")
_KIND_ALIASES = {
    "wan": "zhe", "gou": "zhe", "heng_zhe": "zhe", "zhe_gou": "zhe",
    "heng_zhe_gou": "zhe", "shu_wan_gou": "zhe", "shu_gou": "zhe",
    "heng_gou": "zhe", "lian": "heng",
}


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
    cf = style_pack.get("created_from") or {}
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


def compile_style_program(
    style_pack: dict[str, Any],
    *,
    master_id: str,
    script: str,
) -> dict[str, Any]:
    """Compile a full style_pack dict into a compact ~1.5 KB style_program."""
    cage = style_pack.get("posture_cage") or {}
    bow = style_pack.get("arch_bowing_coeff") or {}
    bsk = (style_pack.get("style_tokens") or {}).get("by_stroke_kind") or {}

    # Merge alias stroke tokens (e.g. shoujin ``zhe_gou``) into the canonical
    # token vocabulary so primitives are not silently dropped or split.
    merged_kinds: dict[str, list[tuple[dict[str, Any], float]]] = {}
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
        merged_kinds.setdefault(kind, []).append((tok, n_tok))

    def _weighted(field: str, key: str | None = None) -> float | None:
        vals: list[tuple[float, float]] = []
        for tok, n_tok in merged_kinds.get(field, []):
            raw = tok.get(key or field)
            if raw is None and key == "chord_angle_deg":
                raw = tok.get("angle_deg")
            if isinstance(raw, dict):
                raw = raw.get("median", raw.get("angle_deg"))
            val = _median(raw)
            if val is not None:
                vals.append((val, max(1.0, n_tok)))
        if not vals:
            return None
        sw = sum(w for _, w in vals)
        return _round_val(sum(v * w for v, w in vals) / sw)

    stroke_primitives: dict[str, dict[str, Any]] = {}
    for k in _CORE_STROKE_KINDS:
        entries = merged_kinds.get(k) or []
        if not entries:
            continue
        n_sum = int(sum(n for _, n in entries))
        prim: dict[str, Any] = {}
        for out_key, src_key in (
            ("thick_thin", "thick_thin_ratio"),
            ("entry_w", "entry_width_ratio"),
            ("exit_w", "exit_width_ratio"),
            ("angle", "chord_angle_deg"),
        ):
            val = _weighted(k, src_key)
            if val is not None:
                prim[out_key] = val
        prim["n"] = n_sum
        stroke_primitives[k] = prim

    return {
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

    Existing measured tokens always win; the program fills only absent per-kind
    tokens/fields and supplies canonical alias kinds such as ``zhe``.  When no
    style pack exists at all, a minimal token-only pack is synthesized so brush
    priors can still consume the compiled program instead of falling back to
    flat script defaults.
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
    field_map = (
        ("thick_thin", "thick_thin_ratio"),
        ("entry_w", "entry_width_ratio"),
        ("exit_w", "exit_width_ratio"),
        ("angle", "chord_angle_deg"),
    )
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
        for prog_key, token_key in field_map:
            if target.get(token_key) is None:
                try:
                    val = float(prim.get(prog_key))
                except (TypeError, ValueError):
                    continue
                if val == val:
                    target[token_key] = {"median": round(val, 4), "source": "style_program"}
        if not target.get("n"):
            try:
                target["n"] = int(prim.get("n", 0) or 0)
            except (TypeError, ValueError):
                target["n"] = 0
        bsk[kind] = target
        # Keep alias keys pointing at the same enriched token so repeated merges
        # never leave a stale alias copy behind.
        for existing_kind in list(bsk.keys()):
            if existing_kind == kind:
                continue
            if _KIND_ALIASES.get(existing_kind.strip().lower(), existing_kind.strip().lower()) == kind:
                bsk[existing_kind] = target
    tokens["by_stroke_kind"] = bsk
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
        if bow_raw.get(bk) is None and bow_prog.get(bk) is not None:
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
        if cage.get(pk) is None and posture_prog.get(pk) is not None:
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
    base["style_program_master_id"] = program.get("master_id")
    try:
        payload = json.dumps(program, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        # Always overwrite: a previously merged pack may carry an older program's fp.
        base["style_program_fingerprint"] = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    except (TypeError, ValueError):
        pass
    return base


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
    for k, base_v in (base_program.get("posture") or {}).items():
        tgt_v = float((raw_target.get("posture") or {}).get(k, base_v))
        d = alpha * (tgt_v - float(base_v))
        posture_delta[k] = round(d, 4)
        adapted_posture[k] = round(float(base_v) + d, 4)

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

    base_strokes = base_program.get("stroke_primitives") or {}
    target_strokes = raw_target.get("stroke_primitives") or {}
    stroke_deltas: dict[str, dict[str, float]] = {}
    adapted_strokes: dict[str, dict[str, float]] = {}
    fields = ("thick_thin", "entry_w", "exit_w", "angle")
    for kind in sorted({*base_strokes.keys(), *target_strokes.keys()}):
        base_p = base_strokes.get(kind)
        tgt_p = target_strokes.get(kind)
        if base_p is None:
            # No base family prior for this kind (e.g. shoujin-only zhe_gou):
            # copy target primitives unchanged instead of dropping the kind.
            src = dict(tgt_p or {})
            stroke_deltas[kind] = {f: 0.0 for f in fields}
            adapted_strokes[kind] = {
                **{f: round(float(src.get(f, 0.0)), 4) for f in fields},
                "n": int(src.get("n", 0) or 0),
            }
            continue
        if tgt_p is None:
            tgt_p = base_p
        n_k = max(0, int(tgt_p.get("n", 0) or 0))
        a_k = (n_k / (n_k + 40.0)) if n_k > 0 else alpha
        d_map: dict[str, float] = {}
        new_map: dict[str, float] = {"n": n_k}
        for f in fields:
            bv = float(base_p.get(f, 0.0))
            tv = float(tgt_p.get(f, bv))
            dv = a_k * (tv - bv)
            d_map[f] = round(dv, 4)
            new_map[f] = round(bv + dv, 4)
        stroke_deltas[kind] = d_map
        adapted_strokes[kind] = new_map

    adapted = {
        "schema_version": "style-program-adapted/1.0",
        "master_id": target_master_id,
        "base_master_id": base_program.get("master_id"),
        "script": base_program.get("script"),
        "glyph_count": n_target,
        "target_glyph_count": n_target,
        "shrinkage_alpha": round(alpha, 4),
        "posture": adapted_posture,
        "bowing": adapted_bow,
        "stroke_primitives": adapted_strokes,
    }
    deltas = {"posture": posture_delta, "bowing": bow_delta, "stroke_primitives": stroke_deltas}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return adapted, deltas, round(elapsed_ms, 3)


def program_byte_size(program: dict[str, Any]) -> int:
    return len(json.dumps(program, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
