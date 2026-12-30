"""Compact executable style program ('reflex cache') and residual adaptation.

Inspired by heuristic program search: compile a bulky master style_pack.json
(1-2 MB) into a tiny deterministic JSON program (~1-2 KB) capturing only the
actionable stroke/posture/curvature primitives, and adapt small-sample masters
by computing residual deltas against a large same-script base program.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

_CORE_STROKE_KINDS = ("dian", "heng", "na", "pie", "shu", "ti")


def _round_val(v: Any, ndigits: int = 4) -> float:
    try:
        return round(float(v), ndigits)
    except (TypeError, ValueError):
        return 0.0


def compile_style_program(
    style_pack: dict[str, Any],
    *,
    master_id: str,
    script: str,
) -> dict[str, Any]:
    """Compile a full style_pack dict into a compact ~1.5 KB style_program."""
    cf = style_pack.get("created_from") or {}
    cage = style_pack.get("posture_cage") or {}
    bow = style_pack.get("arch_bowing_coeff") or {}
    bsk = (style_pack.get("style_tokens") or {}).get("by_stroke_kind") or {}

    stroke_primitives: dict[str, dict[str, float]] = {}
    for k in _CORE_STROKE_KINDS:
        tok = bsk.get(k) or {}
        if not tok:
            continue
        stroke_primitives[k] = {
            "thick_thin": _round_val(
                (tok.get("thick_thin_ratio") or {}).get("median", tok.get("thick_thin", 0.0))
            ),
            "entry_w": _round_val(
                (tok.get("entry_width_ratio") or {}).get("median", tok.get("entry_w", 0.0))
            ),
            "exit_w": _round_val(
                (tok.get("exit_width_ratio") or {}).get("median", tok.get("exit_w", 0.0))
            ),
            "angle": _round_val(
                (tok.get("angle_deg") or {}).get("median", tok.get("angle", 0.0)),
                3,
            ),
            "n": int(tok.get("n", 0) or 0),
        }

    return {
        "schema_version": "style-program/1.0",
        "master_id": master_id,
        "display_name": str(style_pack.get("display_name") or style_pack.get("style_id") or master_id),
        "script": script,
        "glyph_count": int(cf.get("glyph_count", 0) or 0),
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

    stroke_deltas: dict[str, dict[str, float]] = {}
    adapted_strokes: dict[str, dict[str, float]] = {}
    for kind, base_p in (base_program.get("stroke_primitives") or {}).items():
        tgt_p = (raw_target.get("stroke_primitives") or {}).get(kind) or base_p
        n_k = max(0, int(tgt_p.get("n", 0) or 0))
        a_k = (n_k / (n_k + 40.0)) if n_k > 0 else alpha
        d_map: dict[str, float] = {}
        new_map: dict[str, float] = {"n": n_k}
        for f in ("thick_thin", "entry_w", "exit_w", "angle"):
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
        "target_glyph_count": n_target,
        "shrinkage_alpha": round(alpha, 4),
        "posture": adapted_posture,
        "bowing": raw_target.get("bowing"),
        "stroke_primitives": adapted_strokes,
    }
    deltas = {"posture": posture_delta, "stroke_primitives": stroke_deltas}
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return adapted, deltas, round(elapsed_ms, 3)


def program_byte_size(program: dict[str, Any]) -> int:
    return len(json.dumps(program, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
