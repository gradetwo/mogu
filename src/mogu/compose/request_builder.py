"""Build yanshi-fit style_fit_request.json from L1 skeleton, L2 style pack, and retrieval."""

from __future__ import annotations

import json
from typing import Any

from mogu.config import MoguConfig
from mogu.ir.canonical import canonical_sha256
from mogu.retrieve.index import retrieve_for_char
from mogu.ir.canonical import canonical_script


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


def _find_skeleton_entry(cfg: MoguConfig, script: str, char: str) -> tuple[dict[str, Any] | None, str]:
    cat = canonical_script(script)
    jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
    if not jsonl.exists():
        return None, "missing"
    with jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("char") == char:
                return row, str(row.get("version", "2.0.0"))
    return None, "2.0.0"


def _load_style_pack(cfg: MoguConfig, master_id: str) -> dict[str, Any] | None:
    sp_path = cfg.paths.layer2_dir / master_id / "style_pack.json"
    if not sp_path.exists():
        return None
    return json.loads(sp_path.read_text(encoding="utf-8"))




def convert_mogu_style_pack_to_yanshi_ir(
    style_pack: dict[str, Any] | None,
    *,
    master_id: str,
    script: str,
) -> dict[str, Any]:
    """Convert mogu L2 style_pack.json into yanshi@next StylePackIr (callig-style-pack/2.0)."""
    sp = style_pack or {}
    mat = sp.get("material") or {}
    fitted_material: dict[str, Any] = {}
    for k, v in mat.items():
        if isinstance(v, dict) and "median" in v:
            fitted_material[k] = float(v["median"])
        elif isinstance(v, (int, float, str)):
            fitted_material[k] = v

    stroke_kind_distributions: dict[str, Any] = {}
    raw_tokens = sp.get("style_tokens") or {}
    if isinstance(raw_tokens, dict):
        for k, v in raw_tokens.items():
            if isinstance(v, dict):
                stroke_kind_distributions[k] = dict(v)

    return {
        "ir_version": "callig-style-pack/2.0",
        "master_id": master_id,
        "script": canonical_script(script),
        "version": str(sp.get("version", "2.0.0")),
        "fitted_material": fitted_material,
        "stroke_kind_distributions": stroke_kind_distributions,
        "slot_distributions": dict(sp.get("slot_distributions") or {}),
        "radical_prototypes": list(sp.get("radical_prototypes") or []),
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
) -> dict[str, Any]:
    """Construct a deterministic style_fit_request.json payload."""
    if skeleton_index is not None:
        skeleton_entry = skeleton_index.get(char)
        skeleton_version = str(
            (skeleton_entry or {}).get("version") or skeleton_version_override or "2.0.0"
        )
    else:
        skeleton_entry, skeleton_version = _find_skeleton_entry(cfg, script, char)
    style_pack = style_pack_doc if style_pack_doc is not None else _load_style_pack(cfg, master_id)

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
    if style_pack:
        for k, v in style_pack.get("material", {}).items():
            if isinstance(v, dict) and "median" in v:
                med = float(v["median"])
                mad = max(0.05, float(v.get("mad", 0.1)))
                material_bounds[k] = {
                    "median": med,
                    "min": round(max(0.0, med - 2.0 * mad), 4),
                    "max": round(med + 2.0 * mad, 4),
                }

    yanshi_style_pack = convert_mogu_style_pack_to_yanshi_ir(style_pack, master_id=master_id, script=script)
    payload: dict[str, Any] = {
        "schema_version": "style-fit-request/1.0",
        "text": char,
        "master": master_id,
        "master_id": master_id,
        "char": char,
        "script": canonical_script(script),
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
    payload["request_sha256"] = canonical_sha256(payload)
    return payload
