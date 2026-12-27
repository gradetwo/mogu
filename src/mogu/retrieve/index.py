"""Explainable radical prototype and analogy glyph retrieval for unseen characters."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.retrieve.signatures import stroke_signature_similarity
from mogu.stats.alignment import resample_centerline
from mogu.ir.canonical import canonical_script

_SLOT_NAMES: dict[str, list[str]] = {
    "⿰": ["left", "right"],
    "⿱": ["top", "bottom"],
    "⿲": ["left", "middle", "right"],
    "⿳": ["top", "middle", "bottom"],
    "⿴": ["outer", "inner"],
    "⿵": ["outer", "inner"],
    "⿶": ["outer", "inner"],
    "⿷": ["outer", "inner"],
    "⿸": ["outer", "inner"],
    "⿹": ["outer", "inner"],
    "⿺": ["outer", "inner"],
    "⿻": ["outer", "inner"],
    "single": ["single"],
}

_RADICAL_BANK_CACHE: dict[Path, tuple[int, int, list[dict[str, Any]]]] = {}


def _load_radical_bank(bank_path: Path) -> list[dict[str, Any]]:
    try:
        st = bank_path.stat()
    except OSError:
        return []
    cached = _RADICAL_BANK_CACHE.get(bank_path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        items = [json.loads(line) for line in bank_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return []
    _RADICAL_BANK_CACHE[bank_path] = (st.st_mtime_ns, st.st_size, items)
    return items


def _normalize_target_components(chassis_rec: dict[str, Any]) -> list[dict[str, Any]]:
    """Accept both legacy dict components and Stage 3 string component lists."""
    raw = chassis_rec.get("components") or []
    slots = chassis_rec.get("component_slots") or []
    op = str(chassis_rec.get("ids_operator") or "single")
    names = _SLOT_NAMES.get(op) or _SLOT_NAMES["single"]
    out: list[dict[str, Any]] = []
    for i, c in enumerate(raw):
        if isinstance(c, dict):
            rad = str(c.get("radical") or c.get("char") or c.get("component") or "")
            slot = c.get("slot", c.get("component_slot", names[min(i, len(names) - 1)] if len(raw) > 1 else "single"))
            if rad:
                out.append({"slot": slot, "radical": rad})
            continue
        rad = str(c)
        slot: Any = names[min(i, len(names) - 1)] if len(raw) > 1 else "single"
        if i < len(slots) and isinstance(slots[i], dict) and slots[i].get("slot") is not None:
            slot = slots[i]["slot"]
        out.append({"slot": slot, "radical": rad})
    return out


_STAGE3_JSON_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _load_json_cached(path: Path) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    cached = _STAGE3_JSON_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict):
        return None
    if len(_STAGE3_JSON_CACHE) >= 128:
        _STAGE3_JSON_CACHE.clear()
    _STAGE3_JSON_CACHE[path] = (st.st_mtime_ns, st.st_size, doc)
    return doc


def _stage3_bank_prototypes(cfg: MoguConfig, master_id: str, script: str | None) -> list[dict[str, Any]]:
    """Fallback to Stage 3 category/master exported radical banks (with geometry)."""
    cats = [canonical_script(script)] if script else list(("kai", "running", "cursive", "clerical", "seal"))
    l2_root = cfg.paths.layer2_dir / "corpus_stage3"
    l1_root = cfg.paths.layer1_dir / "corpus_stage3"
    banks: list[tuple[str, list[dict[str, Any]]]] = []
    for cat in cats:
        d = l2_root / cat
        if not d.is_dir():
            continue
        direct = d / f"{master_id}.json"
        candidates = [direct] if direct.is_file() else sorted(d.glob("*.json"))
        for path in candidates:
            doc = _load_json_cached(path)
            if doc is None:
                continue
            if str(doc.get("master_key") or master_id) != master_id and str(doc.get("calligrapher") or "") != master_id:
                continue
            bank = doc.get("radical_bank") or []
            if isinstance(bank, list) and any(isinstance(e, dict) and e.get("strokes") for e in bank):
                banks.append((cat, bank))
    master_banks = list(banks)
    category_banks: list[tuple[str, list[dict[str, Any]]]] = []
    for cat in cats:
        p = l1_root / cat / "master_skeleton.json"
        if not p.is_file():
            continue
        doc = _load_json_cached(p)
        if doc is None:
            continue
        bank = doc.get("radical_bank") or []
        if isinstance(bank, list) and any(isinstance(e, dict) and e.get("strokes") for e in bank):
            category_banks.append((cat, bank))
    # Master prototypes always take priority; category prototypes only fill components
    # absent from the (top-30) master bank, so a small master asset does not silence
    # common radicals (e.g. 木/氵) that the category skeleton has already observed.
    covered = {
        (str(e.get("component_id") or e.get("component") or ""), str(e.get("slot", "single")))
        for _cat, bank in master_banks
        for e in bank
        if isinstance(e, dict) and e.get("strokes")
    }
    banks = master_banks + [
        (
            f"{cat}:category_fallback",
            [
                e for e in bank
                if (str(e.get("component_id") or e.get("component") or ""), str(e.get("slot", "single"))) not in covered
            ],
        )
        for cat, bank in category_banks
    ]
    prototypes: list[dict[str, Any]] = []
    for cat_label, bank in banks:
        cat = cat_label.split(":", 1)[0]
        for e in bank:
            if not isinstance(e, dict) or not e.get("strokes"):
                continue
            comp = str(e.get("component_id") or e.get("component") or "")
            if not comp:
                continue
            prototypes.append({
                "schema_version": "radical-proto/2.0",
                "master_id": master_id,
                "source_glyph_id": str(e.get("source_glyph_id") or e.get("source_record_id") or f"stage3:{cat}:{comp}"),
                "component_id": comp,
                "slot": e.get("slot", "single"),
                "provenance_grade": str(e.get("provenance_grade") or "authentic"),
                "confidence": float(e.get("confidence", 0.5) or 0.5),
                "stroke_kind_signature": list(e.get("stroke_kind_signature") or []),
                "bbox_em": e.get("bbox_em"),
                "width_ratio": e.get("width_ratio"),
                "height_ratio": e.get("height_ratio"),
                "aspect_ratio": e.get("aspect_ratio"),
                "strokes": e.get("strokes") or [],
                "_stage3_category": cat,
            })
    return prototypes


def _build_prototype_geometry(proto: dict[str, Any]) -> dict[str, Any]:
    """Resample stroke geometry only for selected top-k prototypes."""
    geom_strokes: list[dict[str, Any]] = []
    for st in proto.get("strokes") or []:
        cl = st.get("centerline_em") or []
        if not isinstance(cl, list) or len(cl) < 2:
            continue
        widths = st.get("widths_em") if isinstance(st.get("widths_em"), list) else None
        try:
            pts_k, ws_k = resample_centerline(cl, widths, k=12)
        except Exception:  # noqa: BLE001
            continue
        geom_strokes.append({
            "kind": str(st.get("kind") or "heng"),
            "component_slot": st.get("component_slot", proto.get("slot", 0)),
            "centerline_em": [[round(float(x), 2), round(float(y), 2)] for x, y in pts_k],
            "widths_em": [round(float(w), 2) for w in ws_k],
        })
    shared_slot = str(proto.get("slot", "single"))
    shared_cid = str(proto.get("component_id", ""))
    if shared_cid:
        for gs in geom_strokes:
            gs.setdefault("component_id", shared_cid)
    return {
        "bbox_em": proto.get("bbox_em"),
        "width_ratio": proto.get("width_ratio"),
        "height_ratio": proto.get("height_ratio"),
        "aspect_ratio": proto.get("aspect_ratio"),
        "source_slot": shared_slot,
        "strokes": geom_strokes,
    }


def retrieve_for_char(
    cfg: MoguConfig,
    master_id: str,
    chassis_rec: dict[str, Any],
    *,
    top_k: int = 5,
    allow_imitation: bool = False,
    allow_cross_slot: bool = True,
    morphology_prior: dict[str, Any] | None = None,
    script: str | None = None,
) -> dict[str, Any]:
    """Retrieve top-k radical prototypes with explicit score breakdown and provenance flags."""
    bank_path = cfg.paths.layer2_dir / master_id / "radical_bank.jsonl"
    prototypes = _load_radical_bank(bank_path)
    prototype_source = "style_pack_radical_bank"
    if not prototypes:
        prototypes = _stage3_bank_prototypes(cfg, master_id, script)
        prototype_source = "corpus_stage3_radical_bank" if prototypes else "none"

    target_comps = _normalize_target_components(chassis_rec)
    target_sig = chassis_rec.get("stroke_order_priors") or []

    scored: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    morphology_active = bool(
        isinstance(morphology_prior, dict)
        and isinstance(morphology_prior.get("metrics"), dict)
        and morphology_prior["metrics"]
    )
    if morphology_active:
        # Lazy import breaks the compose <-> retrieve package initialization cycle
        # (compose/__init__ imports request_builder -> retrieve.index).
        from mogu.compose.morphology_prior import morphology_similarity
    for proto in prototypes:
        grade = proto.get("provenance_grade", "authentic")
        if grade == "imitation_A" and not allow_imitation:
            continue
        if grade == "synthetic":
            continue

        comp_hit = 0.0
        matched_slot = None
        migrated = False
        for tc in target_comps:
            if tc["radical"] == proto["component_id"]:
                if str(tc["slot"]) == str(proto["slot"]):
                    comp_hit = 1.0
                    matched_slot = tc["slot"]
                    migrated = False
                    break
                elif allow_cross_slot:
                    comp_hit = max(comp_hit, 0.65)
                    matched_slot = tc["slot"]
                    migrated = True

        sig_sim = stroke_signature_similarity(target_sig, proto.get("stroke_kind_signature", []))
        _raw_q = proto.get("confidence", 0.5)
        try:
            qual = float(_raw_q) if (_raw_q is not None and not isinstance(_raw_q, bool)) else 0.5
        except (TypeError, ValueError):
            qual = 0.5
        if not math.isfinite(qual):
            qual = 0.5
        morph_sim = 0.0
        morph_residuals: dict[str, float] = {}
        if morphology_active:
            morph_sim, morph_residuals = morphology_similarity(morphology_prior, proto)
            raw_score = 0.38 * comp_hit + 0.24 * sig_sim + 0.18 * qual + 0.20 * morph_sim
        else:
            raw_score = 0.45 * comp_hit + 0.30 * sig_sim + 0.25 * qual
        if grade == "imitation_A":
            raw_score *= 0.5  # Section 5.4 hard penalty for imitation materials
        if (not math.isfinite(raw_score)) or raw_score <= 0.05:
            continue
        breakdown = {
            "component_hit": round(comp_hit, 3),
            "signature_similarity": round(sig_sim, 3),
            "quality": round(qual, 3),
            "imitation_penalty": 0.5 if grade == "imitation_A" else 1.0,
        }
        if morphology_active:
            breakdown["morphology_similarity"] = round(morph_sim, 4)
        score_rounded = round(raw_score, 4)
        entry = {
            "source_glyph_id": proto["source_glyph_id"],
            "component_id": proto["component_id"],
            "slot": proto["slot"],
            "matched_slot": matched_slot,
            "migrated": migrated,
            "provenance_grade": grade,
            "score": score_rounded,
            "breakdown": breakdown,
            "morphology_residuals": morph_residuals if morphology_active else {},
        }
        scored.append((score_rounded, entry, proto))

    scored.sort(key=lambda x: (-x[0], str(x[1].get("source_glyph_id") or ""), str(x[1].get("component_id") or ""), str(x[1].get("slot") or "")))
    top: list[dict[str, Any]] = []
    for _score, entry, proto in scored[:top_k]:
        # Preserve topological geometry (resampled centerline + width profile) only for top-k
        # candidates instead of resampling every rejected prototype in the bank.
        entry["geometry"] = _build_prototype_geometry(proto)
        top.append(entry)
    radical_available = any(item["breakdown"]["component_hit"] > 0.0 for item in top)
    return {
        "char": chassis_rec["char"],
        "master_id": master_id,
        "radical_available": radical_available,
        "fallback_reason": None if radical_available else "no_matching_master_radical_fallback_to_L1",
        "prototypes": top,
        "used_imitation": any(item["provenance_grade"] == "imitation_A" for item in top),
        "morphology_used": morphology_active,
        "prototype_source": prototype_source,
    }
