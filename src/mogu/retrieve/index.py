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


def _slot_id_from_key(key: Any, fallback: int = 0) -> int:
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


_STAGE3_JSON_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}
_STYLE_PACK_JSON_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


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


def _load_style_pack_cached(path: Path) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    cached = _STYLE_PACK_JSON_CACHE.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict):
        return None
    if len(_STYLE_PACK_JSON_CACHE) >= 32:
        _STYLE_PACK_JSON_CACHE.clear()
    _STYLE_PACK_JSON_CACHE[path] = (st.st_mtime_ns, st.st_size, doc)
    return doc


def _style_pack_radical_prototypes(style_pack: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Convert L2 style_pack canonical radical prototypes into retrieval bank entries.

    The corpus stage-3 radical banks only retain 30-50 high-frequency components, while
    style_pack.radical_prototypes carries up to 128 geometric prototypes. Retrieval used
    to ignore the latter, leaving many compounds (e.g. running 欢's left 又) unmatched.
    """
    if not isinstance(style_pack, dict):
        return []
    out: list[dict[str, Any]] = []
    for idx, raw in enumerate(style_pack.get("radical_prototypes") or []):
        if not isinstance(raw, dict):
            continue
        comp = str(raw.get("component_id") or raw.get("radical_key") or "").strip()
        if not comp or comp.startswith("{"):
            continue
        centerlines = raw.get("canonical_centerlines_em")
        if not isinstance(centerlines, list) or not centerlines:
            continue
        widths = raw.get("canonical_widths_em")
        if not isinstance(widths, list):
            widths = []
        kinds = [str(x) for x in (raw.get("stroke_kinds") or [])]
        slot_name = str(raw.get("component_slot_name") or raw.get("slot") or "").strip()
        if not slot_name:
            raw_slot = raw.get("component_slot", 0)
            try:
                slot_idx = int(raw_slot)
            except (TypeError, ValueError):
                slot_name = str(raw_slot or "single")
            else:
                if isinstance(raw.get("component_slot"), str) and not str(raw.get("component_slot")).lstrip("-").isdigit():
                    slot_name = str(raw.get("component_slot"))
                else:
                    op = str(style_pack.get("structure_op") or raw.get("structure_op") or "")
                    names = _SLOT_NAMES.get(op) or _SLOT_NAMES["single"]
                    slot_name = names[slot_idx] if 0 <= slot_idx < len(names) else "single"
        strokes: list[dict[str, Any]] = []
        xs: list[float] = []
        ys: list[float] = []
        for si, cl in enumerate(centerlines):
            if not isinstance(cl, list) or len(cl) < 2:
                continue
            pts: list[list[float]] = []
            for p in cl:
                if isinstance(p, (list, tuple)) and len(p) >= 2:
                    x, y = float(p[0]), float(p[1])
                    pts.append([x, y])
                    xs.append(x)
                    ys.append(y)
            if len(pts) < 2:
                continue
            w = float(widths[si]) if si < len(widths) and isinstance(widths[si], (int, float)) else 36.0
            strokes.append({
                "kind": kinds[si] if si < len(kinds) else "heng",
                "centerline_em": pts,
                "widths_em": [w] * len(pts),
            })
        if not strokes:
            continue
        bbox = [round(min(xs), 2), round(min(ys), 2), round(max(xs), 2), round(max(ys), 2)] if xs else None
        sample_count = int(raw.get("sample_count", raw.get("n", 1)) or 1)
        mean_iou = raw.get("mean_iou", raw.get("mean_soft_iou", 0.8))
        try:
            confidence = float(mean_iou) if mean_iou is not None else 0.8
        except (TypeError, ValueError):
            confidence = 0.8
        # Keep single-exemplar style-pack prototypes below multi-observation stage3 master
        # prototypes, but above unrelated zero-hit candidates (which are now filtered out).
        confidence = max(0.35, min(0.88, confidence))
        out.append({
            "schema_version": "radical-proto/2.0",
            "master_id": str(style_pack.get("master_id") or ""),
            "source_glyph_id": f"{style_pack.get('master_id') or 'style_pack'}:style_pack:{comp}:{idx}",
            "component_id": comp,
            "slot": slot_name,
            "provenance_grade": "authentic",
            "confidence": confidence,
            "stroke_kind_signature": kinds,
            "bbox_em": bbox,
            "width_ratio": raw.get("width_ratio"),
            "height_ratio": raw.get("height_ratio"),
            "aspect_ratio": raw.get("aspect_ratio"),
            "strokes": strokes,
            "_prototype_tier": "style_pack",
            "_sample_count": sample_count,
        })
    return out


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


def _target_component_shapes(chassis_rec: dict[str, Any]) -> tuple[dict[int, dict[str, float]], dict[str, float]]:
    """Extract normalized target component bbox shape targets from L1 chassis layout."""
    layout = chassis_rec.get("layout") if isinstance(chassis_rec.get("layout"), dict) else {}
    boxes = layout.get("component_boxes_em")
    comps = chassis_rec.get("components") or []
    per_slot: dict[int, dict[str, float]] = {}
    all_boxes: list[tuple[float, float, float, float]] = []
    if isinstance(boxes, list):
        for i, box in enumerate(boxes):
            if not isinstance(box, (list, tuple)) or len(box) < 4:
                continue
            try:
                x0, y0, x1, y1 = (float(box[j]) for j in range(4))
            except (TypeError, ValueError):
                continue
            w = max(1e-3, (x1 - x0) / 1000.0)
            h = max(1e-3, (y1 - y0) / 1000.0)
            if w <= 1e-3 or h <= 1e-3:
                continue
            all_boxes.append((x0, y0, x1, y1))
            slot = None
            if i < len(comps) and isinstance(comps[i], dict):
                slot = comps[i].get("slot", comps[i].get("component_slot"))
            if slot is not None:
                try:
                    slot_id = _slot_id_from_key(slot, fallback=i)
                except Exception:  # noqa: BLE001
                    slot_id = i
                per_slot.setdefault(slot_id, {"width": w, "height": h, "aspect": w / h})
    global_shape: dict[str, float] = {}
    if all_boxes:
        x0 = min(b[0] for b in all_boxes)
        y0 = min(b[1] for b in all_boxes)
        x1 = max(b[2] for b in all_boxes)
        y1 = max(b[3] for b in all_boxes)
        gw = max(1e-3, (x1 - x0) / 1000.0)
        gh = max(1e-3, (y1 - y0) / 1000.0)
        global_shape = {"width": gw, "height": gh, "aspect": gw / gh}
    return per_slot, global_shape


def _ratio_similarity(a: Any, b: float, *, log_tol: float = 0.75) -> float | None:
    """Smooth 0..1 similarity between two positive geometric ratios."""
    if isinstance(a, bool) or not isinstance(a, (int, float)) or b <= 0.0 or a <= 0.0:
        return None
    try:
        av = float(a)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(av) or av <= 0.0:
        return None
    return max(0.0, 1.0 - abs(math.log(av / b)) / max(1e-3, log_tol))


def _structure_similarity(target_op: str, proto_op: str) -> float:
    t = str(target_op or "").strip()
    p = str(proto_op or "").strip()
    if not t or not p:
        return 0.5
    if t == p:
        return 1.0
    # Both are compound operators (different split direction) still share compound structure.
    compound = {"⿰", "⿱", "⿲", "⿳", "⿴", "⿵", "⿶", "⿷", "⿸", "⿹", "⿺", "⿻"}
    if t in compound and p in compound:
        return 0.6
    return 0.2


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
    style_pack: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve top-k radical prototypes with explicit score breakdown and provenance flags."""
    bank_path = cfg.paths.layer2_dir / master_id / "radical_bank.jsonl"
    prototypes = _load_radical_bank(bank_path)
    prototype_source = "style_pack_radical_bank"
    if not prototypes:
        prototypes = _stage3_bank_prototypes(cfg, master_id, script)
        prototype_source = "corpus_stage3_radical_bank" if prototypes else "none"
    # Supplement with the richer 128-entry style_pack radical prototypes, preserving the
    # existing stage3 master/category entries for the same (component, slot) pairs.
    sp_doc = style_pack
    if sp_doc is None:
        sp_doc = _load_style_pack_cached(cfg.paths.layer2_dir / master_id / "style_pack.json")
    sp_protos = _style_pack_radical_prototypes(sp_doc)
    if sp_protos:
        covered = {
            (str(p.get("component_id") or ""), str(p.get("slot") or "single"))
            for p in prototypes
        }
        extra = [
            p for p in sp_protos
            if (str(p.get("component_id") or ""), str(p.get("slot") or "single")) not in covered
        ]
        if extra:
            if prototypes:
                prototype_source = prototype_source + "+style_pack_radical_prototypes"
            else:
                prototype_source = "style_pack_radical_prototypes"
            prototypes = list(prototypes) + extra

    target_comps = _normalize_target_components(chassis_rec)
    target_sig = chassis_rec.get("stroke_order_priors") or []
    target_slot_shapes, target_global_shape = _target_component_shapes(chassis_rec)
    target_op = str(chassis_rec.get("ids_operator") or "")
    # style_pack.retrieval_weights declares the importance of each retrieval dimension
    # (kind_sequence/component_id/structure/aspect/width_ratio/token_distance). Use it
    # instead of leaving the harvested weights inert.
    raw_rw = (sp_doc or {}).get("retrieval_weights") if isinstance(sp_doc, dict) else {}
    rw: dict[str, float] = {}
    for key in ("component_id", "kind_sequence", "structure", "aspect", "width_ratio", "token_distance"):
        try:
            val = float((raw_rw or {}).get(key, 1.0))
        except (TypeError, ValueError):
            val = 1.0
        rw[key] = val if math.isfinite(val) and val >= 0.0 else 1.0
    # Keep an explicit mild quality prior so provenance confidence is never discarded.
    w_quality = 0.25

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

        # Never pad top-k with component-mismatched radicals: they used to leak 艹/女/讠
        # etc. into requests for 欢/九 and could even mis-seed skeleton fallback.
        if comp_hit <= 0.0:
            continue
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
        # Shape/structure similarities against the target L1 chassis component box.
        slot_shape = target_slot_shapes.get(_slot_id_from_key(matched_slot, fallback=0)) or target_global_shape
        proto_aspect = proto.get("aspect_ratio")
        if proto_aspect is None and isinstance(proto.get("width_ratio"), (int, float)) and isinstance(proto.get("height_ratio"), (int, float)):
            if float(proto["height_ratio"]) > 1e-6:
                proto_aspect = float(proto["width_ratio"]) / float(proto["height_ratio"])
        aspect_sim_raw = _ratio_similarity(proto_aspect, slot_shape.get("aspect", 0.0)) if slot_shape else None
        width_sim_raw = _ratio_similarity(proto.get("width_ratio"), slot_shape.get("width", 0.0)) if slot_shape else None
        aspect_sim = 0.5 if aspect_sim_raw is None else aspect_sim_raw
        width_sim = 0.5 if width_sim_raw is None else width_sim_raw
        struct_sim = _structure_similarity(
            target_op,
            str(proto.get("structure_op") or proto.get("ids_operator") or ""),
        )
        token_sim = morph_sim if morphology_active else 0.5
        num = (
            rw["component_id"] * comp_hit
            + rw["kind_sequence"] * sig_sim
            + rw["structure"] * struct_sim
            + rw["aspect"] * aspect_sim
            + rw["width_ratio"] * width_sim
            + rw["token_distance"] * token_sim
            + w_quality * qual
        )
        den = sum(rw.values()) + w_quality
        raw_score = num / den if den > 1e-9 else 0.0
        if grade == "imitation_A":
            raw_score *= 0.5  # Section 5.4 hard penalty for imitation materials
        if (not math.isfinite(raw_score)) or raw_score <= 0.05:
            continue
        breakdown = {
            "component_hit": round(comp_hit, 3),
            "signature_similarity": round(sig_sim, 3),
            "structure_similarity": round(struct_sim, 3),
            "aspect_similarity": round(aspect_sim, 3),
            "width_similarity": round(width_sim, 3),
            "token_similarity": round(token_sim, 3),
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
