"""Explainable radical prototype and analogy glyph retrieval for unseen characters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.retrieve.signatures import stroke_signature_similarity
from mogu.stats.alignment import resample_centerline
from mogu.compose.morphology_prior import morphology_similarity


def _load_radical_bank(bank_path: Path) -> list[dict[str, Any]]:
    if not bank_path.exists():
        return []
    return [json.loads(line) for line in bank_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieve_for_char(
    cfg: MoguConfig,
    master_id: str,
    chassis_rec: dict[str, Any],
    *,
    top_k: int = 5,
    allow_imitation: bool = False,
    allow_cross_slot: bool = True,
    morphology_prior: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Retrieve top-k radical prototypes with explicit score breakdown and provenance flags."""
    bank_path = cfg.paths.layer2_dir / master_id / "radical_bank.jsonl"
    prototypes = _load_radical_bank(bank_path)

    target_comps = chassis_rec.get("components") or []
    target_sig = chassis_rec.get("stroke_order_priors") or []

    scored: list[dict[str, Any]] = []
    morphology_active = bool(
        isinstance(morphology_prior, dict)
        and isinstance(morphology_prior.get("metrics"), dict)
        and morphology_prior["metrics"]
    )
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
                if tc["slot"] == proto["slot"]:
                    comp_hit = 1.0
                    matched_slot = tc["slot"]
                    migrated = False
                    break
                elif allow_cross_slot:
                    comp_hit = max(comp_hit, 0.65)
                    matched_slot = tc["slot"]
                    migrated = True

        sig_sim = stroke_signature_similarity(target_sig, proto.get("stroke_kind_signature", []))
        qual = float(proto.get("confidence", 0.5))
        morph_sim = 0.0
        morph_residuals: dict[str, float] = {}
        if morphology_active:
            morph_sim, morph_residuals = morphology_similarity(morphology_prior, proto)
            raw_score = 0.38 * comp_hit + 0.24 * sig_sim + 0.18 * qual + 0.20 * morph_sim
        else:
            raw_score = 0.45 * comp_hit + 0.30 * sig_sim + 0.25 * qual
        if grade == "imitation_A":
            raw_score *= 0.5  # Section 5.4 hard penalty for imitation materials
        if raw_score <= 0.05:
            continue
        # Preserve topological geometry (resampled centerline + width profile) for the target
        # composer; scalar scores alone cannot drive master-faithful radical substitution.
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
        breakdown = {
            "component_hit": round(comp_hit, 3),
            "signature_similarity": round(sig_sim, 3),
            "quality": round(qual, 3),
            "imitation_penalty": 0.5 if grade == "imitation_A" else 1.0,
        }
        if morphology_active:
            breakdown["morphology_similarity"] = round(morph_sim, 4)
        scored.append({
            "source_glyph_id": proto["source_glyph_id"],
            "component_id": proto["component_id"],
            "slot": proto["slot"],
            "matched_slot": matched_slot,
            "migrated": migrated,
            "provenance_grade": grade,
            "score": round(raw_score, 4),
            "breakdown": breakdown,
            "morphology_residuals": morph_residuals if morphology_active else {},
            "geometry": {
                "bbox_em": proto.get("bbox_em"),
                "width_ratio": proto.get("width_ratio"),
                "height_ratio": proto.get("height_ratio"),
                "aspect_ratio": proto.get("aspect_ratio"),
                "source_slot": shared_slot,
                "strokes": geom_strokes,
            },
        })

    scored.sort(key=lambda x: -x["score"])
    top = scored[:top_k]
    radical_available = any(item["breakdown"]["component_hit"] > 0.0 for item in top)
    return {
        "char": chassis_rec["char"],
        "master_id": master_id,
        "radical_available": radical_available,
        "fallback_reason": None if radical_available else "no_matching_master_radical_fallback_to_L1",
        "prototypes": top,
        "used_imitation": any(item["provenance_grade"] == "imitation_A" for item in top),
        "morphology_used": morphology_active,
    }
