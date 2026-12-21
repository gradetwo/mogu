"""Explainable radical prototype and analogy glyph retrieval for unseen characters."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.retrieve.signatures import stroke_signature_similarity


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
) -> dict[str, Any]:
    """Retrieve top-k radical prototypes with explicit score breakdown and provenance flags."""
    bank_path = cfg.paths.layer2_dir / master_id / "radical_bank.jsonl"
    prototypes = _load_radical_bank(bank_path)

    target_comps = chassis_rec.get("components") or []
    target_sig = chassis_rec.get("stroke_order_priors") or []

    scored: list[dict[str, Any]] = []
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
        raw_score = 0.45 * comp_hit + 0.30 * sig_sim + 0.25 * qual
        if grade == "imitation_A":
            raw_score *= 0.5  # Section 5.4 hard penalty for imitation materials
        if raw_score <= 0.05:
            continue
        scored.append({
            "source_glyph_id": proto["source_glyph_id"],
            "component_id": proto["component_id"],
            "slot": proto["slot"],
            "matched_slot": matched_slot,
            "migrated": migrated,
            "provenance_grade": grade,
            "score": round(raw_score, 4),
            "breakdown": {
                "component_hit": round(comp_hit, 3),
                "signature_similarity": round(sig_sim, 3),
                "quality": round(qual, 3),
                "imitation_penalty": 0.5 if grade == "imitation_A" else 1.0,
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
    }
