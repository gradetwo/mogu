"""Radical prototype bank v2 harvested from accepted GlyphIRs by component_slot."""

from __future__ import annotations

import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import is_allowed_in_style_pack
from mogu.stats.alignment import normalize_component_box
from mogu.store.repository import Repository


def build_radical_bank(
    cfg: MoguConfig,
    repo: Repository,
    master_id: str,
    *,
    include_imitation: bool = False,
) -> dict[str, Any]:
    """Harvest validated v2 radical prototypes from accepted IRs for a master."""
    out_dir = cfg.paths.layer2_dir / master_id
    out_dir.mkdir(parents=True, exist_ok=True)
    bank_path = out_dir / "radical_bank.jsonl"

    rows = repo.query_glyphs(master_id=master_id, accepted=True)
    prototypes: list[dict[str, Any]] = []
    for r in rows:
        grade = r["provenance_grade"]
        if not is_allowed_in_style_pack(grade) and not (include_imitation and grade == "imitation_A"):
            continue
        ir = repo.load_ir(r)
        by_slot: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for st in ir["strokes"]:
            cid = str(st.get("component_id") or ir["char"])
            slot = str(st.get("component_slot", "single"))
            by_slot[(cid, slot)].append(st)

        for (cid, slot), sts in by_slot.items():
            pts = np.asarray([pt for st in sts for pt in st["centerline_em"]], dtype=np.float64)
            if pts.size == 0:
                continue
            norm = normalize_component_box(pts, em_size=float(ir.get("em_size", 1000)))
            prototypes.append({
                "schema_version": "radical-proto/2.0",
                "master_id": master_id,
                "source_glyph_id": ir["glyph_id"],
                "component_id": cid,
                "slot": slot,
                "provenance_grade": grade,
                "migrated": False,
                "stroke_kind_signature": [st["kind"] for st in sts],
                "bbox_em": norm["bbox_em"],
                "width_ratio": norm["width_ratio"],
                "height_ratio": norm["height_ratio"],
                "aspect_ratio": norm["aspect_ratio"],
                "confidence": float(r["confidence"]),
                "strokes": sts,
            })

    prototypes.sort(key=lambda p: (-p["confidence"], p["component_id"], p["slot"]))
    fd, tmp_name = tempfile.mkstemp(
        dir=str(bank_path.parent), prefix=f".{bank_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(json.dumps(p, ensure_ascii=False) for p in prototypes) + ("\n" if prototypes else ""))
        os.replace(tmp_name, bank_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return {"master_id": master_id, "prototype_count": len(prototypes), "path": str(bank_path)}
