"""Read-only migration utilities for L0 structural chassis (fixing legacy field mismatches)."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

ROLE_TO_STROKE_KIND = {
    "primary": "heng",
    "frame": "shu",
    "secondary": "pie",
    "accent": "dian",
    "base": "heng",
    "hook": "gou",
    "na": "na",
    "ti": "ti",
}


def migrate_l0_chassis(src_jsonl: Path, dst_jsonl: Path) -> dict[str, Any]:
    """Migrate legacy topology_chassis_10k.jsonl into canonical os/v2/layer0_structural/chassis_10k.jsonl.

    Fixes the v1 field-mismatch bugs:
      - Preserves non-null `ids_operator` derived from `structure_op`
      - Preserves structured `components` (`[{"slot": ..., "radical": ...}]`), never stringified dicts
      - Populates deterministic `stroke_order_priors` from `stroke_roles`
    """
    dst_jsonl.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst_jsonl.name}.", suffix=".tmp", dir=str(dst_jsonl.parent))
    os.close(fd)
    tmp = Path(tmp_name)
    count = 0
    ops_seen: set[str] = set()
    try:
        with src_jsonl.open("r", encoding="utf-8") as fin, tmp.open("w", encoding="utf-8") as fout:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                op = row.get("structure_op") or row.get("ids_operator") or "single"
                ops_seen.add(op)
                raw_comps = row.get("components") or []
                comps: list[dict[str, str]] = []
                for comp in raw_comps:
                    if isinstance(comp, dict):
                        comps.append({
                            "slot": str(comp.get("slot", "single")),
                            "radical": str(comp.get("radical") or comp.get("char") or row.get("char", "")),
                        })
                    else:
                        comps.append({"slot": "single", "radical": str(comp)})
                if not comps:
                    comps = [{"slot": "single", "radical": str(row.get("char", ""))}]
    
                roles = list(row.get("stroke_roles") or [])
                _raw_sc = row.get("stroke_count")
                stroke_count = int(_raw_sc) if (_raw_sc is not None and not isinstance(_raw_sc, bool)) else (len(roles) if roles else 1)
                if not roles:
                    roles = ["primary"] + ["secondary"] * max(0, stroke_count - 1)
                priors = [ROLE_TO_STROKE_KIND.get(str(r), "heng") for r in roles]
    
                clean = {
                    "schema_version": "l0-chassis/2.0",
                    "char": str(row["char"]),
                    "unicode": str(row.get("unicode") or (f"U+{ord(str(row['char'])[0]):04X}" if str(row.get("char") or "") else "U+0000")),
                    "ids": str(row.get("ids") or row["char"]),
                    "structure_op": op,
                    "ids_operator": op,
                    "components": comps,
                    "calligraphic_variants": list(row.get("calligraphic_variants") or []),
                    "stroke_count": stroke_count,
                    "primary_stroke_index": int(row.get("primary_stroke_index") or 0),
                    "stroke_roles": roles,
                    "stroke_order_priors": priors,
                    "topology_constraints": list(row.get("topology_constraints") or []),
                }
                fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
                count += 1
        tmp.replace(dst_jsonl)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return {"chars_migrated": count, "distinct_ops": sorted(ops_seen)}
