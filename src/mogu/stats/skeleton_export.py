"""First-class Target Style Skeleton Bank Export (L1-isomorphic JSONL) & Multi-Weight Derivation.

Allows exporting a full migrated master glyph set as a reusable L1-isomorphic skeleton bank
(`target_style_skeleton.jsonl`) and deriving Regular / Medium / Bold weight families in minutes
via cusp-preserving belly gain r'(s) = r(s) * (1 + gamma * sin^alpha(pi * s)).
"""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any


def derive_weight_variant_ir(
    ir_doc: dict[str, Any],
    *,
    gamma: float = 0.20,
    alpha: float = 1.2,
    weight_label: str = "Bold",
) -> dict[str, Any]:
    """Derive a weight variant from a GlyphIR using cusp-preserving belly gain.

    r'(s) = r(s) * (1 + gamma * sin^alpha(pi * s))
    Keeps sharp entry/exit tips intact (s=0, s=1 -> sin=0) while thickening or slimming the stroke belly.
    """
    out = copy.deepcopy(ir_doc)
    g = float(max(-0.45, min(0.75, gamma)))
    a = float(max(0.5, min(3.0, alpha)))

    for st in out.get("strokes") or []:
        for key in ("width_left_em", "width_right_em", "width_profile_em", "widths_em"):
            arr = st.get(key)
            if not isinstance(arr, list) or not arr:
                continue
            n = len(arr)
            new_arr: list[float] = []
            for i, v in enumerate(arr):
                s = i / max(1, n - 1) if n > 1 else 0.5
                gain = 1.0 + g * (max(0.0, math.sin(math.pi * s)) ** a)
                new_arr.append(round(max(2.0, float(v) * gain), 3))
            st[key] = new_arr
        if isinstance(st.get("width_mean_em"), (int, float)):
            # Average of sin^a(pi*s) over [0,1] is ~0.62 for a=1.2
            st["width_mean_em"] = round(max(4.0, float(st["width_mean_em"]) * (1.0 + g * 0.62)), 3)

    meta = dict(out.get("metadata") or {})
    meta["derived_weight"] = weight_label
    meta["weight_gamma"] = g
    out["metadata"] = meta
    return out


def export_target_skeleton_bank(
    glyph_irs: list[dict[str, Any]],
    out_path: Path,
    *,
    master_id: str,
    script: str,
    version: str = "2.0.0",
) -> dict[str, Any]:
    """Export migrated master GlyphIRs into an L1-isomorphic `target_style_skeleton.jsonl`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = {"authentic_direct": 0, "radical_assembled": 0, "style_transferred": 0}
    lines: list[str] = []

    for ir in glyph_irs:
        ch = str(ir.get("char") or "")
        if not ch:
            continue
        prov = ir.get("provenance") or {}
        grade = str(prov.get("provenance_grade") or ir.get("provenance_grade") or "synthetic")
        if grade in ("authentic", "tracing_copy"):
            source = "authentic_direct"
        elif str(ir.get("source") or "") == "assembled":
            source = "radical_assembled"
        else:
            source = "style_transferred"
        counts[source] = counts.get(source, 0) + 1

        strokes_out: list[dict[str, Any]] = []
        for idx, st in enumerate(ir.get("strokes") or []):
            pts = st.get("centerline_em") or []
            if len(pts) < 2:
                continue
            wl = st.get("width_left_em") or []
            wr = st.get("width_right_em") or []
            if wl and wr and len(wl) == len(wr):
                w_mean = sum(float(a) + float(b) for a, b in zip(wl, wr)) / len(wl)
            elif st.get("width_profile_em"):
                wp = [float(x) for x in st["width_profile_em"]]
                w_mean = sum(wp) / max(1, len(wp))
            else:
                w_mean = float(st.get("width_mean_em") or st.get("brush_size_em") or 36.0)
            strokes_out.append({
                "index": idx + 1,
                "kind": str(st.get("kind") or "heng"),
                "slot": int(st.get("component_slot", 0) or 0),
                "centerline_mean_em": pts,
                "width_mean_em": round(w_mean, 2),
                "width_left_em": wl,
                "width_right_em": wr,
                "entry_style": str(st.get("entry_style") or "round"),
                "exit_style": str(st.get("exit_style") or "round"),
                "corner_style": str(st.get("corner_style") or "round"),
            })

        qual = ir.get("quality") or {}
        row = {
            "schema_version": "target-skeleton-bank/2.0",
            "version": version,
            "master_id": master_id,
            "script": script,
            "char": ch,
            "glyph_id": str(ir.get("glyph_id") or ""),
            "source": source,
            "confidence": round(float(qual.get("confidence", 0.85) or 0.85), 4),
            "strokes": strokes_out,
        }
        lines.append(json.dumps(row, ensure_ascii=False, separators=(",", ":")))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{out_path.name}.", suffix=".tmp", dir=str(out_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + ("\n" if lines else ""))
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise

    return {
        "out_path": str(out_path),
        "master_id": master_id,
        "script": script,
        "exported_count": len(lines),
        "source_breakdown": counts,
    }
