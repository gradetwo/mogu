"""Adapter between yanshi-fit PlateIR (ir_version='callig-ir/2.0') and canonical single-glyph callig-ir/2.0."""

from __future__ import annotations

import math
from typing import Any

from mogu.ir.canonical import canonical_script, make_glyph_id, sha256_json


def is_plate_ir(doc: dict[str, Any]) -> bool:
    """Return True if doc is a yanshi-fit plate-level callig-ir/2.0 envelope."""
    return (
        isinstance(doc, dict)
        and str(doc.get("ir_version", "")) == "callig-ir/2.0"
        and isinstance(doc.get("glyphs"), list)
    )


def _affine_to_2x3(raw: Any) -> list[list[float]]:
    """Convert either 2x3 matrix or yanshi 7-param affine dict into a 2x3 invertible matrix."""
    if isinstance(raw, list) and len(raw) == 2 and all(isinstance(r, list) and len(r) == 3 for r in raw):
        return [[float(v) for v in raw[0]], [float(v) for v in raw[1]]]
    if isinstance(raw, dict):
        sx = float(raw.get("scale_x", raw.get("scale", 1.0)) or 1.0)
        sy = float(raw.get("scale_y", raw.get("scale", 1.0)) or 1.0)
        rot = math.radians(float(raw.get("rotation_deg", 0.0) or 0.0))
        tx = float(raw.get("tx", raw.get("offset_x", 0.0)) or 0.0)
        ty = float(raw.get("ty", raw.get("offset_y", 0.0)) or 0.0)
        c, s = math.cos(rot), math.sin(rot)
        return [
            [round(sx * c, 6), round(-sy * s, 6), round(tx, 4)],
            [round(sx * s, 6), round(sy * c, 6), round(ty, 4)],
        ]
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _extract_stroke(raw_stroke: dict[str, Any], idx: int) -> dict[str, Any]:
    """Convert a yanshi-fit StrokeIR object into canonical single-glyph StrokeIR."""
    centerline = raw_stroke.get("centerline_em")
    if not centerline:
        cl_obj = raw_stroke.get("centerline")
        if isinstance(cl_obj, dict) and isinstance(cl_obj.get("knots"), list):
            pts = []
            for k in cl_obj["knots"]:
                if isinstance(k, dict):
                    pts.append([float(k.get("x", 0.0)), float(k.get("y", 0.0))])
                elif isinstance(k, (list, tuple)) and len(k) >= 2:
                    pts.append([float(k[0]), float(k[1])])
            centerline = pts
        elif isinstance(cl_obj, list):
            centerline = [[float(p[0]), float(p[1])] for p in cl_obj if len(p) >= 2]
    if not centerline or len(centerline) < 2:
        centerline = [[200.0, 500.0], [800.0, 500.0]]

    widths = raw_stroke.get("widths_em")
    width_left = raw_stroke.get("width_left_em")
    width_right = raw_stroke.get("width_right_em")
    if not widths:
        wp = raw_stroke.get("width_profile")
        if isinstance(wp, list) and wp:
            widths = []
            wl_list = []
            wr_list = []
            for item in wp:
                if isinstance(item, dict):
                    w = float(item.get("width_em", item.get("width", 28.0)))
                    wl = float(item.get("left_em", w * 0.5))
                    wr = float(item.get("right_em", w * 0.5))
                    widths.append(max(2.0, w))
                    wl_list.append(max(1.0, wl))
                    wr_list.append(max(1.0, wr))
                else:
                    w = max(2.0, float(item))
                    widths.append(w)
                    wl_list.append(w * 0.5)
                    wr_list.append(w * 0.5)
            if width_left is None:
                width_left = wl_list
            if width_right is None:
                width_right = wr_list
        else:
            widths = [32.0] * len(centerline)

    # Resample widths to match centerline length if needed
    if len(widths) != len(centerline):
        n_src = len(widths)
        n_dst = len(centerline)
        widths = [
            float(widths[min(n_src - 1, int(round(i * (n_src - 1) / max(1, n_dst - 1))))])
            for i in range(n_dst)
        ]

    tips = raw_stroke.get("tips") or {}
    entry_style = raw_stroke.get("entry_style") or (tips.get("entry", {}) or {}).get("style") or "round"
    exit_style = raw_stroke.get("exit_style") or (tips.get("exit", {}) or {}).get("style") or "round"

    out: dict[str, Any] = {
        "stroke_index": int(raw_stroke.get("stroke_index", raw_stroke.get("stroke_id", idx + 1))),
        "kind": str(raw_stroke.get("kind", "heng")),
        "centerline_em": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in centerline],
        "widths_em": [round(max(1.0, float(w)), 3) for w in widths],
        "entry_style": str(entry_style),
        "exit_style": str(exit_style),
        "corner_style": str(raw_stroke.get("corner_style", "none")),
        "confidence": float(raw_stroke.get("confidence", 0.8)),
    }
    if width_left and len(width_left) == len(centerline):
        out["width_left_em"] = [round(max(1.0, float(w)), 3) for w in width_left]
    if width_right and len(width_right) == len(centerline):
        out["width_right_em"] = [round(max(1.0, float(w)), 3) for w in width_right]
    if raw_stroke.get("component_id"):
        out["component_id"] = str(raw_stroke["component_id"])
    if raw_stroke.get("component_slot"):
        out["component_slot"] = str(raw_stroke["component_slot"])
    return out


def split_plate_ir_to_glyph_irs(
    plate_doc: dict[str, Any],
    *,
    default_master_id: str = "unknown_master",
    default_work_id: str = "unknown_work",
    default_provenance_grade: str = "authentic",
) -> list[dict[str, Any]]:
    """Split a yanshi-fit PlateIR envelope into canonical single-glyph callig-ir/2.0 dicts."""
    if not is_plate_ir(plate_doc):
        return [plate_doc]

    plate_source = plate_doc.get("source") or {}
    plate_material = plate_doc.get("material") or {}
    producer = plate_doc.get("producer") or {}

    master_id = str(plate_source.get("master_id") or default_master_id)
    work_id = str(plate_source.get("work_id") or default_work_id)
    plate_id = str(plate_source.get("plate_id") or plate_source.get("image_path") or "plate_0")
    plate_sha = str(plate_source.get("image_sha256") or "")

    out_glyphs: list[dict[str, Any]] = []
    for idx, g in enumerate(plate_doc.get("glyphs", [])):
        ch = str(g.get("char") or g.get("text") or "?")
        script = canonical_script(str(g.get("script") or plate_source.get("script") or "kai"))
        glyph_id = str(g.get("glyph_id") or make_glyph_id(master_id, work_id, ch, idx))

        g_prov = g.get("provenance") or {}
        grade = str(g_prov.get("provenance_grade") or g_prov.get("grade") or default_provenance_grade)
        g_quality = g.get("quality") or {}
        g_metrics = g_quality.get("metrics") or g.get("metrics") or {}
        g_source_crop = g.get("source_crop") or {}

        # Build collision-proof crop_sha256 fallback when yanshi leaves image_sha256 empty
        crop_sha = str(g_source_crop.get("crop_sha256") or "")
        if not crop_sha:
            crop_sha = sha256_json(
                {
                    "plate_sha": plate_sha,
                    "glyph_id": glyph_id,
                    "crop_box": g_source_crop.get("crop_box") or g_source_crop.get("bbox_px") or idx,
                }
            )[:32]

        strokes = [_extract_stroke(st, s_i) for s_i, st in enumerate(g.get("strokes") or [])]

        canonical: dict[str, Any] = {
            "schema_version": "callig-ir/2.0",
            "glyph_id": glyph_id,
            "char": ch,
            "script": script,
            "variant": str(g.get("variant") or "traditional"),
            "em_size": int(g.get("em_size", 1000)),
            "source_to_em": _affine_to_2x3(g.get("source_to_em")),
            "material": dict(g.get("material") or plate_material),
            "strokes": strokes,
            "source": {
                "plate_id": plate_id,
                "image_sha256": plate_sha,
                "crop_sha256": crop_sha,
                "source_crop": g_source_crop,
                "yanshi_version": str(producer.get("version") or ""),
                "yanshi_run_id": str(producer.get("run_id") or ""),
            },
            "provenance": {
                "master_id": str(g_prov.get("master_id") or master_id),
                "work_id": str(g_prov.get("work_id") or work_id),
                "provenance_grade": grade,
                "license": str(g_prov.get("license") or "MITNC-1.0"),
                "render_replay_sha256": str(g_prov.get("render_replay_sha256") or ""),
            },
            "metrics": dict(g_metrics),
            "quality": {
                "accepted": bool(g_quality.get("accepted", False)),
                "confidence": float(g_quality.get("confidence", g_metrics.get("confidence", 0.0))),
                "metrics": dict(g_metrics),
            },
        }
        out_glyphs.append(canonical)
    return out_glyphs
