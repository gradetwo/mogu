"""Adapter between yanshi-fit PlateIR (ir_version='callig-ir/2.0') and canonical single-glyph callig-ir/2.0."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from mogu.ir.canonical import canonical_script, make_glyph_id, sha256_json


def is_plate_ir(doc: dict[str, Any]) -> bool:
    """Return True if doc is a yanshi-fit plate-level callig-ir/2.0 envelope.

    Real yanshi-fit emits ``ir_version: "2.0"`` while some older mogu fixtures and
    downstream envelopes use the prefixed ``"callig-ir/2.0"`` form. Both are accepted
    so cross-repo real artifacts ingest without test-only normalization.
    """
    if not isinstance(doc, dict) or not isinstance(doc.get("glyphs"), list):
        return False
    ver = str(doc.get("ir_version", "")).strip()
    if ver == "callig-ir/2.0":
        return True
    return ver == "2.0" and str(doc.get("schema_version", "")).strip() in ("", "callig-ir/2.0")


def _affine_to_2x3(raw: Any) -> list[list[float]]:
    """Convert either 2x3 matrix or yanshi 7-param affine dict into a 2x3 invertible matrix.

    Follows R(rotation_deg) @ [[scale_x, shear_x], [shear_y, scale_y]] + [tx, ty].
    """
    if isinstance(raw, list) and len(raw) == 2 and all(isinstance(r, list) and len(r) == 3 for r in raw):
        return [[float(v) for v in raw[0]], [float(v) for v in raw[1]]]
    if isinstance(raw, dict):
        def _opt_f(k1: str, k2: str | None, default: float) -> float:
            v = raw.get(k1)
            if v is None and k2 is not None:
                v = raw.get(k2)
            return float(default if v is None else v)
        sx = _opt_f("scale_x", "scale", 1.0)
        sy = _opt_f("scale_y", "scale", 1.0)
        rot = math.radians(_opt_f("rotation_deg", None, 0.0))
        shx = _opt_f("shear_x", "shear", 0.0)
        shy = _opt_f("shear_y", None, 0.0)
        tx = _opt_f("tx", "offset_x", 0.0)
        ty = _opt_f("ty", "offset_y", 0.0)
        c, s = math.cos(rot), math.sin(rot)
        # Must match yanshi SourceToEmAffine::matrix(): M = R(rotation) * Shear * Scale
        a = (c + s * shy) * sx
        b = (c * shx - s) * sy
        c_row = (s + c * shy) * sx
        d_row = (s * shx + c) * sy
        return [
            [round(a, 6), round(b, 6), round(tx, 4)],
            [round(c_row, 6), round(d_row, 6), round(ty, 4)],
        ]
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]


def _finite_float(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    f = float(v)
    return f if math.isfinite(f) else None


def _parse_confidence(raw_conf: Any, default: float = 0.8) -> float:
    """Parse confidence as float or yanshi dict {geometry, width, kinematics}."""
    f = _finite_float(raw_conf)
    if f is not None:
        return max(0.0, min(1.0, f))
    if isinstance(raw_conf, dict):
        fg = _finite_float(raw_conf.get("geometry"))
        if fg is not None:
            return max(0.0, min(1.0, fg))
        vals = [fv for v in raw_conf.values() if (fv := _finite_float(v)) is not None]
        if vals:
            return max(0.0, min(1.0, sum(vals) / len(vals)))
    return default


def _resample_series(vals: list[float], n_dst: int, samples_s: list[float] | None = None) -> list[float]:
    if not vals:
        return [16.0] * n_dst
    if len(vals) == n_dst:
        return [float(v) for v in vals]
    if len(vals) == 1:
        return [float(vals[0])] * n_dst
    if samples_s and len(samples_s) == len(vals):
        src_x = np.asarray([float(s) for s in samples_s], dtype=np.float64)
        # Ensure monotonic non-decreasing for np.interp
        if np.all(np.diff(src_x) >= 0) and src_x[-1] > src_x[0]:
            dst_x = np.linspace(src_x[0], src_x[-1], n_dst)
            return [float(v) for v in np.interp(dst_x, src_x, np.asarray(vals, dtype=np.float64))]
    src_x = np.linspace(0.0, 1.0, len(vals))
    dst_x = np.linspace(0.0, 1.0, n_dst)
    return [float(v) for v in np.interp(dst_x, src_x, np.asarray(vals, dtype=np.float64))]


def _flatten_material(raw_mat: Any) -> dict[str, Any]:
    """Flatten yanshi material envelope {fitted_material:{brush_name,...}, fitted_nib_angle_deg,...}."""
    if not isinstance(raw_mat, dict):
        return {}
    out: dict[str, Any] = {}
    fitted = raw_mat.get("fitted_material")
    if isinstance(fitted, dict):
        for k, v in fitted.items():
            out[k] = v
    for k, v in raw_mat.items():
        if k == "fitted_material":
            continue
        out.setdefault(k, v)
    return out


def _resolve_component_info(
    raw_stroke: dict[str, Any],
    slot_lookup: dict[str, str],
) -> tuple[str | None, str | None]:
    raw_slot = raw_stroke.get("component_slot")
    raw_comp = raw_stroke.get("component_id")
    slot_str = str(raw_slot) if raw_slot is not None and str(raw_slot) != "" else None
    comp_str = str(raw_comp) if raw_comp is not None and str(raw_comp) != "" else None
    if comp_str is None and slot_str is not None and slot_str in slot_lookup:
        comp_str = slot_lookup[slot_str]
    return comp_str, slot_str


def _extract_stroke(
    raw_stroke: dict[str, Any],
    idx: int,
    slot_lookup: dict[str, str],
) -> dict[str, Any] | None:
    """Convert a yanshi-fit StrokeIR object into canonical single-glyph StrokeIR."""
    centerline = raw_stroke.get("centerline_em")
    knot_wl: list[float] = []
    knot_wr: list[float] = []
    knot_w: list[float] = []
    knot_nib_angles: list[float] = []
    knot_nib_ars: list[float] = []
    knot_tilts: list[float] = []
    knot_rolls: list[float] = []

    cl_obj = raw_stroke.get("centerline")
    if not centerline:
        if isinstance(cl_obj, dict) and isinstance(cl_obj.get("knots"), list):
            pts = []
            for k in cl_obj["knots"]:
                if isinstance(k, dict):
                    # Real yanshi uses x_em / y_em; fallback to x / y for simplified fixtures
                    x_val = k.get("x_em", k.get("x", 0.0))
                    y_val = k.get("y_em", k.get("y", 0.0))
                    pts.append([float(x_val), float(y_val)])
                    if isinstance(k.get("width_left_em"), (int, float)):
                        knot_wl.append(float(k["width_left_em"]))
                    if isinstance(k.get("width_right_em"), (int, float)):
                        knot_wr.append(float(k["width_right_em"]))
                    if isinstance(k.get("width_em", k.get("width")), (int, float)):
                        knot_w.append(float(k.get("width_em", k.get("width"))))
                    if isinstance(k.get("nib_angle_deg"), (int, float)):
                        knot_nib_angles.append(float(k["nib_angle_deg"]))
                    if isinstance(k.get("nib_ar"), (int, float)):
                        knot_nib_ars.append(float(k["nib_ar"]))
                    if isinstance(k.get("tilt_angle_deg"), (int, float)):
                        knot_tilts.append(float(k["tilt_angle_deg"]))
                    if isinstance(k.get("roll_deg"), (int, float)):
                        knot_rolls.append(float(k["roll_deg"]))
                elif isinstance(k, (list, tuple)) and len(k) >= 2:
                    pts.append([float(k[0]), float(k[1])])
            centerline = pts
        elif isinstance(cl_obj, list):
            centerline = [[float(p[0]), float(p[1])] for p in cl_obj if len(p) >= 2]
    if not centerline or len(centerline) < 2:
        return None

    n_pts = len(centerline)
    widths = raw_stroke.get("widths_em")
    width_left = raw_stroke.get("width_left_em")
    width_right = raw_stroke.get("width_right_em")

    if not widths:
        wp = raw_stroke.get("width_profile")
        if isinstance(wp, dict):
            # Real yanshi width_profile object: {samples_s, width_left_em[], width_right_em[], mean_width_em}
            samples_s = wp.get("samples_s") if isinstance(wp.get("samples_s"), list) else None
            wp_wl = wp.get("width_left_em") if isinstance(wp.get("width_left_em"), list) else None
            wp_wr = wp.get("width_right_em") if isinstance(wp.get("width_right_em"), list) else None
            wp_w = wp.get("widths_em") if isinstance(wp.get("widths_em"), list) else None
            if wp_wl and wp_wr:
                width_left = [max(1.0, v) for v in _resample_series([float(x) for x in wp_wl], n_pts, samples_s)]
                width_right = [max(1.0, v) for v in _resample_series([float(x) for x in wp_wr], n_pts, samples_s)]
                widths = [max(2.0, l_v + r_v) for l_v, r_v in zip(width_left, width_right)]
            elif wp_w:
                widths = [max(2.0, v) for v in _resample_series([float(x) for x in wp_w], n_pts, samples_s)]
                width_left = [w * 0.5 for w in widths]
                width_right = [w * 0.5 for w in widths]
            else:
                mean_w = float(wp.get("mean_width_em", 32.0) or 32.0)
                widths = [max(2.0, mean_w)] * n_pts
                width_left = [max(1.0, mean_w * 0.5)] * n_pts
                width_right = [max(1.0, mean_w * 0.5)] * n_pts
        elif isinstance(wp, list) and wp:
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
        elif len(knot_wl) == n_pts and len(knot_wr) == n_pts:
            width_left = [max(1.0, v) for v in knot_wl]
            width_right = [max(1.0, v) for v in knot_wr]
            widths = [max(2.0, l_v + r_v) for l_v, r_v in zip(width_left, width_right)]
        elif len(knot_w) == n_pts:
            widths = [max(2.0, v) for v in knot_w]
            width_left = [w * 0.5 for w in widths]
            width_right = [w * 0.5 for w in widths]
        else:
            widths = [32.0] * n_pts

    widths = _resample_series([float(w) for w in widths], n_pts)
    if width_left is not None:
        width_left = _resample_series([float(w) for w in width_left], n_pts)
    if width_right is not None:
        width_right = _resample_series([float(w) for w in width_right], n_pts)

    tips = raw_stroke.get("tips") or {}
    entry_style = raw_stroke.get("entry_style") or (tips.get("entry", {}) or {}).get("style") or "round"
    exit_style = raw_stroke.get("exit_style") or (tips.get("exit", {}) or {}).get("style") or "round"

    out: dict[str, Any] = {
        "stroke_index": int(raw_stroke.get("stroke_index", raw_stroke.get("stroke_id", idx + 1))),
        "kind": str(raw_stroke.get("kind", "heng")),
        "centerline_em": [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in centerline],
        "widths_em": [round(max(1.0, float(w)), 3) if math.isfinite(float(w)) else float("nan") for w in widths],
        "entry_style": str(entry_style),
        "exit_style": str(exit_style),
        "corner_style": str(raw_stroke.get("corner_style", "none")),
        "confidence": round(_parse_confidence(raw_stroke.get("confidence"), 0.8), 4),
    }
    if width_left and len(width_left) == n_pts:
        out["width_left_em"] = [round(max(1.0, float(w)), 3) if math.isfinite(float(w)) else float("nan") for w in width_left]
    if width_right and len(width_right) == n_pts:
        out["width_right_em"] = [round(max(1.0, float(w)), 3) if math.isfinite(float(w)) else float("nan") for w in width_right]

    # Map stroke-level or knot-median nib/kinematics fields so downstream L2 stats are populated
    nib_angle = raw_stroke.get("nib_angle_deg")
    if nib_angle is None and knot_nib_angles:
        nib_angle = float(np.median(knot_nib_angles))
    nib_angle_f = _finite_float(nib_angle)
    if nib_angle_f is not None:
        out["nib_angle_deg"] = round(nib_angle_f, 3)

    nib_ar = raw_stroke.get("nib_ar")
    if nib_ar is None and knot_nib_ars:
        nib_ar = float(np.median(knot_nib_ars))
    nib_ar_f = _finite_float(nib_ar)
    if nib_ar_f is not None:
        from mogu.compose.constraints import normalize_nib_ar
        out["nib_ar"] = normalize_nib_ar(nib_ar_f)[0]

    if knot_tilts:
        out["tilt_angle_deg"] = round(float(np.median(knot_tilts)), 3)
    if knot_rolls:
        out["roll_deg"] = round(float(np.median(knot_rolls)), 3)
    if knot_tilts or knot_rolls:
        # callig-ir/2.0 schema defines tilt_roll as a scalar number
        out["tilt_roll"] = out.get("roll_deg", out.get("tilt_angle_deg", 0.0))
        ident = dict(out.get("identified") or {})
        ident["tilt_roll"] = True
        out["identified"] = ident

    # Preserve callig-ir/2.1 micro-geometry, reservoir, kinematics, and connection fields
    if isinstance(tips, dict) and tips:
        out["tips"] = dict(tips)
    corner_pivots = raw_stroke.get("corner_pivots")
    if isinstance(corner_pivots, list) and corner_pivots:
        out["corner_pivots"] = list(corner_pivots)
    reservoir = raw_stroke.get("reservoir")
    if isinstance(reservoir, dict) and reservoir:
        out["reservoir"] = dict(reservoir)
    conn = raw_stroke.get("connection")
    if isinstance(conn, dict) and conn:
        out["connection"] = dict(conn)
    for skey in ("opacity", "water", "dry_brush"):
        sval = raw_stroke.get(skey)
        if isinstance(sval, (int, float)) and math.isfinite(float(sval)):
            out[skey] = round(float(sval), 4)
    if isinstance(cl_obj, dict) and isinstance(cl_obj.get("knots"), list) and cl_obj["knots"]:
        out["centerline"] = {"knots": list(cl_obj["knots"])}

    comp_id, comp_slot = _resolve_component_info(raw_stroke, slot_lookup)
    if comp_id:
        out["component_id"] = comp_id
    if comp_slot:
        out["component_slot"] = comp_slot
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
    plate_material = _flatten_material(plate_doc.get("material") or {})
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
        raw_grade = str(
            g.get("provenance_grade")
            or g_prov.get("provenance_grade")
            or g_prov.get("grade")
            or plate_source.get("provenance_grade")
            or default_provenance_grade
        )
        _VALID_GRADES = {"authentic", "tracing_copy", "later_copy", "imitation_A", "synthetic"}
        if raw_grade == "unseen_style_fit":
            grade = "synthetic"
        elif raw_grade in _VALID_GRADES:
            grade = raw_grade
        else:
            grade = default_provenance_grade
        g_quality = g.get("quality") or {}
        g_metrics = g_quality.get("metrics") or g.get("metrics") or {}
        g_geom = g.get("geometry") or {}
        g_source_crop = g.get("source_crop") or g_geom.get("source_crop") or {}

        # Build slot->component_id lookup from glyph.structure.component_slots or glyph.components
        slot_lookup: dict[str, str] = {}
        g_struct = g.get("structure") or {}
        raw_slots = g_struct.get("component_slots") or g.get("components") or []
        if isinstance(raw_slots, list):
            for s_idx, slot_item in enumerate(raw_slots):
                if isinstance(slot_item, dict):
                    s_key = str(slot_item.get("slot_id", slot_item.get("slot", s_idx)))
                    c_name = slot_item.get("component_id") or slot_item.get("component") or slot_item.get("char")
                    if c_name:
                        slot_lookup[s_key] = str(c_name)
        elif isinstance(raw_slots, dict):
            for k, v in raw_slots.items():
                if isinstance(v, dict):
                    c_name = v.get("component_id") or v.get("component") or v.get("char")
                    if c_name:
                        slot_lookup[str(k)] = str(c_name)
                elif v:
                    slot_lookup[str(k)] = str(v)

        crop_box_key = (
            g_source_crop.get("crop_box")
            or g_source_crop.get("bbox_px")
            or (
                [g_source_crop["x"], g_source_crop["y"], g_source_crop["w"], g_source_crop["h"]]
                if all(k in g_source_crop for k in ("x", "y", "w", "h"))
                else None
            )
        )
        crop_sha = str(g_source_crop.get("crop_sha256") or "")
        if not crop_sha:
            raw_img_sha = str(
                g_source_crop.get("crop_image_sha256")
                or g.get("crop_image_sha256")
                or g_prov.get("crop_image_sha256")
                or ""
            )
            if raw_img_sha and crop_box_key is not None:
                # Bind image hash with spatial crop_box so distinct positions on the same plate
                # never falsely deduplicate even if two crops have identical pixels, while
                # re-ingesting the same crop at the same position still deduplicates.
                crop_sha = sha256_json(
                    {
                        "crop_image_sha256": raw_img_sha,
                        "crop_box": crop_box_key,
                    }
                )[:32]
            elif raw_img_sha:
                crop_sha = raw_img_sha
            else:
                crop_sha = sha256_json(
                    {
                        "plate_sha": plate_sha,
                        "glyph_id": glyph_id,
                        "crop_box": crop_box_key if crop_box_key is not None else idx,
                    }
                )[:32]

        strokes = [
            extracted
            for s_i, st in enumerate(g.get("strokes") or [])
            if (extracted := _extract_stroke(st, s_i, slot_lookup)) is not None
        ]
        for new_i, st in enumerate(strokes, start=1):
            st["stroke_index"] = new_i

        # Read em_size & source_to_em from glyph.geometry first (real yanshi layout), then top-level
        em_size = int(g_geom.get("em_size", g.get("em_size", 1000)) or 1000)
        raw_affine = g_geom.get("source_to_em") if g_geom.get("source_to_em") is not None else g.get("source_to_em")

        # Merge flattened plate material + per-glyph material
        g_mat = dict(plate_material)
        g_mat.update(_flatten_material(g.get("material") or {}))

        canonical: dict[str, Any] = {
            "schema_version": "callig-ir/2.0",
            "glyph_id": glyph_id,
            "char": ch,
            "script": script,
            "variant": str(g.get("variant") or "traditional"),
            "em_size": em_size,
            "source_to_em": _affine_to_2x3(raw_affine),
            "material": g_mat,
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
                "render_replay_sha256": str(g_prov.get("render_replay_sha256") or g_quality.get("render_replay_sha256") or ""),
            },
            "metrics": dict(g_metrics),
            "quality": {
                "accepted": g_quality.get("accepted") if isinstance(g_quality.get("accepted"), bool) else None,
                "confidence": round(_parse_confidence(g_quality.get("confidence", g_metrics.get("confidence", 0.0)), 0.0), 4),
                "metrics": dict(g_metrics),
            },
        }
        if g_struct:
            canonical["structure"] = dict(g_struct)
        # Preserve top-level/glyph-level callig-ir/2.1 carrier_obs if provided outside material
        g_carrier = g.get("carrier_obs") or plate_doc.get("carrier_obs")
        if isinstance(g_carrier, dict) and g_carrier:
            canonical["carrier_obs"] = dict(g_carrier)
            canonical["material"].setdefault("carrier_obs", dict(g_carrier))
        out_glyphs.append(canonical)
    return out_glyphs
