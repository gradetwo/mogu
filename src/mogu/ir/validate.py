"""JSON Schema Draft 2020-12 instance validation plus semantic checks for Mogu v2."""

from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

from mogu.ir.canonical import validate_affine_invertible

SCHEMA_DIR = Path(__file__).resolve().parent / "schema"


class ValidationError(ValueError):
    """Raised when a Mogu v2 contract fails JSON Schema or semantic validation."""


@lru_cache(maxsize=16)
def _load_validator(schema_filename: str) -> Draft202012Validator:
    schema_path = SCHEMA_DIR / schema_filename
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _check_schema(obj: dict[str, Any], schema_filename: str) -> None:
    validator = _load_validator(schema_filename)
    errors = sorted(validator.iter_errors(obj), key=lambda e: list(e.path))
    if errors:
        msgs = [f"{'.'.join(str(p) for p in e.path) or '<root>'}: {e.message}" for e in errors[:5]]
        raise ValidationError(f"Schema validation failed ({schema_filename}): " + "; ".join(msgs))



_VALID_SCRIPTS = frozenset({
    "kai", "kaishu", "shoujin", "running", "xingshu", "clerical",
    "lishu", "seal", "zhuanshu", "cursive", "caoshu",
})
_VALID_PROVENANCE_GRADES = frozenset({
    "authentic", "tracing_copy", "later_copy", "imitation_A", "synthetic",
})
_NUM_TYPES = (int, float)


def _is_num(v: Any) -> bool:
    return type(v) in _NUM_TYPES


def _is_xy_pair(v: Any) -> bool:
    return type(v) is list and len(v) == 2 and type(v[0]) in _NUM_TYPES and type(v[1]) in _NUM_TYPES


def _fast_check_callig_ir_v2(ir: Any) -> bool:
    """Fast-path mirror of callig_ir_v2.schema.json.

    Returns True iff ``ir`` strictly satisfies every constraint in
    ``callig_ir_v2.schema.json``; returns False on any violation or non-standard
    type so the caller falls back to Draft202012Validator for identical errors.
    """
    if type(ir) is not dict:
        return False
    if ir.get("schema_version") != "callig-ir/2.0":
        return False
    gid = ir.get("glyph_id")
    if type(gid) is not str or len(gid) < 3:
        return False
    ch = ir.get("char")
    if type(ch) is not str or not (1 <= len(ch) <= 4):
        return False
    script = ir.get("script")
    if type(script) is not str or script not in _VALID_SCRIPTS:
        return False
    if "variant" in ir and type(ir["variant"]) is not str:
        return False
    em = ir.get("em_size")
    if type(em) not in _NUM_TYPES or em != 1000:
        return False

    s2e = ir.get("source_to_em")
    if type(s2e) is not list or not (2 <= len(s2e) <= 3):
        return False
    for row in s2e:
        if type(row) is not list or len(row) != 3:
            return False
        if not (type(row[0]) in _NUM_TYPES and type(row[1]) in _NUM_TYPES and type(row[2]) in _NUM_TYPES):
            return False

    if "material" in ir:
        mat = ir["material"]
        if type(mat) is not dict:
            return False
        if "brush_name" in mat and type(mat["brush_name"]) is not str:
            return False
        for k in ("water_load", "dry_edge_crispness", "tip_ink"):
            if k in mat:
                v = mat[k]
                if type(v) not in _NUM_TYPES or not (0.0 <= v <= 1.0):
                    return False
        if "size_scale" in mat:
            v = mat["size_scale"]
            if type(v) not in _NUM_TYPES or not (v > 0.0):
                return False

    strokes = ir.get("strokes")
    if type(strokes) is not list or len(strokes) < 1:
        return False
    for st in strokes:
        if type(st) is not dict:
            return False
        si = st.get("stroke_index")
        if type(si) is not int or si < 0:
            return False
        kind = st.get("kind")
        if type(kind) is not str or len(kind) < 1:
            return False
        if "component_slot" in st and type(st["component_slot"]) not in (str, int):
            return False
        if "component_id" in st and type(st["component_id"]) is not str:
            return False
        cl = st.get("centerline_em")
        if type(cl) is not list or len(cl) < 2:
            return False
        for pt in cl:
            if not _is_xy_pair(pt):
                return False
        ws = st.get("widths_em")
        if type(ws) is not list or len(ws) < 2:
            return False
        for w in ws:
            if type(w) not in _NUM_TYPES or not (w >= 0.0):
                return False
        for side_k in ("width_left_em", "width_right_em"):
            if side_k in st:
                sw = st[side_k]
                if type(sw) is not list:
                    return False
                for w in sw:
                    if type(w) not in _NUM_TYPES or not (w >= 0.0):
                        return False
        for str_k in ("entry_style", "exit_style", "corner_style", "edge_mode"):
            if str_k in st and type(st[str_k]) is not str:
                return False
        for num_k in ("nib_angle_deg", "tilt_roll"):
            if num_k in st and type(st[num_k]) not in _NUM_TYPES:
                return False
        if "nib_ar" in st:
            v = st["nib_ar"]
            if type(v) not in _NUM_TYPES or not (0.25 <= v <= 1.0):
                return False
        for prof_k, lo, hi in (
            ("dryness_profile", 0.0, 1.0),
            ("speed_profile", 0.0, 1.0),
            ("pressure_profile", 0.0, 1.0),
            ("brush_face_profile", -1.0, 1.0),
            ("nib_flatness_profile", 0.0, 1.0),
            ("nib_angle_profile", 0.0, 360.0),
        ):
            if prof_k in st:
                arr = st[prof_k]
                if type(arr) is not list:
                    return False
                for v in arr:
                    if type(v) not in _NUM_TYPES or not (lo <= v <= hi):
                        return False
        if "flying_silk_strength" in st:
            v = st["flying_silk_strength"]
            if type(v) not in _NUM_TYPES or not (0.0 <= v <= 1.0):
                return False
        if "identified" in st:
            ident = st["identified"]
            if type(ident) is not dict:
                return False
            for bv in ident.values():
                if type(bv) is not bool:
                    return False
        if "merged_from" in st:
            mf = st["merged_from"]
            if type(mf) is not list:
                return False
            for iv in mf:
                if type(iv) is not int:
                    return False
        if "centerline_bezier" in st:
            cb = st["centerline_bezier"]
            if type(cb) is not list:
                return False
            for seg in cb:
                if type(seg) is not dict:
                    return False
                for pk in ("p0", "c1", "c2", "p1"):
                    if pk not in seg or not _is_xy_pair(seg[pk]):
                        return False
        if "curve_fit" in st and type(st["curve_fit"]) is not dict:
            return False
        if "turn_points_em" in st:
            tp = st["turn_points_em"]
            if type(tp) is not list:
                return False
            for pt in tp:
                if not _is_xy_pair(pt):
                    return False

    if "source" in ir:
        src = ir["source"]
        if type(src) is not dict:
            return False
        for k in ("plate_id", "image_sha256", "crop_sha256"):
            if k in src and type(src[k]) is not str:
                return False
        if "crop_box" in src and type(src["crop_box"]) is not dict:
            return False

    prov = ir.get("provenance")
    if type(prov) is not dict:
        return False
    mid = prov.get("master_id")
    wid = prov.get("work_id")
    pg = prov.get("provenance_grade")
    if type(mid) is not str or len(mid) < 1:
        return False
    if type(wid) is not str or len(wid) < 1:
        return False
    if type(pg) is not str or pg not in _VALID_PROVENANCE_GRADES:
        return False
    for k in (
        "generated_from", "yanshi_version", "ingest_run_id",
        "skeleton_version", "style_pack_version", "license",
    ):
        if k in prov and type(prov[k]) is not str:
            return False
    if "used_imitation" in prov and type(prov["used_imitation"]) is not bool:
        return False

    if "metrics" in ir:
        met = ir["metrics"]
        if type(met) is not dict:
            return False
        for k in ("soft_iou", "kinematics_stability"):
            if k in met:
                v = met[k]
                if type(v) not in _NUM_TYPES or not (0.0 <= v <= 1.0):
                    return False
        for k in ("edge_chamfer_em", "skeleton_dist_em", "width_rel_err"):
            if k in met:
                v = met[k]
                if type(v) not in _NUM_TYPES or not (v >= 0.0):
                    return False

    if "quality" in ir:
        qual = ir["quality"]
        if type(qual) is not dict:
            return False
        if "confidence" in qual:
            v = qual["confidence"]
            if type(v) not in _NUM_TYPES or not (0.0 <= v <= 1.0):
                return False
        if "accepted" in qual:
            v = qual["accepted"]
            if v is not None and type(v) is not bool:
                return False
        if "agent_review" in qual:
            v = qual["agent_review"]
            if v is not None and type(v) is not dict:
                return False

    return True


def validate_ir(ir: dict[str, Any]) -> None:
    """Validate callig-ir/2.0 schema + semantic invariants."""
    if not _fast_check_callig_ir_v2(ir):
        _check_schema(ir, "callig_ir_v2.schema.json")
    try:
        validate_affine_invertible(ir["source_to_em"])
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc

    strokes = ir["strokes"]
    indices = [int(st["stroke_index"]) for st in strokes]
    expected_0 = list(range(len(strokes)))
    expected_1 = list(range(1, len(strokes) + 1))
    if indices != expected_0 and indices != expected_1:
        raise ValidationError(f"stroke_index must be continuous 0..N-1 or 1..N, got {indices}")

    for st in strokes:
        cl = st["centerline_em"]
        ws = st["widths_em"]
        if len(cl) != len(ws):
            raise ValidationError(
                f"Stroke {st['stroke_index']}: centerline_em len ({len(cl)}) != widths_em len ({len(ws)})"
            )
        for pt in cl:
            if not (math.isfinite(float(pt[0])) and math.isfinite(float(pt[1]))):
                raise ValidationError(f"Stroke {st['stroke_index']}: non-finite centerline point {pt}")
        for w in ws:
            if not math.isfinite(float(w)) or float(w) < 0.0:
                raise ValidationError(f"Stroke {st['stroke_index']}: invalid width {w}")
        for side_key in ("width_left_em", "width_right_em"):
            if side_key in st:
                if len(st[side_key]) != len(cl):
                    raise ValidationError(f"Stroke {st['stroke_index']}: {side_key} length mismatch")
                for w in st[side_key]:
                    if isinstance(w, bool) or not math.isfinite(float(w)) or float(w) < 0.0:
                        raise ValidationError(f"Stroke {st['stroke_index']}: invalid {side_key} value {w}")
        for scalar_key in ("nib_angle_deg", "tilt_roll"):
            if scalar_key in st and st[scalar_key] is not None:
                val = st[scalar_key]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValidationError(f"Stroke {st['stroke_index']}: non-finite {scalar_key} {val}")
        if isinstance(st.get("turn_points_em"), list):
            for tp in st["turn_points_em"]:
                if isinstance(tp, (list, tuple)) and len(tp) >= 2:
                    if not (math.isfinite(float(tp[0])) and math.isfinite(float(tp[1]))):
                        raise ValidationError(f"Stroke {st['stroke_index']}: non-finite turn_point {tp}")
        if isinstance(st.get("centerline_bezier"), list):
            for seg in st["centerline_bezier"]:
                if isinstance(seg, dict):
                    for pt_k in ("p0", "c1", "c2", "p1"):
                        pt_v = seg.get(pt_k)
                        if isinstance(pt_v, (list, tuple)) and len(pt_v) >= 2:
                            if not (math.isfinite(float(pt_v[0])) and math.isfinite(float(pt_v[1]))):
                                raise ValidationError(f"Stroke {st['stroke_index']}: non-finite bezier {pt_k} {pt_v}")


def validate_style_pack(pack: dict[str, Any]) -> None:
    _check_schema(pack, "style_pack_v1.schema.json")
    if not pack["style_tokens"].get("global"):
        raise ValidationError("style_pack.style_tokens.global must be non-empty")


def validate_verdict(verdict: dict[str, Any]) -> None:
    """Validate agent-verdict/1.0 schema + hard-veto consistency invariants."""
    _check_schema(verdict, "agent_verdict_v1.schema.json")
    checklist = verdict.get("checklist", {})
    active_from_checklist = {k for k, v in checklist.items() if v is True}
    hard_vetos = set(verdict.get("hard_veto", []))
    if (hard_vetos or active_from_checklist) and verdict.get("verdict") == "pass":
        raise ValidationError(
            f"Contradictory verdict: verdict='pass' is forbidden when hard_veto={sorted(hard_vetos)} "
            f"or checklist flags={sorted(active_from_checklist)} are active"
        )
    if active_from_checklist and not active_from_checklist.issubset(hard_vetos):
        missing = sorted(active_from_checklist - hard_vetos)
        raise ValidationError(f"Checklist flagged {missing} must also appear in hard_veto")


def validate_constraints(constraints: dict[str, Any]) -> None:
    _check_schema(constraints, "agent_constraints_v1.schema.json")


def validate_crop_manifest(manifest: dict[str, Any]) -> None:
    _check_schema(manifest, "crop_manifest_v1.schema.json")


def validate_ir_or_plate(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate either a single-glyph callig-ir/2.0 or a yanshi-fit PlateIR envelope.

    Returns the list of validated canonical single-glyph IR dicts.
    """
    from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs

    if is_plate_ir(doc):
        glyphs = split_plate_ir_to_glyph_irs(doc)
        if not glyphs:
            raise ValidationError("PlateIR contains zero glyphs")
        for g in glyphs:
            validate_ir(g)
        return glyphs
    validate_ir(doc)
    return [doc]
