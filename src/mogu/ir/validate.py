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


def validate_ir(ir: dict[str, Any]) -> None:
    """Validate callig-ir/2.0 schema + semantic invariants."""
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
                    if not math.isfinite(float(w)) or float(w) < 0.0:
                        raise ValidationError(f"Stroke {st['stroke_index']}: invalid {side_key} value {w}")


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
