"""Tests for L0-chassis-driven component normalization and radical template reuse."""

from __future__ import annotations

from mogu.stats.component_templates import (
    extract_component_templates,
    infer_stroke_kind,
    map_template_to_box,
    normalize_ir_for_components,
    select_component_template,
)


def _stroke(kind: str, pts: list[list[float]], w: float = 40.0) -> dict:
    return {
        "kind": kind,
        "centerline_em": pts,
        "widths_em": [w] * len(pts),
    }


def _ir(char: str, strokes: list[dict]) -> dict:
    return {"char": char, "strokes": strokes}


def test_infer_stroke_kind_geometry() -> None:
    assert infer_stroke_kind([[100, 200], [500, 190], [900, 180]]) == "heng"
    assert infer_stroke_kind([[300, 100], [300, 500], [310, 900]]) == "shu"
    assert infer_stroke_kind([[800, 100], [500, 500], [200, 900]]) == "pie"
    assert infer_stroke_kind([[200, 100], [500, 500], [800, 900]]) == "na"


def test_degenerate_ir_repaired_and_assigned_to_real_radicals() -> None:
    chassis = {
        "char": "知",
        "structure_op": "⿰",
        "components": [
            {"slot": "left", "radical": "矢"},
            {"slot": "right", "radical": "口"},
        ],
    }
    # Simulate yanshi medial-axis fallback: every stroke kind=heng, slot=255.
    ir = _ir(
        "知",
        [
            _stroke("heng", [[120, 150], [450, 260]]),
            _stroke("heng", [[140, 380], [420, 390]]),
            _stroke("heng", [[460, 280], [160, 820]]),
            _stroke("heng", [[180, 520], [380, 620]]),
            _stroke("heng", [[300, 450], [340, 650]]),
            _stroke("heng", [[580, 280], [590, 700]]),
            _stroke("heng", [[590, 280], [860, 290]]),
            _stroke("heng", [[850, 300], [840, 700]]),
            _stroke("heng", [[590, 690], [850, 700]]),
        ],
    )
    for st in ir["strokes"]:
        st["component_slot"] = 255

    norm = normalize_ir_for_components(ir, chassis)
    kinds = {st["kind"] for st in norm["strokes"]}
    assert len(kinds) > 1, "degenerate all-heng collapse must be repaired from geometry"
    left = [st for st in norm["strokes"] if st["component_slot"] == 0]
    right = [st for st in norm["strokes"] if st["component_slot"] == 1]
    assert len(left) == 5 and len(right) == 4
    assert all(st["component_id"] == "矢" for st in left)
    assert all(st["component_id"] == "口" for st in right)

    templates = extract_component_templates(norm, chassis, weight=1.0, confidence=0.9)
    by_rad = {t["radical"]: t for t in templates}
    assert set(by_rad) == {"矢", "口"}
    assert by_rad["矢"]["stroke_count"] == 5
    assert by_rad["口"]["stroke_count"] == 4

    # Reuse template for an unseen character whose left component is 矢 (e.g. 矩).
    sel = select_component_template([by_rad["矢"]], slot_name="left", op="⿰")
    assert sel is not None
    mapped = map_template_to_box(sel, [100.0, 120.0, 460.0, 880.0], 0)
    assert len(mapped) == 5
    assert all(80.0 <= p[0] <= 480.0 and 100.0 <= p[1] <= 900.0 for st in mapped for p in st["centerline_mean_em"])
    assert [st["kind"] for st in mapped] == by_rad["矢"]["stroke_kinds"]


def test_templates_not_pooled_across_glyphs_with_same_radical() -> None:
    chassis = {"char": "a", "structure_op": "⿰", "components": [{"slot": "left", "radical": "口"}]}
    chassis2 = {"char": "b", "structure_op": "⿰", "components": [{"slot": "left", "radical": "口"}]}
    ir_a = _ir("a", [_stroke("heng", [[100, 100], [400, 100]]), _stroke("shu", [[100, 100], [100, 700]])])
    ir_b = _ir("b", [
        _stroke("heng", [[100, 100], [400, 100]]),
        _stroke("shu", [[100, 100], [100, 700]]),
        _stroke("heng", [[100, 700], [400, 700]]),
    ])
    ta = extract_component_templates(normalize_ir_for_components(ir_a, chassis), chassis)
    tb = extract_component_templates(normalize_ir_for_components(ir_b, chassis2), chassis2)
    assert ta[0]["stroke_count"] == 2
    assert tb[0]["stroke_count"] == 3
    # Candidate list keeps them separate; selection may pick either but never concatenates.
    sel = select_component_template(ta + tb, slot_name="left", op="⿰")
    assert sel is not None and sel["stroke_count"] in (2, 3)
