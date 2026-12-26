"""Regression tests for L1 visual-quality fixes (observed aggregation + assembly)."""

from __future__ import annotations

import json

import cv2
import numpy as np

from mogu.corpus.stage01 import compute_stage0_from_crop
from mogu.stats.category import (
    _fallback_component_strokes,
    _synthesize_component_template,
)
from mogu.stats.component_templates import (
    extract_whole_char_template,
    map_template_to_box,
)


def _stroke(kind: str, pts: list[list[float]], w: float = 40.0) -> dict:
    return {"kind": kind, "centerline_em": pts, "widths_em": [w] * len(pts)}


def test_whole_char_template_available_for_cross_slot_reuse() -> None:
    ir = {
        "char": "四",
        "strokes": [
            _stroke("shu", [[180, 260], [180, 760]], 38),
            _stroke("heng", [[180, 260], [820, 260]], 38),
            _stroke("shu", [[820, 260], [820, 760]], 38),
            _stroke("pie", [[450, 430], [450, 650]], 30),
            _stroke("shu", [[520, 430], [520, 650]], 30),
        ],
    }
    tpl = extract_whole_char_template(ir, weight=1.0, confidence=0.9)
    assert tpl is not None
    assert tpl["radical"] == "四"
    assert tpl["char"] == "四"
    assert tpl["component_slot_name"] == "single"
    assert tpl["stroke_count"] == 5

    mapped = map_template_to_box(tpl, [520.0, 120.0, 900.0, 880.0], 1)
    assert len(mapped) == 5
    assert all(st["slot"] == 1 for st in mapped)
    # A narrow target box must not scale strokes back up to full em width.
    assert max(st["width_mean_em"] for st in mapped) <= 0.18 * 380 + 1e-6


def test_recursive_ids_synthesis_uses_child_templates() -> None:
    ch = {
        "char": "丿",
        "strokes": [_stroke("pie", [[600, 100], [200, 900]], 34)],
    }
    tpl = extract_whole_char_template(ch, weight=1.0, confidence=0.9)
    assert tpl is not None
    bank = {"丿": [tpl], "㇄": [tpl]}
    res = _synthesize_component_template(
        "⿰丿㇄", "right", "⿰", [500.0, 100.0, 900.0, 900.0], 1,
        {}, bank, depth=0,
    )
    assert res is not None
    strokes, hits = res
    assert len(strokes) == 2
    assert all(st["slot"] == 1 for st in strokes)
    assert len(hits) == 2


def test_unknown_component_fallback_is_thin_and_not_global_width() -> None:
    global_stats = {"heng": {"n": 125340, "width_mean_em": {"median": 76.0}}}
    strokes = _fallback_component_strokes(
        "𡿪", 1, [500.0, 100.0, 900.0, 900.0], ["heng"] * 9,
        global_stats, 76.0,
    )
    assert len(strokes) <= 8
    assert all(st.get("fallback") is True for st in strokes)
    assert all(int(st["n"]) == 0 for st in strokes)
    assert all(float(st["width_mean_em"]) <= 34.0 for st in strokes)
    # Lanes must differ so a multi-stroke unknown radical is not a solid column.
    xs = {round(float(st["centerline_mean_em"][0][0]), 1) for st in strokes}
    assert len(xs) >= 2


def test_stage0_metrics_persist_polarity_guard() -> None:
    rng = np.random.default_rng(0)
    crop = np.clip(rng.normal(110, 22, (128, 128)), 0, 255).astype(np.uint8)
    for y in range(2, 128, 5):
        crop[y:y + 1, :] = np.clip(crop[y:y + 1, :].astype(np.int16) - 80, 0, 255)
    for x0, y0, x1, y1 in [
        (12, 6, 116, 26), (34, 20, 58, 116), (72, 20, 96, 116),
        (30, 48, 100, 68), (0, 92, 42, 122), (96, 0, 127, 72),
    ]:
        cv2.rectangle(crop, (x0, y0), (x1, y1), 25, -1)
    fields, _mg, _mask = compute_stage0_from_crop(crop, 0.0, {}, "gtang666/CalliTrain", 128, 128)
    meta = json.loads(fields["metrics_json"])
    assert meta["polarity"] == "dark_ink"
    guard = meta.get("polarity_guard")
    assert isinstance(guard, dict) and guard.get("switched") is True


def test_single_observation_width_is_robustly_clamped(tmp_path, monkeypatch=None) -> None:
    from mogu.ir import fast_json
    from mogu.stats.category import _category_build_char_record

    ir = {
        "char": "勋",
        "script": "kai",
        "quality": {"confidence": 0.9, "metrics": {"geometry_score": 0.8}},
        "provenance": {"master_id": "m1"},
        "strokes": [
            _stroke("heng", [[120, 260], [880, 260]], 120.0),
            _stroke("shu", [[500, 180], [500, 800]], 118.0),
            _stroke("pie", [[500, 400], [220, 850]], 116.0),
        ],
    }
    path = tmp_path / "xun.json"
    path.write_text(json.dumps(ir), encoding="utf-8")
    row = {"char": "勋", "structure_op": "single", "components": [{"slot": "single", "radical": "勋"}],
           "stroke_order_priors": ["heng", "shu", "pie"], "stroke_count": 3}
    stroke_stats = {
        "heng": {"width_mean_em": {"median": 80.0}},
        "shu": {"width_mean_em": {"median": 80.0}},
        "pie": {"width_mean_em": {"median": 80.0}},
    }
    source, n_obs, payload, _ = _category_build_char_record(
        row, [("x", str(path), 1.0)], cat="kai", version="test",
        chassis_map={"勋": {"stroke_count": 3, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={},
        stroke_stats=stroke_stats, load_ir_fn=fast_json.loads_file,
    )
    rec = json.loads(payload)
    assert source == "mixed" and n_obs == 1
    assert max(st["width_mean_em"] for st in rec["strokes"]) <= 130.0


def test_strict_count_keeps_one_stroke_delta_when_expected_ge3(tmp_path) -> None:
    from mogu.ir import fast_json
    from mogu.stats.category import _category_build_char_record

    def mk_stroke(kind, y):
        return _stroke(kind, [[150, y], [850, y]], 70.0)

    ir = {
        "char": "瓦",
        "script": "kai",
        "quality": {"confidence": 0.9, "metrics": {"geometry_score": 0.8}},
        "provenance": {"master_id": "m1"},
        "strokes": [mk_stroke("heng", 200 + i * 120) for i in range(5)],
    }
    path = tmp_path / "wa.json"
    path.write_text(json.dumps(ir), encoding="utf-8")
    row = {"char": "瓦", "structure_op": "single", "components": [{"slot": "single", "radical": "瓦"}],
           "stroke_order_priors": ["shu"] * 4, "stroke_count": 4}
    source, n_obs, payload, _ = _category_build_char_record(
        row, [("x", str(path), 1.0)], cat="kai", version="test",
        chassis_map={"瓦": {"stroke_count": 4, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={},
        stroke_stats={}, load_ir_fn=fast_json.loads_file,
    )
    rec = json.loads(payload)
    assert source == "mixed" and n_obs == 1
    assert rec["evidence"]["count_filter"]["mode"] == "nearest_delta1"
    assert rec["evidence"]["count_filter"]["kept_count"] == 1


def test_cross_script_skeleton_template_borrows_missing_radical(tmp_path) -> None:
    from types import SimpleNamespace
    from mogu.stats.category import _augment_template_bank_from_other_scripts

    src_dir = tmp_path / "kai"
    src_dir.mkdir(parents=True)
    rec = {
        "char": "鼠",
        "source": "observed",
        "confidence": 0.8,
        "strokes": [
            {"kind": "shu", "centerline_mean_em": [[300, 120], [300, 500]], "width_mean_em": 60.0},
            {"kind": "heng", "centerline_mean_em": [[300, 500], [720, 520]], "width_mean_em": 58.0},
            {"kind": "na", "centerline_mean_em": [[520, 420], [820, 860]], "width_mean_em": 62.0},
        ],
    }
    (src_dir / "skeleton.jsonl").write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer1_dir=tmp_path))
    chassis = {"鼹": {"components": [{"slot": "left", "radical": "鼠"}, {"slot": "right", "radical": "晏"}]}}
    bank: dict = {}
    stats = _augment_template_bank_from_other_scripts(bank, cfg, "clerical", chassis)
    assert stats["borrowed"] == 1
    assert "鼠" in bank and bank["鼠"][0]["_cross_script_source"] == "kai"
    assert bank["鼠"][0]["weight"] < 1.0



def test_single_observation_width_outlier_falls_back_to_assembly(tmp_path) -> None:
    from mogu.ir import fast_json
    from mogu.stats.category import _category_build_char_record

    ir = {
        "char": "勋",
        "script": "kai",
        "quality": {"confidence": 0.85, "metrics": {"geometry_score": 0.85}},
        "provenance": {"master_id": "unattributed"},
        "strokes": [
            _stroke("heng", [[120, 260], [880, 260]], 260.0),
            _stroke("shu", [[500, 180], [500, 800]], 280.0),
            _stroke("pie", [[500, 400], [220, 850]], 240.0),
        ],
    }
    path = tmp_path / "xun_bad.json"
    path.write_text(json.dumps(ir), encoding="utf-8")
    row = {"char": "勋", "structure_op": "single", "components": [{"slot": "single", "radical": "勋"}],
           "stroke_order_priors": ["heng", "shu", "pie"], "stroke_count": 3}
    stroke_stats = {k: {"width_mean_em": {"median": 80.0}} for k in ("heng", "shu", "pie")}
    source, n_obs, payload, _ = _category_build_char_record(
        row, [("x", str(path), 1.0)], cat="kai", version="test",
        chassis_map={"勋": {"stroke_count": 3, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={},
        stroke_stats=stroke_stats, load_ir_fn=fast_json.loads_file,
    )
    rec = json.loads(payload)
    assert source == "assembled" and n_obs == 0
    assert rec["evidence"]["count_filter"]["mode"] == "single_width_outlier_rejected"


def test_cross_script_template_widths_are_normalized_to_target_script() -> None:
    from mogu.stats.component_templates import extract_skeleton_record_template

    rec = {
        "char": "鼠",
        "source": "observed",
        "confidence": 0.8,
        "strokes": [
            {"kind": "shu", "centerline_mean_em": [[300, 120], [300, 500]], "width_mean_em": 60.0},
            {"kind": "heng", "centerline_mean_em": [[300, 500], [720, 520]], "width_mean_em": 58.0},
        ],
    }
    tpl = extract_skeleton_record_template(rec, width_scale_by_kind={"shu": 0.5, "heng": 0.5})
    assert tpl is not None
    assert tpl["widths_em"] == [30.0, 29.0]


def test_mixed_width_clamped_again_after_script_grammar(tmp_path) -> None:
    from mogu.ir import fast_json
    from mogu.stats.category import _category_build_char_record

    # Narrow glyph in clerical: aspect grammar stretches x by 1.6x and inflates
    # stroke widths by 1.21x; the post-grammar clamp must keep them <= ceiling.
    ir = {
        "char": "丨",
        "script": "clerical",
        "quality": {"confidence": 0.9, "metrics": {"geometry_score": 0.8}},
        "provenance": {"master_id": "m1"},
        "strokes": [
            _stroke("shu", [[490, 100], [510, 900]], 115.0),
            _stroke("heng", [[480, 500], [520, 520]], 115.0),
        ],
    }
    path = tmp_path / "narrow.json"
    path.write_text(json.dumps(ir), encoding="utf-8")
    row = {"char": "丨", "structure_op": "single", "components": [{"slot": "single", "radical": "丨"}],
           "stroke_order_priors": ["shu", "heng"], "stroke_count": 2}
    stroke_stats = {
        "shu": {"width_mean_em": {"median": 80.0}},
        "heng": {"width_mean_em": {"median": 80.0}},
    }
    source, n_obs, payload, _ = _category_build_char_record(
        row, [("x", str(path), 1.0)], cat="clerical", version="test",
        chassis_map={"丨": {"stroke_count": 2, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={},
        stroke_stats=stroke_stats, load_ir_fn=fast_json.loads_file,
    )
    rec = json.loads(payload)
    assert source == "mixed" and n_obs == 1
    assert max(st["width_mean_em"] for st in rec["strokes"]) <= 120.0
    assert rec["evidence"]["post_grammar_width_clamp"]["n_strokes_clamped"] >= 1
