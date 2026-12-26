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
