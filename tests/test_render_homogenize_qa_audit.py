"""Regression tests for font/homogenize.py, font/render.py, and font/yanshi_qa.py audit fixes."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from mogu.config import load_config
from mogu.font.builder import build_ttf_font
from mogu.font.homogenize import compute_hybrid_optical_gravity, homogenize_glyph_contours
from mogu.font.render import _cell_topology, render_font_qa_sheets, verify_ttf_raster_ink
from mogu.font.yanshi_qa import _evaluate_quality, _select_chars


def _sample_ir(char: str = "永") -> dict:
    return {
        "schema_version": "mogu-glyph-ir/1.0",
        "char": char,
        "codepoint": f"U+{ord(char):04X}",
        "script": "kai",
        "canvas": {"upm": 1000, "ascender": 880, "descender": -120},
        "provenance": {"class": "authentic", "quality_grade": "A", "source_id": "test"},
        "strokes": [
            {
                "id": "s0",
                "type": "heng",
                "order": 0,
                "centerline": [[180.0, 300.0], [500.0, 300.0], [820.0, 300.0]],
                "widths": [42.0, 46.0, 42.0],
                "pressure": [0.7, 0.8, 0.7],
                "entry": "exposed",
                "exit": "pressed",
            },
            {
                "id": "s1",
                "type": "shu",
                "order": 1,
                "centerline": [[500.0, 160.0], [500.0, 500.0], [500.0, 840.0]],
                "widths": [46.0, 48.0, 44.0],
                "pressure": [0.8, 0.85, 0.75],
                "entry": "hidden",
                "exit": "tapered",
            },
        ],
    }


def test_homogenize_gravity_subtracts_cw_holes_and_preserves_nested_islands() -> None:
    # CCW outer square [100..900] + large CW right-side hole [350..850, 150..850]
    outer = [[100.0, 100.0], [900.0, 100.0], [900.0, 900.0], [100.0, 900.0]]
    right_hole = [[350.0, 150.0], [350.0, 850.0], [850.0, 850.0], [850.0, 150.0]]
    gx, gy = compute_hybrid_optical_gravity([outer, right_hole], upm=1000.0)
    assert gx < 460.0, f"Expected left-shifted optical gravity for right-hollow glyph, got gx={gx}"
    assert abs(gy - 500.0) < 5.0

    # Symmetric hollow ring + nested CCW island on the left (like 回 with offset inner box)
    sym_hole = [[200.0, 200.0], [200.0, 800.0], [800.0, 800.0], [800.0, 200.0]]
    left_island = [[250.0, 350.0], [450.0, 350.0], [450.0, 650.0], [250.0, 650.0]]
    gx_ring, _ = compute_hybrid_optical_gravity([outer, sym_hole], upm=1000.0)
    gx_nested, _ = compute_hybrid_optical_gravity([outer, sym_hole, left_island], upm=1000.0)
    assert gx_nested < gx_ring - 10.0

    # Single reversed CW contour fallback must still rasterize as ink (not empty)
    rev_square = list(reversed(outer))
    gx_rev, gy_rev = compute_hybrid_optical_gravity([rev_square], upm=1000.0)
    assert abs(gx_rev - 500.0) < 10.0
    assert abs(gy_rev - 500.0) < 10.0

    # homogenize_glyph_contours preserves contour count and finite coordinates
    hom = homogenize_glyph_contours([outer, right_hole], char="口", stroke_count=3, is_authentic=True)
    assert len(hom) == 2
    assert len(hom[0]) == 4 and len(hom[1]) == 4


def test_render_cell_topology_border_ink_single_hole() -> None:
    # Full ink cell with a single interior white hole (n_bg == 2: background label 0=ink, 1=hole)
    cell = np.zeros((16, 16), dtype=np.uint8)
    cell[5:11, 5:11] = 255
    assert _cell_topology(cell) == (1, 1)
    assert _cell_topology(cell, ink_mask=(cell < 200)) == (1, 1)

    # Blank cell
    blank = np.full((16, 16), 255, dtype=np.uint8)
    assert _cell_topology(blank) == (0, 0)
    assert _cell_topology(blank, ink_mask=(blank < 200)) == (0, 0)


def test_render_font_qa_sheets_rejects_inf_and_bool_layout_hints(tmp_path: Path) -> None:
    cfg_p = tmp_path / "mogu.toml"
    cfg_p.write_text("", encoding="utf-8")
    cfg = load_config(cfg_p)
    res = build_ttf_font(cfg, master_id="hint_test", glyph_irs=[_sample_ir("永")], charset=None)

    manifest_p = res.ttf_path.parent / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8")) if manifest_p.exists() else {}
    manifest["morphology_layout_hints"] = {
        "char_gap_ratio": "inf",
        "line_pitch_ratio": True,
        "char_pitch_ratio": "inf",
        "line_axis_sway_norm": True,
        "line_axis_slope_abs_deg": "-inf",
    }
    manifest_p.write_text(json.dumps(manifest), encoding="utf-8")

    qa = render_font_qa_sheets(res.ttf_path, tmp_path / "qa_out", max_overview_pages=1)
    assert Path(qa["vertical_path"]).exists()
    check = verify_ttf_raster_ink(res.ttf_path, chars=["永"])
    assert check["checked_count"] == 1
    assert check["blank_count"] == 0


def test_yanshi_qa_rejects_bool_as_float_and_string_as_bool() -> None:
    ev = _evaluate_quality(
        {
            "confidence": True,
            "metrics": {
                "total_loss": False,
                "soft_iou": True,
                "width_rel_err": False,
                "topology_ok": "false",
                "topology_count_ok": "false",
                "expected_strokes": True,
                "actual_strokes": "bad",
            },
        },
        max_loss=0.38,
        min_iou=0.78,
        min_confidence=0.62,
        max_width_err=0.45,
    )
    assert ev["flagged"] is True
    assert ev["score"] < 0.2
    for key in ("total_loss", "soft_iou", "confidence", "width_rel_err", "topology_ok", "topology_count_ok"):
        assert f"invalid_metric:{key}" in ev["flags"]

    ev_ok = _evaluate_quality(
        {
            "confidence": 0.9,
            "metrics": {
                "total_loss": 0.12,
                "soft_iou": 0.91,
                "width_rel_err": 0.1,
                "topology_ok": True,
                "topology_count_ok": True,
                "expected_strokes": 5,
                "actual_strokes": 5,
            },
        },
        max_loss=0.38,
        min_iou=0.78,
        min_confidence=0.62,
        max_width_err=0.45,
    )
    assert ev_ok["flagged"] is False
    assert ev_ok["score"] > 0.85


def test_yanshi_qa_select_chars_filters_multichar_entries(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy.ttf"
    selected = _select_chars(dummy, chars=["永", "草01", "", "天", None], limit=10)
    assert selected == ["永", "天"]
