"""Regression tests for stripe/border-bar/variant/no-barcode quality guards."""
from __future__ import annotations

import numpy as np

from mogu.corpus.bridge import detect_traditional_in_simplified
from mogu.corpus.stage01 import _strip_border_frame_lines
from mogu.corpus.stage0_repair import detect_stripe_or_grid_artifact
from mogu.stats.category import _RADICAL_TEMPLATE_ALIASES


def test_detect_stripe_or_grid_artifact_catches_dense_vertical_fence() -> None:
    # Simulate a corrupted rubbing filled with dense vertical stripes (e.g. 函/菌/痼)
    mask = np.zeros((96, 96), dtype=bool)
    for col in range(12, 84, 6):
        mask[8:88, col : col + 3] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is True
    assert res["stripe_score"] >= 0.62


def test_detect_stripe_or_grid_artifact_allows_normal_three_vertical_strokes() -> None:
    # Legitimate 3-vertical-stroke character like 川 must NOT be flagged
    mask = np.zeros((96, 96), dtype=bool)
    mask[16:80, 20:26] = True
    mask[14:82, 46:52] = True
    mask[12:86, 72:78] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is False


def test_detect_stripe_catches_dense_horizontal_grid() -> None:
    mask = np.zeros((96, 96), dtype=bool)
    for row in range(12, 84, 6):
        mask[row : row + 3, 8:88] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is True


def test_detect_stripe_allows_dense_boxed_glyph_with_wide_horizontal_strokes() -> None:
    # Seal-script 圆 (囗 + 員) has thin box borders and several wide horizontal
    # strokes: dense, but a real calligraphic glyph, not a rubbing grid artifact.
    mask = np.zeros((96, 96), dtype=bool)
    mask[6:90, 8:10] = True
    mask[6:90, 86:88] = True
    mask[6:8, 8:88] = True
    mask[88:90, 8:88] = True
    for row in np.linspace(18, 78, 4).astype(int):
        mask[row : row + 2, 10:86] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is False


def test_strip_border_frame_lines_removes_inset_top_bar() -> None:
    # Simulate a straight black frame line inset 2 px from the top (e.g. 雀/鬟/露)
    mask = np.zeros((96, 96), dtype=bool)
    mask[2:5, 4:92] = True  # inset top border bar (>72% width)
    # Glyph body below a clean white gap
    mask[20:80, 28:68] = True
    cleaned, cleared = _strip_border_frame_lines(mask)
    assert cleared > 0
    assert not cleaned[2:5, 4:92].any()
    assert cleaned[20:80, 28:68].all()


def test_detect_traditional_in_simplified_blocks_high_delta_mismatches() -> None:
    # 国(8) vs 國(11), 临(9) vs 臨(17), 闻(9) vs 聞(14), 韩(12) vs 韓(17)
    assert detect_traditional_in_simplified("国", 11) is True
    assert detect_traditional_in_simplified("国", 8) is False
    assert detect_traditional_in_simplified("临", 17) is True
    assert detect_traditional_in_simplified("临", 9) is False
    assert detect_traditional_in_simplified("闻", 14) is True
    assert detect_traditional_in_simplified("韩", 17) is True
    assert detect_traditional_in_simplified("永", 12) is False


def test_radical_template_aliases_cover_common_simplified_radicals() -> None:
    assert "金" in _RADICAL_TEMPLATE_ALIASES["钅"]
    assert "車" in _RADICAL_TEMPLATE_ALIASES["车"]
    assert "言" in _RADICAL_TEMPLATE_ALIASES["讠"]
    assert "人" in _RADICAL_TEMPLATE_ALIASES["亻"]


def test_detect_stripe_allows_irregular_seal_dense_vertical_strokes() -> None:
    # Dense seal-script glyphs (e.g. 沛/涤) contain several tall vertical strokes
    # with uneven widths/spacing: dense, but not a periodic rubbing fence.
    mask = np.zeros((61, 52), dtype=bool)
    for x, w in [(2, 2), (10, 3), (23, 1), (33, 4), (46, 2)]:
        mask[2:59, x : x + w] = True
    mask[2:4, 2:48] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is False


def test_detect_stripe_allows_four_even_tall_strokes_with_crossing_rows() -> None:
    # Seal 咫-like body: four tall vertical strokes plus horizontal rows.  Fewer
    # than five tall runs is not a dense fence even if columns are periodic.
    mask = np.zeros((61, 44), dtype=bool)
    for x in (3, 14, 25, 36):
        mask[2:59, x : x + 3] = True
    for y in (6, 20, 34, 48):
        mask[y : y + 3, 2:42] = True
    res = detect_stripe_or_grid_artifact(mask)
    assert res["is_stripe_artifact"] is False
