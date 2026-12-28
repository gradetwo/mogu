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
