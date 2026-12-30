"""Regression tests for the 512px Stage-0/1 upgrade and native resolution tiering."""
from __future__ import annotations

import json
import zlib

import cv2
import numpy as np

from mogu.corpus.bridge import stage2_row_to_glyph_ir
from mogu.corpus.resolution import (
    build_resolution_meta,
    classify_resolution_tier,
    resolution_weight,
)
from mogu.corpus.stage01 import (
    CANVAS,
    INNER,
    PAD,
    _normalize_mask,
    extract_stage1_from_mask,
)
from mogu.corpus.stroke_geometry import _Branch, _prune_spurs
from mogu.ir.geometry_quality import (
    geometry_metrics_from_structural,
    is_resolution_acceptable_for_font,
)


def test_512_canvas_and_normalization_shape() -> None:
    assert (CANVAS, INNER, PAD) == (512, 480, 16)
    mask = np.zeros((120, 80), dtype=np.uint8)
    cv2.line(mask, (15, 15), (65, 15), 1, 4)
    cv2.line(mask, (40, 10), (40, 105), 1, 5)
    norm = _normalize_mask(mask)
    assert norm is not None
    canvas, tw, th, nw, nh, ox, oy, scale = norm
    assert canvas.shape == (512, 512)
    assert max(nw, nh) == INNER
    assert scale == INNER / float(max(tw, th))
    assert int(canvas.sum()) > 0


def test_resolution_tiers_stroke_width_refinement_and_gating() -> None:
    assert classify_resolution_tier(512) == "high_detail"
    assert classify_resolution_tier(256) == "medium_detail"
    assert classify_resolution_tier(128) == "low_detail"
    assert classify_resolution_tier(64) == "coarse_only"
    # Thin native strokes demote one tier; sub-sampling <1.5px becomes coarse-only.
    assert classify_resolution_tier(512, native_stroke_px=2.0) == "medium_detail"
    assert classify_resolution_tier(256, native_stroke_px=2.0) == "low_detail"
    assert classify_resolution_tier(512, native_stroke_px=1.0) == "coarse_only"
    assert resolution_weight("high_detail") == 1.0
    assert resolution_weight("medium_detail") < 1.0
    meta = build_resolution_meta(420, 300, native_stroke_px=6.0, upscale_factor=1.0)
    assert meta["resolution_tier"] == "high_detail"
    assert meta["native_max_side"] == 420 and meta["native_min_side"] == 300

    structural = {"resolution": meta}
    metrics = geometry_metrics_from_structural(structural)
    assert metrics["resolution_tier"] == "high_detail"
    assert metrics["resolution_native_max_side"] == 420
    assert metrics["resolution_native_stroke_px"] == 6.0
    for tier, expected in (
        ("high_detail", True),
        ("medium_detail", True),
        ("low_detail", False),
        ("coarse_only", False),
    ):
        doc = {"quality": {"metrics": {"resolution_tier": tier}}}
        assert is_resolution_acceptable_for_font(doc) is expected


def test_stage1_records_native_resolution_metadata() -> None:
    mask = np.zeros((160, 160), dtype=np.uint8)
    cv2.line(mask, (25, 30), (135, 30), 1, 7)
    cv2.line(mask, (80, 25), (80, 140), 1, 7)
    feats = extract_stage1_from_mask(
        mask,
        "十",
        "kai",
        {"stroke_count": 2},
        resolution_meta={"native_max_side": 160, "native_min_side": 120},
    )
    assert feats is not None
    res = feats["structural_keypoints"]["resolution"]
    assert res["native_max_side"] == 160
    assert res["native_min_side"] == 120
    assert res["resolution_tier_crop"] == "low_detail"
    assert res["resolution_tier"] in ("low_detail", "coarse_only")
def test_coarse_only_bridge_is_not_accepted_for_fine_glyph_ir() -> None:
    def _stroke(cls, pts, r=5.0):
        return {
            "stroke_idx": 0, "stroke_class": cls, "entry_pt": pts[0],
            "body_samples": pts[1:-1], "turn_pts": [], "exit_pt": pts[-1],
            "pressure_envelope": [1.0] * 12, "r_left_mean": r, "r_right_mean": r,
        }
    row = {
        "record_id": "coarse0000000001", "source_id": "src:1",
        "dataset_id": "test/dataset", "char": "十", "script": "kai",
        "quality_grade": "A", "provenance_class": "authentic",
        "structural_json": json.dumps({
            "ink_bbox": [20, 20, 140, 140],
            "resolution": build_resolution_meta(80, 80, native_stroke_px=4.0).copy(),
        }),
        "prior_log_json": json.dumps({"rule_mode": "orthodox_hv_prior"}),
        "strokes_z": zlib.compress(json.dumps([
            _stroke("heng", [[100.0, 300.0], [500.0, 300.0], [900.0, 300.0]]),
            _stroke("shu", [[500.0, 100.0], [500.0, 500.0], [500.0, 900.0]]),
        ]).encode("utf-8")),
    }
    ir, reason = stage2_row_to_glyph_ir(row)
    assert reason is None and ir is not None
    assert ir["quality"]["metrics"]["resolution_tier"] == "coarse_only"
    assert ir["quality"]["accepted"] is False
    assert is_resolution_acceptable_for_font(ir) is False


def test_spur_prune_removes_cap_fork_but_keeps_real_short_dot() -> None:
    # Thick tip cap fork: two short leaf arms at the same junction with nearby ends.
    cap = [
        _Branch(0, 1, 0, [(36.0, 40.0), (20.0, 20.0)], 20.0),
        _Branch(1, 2, 0, [(36.0, 40.0), (52.0, 20.0)], 20.0),
        _Branch(2, 0, 3, [(36.0, 40.0), (36.0, 120.0)], 80.0),
    ]
    kept, pruned = _prune_spurs(cap, min_spur_len=25.0, stroke_radius_px=8.0)
    assert pruned == 2 and [b.branch_id for b in kept] == [2]

    # Single short leaf attached to a spine is a real dot/short stroke, keep it.
    dot = [
        _Branch(0, 1, 0, [(20.0, 20.0), (28.0, 32.0)], 14.0),
        _Branch(1, 0, 2, [(28.0, 32.0), (28.0, 120.0)], 88.0),
    ]
    kept_dot, pruned_dot = _prune_spurs(dot, min_spur_len=25.0, stroke_radius_px=8.0)
    assert pruned_dot == 0 and len(kept_dot) == 2
