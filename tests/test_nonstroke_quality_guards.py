"""Regression tests for non-stroke noise guards (mask, geometry gate, ranking)."""

from __future__ import annotations

import json
import zlib

import cv2
import numpy as np

from mogu.corpus.bridge import stage2_row_to_glyph_ir
from mogu.corpus.stage01 import (
    _cleanup_mask,
    _select_ink_mask_details,
    compute_stage0_from_crop,
    extract_stage1_from_mask,
)
from mogu.font.builder import glyph_quality_rank
from mogu.ir.geometry_quality import (
    effective_confidence,
    geometry_metrics_from_structural,
    is_geometry_acceptable,
)


def _stroke(cls: str, pts: list[list[float]], r: float = 5.0) -> dict:
    return {
        "stroke_idx": 0,
        "stroke_class": cls,
        "entry_pt": pts[0],
        "body_samples": pts[1:-1],
        "turn_pts": [],
        "exit_pt": pts[-1],
        "pressure_envelope": [0.8, 0.9, 1.0, 1.1, 1.2, 1.2, 1.1, 1.0, 0.9, 0.85, 0.8, 0.75],
        "r_left_mean": r,
        "r_right_mean": r,
    }


def _bridge_row(structural: dict, *, script: str = "kai") -> dict:
    return {
        "record_id": "rec_geometry_0001",
        "source_id": "src:1",
        "dataset_id": "test/dataset",
        "char": "永",
        "script": script,
        "effective_script": script,
        "calligrapher": "测试家",
        "quality_grade": "A",
        "provenance_class": "authentic",
        "structural_json": json.dumps(structural),
        "prior_log_json": json.dumps({"rule_mode": "orthodox_hv_prior"}),
        "strokes_z": zlib.compress(
            json.dumps([
                _stroke("heng", [[100.0, 300.0], [500.0, 300.0], [900.0, 260.0]], r=6.0),
                _stroke("shu", [[500.0, 300.0], [500.0, 600.0], [500.0, 900.0]], r=4.0),
            ]).encode("utf-8")
        ),
    }


def test_noisy_paper_mask_uses_background_normalized_cleaning() -> None:
    rng = np.random.default_rng(7)
    crop = rng.integers(185, 245, size=(128, 128), dtype=np.uint8)
    # Thick synthetic glyph strokes + scattered dark paper-grain specks.
    cv2.rectangle(crop, (34, 40), (42, 102), 35, -1)
    cv2.rectangle(crop, (60, 48), (98, 58), 35, -1)
    cv2.rectangle(crop, (78, 52), (88, 108), 35, -1)
    for _ in range(120):
        y, x = int(rng.integers(0, 128)), int(rng.integers(0, 128))
        crop[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = 70

    mg, mask, _blur, _contrast, polarity, meta = _select_ink_mask_details(crop)
    assert polarity == "dark_ink"
    assert meta["binarization"] == "background_normalized"
    assert meta["raw_components"] > 50
    assert meta["selected_components"] < 20

    fields, _mg, cleaned = compute_stage0_from_crop(
        crop, 0.0, {}, "gtang666/CalliTrain", 128, 128
    )
    metrics = json.loads(fields["metrics_json"])
    assert metrics["binarization"] == "background_normalized"
    assert fields["ink_components"] < 20
    assert cleaned.dtype == bool and int(cleaned.sum()) > 200
    # The mask returned to Stage 1 is the cleaned mask, not the raw speckled mask.
    assert int(cleaned.sum()) < int(mask.sum()) + 1


def test_clean_mask_keeps_small_detached_dot() -> None:
    mask = np.zeros((128, 128), dtype=bool)
    mask[20:70, 20:40] = True  # main body
    mask[80:86, 86:92] = True  # genuine small dot (~2.5% of ink)
    cleaned, _total, _sig, _lr = _cleanup_mask(mask)
    assert int(cleaned.sum()) == int(mask.sum())


def test_geometry_confidence_gates_bridge_and_rank() -> None:
    good_metrics = geometry_metrics_from_structural({
        "geometry_confidence": {
            "score": 0.86,
            "level": "high",
            "expected_strokes": 2,
            "actual_strokes": 2,
            "reasons": [],
        }
    })
    bad_metrics = geometry_metrics_from_structural({
        "geometry_confidence": {
            "score": 0.30,
            "level": "low",
            "expected_strokes": 10,
            "actual_strokes": 22,
            "reasons": ["stroke_count_mismatch:22/10"],
        }
    })
    assert effective_confidence(0.92, good_metrics) > 0.65
    assert effective_confidence(0.92, bad_metrics) < 0.65
    assert is_geometry_acceptable({"quality": {"metrics": good_metrics}})
    assert not is_geometry_acceptable({"quality": {"metrics": bad_metrics}})

    row_bad = _bridge_row({
        "geometry_confidence": {
            "score": 0.30,
            "level": "low",
            "expected_strokes": 10,
            "actual_strokes": 22,
            "reasons": ["stroke_count_mismatch:22/10"],
        }
    })
    ir_bad, reason = stage2_row_to_glyph_ir(row_bad)
    assert reason is None and ir_bad is not None
    assert ir_bad["quality"]["accepted"] is False
    assert ir_bad["quality"]["confidence"] < 0.65
    assert ir_bad["quality"]["metrics"]["geometry_level"] == "low"

    row_good = _bridge_row({
        "geometry_confidence": {
            "score": 0.86,
            "level": "high",
            "expected_strokes": 2,
            "actual_strokes": 2,
            "reasons": [],
        }
    })
    ir_good, reason = stage2_row_to_glyph_ir(row_good)
    assert reason is None and ir_good is not None
    assert ir_good["quality"]["accepted"] is True
    assert ir_good["quality"]["metrics"]["geometry_score"] >= 0.8
    assert glyph_quality_rank(ir_good) > glyph_quality_rank(ir_bad)

    # Same acceptance/shape for yanshi-like fits without geometry metadata.
    legacy, reason = stage2_row_to_glyph_ir(_bridge_row({}))
    assert reason is None and legacy["quality"]["accepted"] is True
    assert is_geometry_acceptable(legacy)

    from mogu.ir.geometry_quality import is_geometry_acceptable_for_font

    medium_mismatch = {
        "script": "kai",
        "quality": {"metrics": {
            "geometry_score": 0.73, "geometry_level": "medium", "geometry_stroke_count_ok": False,
        }},
    }
    assert not is_geometry_acceptable_for_font(medium_mismatch, script="kai")
    # Running/cursive ligatures legitimately alter counts, so they are not rejected.
    assert is_geometry_acceptable_for_font({**medium_mismatch, "script": "running"}, script="running")


def _l1_ir(name: str, master: str, conf: float, score: float, count: int, dx: float = 0.0) -> dict:
    strokes = [
        {"kind": "heng", "centerline_em": [[200.0 + dx, 300.0], [500.0 + dx, 320.0], [800.0 + dx, 300.0]], "widths_em": [50.0, 55.0, 50.0]},
        {"kind": "shu", "centerline_em": [[500.0, 400.0], [500.0, 600.0], [500.0 + dx, 800.0]], "widths_em": [40.0, 45.0, 40.0]},
        {"kind": "na", "centerline_em": [[500.0, 600.0], [700.0, 750.0], [850.0, 850.0]], "widths_em": [30.0, 50.0, 60.0]},
    ][:count]
    return {
        "char": "永",
        "script": "kai",
        "glyph_id": name,
        "provenance": {"master_id": master},
        "source": {},
        "quality": {
            "confidence": conf,
            "metrics": {
                "geometry_score": score,
                "geometry_level": "high" if score >= 0.78 else "medium",
                "geometry_stroke_count_ok": count == 2,
            },
        },
        "strokes": strokes,
    }


def test_l1_strict_script_filters_wrong_count_and_selects_best_reference(tmp_path) -> None:
    from mogu.ir import fast_json
    from mogu.stats.category import _category_build_char_record

    locs = []
    for name, master, conf, score, count, dx in [
        ("bad", "m1", 0.82, 0.75, 3, 0.0),
        ("good", "m2", 0.72, 0.85, 2, 10.0),
        ("mid", "m3", 0.70, 0.78, 2, 0.0),
    ]:
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(_l1_ir(name, master, conf, score, count, dx)), encoding="utf-8")
        locs.append((name, str(path), 1.0))
    row = {
        "char": "永",
        "structure_op": "single",
        "components": [{"slot": "single", "radical": "永"}],
        "stroke_order_priors": ["heng", "shu"],
        "stroke_count": 2,
    }
    kwargs = dict(
        cat="kai", version="test", chassis_map={"永": {"stroke_count": 2, "ids_operator": "single"}},
        learned_comp_box={}, learned_comp_any_box={}, template_bank={}, stroke_stats={},
        load_ir_fn=fast_json.loads_file,
    )
    source, n_obs, payload, _ = _category_build_char_record(row, locs, **kwargs)
    rec = json.loads(payload)
    assert source == "observed" and n_obs == 2 and len(rec["strokes"]) == 2
    # High-geometry reference (dx=10) is preferred over the lower-score mid IR.
    assert rec["strokes"][0]["centerline_mean_em"][0][0] > 202.0

    # Only wrong-count observations remain -> strict script falls back to assembled.
    source2, n_obs2, payload2, _ = _category_build_char_record(row, locs[:1], **kwargs)
    rec2 = json.loads(payload2)
    assert source2 == "assembled" and n_obs2 == 0 and len(rec2["strokes"]) == 2


def test_stage1_cleaned_mask_recovers_noisy_speck_glyph() -> None:
    rng = np.random.default_rng(11)
    crop = rng.integers(175, 240, size=(110, 110), dtype=np.uint8)
    cv2.rectangle(crop, (24, 24), (86, 34), 30, -1)
    cv2.rectangle(crop, (50, 30), (60, 88), 30, -1)
    cv2.rectangle(crop, (30, 70), (82, 80), 30, -1)
    for _ in range(200):
        y, x = int(rng.integers(0, 110)), int(rng.integers(0, 110))
        crop[max(0, y - 1):y + 1, max(0, x - 1):x + 1] = 65
    _fields, _mg, cleaned = compute_stage0_from_crop(crop, 0.0, {}, "gtang666/CalliTrain", 110, 110)
    feat = extract_stage1_from_mask(cleaned, "王", "kai", {"stroke_count": 4, "ids_operator": "⿱"})
    assert feat is not None
    assert len(feat["stroke_keypoints"]) <= 8