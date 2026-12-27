"""Regression tests for Round-3 audit fixes across vision, font, stats, compose, IR, store, and corpus."""

from __future__ import annotations

import math
import threading
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mogu.compose.constraints import _clamp
from mogu.config import load_config
from mogu.corpus.morphology import extract_stroke_morphology
from mogu.corpus.stage01 import crop_with_bbox
from mogu.corpus.store import CorpusStore
from mogu.ir.geometry_quality import effective_confidence
from mogu.ir.plate_adapter import _affine_to_2x3
from mogu.stats.advanced import _convex_hull_poly, extract_glyph_advanced_features
from mogu.stats.alignment import match_strokes_hungarian, resample_centerline, stroke_geometry_tokens
from mogu.stats.hierarchical import (
    fit_bradley_terry_weights,
    gaussian_posterior_with_missing,
    weighted_mean_covariance,
)
from mogu.stats.master_style import _glyph_global_metrics
from mogu.stats.organs import _extract_stroke_arrays
from mogu.stats.physics_style import _precision_weighted_summary, aggregate_physics_observations
from mogu.vision.calibration import compute_calibration_metrics
from mogu.vision.provider import VLMResponse
from mogu.vision.roles.noise_curator import _normalize_verdict
from mogu.vision.roles.style_critic import (
    run_batch_style_auditor,
    run_style_critic,
    translate_style_adjustment_to_request,
)


def test_style_critic_uses_complete_json_and_preserves_zero_strength(tmp_path: Path) -> None:
    img_p = tmp_path / "g.png"
    Image.new("RGB", (64, 64), (255, 255, 255)).save(img_p)

    class _Provider:
        def __init__(self) -> None:
            self.roles: list[str] = []

        def complete_json(self, *, role: str, prompt: str, prompt_version: str, image_paths, **kwargs):
            self.roles.append(role)
            if role == "batch_style_auditor":
                payload = {"flagged_cells": ["A1"], "reasons": {"A1": "drift"}, "batch_pass": False}
            else:
                payload = {
                    "schema_version": "style-adjustment/1.0",
                    "needs_adjustment": True,
                    "component_adjust": [{"slot": "left", "action": "scale_down", "severity": "mild"}],
                    "stroke_role_adjust": [{"target": "primary_heng", "action": "shorten"}],
                    "organ_swap": [{"target": "exit", "action": "sharper_hook"}],
                    "whitespace_fix": [],
                }
            return VLMResponse(
                provider="mock", model="mock", raw_text="{}", parsed_json=payload,
                cache_hit=False, elapsed_ms=1.0, cache_key="k", input_image_sha256="h",
            )

    prov = _Provider()
    b_res = run_batch_style_auditor(prov, [{"char": "永", "render_path": str(img_p)}], [img_p], tmp_path / "out")
    assert b_res["flagged_chars"] == ["永"]

    sc_res = run_style_critic(prov, char="永", render_path=img_p, ref_images=[img_p], out_dir=tmp_path / "out")
    assert sc_res["needs_adjustment"] is True
    assert prov.roles == ["batch_style_auditor", "style_critic"]

    updated = translate_style_adjustment_to_request(sc_res, {"style_strength": 0.0, "weights": {"layout": 0.25}})
    assert updated["style_strength"] == 0.0
    assert updated["weights"]["layout"] > 0.25
    assert updated.get("organ_swap_hints")


def test_noise_curator_rejects_nan_confidence_and_bool_components() -> None:
    norm = _normalize_verdict({
        "verdict": "clean_partial",
        "confidence": float("nan"),
        "keep_components": [True, 2, "3"],
        "erase_components": [False, 4],
        "reasons": [{"component": True, "label": "speck", "confidence": float("nan")}],
    })
    assert norm["confidence"] == 0.0
    assert norm["keep_components"] == [2, 3]
    assert norm["erase_components"] == [4]
    assert norm["reasons"][0]["confidence"] == 0.0
    assert norm["reasons"][0]["component"] == 0


def test_corpus_store_replace_rolls_back_on_error(tmp_path: Path) -> None:
    db_p = tmp_path / "corpus.sqlite"
    store = CorpusStore(db_p)
    try:
        store.ingest_records([
            {"record_type": "source", "source_id": "s1", "dataset_id": "d1", "script": "kai"},
            {"record_type": "character", "record_id": "r1", "source_id": "s1", "dataset_id": "d1", "char": "永", "script": "kai"},
        ])

        def _failing_gen():
            yield {"record_type": "source", "source_id": "s2", "dataset_id": "d1", "script": "kai"}
            raise RuntimeError("boom mid-stream")

        with pytest.raises(RuntimeError, match="boom"):
            store.ingest_records(_failing_gen(), replace=True)

        cnt = store.conn.execute("SELECT COUNT(*) FROM corpus_characters").fetchone()[0]
        assert cnt == 1
    finally:
        store.close()


def test_alignment_numpy_arrays_and_variable_length_hungarian() -> None:
    pts = np.array([[100.0, 100.0]], dtype=np.float64)
    w = np.array([30.0], dtype=np.float64)
    out_p, out_w = resample_centerline(pts, w, k=4)
    assert out_p.shape == (4, 2)
    assert float(out_w[0]) == 30.0

    tok = stroke_geometry_tokens({
        "centerline_em": np.array([[100.0, 200.0], [500.0, 200.0]], dtype=np.float64),
        "widths_em": np.array([20.0, 40.0], dtype=np.float64),
    })
    assert math.isfinite(tok["width_mean_em"]) and tok["width_mean_em"] > 0.0

    # Variable-length strokes should not raise ValueError on NumPy >= 1.24
    ref = [np.array([[0.0, 0.0], [10.0, 0.0]]), np.array([[0.0, 10.0], [5.0, 10.0], [10.0, 10.0]])]
    cand = [np.array([[0.0, 10.0], [10.0, 10.0]]), np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])]
    matches = match_strokes_hungarian(ref, cand)
    assert len(matches) == 2


def test_master_style_empty_centerline_and_organs_widths_em() -> None:
    gm = _glyph_global_metrics({"strokes": [{"centerline_em": []}]})
    assert gm["aspect_ratio"] == 1.0

    pts, wl, wr, _ = _extract_stroke_arrays({
        "centerline_em": [[100.0, 100.0], [400.0, 100.0]],
        "widths_em": [40.0, 60.0],
    })
    assert len(pts) == 2
    assert np.allclose(wl, [20.0, 30.0])
    assert np.allclose(wr, [20.0, 30.0])

    # Left explicit, right missing -> only right halved from widths_em
    _, wl2, wr2, _ = _extract_stroke_arrays({
        "centerline_em": [[100.0, 100.0], [400.0, 100.0]],
        "width_left_em": [15.0, 15.0],
        "widths_em": [40.0, 60.0],
    })
    assert np.allclose(wl2, [15.0, 15.0])
    assert np.allclose(wr2, [20.0, 30.0])


def test_physics_style_nan_guard_and_stroke_material_aggregation() -> None:
    res = _precision_weighted_summary([(1.0, float("nan"), 0.8, 0.1), (2.0, 0.1, 0.9, 0.0)])
    assert math.isfinite(res["value"]) and math.isfinite(res["std_err"])

    agg = aggregate_physics_observations([
        {"material": {"stroke_opacity": [0.8, 0.9], "stroke_water": [0.4, 0.5], "stroke_dry_brush": [0.2]}},
    ])
    assert "stroke_opacity" in agg["material"]
    assert "stroke_water" in agg["material"]
    assert "stroke_dry_brush" in agg["material"]


def test_advanced_collinear_hull_and_hierarchical_vectorization() -> None:
    collinear = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]], dtype=np.float64)
    hull = _convex_hull_poly(collinear)
    assert hull.shape == (0, 2)

    X = np.array([
        [1.0, 2.0, np.nan],
        [2.0, 4.0, 6.0],
        [3.0, np.nan, 8.0],
        [4.0, 8.0, 10.0],
    ], dtype=np.float64)
    w = np.array([1.0, 2.0, 1.0, 2.0], dtype=np.float64)
    means, cov, n_eff = weighted_mean_covariance(X, w)
    assert means.shape == (3,)
    assert cov.shape == (3, 3)
    assert np.all(np.isfinite(cov))
    assert np.allclose(cov, cov.T)
    assert n_eff > 0

    mu0 = np.zeros(3)
    gp = gaussian_posterior_with_missing(X, prior_mean=mu0, prior_cov=np.eye(3), noise_var=1.0, weights=w)
    assert len(gp["mean"]) == 3 and np.all(np.isfinite(gp["mean"]))

    with pytest.raises(ValueError):
        fit_bradley_terry_weights(np.ones((3, 2)), np.ones(2))


def test_constraints_nan_and_zero_preservation_in_ir() -> None:
    val, clamped = _clamp(float("nan"), 0.2, 1.0)
    assert val == 0.2 and clamped is True

    assert effective_confidence(0.0, {"geometry_score": 0.9}) == 0.0

    mat = _affine_to_2x3({"scale_x": 0.0, "scale_y": 1.0})
    assert mat[0][0] == 0.0 and mat[1][0] == 0.0


def test_calibration_min_samples_and_config_missing_file(tmp_path: Path) -> None:
    res = compute_calibration_metrics([
        {"human_verdict": "pass", "agent_verdict": "pass", "human_vetoes": "wrong_char", "agent_vetoes": ["wrong_char"]},
    ])
    assert res["auto_pass_allowed"] is False
    assert res["hard_veto_recall"] == 1.0

    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.toml")


def test_stage01_nan_bbox_and_morphology_vectorized_proximity() -> None:
    gray = np.full((32, 32), 255, dtype=np.uint8)
    crop, ratio, bbox = crop_with_bbox(gray, [float("nan"), 0.0, 1.0, 1.0])
    assert ratio == 1.0 and bbox is None

    strokes = [
        {"stroke_index": 0, "entry_pt": [100.0, 100.0], "exit_pt": [400.0, 100.0], "body_samples": [[250.0, 100.0]], "chord_angle_deg": 0.0, "width_mean_em": 25.0},
        {"stroke_index": 1, "entry_pt": [250.0, 105.0], "exit_pt": [250.0, 500.0], "body_samples": [[250.0, 300.0]], "chord_angle_deg": 90.0, "width_mean_em": 25.0},
    ]
    res = extract_stroke_morphology(strokes)
    assert res["available"] is True
    assert res["connection_topology"]["nearest_distance_mean"] >= 0.0
    assert res["connection_topology"]["connected_pair_count"] == 1
