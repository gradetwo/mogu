"""Regression tests for the 2026-12-26 comprehensive audit fixes and performance optimizations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mogu._native import curve_dtw_native, robust_summary_native, tps_eval_native
from mogu.compose.constraints import normalize_nib_ar, rasterize_weight_map
from mogu.config import GatesConfig
from mogu.corpus.bridge import build_stage2_glyph_id
from mogu.corpus.stage2 import _apply_axis_rotation
from mogu.corpus.stroke_geometry import fit_cubic_beziers
from mogu.font.chisel import _arc_gaussian_smooth_1d
from mogu.font.yanshi_qa import _evaluate_quality, attach_yanshi_qa_to_manifest
from mogu.ir.plate_adapter import _finite_float
from mogu.ir.validate import validate_ir
from mogu.orchestrator.pipelines import evaluate_three_tier_funnel
from mogu.stats.alignment import compute_pca_modes, match_strokes_hungarian
from mogu.stats.hierarchical import gaussian_posterior_with_missing, weighted_mean_covariance
from mogu.vision.queue import HumanReviewQueue
from mogu.vision.topology_guard import _otsu_mask_from_gray, analyze_binary_topology
from mogu.vision.verdicts import evaluate_fit_verdict


def test_bridge_glyph_id_strips_whitespace() -> None:
    gid1 = build_stage2_glyph_id("ouyang_xun", "  src_01 ", "永", "rec_1234567890")
    gid2 = build_stage2_glyph_id("ouyang_xun", "src_01", "永", "rec_1234567890")
    assert gid1 == gid2


def test_stage2_axis_rotation_rotates_nib_angle() -> None:
    stroke = {
        "stroke_class": "heng",
        "entry_pt": [200.0, 500.0],
        "body_samples": [[500.0, 500.0]],
        "exit_pt": [800.0, 500.0],
        "nib_angle_deg": 45.0,
    }
    out = _apply_axis_rotation(stroke, 10.0)
    assert out["nib_angle_deg"] == pytest.approx(55.0, abs=1e-3)


def test_plate_adapter_finite_float_rejects_bool_and_nonfinite() -> None:
    assert _finite_float(True) is None
    assert _finite_float(False) is None
    assert _finite_float(float("nan")) is None
    assert _finite_float(float("inf")) is None
    assert _finite_float(3.25) == 3.25


def test_validate_ir_rejects_nonfinite_nib_angle_and_turn_points() -> None:
    base_ir = {
        "ir_version": "2.0",
        "glyph_id": "m/w/永/0",
        "char": "永",
        "script": "kai",
        "strokes": [
            {
                "stroke_index": 1,
                "stroke_class": "heng",
                "centerline_em": [[100.0, 500.0], [900.0, 500.0]],
                "widths_em": [40.0, 40.0],
                "nib_angle_deg": float("nan"),
            }
        ],
    }
    with pytest.raises(Exception):
        validate_ir(base_ir)

    base_ir["strokes"][0]["nib_angle_deg"] = 45.0
    base_ir["strokes"][0]["turn_points_em"] = [[float("inf"), 500.0]]
    with pytest.raises(Exception):
        validate_ir(base_ir)


def test_native_bounds_and_robust_summary_nonfinite_weights() -> None:
    # Mismatched shapes return None gracefully instead of crashing into C out-of-bounds reads
    assert curve_dtw_native(np.zeros((2, 3)), np.zeros((2, 1)), np.zeros((2, 2)), np.zeros((2, 1)), 0.1) is None
    assert tps_eval_native(np.zeros((3, 2)), np.zeros((2, 2)), np.zeros((2, 2))) is None
    assert robust_summary_native([1.0, 2.0], [1.0]) is None

    res = robust_summary_native([10.0, 20.0, 30.0], [1.0, float("inf"), 1.0])
    assert res is not None
    assert math.isfinite(res["median"])
    assert math.isfinite(res["n_eff"])
    assert res["n_eff"] == pytest.approx(2.0, abs=1e-6)


def test_fit_cubic_beziers_converges_cleanly() -> None:
    t = np.linspace(0.0, 1.0, 25)
    pts = np.column_stack([100.0 + 700.0 * t, 400.0 + 180.0 * np.sin(math.pi * t)])
    segs, _ = fit_cubic_beziers(pts, max_error=3.0)
    assert len(segs) >= 1
    assert np.allclose(segs[0]["p0"], pts[0], atol=1e-2)
    assert np.allclose(segs[-1]["p1"], pts[-1], atol=1e-2)


def test_hungarian_allow_reverse_no_double_match() -> None:
    s0 = np.array([[0.0, 0.0], [100.0, 0.0], [200.0, 0.0]])
    s1 = np.array([[0.0, 500.0], [100.0, 500.0], [200.0, 500.0]])
    ref = [s0, s1]
    obs = [s0[::-1].copy(), s1.copy()]
    matches = match_strokes_hungarian(ref, obs, allow_reverse=True)
    assert len(matches) == 2
    matched_obs = [m[1] for m in matches]
    assert len(set(matched_obs)) == 2
    assert matches[0][0] == 0 and matches[0][1] == 0 and matches[0][3] is True
    assert matches[1][0] == 1 and matches[1][1] == 1 and matches[1][3] is False


def test_pca_modes_respects_explicit_center() -> None:
    rng = np.random.default_rng(7)
    base = np.linspace(0.0, 100.0, 16)
    center = np.column_stack([base, np.zeros_like(base)])
    curves = [center + rng.normal(0.0, 2.0, size=center.shape) for _ in range(12)]
    res = compute_pca_modes(curves, max_modes=2, center=center)
    assert len(res["pca_modes"]) >= 1
    assert np.allclose(res["mean"], center, atol=1e-2)


def test_hierarchical_weighted_cov_and_posterior_parity() -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(size=(30, 5))
    w = rng.uniform(0.5, 2.0, size=30)
    mean, cov, n_eff = weighted_mean_covariance(X, w)
    wn = w / w.sum()
    ref_mean = (X * wn[:, None]).sum(axis=0)
    xc = X - ref_mean
    denom = max(1e-9, 1.0 - float(np.sum(wn * wn)))
    ref_cov = ((xc.T * wn) @ xc) / denom
    assert np.allclose(mean, ref_mean, atol=1e-12)
    assert np.allclose(cov, ref_cov, atol=1e-12)
    assert n_eff > 1.0

    X_nan = X.copy()
    X_nan[0, 1] = np.nan
    X_nan[3, 4] = np.nan
    m_nan, c_nan, _ = weighted_mean_covariance(X_nan, w)
    assert np.all(np.isfinite(m_nan))
    assert np.all(np.isfinite(c_nan))
    assert np.allclose(c_nan, c_nan.T, atol=1e-12)

    prior_cov = ref_cov + np.eye(5) * 0.5
    obs = np.array([[0.2, np.nan, -0.4, 0.7, np.nan], [0.1, 0.3, np.nan, 0.6, -0.2]])
    post = gaussian_posterior_with_missing(obs, prior_mean=ref_mean, prior_cov=prior_cov, noise_var=0.25)
    pm = np.asarray(post["mean"], dtype=np.float64)
    pc = np.asarray(post["cov"], dtype=np.float64)
    assert np.all(np.isfinite(pm))
    assert np.allclose(pc, pc.T, atol=1e-12)


def test_three_tier_funnel_fails_closed_without_provider() -> None:
    cand = SimpleNamespace(energy_total=0.1, topology_ok=True, render_path=Path("x.png"))
    res_closed = evaluate_three_tier_funnel({"永": [cand]}, batch_auditor_provider=None)
    assert res_closed["tier1_fast_count"] == 1
    assert len(res_closed["tier2_accepted"]) == 0
    assert "永" in res_closed["tier3_chars"]

    res_opt_in = evaluate_three_tier_funnel(
        {"永": [cand]},
        batch_auditor_provider=None,
        allow_unverified_fast_pass=True,
    )
    assert len(res_opt_in["tier2_accepted"]) == 1
    assert res_opt_in["tier3_chars"] == []


def test_yanshi_qa_geometry_ok_guard_and_error_manifest_update(tmp_path: Path) -> None:
    bad_quality = {
        "confidence": 0.92,
        "metrics": {
            "total_loss": 0.12,
            "soft_iou": 0.90,
            "width_rel_err": 0.08,
            "topology_ok": False,
            "topology_count_ok": False,
            "geometry_ok": False,
            "expected_strokes": 5,
            "actual_strokes": 2,
        },
    }
    ev = _evaluate_quality(
        bad_quality,
        max_loss=0.35,
        min_iou=0.72,
        min_confidence=0.65,
        max_width_err=0.30,
        script="cursive",
    )
    assert ev["flagged"] is True
    assert "topology_not_ok" in ev["flags"]

    bdir = tmp_path / "build"
    bdir.mkdir()
    (bdir / "manifest.json").write_text(json.dumps({"build_id": "b1", "qa_status": "passed"}), encoding="utf-8")
    updated = attach_yanshi_qa_to_manifest(bdir, {"status": "error", "passed": False, "error_count": 2})
    assert updated["qa_status"] == "error"
    assert "qa_updated_at" in updated


def test_constraints_guards_nonfinite_inputs(tmp_path: Path) -> None:
    assert normalize_nib_ar(0.0) == (1.0, True)
    assert normalize_nib_ar(-2.0) == (1.0, True)
    assert normalize_nib_ar(float("nan")) == (1.0, True)
    assert normalize_nib_ar(True) == (1.0, True)
    assert normalize_nib_ar(2.0) == (0.5, True)

    out = rasterize_weight_map([[float("nan"), 0, 100, 100], [100, 100, 200, 200]], tmp_path / "w.png", size=64)
    assert out.exists()


def test_chisel_banded_gaussian_smooth_matches_dense() -> None:
    arc = np.linspace(0.0, 500.0, 180)
    vals = 40.0 + 8.0 * np.sin(arc / 35.0) + 2.0 * np.cos(arc / 11.0)
    sigma = 24.0
    banded = _arc_gaussian_smooth_1d(arc, vals, sigma)

    s_norm = (arc - arc[0]) / (arc[-1] - arc[0])
    trend = vals[0] * (1.0 - s_norm) + vals[-1] * s_norm
    resid = vals - trend
    diff = arc[:, None] - arc[None, :]
    w = np.exp(-0.5 * (diff / sigma) ** 2)
    dense = trend + (w @ resid) / np.maximum(w.sum(axis=1), 1e-9)
    dense[0] = vals[0]
    dense[-1] = vals[-1]
    assert np.allclose(banded, dense, atol=1e-3)


def test_verdicts_respects_explicit_reject() -> None:
    verdict = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": "v_reject_test_001",
        "role": "fit_critic",
        "task": {"glyph_id": "m/w/永/0", "round": 1},
        "inputs": {"panel_sha256": "abc123", "evidence_paths": [], "model": "test", "prompt_version": "1.0"},
        "checklist": {},
        "verdict": "reject",
        "scores": {"overall": 78.0, "topology": 80.0, "outline": 78.0, "style": 76.0},
        "defects": [{"type": "broken_stroke", "severity": "major", "stroke_index": 1, "bbox_em": [0, 0, 100, 100], "description": "broken"}],
        "hard_veto": [],
        "needs_human": False,
        "confidence": 0.9,
        "rationale": "Explicitly rejected due to structural defect.",
    }
    decision = evaluate_fit_verdict(verdict, GatesConfig())
    assert decision.action == "reject"


def test_topology_guard_lut_and_otsu_from_gray() -> None:
    gray = np.full((64, 64), 245, dtype=np.uint8)
    gray[12:52, 12:52] = 20
    gray[24:40, 24:40] = 245  # 1 enclosed hole
    mask = _otsu_mask_from_gray(gray)
    topo = analyze_binary_topology(mask, min_component_px=10, min_hole_px=10)
    assert topo["beta0"] == 1
    assert topo["beta1"] == 1


def test_queue_append_only_enqueue_and_dedup(tmp_path: Path) -> None:
    q = HumanReviewQueue(tmp_path / "review_queue.jsonl")
    i1 = q.enqueue(glyph_id="g1", reason="r1", evidence_paths=["a.png"], agent_verdict_id=None)
    i2 = q.enqueue(glyph_id="g2", reason="r2", evidence_paths=["b.png"], agent_verdict_id=None)
    i1_dup = q.enqueue(glyph_id="g1", reason="r1", evidence_paths=["c.png"], agent_verdict_id=None)
    assert i1["item_id"] == i1_dup["item_id"]
    assert i1_dup["duplicate_count"] == 1
    items = q.list_items(status="pending")
    assert len(items) == 2
    assert {it["glyph_id"] for it in items} == {"g1", "g2"}
