"""Tests for Phase-1/2 statistical and vision enhancements:
- hierarchical variance components / adaptive shrinkage / Gaussian missing-dim posterior;
- Dirichlet posterior, BTL energy-weight fitting, conformal quantiles;
- 44-D explicit advanced features (macro/layout/negative-space/kinematics/hierarchy/tip/aerial);
- deterministic topology guard and blind-rank Swap-Test;
- leave-component-out coverage validation helpers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from mogu.compose.candidates import collect_and_deduplicate_candidates
from mogu.stats.advanced import (
    ADVANCED_FEATURE_KEYS,
    aggregate_advanced_features,
    extract_glyph_advanced_features,
    flatten_advanced_features,
    observation_policy_for_ir,
)
from mogu.stats.hierarchical import (
    conformal_quantile,
    dirichlet_multinomial_posterior,
    estimate_variance_components,
    fit_bradley_terry_weights,
    gaussian_posterior_with_missing,
    shrink_covariance,
    stratified_conformal_thresholds,
)
from mogu.stats.validation import coverage_confidence_tier, leave_component_out_folds
from mogu.vision.provider import VLMProvider, VLMResponse
from mogu.vision.roles.blind_rank import run_blind_rank
from mogu.vision.topology_guard import (
    analyze_binary_topology,
    analyze_ir_stroke_topology,
    evaluate_topology_guard,
)
from mogu.vision.verdicts import evaluate_fit_verdict
from mogu.config import GatesConfig

from .conftest import make_glyph_png, make_sample_ir


def test_variance_components_and_adaptive_tau() -> None:
    # Strong between-work structure -> high ICC -> low tau_star.
    g = [[10.0, 10.2, 9.8], [20.0, 19.8, 20.2], [30.0, 30.1, 29.9]]
    vc = estimate_variance_components(g)
    assert vc["icc"] > 0.8 and 2.0 <= vc["tau_star"] < 10.0
    # High within-group noise -> low ICC -> high tau_star (shrink more toward prior).
    noisy = [[10.0, 30.0, 20.0], [11.0, 29.0, 21.0], [12.0, 28.0, 22.0]]
    vc2 = estimate_variance_components(noisy)
    assert vc2["icc"] < vc["icc"] and vc2["tau_star"] > vc["tau_star"]
    fallback = estimate_variance_components([[1.0], [2.0]])
    assert fallback["fallback"] == 1.0


def test_gaussian_posterior_propagates_correlation_and_handles_missing_dims() -> None:
    prior_mean = np.array([0.0, 0.0])
    prior_cov = np.array([[1.0, 0.6], [0.6, 1.0]])
    # Observe only dimension 0; correlate dimension 1 must shift upward and shrink variance.
    Y = np.array([[2.0, np.nan], [2.2, np.nan]])
    post = gaussian_posterior_with_missing(Y, prior_mean=prior_mean, prior_cov=prior_cov, noise_var=0.2)
    assert post["mean"][0] > 1.0
    assert post["mean"][1] > 0.4
    assert post["cov"][1, 1] < 1.0
    assert 1 in post["missing_dims"] and 0 in post["observed_dims"]
    assert post["sd"][1] > post["sd"][0]


def test_dirichlet_btl_and_conformal() -> None:
    d = dirichlet_multinomial_posterior({"a": 8, "b": 2}, {"a": 0.5, "b": 0.5}, alpha=8.0)
    assert abs(sum(d["mean"].values()) - 1.0) < 1e-3
    assert d["mean"]["a"] > d["mean"]["b"]
    assert d["variance"]["a"] > 0.0

    # Synthetic pairwise preferences from weights [0.7, 0.2, 0.1]: candidate A better when w·(eB-eA)>0.
    rng = np.random.default_rng(7)
    true_w = np.array([0.7, 0.2, 0.1])
    diffs, labels = [], []
    for _ in range(500):
        e_a, e_b = rng.uniform(0, 1, 3), rng.uniform(0, 1, 3)
        margin = float(true_w @ (e_b - e_a))
        label = 1 if rng.uniform() < 1.0 / (1.0 + np.exp(-3.0 * margin)) else 0
        diffs.append(e_a - e_b)
        labels.append(label)
    fit = fit_bradley_terry_weights(np.asarray(diffs), labels, reg_lambda=1.0)
    assert fit["converged"]
    order = np.argsort(fit["weights"])[::-1]
    assert list(order) == [0, 1, 2]

    assert conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5] * 10, alpha=0.1) >= 0.4
    tiers = stratified_conformal_thresholds({"high": [0.1] * 10, "low": [0.4] * 2}, alpha=0.1, min_calibration=5)
    assert tiers["tiers"]["high"]["source"] == "tier_specific"
    assert tiers["tiers"]["low"]["source"] == "pooled_fallback"


def test_advanced_eight_dim_features_and_observation_policy() -> None:
    ir = make_sample_ir()
    f1 = extract_glyph_advanced_features(ir)
    f2 = extract_glyph_advanced_features(ir)
    import math
    for k in ADVANCED_FEATURE_KEYS:
        a, b = f1["scalars"][k], f2["scalars"][k]
        assert (math.isnan(a) and math.isnan(b)) or a == b, k
    vec = flatten_advanced_features(f1)
    assert vec.shape == (len(ADVANCED_FEATURE_KEYS),) and len(vec) == 44
    for prefix in ("macro_support_", "kin_curv_legendre_", "kin_logw_legendre_", "tip_", "aerial_", "ns_"):
        assert any(k.startswith(prefix) for k in f1["scalars"])
    # Rubbings get width/tip/kinematics down-weighted relative to authentic ink.
    assert observation_policy_for_ir({})["label"] == "unknown_carrier"
    assert observation_policy_for_ir({"provenance": {"provenance_grade": "authentic", "carrier": "ink_on_paper"}})["width_scale"] == 1.0
    rubbing = {"provenance": {"provenance_grade": "authentic", "carrier": "stele_rubbing"}}
    pol = observation_policy_for_ir(rubbing)
    assert pol["label"] == "rubbing" and pol["width_scale"] > 1.0
    agg = aggregate_advanced_features([f1, f1], [1.0, 1.0], observation_scales=[(1.0, 1.0), (1.15, 1.8)])
    assert agg["n"] == 2 and "macro_support_0" in agg["scalars"]
    assert len(agg["scalars"]) >= 30 and set(agg["scalars"]).issubset(set(ADVANCED_FEATURE_KEYS))
    cov = shrink_covariance(np.stack([vec, vec + 0.01], axis=0))
    assert np.all(np.linalg.eigvalsh(cov["cov"]) > 0)


def test_topology_guard_betti_and_matching_masks_not_severe(tmp_path: Path) -> None:
    ring = np.zeros((64, 64), dtype=bool)
    ring[12:52, 12:52] = True
    ring[20:44, 20:44] = False
    topo = analyze_binary_topology(ring, min_component_px=4, min_hole_px=4)
    assert topo["beta0"] == 1 and topo["beta1"] == 1 and topo["euler"] == 0

    ir = make_sample_ir()
    ir_topo = analyze_ir_stroke_topology(ir)
    assert ir_topo["stroke_count"] == len(ir["strokes"])

    # Matching target/render topology should not trigger a severe guard.
    target = tmp_path / "target.png"
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([25, 50, 105, 150], outline=(15, 15, 15), width=14)
    d.rectangle([150, 50, 230, 150], outline=(15, 15, 15), width=14)
    im.save(target)
    report = evaluate_topology_guard(ir, render_path=target, target_path=target)
    assert report["severe"] is False
    assert report["render"]["beta1"] == 2


def test_topology_guard_severe_blocks_vlm_pass(tmp_path: Path) -> None:
    target = tmp_path / "target.png"
    im = Image.new("RGB", (256, 256), (255, 255, 255))
    d = ImageDraw.Draw(im)
    d.rectangle([25, 50, 105, 150], outline=(15, 15, 15), width=14)
    d.rectangle([150, 50, 230, 150], outline=(15, 15, 15), width=14)
    im.save(target)
    render = tmp_path / "render.png"
    im2 = Image.new("RGB", (256, 256), (255, 255, 255))
    ImageDraw.Draw(im2).rectangle([40, 70, 200, 140], fill=(15, 15, 15))
    im2.save(render)
    report = evaluate_topology_guard(make_sample_ir(), render_path=render, target_path=target)
    assert report["severe"] is True
    assert "holes_collapsed" in report["severe_codes"]

    verdict = {
        "schema_version": "agent-verdict/1.0", "verdict_id": "va_guard_001", "role": "fit_critic",
        "task": {"glyph_id": "x", "round": 1},
        "inputs": {"panel_sha256": "a", "prompt_version": "p", "model": "m"},
        "checklist": {"missing_stroke": False}, "hard_veto": [], "verdict": "pass",
        "scores": {"overall": 95.0, "structure": 95.0, "brushwork": 95.0, "style": 95.0, "legibility": 95.0},
        "defects": [], "topology_actions": [], "needs_human": False, "confidence": 0.95, "rationale": "ok",
    }
    decision = evaluate_fit_verdict(verdict, GatesConfig(), max_hotspot_residual=0.0, topology_report=report)
    assert decision.action == "human_queue"
    assert "topology_guard_severe" in decision.reason


def test_blind_rank_swap_test_detects_position_bias(tmp_path: Path) -> None:
    cands_dir = tmp_path / "cands"
    ir = make_sample_ir()
    for cid, shift in [("cand_1", 0), ("cand_2", 18)]:
        d = cands_dir / cid
        d.mkdir(parents=True)
        (d / "ir.json").write_text(json.dumps(ir), encoding="utf-8")
        make_glyph_png(d / "render.png", shift_x=shift)
    kept, _ = collect_and_deduplicate_candidates(cands_dir)
    ref = tmp_path / "ref.png"
    make_glyph_png(ref, shift_x=0)

    calls = {"n": 0}

    class PositionBiasedProvider(VLMProvider):
        def __init__(self) -> None:
            super().__init__(model="mock")

        def _invoke(self, *args, **kwargs):
            return "{}"

        def complete_json(self, *, role, prompt, prompt_version, image_paths, extra_context=None, temperature=0.0, seed=None):
            calls["n"] += 1
            # Always picks label shown first/left in the prompt ordering (A on pass 1, C on swapped sheet).
            payload = {
                "schema_version": "agent-verdict/1.0", "verdict_id": f"vb_swap_{calls['n']:03d}", "role": "blind_rank",
                "task": {"glyph_id": "x", "round": 1},
                "inputs": {"panel_sha256": "a", "prompt_version": "p", "model": "mock"},
                "checklist": {}, "hard_veto": [], "verdict": "pass",
                "scores": {"overall": 90.0, "structure": 90.0, "brushwork": 90.0, "style": 90.0},
                "defects": [], "topology_actions": [], "needs_human": False,
                "confidence": 0.9, "rationale": "ok",
                "winner": "A" if calls["n"] == 1 else "B",
            }
            return VLMResponse(parsed_json=payload, raw_text=json.dumps(payload), model="mock", provider="mock", cache_hit=False, elapsed_ms=1, cache_key=f"k{calls['n']}", input_image_sha256=["a"])

    verdict, winner, _ = run_blind_rank(
        PositionBiasedProvider(), char="永", script="kai", master_id="m",
        candidates=kept, reference_paths=[ref], out_dir=tmp_path / "br",
        swap_test=True, seed=11,
    )
    assert calls["n"] == 2
    assert verdict["swap_consistent"] is False
    assert winner is None


def test_leave_component_out_folds_have_zero_overlap_and_coverage_tiers() -> None:
    comps = {"永": ["丶", "水"], "明": ["日", "月"], "和": ["禾", "口"], "好": ["女", "子"], "妈": ["女", "马"]}
    folds = leave_component_out_folds(comps, n_folds=3)
    assert len(folds) >= 2
    for fold in folds:
        train_comps = {c for ch in fold["train_chars"] for c in comps[ch]}
        assert not (set(fold["held_out_components"]) & train_comps)
        assert fold["component_overlap"] == 0
        # Every test glyph contains >=1 held-out component; train glyphs contain none.
        for ch in fold["test_chars"]:
            assert any(c in set(fold["held_out_components"]) for c in comps[ch])
        for ch in fold["train_chars"]:
            assert not any(c in set(fold["held_out_components"]) for c in comps[ch])

    high = coverage_confidence_tier(missing_component_slots=0, missing_stroke_kinds=0, total_slots=2)
    medium = coverage_confidence_tier(missing_component_slots=1, missing_stroke_kinds=0, total_slots=2, component_count=2)
    low = coverage_confidence_tier(missing_component_slots=2, missing_stroke_kinds=2, total_slots=2, feature_missing_ratio=0.8, component_count=4)
    assert high["tier"] == "high" and medium["tier"] == "medium" and low["tier"] == "low"
    assert high["confidence"] > medium["confidence"] > low["confidence"]