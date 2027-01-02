from __future__ import annotations

import sqlite3

import pytest

from mogu.corpus.bridge import _stroke_ir
from mogu.corpus.stage2 import _apply_axis_rotation, _reverse_stroke
from mogu.font.builder import inject_physics_prior_tips
from mogu.font.outlines import stroke_ir_to_polygon
from mogu.stats.physics_style import aggregate_physics_observations, extract_physics_observation
from mogu.store.analytics import _table_signature


def _base_stroke() -> dict:
    return {
        "stroke_class": "heng",
        "entry_pt": [100.0, 300.0],
        "body_samples": [[300.0, 300.0], [500.0, 300.0]],
        "exit_pt": [700.0, 300.0],
        "centerline_simplified": [[100.0, 300.0], [400.0, 300.0], [700.0, 300.0]],
        "centerline_fine": [[100.0, 300.0], [250.0, 300.0], [400.0, 300.0], [550.0, 300.0], [700.0, 300.0]],
        "centerline_bezier": [{"p0": [100.0, 300.0], "c1": [250.0, 100.0], "c2": [550.0, 100.0], "p1": [700.0, 300.0]}],
        "centerline_fit": {"n_cubic": 1},
        "width_left_samples_em": [20.0] * 5,
        "width_right_samples_em": [20.0] * 5,
        "pressure_envelope": [1.0] * 12,
        "r_left_mean": 20.0,
        "r_right_mean": 20.0,
    }


def test_bridge_fine_centerline_is_not_shadowed_by_legacy_bezier():
    st = _base_stroke()
    ir = _stroke_ir(st, 0)
    assert ir is not None
    assert len(ir["centerline_em"]) == 5
    assert "centerline_bezier" not in ir
    assert "curve_fit" not in ir
    poly = stroke_ir_to_polygon(ir)
    shifted = dict(ir)
    shifted["centerline_em"] = [[p[0] + 60.0, p[1] + 40.0] for p in ir["centerline_em"]]
    assert stroke_ir_to_polygon(shifted) != poly

    legacy = dict(st)
    legacy.pop("centerline_fine")
    ir_legacy = _stroke_ir(legacy, 0)
    assert ir_legacy is not None
    assert "centerline_bezier" in ir_legacy
    # legacy path keeps curve-fit metadata for the simplified centerline it emits.
    assert "curve_fit" in ir_legacy


def test_stage2_reverse_and_rotate_keep_2_1_micro_fields_consistent():
    st = _base_stroke()
    st.update({
        "entry_style": "lufeng",
        "exit_style": "huifeng",
        "tips": {
            "entry_micro": {"protrusion_em": 42.0, "apex_sharpness": 0.8},
            "exit_micro": {"protrusion_em": 8.0, "apex_sharpness": 0.2},
        },
        "corner_pivots": [{"s_norm": 0.2, "outer_ridge_offset_em": [10.0, 0.0]}],
    })
    rev = _reverse_stroke(st)
    assert rev["entry_style"] == "cangfeng" and rev["exit_style"] == "chufeng"
    assert rev["tips"]["entry_micro"]["protrusion_em"] == 8.0
    assert rev["tips"]["exit_micro"]["protrusion_em"] == 42.0
    assert rev["corner_pivots"][0]["s_norm"] == pytest.approx(0.8)
    assert rev["corner_pivots"][0]["outer_ridge_offset_em"] == [10.0, 0.0]

    rot = _apply_axis_rotation(st, 90.0)
    ridge = rot["corner_pivots"][0]["outer_ridge_offset_em"]
    assert ridge[0] == pytest.approx(0.0, abs=1e-3)
    assert ridge[1] == pytest.approx(10.0, abs=1e-3)


def test_physics_observation_aggregates_all_seven_tip_params_and_v21_bristle_fields():
    micro = {
        "protrusion_em": 31.0,
        "apex_lateral_offset": 0.2,
        "apex_sharpness": 0.7,
        "cut_angle_deg": 18.0,
        "bevel_flatness": 0.3,
        "left_shoulder_bulge": 0.12,
        "right_shoulder_bulge": 0.06,
    }
    ir = {
        "carrier_obs": {
            "carrier_kind": "authentic_ink",
            "degradation_score": 0.1,
            "tone_entropy": 1.2,
            "boundary_step_ratio": 0.1,
            "stone_noise_ratio": 0.02,
        },
        "material": {
            "bristle_physics": {
                "inferred_hair_kind": "wolf",
                "belly_radius_em": {"value": 18.0, "std_err": 0.4, "confidence": 0.8},
                "stiffness": {"value": 0.8, "std_err": 0.05, "confidence": 0.9},
                "rebound_speed": {"value": 0.6, "std_err": 0.05, "confidence": 0.9},
                "split_threshold": {"value": 0.65, "std_err": 0.05, "confidence": 0.9},
                "water_capacity_mul": {"value": 1.1, "std_err": 0.06, "confidence": 0.9},
                "tip_sharpness": {"value": 0.85, "std_err": 0.04, "confidence": 0.9},
                "depletion_scale": {"value": 0.9, "std_err": 0.05, "confidence": 0.9},
                "paper_diffusivity_em2_s": {"value": 0.4, "std_err": 0.05, "confidence": 0.8},
            }
        },
        "glyphs": [{
            "char": "永",
            "material": {},
            "strokes": [{"entry_style": "lufeng", "exit_style": "chufeng", "tips": {
                "entry_micro": micro, "exit_micro": dict(micro, protrusion_em=29.0),
            }}],
        }],
    }
    obs = extract_physics_observation(ir, char="永", record_id="r1")
    assert set(obs["tip_micro"]) >= set(micro)
    assert all(len(v) == 2 for v in obs["tip_micro"].values())
    assert obs["carrier_obs"]["carrier_kind"] == "authentic_ink"
    agg = aggregate_physics_observations([obs], master_id="m1", script="kai")
    assert set(agg["tip_micro"]) == set(micro)
    assert {"belly_radius_em", "paper_diffusivity_em2_s"} <= set(agg["bristle_physics"])


def test_inject_physics_prior_tips_handles_aliases_and_malformed_prior():
    ir = _base_stroke()
    ir["strokes"] = [_base_stroke()]
    prior = {
        "tip_micro": {
            "protrusion_em": {"median": 25.0},
            "apex_sharpness": {"median": 0.6},
            "left_shoulder_bulge": {"median": 0.12},
            "right_shoulder_bulge": {"median": 0.04},
        },
        "styles": {"entry": {"lufeng": {"ratio": 0.7}, "cangfeng": {"ratio": 0.3}},
                   "exit": {"chufeng": {"ratio": 0.2}, "huifeng": {"ratio": 0.8}}},
    }
    out = inject_physics_prior_tips([ir], prior)
    tip = out[0]["strokes"][0]["tips"]["entry_micro"]
    assert tip["protrusion_em"] == 25.0
    assert tip["shoulder_bulge_left"] == 0.12
    assert tip["shoulder_bulge_right"] == 0.04
    assert out[0]["strokes"][0]["entry_style"] == "lufeng"
    assert out[0]["strokes"][0]["exit_style"] == "huifeng"

    # Malformed shapes must degrade to no-op, not crash the whole font build.
    assert inject_physics_prior_tips([ir], {"tip_micro": []}) == inject_physics_prior_tips([ir], {})
    assert inject_physics_prior_tips([ir], ["bad"]) == [ir]


def test_lake_signature_tracks_in_place_created_at_updates_for_corpus_characters(tmp_path):
    db = tmp_path / "t.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE corpus_characters (record_id TEXT, created_at TEXT)")
    con.executemany(
        "INSERT INTO corpus_characters (record_id, created_at) VALUES (?, ?)",
        [(f"r{i}", "2026-12-24T00:00:00+00:00") for i in range(2100)],
    )
    con.commit()
    sig1 = _table_signature(db, "corpus_characters")
    con.execute("UPDATE corpus_characters SET created_at=? WHERE record_id='r0'", ("2026-12-24T01:00:00+00:00",))
    con.commit()
    sig2 = _table_signature(db, "corpus_characters")
    con.close()
    assert sig1["rows"] == sig2["rows"] == 2100
    assert sig1["max_rowid"] == sig2["max_rowid"]
    assert sig1["created_at"] != sig2["created_at"]


def test_normal_radii_crossing_cap_limits_ray_runaway_at_junction():
    import cv2
    import numpy as np
    from mogu.corpus.stage01 import _normal_radii_px

    canvas = np.zeros((128, 128), dtype=np.uint8)
    canvas[40:84, 12:116] = 1   # wide horizontal stroke
    canvas[8:120, 60:64] = 1    # thin vertical stroke crossing at (62, 62)
    dist = cv2.distanceTransform(canvas, cv2.DIST_L2, 5)
    pts = [(62.0, 30.0)]  # inside the thin vertical stroke, away from the junction centre
    l_cap, r_cap = _normal_radii_px(canvas, pts, dist=dist)
    l_old, r_old = _normal_radii_px(canvas, pts)
    cap = min(26.0, max(0.5, 1.5 * float(dist[30, 62])))
    assert max(l_cap[0], r_cap[0]) <= cap + 0.51
    assert max(l_old[0], r_old[0]) > cap + 1.0  # old ray escaped along the crossing stroke
