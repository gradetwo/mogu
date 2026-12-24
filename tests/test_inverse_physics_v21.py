"""Regression tests for callig-ir/2.1 inverse physics consumption in mogu."""

from __future__ import annotations

import numpy as np

from mogu.font.outlines import stroke_ir_to_polygon
from mogu.stats.physics_style import (
    aggregate_physics_observations,
    extract_physics_observation,
)


def _base_stroke() -> dict:
    return {
        "stroke_index": 0,
        "kind": "heng",
        "entry_style": "round",
        "exit_style": "round",
        "corner_style": "none",
        "centerline_em": [[100.0, 200.0], [300.0, 200.0], [500.0, 200.0], [500.0, 500.0]],
        "width_left_em": [30.0, 30.0, 32.0, 28.0],
        "width_right_em": [30.0, 30.0, 32.0, 28.0],
        "widths_em": [60.0, 60.0, 64.0, 56.0],
    }


def test_outlines_tip_micro_contour_and_corner_pivots_differ_from_2_0_fallback():
    st_20 = _base_stroke()
    poly_20 = stroke_ir_to_polygon(st_20, max_chord_em=20.0)
    assert len(poly_20) >= 8

    # 7-parameter TipMicroContourIr (chisel bevel entry + sharp needle exit) + 6-param corner pivot
    st_21 = _base_stroke()
    st_21["tips"] = {
        "entry_micro": {
            "protrusion_em": 55.0,
            "apex_lateral_offset": 0.35,
            "apex_sharpness": 0.85,
            "cut_angle_deg": 40.0,
            "bevel_flatness": 0.72,
            "left_shoulder_bulge": 0.25,
            "right_shoulder_bulge": 0.05,
        },
        "exit_micro": {
            "protrusion_em": 68.0,
            "apex_lateral_offset": -0.20,
            "apex_sharpness": 0.90,
            "cut_angle_deg": 0.0,
            "bevel_flatness": 0.10,
            "left_shoulder_bulge": 0.10,
            "right_shoulder_bulge": 0.10,
        },
    }
    st_21["corner_pivots"] = [
        {
            "s_norm": 0.57,
            "lift_dz": 0.22,
            "press_dz": 0.16,
            "brush_azimuth_delta_deg": 82.0,
            "dwell_s": 0.05,
            "lift_dip_delta_z": 0.22,
            "outer_ridge_offset_em": [42.0, -35.0],
            "inner_fillet_radius_em": 18.0,
            "pivot_dwell_ms": 50.0,
            "azimuth_turn_deg": 82.0,
            "width_bulge_ratio": 1.38,
        }
    ]
    poly_21 = stroke_ir_to_polygon(st_21, max_chord_em=20.0)
    assert len(poly_21) >= 8
    arr_20 = np.asarray(poly_20, dtype=np.float64)
    arr_21 = np.asarray(poly_21, dtype=np.float64)
    # Exit needle protrusion should extend further downward (+y) than 2.0 round cap
    assert arr_21[:, 1].max() > arr_20[:, 1].max() + 15.0
    # Entry chisel protrusion should extend further left (-x) than 2.0 round cap
    assert arr_21[:, 0].min() < arr_20[:, 0].min() - 10.0


def _make_ir_doc(
    *,
    carrier_kind: str,
    gamma_rub: float,
    water_cap: float,
    water_se: float,
    water_conf: float,
    stiffness: float,
    dip_reset: bool = False,
) -> dict:
    return {
        "material": {
            "fitted_material": {
                "brush_name": "maobi-yanghao",
                "water_load": 0.65,
                "dry_edge_crispness": 0.25,
                "tip_ink": 0.90,
                "belly_ink": 0.72,
                "size_scale": 1.0,
            },
            "carrier_obs": {
                "carrier_kind": carrier_kind,
                "degradation_score": gamma_rub,
                "tone_entropy": 0.85 if gamma_rub < 0.35 else 0.18,
                "boundary_step_ratio": 0.15 if gamma_rub < 0.35 else 0.88,
                "stone_noise_ratio": 0.02 if gamma_rub < 0.35 else 0.45,
            },
            "bristle_physics": {
                "stiffness": {"value": stiffness, "std_err": 0.08, "confidence": 0.82},
                "rebound_speed": {"value": 0.45, "std_err": 0.10, "confidence": 0.75},
                "split_threshold": {"value": 0.34, "std_err": water_se, "confidence": water_conf},
                "water_capacity_mul": {"value": water_cap, "std_err": water_se, "confidence": water_conf},
                "tip_sharpness": {"value": 0.52, "std_err": 0.09, "confidence": 0.80},
                "depletion_scale": {"value": 0.26, "std_err": water_se, "confidence": water_conf},
                "inferred_hair_kind": "yang_hao",
            },
        },
        "glyphs": [
            {
                "strokes": [
                    {
                        "entry_style": "cang_feng",
                        "exit_style": "hui_feng",
                        "corner_style": "round",
                        "opacity": 0.88,
                        "water": 0.62,
                        "dry_brush": 0.10,
                        "reservoir": {
                            "dip_segment_id": 0,
                            "dip_reset_before": dip_reset,
                            "tip_ink_start": 0.90,
                            "tip_ink_end": 0.82,
                            "belly_ink_start": 0.72,
                            "belly_ink_end": 0.70,
                            "water_load_start": 0.65,
                            "water_load_end": 0.60,
                            "cum_flux_norm": 0.85,
                        },
                        "tips": {
                            "entry_micro": {
                                "protrusion_em": 24.0,
                                "apex_sharpness": 0.32,
                                "cut_angle_deg": 12.0,
                                "bevel_flatness": 0.18,
                            },
                        },
                        "centerline": {
                            "knots": [
                                {
                                    "pressure": 0.6,
                                    "speed_em_s": 420.0,
                                    "dwell_ms": 22.0,
                                    "roll_deg": 5.0,
                                    "z": 0.35,
                                    "width_left_em": 28.0,
                                    "width_right_em": 26.0,
                                    "accel_em_s2": -320.0,
                                    "ink_deposition": 0.88,
                                    "water_content": 0.64,
                                    "feibai_ratio": 0.05,
                                }
                            ]
                        },
                    }
                ],
                "quality": {"metrics": {"soft_iou": 0.88, "topology_ok": True}},
            }
        ],
    }


def test_precision_weighted_aggregation_prevents_rubbing_dilution():
    # 1 authentic-ink plate (water_capacity_mul = 1.48) + 3 degraded stone rubbings (water_capacity_mul = 0.72)
    auth_obs = extract_physics_observation(
        _make_ir_doc(
            carrier_kind="authentic_ink",
            gamma_rub=0.08,
            water_cap=1.48,
            water_se=0.09,
            water_conf=0.88,
            stiffness=0.38,
            dip_reset=True,
        ),
        char="永",
        record_id="auth_1",
    )
    rub_obs_list = [
        extract_physics_observation(
            _make_ir_doc(
                carrier_kind="stone_rubbing",
                gamma_rub=0.86,
                water_cap=0.72,
                water_se=0.32,
                water_conf=0.18,
                stiffness=0.40,
            ),
            char="永",
            record_id=f"rub_{i}",
        )
        for i in range(3)
    ]

    agg = aggregate_physics_observations([auth_obs, *rub_obs_list], master_id="dongpo", script="xingshu")
    bp = agg["bristle_physics"]
    # Inverse-variance + rubbing attenuation keeps water_capacity_mul anchored to authentic ink (> 1.35)
    assert bp["water_capacity_mul"]["value"] > 1.35, f"rubbing diluted authentic ink: {bp['water_capacity_mul']}"
    # Geometry-driven stiffness blends cleanly near 0.39
    assert 0.36 <= bp["stiffness"]["value"] <= 0.42
    assert agg["carrier_summary"]["distribution"]["authentic_ink"]["count"] == 1
    assert agg["carrier_summary"]["distribution"]["stone_rubbing"]["count"] == 3
    assert agg["reservoir"]["total_dip_resets"] == 1
    assert "accel_em_s2" in agg["kinematics"]
    assert "ink_deposition" in agg["kinematics"]
    assert "tip_micro" in agg
