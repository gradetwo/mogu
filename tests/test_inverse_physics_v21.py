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


def test_plate_adapter_preserves_callig_ir_v21_fields_and_validates():
    from mogu.ir.plate_adapter import split_plate_ir_to_glyph_irs
    from mogu.ir.validate import validate_ir
    from mogu.stats.physics_style import extract_physics_observation

    plate_doc = {
        "ir_version": "2.0",
        "kind": "plate_fit",
        "producer": {"system": "yanshi-fit", "version": "0.3.2", "run_id": "r_v21"},
        "source": {
            "plate_id": "p_v21",
            "image_path": "p_v21.png",
            "image_sha256": "abc123",
            "script": "kaishu",
            "provenance_grade": "authentic",
        },
        "material": {
            "fitted_material": {
                "brush_name": "maobi-langhao",
                "water_load": 0.42,
                "tip_ink": 0.90,
                "size_scale": 1.0,
            },
            "carrier_obs": {
                "carrier_kind": "authentic_ink",
                "degradation_score": 0.12,
                "tone_entropy": 2.4,
                "boundary_step_ratio": 0.28,
                "stone_noise_ratio": 0.03,
            },
            "bristle_physics": {
                "inferred_hair_kind": "langhao",
                "stiffness": {"value": 0.78, "std_err": 0.06, "confidence": 0.88},
                "tip_sharpness": {"value": 0.84, "std_err": 0.05, "confidence": 0.90},
            },
        },
        "glyphs": [
            {
                "glyph_id": "m1/w1/十/0",
                "char": "十",
                "script": "kaishu",
                "em_size": 1000,
                "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                "strokes": [
                    {
                        "stroke_index": 0,
                        "kind": "heng",
                        "centerline": {
                            "knots": [
                                {"x_em": 150.0, "y_em": 500.0, "width_left_em": 24.0, "width_right_em": 24.0, "speed_em_s": 420.0, "accel_em_s2": 80.0, "ink_deposition": 0.88, "water_content": 0.45, "feibai_ratio": 0.04},
                                {"x_em": 500.0, "y_em": 495.0, "width_left_em": 22.0, "width_right_em": 22.0, "speed_em_s": 680.0, "accel_em_s2": 10.0, "ink_deposition": 0.80, "water_content": 0.40, "feibai_ratio": 0.08},
                                {"x_em": 850.0, "y_em": 490.0, "width_left_em": 26.0, "width_right_em": 26.0, "speed_em_s": 310.0, "accel_em_s2": -120.0, "ink_deposition": 0.76, "water_content": 0.36, "feibai_ratio": 0.12},
                            ]
                        },
                        "tips": {
                            "entry": {"style": "chisel"},
                            "exit": {"style": "round"},
                            "entry_micro": {
                                "protrusion_em": 36.0,
                                "apex_lateral_offset": 0.25,
                                "apex_sharpness": 0.78,
                                "cut_angle_deg": 40.0,
                                "bevel_flatness": 0.62,
                                "left_shoulder_bulge": 0.14,
                                "right_shoulder_bulge": 0.06,
                            },
                            "exit_micro": {
                                "protrusion_em": 28.0,
                                "apex_lateral_offset": 0.0,
                                "apex_sharpness": 0.35,
                                "cut_angle_deg": 0.0,
                                "bevel_flatness": 0.12,
                                "left_shoulder_bulge": 0.10,
                                "right_shoulder_bulge": 0.10,
                            },
                        },
                        "corner_pivots": [
                            {
                                "s_norm": 0.5,
                                "turn_angle_deg": 88.0,
                                "pause_ms": 55.0,
                                "lift_delta_z": 0.18,
                                "press_peak": 0.85,
                                "outer_ridge_bulge": 0.24,
                                "inner_fillet_radius_em": 18.0,
                                "roll_delta_deg": 14.0,
                            }
                        ],
                        "reservoir": {
                            "tip_ink_start": 0.90,
                            "tip_ink_end": 0.72,
                            "belly_ink_start": 0.75,
                            "water_load_start": 0.44,
                            "dip_reset_before": True,
                            "cum_flux_norm": 0.32,
                        },
                    }
                ],
            }
        ],
    }

    glyphs = split_plate_ir_to_glyph_irs(plate_doc)
    assert len(glyphs) == 1
    g = glyphs[0]
    validate_ir(g)

    st = g["strokes"][0]
    assert st["tips"]["entry_micro"]["apex_sharpness"] == 0.78
    assert st["tips"]["exit_micro"]["protrusion_em"] == 28.0
    assert len(st["corner_pivots"]) == 1
    assert st["corner_pivots"][0]["outer_ridge_bulge"] == 0.24
    assert st["reservoir"]["dip_reset_before"] is True
    assert len(st["centerline"]["knots"]) == 3

    obs = extract_physics_observation(g, char="十")
    assert obs["carrier_obs"]["carrier_kind"] == "authentic_ink"
    assert obs["bristle_physics"]["stiffness"][0]["value"] == 0.78
    assert obs["reservoir"]["dip_resets"] == 1
    assert obs["tip_micro"]["apex_sharpness"] == [0.78, 0.35]
    assert len(obs["kinematics"]["ink_deposition"]) == 3


def test_build_micro_tip_cap_commands_cusp_and_oblique_bevel():
    from mogu.font.outlines import build_micro_tip_cap_commands

    # 1. Sharp exposed cusp (bevel_flatness <= 0.12)
    cusp_cmds = build_micro_tip_cap_commands(
        (500.0, 500.0),
        (1.0, 0.0),
        24.0,
        24.0,
        {
            "protrusion_em": 0.045,
            "apex_lateral_offset": 0.2,
            "apex_sharpness": 0.95,
            "shoulder_bulge_left": 0.12,
            "shoulder_bulge_right": 0.05,
            "bevel_flatness": 0.05,
            "cut_angle_deg": 0.0,
        },
    )
    assert len(cusp_cmds) == 2
    assert cusp_cmds[0][0] == "cubic" and cusp_cmds[1][0] == "cubic"
    apex = cusp_cmds[0][3]
    assert apex[0] > 540.0

    # 2. Oblique knife-edge bevel (bevel_flatness > 0.12) emits a straight 'line' facet
    bevel_cmds = build_micro_tip_cap_commands(
        (500.0, 500.0),
        (1.0, 0.0),
        24.0,
        24.0,
        {
            "protrusion_em": 0.035,
            "apex_lateral_offset": 0.0,
            "apex_sharpness": 0.85,
            "shoulder_bulge_left": 0.10,
            "shoulder_bulge_right": 0.10,
            "bevel_flatness": 0.65,
            "cut_angle_deg": 38.0,
        },
    )
    assert [c[0] for c in bevel_cmds] == ["cubic", "line", "cubic"]


def test_aggregate_continuous_bristle_priors_blocks_unobservable_rubbings():
    from mogu.stats.physics_style import aggregate_continuous_bristle_priors

    # 7 stone rubbings (confidence=0.02, bogus depletion_scale=0.10) + 3 authentic ink (depletion_scale=1.60)
    irs = []
    for _ in range(7):
        irs.append({
            "material": {
                "bristle_physics": {
                    "stiffness": {"value": 0.80, "post_std": 0.06, "confidence": 0.72},
                    "depletion_scale": {"value": 0.10, "post_std": 0.45, "confidence": 0.02},
                }
            }
        })
    for _ in range(3):
        irs.append({
            "material": {
                "bristle_physics": {
                    "stiffness": {"value": 0.78, "post_std": 0.05, "confidence": 0.90},
                    "depletion_scale": {"value": 1.60, "post_std": 0.08, "confidence": 0.90},
                }
            }
        })

    agg = aggregate_continuous_bristle_priors(irs)
    # Geometric stiffness benefits from all 10 samples (7 rubbings + 3 authentic)
    assert agg["stiffness"]["effective_samples"] > 7.0
    assert 0.75 < agg["stiffness"]["mean"] < 0.82
    # Material depletion_scale strictly ignores the 7 rubbings (conf <= 0.03) and converges to ~1.60
    assert abs(agg["depletion_scale"]["effective_samples"] - 2.7) < 0.05
    assert agg["depletion_scale"]["mean"] > 1.50
