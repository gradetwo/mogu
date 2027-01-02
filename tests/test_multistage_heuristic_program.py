from __future__ import annotations

from mogu.compose.style_program import (
    compile_multistage_style_program,
    extract_clean_radical_bank,
    graft_radical_prototype,
    merge_stage3_master_assets,
    apply_master_calligraphy_calibration,
    candidate_has_blocking_guard_hit,
    check_glyph_structural_completeness,
    evaluate_counter_preservation_penalty,
    normalize_glyph_optical_box,
)


def _sample_stage3_asset(glyph_count: int, ink: float, rad_strokes: int = 3) -> dict:
    return {
        "calligrapher": "赵佶",
        "script_category": "kai",
        "glyph_count": glyph_count,
        "work_count": 10,
        "support_chars": glyph_count,
        "confidence": 0.9,
        "macro_metrics": {
            "aspect_mean": 0.96,
            "kangjian_mean": -7.1,
            "thick_thin_mean": 2.2,
            "ink_density_mean": ink,
            "arch_mean": 0.018,
        },
        "morphology_macro": {
            "pointed_tip_ratio": {"mean": 0.44},
            "square_turn_ratio": {"mean": 0.73},
        },
        "stroke_atoms": {
            "heng": {
                "sample_count": 500,
                "angle_mean_deg": -6.8,
                "arc_chord_ratio_mean": 1.18,
                "chord_len_mean": 330.0,
                "radius_mean_px": 2.15,
                "pressure_envelope_mean": [0.72, 0.95, 1.0, 0.98, 0.99, 1.01, 1.0, 0.99, 1.0, 1.02, 1.04, 1.05],
            }
        },
        "radical_bank": [
            {
                "component": "氵",
                "weight": 12.0,
                "count": 14,
                "confidence": 0.89,
                "source_glyph_id": "g_water",
                "strokes": [
                    {"kind": "dian", "centerline_em": [[100.0, 100.0], [160.0, 180.0]]}
                    for _ in range(rad_strokes)
                ],
            }
        ],
    }


def test_merge_stage3_master_assets_and_multistage_program():
    a1 = _sample_stage3_asset(383, 0.126, rad_strokes=2)  # corrupted 2-stroke water radical
    a2 = _sample_stage3_asset(245, 0.134, rad_strokes=3)  # clean 3-stroke water radical
    merged = merge_stage3_master_assets([a1, a2])
    assert merged["glyph_count"] == 628
    assert 0.126 < merged["macro_metrics"]["ink_density_mean"] < 0.134

    clean_rb = extract_clean_radical_bank(merged)
    assert "氵" in clean_rb
    assert len(clean_rb["氵"]["strokes"]) == 3

    sp_out, prog = compile_multistage_style_program(
        {"style_tokens": {"by_stroke_kind": {}}},
        merged,
        master_id="zhaoji_merged",
        script="kai",
        contrast_boost=1.4,
    )
    priors = prog["multistage_priors"]
    assert priors["glyph_count"] == 628
    assert 0.145 <= priors["recommended_builder_ink_target"] <= 0.170
    assert "氵" in priors["clean_radicals"]
    leg = sp_out["style_tokens"]["advanced"]["by_stroke_kind"]["heng"]["log_width_legendre"]
    assert len(leg) == 5


def test_graft_radical_prototype_maps_bbox_and_preserves_other_strokes():
    scaffold_ir = {
        "char": "江",
        "script": "running",
        "strokes": [
            {"kind": "dian", "centerline": [[100.0, 200.0], [150.0, 250.0]], "widths": [20.0, 20.0]},
            {"kind": "dian", "centerline": [[90.0, 400.0], [140.0, 450.0]], "widths": [20.0, 20.0]},
            {"kind": "ti", "centerline": [[95.0, 750.0], [170.0, 620.0]], "widths": [20.0, 20.0]},
            {"kind": "heng", "centerline": [[380.0, 280.0], [820.0, 270.0]], "widths": [24.0, 24.0]},
            {"kind": "shu", "centerline": [[600.0, 280.0], [600.0, 760.0]], "widths": [24.0, 24.0]},
            {"kind": "heng", "centerline": [[340.0, 760.0], [880.0, 750.0]], "widths": [24.0, 24.0]},
        ],
    }
    proto = {
        "component": "氵",
        "source_glyph_id": "sushi_water_01",
        "strokes": [
            {"kind": "na", "centerline_em": [[20.0, 100.0], [120.0, 220.0]]},
            {"kind": "na", "centerline_em": [[10.0, 400.0], [110.0, 500.0]]},
            {"kind": "pie", "centerline_em": [[15.0, 800.0], [130.0, 600.0]]},
        ],
    }
    grafted = graft_radical_prototype(scaffold_ir, proto, target_stroke_indices=[0, 1, 2])
    assert grafted is not None
    assert len(grafted["strokes"]) == 6
    assert grafted["provenance"]["radical_grafted"] == "氵"
    # Grafted radical strokes stay inside original left slot x=[90..170], y=[200..750]
    g_xs = [pt[0] for st in grafted["strokes"][:3] for pt in st["centerline"]]
    g_ys = [pt[1] for st in grafted["strokes"][:3] for pt in st["centerline"]]
    assert min(g_xs) >= 89.9 and max(g_xs) <= 170.1
    assert min(g_ys) >= 199.9 and max(g_ys) <= 750.1


def test_normalize_glyph_optical_box_scales_small_authentic_glyph():
    small_ir = {
        "char": "永",
        "script": "kai",
        "strokes": [
            {"kind": "shu", "centerline": [[350.0, 250.0], [350.0, 750.0]], "widths": [18.0, 18.0]},
            {"kind": "heng", "centerline": [[250.0, 450.0], [650.0, 450.0]], "widths": [18.0, 18.0]},
        ],
    }
    norm = normalize_glyph_optical_box(small_ir, target_span=800.0)
    xs = [pt[0] for st in norm["strokes"] for pt in st["centerline"]]
    ys = [pt[1] for st in norm["strokes"] for pt in st["centerline"]]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    assert span >= 700.0
    assert norm["provenance"]["optical_box_scale"] > 1.2


def test_graft_radical_emits_skeleton_prior_fields_for_compose():
    scaffold = {
        "char": "寒",
        "script": "kai",
        "strokes": [
            {"kind": "dian", "centerline_mean_em": [[480.0, 90.0], [510.0, 140.0]], "width_mean_em": 20.0},
            {"kind": "dian", "centerline_mean_em": [[180.0, 160.0], [160.0, 240.0]], "width_mean_em": 20.0},
            {"kind": "heng", "centerline_mean_em": [[180.0, 175.0], [820.0, 165.0]], "width_mean_em": 20.0},
            {"kind": "heng", "centerline_mean_em": [[300.0, 360.0], [700.0, 350.0]], "width_mean_em": 20.0},
            {"kind": "heng", "centerline_mean_em": [[240.0, 560.0], [760.0, 550.0]], "width_mean_em": 20.0},
        ],
    }
    proto = {
        "component": "宀",
        "source_glyph_id": "auth_1",
        "strokes": [
            {"kind": "dian", "centerline": [[500.0, 100.0], [520.0, 150.0]], "widths": [16.0, 22.0]},
            {"kind": "dian", "centerline": [[200.0, 180.0], [180.0, 250.0]], "widths": [16.0, 20.0]},
            {"kind": "heng", "centerline": [[200.0, 190.0], [800.0, 170.0]], "widths": [18.0, 20.0]},
        ],
    }
    grafted = graft_radical_prototype(scaffold, proto, target_stroke_indices=[0, 1, 2])
    assert grafted is not None
    assert len(grafted["strokes"]) == 5
    for st in grafted["strokes"][:3]:
        assert "centerline_mean_em" in st and len(st["centerline_mean_em"]) >= 2
        assert "width_mean_em" in st and st["width_mean_em"] > 0


def test_check_glyph_structural_completeness_catches_missing_top_radical():
    ref = {
        "char": "寒",
        "strokes": [
            {"kind": "dian", "centerline_em": [[480.0, 90.0], [510.0, 140.0]]},
            {"kind": "heng", "centerline_em": [[180.0, 170.0], [820.0, 160.0]]},
            {"kind": "heng", "centerline_em": [[300.0, 380.0], [700.0, 370.0]]},
            {"kind": "shu", "centerline_em": [[400.0, 320.0], [400.0, 560.0]]},
            {"kind": "heng", "centerline_em": [[240.0, 560.0], [760.0, 550.0]]},
            {"kind": "pie", "centerline_em": [[380.0, 580.0], [180.0, 780.0]]},
            {"kind": "na", "centerline_em": [[560.0, 580.0], [840.0, 780.0]]},
            {"kind": "dian", "centerline_em": [[460.0, 740.0], [540.0, 860.0]]},
        ],
    }
    # Missing top 宀 strokes -> top edge recedes from y=90 to y=320 (>22% of height)
    headless = {"char": "寒", "strokes": ref["strokes"][2:]}
    ok, reason = check_glyph_structural_completeness(headless, ref)
    assert ok is False and reason is not None and "top_component_missing" in reason
    ok_full, reason_full = check_glyph_structural_completeness(ref, ref)
    assert ok_full is True and reason_full is None


def test_apply_master_calligraphy_calibration_keeps_vertical_upright():
    ir = {
        "char": "十",
        "strokes": [
            {"kind": "heng", "centerline": [[200.0, 500.0], [500.0, 500.0], [800.0, 500.0]], "widths": [20.0, 20.0, 20.0]},
            {"kind": "shu", "centerline": [[500.0, 200.0], [500.0, 500.0], [500.0, 800.0]], "widths": [20.0, 20.0, 20.0]},
        ],
    }
    prog = {"multistage_priors": {"target_ink_density": 0.129, "target_kangjian_deg": -7.0, "target_thick_thin": 2.2}}
    cal = apply_master_calligraphy_calibration(ir, prog, width_scale=0.9)
    heng_pts = cal["strokes"][0]["centerline"]
    shu_pts = cal["strokes"][1]["centerline"]
    # Horizontal tilts left-low -> right-high (smaller y in top-down coords)
    assert heng_pts[-1][1] < heng_pts[0][1]
    # Vertical stays completely upright (x unchanged across top->bottom)
    assert abs(shu_pts[-1][0] - shu_pts[0][0]) < 1e-6


def test_apply_master_calligraphy_calibration_handles_polyline_6dof_corners():
    ir = {
        "char": "口",
        "strokes": [
            {
                "kind": "hengzhe",
                "centerline": {
                    "parameterization": "polyline_6dof",
                    "knots": [
                        {"x_em": 200.0, "y_em": 200.0, "width_left_em": 15.0, "width_right_em": 15.0},
                        {"x_em": 500.0, "y_em": 200.0, "width_left_em": 15.0, "width_right_em": 15.0},
                        {"x_em": 800.0, "y_em": 200.0, "width_left_em": 15.0, "width_right_em": 15.0},
                        {"x_em": 800.0, "y_em": 500.0, "width_left_em": 15.0, "width_right_em": 15.0},
                        {"x_em": 800.0, "y_em": 800.0, "width_left_em": 15.0, "width_right_em": 15.0},
                    ],
                },
                "centerline_em": [[200.0, 200.0], [500.0, 200.0], [800.0, 200.0], [800.0, 500.0], [800.0, 800.0]],
                "width_left_em": [15.0, 15.0, 15.0, 15.0, 15.0],
                "width_right_em": [15.0, 15.0, 15.0, 15.0, 15.0],
                "widths_em": [30.0, 30.0, 30.0, 30.0, 30.0],
            }
        ],
    }
    prog = {"multistage_priors": {"target_ink_density": 0.129, "target_kangjian_deg": -7.0}}
    cal = apply_master_calligraphy_calibration(ir, prog, width_scale=1.0)
    st = cal["strokes"][0]
    assert len(st["centerline"]["knots"]) >= 11
    assert len(st["centerline_em"]) == len(st["centerline"]["knots"])
    # Corner knot should get crane-shoulder boost (> mid-shaft width)
    ws = st["widths_em"]
    assert max(ws) > 1.5 * min(ws)

def test_candidate_has_blocking_guard_hit_ignores_benign_counters():
    clean = {
        "fallback_glyphs": [],
        "candidate_guard_stats": {"near_duplicate_repaired": 2, "canonical_fallbacks_added": 1, "local_blob_downgraded": 0},
    }
    assert candidate_has_blocking_guard_hit(clean) is False
    blobbed = {
        "fallback_glyphs": [],
        "candidate_guard_stats": {"near_duplicate_repaired": 0, "local_blob_downgraded": 1},
    }
    assert candidate_has_blocking_guard_hit(blobbed) is True

def test_narrow_component_stroke_weight_floor_lifts_thin_left_radical():
    ir = {
        "char": "明",
        "strokes": [
            {"kind": "shu", "centerline": [[180.0, 220.0], [180.0, 720.0]], "widths": [10.0, 10.0]},
            {"kind": "heng", "centerline": [[180.0, 450.0], [380.0, 450.0]], "widths": [10.0, 10.0]},
            {"kind": "shu", "centerline": [[560.0, 160.0], [560.0, 840.0]], "widths": [24.0, 24.0]},
            {"kind": "heng", "centerline": [[560.0, 460.0], [820.0, 460.0]], "widths": [24.0, 24.0]},
            {"kind": "heng", "centerline": [[560.0, 640.0], [820.0, 640.0]], "widths": [24.0, 24.0]},
        ],
    }
    prog = {"multistage_priors": {"target_ink_density": 0.129, "target_kangjian_deg": -7.0}}
    cal = apply_master_calligraphy_calibration(ir, prog, width_scale=1.0)
    left_mean = sum(cal["strokes"][0]["widths"]) / len(cal["strokes"][0]["widths"])
    right_mean = sum(cal["strokes"][2]["widths"]) / len(cal["strokes"][2]["widths"])
    # Left radical was 10/24 = 0.417x; weight floor boosts it noticeably toward right radical
    assert left_mean / right_mean > 0.50


def test_counter_preservation_penalty_catches_collapsed_counters():
    assert evaluate_counter_preservation_penalty({"holes": 0}, ref_holes=2) >= 4.0
    assert evaluate_counter_preservation_penalty({"holes": 2}, ref_holes=2) == 0.0


def test_builder_contour_tight_bbox_ink_ratio_and_opt_in_ink_target():
    from mogu.font.builder import _contour_tight_bbox_ink_ratio

    # 200x200 solid square inside 1000 UPM -> tight bbox ratio == 1.0
    sq = [[(100.0, 100.0), (300.0, 100.0), (300.0, 300.0), (100.0, 300.0)]]
    assert abs(_contour_tight_bbox_ink_ratio(sq, 1000.0) - 1.0) < 1e-6
    assert _contour_tight_bbox_ink_ratio([], 1000.0) == 0.0


def test_shoujin_iron_wire_and_silver_hook_tips():
    """Authentic Zhao Ji iron-wire & silver-hook calibration must taper long shu and gou tips sharply."""
    from mogu.compose.style_program import apply_master_calligraphy_calibration

    prog = {"multistage_priors": {"target_ink_density": 0.125, "target_kangjian_deg": -10.5}}
    ir = {
        "char": "永",
        "strokes": [
            {
                "kind": "shu",
                "centerline_em": [[500.0, 120.0 + i * 70.0] for i in range(11)],
                "width_left_em": [20.0] * 11,
                "width_right_em": [20.0] * 11,
            },
            {
                "kind": "zhe_gou",
                "centerline_em": [
                    [300.0, 200.0], [450.0, 200.0], [600.0, 200.0],
                    [600.0, 360.0], [600.0, 520.0], [600.0, 680.0],
                    [600.0, 780.0], [540.0, 740.0], [490.0, 700.0],
                ],
                "width_left_em": [20.0] * 9,
                "width_right_em": [20.0] * 9,
            },
        ],
    }
    out = apply_master_calligraphy_calibration(ir, prog, width_scale=1.0)
    shu_w = out["strokes"][0]["width_left_em"]
    gou_w = out["strokes"][1]["width_left_em"]
    # Long shu must have crisp entry > mid waist > needle-sharp exit
    assert shu_w[0] > shu_w[5] > shu_w[-1], f"Unexpected shu profile: {shu_w}"
    assert shu_w[-1] <= shu_w[5] * 0.55, f"Long shu exit not needle-sharp: {shu_w}"
    # Silver hook must taper sharply at tip
    assert gou_w[-1] <= max(gou_w) * 0.35, f"Silver hook tip not razor-sharp: {gou_w}"


def test_dongpo_hanshi_smooth_calligraphic_profile():
    """Authentic Su Shi Hanshi Tie calibration must keep lush pie sweep and organic heng arch without stiff exit clubs."""
    from mogu.compose.style_program import apply_master_calligraphy_calibration

    prog = {"multistage_priors": {"target_ink_density": 0.247, "target_kangjian_deg": -2.6}}
    ir = {
        "char": "春",
        "strokes": [
            {
                "kind": "heng",
                "centerline_em": [[180.0 + i * 64.0, 300.0] for i in range(9)],
                "width_left_em": [28.0] * 9,
                "width_right_em": [28.0] * 9,
            },
            {
                "kind": "pie",
                "centerline_em": [[520.0 - i * 40.0, 200.0 + i * 70.0] for i in range(9)],
                "width_left_em": [28.0] * 9,
                "width_right_em": [28.0] * 9,
            },
        ],
    }
    out = apply_master_calligraphy_calibration(ir, prog, width_scale=1.0)
    heng_w = out["strokes"][0]["width_left_em"]
    pie_w = out["strokes"][1]["width_left_em"]
    # Hanshi Tie heng swells gently in the middle and tapers softly at the exit (no stiff 1.26x end club)
    assert heng_w[4] >= heng_w[0] and heng_w[4] > heng_w[-1], f"Unexpected Dongpo heng profile: {heng_w}"
    # Hanshi Tie pie stays lush (>= 60% of peak at tip, not needle-thin)
    assert pie_w[-1] >= max(pie_w) * 0.60, f"Dongpo pie too sharp/spindly: {pie_w}"


def test_master_build_profiles_and_chamfer_gate_defaults():
    """Verified production presets must lock exact ink targets and chamfer gates for Shoujin and Dongpo."""
    from mogu.compose.style_program import (
        MASTER_BUILD_PROFILES,
        compile_multistage_style_program,
        resolve_master_build_profile,
        should_route_skeleton_to_canonical,
    )

    assert MASTER_BUILD_PROFILES["xuanhe_shoujin"]["recommended_builder_ink_target"] == 0.078
    assert MASTER_BUILD_PROFILES["xuanhe_shoujin"]["recommended_chamfer_max"] == 1.35
    assert MASTER_BUILD_PROFILES["dongpo_running"]["recommended_builder_ink_target"] == 0.195
    assert MASTER_BUILD_PROFILES["dongpo_running"]["recommended_chamfer_max"] == 1.18

    sj_prof = resolve_master_build_profile("xuanhe_shoujin")
    ss_prof = resolve_master_build_profile("dongpo_running")
    assert sj_prof["recommended_builder_ink_target"] == 0.078
    assert sj_prof["recommended_chamfer_max"] == 1.35
    assert ss_prof["recommended_builder_ink_target"] == 0.195
    assert ss_prof["recommended_chamfer_max"] == 1.18

    # compile_multistage_style_program propagates both defaults into multistage_priors
    _, sj_prog = compile_multistage_style_program(
        {"style_tokens": {"by_stroke_kind": {}}},
        _sample_stage3_asset(628, 0.129),
        master_id="xuanhe_shoujin",
        script="kai",
    )
    assert sj_prog["multistage_priors"]["recommended_builder_ink_target"] == 0.078
    assert sj_prog["multistage_priors"]["recommended_chamfer_max"] == 1.35

    _, ss_prog = compile_multistage_style_program(
        {"style_tokens": {"by_stroke_kind": {}}},
        _sample_stage3_asset(1820, 0.247),
        master_id="dongpo_running",
        script="running",
    )
    assert ss_prog["multistage_priors"]["recommended_builder_ink_target"] == 0.195
    assert ss_prog["multistage_priors"]["recommended_chamfer_max"] == 1.18

    # Helper cleanly flags wildly distorted skeleton while passing empty/None chamfer_max
    wild_strokes = [{"centerline_em": [[50.0, 50.0], [950.0, 950.0]], "widths_em": [20.0, 20.0]}]
    routed, dist = should_route_skeleton_to_canonical("噪", wild_strokes, chamfer_max=1.35)
    assert routed is True and dist is not None and dist > 1.35
    not_routed, _ = should_route_skeleton_to_canonical("噪", wild_strokes, chamfer_max=None)
    assert not_routed is False


def test_builder_opt_in_chamfer_legibility_guard(tmp_path):
    """Builder must downgrade high-chamfer L1 candidates when multistage_priors.recommended_chamfer_max is set."""
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    canon_strokes = canonical_skeleton_strokes("永")
    assert canon_strokes, "Expected canonical skeleton for 永"
    wild_ir = {
        "glyph_id": "wild_yong",
        "char": "永",
        "strokes": [
            {"kind": "heng", "centerline_em": [[80.0, 120.0], [920.0, 120.0]], "widths_em": [30.0, 30.0]},
            {"kind": "shu", "centerline_em": [[120.0, 120.0], [120.0, 900.0]], "widths_em": [30.0, 30.0]},
        ],
    }
    canon_ir = {
        "glyph_id": "canon_yong",
        "char": "永",
        "strokes": canon_strokes,
        "provenance": {"canonical_fallback": True},
    }
    cfg = load_config(root_override=tmp_path)
    prog = {"multistage_priors": {"recommended_builder_ink_target": 0.195, "recommended_chamfer_max": 1.18}}
    res = build_ttf_font(
        cfg,
        master_id="dongpo_running",
        glyph_irs=[wild_ir],
        fallback_glyph_irs={"永": canon_ir},
        style_program=prog,
        build_id="chamfer_gate_test",
        charset="gb2312",
        script="running",
    )
    assert res.compiled_count == 1
    manifest = __import__("json").loads(res.manifest_path.read_text(encoding="utf-8"))
    gstats = manifest.get("candidate_guard_stats") or {}
    assert gstats.get("chamfer_legibility_downgraded", 0) >= 1 or gstats.get("canonical_structural_downgraded", 0) >= 1


def test_normalize_glyph_optical_box_lifts_compact_6dof_without_disturbing_normal():
    """6-DoF/canonical compact boxes (span < 620) must lift gently while normal glyphs stay unchanged."""
    from mogu.compose.style_program import normalize_glyph_optical_box

    compact_ir = {
        "char": "口",
        "strokes": [
            {"kind": "shu", "centerline_em": [[300.0, 300.0], [300.0, 700.0]], "widths_em": [20.0, 20.0]},
            {"kind": "zhe", "centerline_em": [[300.0, 300.0], [700.0, 300.0], [700.0, 700.0]], "widths_em": [20.0, 20.0, 20.0]},
            {"kind": "heng", "centerline_em": [[300.0, 700.0], [700.0, 700.0]], "widths_em": [20.0, 20.0]},
        ],
    }
    out_c = normalize_glyph_optical_box(compact_ir)
    xs = [p[0] for st in out_c["strokes"] for p in st["centerline_em"]]
    assert (max(xs) - min(xs)) > 440.0  # lifted gently from 400.0 toward ~488.0

    normal_ir = {
        "char": "国",
        "strokes": [
            {"kind": "shu", "centerline_em": [[140.0, 140.0], [140.0, 860.0]], "widths_em": [20.0, 20.0]},
            {"kind": "zhe", "centerline_em": [[140.0, 140.0], [860.0, 140.0], [860.0, 860.0]], "widths_em": [20.0, 20.0, 20.0]},
            {"kind": "heng", "centerline_em": [[140.0, 860.0], [860.0, 860.0]], "widths_em": [20.0, 20.0]},
        ],
    }
    out_n = normalize_glyph_optical_box(normal_ir)
    xs_n = [p[0] for st in out_n["strokes"] for p in st["centerline_em"]]
    assert abs((max(xs_n) - min(xs_n)) - 720.0) < 1e-3  # untouched


def test_three_new_flagship_master_profiles_and_archetype_calibration():
    """Verify Jiuchenggong (stele_kai), Lingfei (xiaokai), and Fushan (wild_cursive) presets & stroke DNA."""
    from mogu.compose.style_program import (
        apply_master_calligraphy_calibration,
        compile_multistage_style_program,
        resolve_master_build_profile,
    )

    p_ou = resolve_master_build_profile("jiuchenggong_oukai")
    assert p_ou["brush_archetype"] == "stele_kai"
    assert abs(p_ou["recommended_builder_ink_target"] - 0.142) < 1e-6
    assert abs(p_ou["recommended_chamfer_max"] - 1.35) < 1e-6

    p_lf = resolve_master_build_profile("lingfei_xiaokai")
    assert p_lf["brush_archetype"] == "xiaokai"
    assert abs(p_lf["recommended_builder_ink_target"] - 0.110) < 1e-6
    assert abs(p_lf["recommended_chamfer_max"] - 1.35) < 1e-6

    p_fs = resolve_master_build_profile("fushan_cursive")
    assert p_fs["brush_archetype"] == "wild_cursive"
    assert abs(p_fs["recommended_builder_ink_target"] - 0.190) < 1e-6
    assert abs(p_fs["recommended_chamfer_max"] - 1.70) < 1e-6

    sample_ir = {
        "char": "十",
        "strokes": [
            {
                "kind": "heng",
                "centerline_em": [[160.0, 480.0], [500.0, 480.0], [840.0, 480.0]],
                "widths_em": [28.0, 28.0, 28.0],
            },
            {
                "kind": "shu",
                "centerline_em": [[500.0, 160.0], [500.0, 500.0], [500.0, 840.0]],
                "widths_em": [30.0, 30.0, 30.0],
            },
        ],
    }

    base_sp = {"script": "kai", "metrics": {}}
    results = {}
    for mid, sc in [
        ("jiuchenggong_oukai", "kai"),
        ("lingfei_xiaokai", "kai"),
        ("fushan_cursive", "cursive"),
    ]:
        _, prog = compile_multistage_style_program(
            base_sp,
            {"master_id": mid, "glyph_count": 500, "confidence": 0.95, "macro_metrics": {}},
            master_id=mid,
            script=sc,
        )
        cal = apply_master_calligraphy_calibration(sample_ir, prog, width_scale=1.0)
        results[mid] = cal
        assert len(cal["strokes"]) == 2
        for st in cal["strokes"]:
            assert all(w > 0 for w in st["widths_em"])

    # Stele kai should have heavier square entry on heng than xiaokai
    ou_heng = results["jiuchenggong_oukai"]["strokes"][0]["widths_em"]
    lf_heng = results["lingfei_xiaokai"]["strokes"][0]["widths_em"]
    assert ou_heng[0] > ou_heng[len(ou_heng) // 2]
    assert max(lf_heng) < max(ou_heng) * 1.15


def test_fushan_wild_cursive_ligatures_and_organic_variation():
    """Verify Fu Shan wild_cursive synthesizes 游丝牵丝 ligatures and organic size/tilt variation."""
    from mogu.compose.style_program import (
        apply_master_calligraphy_calibration,
        compile_multistage_style_program,
    )

    base_sp = {"script": "cursive", "metrics": {}}
    _, prog = compile_multistage_style_program(
        base_sp,
        {"master_id": "fushan_cursive", "glyph_count": 900, "confidence": 0.95, "macro_metrics": {}},
        master_id="fushan_cursive",
        script="cursive",
    )
    sample_ir = {
        "char": "谢",
        "strokes": [
            {"kind": "heng", "centerline_em": [[200.0, 220.0], [320.0, 220.0]], "widths_em": [28.0, 28.0]},
            {"kind": "shu", "centerline_em": [[340.0, 260.0], [340.0, 520.0]], "widths_em": [30.0, 30.0]},
            {"kind": "pie", "centerline_em": [[420.0, 480.0], [280.0, 740.0]], "widths_em": [28.0, 28.0]},
            {"kind": "na", "centerline_em": [[480.0, 500.0], [720.0, 760.0]], "widths_em": [30.0, 30.0]},
        ],
    }
    cal = apply_master_calligraphy_calibration(sample_ir, prog, width_scale=1.0)
    ligs = [st for st in cal["strokes"] if st.get("kind") == "ligature"]
    assert len(ligs) >= 1, "Expected at least one synthesized 游丝牵丝 ligature stroke"
    for lig in ligs:
        assert len(lig["centerline_em"]) == 7
        assert all(w >= 4.5 for w in lig["widths_em"])


def test_flagship_kai_masters_have_distinct_bilingual_family_names(tmp_path):
    """Ensure all Kai flagship masters get distinct English + zh-CN family names (no OS install collision)."""
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    raw_st = canonical_skeleton_strokes("永") or []
    strokes = [
        {
            "index": i,
            "kind": st.get("kind", "heng"),
            "centerline_em": st.get("centerline_em") or st.get("centerline_mean_em"),
            "widths_em": [28.0] * len(st.get("centerline_em") or st.get("centerline_mean_em") or []),
        }
        for i, st in enumerate(raw_st)
        if (st.get("centerline_em") or st.get("centerline_mean_em"))
    ]
    ir = {"glyph_id": "uni6C38", "char": "永", "script": "kai", "strokes": strokes}

    en_fams = set()
    zh_fams = set()
    for mid in ("xuanhe_shoujin", "jiuchenggong_oukai", "lingfei_xiaokai"):
        cfg = load_config(root_override=tmp_path / mid)
        res = build_ttf_font(cfg, master_id=mid, glyph_irs=[ir], build_id="name_chk", charset="gb2312", script="kai")
        tt = TTFont(str(res.ttf_path))
        nt = tt["name"]
        en_fams.add(nt.getName(1, 3, 1, 0x0409).toUnicode())
        zh_fams.add(nt.getName(1, 3, 1, 0x0804).toUnicode())
    assert len(en_fams) == 3, f"Expected 3 distinct English family names, got {en_fams}"
    assert zh_fams == {"玄和瘦金体", "九成宫欧楷", "灵飞经小楷"}


def test_shoujin_medium_dense_anti_fracture_and_fushan_min_scale():
    """Verify Shoujin 8-13 stroke anti-fracture floor and Fu Shan small-glyph scale floor."""
    from mogu.compose.style_program import (
        apply_master_calligraphy_calibration,
        compile_multistage_style_program,
    )

    # Fu Shan small-glyph (<=4 strokes) scale floor prevents tiny shrinkage on 六/与
    base_sp = {"script": "cursive", "metrics": {}}
    _, prog_fs = compile_multistage_style_program(
        base_sp,
        {"master_id": "fushan_cursive", "glyph_count": 900, "confidence": 0.95, "macro_metrics": {}},
        master_id="fushan_cursive",
        script="cursive",
    )
    for ch in ("六", "与", "口", "旧"):
        ir = {
            "char": ch,
            "strokes": [
                {"kind": "heng", "centerline_em": [[180.0, 220.0], [820.0, 220.0]], "widths_em": [30.0, 30.0]},
                {"kind": "shu", "centerline_em": [[500.0, 200.0], [500.0, 820.0]], "widths_em": [30.0, 30.0]},
                {"kind": "pie", "centerline_em": [[420.0, 420.0], [200.0, 780.0]], "widths_em": [28.0, 28.0]},
                {"kind": "na", "centerline_em": [[560.0, 420.0], [800.0, 780.0]], "widths_em": [28.0, 28.0]},
            ],
        }
        cal = apply_master_calligraphy_calibration(ir, prog_fs, width_scale=1.0)
        xs = [p[0] for st in cal["strokes"] for p in st["centerline_em"]]
        ys = [p[1] for st in cal["strokes"] for p in st["centerline_em"]]
        # Raw span is 640x620; with eff_sx/eff_sy >= 0.78, span must stay >= 480
        assert (max(xs) - min(xs)) >= 480.0, f"{ch} shrunk too narrow: {max(xs)-min(xs):.1f}"
        assert (max(ys) - min(ys)) >= 460.0, f"{ch} shrunk too short: {max(ys)-min(ys):.1f}"


def test_generic_five_scripts_bilingual_names_and_default_legibility_guard(tmp_path):
    """Verify generic 5-script bilingual names, default chamfer legibility guard, and Seal/Clerical anti-clog."""
    import json
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    raw_st = canonical_skeleton_strokes("永") or []
    clean_strokes = [
        {
            "index": i,
            "kind": st.get("kind", "heng"),
            "centerline_em": st.get("centerline_em") or st.get("centerline_mean_em"),
            "widths_em": [28.0] * len(st.get("centerline_em") or st.get("centerline_mean_em") or []),
        }
        for i, st in enumerate(raw_st)
        if (st.get("centerline_em") or st.get("centerline_mean_em"))
    ]
    clean_ir = {"glyph_id": "uni6C38_clean", "char": "永", "script": "kai", "strokes": clean_strokes}
    # Moderately drifted glyph: passes coarse structural guard but exceeds default kai chamfer_max (1.38)
    drifted_strokes = [
        {
            "index": i,
            "kind": st["kind"],
            "centerline_em": [
                [max(60.0, min(940.0, p[0] + (65.0 if i % 2 == 0 else -65.0))), p[1]]
                for p in st["centerline_em"]
            ],
            "widths_em": list(st["widths_em"]),
        }
        for i, st in enumerate(clean_strokes)
    ]
    drifted_ir = {"glyph_id": "uni6C38_drift", "char": "永", "script": "kai", "strokes": drifted_strokes}
    # Heavy-width Seal glyph to verify tight-bbox anti-clog cap (bb_cap = 0.38)
    heavy_seal_ir = {
        "glyph_id": "uni6C38_heavy_seal",
        "char": "永",
        "script": "seal",
        "strokes": [
            {
                "index": st["index"],
                "kind": st["kind"],
                "centerline_em": st["centerline_em"],
                "widths_em": [95.0] * len(st["centerline_em"]),
            }
            for st in clean_strokes
        ],
    }

    expected = [
        ("m_6b31ef77bbba_kai", "kai", "Mogu Kai", "墨骨楷书"),
        ("m_58137f9e5e82_running", "running", "Mogu Xing", "墨骨行书"),
        ("m_d3ef2b3f52fe_cursive", "cursive", "Mogu Cao", "墨骨草书"),
        ("m_ea59ef3074ee_clerical", "clerical", "Mogu Li", "墨骨隶书"),
        ("m_acef115de9a0_seal", "seal", "Mogu Zhuan", "墨骨篆书"),
    ]
    for mid, sc, en_exp, zh_exp in expected:
        cfg = load_config(root_override=tmp_path / mid)
        glyphs = [drifted_ir] if sc == "kai" else ([heavy_seal_ir] if sc == "seal" else [clean_ir])
        res = build_ttf_font(
            cfg,
            master_id=mid,
            glyph_irs=glyphs,
            fallback_glyph_irs={"永": clean_ir} if sc == "kai" else None,
            build_id=f"gen_{sc}",
            charset="永",
            script=sc,
        )
        tt = TTFont(str(res.ttf_path))
        nt = tt["name"]
        assert nt.getName(1, 3, 1, 0x0409).toUnicode() == en_exp
        assert nt.getName(1, 3, 1, 0x0804).toUnicode() == zh_exp
        tt.close()
        if sc == "kai":
            man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
            stats = man.get("candidate_guard_stats") or {}
            assert stats.get("chamfer_legibility_downgraded", 0) >= 1


def test_generic_sparse_taper_and_fallback_width_alignment(tmp_path):
    """Sparse generic glyphs (e.g. 不/山) must not bloat, and canonical fallbacks match primary stroke weight."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    def make_ir(ch, width_em, drift=0.0):
        sts = []
        for i, st in enumerate(canonical_skeleton_strokes(ch) or []):
            pts = st.get("centerline_em") or st.get("centerline_mean_em")
            if not pts:
                continue
            sx = drift if (i % 2 == 0) else -drift
            sts.append({
                "index": i,
                "kind": st.get("kind", "heng"),
                "centerline_em": [[max(60.0, min(940.0, p[0] + sx)), p[1]] for p in pts],
                "widths_em": [width_em] * len(pts),
            })
        return {"glyph_id": f"g_{ord(ch):04X}", "char": ch, "script": "kai", "strokes": sts}

    # Build a font with slender primary glyphs (width=24) and one drifted sparse glyph "不" (4 strokes)
    # that triggers chamfer fallback. "不" must stay optically light (em < 18%), not bloated dark.
    irs = [make_ir(ch, 24.0) for ch in "春眠觉晓闻啼鸟夜来风"]
    irs.append(make_ir("不", 24.0, drift=75.0))
    cfg = load_config(root_override=tmp_path / "sparse_taper")
    res = build_ttf_font(
        cfg,
        master_id="m_6b31ef77bbba_kai",
        glyph_irs=irs,
        fallback_glyph_irs={},
        build_id="sparse_taper_test",
        charset="春眠觉晓闻啼鸟夜来风不",
        script="kai",
    )
    fnt = ImageFont.truetype(str(res.ttf_path), 72)
    def em_ratio(ch):
        im = Image.new("L", (96, 96), 255)
        ImageDraw.Draw(im).text((12, 10), ch, fill=0, font=fnt)
        return float((np.array(im) < 128).mean())
    bu_em = em_ratio("不")
    chun_em = em_ratio("春")
    assert bu_em <= chun_em * 1.15, f"Sparse fallback '不' bloated: {bu_em:.4f} vs '春' {chun_em:.4f}"


def test_slender_archetype_thins_basic_digits_and_preserves_holes(tmp_path):
    """Shoujin/Xiaokai builds should optically thin Latin/digits/punctuation without breaking holes or dots."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    raw_st = canonical_skeleton_strokes("永") or []
    ir = {
        "glyph_id": "uni6C38_t",
        "char": "永",
        "script": "kai",
        "strokes": [
            {
                "index": i,
                "kind": st.get("kind", "heng"),
                "centerline_em": st.get("centerline_em") or st.get("centerline_mean_em"),
                "widths_em": [28.0] * len(st.get("centerline_em") or st.get("centerline_mean_em") or []),
            }
            for i, st in enumerate(raw_st)
            if (st.get("centerline_em") or st.get("centerline_mean_em"))
        ],
    }

    cfg_reg = load_config(root_override=tmp_path / "reg")
    res_reg = build_ttf_font(cfg_reg, master_id="m_6b31ef77bbba_kai", glyph_irs=[ir], build_id="reg", charset="永", script="kai")

    cfg_sj = load_config(root_override=tmp_path / "sj")
    res_sj = build_ttf_font(
        cfg_sj,
        master_id="xuanhe_shoujin",
        glyph_irs=[ir],
        build_id="sj",
        charset="永",
        script="kai",
        style_program={"multistage_priors": {"brush_archetype": "shoujin", "recommended_builder_ink_target": 0.088}},
    )

    def ink(ttf_p, ch):
        fnt = ImageFont.truetype(str(ttf_p), 72)
        im = Image.new("L", (96, 96), 255)
        ImageDraw.Draw(im).text((12, 10), ch, fill=0, font=fnt)
        return float((np.array(im) < 128).mean())

    # Digit '2' and '0' must be noticeably lighter in Shoujin than in generic Regular
    assert ink(res_sj.ttf_path, "2") < ink(res_reg.ttf_path, "2") * 0.85
    assert ink(res_sj.ttf_path, "0") < ink(res_reg.ttf_path, "0") * 0.85
    # Hole inside '0' must be preserved (2 contours)
    tt_sj = TTFont(str(res_sj.ttf_path))
    assert tt_sj["glyf"]["uni0030"].numberOfContours == 2
    assert tt_sj["glyf"]["uniFF01"].numberOfContours == 2  # '！' keeps both bar and dot
    tt_sj.close()


def test_basic_punctuation_wires_real_vertical_gsub_mappings(tmp_path):
    """Basic CJK punctuation injected into a font must populate real vert/vrt2 GSUB substitutions."""
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    raw_st = canonical_skeleton_strokes("永") or []
    ir = {
        "glyph_id": "uni6C38_v",
        "char": "永",
        "script": "kai",
        "strokes": [
            {
                "index": i,
                "kind": st.get("kind", "heng"),
                "centerline_em": st.get("centerline_em") or st.get("centerline_mean_em"),
                "widths_em": [28.0] * len(st.get("centerline_em") or st.get("centerline_mean_em") or []),
            }
            for i, st in enumerate(raw_st)
            if (st.get("centerline_em") or st.get("centerline_mean_em"))
        ],
    }
    cfg = load_config(root_override=tmp_path / "vert_punct")
    res = build_ttf_font(cfg, master_id="m_6b31ef77bbba_kai", glyph_irs=[ir], build_id="vp", charset="永", script="kai")
    tt = TTFont(str(res.ttf_path))
    cmap = tt.getBestCmap() or {}
    vert_subs = {}
    for lkp in tt["GSUB"].table.LookupList.Lookup:
        for st in lkp.SubTable:
            if hasattr(st, "mapping") and isinstance(st.mapping, dict):
                vert_subs.update(st.mapping)
    # Must map core vertical punctuation (not a 1-entry dummy identity rule)
    assert len(vert_subs) >= 18
    for ch in "。，、；：？！《》（）【】—…“”":
        g = cmap.get(ord(ch))
        assert g in vert_subs and vert_subs[g] != g, f"Missing real vert mapping for '{ch}'"
    tt.close()


def test_os2_gb2312_codepage_bit_and_cjk_punctuation_kerning(tmp_path):
    """Fonts must advertise Simplified Chinese CP936 in OS/2 and emit CLREQ CJK punctuation kerning."""
    from fontTools.ttLib import TTFont
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_skeleton_strokes

    raw_st = canonical_skeleton_strokes("永") or []
    ir = {
        "glyph_id": "uni6C38_os2",
        "char": "永",
        "script": "kai",
        "strokes": [
            {
                "index": i,
                "kind": st.get("kind", "heng"),
                "centerline_em": st.get("centerline_em") or st.get("centerline_mean_em"),
                "widths_em": [28.0] * len(st.get("centerline_em") or st.get("centerline_mean_em") or []),
            }
            for i, st in enumerate(raw_st)
            if (st.get("centerline_em") or st.get("centerline_mean_em"))
        ],
    }
    cfg = load_config(root_override=tmp_path / "os2_kern")
    res = build_ttf_font(cfg, master_id="m_6b31ef77bbba_kai", glyph_irs=[ir], build_id="os2k", charset="永", script="kai")
    tt = TTFont(str(res.ttf_path))
    os2 = tt["OS/2"]
    assert bool(os2.ulCodePageRange1 & (1 << 18)), "Missing Simplified Chinese CP936 codepage bit in OS/2"
    assert bool(os2.ulUnicodeRange2 & (1 << (59 - 32))), "Missing CJK Unified Ideographs bit in OS/2"
    kern_count = 0
    for lkp in tt["GPOS"].table.LookupList.Lookup:
        for st in lkp.SubTable:
            if hasattr(st, "PairSet"):
                kern_count += sum(len(ps.PairValueRecord) for ps in st.PairSet)
    assert kern_count >= 120, f"Expected CLREQ CJK punctuation kerning pairs, got {kern_count}"
    assert os2.version >= 4, f"Expected OS/2 v4+, got {os2.version}"
    assert bool(os2.fsSelection & (1 << 7)), "Missing USE_TYPO_METRICS bit in OS/2.fsSelection"
    assert os2.sCapHeight > 0 and os2.sxHeight > 0, f"Expected positive cap/x heights, got {os2.sCapHeight}/{os2.sxHeight}"
    # Seamless GB/T 15834 Chinese em-dash (U+2014) centered at CJK optical midline
    em_dash = tt["glyf"]["uni2014"]
    em_adv = tt["hmtx"]["uni2014"][0]
    assert em_adv == 1000 and em_dash.xMin <= 0 and em_dash.xMax >= 1000, (
        f"Expected seamless full-em U+2014, got adv={em_adv} x=[{em_dash.xMin},{em_dash.xMax}]"
    )
    assert 350 <= (em_dash.yMin + em_dash.yMax) / 2.0 <= 410, (
        f"Expected optically centered U+2014 around y=380, got y=[{em_dash.yMin},{em_dash.yMax}]"
    )
    gpos_tags = {r.FeatureTag for r in tt["GPOS"].table.FeatureList.FeatureRecord}
    assert {"kern", "palt", "vpal", "halt", "vhal"}.issubset(gpos_tags), f"Missing CJK GPOS features: {gpos_tags}"
    # Ideographic full-width space (U+3000) & NBSP (U+00A0) + vmtx vertical advance parity
    cmap = tt.getBestCmap() or {}
    assert 0x3000 in cmap and tt["hmtx"][cmap[0x3000]][0] == 1000
    assert 0x00A0 in cmap and tt["hmtx"][cmap[0x00A0]][0] == 500
    for d in "0123456789":
        assert tt["vmtx"][cmap[ord(d)]][0] == 1000, f"Vertical advance collision on digit {d}"
    assert os2.panose.bFamilyType == 2 and os2.panose.bWeight in (4, 5)
    # FontBakery OpenType compliance: fsType=0, underline/strikeout, head flags, GDEF, name ID=16/17
    assert os2.fsType == 0
    assert os2.yStrikeoutPosition > 0 and os2.yStrikeoutSize > 0
    assert tt["post"].underlinePosition < 0 and tt["post"].underlineThickness > 0
    assert bool(tt["head"].flags & (1 << 3)) and tt["head"].lowestRecPPEM >= 8
    assert "GDEF" in tt and len(tt["GDEF"].table.GlyphClassDef.classDefs) > 0
    name_ids = {(r.nameID, r.langID) for r in tt["name"].names if r.platformID == 3}
    assert (16, 0x0409) in name_ids and (17, 0x0409) in name_ids
    tt.close()


def test_outline_pinhole_and_sliver_hygiene_strips_cracks_keeps_real_counters() -> None:
    from mogu.font.builder import _contours_to_ttglyph
    from mogu.font.union import union_and_validate_polygons

    # Main 400x400 body (CCW in IR y-down) with:
    # - a real 100x100 counter (area=10000, eff_w=50 -> MUST keep)
    # - a microscopic 10x10 pinhole (area=100, eff_w=5 -> MUST drop)
    # - a 200x2 razor crack (area=400, eff_w=1.98 -> MUST drop)
    # - a tiny 10x10 outer dust speck (area=100 -> MUST drop)
    outer = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
    real_hole = [(200.0, 200.0), (200.0, 300.0), (300.0, 300.0), (300.0, 200.0)]
    pinhole = [(120.0, 120.0), (120.0, 130.0), (130.0, 130.0), (130.0, 120.0)]
    razor_crack = [(120.0, 420.0), (120.0, 422.0), (320.0, 422.0), (320.0, 420.0)]
    dust_speck = [(600.0, 600.0), (610.0, 600.0), (610.0, 610.0), (600.0, 610.0)]

    g = _contours_to_ttglyph([outer, real_hole, pinhole, razor_crack, dust_speck], ascender=880, quadratic_bezier=False)
    assert g.numberOfContours == 2  # only outer + real_hole survive

    # Sole small dot (e.g. period '.') must never be stripped.
    g_dot = _contours_to_ttglyph([dust_speck], ascender=880, quadratic_bezier=False)
    assert g_dot.numberOfContours == 1

    # union_and_validate_polygons also strips intersection pinholes while keeping real counters.
    bar_t = [(100.0, 100.0), (500.0, 100.0), (500.0, 200.0), (100.0, 200.0)]
    bar_b = [(100.0, 400.0), (500.0, 400.0), (500.0, 500.0), (100.0, 500.0)]
    bar_l = [(100.0, 100.0), (200.0, 100.0), (200.0, 500.0), (100.0, 500.0)]
    bar_r = [(400.0, 100.0), (500.0, 100.0), (500.0, 500.0), (400.0, 500.0)]
    # Two almost-touching strokes leaving a 2px crack inside the top bar
    crack_a = [(100.0, 100.0), (500.0, 100.0), (500.0, 149.0), (100.0, 149.0)]
    crack_b = [(100.0, 151.0), (500.0, 151.0), (500.0, 200.0), (100.0, 200.0)]
    ctrs, _ = union_and_validate_polygons([crack_a, crack_b, bar_b, bar_l, bar_r], cleanup_radius=0.0, upm=1000.0)
    assert len(ctrs) == 2  # outer + 200x200 real counter; 2px crack dropped


def test_vertical_bracket_and_semicolon_clreq_layout() -> None:
    """CLREQ / GB/T 15834 vertical brackets cap width <= 0.72 em, tuck open/close, and cap ；/： height."""
    from mogu.font.builder import _rotate_contours_for_vertical

    upm = 1000
    # Tall horizontal bracket (w=360, h=940 -> after 90° CW rotation raw width would be 940 em)
    horiz_bracket = [[(320.0, 30.0), (680.0, 30.0), (680.0, 970.0), (320.0, 970.0)]]

    v_open = _rotate_contours_for_vertical(horiz_bracket, upm, src_cp=0x300A)  # 《
    open_xs = [p[0] for ring in v_open for p in ring]
    open_ys = [p[1] for ring in v_open for p in ring]
    assert max(open_xs) - min(open_xs) <= 720.1
    assert abs(max(open_ys) - 900.0) <= 1.0  # tucked to lower half (IR y-down)

    v_close = _rotate_contours_for_vertical(horiz_bracket, upm, src_cp=0x300B)  # 》
    close_xs = [p[0] for ring in v_close for p in ring]
    close_ys = [p[1] for ring in v_close for p in ring]
    assert max(close_xs) - min(close_xs) <= 720.1
    assert abs(min(close_ys) - 100.0) <= 1.0  # tucked to upper half (IR y-down)
    assert (min(open_ys) + max(open_ys)) / 2.0 > (min(close_ys) + max(close_ys)) / 2.0

    # Tall horizontal semicolon (h=800 -> upright centered and capped at <= 560 em)
    tall_semi = [[(440.0, 100.0), (560.0, 100.0), (560.0, 900.0), (440.0, 900.0)]]
    v_semi = _rotate_contours_for_vertical(tall_semi, upm, src_cp=0xFF1B)  # ；
    semi_ys = [p[1] for ring in v_semi for p in ring]
    assert max(semi_ys) - min(semi_ys) <= 560.1
    assert abs((min(semi_ys) + max(semi_ys)) / 2.0 - 500.0) <= 1.0


def test_horizontal_brackets_semicolon_and_ascii_optical_harmonization() -> None:
    """Horizontal tall brackets <= 0.78 em, semicolon stays above descender, ASCII scales 0.92x on baseline."""
    from mogu.font.builder import _adjust_basic_glyph_contours, _thin_basic_glyph_contours

    upm = 1000.0
    asc = 880.0
    # Tall horizontal bracket (h=932, y_ir=[34, 966]) -> capped at 780 em, centered at 500
    tall_open = [[(529.0, 34.0), (963.0, 34.0), (963.0, 966.0), (529.0, 966.0)]]
    adj_open = _adjust_basic_glyph_contours(0x300A, tall_open, upm=upm, ascender=asc)
    ys = [p[1] for ring in adj_open for p in ring]
    xs = [p[0] for ring in adj_open for p in ring]
    assert max(ys) - min(ys) <= 780.1
    assert abs((min(ys) + max(ys)) / 2.0 - 500.0) <= 1.0
    assert abs(max(xs) - 963.0) <= 1.0  # opening bracket stays right-anchored

    # Tall horizontal semicolon dropping below descender (y_ir max=1041 -> y_tt=-161)
    tall_semi = [[(170.0, 244.0), (340.0, 244.0), (340.0, 1041.0), (170.0, 1041.0)]]
    adj_semi = _adjust_basic_glyph_contours(0xFF1B, tall_semi, upm=upm, ascender=asc)
    sys = [p[1] for ring in adj_semi for p in ring]
    assert max(sys) - min(sys) <= 640.1
    assert max(sys) <= 960.1  # y_tt >= -80 (safely above -120 descender)

    # ASCII 'H' scaled 0.92x around baseline (y_ir=880 -> y_tt=0), and slender erosion preserves baseline
    letter_H = [[(100.0, 147.0), (628.0, 147.0), (628.0, 880.0), (100.0, 880.0)]]
    adj_H = _adjust_basic_glyph_contours(ord("H"), letter_H, upm=upm, ascender=asc)
    hys = [p[1] for ring in adj_H for p in ring]
    assert abs(max(hys) - 880.0) <= 0.5  # baseline preserved
    assert abs((max(hys) - min(hys)) - 733.0 * 0.92) <= 1.0

    thinned_H = _thin_basic_glyph_contours(adj_H, 14.0, preserve_baseline=True)
    thys = [p[1] for ring in thinned_H for p in ring]
    assert abs(max(thys) - 880.0) <= 0.5  # slenderized ASCII stays anchored on baseline


def test_calligrapher_optical_sculpting_profiles() -> None:
    """Calligrapher optical sculpting restores authentic aspect ratios, shoulder tilt, and em-box safety."""
    from mogu.font.builder import (
        _CALLIGRAPHER_OPTICAL_PROFILES,
        sculpt_glyph_contours_for_calligrapher,
    )

    assert set(_CALLIGRAPHER_OPTICAL_PROFILES) >= {
        "jiuchenggong_oukai",
        "lingfei_xiaokai",
        "xuanhe_shoujin",
        "dongpo_running",
        "fushan_cursive",
    }
    # Square 650x650 stroke box centered at (500, 500)
    sq = [[(175.0, 175.0), (825.0, 175.0), (825.0, 825.0), (175.0, 825.0)]]
    # Oukai becomes taller than wide (asp < 1.0)
    ou = sculpt_glyph_contours_for_calligrapher(sq, **_CALLIGRAPHER_OPTICAL_PROFILES["jiuchenggong_oukai"])
    ou_w = max(p[0] for r in ou for p in r) - min(p[0] for r in ou for p in r)
    ou_h = max(p[1] for r in ou for p in r) - min(p[1] for r in ou for p in r)
    assert ou_w / ou_h < 0.96
    # Dongpo becomes wider than tall (asp > 1.08, "石压蛤蟆") and stays inside em-box
    dp = sculpt_glyph_contours_for_calligrapher(sq, **_CALLIGRAPHER_OPTICAL_PROFILES["dongpo_running"])
    dp_xs = [p[0] for r in dp for p in r]
    dp_ys = [p[1] for r in dp for p in r]
    assert (max(dp_xs) - min(dp_xs)) / (max(dp_ys) - min(dp_ys)) > 1.08
    assert min(dp_xs) >= 23.0 and max(dp_xs) <= 977.0
    assert min(dp_ys) >= 34.0 and max(dp_ys) <= 966.0


def test_stroke_width_adaptive_optical_sculpting() -> None:
    """Adaptive thinning skips already-delicate dense strokes and gently trims over-heavy strokes."""
    from mogu.font.builder import (
        _measure_ir_stroke_width,
        sculpt_glyph_contours_for_calligrapher,
    )

    # Thin 16-em bar (well below target_sw_em=30 * 0.85 = 25.5) -> must NOT be eroded
    thin_bar = [[(200.0, 492.0), (800.0, 492.0), (800.0, 508.0), (200.0, 508.0)]]
    sw_before = _measure_ir_stroke_width(thin_bar)
    out_thin = sculpt_glyph_contours_for_calligrapher(
        thin_bar, sx=1.0, sy=1.0, inset_em=4.8, target_sw_em=30.0
    )
    sw_after_thin = _measure_ir_stroke_width(out_thin)
    assert abs(sw_after_thin - sw_before) < 0.5  # skipped erosion

    # Thick 60-em bar (well above target_sw_em=30 * 1.25 = 37.5) -> eroded MORE than baseline inset
    thick_bar = [[(200.0, 470.0), (800.0, 470.0), (800.0, 530.0), (200.0, 530.0)]]
    out_thick_fixed = sculpt_glyph_contours_for_calligrapher(
        thick_bar, sx=1.0, sy=1.0, inset_em=4.0, target_sw_em=0.0
    )
    out_thick_adapt = sculpt_glyph_contours_for_calligrapher(
        thick_bar, sx=1.0, sy=1.0, inset_em=4.0, target_sw_em=30.0
    )
    assert _measure_ir_stroke_width(out_thick_adapt) < _measure_ir_stroke_width(out_thick_fixed) - 2.0


def test_round_brush_terminal_morphology_and_ss01_feature() -> None:
    """Round brush opening/closing softens sharp corners while preserving counters, and calt emits ss01."""
    from types import SimpleNamespace
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import (
        _build_vertical_gsub_features,
        _contours_to_ttglyph,
        sculpt_glyph_contours_for_calligrapher,
    )

    # Sharp L-hook with an interior counter -> round opening/closing keeps outer+hole intact
    outer = [(200.0, 200.0), (800.0, 200.0), (800.0, 800.0), (200.0, 800.0)]
    hole = [(360.0, 360.0), (360.0, 640.0), (640.0, 640.0), (640.0, 360.0)]
    out = sculpt_glyph_contours_for_calligrapher(
        [outer, hole],
        sx=1.0,
        sy=1.0,
        shear_deg=2.0,
        round_open_em=10.0,
        round_close_em=5.0,
    )
    assert len(out) == 2  # outer + hole preserved
    assert len(out[0]) > 4  # sharp 4-vertex corners rounded into multi-vertex arcs

    # Verify ss01 is emitted alongside calt when real calt_pairs are present
    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E4B", "uni4E4B.alt1"])
    fb.setupCharacterMap({0x4E4B: "uni4E4B"})
    g = _contours_to_ttglyph([outer], ascender=880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni4E4B": g, "uni4E4B.alt1": g})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4E4B": (1000, 200), "uni4E4B.alt1": (1000, 200)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()
    _build_vertical_gsub_features(SimpleNamespace(font=fb.font), {}, calt_pairs=[("uni4E4B", "uni4E4B.alt1")])
    gsub_tags = {fr.FeatureTag for fr in fb.font["GSUB"].table.FeatureList.FeatureRecord}
    assert "calt" in gsub_tags and "ss01" in gsub_tags


def test_calligraphic_scroll_rhythm_proportional_vmtx_and_sway() -> None:
    """Running/cursive scroll rhythm assigns proportional vmtx advances and bounded Fu Shan sway."""
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import _contours_to_ttglyph, apply_calligraphic_scroll_rhythm

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E00", "uni6C38"])
    fb.setupCharacterMap({0x4E00: "uni4E00", 0x6C38: "uni6C38"})
    # '一' is short (h=120), '永' is tall (h=780)
    g_short = _contours_to_ttglyph([[(150.0, 440.0), (850.0, 440.0), (850.0, 560.0), (150.0, 560.0)]], 880, quadratic_bezier=False)
    g_tall = _contours_to_ttglyph([[(180.0, 110.0), (820.0, 110.0), (820.0, 890.0), (180.0, 890.0)]], 880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni4E00": g_short, "uni6C38": g_tall})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4E00": (1000, 150), "uni6C38": (1000, 180)})
    fb.setupVerticalMetrics({".notdef": (1000, 0), "uni4E00": (1000, 440), "uni6C38": (1000, 110)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupVerticalHeader(ascent=500, descent=-500)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    stats = apply_calligraphic_scroll_rhythm(fb.font, "fushan_cursive")
    assert stats["updated_vmtx"] == 2
    v_short = fb.font["vmtx"].metrics["uni4E00"][0]
    v_tall = fb.font["vmtx"].metrics["uni6C38"][0]
    assert v_short < v_tall  # short '一' gets tighter vertical advance than tall '永'
    assert 800 <= v_short <= 1040 and 800 <= v_tall <= 1040


def test_equalize_kai_optical_face_reduces_size_variance() -> None:
    """Kai optical face equalization applies 疏小密大, narrows spread, and leaves flat 1-stroke glyphs untouched."""
    import math
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import _contours_to_ttglyph, equalize_kai_optical_face

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E00", "uni58C1", "uni6597"])
    fb.setupCharacterMap({0x4E00: "uni4E00", 0x58C1: "uni58C1", 0x6597: "uni6597"})
    # '一' is flat (asp > 1.55 -> untouched)
    g_one = _contours_to_ttglyph([[(150.0, 460.0), (850.0, 460.0), (850.0, 540.0), (150.0, 540.0)]], 880, quadratic_bezier=False)
    # '壁' is dense (6 contours -> high complexity, starts compact 620x740)
    dense_contours = [
        [(190.0, 130.0 + i * 138.0), (810.0, 130.0 + i * 138.0), (810.0, 180.0 + i * 138.0), (190.0, 180.0 + i * 138.0)]
        for i in range(6)
    ]
    g_dense = _contours_to_ttglyph(dense_contours, 880, quadratic_bezier=False)
    # '斗' is sparse (1 simple contour, starts oversized 720x860)
    g_sparse = _contours_to_ttglyph([[(140.0, 70.0), (860.0, 70.0), (860.0, 930.0), (140.0, 930.0)]], 880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni4E00": g_one, "uni58C1": g_dense, "uni6597": g_sparse})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4E00": (1000, 150), "uni58C1": (1000, 210), "uni6597": (1000, 120)})
    fb.setupVerticalMetrics({".notdef": (1000, 0), "uni4E00": (1000, 460), "uni58C1": (1000, 150), "uni6597": (1000, 40)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupVerticalHeader(ascent=500, descent=-500)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    stats = equalize_kai_optical_face(fb.font, "jiuchenggong_oukai")
    assert stats["adjusted"] == 2.0  # '一' skipped; '壁' and '斗' equalized
    glyf = fb.font["glyf"]
    h_one = glyf["uni4E00"].yMax - glyf["uni4E00"].yMin
    s_dense = math.sqrt((glyf["uni58C1"].xMax - glyf["uni58C1"].xMin) * (glyf["uni58C1"].yMax - glyf["uni58C1"].yMin))
    s_sparse = math.sqrt((glyf["uni6597"].xMax - glyf["uni6597"].xMin) * (glyf["uni6597"].yMax - glyf["uni6597"].yMin))
    assert h_one == 80  # flat '一' untouched
    assert s_dense > s_sparse  # 疏小密大: dense multi-stroke glyph fuller than sparse glyph
    assert s_sparse < 735  # oversized sparse glyph tucked in


def test_normalize_glyf_winding_order_fixes_same_sign_counters() -> None:
    """TrueType winding normalizer enforces CW outer shells and CCW interior holes."""
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import _contours_to_ttglyph, normalize_glyf_winding_order

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4F17"])
    fb.setupCharacterMap({0x4F17: "uni4F17"})
    # Deliberately give both outer shell and inner hole the SAME CCW winding in y-up coords
    outer_ccw_ydown = [(200.0, 200.0), (200.0, 700.0), (700.0, 700.0), (700.0, 200.0)]
    hole_cw_ydown = [(350.0, 350.0), (550.0, 350.0), (550.0, 550.0), (350.0, 550.0)]
    gl = _contours_to_ttglyph([outer_ccw_ydown, hole_cw_ydown], 880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni4F17": gl})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4F17": (1000, 200)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    res = normalize_glyf_winding_order(fb.font)
    assert res["glyphs_fixed"] == 1
    assert res["contours_flipped"] >= 1

    # Verify outer ring is now CW (area < 0) and hole is CCW (area > 0)
    glyf = fb.font["glyf"]
    coords, end_pts, _ = glyf["uni4F17"].getCoordinates(glyf)
    areas = []
    start = 0
    for ep in end_pts:
        ring = coords[start:ep + 1]
        start = ep + 1
        a2 = sum(ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1] for i in range(len(ring)))
        areas.append(a2 * 0.5)
    assert areas[0] < 0 and areas[1] > 0


def test_harmonize_kai_stroke_weight_outliers_boosts_thin_and_trims_heavy() -> None:
    """Kai stroke-weight outlier guard rescues faint strokes and trims bloated sparse strokes."""
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import _contours_to_ttglyph, harmonize_kai_stroke_weight_outliers

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni4E8C", "uni6F4D"])
    fb.setupCharacterMap({0x4E8C: "uni4E8C", 0x6F4D: "uni6F4D"})
    # Heavy sparse bar (thickness 100 em -> sw ~ 87 em > max_sw 58)
    g_heavy = _contours_to_ttglyph([[(200.0, 350.0), (800.0, 350.0), (800.0, 450.0), (200.0, 450.0)]], 880, quadratic_bezier=False)
    # Faint thin bar (thickness 14 em -> sw ~ 13.5 em < min_sw 26.5)
    g_thin = _contours_to_ttglyph([[(200.0, 400.0), (800.0, 400.0), (800.0, 414.0), (200.0, 414.0)]], 880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni4E8C": g_heavy, "uni6F4D": g_thin})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni4E8C": (1000, 200), "uni6F4D": (1000, 200)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    res = harmonize_kai_stroke_weight_outliers(fb.font, "jiuchenggong_oukai")
    assert res["boosted"] == 1
    assert res["trimmed"] == 1
    glyf = fb.font["glyf"]
    assert (glyf["uni4E8C"].yMax - glyf["uni4E8C"].yMin) < 100
    assert (glyf["uni6F4D"].yMax - glyf["uni6F4D"].yMin) > 14


def test_audit_font_visual_harmony_and_non_cjk_guard() -> None:
    """Shift-left visual harmony gate catches bad winding & heavy ASCII and passes after harmonization."""
    from fontTools.fontBuilder import FontBuilder
    from mogu.font.builder import (
        _contours_to_ttglyph,
        audit_font_visual_harmony,
        harmonize_non_cjk_stroke_weight,
        normalize_glyf_winding_order,
    )

    fb = FontBuilder(1000, isTTF=True)
    fb.setupGlyphOrder([".notdef", "uni6C38", "A"])
    fb.setupCharacterMap({0x6C38: "uni6C38", 0x0041: "A"})
    # CJK glyph with normal ~36 em stroke weight (CCW outer -> bad winding initially)
    g_cjk = _contours_to_ttglyph([[(200.0, 200.0), (200.0, 238.0), (800.0, 238.0), (800.0, 200.0)]], 880, quadratic_bezier=False)
    # Over-heavy ASCII 'A' bar (~85 em stroke weight > 2x CJK)
    g_asc = _contours_to_ttglyph([[(200.0, 780.0), (800.0, 780.0), (800.0, 880.0), (200.0, 880.0)]], 880, quadratic_bezier=False)
    fb.setupGlyf({".notdef": _contours_to_ttglyph([], 880), "uni6C38": g_cjk, "A": g_asc})
    fb.setupHorizontalMetrics({".notdef": (1000, 0), "uni6C38": (1000, 200), "A": (600, 200)})
    fb.setupHorizontalHeader(ascent=880, descent=-120)
    fb.setupNameTable({"familyName": "Test", "styleName": "Regular"})
    fb.setupOS2()
    fb.setupPost()

    before = audit_font_visual_harmony(fb.font, "jiuchenggong_oukai")
    assert not before["passed"]
    assert before["bad_outer_winding"] == 1
    assert before["ascii_to_cjk_sw_ratio"] > 1.8

    normalize_glyf_winding_order(fb.font)
    res = harmonize_non_cjk_stroke_weight(fb.font, "jiuchenggong_oukai")
    assert res["ascii_trimmed"] == 1
    after = audit_font_visual_harmony(fb.font, "jiuchenggong_oukai")
    assert after["bad_outer_winding"] == 0
    assert after["ascii_to_cjk_sw_ratio"] < before["ascii_to_cjk_sw_ratio"]
