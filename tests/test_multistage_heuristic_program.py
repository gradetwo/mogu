from __future__ import annotations

from mogu.compose.style_program import (
    compile_multistage_style_program,
    extract_clean_radical_bank,
    graft_radical_prototype,
    merge_stage3_master_assets,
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
    assert 0.16 <= priors["recommended_builder_ink_target"] <= 0.20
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
