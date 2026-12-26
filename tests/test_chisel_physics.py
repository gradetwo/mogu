"""Tests for single-blade stone carving (单刀刻石) physics module and outlines.py integration."""

from __future__ import annotations

import copy

import pytest

from mogu.font import (
    ChiselMaterialProfile,
    DecarveBrushProfile,
    apply_chisel_physics_to_glyph_ir,
    decarve_glyph_ir,
    decarve_stroke_ir,
    apply_chisel_physics_to_stroke_ir,
    glyph_ir_to_stroke_polygons,
    measure_chisel_edge_metrics,
    resolve_chisel_profile,
    stroke_ir_to_polygon,
    union_and_validate_polygons,
)
from mogu.font.outlines import fit_quadratic_bezier_contours


def _make_heng_zhe_stroke() -> dict:
    """Typical Kai 横折 (horizontal + 90-degree vertical fold) in em-square [0, 1000]."""
    return {
        "centerline_em": [
            [200.0, 760.0],
            [450.0, 770.0],
            [720.0, 780.0],  # hard fold corner
            [710.0, 520.0],
            [700.0, 220.0],
        ],
        "widths_em": [54.0, 48.0, 62.0, 52.0, 46.0],
        "entry_style": "cang_feng",
        "exit_style": "chui_lu",
        "corner_style": "round",
    }


def _make_yong_glyph_ir() -> dict:
    """Classic 永 character GlyphIR in em-square [0, 1000] (5 canonical strokes)."""
    return {
        "char": "永",
        "glyph_id": "test_kai_yong",
        "script": "kai",
        "strokes": [
            {
                "centerline_em": [[460.0, 895.0], [515.0, 845.0], [555.0, 795.0]],
                "widths_em": [28.0, 52.0, 44.0],
                "entry_style": "lu_feng",
                "exit_style": "hui_feng",
            },
            {
                "centerline_em": [
                    [310.0, 700.0],
                    [420.0, 718.0],
                    [525.0, 735.0],
                    [522.0, 520.0],
                    [518.0, 260.0],
                    [505.0, 125.0],
                    [420.0, 178.0],
                ],
                "widths_em": [46.0, 42.0, 58.0, 54.0, 52.0, 56.0, 24.0],
                "entry_style": "cang_feng",
                "exit_style": "chu_feng",
            },
            {
                "centerline_em": [
                    [195.0, 560.0],
                    [305.0, 576.0],
                    [388.0, 590.0],
                    [320.0, 445.0],
                    [235.0, 315.0],
                    [145.0, 210.0],
                ],
                "widths_em": [44.0, 42.0, 54.0, 48.0, 38.0, 18.0],
                "entry_style": "cang_feng",
                "exit_style": "xuan_zhen",
            },
            {
                "centerline_em": [[785.0, 650.0], [670.0, 565.0], [560.0, 485.0]],
                "widths_em": [48.0, 38.0, 20.0],
                "entry_style": "lu_feng",
                "exit_style": "tapered",
            },
            {
                "centerline_em": [
                    [535.0, 520.0],
                    [635.0, 405.0],
                    [745.0, 285.0],
                    [865.0, 215.0],
                ],
                "widths_em": [34.0, 48.0, 66.0, 24.0],
                "entry_style": "cang_feng",
                "exit_style": "yan_wei",
            },
        ],
    }


def test_chisel_presets_and_non_mutating_transform() -> None:
    for preset_name in ("jiuchenggong_stele", "qingtian_biankuan", "shoushan_soft"):
        prof = ChiselMaterialProfile.preset(preset_name)
        assert prof.name == preset_name
        assert resolve_chisel_profile(preset_name) == prof
        assert resolve_chisel_profile({"preset": preset_name, "brittleness": 0.5}).brittleness == 0.5

    with pytest.raises(ValueError):
        ChiselMaterialProfile.preset("nonexistent_stone")

    orig = _make_heng_zhe_stroke()
    snap = copy.deepcopy(orig)
    carved = apply_chisel_physics_to_stroke_ir(orig, ChiselMaterialProfile.preset("jiuchenggong_stele"))
    assert orig == snap, "apply_chisel_physics_to_stroke_ir must not mutate input"
    assert carved["corner_style"] == "square_chisel"
    assert len(carved.get("corner_pivots") or []) >= 1
    assert carved["tips"]["entry_micro"]["bevel_flatness"] > 0.5


def test_single_blade_steep_vs_bevel_asymmetry_and_chipping_direction() -> None:
    """Positive roll_bias must produce a crisp steep right wall and chipped wider left bevel wall."""
    st = _make_heng_zhe_stroke()
    prof = ChiselMaterialProfile.preset("qingtian_biankuan")
    carved = apply_chisel_physics_to_stroke_ir(st, prof)
    metrics = measure_chisel_edge_metrics(carved)

    assert metrics["width_asymmetry_ratio"] > 1.35, f"expected asymmetric blade wedge: {metrics}"
    assert metrics["left_roughness_em"] > metrics["right_roughness_em"] * 3.0, (
        f"bevel (left) side must carry stone chipping while steep (right) wall stays clean: {metrics}"
    )
    assert metrics["corner_pivot_count"] >= 1.0

    # Negative roll_bias flips steep and bevel sides symmetrically
    flipped_prof = ChiselMaterialProfile(
        name="flipped",
        roll_bias=-prof.roll_bias,
        brittleness=prof.brittleness,
        steep_edge_smoothness=prof.steep_edge_smoothness,
    )
    carved_flip = apply_chisel_physics_to_stroke_ir(st, flipped_prof)
    metrics_flip = measure_chisel_edge_metrics(carved_flip)
    assert metrics_flip["right_roughness_em"] > metrics_flip["left_roughness_em"] * 3.0


def test_chisel_supports_bezier_only_stroke_and_outlines_integration() -> None:
    bez_stroke = {
        "centerline_bezier": [
            {"p0": [180.0, 740.0], "c1": [360.0, 745.0], "c2": [540.0, 755.0], "p1": [740.0, 760.0]},
            {"p0": [740.0, 760.0], "c1": [735.0, 560.0], "c2": [725.0, 380.0], "p1": [715.0, 200.0]},
        ],
        "widths_em": [52.0, 58.0, 48.0],
        "entry_style": "cang_feng",
        "exit_style": "chui_lu",
    }
    poly = stroke_ir_to_polygon(bez_stroke, chisel="jiuchenggong_stele")
    assert len(poly) >= 20


def test_chisel_yong_glyph_passes_union_and_stays_within_ttf_node_budget() -> None:
    """Carved glyph must produce valid non-self-intersecting TTF contours without node explosion."""
    ir = _make_yong_glyph_ir()

    brush_polys = glyph_ir_to_stroke_polygons(ir)
    carved_polys = glyph_ir_to_stroke_polygons(ir, chisel="jiuchenggong_stele")
    biankuan_polys = glyph_ir_to_stroke_polygons(ir, chisel="qingtian_biankuan")

    assert len(brush_polys) == len(carved_polys) == len(biankuan_polys) == 5

    brush_contours, brush_meta = union_and_validate_polygons(brush_polys)
    carved_contours, carved_meta = union_and_validate_polygons(carved_polys)
    biankuan_contours, biankuan_meta = union_and_validate_polygons(biankuan_polys)

    assert len(carved_contours) >= 1 and len(biankuan_contours) >= 1
    # Optical stroke weight must stay within ±20% of original brush area_ratio
    assert 0.80 * brush_meta["area_ratio"] <= carved_meta["area_ratio"] <= 1.20 * brush_meta["area_ratio"]
    assert 0.80 * brush_meta["area_ratio"] <= biankuan_meta["area_ratio"] <= 1.20 * brush_meta["area_ratio"]

    brush_q = fit_quadratic_bezier_contours(brush_contours)
    carved_q = fit_quadratic_bezier_contours(carved_contours)
    brush_nodes = sum(len(r) for r in brush_q)
    carved_nodes = sum(len(r) for r in carved_q)
    # Band-pass chipping must keep TTF quadratic contour node count reasonable (< 3.5x brush)
    assert carved_nodes < max(450, int(brush_nodes * 3.5)), (
        f"TTF node count exploded: carved={carved_nodes} vs brush={brush_nodes}"
    )

    # Full GlyphIR helper preserves metadata and attaches chisel_profile
    carved_doc = apply_chisel_physics_to_glyph_ir(ir, "jiuchenggong_stele")
    assert carved_doc["char"] == "永"
    assert carved_doc["chisel_profile"]["name"] == "jiuchenggong_stele"


def test_decarve_closed_loop_recovers_brush_contour_and_reduces_chipping() -> None:
    """Analytical inverse decarving must strip bevel chipping, relax bevels, and shrink TTF nodes."""
    import numpy as np
    from PIL import Image, ImageDraw

    def _mask(contours, sz: int = 256) -> np.ndarray:
        img = Image.new("L", (sz, sz), 0)
        dr = ImageDraw.Draw(img)
        for ring in contours:
            area = 0.5 * sum(
                ring[i][0] * ring[(i + 1) % len(ring)][1] - ring[(i + 1) % len(ring)][0] * ring[i][1]
                for i in range(len(ring))
            )
            pts = [(x / 1000.0 * sz, (1.0 - y / 1000.0) * sz) for x, y in ring]
            dr.polygon(pts, fill=255 if area >= 0 else 0)
        return np.asarray(img) > 127

    ir = _make_yong_glyph_ir()
    carved = apply_chisel_physics_to_glyph_ir(ir, "qingtian_biankuan")
    snap = copy.deepcopy(carved)
    decarved = decarve_glyph_ir(carved, "decarve_stele")
    assert carved == snap, "decarve_glyph_ir must not mutate input"
    assert decarved["decarve_profile"]["name"] == "decarve_stele"

    # Roughness on beveled main stroke must drop sharply
    m_carved = measure_chisel_edge_metrics(carved["strokes"][1])
    m_decarved = measure_chisel_edge_metrics(decarved["strokes"][1])
    assert m_decarved["left_roughness_em"] < m_carved["left_roughness_em"] * 0.45

    # Closed-loop raster IoU against GT brush must jump substantially
    c_gt, _ = union_and_validate_polygons(glyph_ir_to_stroke_polygons(ir))
    c_carved, _ = union_and_validate_polygons(glyph_ir_to_stroke_polygons(carved))
    c_dec, _ = union_and_validate_polygons(glyph_ir_to_stroke_polygons(decarved))
    m_gt, m_c, m_d = _mask(c_gt), _mask(c_carved), _mask(c_dec)
    iou_before = float(np.count_nonzero(m_gt & m_c)) / max(int(np.count_nonzero(m_gt | m_c)), 1)
    iou_after = float(np.count_nonzero(m_gt & m_d)) / max(int(np.count_nonzero(m_gt | m_d)), 1)
    assert iou_after > iou_before + 0.15, f"expected strong IoU recovery: {iou_before:.3f} -> {iou_after:.3f}"

    # TTF node count must shrink back toward original brush count
    n_carved = sum(len(r) for r in fit_quadratic_bezier_contours(c_carved))
    n_dec = sum(len(r) for r in fit_quadratic_bezier_contours(c_dec))
    assert n_dec < n_carved

    with pytest.raises(ValueError):
        DecarveBrushProfile.preset("unknown_decarve")


def test_decarve_despike_discrete_qiefeng_and_density_guard() -> None:
    """Verify 3-point median despiking, discrete qie_feng softening, and density_guard throttling."""
    import numpy as np
    from mogu.font import resolve_decarve_profile

    # 1. Preset resolution & dict override
    prof = resolve_decarve_profile("decarve_rubbing_font")
    assert prof is not None and prof.name == "decarve_rubbing_font"
    assert prof.restore_corner_style == "round"
    assert resolve_decarve_profile({"preset": "decarve_rubbing_font", "ink_meat_gain": 0.04}).ink_meat_gain == 0.04
    assert resolve_decarve_profile(None) is None

    # 2. Isolated stone-spall spike must be suppressed by 3-point median despike
    spiked_stroke = {
        "centerline_em": [[150.0 + i * 70.0, 500.0] for i in range(11)],
        "width_left_em": [24.0, 24.0, 24.0, 24.0, 24.0, 62.0, 24.0, 24.0, 24.0, 24.0, 24.0],
        "width_right_em": [24.0] * 11,
        "entry_style": "qie_feng",
        "exit_style": "hui_feng",
        "corner_style": "square_chisel",
    }
    dec_despike = decarve_stroke_ir(spiked_stroke, DecarveBrushProfile.preset("decarve_rubbing_font"))
    dec_nodespike = decarve_stroke_ir(
        spiked_stroke,
        resolve_decarve_profile({"preset": "decarve_rubbing_font", "despike": False, "soften_discrete_entry": False}),
    )
    assert max(dec_despike["width_left_em"]) < max(dec_nodespike["width_left_em"]) - 4.0
    # Discrete qie_feng without entry_micro softens to native cang_feng
    assert dec_despike["entry_style"] == "cang_feng"
    assert dec_despike["corner_style"] == "round"
    assert dec_nodespike["entry_style"] == "qie_feng"

    # 3. density_guard must throttle ink_meat_gain on dense multi-stroke glyphs
    def _make_bar(y: float) -> dict:
        return {
            "centerline_em": [[120.0, y], [500.0, y], [880.0, y]],
            "widths_em": [46.0, 46.0, 46.0],
            "entry_style": "cang_feng",
            "exit_style": "hui_feng",
        }

    sparse_ir = {"char": "一", "glyph_id": "sparse_1", "strokes": [_make_bar(500.0)]}
    dense_ir = {
        "char": "鬱",
        "glyph_id": "dense_18",
        "strokes": [_make_bar(80.0 + i * 48.0) for i in range(18)],
    }
    prof_guard = DecarveBrushProfile.preset("decarve_rubbing_font")
    sparse_dec = decarve_glyph_ir(sparse_ir, prof_guard)
    dense_dec = decarve_glyph_ir(dense_ir, prof_guard)
    sparse_mean_w = float(np.mean(sparse_dec["strokes"][0]["width_left_em"]))
    dense_mean_w = float(np.mean(dense_dec["strokes"][0]["width_left_em"]))
    assert dense_mean_w < sparse_mean_w, (
        f"density_guard should throttle ink_meat_gain on dense glyph: dense={dense_mean_w:.3f} vs sparse={sparse_mean_w:.3f}"
    )


def test_build_ttf_font_chisel_and_decarve_switches_and_cache_isolation(tmp_cfg, tmp_path) -> None:
    """End-to-end build_ttf_font must support chisel/decarve, isolate outline cache keys, and record manifest metadata."""
    import json
    from fontTools.ttLib import TTFont
    from mogu.font.builder import build_ttf_font

    cfg = tmp_cfg
    shared_cache = tmp_path / "shared_outline_cache"
    ir = _make_yong_glyph_ir()

    res_base = build_ttf_font(
        cfg,
        master_id="test_kai",
        glyph_irs=[ir],
        build_id="b_base",
        outline_cache_dir=shared_cache,
    )
    res_chisel = build_ttf_font(
        cfg,
        master_id="test_kai",
        glyph_irs=[ir],
        build_id="b_chisel",
        outline_cache_dir=shared_cache,
        chisel="jiuchenggong_stele",
    )
    res_decarve = build_ttf_font(
        cfg,
        master_id="test_kai",
        glyph_irs=[ir],
        build_id="b_decarve",
        outline_cache_dir=shared_cache,
        decarve="decarve_rubbing_font",
    )
    res_decarve_cached = build_ttf_font(
        cfg,
        master_id="test_kai",
        glyph_irs=[ir],
        build_id="b_decarve_2",
        outline_cache_dir=shared_cache,
        decarve="decarve_rubbing_font",
    )

    assert res_base.compiled_count == 1
    assert res_chisel.compiled_count == 1
    assert res_decarve.compiled_count == 1
    # Distinct modes must NOT collide in shared outline cache
    assert res_chisel.cache_hits == 0
    assert res_decarve.cache_hits == 0
    # Re-running the same decarve preset MUST hit the cache
    assert res_decarve_cached.cache_hits == 1

    # Distinct modes produce distinct TTF binaries
    assert res_base.ttf_sha256 != res_chisel.ttf_sha256
    assert res_base.ttf_sha256 != res_decarve.ttf_sha256
    assert res_chisel.ttf_sha256 != res_decarve.ttf_sha256

    # Valid TTFs & manifest metadata
    for res, exp_ch, exp_dc in (
        (res_base, None, None),
        (res_chisel, "jiuchenggong_stele", None),
        (res_decarve, None, "decarve_rubbing_font"),
    ):
        tt = TTFont(str(res.ttf_path))
        assert ord("永") in tt.getBestCmap()
        tt.close()
        m = json.loads(res.manifest_path.read_text(encoding="utf-8"))
        assert (m["chisel_profile"]["name"] if m["chisel_profile"] else None) == exp_ch
        assert (m["decarve_profile"]["name"] if m["decarve_profile"] else None) == exp_dc


def test_cli_pipeline_font_parses_chisel_and_decarve_flags() -> None:
    """CLI `mogu pipeline font` must accept --chisel and --decarve flags."""
    from mogu.cli import build_parser

    parser = build_parser()
    args_default = parser.parse_args(["pipeline", "font", "--master", "jiuchenggong"])
    assert args_default.chisel is None
    assert args_default.decarve is None

    args_flags = parser.parse_args([
        "pipeline", "font",
        "--master", "jiuchenggong",
        "--chisel", "jiuchenggong_stele",
        "--decarve", "decarve_rubbing_font",
    ])
    assert args_flags.chisel == "jiuchenggong_stele"
    assert args_flags.decarve == "decarve_rubbing_font"


def test_decarve_preserves_fold_corner_dwell_while_despiking_straight_spalls() -> None:
    """90-degree fold corner dwell thickening must survive despike/smoothing while straight-segment spalls are killed."""
    from mogu.font import resolve_decarve_profile

    stroke = {
        "centerline_em": [
            [150.0, 760.0],
            [280.0, 760.0],
            [410.0, 760.0],  # idx 2: straight-segment stone-spall spike
            [540.0, 760.0],
            [700.0, 760.0],  # idx 4: 90-degree fold corner with genuine brush dwell
            [700.0, 610.0],
            [700.0, 460.0],
            [700.0, 310.0],
        ],
        "width_left_em":  [22.0, 22.0, 56.0, 22.0, 44.0, 22.0, 22.0, 22.0],
        "width_right_em": [22.0, 22.0, 22.0, 22.0, 44.0, 22.0, 22.0, 22.0],
        "entry_style": "cang_feng",
        "exit_style": "chui_lu",
    }
    dec_protected = decarve_stroke_ir(stroke, "decarve_rubbing_font")
    dec_unprotected = decarve_stroke_ir(
        stroke,
        resolve_decarve_profile("decarve_rubbing_font:preserve_corner_dwell=false"),
    )
    # Straight-segment stone spall (idx 2) is killed in both modes
    assert dec_protected["width_left_em"][2] < 32.0
    # 90-degree fold corner dwell (idx 4) is preserved much better when corner protection is on
    assert dec_protected["width_left_em"][4] > dec_unprotected["width_left_em"][4] + 8.0


def test_decarve_skips_l1_skeletons_and_gates_clean_ink_glyphs() -> None:
    """L1 category skeletons must be skipped by decarve by default, and ultra-clean ink glyphs get adaptive gating."""
    from mogu.font import is_l1_skeleton_glyph_ir

    l1_ir = {
        "char": "永",
        "glyph_id": "category_kai/skeleton/永/deadbeef",
        "source": {"dataset_id": "l1_category_skeleton"},
        "provenance": {"provenance_grade": "synthetic", "generated_from": "mogu_l1_category_skeleton"},
        "strokes": [
            {
                "centerline_em": [[200.0, 500.0], [500.0, 500.0], [800.0, 500.0]],
                "width_left_em": [25.0, 25.0, 25.0],
                "width_right_em": [25.0, 25.0, 25.0],
            }
        ],
    }
    assert is_l1_skeleton_glyph_ir(l1_ir)
    dec_skip = decarve_glyph_ir(l1_ir, "decarve_rubbing_font")
    assert dec_skip["decarve_profile"]["skipped_reason"] == "l1_category_skeleton"
    assert dec_skip["strokes"][0]["width_left_em"] == [25.0, 25.0, 25.0]

    # Explicit override skip_l1_skeletons=false still works
    dec_force = decarve_glyph_ir(l1_ir, "decarve_rubbing_font:skip_l1_skeletons=false")
    assert "skipped_reason" not in dec_force["decarve_profile"]

    # Ultra-clean non-skeleton ink glyph (0 roughness) triggers adaptive roughness gate
    clean_ink_ir = {
        "char": "一",
        "glyph_id": "authentic_clean_1",
        "strokes": [
            {
                "centerline_em": [[150.0, 500.0], [400.0, 500.0], [650.0, 500.0], [850.0, 500.0]],
                "width_left_em": [24.0, 24.0, 24.0, 24.0],
                "width_right_em": [24.0, 24.0, 24.0, 24.0],
            }
        ],
    }
    dec_clean = decarve_glyph_ir(clean_ink_ir, "decarve_rubbing_font")
    assert dec_clean["decarve_profile"]["effective_smooth_scale"] <= 0.25


def test_profile_override_spec_fail_fast_and_ink_recording_sync(tmp_cfg, tmp_repo, tmp_path) -> None:
    """Verify preset:k=v / JSON overrides, run_font_pipeline fail-fast validation, and _export_ink_artifacts sync."""
    import json
    from mogu.font import resolve_decarve_profile
    from mogu.orchestrator.pipelines import _export_ink_artifacts, run_font_pipeline

    # 1. Inline preset:k=v and JSON spec parsing
    p1 = resolve_decarve_profile("decarve_rubbing_font:ink_meat_gain=0.03,despike=false")
    assert p1 is not None and p1.ink_meat_gain == 0.03 and p1.despike is False
    p2 = resolve_chisel_profile('{"preset": "jiuchenggong_stele", "brittleness": 0.42}')
    assert p2 is not None and p2.brittleness == 0.42

    with pytest.raises(ValueError, match="Unknown profile override"):
        resolve_decarve_profile("decarve_rubbing_font:nonexistent_param=1")

    # 2. run_font_pipeline must fail fast on invalid preset before querying DB
    with pytest.raises(ValueError, match="Unknown decarve profile preset"):
        run_font_pipeline(tmp_cfg, tmp_repo, master_id="missing_master", decarve="typo_preset")

    # 3. _export_ink_artifacts must apply decarve to exported Hanmo recordings
    spiky_ir = {
        "char": "一",
        "glyph_id": "rubbing_yi",
        "strokes": [
            {
                "centerline_em": [[150.0 + i * 70.0, 500.0] for i in range(11)],
                "width_left_em": [24.0, 24.0, 24.0, 24.0, 24.0, 62.0, 24.0, 24.0, 24.0, 24.0, 24.0],
                "width_right_em": [24.0] * 11,
            }
        ],
    }
    b_raw = tmp_path / "b_raw"
    b_dec = tmp_path / "b_dec"
    b_raw.mkdir()
    b_dec.mkdir()
    (b_raw / "manifest.json").write_text("{}", encoding="utf-8")
    (b_dec / "manifest.json").write_text("{}", encoding="utf-8")

    _export_ink_artifacts(b_raw, b_raw / "manifest.json", [spiky_ir], {}, export_recordings=True, export_bare_ink=False)
    _export_ink_artifacts(
        b_dec, b_dec / "manifest.json", [spiky_ir], {},
        export_recordings=True, export_bare_ink=False, decarve="decarve_rubbing_font",
    )
    rec_raw = json.loads((b_raw / "ink_recordings" / "u4e00.recording.json").read_text(encoding="utf-8"))
    rec_dec = json.loads((b_dec / "ink_recordings" / "u4e00.recording.json").read_text(encoding="utf-8"))
    assert rec_raw != rec_dec


def test_union_shapely_fallback_recovers_when_pathops_resolve_fails(monkeypatch) -> None:
    """When Skia pathops.OpBuilder.resolve() fails (e.g. collinear seal loops), union must fall back cleanly to Shapely."""
    import pathops
    from mogu.font.union import union_and_validate_polygons

    orig_builder = pathops.OpBuilder

    class _FailingBuilder:
        def add(self, *args, **kwargs):
            return None

        def resolve(self):
            raise RuntimeError("operation did not succeed")

    monkeypatch.setattr(pathops, "OpBuilder", _FailingBuilder)
    try:
        polys = glyph_ir_to_stroke_polygons(_make_yong_glyph_ir())
        contours, stats = union_and_validate_polygons(polys)
        assert len(contours) >= 1
        assert stats["area_ratio"] > 0.05
    finally:
        monkeypatch.setattr(pathops, "OpBuilder", orig_builder)
