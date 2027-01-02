"""Regression tests for r33 font/L1 quality fixes (2027-01-02)."""

from __future__ import annotations

import json

from fontTools.ttLib import TTFont as FTTFont

from mogu.font.yanshi_qa import _select_chars
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.skeleton_quality import (
    has_placeholder_template_hit,
    is_degenerate_skeleton_strokes,
    is_placeholder_radical,
    skeleton_row_quality_issue,
)


def _canon_em_strokes(ch: str, dx: float = 0.0, dy: float = 0.0) -> list[dict]:
    out = []
    for st in canonical_skeleton_strokes(ch) or []:
        pts = st.get("centerline_mean_em") or st.get("centerline_em") or []
        if not pts:
            continue
        w = float(st.get("width_mean_em") or 32.0)
        out.append({
            "kind": st.get("kind", "heng"),
            "centerline_em": [[float(p[0]) + dx, float(p[1]) + dy] for p in pts],
            "widths_em": [w] * len(pts),
        })
    return out


def _tiny_skeleton_ir(ch: str, *, issue: str | None = None, width: float = 34.0) -> dict:
    """Four tiny scattered fragments plus a long stroke (healthy baseline)."""
    return {
        "glyph_id": f"bad_{ord(ch):04X}",
        "char": ch,
        "script": "cursive",
        "strokes": [
            {"kind": "pie", "centerline_em": [[120, 160], [130, 190]], "widths_em": [width] * 2},
            {"kind": "na", "centerline_em": [[430, 120], [440, 150]], "widths_em": [width] * 2},
            {"kind": "pie", "centerline_em": [[100, 380], [110, 410]], "widths_em": [width] * 2},
            {"kind": "na", "centerline_em": [[780, 760], [800, 790]], "widths_em": [width] * 2},
        ],
        "provenance": {
            "generated_from": "mogu_l1_category_skeleton",
            "skeleton_source": "l1_skeleton",
            "generation_tier": "tier3_l1_stylefit",
            **({"skeleton_quality_issue": issue} if issue else {}),
        },
    }


def test_skeleton_geometry_flags_scattered_fragments_but_keeps_sane_sparse_shapes() -> None:
    bad = _tiny_skeleton_ir("犭")["strokes"]
    assert is_degenerate_skeleton_strokes(bad) is True

    one = [{"kind": "heng", "centerline_em": [[100, 500], [900, 500]], "widths_em": [60, 60]}]
    assert is_degenerate_skeleton_strokes(one) is False
    cross = [
        {"kind": "heng", "centerline_em": [[100, 500], [900, 500]], "widths_em": [50, 50]},
        {"kind": "shu", "centerline_em": [[500, 100], [500, 900]], "widths_em": [50, 50]},
    ]
    assert is_degenerate_skeleton_strokes(cross) is False


def test_placeholder_template_hit_marks_running_fei_row() -> None:
    row = {
        "char": "飞",
        "source": "assembled",
        "strokes": [
            {"centerline_em": [[100, 150], [900, 150]]},
            {"centerline_em": [[100, 400], [900, 400]]},
        ],
        "evidence": {"template_hits": [{"radical": "{24}", "source_char": "艮"}]},
    }
    assert is_placeholder_radical("{24}") is True
    assert is_placeholder_radical("犭") is False
    assert has_placeholder_template_hit(row) is True
    assert skeleton_row_quality_issue(row) == "placeholder_component_template"
    # Observed rows stay untouched; synthetic degenerate rows are flagged.
    bad = _tiny_skeleton_ir("犭")
    bad["source"] = "assembled"
    assert skeleton_row_quality_issue(bad) == "degenerate_skeleton_geometry"
    obs = dict(bad, source="observed")
    assert skeleton_row_quality_issue(obs) is None


def test_placeholder_component_template_is_never_reused() -> None:
    from mogu.stats.category import _synthesize_component_template, should_replace_with_canonical_script

    tpl = {
        "radical": "{24}",
        "component_slot_name": "right",
        "structure_op": "⿰",
        "stroke_count": 3,
        "weight": 1.0,
        "confidence": 0.9,
        "char": "艮",
        "stroke_kinds": ["heng", "shu", "na"],
        "centerlines_norm": [[[0.1, 0.2], [0.8, 0.2]], [[0.8, 0.2], [0.8, 0.9]], [[0.1, 0.2], [0.7, 0.9]]],
        "centerlines": [[[100, 200], [800, 200]], [[800, 200], [800, 900]], [[100, 200], [700, 900]]],
        "widths_em": [40, 40, 40],
        "widths_norm": [0.04, 0.04, 0.04],
        "bbox_em": [0.0, 0.0, 1000.0, 1000.0],
    }
    res = _synthesize_component_template(
        "{24}", "right", "⿰", [500.0, 100.0, 920.0, 900.0], 1,
        {"飞": {"stroke_count": 3, "structure_op": "⿰", "components": []}},
        {"{24}": [tpl]},
    )
    assert res is None
    # Full template coverage no longer bypasses canonical replacement if geometry collapsed.
    assert should_replace_with_canonical_script(
        "cursive", "assembled", explicit_ok=True, count_diff=0, d64=0.8,
        aggregation_coverage=1.0, has_fallback_components=False,
        template_coverage=1.0, degenerate_geometry=True,
    ) is True
    assert should_replace_with_canonical_script(
        "cursive", "assembled", explicit_ok=True, count_diff=0, d64=0.8,
        aggregation_coverage=1.0, has_fallback_components=False,
        template_coverage=1.0, degenerate_geometry=False,
    ) is False


def test_builder_demotes_degenerate_l1_skeleton_to_clean_canonical(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    bad = _tiny_skeleton_ir("犭", issue="degenerate_skeleton_geometry")
    cfg = load_config(root_override=tmp_path / "degenerate")
    res = build_ttf_font(
        cfg,
        master_id="m_d3ef2b3f52fe_cursive",
        glyph_irs=[bad],
        fallback_glyph_irs={"犭": bad},
        build_id="degen_test",
        charset="犭",
        script="cursive",
    )
    assert res.compiled_count == 1
    man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert (man.get("candidate_guard_stats") or {}).get("degenerate_skeleton_downgraded", 0) >= 1
    fbs = man.get("fallback_glyphs") or []
    assert fbs and fbs[0].get("fallback_source") != "l1_skeleton"


def test_builder_keeps_observed_authentic_non_kai_glyph_against_explicit_chamfer(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_chamfer_distance

    shifted = _canon_em_strokes("永", dx=60.0, dy=-40.0)
    assert shifted
    assert (canonical_chamfer_distance("永", shifted) or 0.0) > 0.01
    wild_obs = {
        "glyph_id": "obs_yong",
        "char": "永",
        "strokes": shifted,
        "provenance": {"generation_tier": "tier1_authentic", "provenance_grade": "calligraphy_observed"},
    }
    canon_ir = {"glyph_id": "canon_yong", "char": "永", "strokes": _canon_em_strokes("永"),
                "provenance": {"canonical_fallback": True}}
    prog = {"multistage_priors": {"recommended_builder_ink_target": 0.195, "recommended_chamfer_max": 0.01}}
    cfg = load_config(root_override=tmp_path / "obs_guard")
    res = build_ttf_font(
        cfg,
        master_id="m_58137f9e5e82_running",
        glyph_irs=[wild_obs],
        fallback_glyph_irs={"永": canon_ir},
        style_program=prog,
        build_id="obs_chamfer_test",
        charset="永",
        script="running",
    )
    man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    # Observed authentic glyph is not chamfer-downgraded, even with an explicit profile.
    assert (man.get("candidate_guard_stats") or {}).get("chamfer_legibility_downgraded", 0) == 0
    assert not (man.get("fallback_glyphs") or [])


def test_builder_non_kai_default_does_not_chamfer_downgrade_running_l1(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.stats.canonical_medians import canonical_chamfer_distance

    shifted = _canon_em_strokes("永", dx=110.0, dy=-45.0)
    # Divergence must exceed the old running default 1.48 for this to be a real regression.
    assert (canonical_chamfer_distance("永", shifted) or 0.0) > 1.48
    drifted = {
        "glyph_id": "running_yong",
        "char": "永",
        "strokes": shifted,
        "provenance": {"generated_from": "mogu_l1_category_skeleton", "generation_tier": "tier3_l1_stylefit"},
    }
    canon_ir = {"glyph_id": "canon_yong", "char": "永", "strokes": _canon_em_strokes("永"),
                "provenance": {"canonical_fallback": True}}
    cfg = load_config(root_override=tmp_path / "running_default")
    res = build_ttf_font(
        cfg,
        master_id="m_58137f9e5e82_running",
        glyph_irs=[drifted],
        fallback_glyph_irs={"永": canon_ir},
        build_id="run_default_test",
        charset="永",
        script="running",
    )
    man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert (man.get("candidate_guard_stats") or {}).get("chamfer_legibility_downgraded", 0) == 0
    assert not (man.get("fallback_glyphs") or [])


def test_seal_and_clerical_single_stroke_keeps_heavy_body(tmp_path) -> None:
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    one_ir = {
        "glyph_id": "one_stroke",
        "char": "一",
        "strokes": [{"kind": "heng", "centerline_em": [[100, 500], [900, 500]], "widths_em": [60, 60]}],
    }
    heights = {}
    for sc in ("seal", "clerical"):
        cfg = load_config(root_override=tmp_path / f"ink_{sc}")
        res = build_ttf_font(
            cfg,
            master_id=f"m_test_{sc}",
            glyph_irs=[dict(one_ir)],
            fallback_glyph_irs={},
            build_id=f"one_{sc}",
            charset="一",
            script=sc,
        )
        tt = FTTFont(str(res.ttf_path))
        try:
            glyph = tt["glyf"][tt.getBestCmap()[ord("一")]]
            heights[sc] = int(glyph.yMax - glyph.yMin)
        finally:
            tt.close()
    assert heights["seal"] >= 85, heights
    assert heights["clerical"] >= 85, heights


def test_fallback_style_transfer_collision_is_rejected_and_raw_outlines_stay_distinct(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.font.coverage import detect_near_duplicate_glyphs

    def mk(ch: str) -> dict:
        # Distinct fallback inputs; provenance issue forces canonical fallback path.
        return {
            "glyph_id": f"in_{ord(ch):04X}",
            "char": ch,
            "strokes": _canon_em_strokes(ch),
            "provenance": {
                "generated_from": "mogu_l1_category_skeleton",
                "skeleton_source": "l1_skeleton",
                "skeleton_quality_issue": "placeholder_component_template",
            },
        }

    shared_styled = {
        "glyph_id": "shared_yong",
        "char": "永",
        "strokes": _canon_em_strokes("永"),
    }

    def fake_style_transfer(_ir, _ch, _tier):
        return shared_styled

    cfg = load_config(root_override=tmp_path / "dup_fb")
    res = build_ttf_font(
        cfg,
        master_id="m_ea59ef3074ee_clerical",
        glyph_irs=[mk("菇"), mk("菰")],
        fallback_glyph_irs={"菇": mk("菇"), "菰": mk("菰")},
        style_transfer_fn=fake_style_transfer,
        build_id="dup_fb_test",
        charset="菇菰",
        script="clerical",
    )
    assert res.compiled_count == 2
    man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    st = man.get("fallback_style_transfer_stats") or {}
    assert st.get("style_transfer_duplicate_rejected", 0) >= 1
    rep = detect_near_duplicate_glyphs(res.ttf_path, chars=["菇", "菰"])
    assert rep.get("near_duplicate_pairs") == [], rep
    assert rep.get("exact_groups") == [], rep
    # Raw outlines remain byte-distinct.
    tt = FTTFont(str(res.ttf_path))
    try:
        cmap = tt.getBestCmap()
        c1 = list(tt["glyf"][cmap[ord("菇")]].getCoordinates(tt["glyf"])[0])
        c2 = list(tt["glyf"][cmap[ord("菰")]].getCoordinates(tt["glyf"])[0])
        assert c1 != c2
    finally:
        tt.close()


def test_yanshi_qa_auto_selection_samples_only_cjk_ideographs(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    glyph_irs = []
    for ch in "永国水":
        glyph_irs.append({
            "glyph_id": f"t_{ord(ch):04X}",
            "char": ch,
            "strokes": [
                {"kind": "heng", "centerline_em": [[100, 300], [900, 300]], "widths_em": [50, 50]},
                {"kind": "shu", "centerline_em": [[500, 100], [500, 900]], "widths_em": [50, 50]},
            ],
        })
    cfg = load_config(root_override=tmp_path / "yqa")
    res = build_ttf_font(
        cfg,
        master_id="m_6b31ef77bbba_kai",
        glyph_irs=glyph_irs,
        fallback_glyph_irs={},
        build_id="yqa_test",
        charset="永国水",
        script="kai",
    )
    picked = _select_chars(res.ttf_path, None, 3)
    assert picked == ["国", "水", "永"] or (picked and all(0x3400 <= ord(c) <= 0x9FFF for c in picked))
    assert "!" not in picked and "･" not in picked
    explicit = _select_chars(res.ttf_path, ["!", "永"], 2)
    assert explicit == ["!", "永"]


def test_primary_duplicate_outline_uses_distinct_collision_fallback_not_nudge(tmp_path) -> None:
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font
    from mogu.font.coverage import detect_near_duplicate_glyphs

    shared = _canon_em_strokes("菇")
    assert shared
    ir_a = {"glyph_id": "src_gu", "char": "菇", "strokes": shared}
    ir_b = {"glyph_id": "src_gu2", "char": "菰", "strokes": [dict(s) for s in shared]}
    cfg = load_config(root_override=tmp_path / "dup_primary")
    res = build_ttf_font(
        cfg,
        master_id="m_ea59ef3074ee_clerical",
        glyph_irs=[ir_a, ir_b],
        fallback_glyph_irs={},
        build_id="dup_primary_test",
        charset="菇菰",
        script="clerical",
    )
    assert res.compiled_count == 2
    man = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    warnings = man.get("warnings") or []
    assert not any("duplicate_outline_nudged" in w for w in warnings), warnings
    repaired = (man.get("candidate_guard_stats") or {}).get("duplicate_outline_fallback_repaired", 0) >= 1
    replaced = any(
        str(fg.get("char")) == "菰"
        and any(str(err.get("reason", "")).startswith("duplicate_outline_of:") for err in (fg.get("primary_errors") or []))
        for fg in (man.get("fallback_glyphs") or [])
    )
    assert repaired or replaced, (warnings, man.get("fallback_glyphs"))
    if repaired:
        assert any("duplicate_outline_repaired" in w for w in warnings)
    rep = detect_near_duplicate_glyphs(res.ttf_path, chars=["菇", "菰"])
    assert rep.get("near_duplicate_pairs") == [], rep
    assert rep.get("exact_groups") == [], rep
