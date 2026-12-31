"""r24 regression tests: full-chain prior consumption audit fixes."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from mogu.compose.request_builder import convert_mogu_style_pack_to_yanshi_ir
from mogu.config import load_config
from mogu.font.brush_prior import (
    _arc_chord_ratio_of,
    _bow_centerline_to_arc_ratio,
    _curvature_prior_sign,
    apply_brush_prior_to_glyph_irs,
)
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.script_grammar import apply_script_geometry_grammar, profile_from_style_pack


def _tmp_cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def _mean_stat(v: float, n: int = 10) -> dict:
    return {"median": v, "mad": 0.01, "n": n, "n_eff": float(n)}


def test_script_geometry_consumes_measured_zhonggong_and_tilt() -> None:
    strokes = canonical_skeleton_strokes("永", width_scale=0.9)
    assert strokes and len(strokes) >= 2
    pts0 = [p for st in strokes for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])]
    xs = [p[0] for p in pts0]
    ys = [p[1] for p in pts0]
    aspect0 = (max(xs) - min(xs)) / max(1.0, max(ys) - min(ys))
    # target aspect == current aspect so only the new zhonggong/tilt priors can act
    pack = {
        "style_tokens": {
            "global": {
                "aspect_ratio": _mean_stat(aspect0),
                "zhonggong_ratio": _mean_stat(0.78),
            },
            "by_stroke_kind": {},
        },
        "posture_cage": {"global_tilt_deg": 6.0, "sample_count": 12},
    }
    prof = profile_from_style_pack(pack, "kai")
    assert prof.get("zhonggong_measured") is True
    assert prof.get("tilt_deg") == 6.0
    rec = {
        "char": "永",
        "script": "kai",
        "source": "assembled",
        "strokes": copy.deepcopy(strokes),
        "layout": {},
        "evidence": {},
    }
    before_y = [[p[1] for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])] for st in rec["strokes"]]
    out = apply_script_geometry_grammar(rec, profile=prof, force=True)
    gram = out["evidence"]["script_grammar"]
    assert gram.get("zhonggong_gamma") is not None
    assert gram["zhonggong_after"] > gram["zhonggong_before"]
    assert gram.get("tilt_deg") == 6.0
    after_y = [[p[1] for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])] for st in out["strokes"]]
    assert after_y != before_y
    # default/static profile must NOT trigger the measured-only warp
    rec2 = {
        "char": "永", "script": "kai", "source": "assembled",
        "strokes": copy.deepcopy(strokes), "layout": {}, "evidence": {},
    }
    out2 = apply_script_geometry_grammar(rec2, force=True)
    assert "zhonggong_gamma" not in out2["evidence"]["script_grammar"]
    # raw L1 pass disables per-glyph aspect forcing (preserves natural wide/tall
    # proportions) while still consuming measured zhonggong + tilt priors
    pack_wide = copy.deepcopy(pack)
    pack_wide["style_tokens"]["global"]["aspect_ratio"] = _mean_stat(aspect0 * 1.5)
    prof_wide = profile_from_style_pack(pack_wide, "kai")
    rec3 = {
        "char": "永", "script": "kai", "source": "assembled",
        "strokes": copy.deepcopy(strokes), "layout": {}, "evidence": {},
    }
    out3 = apply_script_geometry_grammar(rec3, profile=prof_wide, force=True, apply_aspect_force=False)
    gram3 = out3["evidence"]["script_grammar"]
    assert abs(gram3["aspect_after"] - gram3["aspect_before"]) < 1e-3
    assert gram3.get("tilt_deg") == 6.0
    assert gram3.get("zhonggong_gamma") is not None


def test_shoujin_raw_l1_geometry_keeps_measured_body_weight() -> None:
    strokes = canonical_skeleton_strokes("天", width_scale=0.9)
    # Shoujin L1 skeletons already carry measured thin body weights (~24 UPM),
    # unlike canonical MakeMeAHanzi skeletons (~70 UPM) that need the 0.46 scale.
    for st in strokes:
        st["width_mean_em"] = 24.0
    prof = {"script": "shoujin", "aspect_target": 0.943, "width_scale": 0.46, "center_pull": 0.0}
    rec_keep = {"char": "天", "script": "shoujin", "source": "assembled", "strokes": copy.deepcopy(strokes), "layout": {}, "evidence": {}}
    out_keep = apply_script_geometry_grammar(rec_keep, profile=prof, force=True, apply_script_width_scale=False)
    w_keep = out_keep["strokes"][0].get("width_mean_em")
    assert w_keep is not None and 18.0 <= w_keep <= 30.0
    rec_scale = {"char": "天", "script": "shoujin", "source": "assembled", "strokes": copy.deepcopy(strokes), "layout": {}, "evidence": {}}
    out_scale = apply_script_geometry_grammar(rec_scale, profile=prof, force=True)
    w_scale = out_scale["strokes"][0].get("width_mean_em")
    assert w_scale is not None and w_scale < 15.0


def test_script_geometry_consumes_measured_optical_centroid() -> None:
    strokes = canonical_skeleton_strokes("永", width_scale=0.9)
    pts0 = [p for st in strokes for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])]
    xs = [p[0] for p in pts0]
    ys = [p[1] for p in pts0]
    aspect0 = (max(xs) - min(xs)) / max(1.0, max(ys) - min(ys))

    def _profile_with_centroid(oc):
        pack = {
            "style_tokens": {
                "global": {
                    "aspect_ratio": _mean_stat(aspect0),
                    "zhonggong_ratio": _mean_stat(0.5),
                    "optical_centroid": {"median": oc, "n": 8},
                },
                "by_stroke_kind": {},
            },
            "posture_cage": {"global_tilt_deg": 0.0, "sample_count": 1},
        }
        return profile_from_style_pack(pack, "kai")

    prof = _profile_with_centroid([380.0, 440.0])
    assert prof.get("optical_centroid_measured") is True
    assert prof.get("optical_centroid") == [380.0, 440.0]
    # normalized 0..1 coordinates are accepted and converted to em
    prof_norm = _profile_with_centroid([0.38, 0.44])
    assert prof_norm.get("optical_centroid") == [380.0, 440.0]

    rec = {
        "char": "永", "script": "kai", "source": "assembled",
        "strokes": copy.deepcopy(strokes), "layout": {}, "evidence": {},
    }
    before = copy.deepcopy(rec["strokes"])
    out = apply_script_geometry_grammar(rec, profile=prof, force=True, apply_aspect_force=False)
    gram = out["evidence"]["script_grammar"]
    assert gram.get("optical_centroid_gamma") is not None
    assert gram["optical_centroid_xy_after"][0] < gram["optical_centroid_xy_before"][0]
    assert gram["optical_centroid_xy_after"][1] < gram["optical_centroid_xy_before"][1]
    p_before = [p for st in before for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])]
    p_after = [p for st in out["strokes"] for p in (st.get("centerline_mean_em") or st.get("centerline_em") or [])]
    # bbox extremes preserved by the bbox-anchored power warp
    assert abs(min(p[0] for p in p_after) - min(p[0] for p in p_before)) < 0.05
    assert abs(max(p[0] for p in p_after) - max(p[0] for p in p_before)) < 0.05
    assert abs(min(p[1] for p in p_after) - min(p[1] for p in p_before)) < 0.05
    assert abs(max(p[1] for p in p_after) - max(p[1] for p in p_before)) < 0.05


def test_request_builder_prefers_per_kind_style_and_uses_physics_material() -> None:
    pack = {
        "created_from": {"glyph_count": 10},
        "material": {"median": {}, "distribution": {}, "n_eff": 0.0},
        "style_tokens": {
            "global": {},
            "by_stroke_kind": {
                "heng": {
                    "n": 10,
                    "entry_style": {"lufeng": 0.9},
                    "exit_style": {"chufeng": 0.8},
                    "corner_style": {"square_chisel": 1.0},
                    "nib_angle_deg": {**_mean_stat(30.0), "identified_rate": 1.0},
                    "nib_ar": {**_mean_stat(0.65), "identified_rate": 1.0},
                },
                "shu": {
                    "n": 10,
                    "width_mean_em": _mean_stat(80.0),
                },
            },
        },
    }
    physics = {
        "styles": {
            "entry": {"cangfeng": {"ratio": 1.0, "count": 20}},
            "exit": {"huifeng": {"ratio": 1.0, "count": 20}},
            "corner": {"round": {"ratio": 1.0, "count": 20}},
        },
        "material": {
            "nib_angle_deg": _mean_stat(31.5, 8),
            "nib_ar": _mean_stat(0.62, 8),
            "water_load": _mean_stat(0.52, 8),
            "dry_edge_crispness": _mean_stat(0.33, 8),
            "tip_ink": _mean_stat(0.91, 8),
            "belly_ink": _mean_stat(0.73, 8),
            "size_scale": _mean_stat(1.2, 8),
            "side_brush_ratio": _mean_stat(0.25, 8),
            "brush_names": {"langhao": {"ratio": 0.9, "count": 8}},
        },
    }
    y = convert_mogu_style_pack_to_yanshi_ir(pack, master_id="m", script="kai", physics_prior=physics)
    assert y is not None
    heng = y["stroke_kind_distributions"]["heng"]
    # kind-specific L2 styles must win over the global physics dominant label
    assert heng["dominant_entry_style"] == "lufeng"
    assert heng["dominant_exit_style"] == "chufeng"
    assert heng["dominant_corner_style"] == "square_chisel"
    # absent per-kind token falls back to physics
    shu = y["stroke_kind_distributions"]["shu"]
    assert shu["dominant_entry_style"] == "cangfeng"
    assert shu["dominant_exit_style"] == "huifeng"
    # empty style-pack material.median falls back to measured physics material
    mat = y["material"]
    assert mat["fitted_material"]["water_load"] == 0.52
    assert mat["fitted_material"]["tip_ink"] == 0.91
    assert mat["fitted_material"]["size_scale"] == 1.2
    assert mat["side_brush_ratio"] >= 0.25
    assert mat["fitted_nib_angle_deg"] == 31.5
    assert mat["fitted_nib_ar"] == 0.62
    assert mat["confidence"] > 0.0


def test_brush_prior_consumes_arch_bowing_outward_inward_direction() -> None:
    def _prior(arch: float) -> dict:
        return {
            "schema_version": "mogu-brush-prior/test",
            "script": "kai",
            "arch_bowing": arch,
            "dryness_mean": 0.0,
            "by_kind": {
                "shu": {
                    "n": 10,
                    "width_mean_em": 24.0,
                    "entry_style": "cangfeng",
                    "exit_style": "huifeng",
                    "logw": [0.0] * 5,
                    "asym": [0.0] * 5,
                    "arc_chord_ratio": 1.10,
                    "curv": [],
                }
            },
        }

    def _ir_pair() -> dict:
        def _vertical(x: float) -> dict:
            return {
                "index": 0, "kind": "shu",
                "centerline_em": [[x, 100.0], [x, 250.0], [x, 400.0], [x, 550.0], [x, 700.0]],
                "widths_em": [24.0] * 5,
            }
        return {
            "char": "川", "script": "kai",
            "provenance": {"generated_from": "mogu_l1_category_skeleton"},
            "strokes": [_vertical(300.0), _vertical(700.0)],
        }

    outward = apply_brush_prior_to_glyph_irs([_ir_pair()], _prior(0.05))[0]["strokes"]
    # left pillar bows left (x decreases), right pillar bows right (x increases)
    left_mid = sum(p[0] for p in outward[0]["centerline_em"][1:-1]) / 3.0
    right_mid = sum(p[0] for p in outward[1]["centerline_em"][1:-1]) / 3.0
    assert outward[0].get("arch_bowing_sign") == 1
    assert outward[1].get("arch_bowing_sign") == -1
    assert left_mid < 300.0 and right_mid > 700.0
    inward = apply_brush_prior_to_glyph_irs([_ir_pair()], _prior(-0.05))[0]["strokes"]
    left_mid_in = sum(p[0] for p in inward[0]["centerline_em"][1:-1]) / 3.0
    right_mid_in = sum(p[0] for p in inward[1]["centerline_em"][1:-1]) / 3.0
    assert left_mid_in > 300.0 and right_mid_in < 700.0


def test_brush_prior_consumes_arc_chord_and_curvature_orientations() -> None:
    prior = {
        "schema_version": "mogu-brush-prior/test",
        "script": "kai",
        "dryness_mean": 0.0,
        "by_kind": {
            "heng": {
                "n": 10,
                "width_mean_em": 60.0,
                "entry_style": "lufeng",
                "exit_style": "chufeng",
                "logw": [0.0] * 5,
                "asym": [0.0] * 5,
                "arc_chord_ratio": 1.12,
                "curv": [0.0, 2.0, 0.0, 0.0, 0.0],
            }
        },
    }
    ir = {
        "char": "一",
        "script": "kai",
        "provenance": {"generated_from": "mogu_l1_category_skeleton"},
        "strokes": [{
            "index": 0, "kind": "heng",
            "centerline_em": [[100.0, 500.0], [300.0, 500.0], [500.0, 500.0], [700.0, 500.0], [900.0, 500.0]],
            "widths_em": [60.0] * 5,
        }],
    }
    out = apply_brush_prior_to_glyph_irs([ir], prior)[0]
    st = out["strokes"][0]
    assert st.get("brush_prior_applied") is True
    cl = st["centerline_em"]
    assert cl[0] == [100.0, 500.0] and cl[-1] == [900.0, 500.0]
    assert st["arc_chord_ratio_after"] > st["arc_chord_ratio_before"]
    assert st["arc_chord_ratio_after"] <= 1.35
    # curvature sign (+c1 at t=0.25 -> negative mid displacement) must actually bend it
    assert any(abs(p[1] - 500.0) > 0.5 for p in cl[1:-1])
    # existing sag direction is preserved and never straightened
    pts = [[100.0, 500.0], [500.0, 470.0], [900.0, 500.0]]
    import numpy as np
    before = _arc_chord_ratio_of(np.asarray(pts))
    bowed, after = _bow_centerline_to_arc_ratio(np.asarray(pts), 1.18, curvature_sign=1.0)
    assert after is not None and after > before
    assert bowed[1][1] < 470.0  # same upward sag direction, deeper bow
    assert _curvature_prior_sign([0.0, 2.0, 0.0, 0.0, 0.0]) == -1.0


def test_builder_applies_style_pack_geometry_to_raw_l1_only(tmp_path: Path) -> None:
    from mogu.font.builder import build_ttf_font

    cfg = _tmp_cfg(tmp_path)
    raw = {
        "char": "永", "script": "kai", "glyph_id": "l1/永",
        "strokes": canonical_skeleton_strokes("永", width_scale=0.9),
        "provenance": {"generated_from": "mogu_l1_category_skeleton", "provenance_grade": "synthetic"},
    }
    raw_out_of_charset = {
        "char": "山", "script": "kai", "glyph_id": "l1/山",
        "strokes": canonical_skeleton_strokes("山", width_scale=0.9),
        "provenance": {"generated_from": "mogu_l1_category_skeleton", "provenance_grade": "synthetic"},
    }
    styled = {
        "char": "和", "script": "kai", "glyph_id": "styled/和",
        "strokes": canonical_skeleton_strokes("和", width_scale=0.9),
        "provenance": {
            "generated_from": "mogu_l1_category_skeleton",
            "provenance_grade": "synthetic",
            "style_transfer_strength": 0.82,
        },
    }
    pack = {
        "created_from": {"glyph_count": 12},
        "style_tokens": {
            "global": {"aspect_ratio": _mean_stat(0.80), "zhonggong_ratio": _mean_stat(0.62)},
            "by_stroke_kind": {
                "heng": {"n": 12, "width_mean_em": _mean_stat(60.0)},
                "shu": {"n": 12, "width_mean_em": _mean_stat(70.0)},
            },
        },
        "posture_cage": {"global_tilt_deg": 4.0, "sample_count": 12},
    }
    res = build_ttf_font(
        cfg, master_id="m_raw_l1_geom", glyph_irs=[raw, raw_out_of_charset, styled], style_pack=pack,
        charset="永和", script="kai", build_id="b_raw_l1_geom", fallback_glyph_irs={},
    )
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    geo = manifest["synthetic_geometry_prior"]
    assert geo["applied"] is True
    assert geo["primary_glyphs"] == 1
    assert geo["fallback_glyphs"] == 0
    assert geo["profile"]["aspect_target"] == 0.80
    assert geo["profile"]["zhonggong"] == 0.62
    assert geo["profile"]["tilt_deg"] == 4.0
