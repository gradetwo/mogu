from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from mogu.compose.request_builder import _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, _domain_dominant_style
from mogu.corpus.bridge import _stroke_ir
from mogu.corpus.stage2 import _reverse_stroke
from mogu.corpus.stage3 import _row_quality_weight
from mogu.font.brush_prior import (
    apply_brush_prior_to_glyph_irs,
    derive_brush_prior,
    load_style_pack_for_font,
)


def _synthetic_ir():
    return {
        "char": "永",
        "script": "running",
        "provenance": {"generated_from": "mogu_l1_category_skeleton"},
        "strokes": [
            {
                "kind": "heng",
                "centerline_em": [[100, 100], [300, 105], [500, 110], [700, 115], [900, 120]],
                "widths_em": [60.0, 60.0, 60.0, 60.0, 60.0],
                "width_left_em": [30.0, 30.0, 30.0, 30.0, 30.0],
                "width_right_em": [30.0, 30.0, 30.0, 30.0, 30.0],
            }
        ],
    }


def _real_ir():
    ir = _synthetic_ir()
    ir["provenance"] = {"generated_from": "mogu_corpus_stage2"}
    st = ir["strokes"][0]
    st["entry_style"] = "lufeng"
    st["exit_style"] = "chufeng"
    st["widths_em"] = [40.0, 55.0, 70.0, 50.0, 25.0]
    st["width_left_em"] = [20.0, 30.0, 40.0, 25.0, 10.0]
    st["width_right_em"] = [20.0, 25.0, 30.0, 25.0, 15.0]
    return ir


def test_brush_prior_applies_only_to_synthetic_uniform_strokes(tmp_path):
    l1 = tmp_path / "layer1"
    kai = l1 / "running"
    kai.mkdir(parents=True)
    (kai / "advanced_stats.json").write_text(json.dumps({
        "by_stroke_kind": {
            "heng": {
                "log_width_legendre": [{"median": -0.05}, {"median": 0.08}, {"median": -0.10}, {"median": 0}, {"median": 0}],
                "asymmetry_legendre": [{"median": 0.0}, {"median": 0.10}, {"median": -0.05}, {"median": 0}, {"median": 0}],
            }
        }
    }), encoding="utf-8")
    (kai / "stroke_stats.json").write_text(json.dumps({
        "heng": {"width_mean_em": {"median": 42.0}}
    }), encoding="utf-8")
    sp = {
        "master_id": "m_running",
        "partial_evidence": {"metrics": {
            "partial_dryness_mean": {"mean": 0.12, "n": 10},
            "partial_flying_silk_mean": {"mean": 0.03, "n": 10},
        }},
        "style_tokens": {"by_stroke_kind": {"heng": {
            "entry_style": {"huifeng": 0.6, "lufeng": 0.3, "cangfeng": 0.1},
            "exit_style": {"huifeng": 0.7, "lufeng": 0.2, "chufeng": 0.1},
            "dryness_mean": {"median": 0.20},
            "flying_silk_strength": {"median": 0.04},
        }}},
    }
    prior = derive_brush_prior(sp, l1, "running")
    kp = prior["by_kind"]["heng"]
    assert kp["entry_style"] == "lufeng"  # invalid exit-domain huifeng ignored
    assert kp["exit_style"] == "huifeng"
    assert kp["dryness_mean"] == 0.20  # per-kind prior overrides global fallback
    assert kp["flying_silk_strength"] == 0.04

    synth, real = _synthetic_ir(), _real_ir()
    out = apply_brush_prior_to_glyph_irs([synth, real], prior)
    st_s = out[0]["strokes"][0]
    assert out[0]["provenance"]["brush_prior_injected"] is True
    assert st_s["brush_prior_applied"] is True
    assert all(0.0 <= float(v) <= 1.0 for v in st_s["pressure_profile"])
    assert len(st_s["brush_face_profile"]) == len(st_s["widths_em"])
    assert all(-1.0 <= float(v) <= 1.0 for v in st_s["brush_face_profile"])
    assert all(0.0 <= float(v) <= 1.0 for v in st_s["nib_flatness_profile"])
    # Dry brush is deterministic and occasional: check over a synthetic batch.
    batch = []
    for i, ch in enumerate("永和山月风天九丽出欢书上下左右春夏秋冬东西南北"):
        ir = _synthetic_ir()
        ir["char"] = ch
        batch.append(ir)
    bout = apply_brush_prior_to_glyph_irs(batch, prior)
    dry_hits = [g for g in bout if "dryness_profile" in g["strokes"][0]]
    assert 3 <= len(dry_hits) <= len(batch) - 3
    for g in dry_hits:
        prof = g["strokes"][0]["dryness_profile"]
        assert all(0.0 <= float(v) <= 1.0 for v in prof)
        assert max(prof) > 0.18
        assert g["strokes"][0]["flying_silk_strength"] == 0.04
    # Same char reproduces identical selection.
    again = apply_brush_prior_to_glyph_irs(batch, prior)
    assert [("dryness_profile" in g["strokes"][0]) for g in bout] == [
        ("dryness_profile" in g["strokes"][0]) for g in again
    ]
    assert st_s["entry_style"] == "lufeng"
    assert st_s["exit_style"] == "huifeng"
    assert len(set(st_s["widths_em"])) > 1
    assert any(a != b for a, b in zip(st_s["width_left_em"], st_s["width_right_em"]))
    assert abs(sum(st_s["widths_em"]) / len(st_s["widths_em"]) - 60.0) < 0.5
    # Real observed glyph must remain byte-for-byte structurally untouched.
    assert out[1] == real
    assert "brush_prior_injected" not in out[1]["provenance"]
    # Charset-scoped injection leaves other chars untouched (avoids full 10k fallback pass).
    skipped = apply_brush_prior_to_glyph_irs([_synthetic_ir()], prior, frozenset({"山"}))
    assert "brush_prior_injected" not in skipped[0]["provenance"]


def test_load_style_pack_for_font_aggregates_same_script(tmp_path):
    layer2 = tmp_path / "layer2"
    for name, weight, entry in [("m1_running", 1.0, {"lufeng": 0.8, "cangfeng": 0.2}),
                                ("m2_running", 3.0, {"cangfeng": 1.0}),
                                ("m3_kai", 10.0, {"lufeng": 1.0})]:
        d = layer2 / name
        d.mkdir(parents=True)
        (d / "style_pack.json").write_text(json.dumps({
            "master_id": name,
            "scripts": [name.split("_")[-1]],
            "sample_size": weight,
            "effective_sample_size": weight,
            "style_tokens": {"by_stroke_kind": {"heng": {
                "entry_style": entry, "width_mean_em": {"median": 40.0 if weight < 2 else 60.0},
            }}},
        }), encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer2_dir=layer2))
    agg = load_style_pack_for_font(cfg, "unattributed_running", "running")
    assert agg and agg["aggregated_master_count"] == 2
    tok = agg["style_tokens"]["by_stroke_kind"]["heng"]
    assert tok["width_mean_em"]["median"] == 55.0  # weighted 1*40 + 3*60
    assert abs(tok["entry_style"]["cangfeng"] - 0.8) < 0.02
    assert abs(tok["entry_style"]["lufeng"] - 0.2) < 0.02
    # Partial dry/silk evidence should be aggregated too, not only style_tokens.
    for name, dry in [("m1_running", 0.10), ("m2_running", 0.20)]:
        p = layer2 / name / "style_pack.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        d["partial_evidence"] = {"metrics": {
            "partial_dryness_mean": {"mean": dry, "n": 5, "n_eff": 5.0},
            "partial_flying_silk_mean": {"mean": dry / 4, "n": 5, "n_eff": 5.0},
        }}
        p.write_text(json.dumps(d), encoding="utf-8")
    agg2 = load_style_pack_for_font(cfg, "unattributed_running", "running")
    pm = agg2["partial_evidence"]["metrics"]
    assert abs(pm["partial_dryness_mean"]["mean"] - 0.175) < 0.01  # weights 1:3 -> 17.5%
    assert abs(pm["partial_flying_silk_mean"]["mean"] - 0.04375) < 0.005


def test_stage2_reverse_style_labels_map_domains():
    st = {
        "entry_pt": [0, 0], "exit_pt": [100, 0], "body_samples": [[50, 0]],
        "entry_style": "lufeng", "exit_style": "huifeng",
        "tips": {"entry": {"style": "lufeng"}, "exit": {"style": "huifeng"}},
    }
    rev = _reverse_stroke(st)
    assert rev["entry_style"] == "cangfeng"  # old exit huifeng -> valid entry vocab
    assert rev["exit_style"] == "chufeng"    # old entry lufeng -> valid exit vocab
    assert rev["tips"]["entry"]["style"] == "cangfeng"
    assert rev["tips"]["exit"]["style"] == "chufeng"

    st2 = {"entry_style": "cangfeng", "exit_style": "yanwei", "exit_pt": [1, 2], "entry_pt": [0, 0]}
    rev2 = _reverse_stroke(st2)
    assert rev2["entry_style"] == "lufeng"   # pointed yanwei -> pointed entry lufeng
    assert rev2["exit_style"] == "huifeng"   # hidden cangfeng -> rounded exit huifeng


def test_stage3_row_quality_weight_bounds_and_ordering():
    hi = _row_quality_weight({
        "geometry_confidence": {"score": 1.0},
        "resolution": {"resolution_weight": 1.0},
    })
    lo = _row_quality_weight({
        "geometry_confidence": {"score": 0.2},
        "resolution": {"resolution_weight": 0.45},
    })
    assert hi == 1.0
    assert 0.40 <= lo < 0.75
    assert _row_quality_weight(None) == 1.0
    assert _row_quality_weight({"geometry_confidence": {"score": "bad"}}) > 0.8


def test_request_builder_domain_dominant_style_filters_cross_domain():
    raw = {"huifeng": 0.7, "cangfeng": 0.2, "cantou": 0.1}
    got = _domain_dominant_style(raw, _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, "default")
    assert got == "cangfeng"
    assert _domain_dominant_style(
        {"huifeng": 1.0}, _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, "default",
        fallback={"lufeng": 4, "huifeng": 9},
    ) == "lufeng"
    assert _domain_dominant_style({"huifeng": 1.0}, _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, "default") == "default"


def test_bridge_preserves_ink_face_state_and_calibrates_profile():
    st = {
        "centerline_fine": [[100, 100], [200, 110], [300, 120]],
        "width_samples_em": [50, 55, 45],
        "face_state": "cefeng",
        "face_asymmetry": -0.12,
        "entry_style": "lufeng",
        "exit_style": "chufeng",
    }
    out = _stroke_ir(st, 0)
    assert out is not None
    assert out["face_state"] == "cefeng"
    assert out["face_asymmetry"] == -0.12
    prof = out["brush_face_profile"]
    assert len(prof) == len(out["centerline_em"])
    assert all(-1.0 <= float(v) <= 1.0 for v in prof)
    # Widths are symmetric, but the measured ink side-brush offset must reach the profile.
    assert sum(prof) / len(prof) < -0.01


def test_category_font_style_pack_aggregates_per_kind_brush_stats(tmp_path):
    import json
    from types import SimpleNamespace
    from mogu.font.brush_prior import load_style_pack_for_font

    layer2 = tmp_path / "layer2"
    for mid, n, dry, face in (
        ("m_a_running", 3.0, 0.04, {"cefeng": 0.2, "zhongfeng": 0.8}),
        ("m_b_running", 1.0, 0.12, {"cefeng": 0.6, "zhongfeng": 0.4}),
    ):
        d = layer2 / mid
        d.mkdir(parents=True)
        pack = {
            "master_id": mid,
            "scripts": ["running"],
            "sample_size": {"glyph_count": int(n), "effective_sample_size": n},
            "effective_sample_size": n,
            "style_tokens": {
                "global": {
                    "aspect_ratio": {"median": 0.9 if n == 3.0 else 1.3},
                    "zhonggong_ratio": {"median": 0.6 if n == 3.0 else 0.5},
                    "optical_centroid": {"median": [480.0 if n == 3.0 else 520.0, 500.0]},
                },
                "by_stroke_kind": {
                    "heng": {
                        "n": int(n * 10),
                        "entry_style": {"lufeng": 1.0},
                        "exit_style": {"chufeng": 1.0},
                        "width_mean_em": {"median": 0.08},
                        "entry_width_ratio": {"median": 0.5},
                        "exit_width_ratio": {"median": 0.4},
                        "dryness_mean": {"median": dry},
                        "flying_silk_strength": {"median": dry / 2.0},
                        "face_state": face,
                    }
                }
            },
        }
        (d / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer2_dir=layer2))
    agg = load_style_pack_for_font(cfg, "unattributed_running", "running")
    heng = agg["style_tokens"]["by_stroke_kind"]["heng"]
    assert abs(heng["dryness_mean"]["median"] - 0.06) < 1e-6  # 3:1 weighted
    assert abs(heng["flying_silk_strength"]["median"] - 0.03) < 1e-6
    assert heng["face_state"]["cefeng"] == 0.3
    assert heng["face_state"]["zhongfeng"] == 0.7
    assert abs(heng["entry_width_ratio"]["median"] - 0.5) < 1e-6
    assert heng["n"] == 40  # 30 + 10 strokes across packs
    glob = agg["style_tokens"]["global"]
    assert abs(glob["aspect_ratio"]["median"] - 1.0) < 1e-6  # (0.9*3 + 1.3*1)/4
    assert abs(glob["zhonggong_ratio"]["median"] - 0.575) < 1e-6
    assert glob["optical_centroid"]["median"][0] == 490.0
    # Category fallback font grammar must derive geometry from aggregated global tokens.
    from mogu.stats.script_grammar import profile_from_style_pack
    prof = profile_from_style_pack(agg, "running")
    assert abs(prof["aspect_target"] - 1.0) < 1e-6
    assert abs(prof["zhonggong"] - 0.575) < 1e-6


def test_stage2_reverse_flips_all_face_asymmetry_fields_and_profile():
    from mogu.corpus.stage2 import _reverse_stroke
    st = {
        "entry_pt": [0, 0], "exit_pt": [10, 0],
        "face_asymmetry": 0.12, "face_ink_asymmetry": 0.12, "face_width_asymmetry": 0.04,
        "brush_face_profile": [0.1, 0.2, 0.3],
    }
    rv = _reverse_stroke(st)
    assert rv["face_asymmetry"] == -0.12
    assert rv["face_ink_asymmetry"] == -0.12
    assert rv["face_width_asymmetry"] == -0.04
    assert rv["brush_face_profile"] == [-0.3, -0.2, -0.1]


def test_brush_prior_global_dry_silk_falls_back_to_per_kind(tmp_path):
    from mogu.font.brush_prior import derive_brush_prior
    pack = {
        "style_tokens": {
            "by_stroke_kind": {
                "heng": {"dryness_mean": {"median": 0.12}, "flying_silk_strength": {"median": 0.04}},
                "shu": {"dryness_mean": {"median": 0.08}, "flying_silk_strength": {"median": 0.02}},
            }
        }
    }
    prior = derive_brush_prior(pack, tmp_path, "running")
    assert abs(prior["dryness_mean"] - 0.10) < 1e-6
    assert abs(prior["flying_silk_mean"] - 0.03) < 1e-6
    assert prior["by_kind"]["heng"]["dryness_mean"] == 0.12


def test_request_builder_consumes_l2_per_kind_face_and_dry():
    from mogu.compose.request_builder import convert_mogu_style_pack_to_yanshi_ir
    pack = {
        "master_id": "m_test_running",
        "scripts": ["running"],
        "effective_sample_size": 10,
        "sample_size": 10,
        "style_tokens": {
            "global": {},
            "by_stroke_kind": {
                "heng": {
                    "n": 20,
                    "n_eff": 8,
                    "width_mean_em": {"median": 80},
                    "dryness_mean": {"median": 0.4, "mad": 0, "q10": 0.2, "q90": 0.6, "sample_count": 20, "n_eff": 8},
                    "face_state": {"zhongfeng": 0.75, "cefeng": 0.25},
                }
            },
        },
        "material": {"n_eff": 10, "median": {"dry_edge_crispness": 0.2}},
    }
    ir = convert_mogu_style_pack_to_yanshi_ir(pack, master_id="m_test_running", script="running")
    assert ir is not None
    assert abs(ir["material"]["side_brush_ratio"] - 0.25) < 1e-6
    assert abs(ir["material"]["fitted_material"]["dry_edge_crispness"] - 0.4) < 1e-6
    # Request must keep yanshi's strict per-kind schema (no unknown keys).
    assert "face_state" not in ir["stroke_kind_distributions"]["heng"]
    assert "dryness_mean" not in ir["stroke_kind_distributions"]["heng"]


def test_brush_prior_injects_corner_edge_nib_and_flatness(tmp_path):
    from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs, derive_brush_prior
    pack = {"style_tokens": {"by_stroke_kind": {"heng": {
        "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0},
        "entry_width_ratio": {"median": 0.7}, "exit_width_ratio": {"median": 0.7},
        "corner_style": {"square_chisel": 0.8, "round": 0.2},
        "edge_mode": {"crisp": 1.0},
        "nib_angle_deg": {"median": 42.0, "identified_rate": 0.8},
        "nib_ar": {"median": 0.6, "identified_rate": 0.8},
        "face_state": {"zhongfeng": 0.9, "cefeng": 0.1},
    }}}}
    prior = derive_brush_prior(pack, tmp_path, "running")
    ir = {"char": "永", "provenance": {"generated_from": "mogu_l1_category_skeleton"},
          "strokes": [{"kind": "heng", "centerline_em": [[100, 100], [500, 100], [900, 100]],
                       "entry_style": "", "exit_style": "",
                       "widths_em": [40, 40, 40]}]}
    out = apply_brush_prior_to_glyph_irs([ir], prior, frozenset({"永"}))
    st = out[0]["strokes"][0]
    assert st["entry_style"] == "cangfeng"
    assert st["exit_style"] == "huifeng"
    assert st["corner_style"] == "square_chisel"
    assert st["edge_mode"] == "crisp"
    assert st["nib_angle_deg"] == 42.0
    assert st["nib_ar"] == 0.6
    assert all(abs(v - 0.4) < 1e-6 for v in st["nib_flatness_profile"])
    assert st["face_state"] == "zhongfeng"
    assert st["face_asymmetry"] == 0.0
    assert all(v == 0.0 for v in st["brush_face_profile"])
    ws = st["widths_em"]
    assert ws[0] < ws[len(ws) // 2] and ws[-1] < ws[len(ws) // 2]
    assert abs(sum(ws) / len(ws) - 40.0) < 0.05


def test_brush_prior_missing_silk_does_not_disable_dry(tmp_path):
    from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs, derive_brush_prior
    pack = {
        "style_tokens": {"by_stroke_kind": {"heng": {
            "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0},
            "dryness_mean": {"median": 0.35}, "flying_silk_strength": {"median": 0.15},
        }}},
        "partial_evidence": {"metrics": {"partial_dryness_mean": {"mean": 0.35, "n": 10}}},
    }
    prior = derive_brush_prior(pack, tmp_path, "running")
    assert prior["dryness_mean"] == 0.35
    strokes = [
        {"kind": "heng", "centerline_em": [[100, 100], [500, 100 + i], [900, 100 + i]], "widths_em": [40, 40, 40]}
        for i in range(30)
    ]
    ir = {"char": "永", "provenance": {"generated_from": "mogu_l1_category_skeleton"}, "strokes": strokes}
    out = apply_brush_prior_to_glyph_irs([ir], prior, frozenset({"永"}))
    dry_hits = [st for st in out[0]["strokes"] if "dryness_profile" in st]
    assert dry_hits, "dry prior must remain active when only flying_silk_mean is absent"


def test_l1_category_stroke_fields_include_entry_exit_width_ratios(tmp_path):
    from mogu.stats.category import _STROKE_FIELDS
    assert "entry_width_ratio" in _STROKE_FIELDS
    assert "exit_width_ratio" in _STROKE_FIELDS
    from mogu.font.brush_prior import derive_brush_prior
    # No L2 style pack: terminal width ratios must fall back to L1 category stats.
    (tmp_path / "running").mkdir()
    (tmp_path / "running" / "stroke_stats.json").write_text(
        '{"heng": {"entry_width_ratio": {"median": 0.82}, "exit_width_ratio": {"median": 0.64}}}',
        encoding="utf-8",
    )
    prior = derive_brush_prior(None, tmp_path, "running")
    assert prior["by_kind"]["heng"]["entry_width_ratio"] == 0.82
    assert prior["by_kind"]["heng"]["exit_width_ratio"] == 0.64


def test_posterior_entry_exit_style_consumed_by_brush_prior_and_request_builder(tmp_path):
    import json
    from mogu.font.brush_prior import derive_brush_prior
    from mogu.compose.request_builder import _preferred_style_dist

    layer2 = tmp_path / "layer2" / "m1_running"
    layer2.mkdir(parents=True)
    pack = {
        "schema_version": "style-pack/2.0",
        "master_id": "m1_running",
        "scripts": ["running"],
        "sample_size": {"glyph_count": 2, "effective_sample_size": 2.0, "tier": "very_small"},
        "style_tokens": {
            "global": {"aspect_ratio": {"median": 1.0}},
            "by_stroke_kind": {
                "heng": {
                    "n": 2,
                    "entry_style": {"lufeng": 0.6, "cangfeng": 0.4},
                    "entry_style_posterior": {"mean": {"cangfeng": 0.8, "lufeng": 0.2}},
                    "exit_style": {"lufeng": 0.6, "huifeng": 0.4},
                    "exit_style_posterior": {"mean": {"huifeng": 0.85, "lufeng": 0.15}},
                    "width_mean_em": {"median": 50.0},
                }
            },
        },
    }
    (layer2 / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")
    (tmp_path / "layer1" / "running").mkdir(parents=True)
    prior = derive_brush_prior(pack, tmp_path / "layer1", "running")
    kp = prior["by_kind"]["heng"]
    assert kp["entry_style"] == "cangfeng"
    assert kp["exit_style"] == "huifeng"
    assert _preferred_style_dist(pack["style_tokens"]["by_stroke_kind"]["heng"], "entry_style") == {
        "cangfeng": 0.8, "lufeng": 0.2,
    }


def test_l1_category_style_distributions_fallback_for_brush_prior(tmp_path):
    from mogu.stats.category import _new_pass1_state, _accumulate_pass1_item
    from mogu.font.brush_prior import derive_brush_prior

    state = _new_pass1_state(1)
    item = (
        "g1", "/tmp/ir.json", "永", 0.9, "m:w", 1.0, 1.0, {"scalars": {}},
        [("heng", (0.0, 1.0, 0.8, 50.0, 0.8, 0.6),
          {"entry_style": "lufeng", "exit_style": "huifeng", "corner_style": "round", "edge_mode": "crisp"})],
        [], [],
    )
    _accumulate_pass1_item(state, 0, item)
    styles = state["stroke_styles"]["heng"]
    assert styles["entry_style"] == {"lufeng": 0.9}
    assert styles["exit_style"] == {"huifeng": 0.9}
    assert styles["corner_style"] == {"round": 0.9}
    assert styles["edge_mode"] == {"crisp": 0.9}

    (tmp_path / "running").mkdir()
    (tmp_path / "running" / "stroke_stats.json").write_text(
        '{"heng": {"entry_width_ratio": {"median": 0.8}, "exit_width_ratio": {"median": 0.6},'
        ' "entry_style": {"lufeng": 0.85, "cangfeng": 0.15},'
        ' "exit_style": {"huifeng": 0.8, "lufeng": 0.2},'
        ' "corner_style": {"round": 0.9}, "edge_mode": {"crisp": 0.7}}}',
        encoding="utf-8",
    )
    prior = derive_brush_prior(None, tmp_path, "running")
    kp = prior["by_kind"]["heng"]
    assert kp["entry_style"] == "lufeng"
    assert kp["exit_style"] == "huifeng"
    assert kp["corner_style"] == "round"
    assert kp["edge_mode"] == "crisp"


def test_master_style_reads_nested_tips_and_brush_prior_maps_inferred_labels(tmp_path):
    from mogu.stats.master_style import _infer_entry_exit_styles
    from mogu.font.brush_prior import derive_brush_prior

    en, ex, en_inf, ex_inf = _infer_entry_exit_styles(
        {"tips": {"entry": {"style": "lufeng"}, "exit": {"style": "chuilu"}}}, {}
    )
    assert (en, ex, en_inf, ex_inf) == ("lufeng", "chuilu", False, False)

    (tmp_path / "running").mkdir()
    (tmp_path / "running" / "stroke_stats.json").write_text(
        '{"heng": {"entry_style": {"heavy_press": 0.6, "tapered_light": 0.4},'
        ' "exit_style": {"sharp_taper": 0.7, "balanced": 0.3}, "entry_width_ratio": {"median": 1.0},'
        ' "exit_width_ratio": {"median": 1.0}}}',
        encoding="utf-8",
    )
    kp = derive_brush_prior(None, tmp_path, "running")["by_kind"]["heng"]
    assert kp["entry_style"] == "cangfeng"
    assert kp["exit_style"] == "chufeng"


def test_l2_face_asymmetry_abs_scales_reconstructed_side_brush():
    import numpy as np
    from mogu.font.brush_prior import _match_face_asymmetry

    prof = np.asarray([0.12, 0.12, 0.12, 0.12], dtype=np.float64)
    scaled = _match_face_asymmetry(prof, 0.3)
    assert abs(float(np.mean(np.abs(scaled))) - 0.3) < 1e-6
    # factor is bounded so noisy outliers cannot dominate
    huge = _match_face_asymmetry(prof, 0.9)
    assert float(np.max(np.abs(huge))) <= 0.95
    assert _match_face_asymmetry(prof, None) is prof


def test_brush_prior_never_overwrites_real_glyph_without_style_tags(tmp_path):
    from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs, derive_brush_prior
    pack = {"style_tokens": {"by_stroke_kind": {"heng": {
        "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0},
        "entry_width_ratio": {"median": 0.7}, "exit_width_ratio": {"median": 0.7},
        "face_state": {"cefeng": 1.0},
    }}}}
    prior = derive_brush_prior(pack, tmp_path, "running")
    # Real Stage2 glyph whose stroke lacks style tags and has uniform width profile.
    ir = {
        "char": "永",
        "provenance": {"generated_from": "mogu_corpus_stage2"},
        "strokes": [{
            "kind": "heng",
            "centerline_em": [[100, 100], [500, 100], [900, 100]],
            "widths_em": [40.0, 40.0, 40.0],
        }],
    }
    out = apply_brush_prior_to_glyph_irs([ir], prior, frozenset({"永"}))
    assert out[0] == ir
    assert "brush_prior_applied" not in out[0]["strokes"][0]


def test_l1_style_distribution_drops_cross_domain_legacy_labels_and_master_repairs_them():
    from mogu.stats.category import _filter_style_dist
    from mogu.stats.master_style import _infer_entry_exit_styles

    clean = _filter_style_dist("entry_style", {"huifeng": 0.4, "lufeng": 0.35, "chufeng": 0.25})
    assert clean == {"lufeng": 0.35}
    # Legacy reversed stroke labels are mapped to the destination vocabulary.
    assert _infer_entry_exit_styles({"entry_style": "huifeng", "exit_style": "lufeng"}, {})[:2] == ("cangfeng", "chufeng")
    # Custom labels outside the known vocab are still preserved verbatim.
    assert _infer_entry_exit_styles({"entry_style": "pressed_hook", "exit_style": "needle"}, {})[:2] == ("pressed_hook", "needle")


def test_l2_advanced_per_kind_legendre_preferred_and_aggregated(tmp_path):
    from mogu.font.brush_prior import derive_brush_prior, load_style_pack_for_font

    pack = {
        "master_id": "m1_running",
        "scripts": ["running"],
        "sample_size": {"glyph_count": 6, "effective_sample_size": 6.0, "tier": "small"},
        "style_tokens": {
            "by_stroke_kind": {"heng": {"n": 6, "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0}}},
            "advanced": {"by_stroke_kind": {"heng": {
                "log_width_legendre": [{"median": 0.12}, {"median": 0.05}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
                "asymmetry_legendre": [{"median": 0.18}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
                "curvature_legendre": [{"median": 0.03} for _ in range(5)],
            }}},
        },
    }
    # L1 differs; L2 master profile must take precedence.
    (tmp_path / "running").mkdir()
    (tmp_path / "running" / "advanced_stats.json").write_text(json.dumps({
        "by_stroke_kind": {"heng": {
            "log_width_legendre": [{"median": -0.2}, {"median": 0}, {"median": 0}, {"median": 0}, {"median": 0}],
            "asymmetry_legendre": [{"median": 0.0}, {"median": 0}, {"median": 0}, {"median": 0}, {"median": 0}],
        }}
    }), encoding="utf-8")
    kp = derive_brush_prior(pack, tmp_path, "running")["by_kind"]["heng"]
    assert kp["logw"][0] == 0.12
    assert kp["asym"][0] == 0.18

    layer2 = tmp_path / "layer2" / "m1_running"
    layer2.mkdir(parents=True)
    (layer2 / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer2_dir=str(tmp_path / "layer2")))
    agg = load_style_pack_for_font(cfg, "unattributed_running", "running")
    adv = agg["style_tokens"]["advanced"]["by_stroke_kind"]["heng"]
    assert adv["log_width_legendre"][0]["median"] == 0.12
    assert adv["asymmetry_legendre"][0]["median"] == 0.18


def test_brush_prior_normalizes_shoujin_underscore_style_labels(tmp_path):
    from mogu.font.brush_prior import derive_brush_prior

    pack = {"style_tokens": {"by_stroke_kind": {"heng": {
        "entry_style": {"lu_feng": 0.7, "qie_feng": 0.2, "cangfeng": 0.1},
        "exit_style": {"xuan_zhen": 0.6, "chu_feng": 0.3, "huifeng": 0.1},
    }}}}
    kp = derive_brush_prior(pack, tmp_path, "shoujin")["by_kind"]["heng"]
    assert kp["entry_style"] == "lufeng"
    assert kp["exit_style"] == "xuanzhen"


def test_brush_prior_aliases_zhe_gou_and_matches_thick_thin_contrast(tmp_path):
    import numpy as np
    from mogu.font.brush_prior import _match_thick_thin_contrast, derive_brush_prior

    pack = {"style_tokens": {
        "by_stroke_kind": {"zhe": {
            "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0},
            "thick_thin_ratio": {"median": 0.45},
        }},
        "advanced": {"by_stroke_kind": {"zhe": {
            "log_width_legendre": [{"median": 0.0}, {"median": 0.1}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
        }}},
    }}
    prior = derive_brush_prior(pack, tmp_path, "shoujin")
    assert prior["by_kind"]["zhe_gou"]["token_kind"] == "zhe"
    assert prior["by_kind"]["zhe_gou"]["thick_thin_ratio"] == 0.45

    flat = np.linspace(0.95, 1.05, 17)
    out = _match_thick_thin_contrast(flat, 0.45)
    assert abs(float(np.mean(out)) - float(np.mean(flat))) < 1e-6
    before = np.percentile(flat, 10) / np.percentile(flat, 90)
    after = np.percentile(out, 10) / np.percentile(out, 90)
    assert after < before and abs(after - 0.45) < 0.03


def test_brush_prior_applies_thick_thin_contrast_to_synthetic_stroke(tmp_path):
    from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs, derive_brush_prior

    pack = {"style_tokens": {
        "by_stroke_kind": {"heng": {
            "entry_style": {"cangfeng": 1.0}, "exit_style": {"huifeng": 1.0},
            "entry_width_ratio": {"median": 1.0}, "exit_width_ratio": {"median": 1.0},
            "thick_thin_ratio": {"median": 0.45},
        }},
        "advanced": {"by_stroke_kind": {"heng": {
            "log_width_legendre": [{"median": 0.0}, {"median": 0.12}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
        }}},
    }}
    prior = derive_brush_prior(pack, tmp_path, "shoujin")
    ir = _synthetic_ir()
    out = apply_brush_prior_to_glyph_irs([ir], prior, frozenset({"永"}))[0]
    st = out["strokes"][0]
    assert st["brush_prior_applied"] is True
    assert st["entry_style"] == "cangfeng"
    ws = st["widths_em"]
    # Flat 60 -> contrast-matched profile around the same mean width.
    assert max(ws) - min(ws) > 8.0
    assert abs(sum(ws) / len(ws) - 60.0) < 1.0


def test_brush_prior_consumes_zhe_gou_when_only_alias_token_exists(tmp_path):
    from mogu.font.brush_prior import derive_brush_prior

    pack = {"scripts": ["shoujin"], "style_tokens": {
        "by_stroke_kind": {"zhe_gou": {
            "n": 12,
            "entry_style": {"lufeng": 1.0},
            "exit_style": {"xuanzhen": 1.0},
            "thick_thin_ratio": {"median": 0.42},
            "entry_width_ratio": {"median": 1.25},
            "exit_width_ratio": {"median": 0.45},
        }},
        "advanced": {"by_stroke_kind": {"zhe_gou": {
            "log_width_legendre": [{"median": 0.0}, {"median": 0.2}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
            "asymmetry_legendre": [{"median": 0.0}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}, {"median": 0.0}],
        }}},
    }}
    prior = derive_brush_prior(pack, tmp_path, "shoujin")
    kp = prior["by_kind"]["zhe_gou"]
    assert kp["entry_style"] == "lufeng"
    assert kp["exit_style"] == "xuanzhen"
    assert kp["thick_thin_ratio"] == 0.42
    assert abs(kp["logw"][1] - 0.2) < 1e-9


def test_load_style_pack_canonicalizes_alias_stroke_kinds(tmp_path):
    from mogu.font.brush_prior import load_style_pack_for_font

    pack = {"master_id": "m1_shoujin", "scripts": ["shoujin"], "effective_sample_size": 9,
            "style_tokens": {"by_stroke_kind": {"zhe_gou": {"n": 9, "entry_style": {"lufeng": 1.0}}},
                             "advanced": {"by_stroke_kind": {"zhe_gou": {
                                 "log_width_legendre": [{"median": 0.1}] * 5}}}}}
    layer2 = tmp_path / "layer2" / "m1_shoujin"
    layer2.mkdir(parents=True)
    (layer2 / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer2_dir=str(tmp_path / "layer2")))
    agg = load_style_pack_for_font(cfg, "unattributed_shoujin", "shoujin")
    assert "zhe" in agg["style_tokens"]["by_stroke_kind"]
    assert "zhe_gou" not in agg["style_tokens"]["by_stroke_kind"]
    assert agg["style_tokens"]["advanced"]["by_stroke_kind"]["zhe"]["log_width_legendre"][0]["median"] == 0.1


def test_master_style_shrinks_small_per_kind_advanced_toward_l1():
    from mogu.stats.master_style import _shrink_advanced_by_kind

    adv = {"by_stroke_kind": {"ti": {
        "log_width_legendre": [{"median": 0.3, "n": 2, "n_eff": 2.0}] + [{"median": 0.0, "n": 2, "n_eff": 2.0}] * 4,
        "asymmetry_legendre": [{"median": -0.3, "n": 2, "n_eff": 2.0}] + [{"median": 0.0, "n": 2, "n_eff": 2.0}] * 4,
        "curvature_legendre": [{"median": 0.0}, {"median": 0.0}, {"median": 0.0},
                               {"median": -52.0, "n": 2, "n_eff": 2.0}, {"median": 0.0}],
    }, "heng": {
        "log_width_legendre": [{"median": 0.3, "n": 100, "n_eff": 100.0}] + [{"median": 0.0, "n": 100, "n_eff": 100.0}] * 4,
    }}}
    prior = {"ti": {
        "log_width_legendre": [{"median": 0.0}] * 5,
        "asymmetry_legendre": [{"median": 0.0}] * 5,
        "curvature_legendre": [{"median": 0.0, "mad": 2.0}] * 5,
    }, "heng": {"log_width_legendre": [{"median": 0.0}] * 5}}
    shrunk = _shrink_advanced_by_kind(adv, prior, prior_strength=12.0)
    assert set(shrunk) == {"ti", "heng"}
    ti_c0 = adv["by_stroke_kind"]["ti"]["log_width_legendre"][0]
    assert abs(ti_c0["eb_weight"] - 2.0 / 14.0) < 1e-4
    assert abs(ti_c0["median"] - 0.3 * 2.0 / 14.0) < 1e-3
    assert adv["by_stroke_kind"]["ti"]["asymmetry_legendre"][0]["median"] < 0.0
    # Extreme n=2 curvature (-52) is robust-clamped (floor 3.0 -> cap 6.0) before shrinking.
    ti_curv = adv["by_stroke_kind"]["ti"]["curvature_legendre"][3]
    assert ti_curv["raw_median"] == -52.0
    assert -1.0 < ti_curv["median"] < 0.0
    assert abs(adv["by_stroke_kind"]["heng"]["log_width_legendre"][0]["median"] - 0.3 * 100.0 / 112.0) < 1e-3
    assert adv["by_stroke_kind"]["heng"]["log_width_legendre"][0]["median"] > ti_c0["median"]


def test_reverse_stroke_mirrors_micro_tip_lateral_geometry():
    st = {
        "entry_style": "lufeng", "exit_style": "chufeng",
        "tips": {
            "entry_micro": {
                "protrusion_em": 0.04, "apex_lateral_offset": 0.4, "cut_angle_deg": 20.0,
                "shoulder_bulge_left": 0.3, "shoulder_bulge_right": -0.1,
            },
            "exit_micro": {
                "protrusion_em": 0.02, "apex_lateral_offset": -0.2, "cut_angle_deg": -10.0,
                "shoulder_bulge_left": 0.05, "shoulder_bulge_right": 0.25,
            },
        },
    }
    rev = _reverse_stroke(st)
    em = rev["tips"]["exit_micro"]
    xm = rev["tips"]["entry_micro"]
    assert em["apex_lateral_offset"] == -0.4 and em["cut_angle_deg"] == -20.0
    assert em["shoulder_bulge_left"] == -0.1 and em["shoulder_bulge_right"] == 0.3
    assert xm["apex_lateral_offset"] == 0.2 and xm["cut_angle_deg"] == 10.0
    assert xm["shoulder_bulge_left"] == 0.25 and xm["shoulder_bulge_right"] == 0.05


def test_brush_prior_uses_measured_relative_per_kind_widths_preserving_ink_weight(tmp_path):
    pack = {
        "master_id": "m_width_pack",
        "style_tokens": {"by_stroke_kind": {
            "heng": {"width_mean_em": {"median": 90.0, "n": 20},
                     "thick_thin_ratio": {"median": 0.45, "n": 20}},
            "pie": {"width_mean_em": {"median": 45.0, "n": 20},
                    "thick_thin_ratio": {"median": 0.30, "n": 20}},
        }},
    }
    prior = derive_brush_prior(pack, tmp_path, "kai")
    ir = {
        "char": "人",
        "script": "kai",
        "provenance": {"generated_from": "mogu_l1_category_skeleton"},
        "strokes": [
            {"kind": "heng", "centerline_em": [[100, 300], [500, 300], [900, 300]],
             "widths_em": [60.0, 60.0, 60.0]},
            {"kind": "pie", "centerline_em": [[100, 700], [500, 700], [900, 700]],
             "widths_em": [60.0, 60.0, 60.0]},
        ],
    }
    out = apply_brush_prior_to_glyph_irs([ir], prior)[0]
    w_heng = sum(out["strokes"][0]["widths_em"]) / 3.0
    w_pie = sum(out["strokes"][1]["widths_em"]) / 3.0
    assert abs(w_heng - 80.0) < 1.0
    assert abs(w_pie - 40.0) < 1.0
    assert w_heng > w_pie * 1.8
    assert abs((w_heng + w_pie) / 2.0 - 60.0) < 1.0
    assert out["strokes"][0]["width_mean_em"] == round(w_heng, 2)
