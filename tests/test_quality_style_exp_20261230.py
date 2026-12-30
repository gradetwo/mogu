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
