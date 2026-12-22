"""Tests for Stage 2B morphology -> style_fit / retrieval / font layout integration."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from mogu.compose.morphology_prior import (
    MORPHOLOGY_METRIC_WEIGHTS,
    MORPHOLOGY_TOLERANCES,
    build_morphology_prior,
    extract_prototype_morphology,
    morphology_similarity,
)
from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig
from mogu.font.builder import build_ttf_font
from mogu.font.render import render_font_qa_sheets
from mogu.retrieve.index import retrieve_for_char
from tests.conftest import make_sample_ir


def _stats(mean: float, var: float = 0.01, n: float = 1000.0, source: str = "category_prior") -> dict:
    return {"mean": mean, "var": var, "n": n, "source": source}


def _category_macro(entry: float = 1.1, exit_: float = 1.16, square: float = 0.8) -> dict:
    return {
        "stroke_class_entropy": _stats(0.62),
        "class_heng_ratio": _stats(0.40),
        "class_shu_ratio": _stats(0.32),
        "class_pie_ratio": _stats(0.12),
        "class_na_ratio": _stats(0.10),
        "class_dian_ratio": _stats(0.03),
        "class_ti_ratio": _stats(0.03),
        "length_ratio_cv": _stats(0.52),
        "max_stroke_ratio": _stats(0.16),
        "entry_tip_ratio_mean": _stats(entry),
        "exit_tip_ratio_mean": _stats(exit_),
        "pointed_tip_ratio": _stats(0.28),
        "pressure_peak_index_mean": _stats(0.48),
        "pressure_peak_count_mean": _stats(1.08),
        "pressure_rise_ratio_mean": _stats(1.02),
        "pressure_asymmetry_mean": _stats(0.12),
        "square_turn_ratio": _stats(square),
        "round_turn_ratio": _stats(1.0 - square),
        "mean_degree": _stats(0.62),
        "isolated_stroke_ratio": _stats(0.50),
        "component_area_entropy": _stats(0.50),
        "max_component_area_ratio": _stats(0.60),
        "centroid_offset_x": _stats(0.01, var=0.001),
        "centroid_offset_y": _stats(-0.005, var=0.001),
        "ink_tone_mean": _stats(0.84),
        "ink_tone_contrast": _stats(0.78),
        "flying_white_ratio": _stats(0.024),
        "dry_brush_ratio": _stats(0.10),
        "char_gap_ratio": _stats(0.23),
        "line_pitch_ratio": _stats(2.0),
        "glyph_area_norm": _stats(0.08),
        "glyph_height_norm": _stats(0.40),
        "glyph_width_norm": _stats(0.35),
    }


def _write_corpus_priors(cfg: MoguConfig, *, master_macro: dict | None = None, char_obs: dict | None = None) -> None:
    l1 = cfg.paths.layer1_dir / "corpus_stage3" / "kai"
    l2 = cfg.paths.layer2_dir / "corpus_stage3" / "kai"
    l1.mkdir(parents=True, exist_ok=True)
    l2.mkdir(parents=True, exist_ok=True)
    (l1 / "master_skeleton.json").write_text(
        json.dumps({"morphology_macro": _category_macro()}, ensure_ascii=False), encoding="utf-8"
    )
    obs = char_obs or {
        "entry_tip_ratio_mean": _stats(0.92, var=0.02, n=5, source="raw"),
        "exit_tip_ratio_mean": _stats(0.88, var=0.02, n=5, source="raw"),
    }
    cat_prior = {k: _stats(1.1) for k in ("entry_tip_ratio_mean", "exit_tip_ratio_mean")}
    rows = [
        {
            "char": "永",
            "schema_version": "mogu-corpus-stage3/1.0",
            "ids": "永",
            "ids_operator": "single",
            "components": ["永"],
            "stroke_order_priors": ["heng", "shu", "na"],
            "morphology_stats": obs,
        },
        {
            "char": "水",
            "schema_version": "mogu-corpus-stage3/1.0",
            "ids": "水",
            "ids_operator": "single",
            "components": ["水"],
            "stroke_order_priors": ["shu", "heng"],
            "morphology_stats": cat_prior,
        },
    ]
    (l1 / "full_charset.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    if master_macro is not None:
        (l2 / "m_test_kai.json").write_text(
            json.dumps(
                {"master_key": "m_test_kai", "calligrapher": "测试书家", "glyph_count": 300,
                 "morphology_macro": master_macro},
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )


def test_build_morphology_prior_hierarchy_and_payload(tmp_cfg: MoguConfig) -> None:
    master_macro = _category_macro(entry=1.35, exit_=1.3, square=0.55)
    _write_corpus_priors(tmp_cfg, master_macro=master_macro)
    # Observed char stats override master/category.
    p_yong = build_morphology_prior(tmp_cfg, script="kai", char="永", master_id="m_test_kai")
    assert p_yong is not None
    assert p_yong["schema_version"] == "morphology-prior/1.0"
    assert p_yong["sources"]["char_observed"] is True
    assert p_yong["sources"]["master"] is True
    assert p_yong["metrics"]["entry_tip_ratio_mean"]["mean"] == pytest.approx(0.92)
    assert p_yong["metrics"]["entry_tip_ratio_mean"]["source"] == "raw"
    # Unseen char uses master prior over category.
    p_shui = build_morphology_prior(tmp_cfg, script="kai", char="水", master_id="m_test_kai")
    assert p_shui is not None
    assert p_shui["sources"]["char_observed"] is False
    assert p_shui["metrics"]["entry_tip_ratio_mean"]["mean"] == pytest.approx(1.35)
    assert p_shui["metrics"]["entry_tip_ratio_mean"]["source"] == "master_prior"
    assert "ctx" not in json.dumps(p_shui["metrics"])
    # Every vector target carries yanshi tolerance + weight.
    for k, tol in MORPHOLOGY_TOLERANCES.items():
        if k in p_shui["metrics"]:
            assert p_shui["metrics"][k]["tolerance"] == pytest.approx(tol)
            assert p_shui["metrics"][k]["weight"] == pytest.approx(MORPHOLOGY_METRIC_WEIGHTS[k])
    # Ink / layout hints derived from morphology.
    assert 0.0 < p_shui["material_hints"]["water_load"] < 1.0
    assert 0.0 < p_shui["material_hints"]["dry_edge_crispness"] < 1.0
    assert p_shui["layout_hints"]["line_pitch_ratio"] == pytest.approx(2.0)
    assert p_shui["layout_hints"]["char_gap_ratio"] == pytest.approx(0.23)
    # Missing corpus -> None (backward compatible path).
    assert build_morphology_prior(tmp_cfg, script="seal", char="永", master_id="nope") is None


def test_style_fit_request_uses_morphology_prior_and_material_hints(tmp_cfg: MoguConfig) -> None:
    _write_corpus_priors(tmp_cfg)
    req = build_style_fit_request(tmp_cfg, master_id="generic", char="永", script="kai")
    assert req["schema_version"] == "style-fit-request/1.0"
    assert "morphology_prior" in req
    assert req["morphology_prior"]["metrics"]["entry_tip_ratio_mean"]["mean"] == pytest.approx(0.92)
    # fallback skeleton_prior comes from Stage 3 full_charset row when legacy L1 is absent
    assert req["skeleton_prior"]["char"] == "永"
    assert req["skeleton_prior"]["morphology_stats"]
    assert "morphology" in req["weights"]
    assert req["weights"]["morphology"] > 0
    assert abs(sum(req["weights"].values()) - 1.0) < 1e-3
    # ink morphology fills material bounds for yanshi
    assert "dry_edge_crispness" in req["material_bounds"]
    assert "water_load" in req["material_bounds"]
    assert "tip_ink" in req["material_bounds"]
    assert req["material_bounds"]["water_load"]["source"] == "morphology_prior"
    assert req["request_sha256"]


def test_retrieval_ranks_prototype_by_morphology_similarity(tmp_cfg: MoguConfig) -> None:
    _write_corpus_priors(tmp_cfg)
    prior = build_morphology_prior(tmp_cfg, script="kai", char="永", master_id="generic")
    assert prior is not None
    # Two prototypes with same component/confidence but opposite morphology (tips + turns).
    proto_good = {
        "source_glyph_id": "m/w/good/0",
        "component_id": "水",
        "slot": "left",
        "provenance_grade": "authentic",
        "confidence": 0.8,
        "stroke_kind_signature": ["heng", "shu", "na"],
        "bbox_em": [0, 0, 500, 500],
        "strokes": [
            {"kind": "heng", "centerline_em": [[100, 100], [500, 100]], "widths_em": [12, 30, 12]},
            {"kind": "shu", "centerline_em": [[500, 100], [500, 500]], "widths_em": [12, 30, 12]},
            {"kind": "na", "centerline_em": [[500, 400], [800, 600]], "widths_em": [12, 30, 12]},
        ],
    }
    proto_bad = {
        "source_glyph_id": "m/w/bad/0",
        "component_id": "水",
        "slot": "left",
        "provenance_grade": "authentic",
        "confidence": 0.8,
        "stroke_kind_signature": ["heng", "shu", "na"],
        "bbox_em": [0, 0, 500, 500],
        "strokes": [
            {"kind": "heng", "centerline_em": [[100, 100], [500, 100]], "widths_em": [30, 20, 30]},
            {"kind": "shu", "centerline_em": [[500, 100], [700, 300]], "widths_em": [30, 20, 30]},
            {"kind": "na", "centerline_em": [[700, 300], [900, 500]], "widths_em": [30, 20, 30]},
        ],
    }
    bank_dir = tmp_cfg.paths.layer2_dir / "generic"
    bank_dir.mkdir(parents=True, exist_ok=True)
    (bank_dir / "radical_bank.jsonl").write_text(
        "\n".join(json.dumps(p, ensure_ascii=False) for p in (proto_bad, proto_good)) + "\n",
        encoding="utf-8",
    )
    chassis = {"char": "澄", "components": [{"slot": "left", "radical": "水"}],
               "stroke_order_priors": ["heng", "shu", "na"]}
    res_prior = retrieve_for_char(tmp_cfg, "generic", chassis, morphology_prior=prior)
    assert res_prior["morphology_used"] is True
    by_id = {p["source_glyph_id"]: p for p in res_prior["prototypes"]}
    assert "morphology_similarity" in next(iter(by_id.values()))["breakdown"]
    sim_good = morphology_similarity(prior, proto_good)[0]
    sim_bad = morphology_similarity(prior, proto_bad)[0]
    assert sim_good > sim_bad
    assert by_id["m/w/good/0"]["breakdown"]["morphology_similarity"] == pytest.approx(sim_good, abs=1e-3)
    assert res_prior["prototypes"][0]["source_glyph_id"] == "m/w/good/0"
    # No prior keeps legacy scoring and breakdown keys.
    res_plain = retrieve_for_char(tmp_cfg, "generic", chassis)
    assert res_plain["morphology_used"] is False
    assert "morphology_similarity" not in next(iter(res_plain["prototypes"]))["breakdown"]


def test_font_manifest_and_vertical_sheet_use_layout_hints(tmp_cfg: MoguConfig) -> None:
    # Write a category master with exaggerated page layout so the rendered column pitch changes.
    l1 = tmp_cfg.paths.layer1_dir / "corpus_stage3" / "kai"
    l1.mkdir(parents=True, exist_ok=True)
    macro = _category_macro()
    macro["char_gap_ratio"] = _stats(0.90)
    macro["line_pitch_ratio"] = _stats(3.5)
    (l1 / "master_skeleton.json").write_text(json.dumps({"morphology_macro": macro}), encoding="utf-8")
    ir = make_sample_ir(char="永", glyph_id="m/w/永/0", master="m", script="kai")
    res = build_ttf_font(tmp_cfg, master_id="m", glyph_irs=[ir], charset="all", script="kai")
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["morphology_layout_hints"]["char_gap_ratio"] == pytest.approx(0.90)
    assert manifest["morphology_layout_hints"]["line_pitch_ratio"] == pytest.approx(3.5)
    assert manifest["morphology_layout_source"]["category"] is True
    qa_dir = tmp_cfg.paths.root / "qa_morph"
    sheets = render_font_qa_sheets(res.ttf_path, qa_dir)
    assert (qa_dir / "specimen_vertical.png").exists()
    # row_step uses 1.18+0.35*gap -> 44*(1.18+0.315)=65.78 -> 66; height = 12*66+64
    with Image.open(sheets["vertical_path"]) as img:
        assert img.height == 12 * 66 + 64
    # Default (no hints) stays at the original geometry.
    assert sheets["vertical_path"]


def test_extended_morphology_proxy_variance_tolerance_and_ink_dimensions(tmp_cfg: MoguConfig) -> None:
    proto = {
        "component_id": "水",
        "slot": "left",
        "strokes": [
            {"kind": "heng", "component_slot": 0,
             "centerline_em": [[100, 100], [200, 110], [500, 100], [800, 105]],
             "widths_em": [12, 18, 15, 12]},
            {"kind": "shu", "component_slot": 0,
             "centerline_em": [[500, 100], [505, 300], [500, 500], [495, 800]],
             "widths_em": [12, 20, 18, 12]},
            {"kind": "na", "component_slot": 1,
             "centerline_em": [[500, 460], [650, 620], [780, 760], [880, 900]],
             "widths_em": [14, 24, 20, 10]},
        ],
    }
    feats = extract_prototype_morphology(proto)
    # Newly added action-topology / curvature / main-stroke / component metrics.
    for k in (
        "transition_pair_count", "main_stroke_position", "main_stroke_y_norm",
        "entry_angle_abs_mean_deg", "exit_angle_abs_mean_deg",
        "curvature_deg_per_1000", "connected_pair_count", "ligature_length_mean",
        "ligature_turn_angle_mean_deg", "turn_max_angle_mean_deg", "turn_mean_angle_deg",
        "component_count", "component_area_entropy", "max_component_area_ratio",
        "centroid_offset_x", "centroid_offset_y",
    ):
        assert k in feats, k
    assert feats["component_count"] == 2.0
    assert 0.0 <= feats["max_component_area_ratio"] <= 1.0

    # Distribution-aware tolerance: a wide observed variance softens the same mean residual.
    base_metric = {"mean": 0.60, "n": 50, "tolerance": 0.20, "weight": 0.9}
    prior_narrow = {"metrics": {"entry_tip_ratio_mean": {**base_metric, "var": 0.0001}}}
    prior_wide = {"metrics": {"entry_tip_ratio_mean": {**base_metric, "var": 0.40}}}
    sim_narrow, _ = morphology_similarity(prior_narrow, proto)
    sim_wide, _ = morphology_similarity(prior_wide, proto)
    assert sim_wide > sim_narrow

    # All seven ink-tone dimensions feed material hints (std/p10/p90 included).
    l1 = tmp_cfg.paths.layer1_dir / "corpus_stage3" / "kai"
    l1.mkdir(parents=True, exist_ok=True)
    macro = _category_macro()
    macro.update({
        "ink_tone_std": _stats(0.25),
        "ink_tone_p10": _stats(0.45),
        "ink_tone_p90": _stats(0.95),
    })
    (l1 / "master_skeleton.json").write_text(json.dumps({"morphology_macro": macro}), encoding="utf-8")
    p = build_morphology_prior(tmp_cfg, script="kai", char="", master_id="none")
    assert p is not None
    assert p["material_hints"]["dry_edge_crispness"] > 0.25
    assert p["material_hints"]["tip_ink"] == pytest.approx(0.95, abs=0.001)


def test_retrieval_falls_back_to_stage3_radical_geometry_without_l2_bank(tmp_cfg: MoguConfig) -> None:
    l1 = tmp_cfg.paths.layer1_dir / "corpus_stage3" / "kai"
    l1.mkdir(parents=True, exist_ok=True)
    macro = _category_macro()
    bank = [{
        "component": "水",
        "weight": 2.0,
        "count": 2,
        "exemplar_chars": ["永"],
        "schema_version": "radical-proto/2.0",
        "source_glyph_id": "stage3:kai:水",
        "slot": "single",
        "provenance_grade": "authentic",
        "confidence": 0.7,
        "stroke_kind_signature": ["heng", "shu", "na"],
        "bbox_em": [100, 100, 850, 850],
        "width_ratio": 0.75,
        "height_ratio": 0.75,
        "aspect_ratio": 1.0,
        "strokes": [
            {"kind": "heng", "centerline_em": [[100, 100], [500, 100]], "widths_em": [12, 30, 12]},
            {"kind": "shu", "centerline_em": [[500, 100], [500, 500]], "widths_em": [12, 30, 12]},
            {"kind": "na", "centerline_em": [[500, 400], [800, 600]], "widths_em": [12, 30, 12]},
        ],
    }]
    (l1 / "master_skeleton.json").write_text(
        json.dumps({"morphology_macro": macro, "radical_bank": bank}, ensure_ascii=False),
        encoding="utf-8",
    )
    chassis = {"char": "澄", "ids_operator": "⿰",
               "components": ["水", "登"], "stroke_order_priors": ["heng", "shu", "na"]}
    res = retrieve_for_char(tmp_cfg, "no_l2_master", chassis, script="kai")
    assert res["prototype_source"] == "corpus_stage3_radical_bank"
    assert res["radical_available"] is True
    assert res["prototypes"]
    proto = res["prototypes"][0]
    assert proto["component_id"] == "水"
    assert proto["geometry"]["strokes"]
    assert proto["breakdown"]["component_hit"] == pytest.approx(0.65)
    # No geometry-less legacy bank is silently returned.
    assert res["fallback_reason"] is None


def test_retrieval_supplements_master_bank_with_missing_category_radicals(tmp_cfg: MoguConfig) -> None:
    l1 = tmp_cfg.paths.layer1_dir / "corpus_stage3" / "kai"
    l2 = tmp_cfg.paths.layer2_dir / "corpus_stage3" / "kai"
    l1.mkdir(parents=True, exist_ok=True)
    l2.mkdir(parents=True, exist_ok=True)
    strokes = [
        {"kind": "heng", "centerline_em": [[100, 200], [450, 200]], "widths_em": [12, 24, 12]},
        {"kind": "shu", "centerline_em": [[280, 100], [280, 800]], "widths_em": [12, 24, 12]},
    ]
    def proto(comp: str, slot: str) -> dict:
        return {
            "component": comp, "weight": 1.0, "count": 1, "schema_version": "radical-proto/2.0",
            "source_glyph_id": f"stage3:kai:{comp}", "slot": slot, "confidence": 0.7,
            "stroke_kind_signature": ["heng", "shu"], "bbox_em": [100, 100, 450, 800],
            "width_ratio": 0.35, "height_ratio": 0.7, "aspect_ratio": 0.5, "strokes": strokes,
        }
    (l1 / "master_skeleton.json").write_text(
        json.dumps({"radical_bank": [proto("木", "left")]}, ensure_ascii=False), encoding="utf-8"
    )
    # Top-30 master bank only contains 亻; the category bank already observed 木.
    (l2 / "master_abc.json").write_text(
        json.dumps({"master_key": "master_abc", "radical_bank": [proto("亻", "left")]}, ensure_ascii=False),
        encoding="utf-8",
    )
    chassis = {"char": "松", "ids_operator": "⿰", "components": ["木", "公"],
               "stroke_order_priors": ["heng", "shu"]}
    res = retrieve_for_char(tmp_cfg, "master_abc", chassis, script="kai")
    assert res["prototype_source"] == "corpus_stage3_radical_bank"
    assert res["radical_available"] is True
    assert res["prototypes"][0]["component_id"] == "木"
    assert res["prototypes"][0]["slot"] == "left"
    assert res["prototypes"][0]["breakdown"]["component_hit"] == pytest.approx(1.0)
