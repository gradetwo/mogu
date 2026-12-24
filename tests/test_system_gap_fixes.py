"""Regression tests for the 2026-12 system-gap fixes (skeleton bridge, contours, QA, style)."""

from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

from mogu.corpus.bridge import load_category_skeleton_irs, skeleton_row_to_glyph_ir
from mogu.corpus.stage01 import _classify_stroke
from mogu.font.builder import (
    build_ttf_font,
    glyph_style_descriptor,
    style_distance_to_centroid,
    _style_centroid,
)
from mogu.font.union import union_and_validate_polygons
from mogu.orchestrator.pipelines import run_font_pipeline
from mogu.stats.script_grammar import apply_script_geometry_grammar

from .conftest import make_sample_ir


def _skel_row(char: str, *, source: str = "assembled", script: str = "seal") -> dict:
    return {
        "char": char,
        "script": script,
        "source": source,
        "n_observed_glyphs": 0,
        "n_observed_masters": 0,
        "confidence": 0.4,
        "builder_version": "test",
        "layout": {"component_boxes_em": [[200, 100, 800, 900]], "zhonggong_ratio": 0.35},
        "strokes": [
            {"index": 1, "kind": "heng", "slot": 0, "centerline_mean_em": [[200, 300], [800, 260]], "width_mean_em": 80.0},
            {"index": 2, "kind": "shu", "slot": 0, "centerline_mean_em": [[500, 100], [500, 900]], "width_mean_em": 90.0},
        ],
    }


def _write_skel(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def test_skeleton_bridge_validates_and_skips_radicals(tmp_path: Path) -> None:
    p = tmp_path / "skeleton.jsonl"
    _write_skel(p, [_skel_row("永"), _skel_row("⺀", source="observed"), _skel_row("国", source="mixed")])
    ir, reason = skeleton_row_to_glyph_ir(_skel_row("永"), script="seal")
    assert reason is None and ir is not None
    assert ir["provenance"]["provenance_grade"] == "synthetic"
    assert ir["provenance"]["skeleton_source"] == "assembled"
    assert len(ir["strokes"]) == 2
    bad, why = skeleton_row_to_glyph_ir(_skel_row("⺀"), script="seal")
    assert bad is None and why == "non_hanzi"

    all_irs = load_category_skeleton_irs(p, script="seal")
    assert [g["char"] for g in all_irs] == ["永", "国"]
    filtered = load_category_skeleton_irs(p, script="seal", exclude_chars={"永"})
    assert [g["char"] for g in filtered] == ["国"]
    only_assembled = load_category_skeleton_irs(p, script="seal", exclude_chars={"永"}, include_observed=False)
    assert [g["char"] for g in only_assembled] == ["国"]


def test_stage1_stroke_classifier_recovers_pie_ti_dian() -> None:
    # canonical angle in image frame (y down), chord in 0..1000 em
    assert _classify_stroke(-45.0, 300.0, 0, 0) == "pie"
    assert _classify_stroke(-45.0, 200.0, 0, 0) == "ti"
    assert _classify_stroke(-45.0, 120.0, 0, 0) == "dian"
    assert _classify_stroke(45.0, 300.0, 0, 0) == "na"
    assert _classify_stroke(41.0, 120.0, 0, 0) == "dian"
    assert _classify_stroke(2.0, 300.0, 0, 0) == "heng"
    assert _classify_stroke(88.0, 300.0, 0, 0) == "shu"


def test_script_grammar_enforces_clerical_and_seal_aspect() -> None:
    base = _skel_row("国", script="clerical")
    rec = apply_script_geometry_grammar(base)
    xs = [p[0] for st in rec["strokes"] for p in st["centerline_mean_em"]]
    ys = [p[1] for st in rec["strokes"] for p in st["centerline_mean_em"]]
    assert (max(xs) - min(xs)) / (max(ys) - min(ys)) >= 1.09
    assert rec["evidence"]["script_grammar"]["script"] == "clerical"

    tall = _skel_row("国", script="seal")
    tall["strokes"] = [
        {"index": 1, "kind": "heng", "slot": 0, "centerline_mean_em": [[100, 300], [900, 300]], "width_mean_em": 50.0},
        {"index": 2, "kind": "shu", "slot": 0, "centerline_mean_em": [[500, 100], [500, 900]], "width_mean_em": 50.0},
    ]
    out = apply_script_geometry_grammar(tall)
    xs = [p[0] for st in out["strokes"] for p in st["centerline_mean_em"]]
    ys = [p[1] for st in out["strokes"] for p in st["centerline_mean_em"]]
    assert (max(xs) - min(xs)) / (max(ys) - min(ys)) <= 0.89
    obs = _skel_row("国", script="clerical", source="observed")
    before = json.dumps(obs, sort_keys=True)
    assert json.dumps(apply_script_geometry_grammar(obs), sort_keys=True) == before


def test_union_cleanup_removes_tiny_island_and_spike() -> None:
    sq = [(100.0, 100.0), (500.0, 100.0), (500.0, 500.0), (100.0, 500.0)]
    tiny = [(600.0, 600.0), (603.0, 600.0), (603.0, 603.0), (600.0, 603.0)]
    sq_spike = [
        (100.0, 100.0), (500.0, 100.0), (500.0, 299.0), (760.0, 299.0),
        (760.0, 300.0), (500.0, 300.0), (500.0, 500.0), (100.0, 500.0),
    ]
    contours, stats = union_and_validate_polygons([sq_spike, tiny], min_area_ratio=0.005, upm=1000.0)
    assert stats["contour_count"] == 1
    assert stats["hole_count"] == 0
    # the hairline spike tip at x=760 must be opened away (kept within the main body)
    max_x = max(x for ring in contours for x, _y in ring)
    assert max_x < 740.0


def test_style_descriptor_and_distance_prefers_consistent_variant() -> None:
    narrow = make_sample_ir(char="永", glyph_id="m/w/永/a")
    wide = make_sample_ir(char="永", glyph_id="m/w/永/b")
    for st in wide["strokes"]:
        for p in st["centerline_em"]:
            p[0] = 500.0 + (p[0] - 500.0) * 1.8
    d_narrow = glyph_style_descriptor(narrow)
    d_wide = glyph_style_descriptor(wide)
    assert d_narrow is not None and d_wide is not None
    centroid = _style_centroid([d_narrow, d_narrow, d_narrow, d_narrow])
    assert style_distance_to_centroid(d_narrow, centroid) < style_distance_to_centroid(d_wide, centroid)


def test_charset_skips_are_reported_not_silent(tmp_cfg) -> None:
    irs = [
        make_sample_ir(char="永", glyph_id="m/w/永/0"),
        make_sample_ir(char="和", glyph_id="m/w/和/1"),
    ]
    res = build_ttf_font(tmp_cfg, master_id="m", glyph_irs=irs, charset="永", weight="Regular")
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["skipped_by_charset"] == 1
    assert manifest["skipped_by_charset_chars"] == ["和"]
    assert any("skipped_by_charset" in w for w in manifest["warnings"])


def test_font_pipeline_qa_defaults_and_skeleton_flag() -> None:
    sig = inspect.signature(run_font_pipeline)
    assert sig.parameters["yanshi_qa_limit"].default == 24
    assert sig.parameters["yanshi_qa_apply"].default is True
    assert sig.parameters["include_skeletons"].default is True


def test_font_pipeline_bridges_skeleton_and_records_manifest(tmp_cfg, tmp_repo) -> None:
    from mogu.corpus.bridge import ingest_stage2_glyphs, master_key_for
    from .test_corpus_bridge import _seed_stage2

    callig = "桥接家"
    _seed_stage2(
        tmp_repo, record_id="bridge000000001", char="永", script="running",
        callig=callig, source_id="src_bridge",
    )
    res = ingest_stage2_glyphs(tmp_cfg, tmp_repo, scripts=["running"], progress=False)
    assert res["persisted"] == 1
    mid = master_key_for(callig, "running")
    skel_dir = tmp_cfg.paths.layer1_dir / "running"
    skel_dir.mkdir(parents=True, exist_ok=True)
    _write_skel(skel_dir / "skeleton.jsonl", [_skel_row("和", source="assembled", script="running")])

    out = run_font_pipeline(
        tmp_cfg, tmp_repo, master_id=mid, style=None, charset="永和",
        render_only=True, max_overview_pages=1, yanshi_qa=False,
    )
    assert out["compiled_count"] == 2
    assert out["l1_skeleton_bridged_count"] == 1
    manifest = json.loads(Path(out["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["l1_skeleton_bridged_count"] == 1
    assert manifest["l1_skeleton_source"] == "layer1_categories/running/skeleton.jsonl"
