"""Regression tests for Mogu & cross-repo audit remediation."""

from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

from mogu.compose.constraints import YANSHI_SUPPORTED_STROKE_ACTIONS
from mogu.compose.request_builder import convert_mogu_style_pack_to_yanshi_ir
from mogu.config import YanshiConfig
from mogu.corpus.bridge import safe_filename, stage2_row_to_glyph_ir
from mogu.corpus.geometry_confidence import score_stage1_geometry
from mogu.corpus.stroke_geometry import _enforce_stroke_count, fit_cubic_beziers
from mogu.font.yanshi_qa import _evaluate_quality, attach_yanshi_qa_to_manifest, run_yanshi_font_qa
from mogu.orchestrator.runner import YanshiFitRunner, _filter_constraints_for_crop
from mogu.stats.physics_style import extract_physics_observation


def test_fit_cubic_beziers_two_point_segment_does_not_overshoot() -> None:
    segs, _ = fit_cubic_beziers([(0.0, 0.0), (300.0, 0.0)])
    assert len(segs) == 1
    seg = segs[0]
    assert seg["p0"] == [0.0, 0.0]
    assert seg["c1"] == [100.0, 0.0]
    assert seg["c2"] == [200.0, 0.0]
    assert seg["p1"] == [300.0, 0.0]


def test_enforce_stroke_count_splits_sharpest_corner_not_shallowest() -> None:
    # Chain has a 50-deg mild turn at x=20 and a 90-deg sharp corner at x=60 (both legs >= 7px)
    pts = [(0.0, 0.0), (20.0, 0.0), (40.0, 23.8), (60.0, 23.8), (60.0, 80.0)]
    chains = [{"points": pts, "length": 110.0, "merged_from": [0], "closed": False}]
    out, meta = _enforce_stroke_count(chains, expected=2, script="kai")
    assert len(out) == 2
    assert meta["splits"] == 1
    # Split must occur at the 90-deg corner (60.0, 23.8)
    endpoints = {(c["points"][-1], c["points"][0]) for c in out}
    assert any((60.0, 23.8) in (c["points"][0], c["points"][-1]) for c in out)


def test_geometry_confidence_empty_strokes_scores_zero_low() -> None:
    res = score_stage1_geometry([], {})
    assert res["score"] == 0.0
    assert res["level"] == "low"
    assert "no_strokes_extracted" in res["reasons"]


def test_yanshi_qa_fail_closed_on_missing_metrics_and_errors(tmp_path: Path, monkeypatch) -> None:
    ev = _evaluate_quality(
        {"metrics": {}},
        max_loss=0.38,
        min_iou=0.78,
        min_confidence=0.62,
        max_width_err=0.45,
    )
    assert ev["flagged"] is True
    assert any(f.startswith("missing_metric:") for f in ev["flags"])
    assert ev["metrics"]["soft_iou"] == 0.0

    # 1 pass + 1 error must NOT pass overall
    from mogu.font import yanshi_qa

    ttf = tmp_path / "dummy.ttf"
    ttf.write_bytes(b"dummy")
    monkeypatch.setattr(yanshi_qa, "render_ttf_glyph_image", lambda *a, **k: None)

    def fake_fit(img, ch, *a, **k):
        if ch == "坏":
            raise RuntimeError("boom")
        return {
            "glyphs": [{
                "quality": {
                    "confidence": 0.9,
                    "metrics": {
                        "total_loss": 0.1,
                        "soft_iou": 0.92,
                        "width_rel_err": 0.1,
                        "topology_ok": True,
                        "topology_count_ok": True,
                    },
                }
            }]
        }

    monkeypatch.setattr(yanshi_qa, "run_fit_single", fake_fit)
    custom_out = tmp_path / "custom_qa_dir"
    report = run_yanshi_font_qa(ttf, out_dir=custom_out, chars=["好", "坏"], limit=2, progress=False)
    assert report["passed"] is False
    assert report["error_count"] == 1
    assert report["status"] == "error"
    assert report["report_path"] == str(custom_out / "yanshi_qa.json")

    build_dir = tmp_path / "build"
    build_dir.mkdir()
    (build_dir / "manifest.json").write_text(json.dumps({"font_id": "f1"}), encoding="utf-8")
    manifest = attach_yanshi_qa_to_manifest(build_dir, report)
    assert manifest["yanshi_qa_status"] == "error"
    assert manifest["yanshi_qa"]["report_path"] == str(custom_out / "yanshi_qa.json")


def test_runner_fail_closed_when_binary_missing_and_dedupes_weight_map() -> None:
    runner = YanshiFitRunner(YanshiConfig(fit_bin="/nonexistent/yanshi-fit-missing-bin", cli_protocol="auto"))
    assert runner.detect_protocol() == "unavailable"
    caps = runner.probe_capabilities()
    assert all(v is False for v in caps.values())

    filtered = _filter_constraints_for_crop(
        {"glyph_id": "other/glyph", "weight_map_path": "/a.png", "weight_map": "/b.png", "global_hints": []},
        entry_glyph_id="target/glyph",
        char="永",
    )
    assert filtered is not None
    assert "weight_map_path" in filtered and "weight_map" not in filtered


def test_bridge_glyph_id_no_8char_prefix_collision_and_safe_filename() -> None:
    base = {
        "char": "永",
        "script": "kai",
        "calligrapher": "欧阳询",
        "source_id": "s1",
        "dataset_id": "ds",
        "strokes_z": zlib.compress(json.dumps([
            {"stroke_class": "heng", "entry_pt": [100, 200], "body_samples": [[450, 200]], "exit_pt": [800, 200], "width_samples_em": [40, 40, 40]}
        ]).encode("utf-8")),
    }
    ir1, _ = stage2_row_to_glyph_ir({**base, "record_id": "callitrain:00001"}, validate=False)
    ir2, _ = stage2_row_to_glyph_ir({**base, "record_id": "callitrain:00002"}, validate=False)
    assert ir1 is not None and ir2 is not None
    assert ir1["glyph_id"] != ir2["glyph_id"]
    sf = safe_filename("a/b:c\\d")
    assert "/" not in sf and ":" not in sf and "\\" not in sf


def test_physics_style_does_not_double_append_material_metrics() -> None:
    ir = {
        "material": {"water_load": 0.45, "tip_ink": 0.9},
        "glyphs": [{"strokes": [{"opacity": 0.85, "water": 0.4, "dry_brush": 0.2, "centerline": {"knots": []}}]}],
    }
    obs = extract_physics_observation(ir, char="永", record_id="r1")
    assert obs["material"]["water_load"] == [0.45]
    assert obs["material"]["stroke_opacity"] == [0.85]


def test_yanshi_supported_actions_and_style_pack_conversion() -> None:
    for act in ("fix_stroke", "extend", "shorten", "shift", "widen", "curve", "set_nib"):
        assert act in YANSHI_SUPPORTED_STROKE_ACTIONS
    sp_ir = convert_mogu_style_pack_to_yanshi_ir(
        {
            "created_from": {"glyph_count": 10, "total_glyphs": 12, "accepted_glyphs": 10},
            "material": {"median": {"ink_floor_luma": 0.12, "side_brush_ratio": 0.33}, "n_eff": 8.0},
            "warnings": ["w1"],
            "created_at": "2026-12-23T00:00:00Z",
            "input_files": ["a.json"],
        },
        master_id="ouyangxun",
        script="kai",
    )
    assert sp_ir is not None
    assert sp_ir["total_glyphs"] == 12
    assert sp_ir["accepted_glyphs"] == 10
    assert sp_ir["material"]["fitted_material"]["ink_floor_luma"] == 0.12
    assert sp_ir["material"]["side_brush_ratio"] == 0.33
    assert sp_ir["warnings"] == ["w1"]
    assert sp_ir["created_at"] == "2026-12-23T00:00:00Z"
    assert sp_ir["input_files"] == ["a.json"]
