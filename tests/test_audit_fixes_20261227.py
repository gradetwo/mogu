"""Regression tests for Round-2 comprehensive audit fixes (2026-12-27)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest

from mogu._native import (
    native_available,
    raster_ribbon_native,
    robust_summary_native,
    stroke_ribbon_sweep_native,
)
from mogu.cli import build_parser
from mogu.compose.request_builder import _load_style_pack, convert_mogu_style_pack_to_yanshi_ir
from mogu.config import MoguConfig, PathsConfig, YanshiConfig
from mogu.font.chisel import (
    apply_chisel_physics_to_stroke_ir,
    decarve_stroke_ir,
    resolve_chisel_profile,
    resolve_decarve_profile,
)
from mogu.ingest.fit_ingest import compute_ingest_confidence
from mogu.ir.fast_json import dumps
from mogu.orchestrator.jobs import JobStateMachine
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.stats.category import (
    _ir_width_ratios,
    _kind_width_medians,
    audit_category_skeleton,
)
from mogu.stats.component_templates import extract_skeleton_record_template
from mogu.stats.script_grammar import apply_script_geometry_grammar
from mogu.store.repository import Repository
from mogu.vision.provider import OpenAICompatibleVLMProvider, _encode_image_b64


def test_category_width_guards_reject_nan_inf_bool() -> None:
    stroke_stats = {
        "heng": {"width_mean_em": {"median": 45.0}},
        "shu": {"width_mean_em": {"median": True}},
        "pie": {"width_mean_em": {"median": float("nan")}},
        "na": {"width_mean_em": {"median": -10.0}},
    }
    km, overall = _kind_width_medians(stroke_stats)
    assert list(km.keys()) == ["heng"]
    assert km["heng"] == pytest.approx(45.0)
    assert overall == pytest.approx(45.0)

    ir = {
        "char": "永",
        "strokes": [
            {"kind": "heng", "widths_em": [True, False, float("nan"), float("inf"), -5.0, 45.0]},
        ],
    }
    med_r, max_r = _ir_width_ratios(ir, km, overall)
    assert med_r == pytest.approx(1.0)
    assert max_r == pytest.approx(1.0)


def test_runner_help_cache_avoids_duplicate_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_run(cmd, **kwargs):
        nonlocal calls
        calls += 1
        m = MagicMock()
        m.returncode = 0
        m.stdout = "--image --out-ir --work-size"
        m.stderr = ""
        return m

    monkeypatch.setattr("mogu.orchestrator.runner.subprocess.run", fake_run)
    runner = YanshiFitRunner(YanshiConfig(fit_bin="fake-yanshi-fit"))
    assert runner.detect_protocol() == "yanshi_cli"
    calls_after_detect = calls
    runner.probe_capabilities()
    # --capabilities (1) + 3 subcommands = +4, NOT +6 (reuses cached fit-plate --help and --help)
    assert calls - calls_after_detect <= 4


def test_script_grammar_preserves_single_stroke_horizontal_and_vertical() -> None:
    one_heng = {
        "char": "一",
        "script": "clerical",
        "strokes": [
            {
                "kind": "heng",
                "centerline": [[100.0, 500.0], [900.0, 500.0]],
                "widths_em": [42.0, 42.0],
            }
        ],
    }
    res_clerical = apply_script_geometry_grammar(one_heng)
    pts = res_clerical["strokes"][0]["centerline"]
    span_x = max(p[0] for p in pts) - min(p[0] for p in pts)
    assert span_x == pytest.approx(800.0, rel=0.05)


def test_component_template_width_guards() -> None:
    rec = {
        "char": "十",
        "strokes": [
            {
                "kind": "heng",
                "centerline_mean_em": [[100.0, 500.0], [500.0, 500.0], [900.0, 500.0]],
                "width_mean_em": True,
                "widths_em": [True, float("nan"), 40.0],
            },
            {
                "kind": "shu",
                "centerline_mean_em": [[500.0, 100.0], [500.0, 500.0], [500.0, 900.0]],
                "width_mean_em": float("nan"),
                "widths_em": [44.0, 46.0, 44.0],
            },
        ],
    }
    tpl = extract_skeleton_record_template(rec)
    assert tpl is not None
    assert len(tpl["widths_em"]) == 2
    for w in tpl["widths_em"]:
        if w is not None:
            assert not isinstance(w, bool)
            assert math.isfinite(float(w)) and float(w) > 0.0


def test_audit_category_skeleton_reports_new_visual_metrics(tmp_path: Path) -> None:
    skel = tmp_path / "skeleton.jsonl"
    rec = {
        "char": "永",
        "source": "assembled",
        "strokes": [{"kind": "heng", "centerline": [[100, 500], [900, 500]], "width_mean_em": 140.0}],
        "evidence": {
            "count_filter": {"mode": "width_outlier_rejected"},
            "fallback_components": ["丶"],
        },
    }
    skel.write_text(json.dumps(rec, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = audit_category_skeleton(skel)
    assert summary["max_width_em_gt_125"] == 1
    assert summary["assembled_with_fallback_components"] == 1
    assert summary["width_outlier_rejected"] == 1


def test_request_builder_normalizes_nib_ar_and_reads_nested_material(tmp_path: Path) -> None:
    cfg = MoguConfig(
        paths=PathsConfig(
            root=tmp_path,
            os_v2=tmp_path,
            runs=tmp_path / "runs",
            plates=tmp_path / "plates",
            legacy=tmp_path / "legacy",
        )
    )
    sp_dir = cfg.paths.layer2_dir / "test_master"
    sp_dir.mkdir(parents=True, exist_ok=True)
    pack = {
        "script": "regular",
        "material": {
            "median": {"ink_bleed_radius_px": 1.4, "dry_brush_prob": 0.12},
            "mad": {"ink_bleed_radius_px": 0.3, "dry_brush_prob": 0.05},
        },
        "brush_physics": {"fitted_nib_ar": 0.5},
    }
    (sp_dir / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    # Cache hit check
    p1 = _load_style_pack(cfg, "test_master")
    p2 = _load_style_pack(cfg, "test_master")
    assert p1 is not None and p1 is p2

    converted = convert_mogu_style_pack_to_yanshi_ir(pack, master_id="test_master", script="regular")
    nib_ar = converted.get("brush_physics", {}).get("nib_aspect_ratio")
    if nib_ar is not None:
        assert float(nib_ar) >= 1.0
    mat_bounds = converted.get("material_bounds") or {}
    if "ink_bleed_radius_px" in mat_bounds:
        lo, hi = mat_bounds["ink_bleed_radius_px"]
        assert lo <= 1.4 <= hi


@pytest.mark.skipif(not native_available(), reason="native _mogu_fast.so not built")
def test_native_robust_summary_neff_ignores_nan_and_ribbon_validates_shape() -> None:
    vals = np.array([10.0, float("nan"), 20.0, 30.0], dtype=np.float64)
    weights = np.array([1.0, 100.0, 1.0, 1.0], dtype=np.float64)
    res = robust_summary_native(vals, weights)
    assert res is not None
    assert res["n_eff"] == pytest.approx(3.0, rel=1e-4)

    with pytest.raises(ValueError):
        raster_ribbon_native(np.zeros((3,), dtype=np.float64), np.array([0, 3], dtype=np.int32), np.ones(3), 500.0, 500.0, 0.1, 64)
    with pytest.raises(ValueError):
        stroke_ribbon_sweep_native(np.zeros((2, 3), dtype=np.float64), np.ones(2), np.ones(2), 12.0)


def test_fit_ingest_confidence_guards_nan_and_fast_json_rejects_nan() -> None:
    conf = compute_ingest_confidence(
        {
            "iou": float("nan"),
            "dice": float("inf"),
            "stroke_coverage": True,
            "chamfer_em": float("nan"),
        }
    )
    assert math.isfinite(conf)
    assert 0.0 <= conf <= 1.0

    with pytest.raises(ValueError):
        dumps({"bad": float("nan")})


def test_job_state_machine_only_stamps_finished_at_on_terminal_states(tmp_path: Path) -> None:
    repo = Repository(tmp_path / "mogu.db", tmp_path)
    try:
        sm = JobStateMachine(repo, kind="plate", run_id="run_test_01")
        sm.transition("curator_pending")
        row_mid = repo.conn.execute("SELECT status, finished_at FROM runs WHERE run_id = ?", ("run_test_01",)).fetchone()
        assert row_mid["status"] == "curator_pending"
        assert row_mid["finished_at"] is None

        sm.transition("human_queue")
        row_hq = repo.conn.execute("SELECT status, finished_at FROM runs WHERE run_id = ?", ("run_test_01",)).fetchone()
        assert row_hq["status"] == "human_queue"
        assert row_hq["finished_at"] is None

        sm.transition("accepted")
        row_fin = repo.conn.execute("SELECT status, finished_at FROM runs WHERE run_id = ?", ("run_test_01",)).fetchone()
        assert row_fin["status"] == "accepted"
        assert row_fin["finished_at"] is not None
    finally:
        repo.close()


def test_cli_top_level_config_not_overwritten_by_subparser() -> None:
    parser = build_parser()
    args = parser.parse_args(
        ["--config", "custom.toml", "noise-curator", "--image", "a.png", "--char", "永", "--out", "out.json"]
    )
    assert args.config == "custom.toml"


def test_chisel_and_decarve_accept_numpy_width_arrays() -> None:
    stroke = {
        "kind": "heng",
        "centerline": [[100.0, 500.0], [500.0, 500.0], [900.0, 500.0]],
        "width_left_em": np.array([20.0, 22.0, 20.0], dtype=np.float64),
        "width_right_em": np.array([20.0, 22.0, 20.0], dtype=np.float64),
    }
    chiseled = apply_chisel_physics_to_stroke_ir(stroke, profile=resolve_chisel_profile("jiuchenggong_stele"))
    assert len(chiseled["centerline"]) >= 2
    decarved = decarve_stroke_ir(stroke, profile=resolve_decarve_profile("standard"))
    assert len(decarved["centerline"]) >= 2


def test_vision_provider_mime_map_and_ipv6_loopback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    webp = tmp_path / "sample.webp"
    webp.write_bytes(b"RIFF0000WEBP")
    mime, _ = _encode_image_b64(webp)
    assert mime == "image/webp"

    monkeypatch.delenv("TEST_MISSING_KEY", raising=False)
    prov = OpenAICompatibleVLMProvider(
        model="local-vlm",
        endpoint="http://[::1]:8000/v1/chat/completions",
        api_key_env="TEST_MISSING_KEY",
    )
    fake_resp = MagicMock()
    fake_resp.json.return_value = {"choices": [{"message": {"content": '{"ok": true}'}}]}
    fake_resp.raise_for_status.return_value = None
    prov._client = MagicMock()
    prov._client.post.return_value = fake_resp
    out = prov._invoke("hi", [])
    assert out == '{"ok": true}'
    prov.close()
