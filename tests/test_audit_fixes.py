"""Comprehensive verification suite for all Mogu v2 audit fixes (P0-1 through P0-10 & P1)."""

from __future__ import annotations

import json
import re
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mogu.cli import main as cli_main
from mogu.compose.candidates import CandidateRecord
from mogu.compose.constraints import build_agent_constraints
from mogu.config import VisionConfig, YanshiConfig, load_config
from mogu.font.builder import build_ttf_font
from mogu.font.outlines import stroke_ir_to_polygon
from mogu.font.render import render_font_qa_sheets, verify_ttf_raster_ink
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.ir.plate_adapter import is_plate_ir, split_plate_ir_to_glyph_irs
from mogu.ir.validate import validate_constraints, validate_verdict, validate_ir_or_plate
from mogu.orchestrator.pipelines import run_font_pipeline, run_plate_pipeline, run_unseen_pipeline
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.stats.alignment import match_strokes_hungarian
from mogu.stats.category import build_category_skeleton
from mogu.stats.master_style import build_master_style_pack
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository
from mogu.vision.panels import detect_auto_crop_boxes
from mogu.vision.provider import (
    CachedVLMProvider,
    FixtureVLMProvider,
    compute_vlm_cache_key,
    create_vlm_provider,
)
from mogu.vision.roles.blind_rank import run_blind_rank
from mogu.vision.roles.curator import run_vision_curator
from mogu.vision.roles.font_qa import run_font_qa
from mogu.vision.roles.style_auditor import run_style_auditor


def _make_sample_glyph_ir(
    *,
    glyph_id: str = "ouyang_xun_w1_0001_u6C38",
    char: str = "永",
    script: str = "kai",
    master_id: str = "ouyang_xun",
    work_id: str = "jiuchenggong",
    stroke_shift: float = 0.0,
    reorder: bool = False,
    omit_nib_on_first: bool = False,
) -> dict[str, Any]:
    s1: dict[str, Any] = {
        "stroke_index": 0,
        "kind": "heng",
        "component_id": "水",
        "component_slot": "single",
        "centerline_em": [[200.0 + stroke_shift, 300.0], [500.0, 290.0], [800.0, 280.0]],
        "widths_em": [52.0, 44.0, 56.0],
        "width_left_em": [30.0, 24.0, 32.0],
        "width_right_em": [22.0, 20.0, 24.0],
        "entry_style": "hidden_tip",
        "exit_style": "return_tip",
    }
    if not omit_nib_on_first:
        s1["nib_angle_deg"] = 42.0
        s1["nib_ar"] = 0.48
    s2: dict[str, Any] = {
        "stroke_index": 1,
        "kind": "shu",
        "component_id": "水",
        "component_slot": "single",
        "centerline_em": [[500.0, 180.0], [500.0, 520.0], [500.0, 840.0]],
        "widths_em": [60.0, 52.0, 48.0],
        "width_left_em": [32.0, 26.0, 24.0],
        "width_right_em": [28.0, 26.0, 24.0],
        "entry_style": "exposed_tip",
        "exit_style": "tapered",
        "nib_angle_deg": 45.0,
        "nib_ar": 0.53,
    }
    strokes = [s2, s1] if reorder else [s1, s2]
    for i, st in enumerate(strokes):
        st["stroke_index"] = i
    return {
        "schema_version": "callig-ir/2.0",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "glyph_id": glyph_id,
        "char": char,
        "script": script,
        "provenance": {
            "master_id": master_id,
            "work_id": work_id,
            "provenance_grade": "authentic",
            "plate_id": "p01",
            "yanshi_version": "0.3.1",
        },
        "metrics": {"soft_iou": 0.91, "coverage": 0.95},
        "quality": {"confidence": 0.92, "accepted": True},
        "material": {"brush_name": "jianhao_medium", "water_load": 0.45, "tip_ink": 0.85},
        "strokes": strokes,
    }


def _make_yanshi_plate_ir() -> dict[str, Any]:
    """Realistic PlateIR matching real yanshi-fit output structure from audit report Section 7."""
    return {
        "ir_version": "callig-ir/2.0",
        "kind": "plate_ir",
        "producer": {"tool": "yanshi-fit", "version": "0.3.2"},
        "source": {"plate_id": "stele_001", "script": "kai", "image": "plate.png"},
        "material": {"brush_name": "langhao_medium", "water_load": 0.42},
        "plate_stats": {"glyph_count": 2, "mean_iou": 0.89},
        "glyphs": [
            {
                "char": "永",
                "source_crop": {"x": 10, "y": 20, "w": 120, "h": 120},
                "source_to_em": {"tx": 0.0, "ty": 0.0, "sx": 1.0, "sy": 1.0},
                "quality": {
                    "confidence": 0.91,
                    "metrics": {"soft_iou": 0.90, "coverage": 0.94},
                },
                "strokes": [
                    {
                        "kind": "heng",
                        "centerline": {"knots": [[180, 320], [500, 310], [820, 300]]},
                        "width_profile": [54.0, 46.0, 56.0],
                    },
                    {
                        "kind": "shu",
                        "centerline": {"knots": [[500, 160], [500, 840]]},
                        "width_profile": [58.0, 50.0],
                    },
                ],
            },
            {
                "char": "和",
                "source_crop": {"x": 140, "y": 20, "w": 120, "h": 120},
                "quality": {
                    "confidence": 0.88,
                    "metrics": {"soft_iou": 0.88, "coverage": 0.92},
                },
                "strokes": [
                    {
                        "kind": "pie",
                        "centerline": {"knots": [[380, 180], [220, 320]]},
                        "width_profile": [44.0, 30.0],
                    },
                    {
                        "kind": "shu",
                        "centerline": {"knots": [[320, 260], [320, 820]]},
                        "width_profile": [52.0, 44.0],
                    },
                ],
            },
        ],
    }


def _make_ink_png(path: Path, *, boxes: list[tuple[int, int, int, int]] | None = None, size: tuple[int, int] = (256, 256)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, (255, 255, 255))
    draw = ImageDraw.Draw(img)
    for x0, y0, x1, y1 in (boxes or [(60, 60, 196, 196)]):
        draw.rectangle([x0, y0, x1, y1], fill=(20, 20, 20))
    img.save(path)
    return path


# ---------------------------------------------------------------------------
# P0-5: Zero `requests` import hygiene guard
# ---------------------------------------------------------------------------
def test_no_requests_import_in_src() -> None:
    src_root = Path(__file__).resolve().parent.parent / "src" / "mogu"
    offenders: list[str] = []
    for py_file in sorted(src_root.rglob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        if re.search(r"(?m)^\s*(import\s+requests|from\s+requests\b)", text):
            offenders.append(str(py_file))
    assert offenders == [], f"Forbidden `requests` import found in: {offenders}"


# ---------------------------------------------------------------------------
# P0-1: Real yanshi-fit PlateIR adapter, validation & ingest
# ---------------------------------------------------------------------------
def test_yanshi_plate_ir_split_validate_and_ingest(tmp_path: Path) -> None:
    plate_ir = _make_yanshi_plate_ir()
    assert is_plate_ir(plate_ir)
    assert len(validate_ir_or_plate(plate_ir)) == 2

    glyph_irs = split_plate_ir_to_glyph_irs(plate_ir, default_master_id="ouyang_xun", default_work_id="stele_w1")
    assert len(glyph_irs) == 2
    assert glyph_irs[0]["char"] == "永"
    assert glyph_irs[0]["metrics"]["soft_iou"] == 0.90
    assert glyph_irs[0]["strokes"][0]["centerline_em"] == [[180.0, 320.0], [500.0, 310.0], [820.0, 300.0]]
    assert len(glyph_irs[0]["strokes"][0]["widths_em"]) == 3

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    run_dir = tmp_path / "yanshi_run"
    run_dir.mkdir()
    (run_dir / "plate_ir.json").write_text(json.dumps(plate_ir, ensure_ascii=False), encoding="utf-8")

    summary = ingest_fit_run(cfg, repo, blobs, run_dir=run_dir, master_id="ouyang_xun", work_id="stele_w1")
    assert len(summary["ingested"]) == 2
    assert len(summary.get("failed", [])) == 0
    rows = repo.query_glyphs(master_id="ouyang_xun")
    assert {r["char"] for r in rows} == {"永", "和"}
    repo.close()


# ---------------------------------------------------------------------------
# P0-2: Dual CLI protocol runner (yanshi_cli & v2_request)
# ---------------------------------------------------------------------------
def test_runner_supports_real_yanshi_cli_protocol(tmp_path: Path) -> None:
    fake_bin = tmp_path / "fake-yanshi-fit"
    plate_ir = _make_yanshi_plate_ir()
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib, sys
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd")
fp = sub.add_parser("fit-plate")
fp.add_argument("--image", required=True)
fp.add_argument("--text", required=True)
fp.add_argument("--script", required=True)
fp.add_argument("--work-size", type=int, default=256)
fp.add_argument("--out-ir", required=True)
fp.add_argument("--validate-ir", action="store_true")
fp.add_argument("--out-residual-dir", default="")
fp.add_argument("--constraints", default="")
fp.add_argument("--out-compare", default="")
fp.add_argument("--master", default="")
args = p.parse_args()
out = pathlib.Path(args.out_ir)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({json.dumps(plate_ir, ensure_ascii=False)}, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    plate_img = _make_ink_png(tmp_path / "plate.png")
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto", work_size=256))
    assert runner.detect_protocol() == "yanshi_cli"

    manifest = {
        "schema_version": "crop-manifest/1.0",
        "plate_id": "stele_001",
        "glyphs": [{"char": "永", "action": "keep"}, {"char": "和", "action": "keep"}],
    }
    res = runner.fit_plate(manifest, tmp_path / "run_cli", plate_image=plate_img, script="kai")
    assert res.returncode == 0
    assert res.protocol == "yanshi_cli"
    assert (res.out_dir / "plate_ir.json").exists()


# ---------------------------------------------------------------------------
# P0-4: Unified agent_constraints schema + topology/global hints + scale clamp
# ---------------------------------------------------------------------------
def test_agent_constraints_schema_sync_and_clamping(tmp_path: Path) -> None:
    ir_doc = _make_sample_glyph_ir(glyph_id="g_001", char="永")
    verdict = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": "vc_123456",
        "role": "fit_critic",
        "task": {"glyph_id": "g_001", "round": 1},
        "verdict": "revise",
        "hard_veto": ["merged_strokes"],
        "defects": [
            {
                "stroke_id": 0,
                "severity": "major",
                "param_hint": {"action": "widen_body", "scale": 9.5},
            },
            {
                "stroke_id": 1,
                "severity": "critical",
                "param_hint": {"action": "split_stroke", "split_ratio": 0.5},
            },
            {
                "stroke_id": 0,
                "severity": "minor",
                "param_hint": {"action": "illegal_unknown_action"},
            },
        ],
    }
    doc, needs_review = build_agent_constraints(
        verdict,
        ir_doc,
        tmp_path / "wm.png",
        global_hints={"rebalance_zhonggong": 0.36},
    )
    validate_constraints(doc)
    assert needs_review is True
    assert doc["round"] == 1
    assert doc["from_verdict_id"] == "vc_123456"
    assert doc["hard_veto"] == ["merged_strokes"]
    assert len(doc["stroke_constraints"]) == 1
    assert doc["stroke_constraints"][0]["scale"] == 2.0
    assert len(doc["topology_actions"]) == 1
    assert doc["topology_actions"][0]["action"] == "split_stroke"
    assert doc["global_hints"]["rebalance_zhonggong"] == 0.36


# ---------------------------------------------------------------------------
# P0-8: Vision provider cache key, fail-fast, raw logs, batching, curator, roles
# ---------------------------------------------------------------------------
def test_vision_provider_hardening_and_roles(tmp_path: Path) -> None:
    # 1. Fail-fast on missing model_<role>
    with pytest.raises(ValueError, match="model_fit_critic"):
        create_vlm_provider(VisionConfig(provider="openai_compatible", model_fit_critic=""), role="fit_critic")

    # 2. Cache key includes prompt_sha256, temperature, seed, provider
    k1 = compute_vlm_cache_key(
        role="fit_critic", prompt="prompt A", prompt_version="1.0", model="m1", provider="p1", img_hashes=["abc"], temperature=0.0, seed=1
    )
    k2 = compute_vlm_cache_key(
        role="fit_critic", prompt="prompt B", prompt_version="1.0", model="m1", provider="p1", img_hashes=["abc"], temperature=0.0, seed=1
    )
    k3 = compute_vlm_cache_key(
        role="fit_critic", prompt="prompt A", prompt_version="1.0", model="m1", provider="p1", img_hashes=["abc"], temperature=0.2, seed=1
    )
    k4 = compute_vlm_cache_key(
        role="fit_critic", prompt="prompt A", prompt_version="1.0", model="m1", provider="p2", img_hashes=["abc"], temperature=0.0, seed=1
    )
    assert len({k1, k2, k3, k4}) == 4

    # 3. CachedVLMProvider raw logging + concurrent batch execution
    img1 = _make_ink_png(tmp_path / "i1.png")
    img2 = _make_ink_png(tmp_path / "i2.png", boxes=[(40, 40, 120, 120)])
    raw_dir = tmp_path / "vlm_raw"
    inner = FixtureVLMProvider(
        {
            "fit_critic": [
                {"verdict": "pass", "scores": {"overall": 92}},
                {"verdict": "pass", "scores": {"overall": 95}},
            ]
        },
        raw_log_dir=raw_dir,
    )
    cached = CachedVLMProvider(inner, cache_dir=tmp_path / "vlm_cache", raw_log_dir=raw_dir)
    batch_res = cached.complete_json_batch(
        [
            {"role": "fit_critic", "prompt": "p1", "prompt_version": "1.0", "image_paths": [img1]},
            {"role": "fit_critic", "prompt": "p2", "prompt_version": "1.0", "image_paths": [img2]},
        ],
        max_concurrency=2,
    )
    assert len(batch_res) == 2
    assert list(raw_dir.glob("*.raw.json"))

    # 4. Curator deterministic auto-cropper + coordinate rescaling
    plate_img = _make_ink_png(
        tmp_path / "big_plate.png",
        boxes=[(100, 100, 400, 400), (600, 100, 900, 400)],
        size=(2400, 1200),
    )
    auto_boxes = detect_auto_crop_boxes(plate_img)
    assert len(auto_boxes) == 2
    # Curator returns overlay-space boxes when coordinate_space="overlay_px" -> must rescale to original 2400x1200!
    cur_prov = FixtureVLMProvider(
        {
            "curator": {
                "schema_version": "crop-manifest/1.0",
                "plate_id": "p_big",
                "plate_usable": True,
                "reading_order": ["永"],
                "coordinate_space": "overlay_px",
                "chars": [
                    {
                        "order": 1,
                        "text": "永",
                        "script": "kai",
                        "quality": "A",
                        "confidence": 0.95,
                        "crop_box": {"x": 400, "y": 67, "w": 200, "h": 200},
                    },
                ],
            }
        }
    )
    manifest = run_vision_curator(cur_prov, plate_id="p_big", plate_image=plate_img, out_dir=tmp_path / "cur_out")
    assert manifest["chars"][0]["crop_box"]["x"] >= 590  # rescaled by ~1.5x from 1600px overlay to 2400px original

    # 5. BlindRank, StyleAuditor, FontQA task schema fields & human_rejected hard_veto
    br_prov = FixtureVLMProvider(
        {
            "blind_rank": {
                "verdict": "pass",
                "winner": "A",
                "scores": {"overall": 91.0, "structure": 90.0, "style_likeness": 91.0},
                "checklist": {"missing_stroke": False},
                "defects": [],
                "needs_human": False,
                "rationale": "Candidate A best matches authentic exemplar",
                "hard_veto": [],
                "confidence": 0.9,
            }
        }
    )
    cands = [
        CandidateRecord(candidate_id="c1", ir_path=tmp_path / "c1.json", render_path=img1, energy=0.1, dhash="", energy_breakdown={}),
        CandidateRecord(candidate_id="c2", ir_path=tmp_path / "c2.json", render_path=img2, energy=0.2, dhash="", energy_breakdown={}),
    ]
    v_br, winner_id, _ = run_blind_rank(
        br_prov, char="永", script="kai", master_id="ouyang_xun", candidates=cands, reference_paths=[img1], out_dir=tmp_path / "br"
    )
    assert winner_id is not None
    assert v_br["task"]["glyph_id"] and v_br["task"]["round"] == 1

    sa_prov = FixtureVLMProvider(
        {
            "style_auditor": {
                "verdict": "pass",
                "scores": {"overall": 90.0, "structure": 89.0, "style_likeness": 91.0},
                "checklist": {"style_drift": False},
                "defects": [],
                "needs_human": False,
                "rationale": "No style drift observed",
                "hard_veto": [],
                "confidence": 0.88,
            }
        }
    )
    v_sa = run_style_auditor(
        sa_prov,
        master_id="ouyang_xun",
        script="kai",
        sample_paths=[img1],
        reference_paths=[img2],
        factual_stats={"n": 1},
        out_dir=tmp_path / "sa",
    )
    assert v_sa["task"]["glyph_id"] and v_sa["task"]["round"] == 1

    fq_prov = FixtureVLMProvider(
        {
            "font_qa": {
                "verdict": "reject",
                "scores": {"overall": 40.0, "structure": 40.0},
                "checklist": {"blank_glyph": False},
                "defects": [],
                "needs_human": True,
                "rationale": "Rejected by human reviewer",
                "hard_veto": ["human_rejected"],
                "confidence": 0.95,
            }
        }
    )
    v_fq = run_font_qa(
        fq_prov,
        build_id="b1",
        master_id="ouyang_xun",
        specimen_paths=[img1],
        coverage_report={},
        manifest_summary={},
    )
    validate_verdict(v_fq)
    assert v_fq["task"]["glyph_id"] == "font_qa:b1"


# ---------------------------------------------------------------------------
# P0-7 & P0-3: Asymmetric outlines, charset filter, outline cache, paginated specimens, raster check, CLI font build/qa
# ---------------------------------------------------------------------------
def test_font_plane_asymmetric_outlines_charset_pagination_and_cli(tmp_path: Path) -> None:
    # 1. Asymmetric width_left_em / width_right_em changes polygon geometry
    st_asym = {
        "centerline_em": [[200.0, 500.0], [800.0, 500.0]],
        "widths_em": [40.0, 40.0],
        "width_left_em": [60.0, 60.0],
        "width_right_em": [10.0, 10.0],
    }
    st_sym = {
        "centerline_em": [[200.0, 500.0], [800.0, 500.0]],
        "widths_em": [40.0, 40.0],
    }
    poly_asym = stroke_ir_to_polygon(st_asym)
    poly_sym = stroke_ir_to_polygon(st_sym)
    max_y_asym = max(p[1] for p in poly_asym)
    max_y_sym = max(p[1] for p in poly_sym)
    assert max_y_asym > max_y_sym + 15.0

    # 2. Build TTF with charset filter, contour caching, and vertical_gsub_supported: false
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    irs = [
        _make_sample_glyph_ir(glyph_id="g_yong", char="永"),
        _make_sample_glyph_ir(glyph_id="g_he", char="和"),
        _make_sample_glyph_ir(glyph_id="g_da", char="大"),
    ]
    res1 = build_ttf_font(cfg, master_id="ouyang_xun", glyph_irs=irs, charset="永和", build_id="b_filter")
    assert res1.compiled_count == 2
    manifest1 = json.loads(res1.manifest_path.read_text(encoding="utf-8"))
    assert manifest1["capabilities"]["vertical_gsub_supported"] is True
    assert manifest1["skipped_by_charset"] == 1

    # Rebuild hits contour cache
    res2 = build_ttf_font(cfg, master_id="ouyang_xun", glyph_irs=irs, charset="永和大", build_id="b_cached", inject_basic_glyphs=False)
    assert res2.compiled_count == 3
    assert res2.cache_hits == 2

    # 3. Paginated overview (page_size=2 over 3 chars -> 2 pages) + FreeType raster check
    sheets = render_font_qa_sheets(res2.ttf_path, tmp_path / "qa_sheets", page_size=2)
    assert sheets["overview_page_count"] == 2
    assert len(sheets["overview_paths"]) == 2
    assert sheets["raster_check"]["passed"] is True
    assert sheets["raster_check"]["blank_count"] == 0
    raster = verify_ttf_raster_ink(res2.ttf_path)
    assert raster["passed"] is True

    # 4. CLI `font build` does not crash and registers in SQLite
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    for ir in irs:
        ir_p = cfg.paths.glyphs_dir / f"{ir['glyph_id']}.json"
        ir_p.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        repo.insert_glyph(ir, ir_path=ir_p)
    repo.close()

    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{tmp_path}"\n', encoding="utf-8")
    rc = cli_main(["--config", str(cfg_path), "font", "build", "--master", "ouyang_xun", "--charset", "gb2312"])
    assert rc == 0


# ---------------------------------------------------------------------------
# P0-10 & P1: Alignment, observed category skeleton, master style by_component_slot & shrinkage, ON CONFLICT DO UPDATE
# ---------------------------------------------------------------------------
def test_stats_alignment_component_slot_shrinkage_and_upsert(tmp_path: Path) -> None:
    # 1. Hungarian matching handles reordered strokes by kind + geometry
    c_heng = np.linspace([200.0, 300.0], [800.0, 300.0], 16)
    c_shu = np.linspace([500.0, 180.0], [500.0, 840.0], 16)
    matches = match_strokes_hungarian(
        [c_heng, c_shu],
        [c_shu, c_heng],
        ref_kinds=["heng", "shu"],
        cand_kinds=["shu", "heng"],
    )
    assert dict((r, c) for r, c, _ in matches) == {0: 1, 1: 0}

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)

    ir1 = _make_sample_glyph_ir(glyph_id="ouyang_xun_g001", char="永", stroke_shift=0.0, reorder=False, omit_nib_on_first=True)
    ir2 = _make_sample_glyph_ir(glyph_id="ouyang_xun_g002", char="永", stroke_shift=6.0, reorder=True, omit_nib_on_first=False)
    for ir in (ir1, ir2):
        p = cfg.paths.glyphs_dir / f"{ir['glyph_id']}.json"
        p.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        repo.insert_glyph(ir, ir_path=p)

    # Record a verdict for g1, then re-insert g1 (ON CONFLICT DO UPDATE must preserve verdict row)
    repo.set_verdict(
        {
            "schema_version": "agent-verdict/1.0",
            "verdict_id": "v_keep_1",
            "role": "fit_critic",
            "task": {"glyph_id": "ouyang_xun_g001", "round": 1},
            "inputs": {"panel_sha256": "abc", "model": "m", "provider": "fixture", "prompt_version": "1.0"},
            "verdict": "pass",
            "scores": {"overall": 91.0, "structure": 90.0},
            "checklist": {"missing_stroke": False},
            "defects": [],
            "hard_veto": [],
            "needs_human": False,
            "rationale": "Looks good",
            "confidence": 0.91,
        }
    )
    repo.insert_glyph(ir1, ir_path=cfg.paths.glyphs_dir / "ouyang_xun_g001.json")
    assert len(repo.get_verdicts(glyph_id="ouyang_xun_g001")) == 1

    # L1 observed category skeleton stores width_means & centerline_stds in npz
    meta = build_category_skeleton(cfg, repo, script="kai", full_charset=False)
    assert meta["counts"]["observed"] == 1
    npz = np.load(cfg.paths.layer1_dir / "kai" / "skeleton.npz")
    assert "width_means" in npz.files and "centerline_stds" in npz.files

    # L2 master style populates by_component_slot, handles partial nib fields, and shrinks multiple stroke tokens
    sp = build_master_style_pack(cfg, repo, master_id="ouyang_xun")
    assert "水@single" in sp["style_tokens"]["by_component_slot"]
    assert "shrunk_fields" in sp["shrinkage_to_category"]["heng"]
    assert len(sp["shrinkage_to_category"]["heng"]["shrunk_fields"]) >= 3
    # 高层相对比例/部件比例也进入经验贝叶斯收缩，而非只存硬阈值或绝对大小。
    assert "global_layout" in sp["shrinkage_to_category"]
    assert "component:水@single" in sp["shrinkage_to_category"]
    assert set(sp["shrinkage_to_category"]["component:水@single"]["shrunk_fields"]) >= {
        "width_ratio", "height_ratio", "aspect_ratio",
    }
    repo.close()


# ---------------------------------------------------------------------------
# P0-3: End-to-end production pipelines (plate, unseen, font)
# ---------------------------------------------------------------------------
def test_end_to_end_production_pipelines(tmp_path: Path) -> None:
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)

    plate_img = _make_ink_png(tmp_path / "plate.png")
    glyph_ir = _make_sample_glyph_ir(glyph_id="ouyang_xun_w1_0001_u6C38", char="永")

    # Fake yanshi-fit binary supporting fit-plate, refine, style-fit in v2_request mode
    fake_bin = tmp_path / "fake-yanshi-v2"
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib
from PIL import Image, ImageDraw
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
out = pathlib.Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
ir = json.loads({json.dumps(json.dumps(glyph_ir, ensure_ascii=False))})
def make_png(path):
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([32, 32, 96, 96], fill=(15, 15, 15))
    img.save(path)
if args.subcmd in ("fit-plate", "refine"):
    (out / "ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
    make_png(out / "target.png")
    make_png(out / "render.png")
elif args.subcmd == "style-fit":
    for idx in (1, 2):
        (out / f"cand_{{idx}}_ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        make_png(out / f"cand_{{idx}}.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="v2_request"))

    # 1. Plate pipeline: Curator -> fit-plate -> FitCritic revise -> refine -> FitCritic pass -> accepted
    cur_prov = FixtureVLMProvider(
        {
            "curator": {
                "schema_version": "crop-manifest/1.0",
                "plate_id": "p01",
                "plate_usable": True,
                "reading_order": ["永"],
                "chars": [
                    {
                        "order": 1,
                        "text": "永",
                        "script": "kai",
                        "quality": "A",
                        "confidence": 0.96,
                        "crop_box": {"x": 50, "y": 50, "w": 150, "h": 150},
                    }
                ],
            }
        }
    )
    critic_prov = FixtureVLMProvider(
        {
            "fit_critic": [
                {
                    "verdict": "revise",
                    "scores": {"overall": 78.0, "structure": 82.0, "brushwork": 74.0, "style": 78.0},
                    "checklist": {"missing_stroke": False},
                    "defects": [{"stroke_id": 0, "type": "stroke_width", "description": "Stroke 0 slightly thin", "severity": "major", "param_hint": {"action": "widen_body", "scale": 1.15}}],
                    "needs_human": False,
                    "rationale": "Stroke 0 needs slight widening",
                    "hard_veto": [],
                    "confidence": 0.85,
                },
                {
                    "verdict": "pass",
                    "scores": {"overall": 92.0, "structure": 91.0, "brushwork": 93.0, "style": 91.0},
                    "checklist": {"missing_stroke": False},
                    "defects": [],
                    "needs_human": False,
                    "rationale": "Refined fit passes",
                    "hard_veto": [],
                    "confidence": 0.94,
                },
            ]
        }
    )
    plate_res = run_plate_pipeline(
        cfg,
        repo,
        blobs,
        plate_id="p01",
        plate_image=plate_img,
        master_id="ouyang_xun",
        work_id="jiuchenggong",
        runner=runner,
        curator_provider=cur_prov,
        critic_provider=critic_prov,
    )
    assert plate_res["state"] == "accepted"
    assert plate_res["verdict_count"] == 2
    assert plate_res["escalated_glyphs"] == []

    # Build L1 + L2 so unseen pipeline can build style_fit_request
    build_category_skeleton(cfg, repo, script="kai", full_charset=False)
    build_master_style_pack(cfg, repo, master_id="ouyang_xun")

    # 2. Unseen pipeline: style-fit -> BlindRank -> StyleAuditor -> accepted
    br_prov = FixtureVLMProvider(
        {
            "blind_rank": {
                "verdict": "pass",
                "winner": "A",
                "scores": {"overall": 90.0, "structure": 90.0, "style_likeness": 90.0},
                "checklist": {"missing_stroke": False},
                "defects": [],
                "needs_human": False,
                "rationale": "Candidate A selected",
                "hard_veto": [],
                "confidence": 0.9,
            }
        }
    )
    sa_prov = FixtureVLMProvider(
        {
            "style_auditor": {
                "verdict": "pass",
                "scores": {"overall": 91.0, "structure": 90.0, "style_likeness": 92.0},
                "checklist": {"style_drift": False},
                "defects": [],
                "needs_human": False,
                "rationale": "No style drift",
                "hard_veto": [],
                "confidence": 0.91,
            }
        }
    )
    unseen_res = run_unseen_pipeline(
        cfg,
        repo,
        blobs,
        master_id="ouyang_xun",
        chars=["永"],
        script="kai",
        runner=runner,
        blind_rank_provider=br_prov,
        style_auditor_provider=sa_prov,
        reference_paths=[plate_img],
    )
    assert unseen_res["state"] == "accepted"
    assert unseen_res["style_audit"]["verdict"] == "pass"

    # 3. Font pipeline: build TTF -> DB register -> paginated specimens + raster check -> FontQA -> published
    fq_prov = FixtureVLMProvider(
        {
            "font_qa": {
                "verdict": "pass",
                "scores": {"overall": 94.0, "structure": 93.0, "style_likeness": 95.0},
                "checklist": {"blank_glyph": False},
                "defects": [],
                "needs_human": False,
                "rationale": "Clean specimens",
                "hard_veto": [],
                "confidence": 0.95,
            }
        }
    )
    font_res = run_font_pipeline(
        cfg,
        repo,
        master_id="ouyang_xun",
        style="kai",
        weight="Regular",
        charset="gb2312",
        qa_provider=fq_prov,
    )
    assert font_res["state"] == "published"
    assert font_res["qa_status"] == "passed"
    manifest = json.loads(Path(font_res["manifest_path"]).read_text(encoding="utf-8"))
    assert manifest["qa_status"] == "passed"
    assert manifest["qa_verdict_id"] == font_res["qa_verdict"]["verdict_id"]
    row = repo.conn.execute("SELECT qa_status FROM fonts WHERE build_id=?", (font_res["build_id"],)).fetchone()
    assert row is not None and row["qa_status"] == "passed"
    repo.close()


# ---------------------------------------------------------------------------
# Audit 7b0f825 P0-1..P0-4 & P1 Real-yanshi Contract + Pipeline Gate Tests
# ---------------------------------------------------------------------------
def test_real_yanshi_d8e8e932_plate_ir_adapter() -> None:
    """Verify plate_adapter parses exact yanshi-fit d8e8e932 PlateIR without crashing or losing fields."""
    real_yanshi_plate = {
        "ir_version": "callig-ir/2.0",
        "kind": "plate",
        "producer": {"tool": "yanshi-fit", "version": "0.1.0", "run_id": "run_real_01"},
        "source": {"plate_id": "p_real", "master_id": "ouyang_xun", "work_id": "jiuchenggong", "script": "kaishu"},
        "material": {
            "fitted_material": {"brush_name": "langhao_m", "water_load": 0.42},
            "fitted_nib_angle_deg": 43.0,
        },
        "plate_stats": {"glyph_count": 1},
        "glyphs": [
            {
                "glyph_id": "ouyang_xun/jiuchenggong/永/0",
                "char": "永",
                "geometry": {
                    "em_size": 1000,
                    "source_to_em": {"scale_x": 4.0, "scale_y": 4.0, "rotation_deg": 0.0, "tx": 12.0, "ty": 24.0},
                },
                "structure": {"component_slots": [{"slot_id": 0, "component_id": "水"}]},
                "source_crop": {"bbox_px": [40, 50, 160, 180]},
                "strokes": [
                    {
                        "stroke_index": 0,
                        "kind": "heng",
                        "component_slot": 0,
                        "confidence": {"geometry": 0.91, "width": 0.85, "kinematics": 0.72},
                        "centerline": {
                            "knots": [
                                {"x_em": 210.0, "y_em": 320.0, "nib_angle_deg": 42.0, "nib_ar": 0.48, "tilt_angle_deg": 18.0, "roll_deg": 5.0},
                                {"x_em": 510.0, "y_em": 300.0, "nib_angle_deg": 44.0, "nib_ar": 2.3, "tilt_angle_deg": 20.0, "roll_deg": 6.0},
                                {"x_em": 790.0, "y_em": 285.0, "nib_angle_deg": 43.0, "nib_ar": 2.2, "tilt_angle_deg": 19.0, "roll_deg": 4.0},
                            ]
                        },
                        "width_profile": {
                            "samples_s": [0.0, 0.5, 1.0],
                            "width_left_em": [28.0, 22.0, 30.0],
                            "width_right_em": [20.0, 18.0, 22.0],
                            "mean_width_em": 46.0,
                        },
                        "tips": {"entry": {"style": "hidden_tip"}, "exit": {"style": "return_tip"}},
                    }
                ],
                "quality": {"metrics": {"soft_iou": 0.89, "l1_fine": 0.05}},
            }
        ],
    }

    glyphs = split_plate_ir_to_glyph_irs(real_yanshi_plate)
    assert len(glyphs) == 1
    g = glyphs[0]
    validate_ir_or_plate(g)
    assert g["em_size"] == 1000
    assert g["source_to_em"][0][0] == 4.0 and g["source_to_em"][0][2] == 12.0
    assert g["material"]["brush_name"] == "langhao_m"
    assert g["material"]["water_load"] == 0.42
    st = g["strokes"][0]
    assert st["centerline_em"][0] == [210.0, 320.0]
    assert st["centerline_em"][-1] == [790.0, 285.0]
    assert st["width_left_em"] == [28.0, 22.0, 30.0]
    assert st["width_right_em"] == [20.0, 18.0, 22.0]
    assert st["widths_em"] == [48.0, 40.0, 52.0]
    assert st["confidence"] == 0.91
    assert st["nib_angle_deg"] == 43.0
    assert abs(st["nib_ar"] - 0.4545) < 1e-3
    assert st["component_id"] == "水"
    assert st["component_slot"] == "0"


def test_yanshi_agent_constraints_serde_contract(tmp_path: Path) -> None:
    """Verify translate_constraints_for_yanshi matches yanshi-fit Rust serde structs strictly."""
    from mogu.compose.constraints import translate_constraints_for_yanshi

    ir_doc = _make_sample_glyph_ir(glyph_id="g_001", char="永")
    ir_doc["strokes"][0]["nib_angle_deg"] = 40.0
    verdict = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": "vc_yanshi_01",
        "role": "fit_critic",
        "task": {"glyph_id": "g_001", "round": 1},
        "verdict": "revise",
        "hard_veto": [],
        "defects": [
            {"stroke_id": 0, "severity": "major", "param_hint": {"action": "narrow", "scale": 0.85}},
            {"stroke_id": 1, "severity": "major", "param_hint": {"action": "shorten_exit", "delta_em": [-12.0, 4.0]}},
            {"stroke_id": 0, "severity": "minor", "param_hint": {"action": "rotate_nib", "angle_delta_deg": 8.0}},
            {"stroke_id": 0, "severity": "minor", "param_hint": {"action": "sharpen_corner"}},
            {"stroke_id": 1, "severity": "major", "param_hint": {"action": "split_stroke", "split_ratio": 0.45}},
        ],
    }
    doc, _ = build_agent_constraints(
        verdict,
        ir_doc,
        tmp_path / "wm.png",
        global_hints={"shift": [5.0, -3.0], "rebalance_zhonggong": 0.35},
    )
    y_doc, dropped = translate_constraints_for_yanshi(doc, ir_doc=ir_doc)
    assert isinstance(y_doc["global_hints"], list)
    assert y_doc["global_hints"] == [{"action": "shift_all", "delta_em": [5.0, -3.0]}]
    assert any(d.get("key") == "rebalance_zhonggong" for d in dropped)
    assert y_doc["weight_map"] == str(tmp_path / "wm.png")
    assert len(y_doc["stroke_hints"]) == 4
    from mogu.compose.constraints import YANSHI_SUPPORTED_STROKE_ACTIONS
    for sh in y_doc["stroke_hints"]:
        assert sh["action"] in YANSHI_SUPPORTED_STROKE_ACTIONS
    assert y_doc["stroke_hints"][0] == {"stroke_id": 0, "action": "narrow_stroke", "ratio": 0.85}
    assert y_doc["stroke_hints"][1] == {"stroke_id": 1, "action": "shorten_exit", "delta_em": [-12.0, 4.0]}
    assert y_doc["stroke_hints"][2] == {"stroke_id": 0, "action": "rotate_nib", "nib_angle_deg": 48.0, "angle_delta_deg": 8.0}
    assert y_doc["stroke_hints"][3] == {"stroke_id": 0, "action": "sharpen_corner", "value": "sharp"}
    assert y_doc["topology_actions"][0] == {"action": "split_stroke", "stroke_id": 1, "at_s": 0.45}


def test_plate_pipeline_blocks_missing_critic_and_unseen_persists_and_blocks_audit(tmp_path: Path) -> None:
    """Verify P0-3 (no silent accept without critic) and P0-4 (unseen winner persisted + StyleAuditor blocks)."""
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    plate_img = _make_ink_png(tmp_path / "plate.png")
    glyph_ir = _make_sample_glyph_ir(glyph_id="ouyang_xun/w1/永/0", char="永")
    glyph_ir["source"] = {"plate_id": "p01", "source_crop": {"x": 20, "y": 20, "w": 180, "h": 180}}
    glyph_ir["metrics"] = {"soft_iou": 0.91, "edge_chamfer_em": 2.0, "skeleton_dist_em": 1.5, "width_rel_err": 0.05, "kinematics_stability": 0.95}

    # Fake binary that emits ONLY ir.json (no target.png/render.png!) to verify auto-synthesized evidence + no-critic block
    fake_bin = tmp_path / "fake-yanshi-nocritic"
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib
from PIL import Image, ImageDraw
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
out = pathlib.Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
ir = json.loads({json.dumps(json.dumps(glyph_ir, ensure_ascii=False))})
if args.subcmd == "fit-plate":
    (out / "ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
elif args.subcmd == "style-fit":
    for idx in (1, 2):
        (out / f"cand_{{idx}}_ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")
        img = Image.new("RGB", (128, 128), (255, 255, 255))
        ImageDraw.Draw(img).rectangle([20 + idx * 10, 20, 96, 96], fill=(15, 15, 15))
        img.save(out / f"cand_{{idx}}.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="v2_request"))
    cur_prov = FixtureVLMProvider(
        {
            "curator": {
                "schema_version": "crop-manifest/1.0",
                "plate_id": "p01",
                "plate_usable": True,
                "reading_order": ["永"],
                "chars": [
                    {"order": 1, "text": "永", "script": "kai", "quality": "A", "confidence": 0.96, "crop_box": {"x": 20, "y": 20, "w": 180, "h": 180}}
                ],
            }
        }
    )

    # 1. With NO critic configured, pipeline MUST escalate to human_queue (never auto-accept!)
    assert cfg.vision.model_fit_critic == ""
    res_no_critic = run_plate_pipeline(
        cfg, repo, blobs, plate_id="p01", plate_image=plate_img,
        master_id="ouyang_xun", work_id="w1", runner=runner,
        curator_provider=cur_prov, critic_provider=None,
    )
    assert res_no_critic["state"] == "human_queue"
    assert len(res_no_critic["escalated_glyphs"]) == 1

    # 2. Mark authentic glyph accepted with scores.overall=92.5 and verify mean_agent_overall + PCA basis
    repo.mark_accepted(
        res_no_critic["escalated_glyphs"][0],
        True,
        agent_review={"verdict": "pass", "scores": {"overall": 92.5}},
    )
    # Add second observed glyph for PCA modes
    g2 = _make_sample_glyph_ir(glyph_id="ouyang_xun/w1/永/99", char="永", stroke_shift=8.0)
    repo.insert_glyph(g2, tmp_path / "g2.json")
    repo.mark_accepted("ouyang_xun/w1/永/99", True, agent_review={"verdict": "pass", "scores": {"overall": 90.5}})

    from mogu.stats import category as _cat
    _orig_replace = _cat.should_replace_with_canonical
    _cat.should_replace_with_canonical = lambda *a, **kw: False
    try:
        build_category_skeleton(cfg, repo, script="kai", full_charset=False)
    finally:
        _cat.should_replace_with_canonical = _orig_replace
    skel_lines = [
        json.loads(line)
        for line in (cfg.paths.layer1_dir / "kai" / "skeleton.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    yong_skel = next(r for r in skel_lines if r["char"] == "永")
    assert len(yong_skel["strokes"][0]["pca_modes"]) >= 1
    assert "basis" in yong_skel["strokes"][0]["pca_modes"][0]

    sp = build_master_style_pack(cfg, repo, master_id="ouyang_xun")
    assert sp["quality_summary"]["mean_agent_overall"] == 91.5

    # 3. Unseen pipeline: winner persisted into DB, AND StyleAuditor rejection blocks batch & rolls back acceptance
    br_prov = FixtureVLMProvider(
        {
            "blind_rank": {
                "verdict": "pass", "winner": "A",
                "scores": {"overall": 90.0, "structure": 90.0, "style_likeness": 90.0},
                "checklist": {"missing_stroke": False}, "defects": [],
                "needs_human": False, "rationale": "A selected", "hard_veto": [], "confidence": 0.9,
            }
        }
    )
    sa_reject = FixtureVLMProvider(
        {
            "style_auditor": {
                "verdict": "reject",
                "scores": {"overall": 55.0, "structure": 60.0, "style_likeness": 50.0},
                "checklist": {"severe_style_mismatch": True}, "defects": [],
                "needs_human": False, "rationale": "Severe style drift", "hard_veto": ["severe_style_mismatch"], "confidence": 0.92,
            }
        }
    )
    unseen_res = run_unseen_pipeline(
        cfg, repo, blobs, master_id="ouyang_xun", chars=["明"], script="kai",
        runner=runner, blind_rank_provider=br_prov, style_auditor_provider=sa_reject,
        reference_paths=[plate_img],
    )
    assert unseen_res["state"] == "human_queue"
    assert unseen_res["audit_blocked"] is True
    assert len(unseen_res["persisted_glyph_ids"]) == 1
    assert unseen_res["accepted_glyph_ids"] == []
    # Verify winner was persisted in DB and rolled back to accepted=False by StyleAuditor rejection
    synth_rows = repo.query_glyphs(master_id="ouyang_xun", char="明")
    assert len(synth_rows) == 1
    assert synth_rows[0]["provenance_grade"] == "synthetic"
    assert synth_rows[0]["accepted"] == 0

    # 4. Unseen pipeline with NO StyleAuditor configured MUST also block (never silently accept!)
    unseen_no_sa = run_unseen_pipeline(
        cfg, repo, blobs, master_id="ouyang_xun", chars=["明"], script="kai",
        runner=runner, blind_rank_provider=br_prov, style_auditor_provider=None,
        reference_paths=[plate_img],
    )
    assert unseen_no_sa["state"] == "human_queue"
    assert unseen_no_sa["audit_blocked"] is True
    assert unseen_no_sa["accepted_glyph_ids"] == []
    assert len(unseen_no_sa["persisted_glyph_ids"]) == 1
    assert unseen_no_sa["persisted_glyph_ids"][0].endswith("/1")
    repo.close()

# ---------------------------------------------------------------------------
# P0-1 / P0-2 / P0-4 regressions (944be23 audit): refine upsert, capability probe, residual matching
# ---------------------------------------------------------------------------
def test_refine_in_place_upsert_and_roi_coordinate_restoration(tmp_path: Path) -> None:
    """Verify yanshi_cli refine updates the EXACT original glyph_id in place, changes ir_sha256, and restores plate coords."""
    from mogu.vision.provider import VLMProvider

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    plate_img = _make_ink_png(tmp_path / "stele_plate.png")

    fake_bin = tmp_path / "fake-yanshi-cli-refine"
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="subcmd")
fp = sub.add_parser("fit-plate")
fp.add_argument("--image", required=True)
fp.add_argument("--text", required=True)
fp.add_argument("--script", required=True)
fp.add_argument("--work-size", type=int, default=256)
fp.add_argument("--out-ir", required=True)
fp.add_argument("--out-compare", default="")
fp.add_argument("--validate-ir", action="store_true")
fp.add_argument("--out-residual-dir", default="")
fp.add_argument("--constraints", default="")
fp.add_argument("--master", default="ouyang_xun")
args = p.parse_args()
stem = pathlib.Path(args.image).stem
shift = 35.0 if args.constraints else 0.0
crop = [4, 6, 150, 150] if args.constraints else [20, 30, 160, 160]
plate_ir = {{
    "ir_version": "callig-ir/2.0",
    "kind": "plate",
    "producer": {{"tool": "yanshi-fit", "version": "0.1.0", "run_id": "r1"}},
    "source": {{"plate_id": stem, "master_id": args.master, "work_id": stem, "script": "kaishu"}},
    "material": {{"fitted_material": {{"brush_name": "langhao_m", "water_load": 0.4}}, "fitted_nib_angle_deg": 44.0}},
    "plate_stats": {{"glyph_count": 1}},
    "glyphs": [{{
        "glyph_id": f"{{args.master}}/{{stem}}/永/0",
        "char": "永",
        "geometry": {{"em_size": 1000, "source_to_em": {{"scale_x": 4.0, "scale_y": 4.0, "tx": 0.0, "ty": 0.0}}}},
        "source_crop": {{"bbox_px": crop}},
        "strokes": [{{
            "stroke_index": 0,
            "kind": "heng",
            "confidence": {{"geometry": 0.92, "width": 0.90}},
            "centerline": {{"knots": [
                {{"x_em": 200.0 + shift, "y_em": 300.0, "nib_angle_deg": 43.0, "nib_ar": 2.2, "tilt_angle_deg": 18.0, "roll_deg": 5.0}},
                {{"x_em": 500.0 + shift, "y_em": 290.0, "nib_angle_deg": 44.0, "nib_ar": 2.2, "tilt_angle_deg": 19.0, "roll_deg": 6.0}},
                {{"x_em": 800.0, "y_em": 285.0, "nib_angle_deg": 43.0, "nib_ar": 2.2, "tilt_angle_deg": 18.0, "roll_deg": 5.0}},
            ]}},
            "width_profile": {{"samples_s": [0.0, 0.5, 1.0], "width_left_em": [24.0, 20.0, 24.0], "width_right_em": [24.0, 20.0, 24.0]}},
            "tips": {{"entry": {{"style": "hidden_tip"}}, "exit": {{"style": "return_tip"}}}},
        }}],
        "quality": {{"metrics": {{"soft_iou": 0.91, "edge_chamfer_em": 2.0, "skeleton_dist_em": 1.5, "width_rel_err": 0.05, "kinematics_stability": 0.95}}}},
    }}],
}}
out = pathlib.Path(args.out_ir)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(plate_ir, ensure_ascii=False), encoding="utf-8")
if args.out_residual_dir:
    rdir = pathlib.Path(args.out_residual_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    score = 0.08 if args.constraints else 0.45
    (rdir / "glyph_0_residual.json").write_text(
        json.dumps({{"glyph_id": f"{{args.master}}/{{stem}}/永/0", "soft_iou": 0.91, "hotspots": [{{"score": score}}]}}),
        encoding="utf-8",
    )
if args.constraints:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (128, 128), (255, 255, 255))
    ImageDraw.Draw(img).rectangle([20, 48, 108, 72], fill=(20, 20, 20))
    img.save(out.parent / "target.png")
    img.save(out.parent / "render.png")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto", work_size=256))
    assert runner.detect_protocol() == "yanshi_cli"
    caps = runner.probe_capabilities()
    assert caps["style_fit"] is False
    with pytest.raises(RuntimeError, match="style-fit"):
        runner.style_fit({"char": "永"}, tmp_path / "fail_sf")

    cur_prov = FixtureVLMProvider({
        "curator": {
            "schema_version": "crop-manifest/1.0",
            "plate_id": "p01",
            "plate_usable": True,
            "reading_order": ["永"],
            "chars": [{"order": 1, "text": "永", "script": "kai", "quality": "A", "confidence": 0.96, "crop_box": {"x": 20, "y": 30, "w": 160, "h": 160}}],
        }
    })

    class TwoRoundCritic(VLMProvider):
        def __init__(self) -> None:
            self.calls = 0
        def _invoke(self, *args, **kwargs):
            return '{}'
        def complete_json(self, *, role, prompt, prompt_version, image_paths, extra_context=None):
            from mogu.vision.provider import VLMResponse
            self.calls += 1
            if self.calls == 1:
                payload = {
                    "verdict": "revise",
                    "scores": {"overall": 74.0, "structure": 76.0, "style_likeness": 72.0},
                    "checklist": {}, "hard_veto": [],
                    "defects": [{"stroke_id": 0, "type": "width_error", "description": "Horizontal stroke too thin", "severity": "major", "param_hint": {"action": "widen", "scale": 1.15}}],
                    "needs_human": False, "rationale": "Slightly thin horizontal stroke", "confidence": 0.88,
                }
            else:
                payload = {
                    "verdict": "pass",
                    "scores": {"overall": 91.0, "structure": 92.0, "brushwork": 90.0, "style": 90.0},
                    "checklist": {}, "hard_veto": [], "defects": [],
                    "needs_human": False, "rationale": "Refined stroke looks accurate", "confidence": 0.94,
                }
            return VLMResponse(raw_text=json.dumps(payload), parsed_json=payload, model="mock", provider="mock", cache_key="k", cache_hit=False, elapsed_ms=1, input_image_sha256=["a"])

    critic = TwoRoundCritic()
    res = run_plate_pipeline(
        cfg, repo, blobs, plate_id="p01", plate_image=plate_img,
        master_id="ouyang_xun", work_id="jiuchenggong", runner=runner,
        curator_provider=cur_prov, critic_provider=critic, max_refine_rounds=2,
    )
    assert res["state"] == "accepted"
    assert critic.calls == 2
    all_rows = repo.query_glyphs(master_id="ouyang_xun")
    assert len(all_rows) == 1
    row = all_rows[0]
    assert row["accepted"] == 1
    updated_ir = repo.load_ir(row)
    assert updated_ir["strokes"][0]["centerline_em"][0][0] == 235.0
    assert updated_ir["source"]["source_crop"]["bbox_px"] == [24, 36, 150, 150]
    assert updated_ir["quality"]["fit_round"] == 2
    # P1-4: source_to_em affine shifted from ROI-local to full-plate space (tx - 4*20 = -80, ty - 4*30 = -120)
    assert updated_ir["source_to_em"] == [[4.0, 0.0, -80.0], [0.0, 4.0, -120.0]]
    from mogu.ir.canonical import sha256_file
    assert updated_ir["source"]["image_sha256"] == sha256_file(plate_img)

    sp = build_master_style_pack(cfg, repo, master_id="ouyang_xun")
    assert sp["style_tokens"]["by_stroke_kind"]["heng"]["tilt_roll"]["identified_rate"] == 1.0
    assert sp["material"]["median"]["fitted_nib_angle_deg"] == 44.0
    repo.close()


def test_residual_report_indexing_by_glyph_id_and_hotspot_score(tmp_path: Path) -> None:
    """Verify P0-4: ResidualReport matched by glyph_id (not DB order) and hotspots[].score populates max_hotspot_residual."""
    from mogu.orchestrator.pipelines import _index_residual_reports, _lookup_residual_summary

    rdir = tmp_path / "residuals"
    rdir.mkdir()
    (rdir / "glyph_0_residual.json").write_text(
        json.dumps({"glyph_id": "m/w/和/0", "soft_iou": 0.90, "hotspots": [{"score": 0.12}]}),
        encoding="utf-8",
    )
    (rdir / "glyph_1_residual.json").write_text(
        json.dumps({"glyph_id": "m/w/永/0", "soft_iou": 0.72, "hotspots": [{"score": 0.15}, {"score": 0.52}]}),
        encoding="utf-8",
    )
    idx_map = _index_residual_reports(tmp_path)
    summary = _lookup_residual_summary(idx_map, "m/w/永/0", 0)
    assert summary is not None
    assert summary["max_hotspot_residual"] == 0.52

def test_real_yanshi_d8e8e93_usage_protocol_and_capability_detection(tmp_path: Path) -> None:
    """Verify P0-1/P0-2: real yanshi@d8e8e93 usage (NO --out-ir!) is detected as yanshi_cli with accurate capabilities."""
    fake_bin = tmp_path / "real-style-yanshi-fit"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import sys
USAGE = (
    "用法: yanshi-fit <fit-plate|validate> --image <path> --text <str> --script <kai> "
    "--layout <grid> --master <id> --variant <v> --work-size <n> --passes <n> "
    "--out-json <path> --out-compare <path> --synthesize-text <t> --out-synth <p>"
)
args = sys.argv[1:]
if not args or args[0] == "--help":
    print("未知参数: --help\n" + USAGE, file=sys.stderr)
    sys.exit(2)
if args[0] == "fit-plate":
    print("未知参数: --help\n" + USAGE, file=sys.stderr)
    sys.exit(2)
if args[0] == "fit-single":
    print("未知参数: --help\n" + USAGE, file=sys.stderr)
    sys.exit(2)
print(f"未知参数: {{args[0]}}\n" + USAGE, file=sys.stderr)
sys.exit(2)
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    assert runner.detect_protocol() == "yanshi_cli"
    caps = runner.probe_capabilities()
    assert caps["fit_plate"] is True
    assert caps["fit_single"] is True
    assert caps["style_fit"] is False
    assert caps["refine"] is False
    with pytest.raises(RuntimeError, match="style-fit"):
        runner.style_fit({"char": "永"}, tmp_path / "sf")


def test_rotate_nib_missing_base_drops_and_curator_crops_mode(tmp_path: Path) -> None:
    """Verify P1-1 (rotate_nib drops cleanly when no base nib angle) and P1-5 (use_curator_crops skips rejected chars)."""
    from mogu.compose.constraints import translate_constraints_for_yanshi

    ir_no_nib = _make_sample_glyph_ir(glyph_id="g_nonib", char="永")
    ir_no_nib["strokes"][0].pop("nib_angle_deg", None)
    ir_no_nib["material"].pop("fitted_nib_angle_deg", None)
    verdict = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": "vc_nonib",
        "role": "fit_critic",
        "task": {"glyph_id": "g_nonib", "round": 1},
        "verdict": "revise",
        "hard_veto": [],
        "defects": [{"stroke_id": 0, "severity": "minor", "param_hint": {"action": "rotate_nib", "angle_delta_deg": 10.0}}],
    }
    doc, _ = build_agent_constraints(verdict, ir_no_nib, tmp_path / "wm2.png")
    y_doc, dropped = translate_constraints_for_yanshi(doc, ir_doc=ir_no_nib)
    assert y_doc["stroke_hints"] == []
    assert any(d.get("reason") == "missing_base_nib_angle" for d in dropped)

    # P1-5: use_curator_crops crops only kept entries and calls fit-single --layout single_char
    plate_img = _make_ink_png(tmp_path / "plate_crops.png")
    fake_bin = tmp_path / "fake-yanshi-single"
    fake_bin.write_text(
        f"""#!{sys.executable}
import argparse, json, pathlib
p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="subcmd")
for name in ("fit-plate", "fit-single"):
    sp = sub.add_parser(name)
    sp.add_argument("--image", required=True)
    sp.add_argument("--text", required=True)
    sp.add_argument("--script", required=True)
    sp.add_argument("--layout", default="")
    sp.add_argument("--work-size", type=int, default=256)
    sp.add_argument("--out-ir", required=True)
    sp.add_argument("--out-compare", default="")
    sp.add_argument("--validate-ir", action="store_true")
    sp.add_argument("--out-residual-dir", default="")
    sp.add_argument("--master", default="m")
args = p.parse_args()
out = pathlib.Path(args.out_ir)
out.parent.mkdir(parents=True, exist_ok=True)
plate_ir = {{
    "ir_version": "callig-ir/2.0",
    "kind": "plate",
    "source": {{"plate_id": "p", "master_id": args.master, "work_id": "w", "script": "kai"}},
    "glyphs": [{{
        "glyph_id": f"{{args.master}}/w/{{args.text}}/0",
        "char": args.text,
        "geometry": {{"em_size": 1000}},
        "strokes": [{{"stroke_index": 0, "kind": "heng", "centerline": {{"knots": [{{"x_em": 100, "y_em": 500}}, {{"x_em": 900, "y_em": 500}}]}}, "width_profile": {{"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]}}}}],
    }}],
}}
out.write_text(json.dumps(plate_ir, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    manifest = {
        "schema_version": "crop-manifest/1.0",
        "plate_id": "p_crops",
        "chars": [
            {"order": 1, "text": "永", "action": "keep", "crop_box": {"x": 10, "y": 15, "w": 80, "h": 80}},
            {"order": 2, "text": "坏", "action": "skip", "crop_box": {"x": 100, "y": 15, "w": 80, "h": 80}},
            {"order": 3, "text": "和", "action": "keep", "crop_box": {"x": 110, "y": 20, "w": 90, "h": 90}},
        ],
    }
    res = runner.fit_plate(manifest, tmp_path / "run_crops", plate_image=plate_img, script="kai", master="ouyang_xun", use_curator_crops=True)
    merged = json.loads((res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
    assert [g["char"] for g in merged["glyphs"]] == ["永", "和"]
    assert (merged["glyphs"][0]["source_crop"]["x"], merged["glyphs"][0]["source_crop"]["y"], merged["glyphs"][0]["source_crop"]["w"], merged["glyphs"][0]["source_crop"]["h"]) == (10, 15, 80, 80)
    assert (merged["glyphs"][1]["source_crop"]["x"], merged["glyphs"][1]["source_crop"]["y"], merged["glyphs"][1]["source_crop"]["w"], merged["glyphs"][1]["source_crop"]["h"]) == (110, 20, 90, 90)


def test_nib_ar_parity_and_reciprocal_normalization(tmp_path: Path) -> None:
    """Verify P1-4: nib_ar > 1.0 is inverted to yanshi's canonical [0.25, 1.0] minor/major ratio."""
    from mogu.compose.constraints import normalize_nib_ar, translate_constraints_for_yanshi

    assert normalize_nib_ar(2.2) == (0.4545, True)
    assert normalize_nib_ar(0.45) == (0.45, False)
    assert normalize_nib_ar(0.1) == (0.25, True)
    assert normalize_nib_ar(8.0) == (0.25, True)

    ir = _make_sample_glyph_ir(glyph_id="g_nib", char="永")
    verdict = {
        "schema_version": "agent-verdict/1.0",
        "verdict_id": "vc_nib",
        "role": "fit_critic",
        "task": {"glyph_id": "g_nib", "round": 1},
        "verdict": "revise",
        "hard_veto": [],
        "defects": [{"stroke_id": 0, "severity": "minor", "param_hint": {"action": "rotate_nib", "nib_ar": 2.2}}],
    }
    doc, _ = build_agent_constraints(verdict, ir, tmp_path / "wm_nib.png")
    assert doc["stroke_constraints"][0]["nib_ar"] == 0.4545
    y_doc, dropped = translate_constraints_for_yanshi(doc, ir_doc=ir)
    assert y_doc["stroke_hints"][0]["nib_ar"] == 0.4545
    assert dropped == []


def test_curator_crops_merged_metadata_residuals_evidence_and_constraints(tmp_path: Path) -> None:
    """Verify P1-2: use_curator_crops merges plate source, shifts source_to_em, merges residuals & crops, forwards constraints."""
    from PIL import Image
    from mogu.ir.canonical import sha256_file
    from mogu.orchestrator.pipelines import _index_residual_reports

    plate_img = tmp_path / "full_plate.png"
    Image.new("RGB", (400, 300), (245, 245, 245)).save(plate_img)
    expected_sha = sha256_file(plate_img)

    fake_bin = tmp_path / "fake-yanshi-curator"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import json, sys
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if "--help" in args or "-h" in args or "--out-ir" not in args:
    if args[0] in ("--help", "-h", "fit-plate", "fit-single"):
        print("未知参数: --help\n用法: yanshi-fit <fit-plate|fit-single> --image <p> --out-ir <p> --out-compare <p> --out-residual-dir <p> --constraints <p>", file=sys.stderr)
        sys.exit(2)
    print(f"未知参数: {{args[0]}}\n用法: yanshi-fit <fit-plate|fit-single> --image <p>", file=sys.stderr)
    sys.exit(2)

def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

out_ir = Path(arg_val("--out-ir"))
out_cmp = Path(arg_val("--out-compare"))
res_dir = Path(arg_val("--out-residual-dir"))
ch = arg_val("--text", "永")
c_path = arg_val("--constraints", "")
out_ir.parent.mkdir(parents=True, exist_ok=True)
res_dir.mkdir(parents=True, exist_ok=True)

Image.new("RGB", (64, 64), (255, 255, 255)).save(out_cmp)
(res_dir / "glyph_0_residual.json").write_text(
    json.dumps({{"char": ch, "soft_iou": 0.88, "hotspots": [{{"bbox_em": [100, 100, 300, 300], "score": 0.41}}]}}),
    encoding="utf-8",
)
doc = {{
    "ir_version": "callig-ir/2.0",
    "kind": "plate",
    "source": {{"plate_id": "crop_only", "image_sha256": "crop_sha_placeholder", "width": 80, "height": 80}},
    "glyphs": [{{
        "ir_version": "callig-ir/2.0",
        "glyph_id": f"m/w/{{ch}}/0",
        "char": ch,
        "script": "kai",
        "source_to_em": [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]],
        "source": {{"plate_id": "crop_only", "image_sha256": "crop_sha_placeholder"}},
        "strokes": [{{
            "stroke_index": 0, "kind": "heng", "centerline_em": [[200, 500], [800, 500]],
            "widths_em": [40, 40], "constraints_seen": bool(c_path)
        }}],
    }}],
}}
out_ir.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    manifest = {
        "plate_id": "stele_p01",
        "chars": [
            {"char": "永", "action": "keep", "crop_box": {"x": 20, "y": 30, "w": 100, "h": 100}},
            {"char": "残", "action": "skip", "crop_box": {"x": 140, "y": 30, "w": 100, "h": 100}},
            {"char": "和", "action": "keep", "crop_box": {"x": 260, "y": 40, "w": 100, "h": 100}},
        ],
    }
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    res = runner.fit_plate(
        manifest,
        tmp_path / "run_cur",
        plate_image=plate_img,
        script="kai",
        master="m",
        constraints_doc={"char": "永", "stroke_constraints": [{"stroke_id": 0, "action": "widen", "scale": 1.2}]},
        use_curator_crops=True,
    )
    merged = json.loads((res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
    assert merged["source"]["plate_id"] == "stele_p01"
    assert merged["source"]["image_sha256"] == expected_sha
    assert merged["source"]["width"] == 400
    assert merged["source"]["height"] == 300
    assert merged["plate_stats"]["manifest_alignment"]["aligned"] is True
    assert merged["plate_stats"]["manifest_alignment"]["actual_chars"] == ["永", "和"]
    g0, g1 = merged["glyphs"][0], merged["glyphs"][1]
    assert g0["source_to_em"] == [[10.0, 0.0, -200.0], [0.0, 10.0, -300.0]]
    assert g1["source_to_em"] == [[10.0, 0.0, -2600.0], [0.0, 10.0, -400.0]]
    assert g0["source"]["image_sha256"] == expected_sha
    # P0-4: constraint targeted char="永" ONLY, never broadcasted to "和"!
    assert g0["strokes"][0]["constraints_seen"] is True
    assert g1["strokes"][0]["constraints_seen"] is False
    # P0-2: Residuals and crops indexed by exact unique glyph_id
    by_gid, _, _ = _index_residual_reports(res.out_dir)
    assert g0["glyph_id"] in by_gid and g1["glyph_id"] in by_gid
    assert by_gid[g0["glyph_id"]]["max_hotspot_residual"] == 0.41
    idx_map = json.loads((res.out_dir / "crops" / "index.json").read_text(encoding="utf-8"))
    assert Path(idx_map[g0["glyph_id"]]["target"]).exists()
    assert Path(idx_map[g0["glyph_id"]]["compare"]).exists()
    assert Path(idx_map[g1["glyph_id"]]["target"]).exists()


def test_hotspot_overlay_exact_affine_letterbox_mapping(tmp_path: Path) -> None:
    """Verify P2-1: yanshi hotspot bbox_em maps through inverse source_to_em + non-square letterbox."""
    from PIL import Image
    from mogu.vision.panels import generate_fit_critic_panel

    # Non-square target (200x100) -> letterboxed onto 1000x1000 with scale=5.0, pad_x=0, pad_y=250
    t_path = tmp_path / "target_rect.png"
    r_path = tmp_path / "render_sq.png"
    Image.new("RGB", (200, 100), (255, 255, 255)).save(t_path)
    Image.new("RGB", (512, 512), (255, 255, 255)).save(r_path)

    # source_crop at (50, 20, 200, 100); affine maps crop-local [0..200, 0..100] -> em [0..1000, 0..1000]:
    # x_em = 5*(x_plate - 50) = 5*x_plate - 250; y_em = 10*(y_plate - 20) = 10*y_plate - 200
    ir_doc = _make_sample_glyph_ir(glyph_id="g_hs", char="永")
    ir_doc["source_to_em"] = [[5.0, 0.0, -250.0], [0.0, 10.0, -200.0]]
    ir_doc.setdefault("source", {})["source_crop"] = {"x": 50, "y": 20, "w": 200, "h": 100}

    info = generate_fit_critic_panel(
        t_path,
        r_path,
        ir_doc,
        tmp_path / "panel_out",
        panel_size=1000,
        yanshi_hotspots=[{"bbox_em": [0.0, 0.0, 1000.0, 1000.0], "score": 0.55}],
    )
    # Full em [0..1000, 0..1000] maps to crop [0..200, 0..100] -> panel [0..999, 250..750] (NOT [0..1000, 0..1000]!)
    assert len(info["hotspot_boxes_px"]) == 1
    hx0, hy0, hx1, hy1 = info["hotspot_boxes_px"][0]
    assert hx0 == 0 and hx1 == 999
    assert hy0 == 250 and hy1 == 750


def test_p2_cache_gc_cli_flags_and_repo_transaction_rollback(tmp_path: Path) -> None:
    """Verify P2-2: outline cache GC, CLI flags, and atomic repository transaction rollback."""
    import os
    import time
    from mogu.cli import build_parser
    from mogu.font.builder import gc_outline_cache
    from mogu.store.repository import Repository

    # 1. Outline cache GC
    cdir = tmp_path / "ocache"
    cdir.mkdir()
    now = time.time()
    for i in range(5):
        f = cdir / f"entry_{i}.json"
        f.write_text("{}", encoding="utf-8")
        os.utime(f, (now - (5 - i) * 10, now - (5 - i) * 10))
    stats = gc_outline_cache(cdir, max_entries=2, max_age_days=30.0)
    assert stats["removed_lru"] == 3
    assert stats["remaining"] == 2
    assert (cdir / "entry_3.json").exists() and (cdir / "entry_4.json").exists()

    # 2. CLI parser exposes --use-curator-crops, --authentic-only, --max-overview-pages
    parser = build_parser()
    ns_plate = parser.parse_args(
        ["pipeline", "plate", "--plate", "p1", "--image", "a.png", "--master", "m", "--work", "w", "--use-curator-crops"]
    )
    assert ns_plate.use_curator_crops is True
    ns_font = parser.parse_args(
        ["pipeline", "font", "--master", "m", "--authentic-only", "--max-overview-pages", "2"]
    )
    assert ns_font.authentic_only is True
    assert ns_font.max_overview_pages == 2

    # 3. Repository transaction rollback
    repo = Repository(tmp_path / "tx.db", tmp_path / "os_v2")
    try:
        try:
            with repo.transaction():
                repo.insert_run("r_tx_test", "fit_ingest", status="running")
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        row = repo.conn.execute("SELECT * FROM runs WHERE run_id = ?", ("r_tx_test",)).fetchone()
        assert row is None
    finally:
        repo.close()


def test_real_yanshi_next_7param_affine_duplicate_chars_and_db_order_evidence(tmp_path: Path) -> None:
    """Verify P0-1 (7-param geometry.source_to_em + SourceCropIr pad + shear_x/y),
    P0-2 (DB ORDER BY glyph_id never swaps target/render across glyphs),
    P0-3 (duplicate chars 永永和和 get unique glyph_ids without overwrite),
    P1-7 (yanshi glyphs/000/render.png used with render_source='yanshi'),
    P1-8 (plate_stats aggregated), and P1-13 (out-of-bounds crop skipped cleanly)."""
    from PIL import Image, ImageDraw
    from mogu.ir.plate_adapter import _affine_to_2x3
    from mogu.orchestrator.pipelines import _ensure_glyph_evidence_images

    # 1. Verify _affine_to_2x3 honors both shear_x and shear_y
    m = _affine_to_2x3({"scale_x": 4.0, "scale_y": 5.0, "rotation_deg": 0.0, "shear_x": 0.5, "shear_y": -0.25, "tx": 10.0, "ty": 20.0})
    # M = R(rotation) * Shear * Scale, identical to yanshi SourceToEmAffine::matrix()
    assert m == [[4.0, 2.5, 10.0], [-1.0, 5.0, 20.0]]

    # 2. Fake yanshi@next binary emitting real 7-param geometry.source_to_em, SourceCropIr {plate_id,x,y,w,h,pad},
    #    plate_stats, and --out-dir glyphs/000/{target,render}.png with distinct colors per char
    plate_img = tmp_path / "stele_dups.png"
    Image.new("RGB", (500, 200), (250, 250, 250)).save(plate_img)

    fake_bin = tmp_path / "fake-yanshi-next"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import json, sys
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if not args or "--version" in args:
    print("yanshi-fit 0.1.0-fake")
    sys.exit(0)
if "--help" in args or "-h" in args or "--out-ir" not in args:
    if args[0] in ("--help", "-h", "fit-plate", "fit-single"):
        print("未知参数: --help\n用法: yanshi-fit <fit-plate|fit-single> --image <p> --out-ir <p> --out-dir <d> --out-compare <p> --out-residual-dir <p>", file=sys.stderr)
        sys.exit(2)
    print(f"未知参数: {{args[0]}}\n用法: yanshi-fit <fit-plate|fit-single> --image <p>", file=sys.stderr)
    sys.exit(2)

def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

out_ir = Path(arg_val("--out-ir"))
out_dir = Path(arg_val("--out-dir")) if "--out-dir" in args else out_ir.parent
res_dir = Path(arg_val("--out-residual-dir"))
ch = arg_val("--text", "永")
out_ir.parent.mkdir(parents=True, exist_ok=True)
res_dir.mkdir(parents=True, exist_ok=True)
g0_dir = out_dir / "glyphs" / "000"
g0_dir.mkdir(parents=True, exist_ok=True)

# Distinct color per character so we can prove FitCritic never swaps targets/renders!
color = (200, 10, 10) if ch == "永" else (10, 10, 200)
Image.new("RGB", (64, 64), color).save(g0_dir / "target.png")
Image.new("RGB", (64, 64), color).save(g0_dir / "render.png")
(res_dir / "glyph_0_residual.json").write_text(
    json.dumps({{"char": ch, "soft_iou": 0.91, "hotspots": [{{"bbox_em": [100, 100, 200, 200], "score": 0.12}}]}}),
    encoding="utf-8",
)
doc = {{
    "ir_version": "callig-ir/2.0",
    "kind": "plate",
    "source": {{"plate_id": "crop_tmp", "master_id": "m", "work_id": "w", "script": "kai"}},
    "material": {{"fitted_nib_angle_deg": 42.0}},
    "plate_stats": {{"glyph_count": 1, "mean_final_loss": 0.05, "mean_final_iou": 0.91, "outer_evaluations": 12}},
    "glyphs": [{{
        "glyph_id": f"m/w/{{ch}}/0",
        "char": ch,
        "geometry": {{
            "em_size": 1000,
            "source_to_em": {{"scale_x": 10.0, "scale_y": 10.0, "rotation_deg": 0.0, "shear_x": 0.5, "shear_y": 0.0, "tx": 0.0, "ty": 0.0}},
        }},
        "source_crop": {{"plate_id": "crop_tmp", "x": 2, "y": 3, "w": 80, "h": 80, "pad": 6}},
        "strokes": [{{
            "stroke_index": 0, "kind": "heng",
            "centerline": {{"knots": [{{"x_em": 200, "y_em": 500}}, {{"x_em": 800, "y_em": 500}}]}},
            "width_profile": {{"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]}},
        }}],
    }}],
}}
out_ir.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    # Manifest has "永" before "和" (opposite of Unicode sort order!) + duplicate chars + 1 out-of-bounds crop
    manifest = {
        "plate_id": "stele_dups",
        "chars": [
            {"char": "永", "action": "keep", "crop_box": {"x": 10, "y": 20, "w": 80, "h": 80}},
            {"char": "永", "action": "keep", "crop_box": {"x": 110, "y": 20, "w": 80, "h": 80}},
            {"char": "和", "action": "keep", "crop_box": {"x": 210, "y": 20, "w": 80, "h": 80}},
            {"char": "和", "action": "keep", "crop_box": {"x": 310, "y": 20, "w": 80, "h": 80}},
            {"char": "越", "action": "keep", "crop_box": {"x": 999, "y": 999, "w": 50, "h": 50}},  # out of bounds!
        ],
    }
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    res = runner.fit_plate(manifest, tmp_path / "run_next", plate_image=plate_img, script="kai", master="m", use_curator_crops=True)

    # Out-of-bounds crop skipped cleanly without crashing PIL
    assert len(res.skipped_invalid_crops or []) == 1
    assert res.skipped_invalid_crops[0]["char"] == "越"

    merged = json.loads((res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
    # P0-3: all 4 glyphs have unique glyph_ids
    gids = [g["glyph_id"] for g in merged["glyphs"]]
    assert len(gids) == 4 and len(set(gids)) == 4
    # P0-1: 7-param geometry.source_to_em shifted in place using yanshi M = R*Shear*Scale:
    # a=10, b=0.5*10=5 -> tx' = 0 - 10*10 - 5*20 = -200, ty' = 0 - 10*20 = -200
    g0 = merged["glyphs"][0]
    assert g0["geometry"]["source_to_em"]["tx"] == -200.0
    assert g0["geometry"]["source_to_em"]["ty"] == -200.0
    assert g0["geometry"]["source_to_em"]["shear_x"] == 0.5
    # SourceCropIr preserved pad=6 and shifted x/y
    assert g0["source_crop"]["pad"] == 6
    assert g0["source_crop"]["x"] == 12 and g0["source_crop"]["y"] == 23
    assert g0["source_crop"]["plate_id"] == "stele_dups"
    # P1-8: plate_stats aggregated
    assert merged["plate_stats"]["outer_evaluations"] == 48
    assert merged["plate_stats"]["mean_final_iou"] == 0.91

    # Ingest into DB (ORDER BY glyph_id puts "和" before "永"!) and verify evidence pairing by exact glyph_id
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    try:
        ing = ingest_fit_run(cfg, repo, blobs, run_dir=res.out_dir, master_id="m", work_id="stele_dups")
        assert len(ing["ingested"]) == 4
        rows = repo.query_glyphs(master_id="m")
        assert len(rows) == 4
        # "和" sorts before "永" in SQLite ORDER BY glyph_id
        assert rows[0]["char"] == "和"
        ir_he = repo.load_ir(rows[0])
        t_he, r_he, r_src = _ensure_glyph_evidence_images(res.out_dir, rows[0]["glyph_id"], ir_he, plate_img, tmp_path / "ev_he")
        assert r_src == "yanshi"
        assert t_he is not None and r_he is not None
        # Pixel color MUST be blue (和), NOT red (永)!
        assert Image.open(t_he).getpixel((10, 10)) == (10, 10, 200)
        assert Image.open(r_he).getpixel((10, 10)) == (10, 10, 200)
    finally:
        repo.close()


def test_style_fit_request_and_yanshi_next_plate_ir_candidate_discovery(tmp_path: Path) -> None:
    """Verify P0-5: StyleFitRequest includes text/master/style_pack and _discover_unseen_candidates parses PlateIR."""
    from PIL import Image
    from mogu.compose.request_builder import build_style_fit_request
    from mogu.orchestrator.pipelines import _discover_unseen_candidates

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    req = build_style_fit_request(cfg, master_id="ouyang_xun", char="永", script="kai", num_candidates=2)
    assert req["text"] == "永"
    assert req["master"] == "ouyang_xun"
    assert req["style_pack"] is None  # no L2 style_pack yet -> JSON null, never a bogus stub object

    # Real yanshi@next style-fit output: single ir.json (PlateIR kind="style_fit") + glyphs/000/render.png
    sf_out = tmp_path / "sf_out"
    (sf_out / "glyphs" / "000").mkdir(parents=True)
    (sf_out / "glyphs" / "001").mkdir(parents=True)
    Image.new("RGB", (64, 64), (255, 255, 255)).save(sf_out / "glyphs" / "000" / "render.png")
    img2 = Image.new("RGB", (64, 64), (255, 255, 255))
    img2.putpixel((32, 32), (0, 0, 0))
    for x in range(10, 50):
        for y in range(25, 35):
            img2.putpixel((x, y), (10, 10, 10))
    img2.save(sf_out / "glyphs" / "001" / "render.png")

    plate_sf = {
        "ir_version": "callig-ir/2.0",
        "kind": "style_fit",
        "source": {"plate_id": "style_fit", "master_id": "ouyang_xun", "work_id": "unseen", "script": "kai"},
        "glyphs": [
            {
                "glyph_id": "ouyang_xun/unseen/永/c0",
                "char": "永",
                "style_candidate": {"energy": 0.42, "energy_breakdown": {"radical": 0.2}},
                "strokes": [{"stroke_index": 0, "kind": "heng", "centerline": {"knots": [{"x_em": 100, "y_em": 500}, {"x_em": 900, "y_em": 500}]}, "width_profile": {"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]}}],
            },
            {
                "glyph_id": "ouyang_xun/unseen/永/c1",
                "char": "永",
                "style_candidate": {"energy": 0.18, "energy_breakdown": {"radical": 0.08}},
                "strokes": [{"stroke_index": 0, "kind": "heng", "centerline": {"knots": [{"x_em": 150, "y_em": 500}, {"x_em": 850, "y_em": 500}]}, "width_profile": {"samples_s": [0.0, 1.0], "width_left_em": [24.0, 24.0], "width_right_em": [24.0, 24.0]}}],
            },
        ],
    }
    (sf_out / "ir.json").write_text(json.dumps(plate_sf, ensure_ascii=False), encoding="utf-8")
    kept, dups = _discover_unseen_candidates(sf_out, "永")
    assert len(kept) == 2
    assert kept[0].energy == 0.18  # sorted by lowest energy first


def test_concurrency_atomic_cache_nested_savepoint_and_sampled_overview_qa(tmp_path: Path) -> None:
    """Verify P1-11 (concurrent CachedVLMProvider), P1-12 (SAVEPOINT + orphan cleanup + corrupt cache recovery), P1-14 (max_overview_pages)."""
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from mogu.font.builder import build_ttf_font
    from mogu.font.render import render_font_qa_sheets
    from mogu.vision.provider import CachedVLMProvider

    # 1. Concurrent CachedVLMProvider atomic writes
    img_p = tmp_path / "tile.png"
    Image.new("RGB", (32, 32), (240, 240, 240)).save(img_p)
    inner = FixtureVLMProvider({"fit_critic": {"verdict": "pass", "scores": {"overall": 90.0}}})
    cached = CachedVLMProvider(inner, cache_dir=tmp_path / "vlm_cache", raw_log_dir=tmp_path / "vlm_raw")

    def _call(i: int):
        return cached.complete_json(role="fit_critic", prompt=f"prompt_{i % 2}", prompt_version="v1", image_paths=[img_p])

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_call, range(8)))
    assert all(r.parsed_json["verdict"] == "pass" for r in results)
    for f in (tmp_path / "vlm_cache").glob("*.json"):
        assert json.loads(f.read_text(encoding="utf-8"))["parsed_json"]["verdict"] == "pass"

    # 2. Nested SAVEPOINT rollback + orphan IR file cleanup
    repo = Repository(tmp_path / "sp.db", tmp_path / "os_v2")
    try:
        ir_good = _make_sample_glyph_ir(glyph_id="m/w/永/0", char="永")
        ir_bad = _make_sample_glyph_ir(glyph_id="m/w/和/0", char="和")
        p_good = tmp_path / "good.json"
        p_bad = tmp_path / "bad.json"
        with repo.transaction():
            repo.insert_glyph(ir_good, p_good)
            try:
                with repo.transaction():
                    repo.insert_glyph(ir_bad, p_bad)
                    raise RuntimeError("inner fail")
            except RuntimeError:
                pass
        assert p_good.exists() and not p_bad.exists()
        assert len(repo.query_glyphs(master_id=ir_good["provenance"]["master_id"])) == 1
    finally:
        repo.close()

    # 3. Corrupt outline cache recovery + max_overview_pages validation & full_overview_coverage flag
    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    irs = [_make_sample_glyph_ir(glyph_id=f"m/w/{ch}/0", char=ch) for ch in ("永", "和", "大")]
    cache_dir = tmp_path / "ocache"
    res1 = build_ttf_font(cfg, master_id="m", glyph_irs=irs, charset="all", build_id="b1", outline_cache_dir=cache_dir)
    # Corrupt all cache files and rebuild -> must recover cleanly instead of crashing!
    for cf in cache_dir.glob("*.json"):
        cf.write_text("{corrupt_json", encoding="utf-8")
    res2 = build_ttf_font(cfg, master_id="m", glyph_irs=irs, charset="all", build_id="b2", outline_cache_dir=cache_dir, inject_basic_glyphs=False)
    assert res2.compiled_count == 3

    with pytest.raises(ValueError, match="max_overview_pages"):
        render_font_qa_sheets(res2.ttf_path, tmp_path / "qa_bad", page_size=1, max_overview_pages=0)
    sheets = render_font_qa_sheets(res2.ttf_path, tmp_path / "qa_cap", page_size=1, max_overview_pages=1)
    assert sheets["overview_page_count"] == 1
    assert sheets["total_overview_pages"] == 3
    assert sheets["full_overview_coverage"] is False


def test_state_refine_fit_state_weight_map_and_concurrent_plate_pipeline(tmp_path: Path) -> None:
    """Verify P1-8 (timing sum + residual source_crop), P1-10 (fit_state + weight_map refine), P1-11/15 (concurrent plate pipeline), P1-13 (unknown action), P2 (parallel crops)."""
    from PIL import Image, ImageDraw
    from dataclasses import replace
    from mogu.vision.provider import VLMProvider, VLMResponse

    cfg = load_config(root_override=tmp_path)
    cfg = replace(cfg, vision=replace(cfg.vision, max_vlm_concurrency=2))
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)

    plate_img = tmp_path / "stele_parallel.png"
    im = Image.new("RGB", (300, 140), (245, 245, 245))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 100, 100], fill=(20, 20, 20))
    d.rectangle([140, 20, 220, 100], fill=(20, 20, 20))
    im.save(plate_img)

    fake_bin = tmp_path / "fake-yanshi-state-refine"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import json, sys
from pathlib import Path
from PIL import Image

args = sys.argv[1:]
if not args or "--version" in args:
    print("yanshi-fit 0.2.0-fake")
    sys.exit(0)
if "--help" in args or "-h" in args or (args[0] not in ("fit-plate", "fit-single", "refine")):
    print("usage: yanshi-fit <fit-plate|fit-single|refine> --image <p> --out-ir <p> --out-dir <d> --out-compare <p> --out-residual-dir <p> --state <p> --constraints <p> --weight-map <p>", file=sys.stderr)
    sys.exit(2)

def arg_val(flag, default=""):
    return args[args.index(flag) + 1] if flag in args else default

sub = args[0]
if sub == "refine":
    out_dir = Path(arg_val("--out-dir"))
    state_p = Path(arg_val("--state"))
    wm_p = arg_val("--weight-map")
    assert state_p.exists(), f"missing state: {{state_p}}"
    assert wm_p and Path(wm_p).exists(), f"missing weight_map: {{wm_p}}"
    out_dir.mkdir(parents=True, exist_ok=True)
    g0 = out_dir / "glyphs" / "000"
    g0.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 64), (30, 30, 30)).save(g0 / "target.png")
    Image.new("RGB", (64, 64), (30, 30, 30)).save(g0 / "render.png")
    (g0 / "fit_state.bin").write_bytes(b"REFINED_STATE")
    doc = {{
        "ir_version": "callig-ir/2.0",
        "kind": "plate",
        "source": {{"plate_id": "p_par", "master_id": "m", "work_id": "w", "script": "kai"}},
        "glyphs": [{{
            "glyph_id": "m/p_par/永/0",
            "char": "永",
            "geometry": {{"em_size": 1000, "source_to_em": {{"scale_x": 10.0, "scale_y": 10.0, "rotation_deg": 0.0, "shear_x": 0.0, "shear_y": 0.0, "tx": 0.0, "ty": 0.0}}}},
            "source_crop": {{"plate_id": "p_par", "x": 20, "y": 20, "w": 80, "h": 80, "pad": 4}},
            "strokes": [{{
                "stroke_index": 0, "kind": "heng",
                "centerline": {{"knots": [{{"x_em": 200, "y_em": 500, "nib_ar": 0.5}}, {{"x_em": 820, "y_em": 500, "nib_ar": 0.5}}]}},
                "width_profile": {{"samples_s": [0.0, 1.0], "width_left_em": [25.0, 25.0], "width_right_em": [25.0, 25.0]}},
            }}],
            "quality": {{"metrics": {{"soft_iou": 0.94, "edge_chamfer_em": 1.2, "skeleton_dist_em": 1.0, "width_rel_err": 0.03, "kinematics_stability": 0.96}}}},
        }}],
    }}
    (out_dir / "ir.json").write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    sys.exit(0)

out_ir = Path(arg_val("--out-ir"))
out_dir = Path(arg_val("--out-dir")) if "--out-dir" in args else out_ir.parent
res_dir = Path(arg_val("--out-residual-dir"))
ch = arg_val("--text", "永")
out_ir.parent.mkdir(parents=True, exist_ok=True)
res_dir.mkdir(parents=True, exist_ok=True)
g0 = out_dir / "glyphs" / "000"
g0.mkdir(parents=True, exist_ok=True)
Image.new("RGB", (64, 64), (20, 20, 20)).save(g0 / "target.png")
Image.new("RGB", (64, 64), (20, 20, 20)).save(g0 / "render.png")
(g0 / "fit_state.bin").write_bytes(b"INITIAL_STATE_" + ch.encode("utf-8"))
(res_dir / "glyph_0_residual.json").write_text(
    json.dumps({{"char": ch, "soft_iou": 0.88, "hotspots": [{{"bbox_em": [100, 100, 200, 200], "score": 0.15}}]}}),
    encoding="utf-8",
)
doc = {{
    "ir_version": "callig-ir/2.0",
    "kind": "plate",
    "source": {{"plate_id": "crop", "master_id": "m", "work_id": "w", "script": "kai"}},
    "timing": {{"fit_ms": 12.5}},
    "plate_stats": {{"glyph_count": 1, "mean_final_iou": 0.88, "outer_evaluations": 10}},
    "glyphs": [{{
        "glyph_id": f"m/w/{{ch}}/0",
        "char": ch,
        "geometry": {{"em_size": 1000, "source_to_em": {{"scale_x": 10.0, "scale_y": 10.0, "rotation_deg": 0.0, "shear_x": 0.0, "shear_y": 0.0, "tx": 0.0, "ty": 0.0}}}},
        "source_crop": {{"plate_id": "crop", "x": 1, "y": 2, "w": 80, "h": 80, "pad": 4}},
        "strokes": [{{
            "stroke_index": 0, "kind": "heng",
            "centerline": {{"knots": [{{"x_em": 200, "y_em": 500, "nib_ar": 0.5}}, {{"x_em": 800, "y_em": 500, "nib_ar": 0.5}}]}},
            "width_profile": {{"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]}},
        }}],
        "quality": {{"metrics": {{"soft_iou": 0.88, "edge_chamfer_em": 2.0, "skeleton_dist_em": 1.5, "width_rel_err": 0.05, "kinematics_stability": 0.94}}}},
    }}],
}}
out_ir.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    # Use jobs=2 to exercise parallel Curator crops
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto", jobs=2))
    cur_prov = FixtureVLMProvider(
        {
            "curator": {
                "schema_version": "crop-manifest/1.0",
                "plate_id": "p_par",
                "plate_usable": True,
                "reading_order": ["永", "和"],
                "chars": [
                    {"order": 1, "text": "永", "action": "keep", "script": "kai", "quality": "A", "confidence": 0.95, "crop_box": {"x": 20, "y": 20, "w": 80, "h": 80}},
                    {"order": 2, "text": "和", "action": "bogus_action", "script": "kai", "quality": "A", "confidence": 0.95, "crop_box": {"x": 140, "y": 20, "w": 80, "h": 80}},
                ],
            }
        }
    )

    class OrderIndependentCritic(VLMProvider):
        def __init__(self) -> None:
            super().__init__(model="mock")
            self._seen: dict[str, int] = {}
        def _invoke(self, *args, **kwargs):
            return "{}"
        def complete_json(self, *, role, prompt, prompt_version, image_paths, extra_context=None, temperature=0.0, seed=None):
            with self._io_lock:
                ch = "永" if "永" in prompt else "和"
                cnt = self._seen.get(ch, 0) + 1
                self._seen[ch] = cnt
            if ch == "永" and cnt == 1:
                payload = {
                    "verdict": "revise",
                    "scores": {"overall": 75.0, "structure": 78.0, "brushwork": 72.0, "style": 75.0},
                    "checklist": {}, "hard_veto": [],
                    "defects": [{"stroke_id": 0, "type": "stroke_width", "description": "thin", "severity": "major", "param_hint": {"action": "widen", "scale": 1.15}}],
                    "needs_human": False, "rationale": "needs widen", "confidence": 0.88,
                }
            else:
                payload = {
                    "verdict": "pass",
                    "scores": {"overall": 93.0, "structure": 93.0, "brushwork": 92.0, "style": 94.0},
                    "checklist": {}, "hard_veto": [], "defects": [],
                    "needs_human": False, "rationale": "looks great", "confidence": 0.95,
                }
            return VLMResponse(parsed_json=payload, raw_text=json.dumps(payload), model="mock", provider="mock", elapsed_ms=1, cache_hit=False, cache_key=f"{ch}_{cnt}", input_image_sha256=["a"])

    try:
        res = run_plate_pipeline(
            cfg,
            repo,
            blobs,
            plate_id="p_par",
            plate_image=plate_img,
            master_id="m",
            work_id="w",
            runner=runner,
            curator_provider=cur_prov,
            critic_provider=OrderIndependentCritic(),
            max_refine_rounds=2,
            use_curator_crops=True,
        )
        assert res["state"] == "accepted" and len(res["ingest"]["ingested"]) == 2 and res["escalated_glyphs"] == []
        run_dir = cfg.paths.runs / res["run_id"]
        merged_ir = json.loads((run_dir / "round_1" / "fit-plate_out" / "plate_ir.json").read_text(encoding="utf-8"))
        # P1-8: timing summed across both crops & unknown_actions recorded
        assert merged_ir["timing"]["fit_ms"] == 25.0
        assert len(merged_ir["plate_stats"]["manifest_alignment"]["unknown_actions"]) == 1
        # Residual JSON carries shifted source_crop
        res_files = list((run_dir / "round_1" / "fit-plate_out" / "residuals").glob("*.json"))
        assert res_files
        res_doc = json.loads(res_files[0].read_text(encoding="utf-8"))
        assert "source_crop" in res_doc and res_doc["source_crop"]["plate_id"] == "p_par"
        # P1-10: fit_state.bin wired into state_refine mode with weight_map
        refine_metas = list(run_dir.glob("refine_*/refine_meta.json"))
        assert len(refine_metas) == 1
        rmeta = json.loads(refine_metas[0].read_text(encoding="utf-8"))
        assert rmeta["mode"] == "state_refine"
        assert rmeta["fit_state_path"] is not None and rmeta["fit_state_path"].endswith("fit_state.bin")
        assert rmeta["weight_map_path"] is not None
    finally:
        repo.close()


def test_fit_ingest_per_glyph_savepoint_isolation_sharded_vlm_cache_and_cli_gc(tmp_path: Path) -> None:
    """Verify P1-12 (per-glyph savepoint isolation + CLI cache gc), P1-13 (missing crop_box fallback_reason), P2 (sharded VLM cache + load_skeleton_index)."""
    import io
    from contextlib import redirect_stdout
    from PIL import Image
    from mogu.cli import main as cli_main
    from mogu.compose.request_builder import build_style_fit_request, load_skeleton_index
    from mogu.vision.provider import CachedVLMProvider

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)

    # 1. Per-glyph savepoint isolation: 1 valid glyph + 1 invalid glyph (empty strokes) in same PlateIR
    run_dir = tmp_path / "mixed_plate"
    run_dir.mkdir()
    plate_doc = {
        "ir_version": "callig-ir/2.0",
        "kind": "plate",
        "source": {"plate_id": "p_mix", "master_id": "m", "work_id": "w", "script": "kai"},
        "glyphs": [
            {
                "glyph_id": "m/w/永/0",
                "char": "永",
                "strokes": [
                    {
                        "stroke_index": 0,
                        "kind": "heng",
                        "centerline": {"knots": [{"x_em": 200, "y_em": 500}, {"x_em": 800, "y_em": 500}]},
                        "width_profile": {"samples_s": [0.0, 1.0], "width_left_em": [20.0, 20.0], "width_right_em": [20.0, 20.0]},
                    }
                ],
            },
            {
                "glyph_id": "m/w/坏/0",
                "char": "坏",
                "strokes": [],  # invalid! schema requires minItems: 1
            },
        ],
    }
    (run_dir / "plate_ir.json").write_text(json.dumps(plate_doc, ensure_ascii=False), encoding="utf-8")
    try:
        ing = ingest_fit_run(cfg, repo, blobs, run_dir=run_dir, master_id="m", work_id="w")
        assert ing["ingested"] == ["m/w/永/0"]
        assert len(ing["failed_glyphs"]) == 1
        assert ing["failed_glyphs"][0]["char"] == "坏"
        assert len(repo.query_glyphs(master_id="m")) == 1
    finally:
        repo.close()

    # 2. Sharded CachedVLMProvider layout
    img_p = tmp_path / "shard.png"
    Image.new("RGB", (16, 16), (255, 255, 255)).save(img_p)
    c_prov = CachedVLMProvider(
        FixtureVLMProvider({"fit_critic": {"verdict": "pass", "scores": {"overall": 90.0}}}),
        cache_dir=tmp_path / "sharded_cache",
    )
    r1 = c_prov.complete_json(role="fit_critic", prompt="p", prompt_version="v1", image_paths=[img_p])
    r2 = c_prov.complete_json(role="fit_critic", prompt="p", prompt_version="v1", image_paths=[img_p])
    assert r1.cache_hit is False and r2.cache_hit is True
    assert (tmp_path / "sharded_cache" / r1.cache_key[:2] / f"{r1.cache_key}.json").exists()

    # 3. CLI `cache gc` subcommand
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli_main(["cache", "gc"])
    assert rc == 0
    gc_out = json.loads(buf.getvalue())
    assert "outline_cache" in gc_out and "idempotency_cache" in gc_out

    # 4. Preloaded skeleton_index matches single-char build_style_fit_request
    sk_idx, sk_ver = load_skeleton_index(cfg, "kai")
    req_pre = build_style_fit_request(cfg, master_id="m", char="永", script="kai", skeleton_index=sk_idx, skeleton_version_override=sk_ver, style_pack_doc={})
    assert req_pre["text"] == "永" and req_pre["style_pack"] is None


def test_yanshi_v032_dual_mode_cli_protocol_and_style_strength_capability(tmp_path: Path) -> None:
    """Verify real yanshi-fit v0.3.2+ advertising both --image/--out-ir and --request/--out-dir is detected as yanshi_cli."""
    fake_bin = tmp_path / "yanshi-fit-v032"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import json, sys
args = sys.argv[1:]
if args == ["--capabilities"]:
    print(json.dumps({{
        "name": "yanshi-fit",
        "version": "0.3.2",
        "fit_plate": True,
        "fit_single": True,
        "refine": True,
        "style_fit": True,
        "out_dir": True,
        "weight_map": True,
        "work_id": True,
        "plate_id": True,
        "options": {{"--out-ir": True, "--out-dir": True, "--style-strength": True}},
    }}))
    sys.exit(0)
if "--help" in args:
    print(
        "yanshi-fit - 真迹逆向拟合 CLI\n"
        "  yanshi-fit fit-plate --image <img> --text <t> --out-dir <dir> --out-ir <ir> --work-size <n>\n"
        "  yanshi-fit fit-plate --request <req.json> --out-dir <dir>\n"
        "  yanshi-fit style-fit --request <req.json> --out-dir <dir>\n"
    )
    sys.exit(0)
sys.exit(1)
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)

    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    assert runner.detect_protocol() == "yanshi_cli"
    caps = runner.probe_capabilities()
    assert caps["fit_plate"] is True
    assert caps["style_fit"] is True
    assert caps["refine"] is True
    assert caps["style_strength"] is True


def test_union_preserves_interior_hole_for_self_closing_loop_stroke() -> None:
    """Verify self-closing loop strokes (e.g. seal-script 日 or 〇) preserve their interior white counter."""
    import math
    from mogu.font.outlines import stroke_ir_to_polygon
    from mogu.font.union import union_and_validate_polygons

    # Build a 360-degree oval loop stroke (start meets end) + short inner horizontal bar
    pts = []
    n = 32
    for i in range(n + 1):
        ang = 2.0 * math.pi * (i / n)
        pts.append([500.0 + 260.0 * math.cos(ang), 500.0 + 340.0 * math.sin(ang)])
    oval_stroke = {"centerline_em": pts, "widths_em": [70.0] * len(pts)}
    bar_stroke = {"centerline_em": [[360.0, 500.0], [640.0, 500.0]], "widths_em": [55.0, 55.0]}

    polys = [stroke_ir_to_polygon(oval_stroke), stroke_ir_to_polygon(bar_stroke)]
    contours, stats = union_and_validate_polygons(polys)
    # Must retain the outer ring AND the inner hole(s) (never collapsed into a solid filled egg!)
    assert len(contours) >= 2, f"Expected outer + inner hole contours, got {len(contours)}"
    assert stats["area_ratio"] < 0.35, f"Loop counter was filled solid (area_ratio={stats['area_ratio']:.3f})"


def test_multithreaded_cold_font_build_uses_spawn_without_fork_warning(tmp_path: Path) -> None:
    """Verify P1: cold build (>= 32 glyphs) invoked from a multi-threaded context uses spawn with zero fork warnings or deadlocks."""
    import threading
    import warnings
    from mogu.font.builder import build_ttf_font

    from mogu.config import MoguConfig, PathsConfig
    cfg = MoguConfig(paths=PathsConfig(root=tmp_path, os_v2=tmp_path / 'os_v2', runs=tmp_path / 'runs', plates=tmp_path / 'plates', legacy=tmp_path / 'legacy'))
    glyph_irs = [_make_sample_glyph_ir(glyph_id=f"m/w/{chr(0x4E00 + i)}/0", char=chr(0x4E00 + i)) for i in range(36)]

    # Keep a live background thread running so os.fork() would trigger Python's multi-threaded fork DeprecationWarning
    stop_evt = threading.Event()
    bg = threading.Thread(target=lambda: stop_evt.wait(30.0), daemon=True)
    bg.start()
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = build_ttf_font(
                cfg,
                master_id="mt_spawn_test",
                glyph_irs=glyph_irs,
                outline_cache_dir=tmp_path / "mt_cache",
            )
        fork_warns = [w for w in caught if "multi-threaded" in str(w.message) and "fork" in str(w.message)]
        assert not fork_warns, f"Unexpected multi-threaded fork warning: {[str(w.message) for w in fork_warns]}"
        assert res.compiled_count == 36
        assert res.failed_glyphs == []
    finally:
        stop_evt.set()
        bg.join(timeout=2.0)


def test_human_review_queue_idempotent_dedup_and_ingest_warning_propagation(tmp_path: Path) -> None:
    """Verify P3: HumanReviewQueue deduplicates pending (glyph_id, reason_code) and fit_ingest surfaces enqueue errors in warnings."""
    from unittest.mock import patch
    from mogu.ingest.fit_ingest import ingest_fit_run
    from mogu.vision.queue import HumanReviewQueue

    q_path = tmp_path / "review_queue.jsonl"
    q = HumanReviewQueue(q_path)
    first = q.enqueue(
        glyph_id="unseen:m:天",
        reason="blind_rank_provider_not_configured",
        evidence_paths=["/tmp/a.png"],
        metadata={"item_type": "blind_rank_missing_provider"},
    )
    second = q.enqueue(
        glyph_id="unseen:m:天",
        reason="blind_rank_provider_not_configured",
        evidence_paths=["/tmp/b.png"],
        metadata={"item_type": "blind_rank_missing_provider"},
    )
    assert second["item_id"] == first["item_id"]
    pending = q.list_items(status="pending")
    assert len(pending) == 1
    assert pending[0]["evidence_paths"] == ["/tmp/a.png", "/tmp/b.png"]
    assert pending[0]["duplicate_count"] == 1

    # Different reason_code for same glyph_id creates a distinct pending item
    other = q.enqueue(
        glyph_id="unseen:m:天",
        reason="style_audit_rejected",
        evidence_paths=["/tmp/c.png"],
        metadata={"item_type": "style_audit_rejection"},
    )
    assert other["item_id"] != first["item_id"]
    assert len(q.list_items(status="pending")) == 2

    # fit_ingest must surface HumanReviewQueue.enqueue failures in summary["warnings"] instead of silent pass
    from mogu.config import MoguConfig, PathsConfig
    cfg = MoguConfig(paths=PathsConfig(root=tmp_path, os_v2=tmp_path / 'os_v2', runs=tmp_path / 'runs', plates=tmp_path / 'plates', legacy=tmp_path / 'legacy'))
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)
    run_dir = tmp_path / "topo_fail_run"
    run_dir.mkdir(parents=True, exist_ok=True)
    bad_ir = _make_sample_glyph_ir(glyph_id="m/w/永/0", char="永")
    bad_ir.setdefault("quality", {}).setdefault("metrics", {})["expected_strokes"] = 5
    bad_ir["quality"]["metrics"]["actual_strokes"] = 2
    bad_ir["quality"]["metrics"]["topology_count_ok"] = False
    bad_ir["quality"]["metrics"]["topology_ok"] = False
    (run_dir / "ir.json").write_text(json.dumps(bad_ir, ensure_ascii=False), encoding="utf-8")

    try:
        with patch.object(HumanReviewQueue, "enqueue", side_effect=OSError("disk_full")):
            summary = ingest_fit_run(
                cfg, repo, blobs, run_dir=run_dir, master_id="m", work_id="w", enqueue_topology_failures=True
            )
        assert len(summary["failed_glyphs"]) == 1
        assert len(summary["warnings"]) == 1
        assert "human_review_enqueue_failed" in summary["warnings"][0]
        assert "disk_full" in summary["warnings"][0]
    finally:
        repo.close()


def test_builder_selects_best_duplicate_glyph_and_reports_warning(tmp_path: Path) -> None:
    """Duplicate chars must prefer approved/better-quality glyph instead of silent input-order first-seen."""
    from mogu.config import load_config
    from mogu.font.builder import build_ttf_font

    cfg = load_config(root_override=tmp_path)
    cfg.ensure_dirs()
    low = _make_sample_glyph_ir(glyph_id="m/w/永/low", char="永")
    low["quality"] = {
        "accepted": None,
        "confidence": 0.30,
        "metrics": {"soft_iou": 0.30, "total_loss": 0.90, "topology_ok": False, "topology_count_ok": False},
    }
    high = _make_sample_glyph_ir(glyph_id="m/w/永/high", char="永")
    high["quality"] = {
        "accepted": True,
        "confidence": 0.95,
        "metrics": {"soft_iou": 0.92, "total_loss": 0.10, "topology_ok": True, "topology_count_ok": True},
    }
    res = build_ttf_font(cfg, master_id="m", glyph_irs=[low, high], charset="永", build_id="b_dup_rank")
    assert res.compiled_count == 1
    assert res.duplicate_glyphs and res.duplicate_glyphs[0]["selected_glyph_id"] == "m/w/永/high"
    assert res.duplicate_glyphs[0]["skipped_glyph_ids"] == ["m/w/永/low"]
    assert any("duplicate char '永'" in w and "m/w/永/high" in w for w in res.warnings)
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["duplicate_glyphs"][0]["selected_glyph_id"] == "m/w/永/high"
    assert manifest["warnings"] == res.warnings
    # Raster QA must use the same quality-ranked chosen IR, not the lower-quality first input.
    from mogu.font.render import verify_ttf_raster_ink

    check = verify_ttf_raster_ink(res.ttf_path, chars=["永"], glyph_irs=[low, high])
    assert check["passed"] is True and check["structural_issues"] == {}


def test_review_queue_repo_failure_leaves_item_pending_and_windows_lock_path(tmp_path: Path, monkeypatch) -> None:
    """Repo writeback failure must not resolve queue item; msvcrt fallback must lock/unlock."""
    import mogu.vision.queue as queue_mod
    from mogu.vision.queue import HumanReviewQueue

    q = HumanReviewQueue(tmp_path / "queue.jsonl")
    item = q.enqueue(glyph_id="unseen:m:天", reason="style_audit_rejected", evidence_paths=["/tmp/a.png"])

    class FailingRepo:
        def set_verdict(self, _doc):
            raise RuntimeError("db is locked")

        def mark_accepted(self, *args, **kwargs):
            raise AssertionError("must not be called when set_verdict fails")

    try:
        q.apply_human_verdict(item["item_id"], verdict="pass", note="ok", repo=FailingRepo())
        raise AssertionError("expected repo failure")
    except RuntimeError as exc:
        assert "db is locked" in str(exc)
    pending = q.list_items(status="pending")
    assert len(pending) == 1 and pending[0]["human_verdict"] is None

    calls: list[int] = []

    class FakeMsvcrt:
        LK_NBLCK = 11
        LK_UNLCK = 22

        @staticmethod
        def locking(_fd, mode, nbytes):
            assert nbytes == 1
            calls.append(mode)

    monkeypatch.setattr(queue_mod, "fcntl", None)
    monkeypatch.setattr(queue_mod, "msvcrt", FakeMsvcrt)
    q.enqueue(glyph_id="unseen:m:地", reason="style_audit_rejected", evidence_paths=["/tmp/b.png"])
    assert calls[:2] == [FakeMsvcrt.LK_NBLCK, FakeMsvcrt.LK_UNLCK]


def test_probe_capabilities_fallback_includes_style_strength_key(tmp_path: Path) -> None:
    """All capability discovery branches must expose the same key set (including style_strength)."""
    import stat
    from mogu.config import YanshiConfig
    from mogu.orchestrator.runner import YanshiFitRunner

    fake_bin = tmp_path / "legacy-yanshi-fit"
    fake_bin.write_text(
        rf"""#!{sys.executable}
import sys
args = sys.argv[1:]
if args == ["--capabilities"]:
    print("unknown flag")
    sys.exit(1)
if "--help" in args:
    print("yanshi-fit fit-plate --image <img> --text <t> --out-dir <dir> --out-ir <ir> --work-size 128")
    print("  yanshi-fit style-fit --request <req.json> --out-dir <dir>")
    sys.exit(0)
print("unknown subcommand")
sys.exit(2)
""",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(fake_bin), cli_protocol="auto"))
    caps = runner.probe_capabilities()
    assert caps["style_fit"] is True
    assert "style_strength" in caps and caps["style_strength"] is True
