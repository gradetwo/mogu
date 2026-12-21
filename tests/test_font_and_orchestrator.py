"""Tests for font compilation (pathops + fontTools + FreeType render + GB2312) and orchestrator."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fontTools.ttLib import TTFont

from mogu.config import MoguConfig, YanshiConfig
from mogu.font.builder import build_ttf_font
from mogu.font.coverage import analyze_ttf_coverage, gb2312_hanzi_set
from mogu.font.render import render_font_qa_sheets
from mogu.orchestrator.cache import IdempotencyCache, make_idempotency_key
from mogu.orchestrator.jobs import JobStateMachine
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.store.repository import Repository

from .conftest import make_sample_ir


def test_gb2312_charset_has_exact_6763_hanzi() -> None:
    assert len(gb2312_hanzi_set()) == 6763


def test_ttf_compile_render_and_failed_glyph_tracking(tmp_cfg: MoguConfig) -> None:
    good_irs = [
        make_sample_ir(char="永", glyph_id="ouyangxun/w1/永/0"),
        make_sample_ir(char="和", glyph_id="ouyangxun/w1/和/1"),
    ]
    # Broken glyph with out-of-bounds coordinates -> must be recorded as font_build_failed, NOT crash or silently vanish
    bad_ir = make_sample_ir(char="坏", glyph_id="ouyangxun/w1/坏/2")
    bad_ir["strokes"][0]["centerline_em"] = [[5000.0, 5000.0], [5200.0, 5200.0]]

    res = build_ttf_font(tmp_cfg, master_id="ouyangxun", glyph_irs=good_irs + [bad_ir], weight="Regular")
    assert res.ttf_path.exists()
    assert res.manifest_path.exists()
    assert res.compiled_count == 2
    assert len(res.failed_glyphs) == 1
    assert res.failed_glyphs[0]["status"] == "font_build_failed"

    tt = TTFont(str(res.ttf_path))
    assert tt["head"].unitsPerEm == 1000
    assert tt["hhea"].ascent == 880
    assert tt["hhea"].descent == -120
    assert "vhea" in tt and "vmtx" in tt
    # Only real vertical-writing GSUB features are allowed (no fake calt/multi-weight variants).
    gsub_tags = {fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord}
    assert gsub_tags <= {"vert", "vrt2"}
    assert "calt" not in gsub_tags
    tt.close()

    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert manifest["license"] == "MITNC-1.0"
    assert manifest["ttf_sha256"] == res.ttf_sha256

    cov = analyze_ttf_coverage(res.ttf_path)
    assert cov["gb2312_total"] == 6763
    assert cov["gb2312_covered"] == 2
    assert cov["empty_glyphs"] == []

    sheets = render_font_qa_sheets(res.ttf_path, res.ttf_path.parent / "qa_sheets")
    assert Path(sheets["multisize_path"]).exists()
    assert Path(sheets["vertical_path"]).exists()
    assert Path(sheets["overview_paths"][0]).exists()


def test_job_state_machine_and_idempotency_cache(tmp_repo: Repository, tmp_path: Path) -> None:
    sm = JobStateMachine(tmp_repo, kind="plate")
    assert sm.state == "pending"
    sm.transition("curator_pending")
    sm.transition("fit_queued")
    sm.transition("fitting")
    sm.transition("fit_done")
    sm.transition("critic_reviewing")
    sm.transition("accepted")
    assert sm.state == "accepted"

    with pytest.raises(ValueError):
        sm.transition("pending")

    cache = IdempotencyCache(tmp_path / "idem")
    key = make_idempotency_key(
        stage="fit_plate",
        master_id="ouyangxun",
        work_id="w1",
        glyph_key="永",
        fit_version="0.1.0",
        input_hash="abc123",
        prompt_version="fit_critic_1.0",
    )
    assert cache.get(key) is None
    cache.put(key, {"verdict": "pass"})
    assert cache.get(key) == {"verdict": "pass"}


def test_yanshi_fit_runner_subprocess_contract(tmp_path: Path) -> None:
    # Create a tiny executable python stub acting as yanshi-fit CLI
    stub = tmp_path / "fake_yanshi_fit.py"
    ir = make_sample_ir()
    stub.write_text(
        f"""#!{sys.executable}
import argparse, json
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("subcmd")
p.add_argument("--request", required=True)
p.add_argument("--out-dir", required=True)
p.add_argument("--jobs", default="1")
args = p.parse_args()
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "ir.json").write_text({json.dumps(json.dumps(ir, ensure_ascii=False))}, encoding="utf-8")
print("stub ok")
""",
        encoding="utf-8",
    )
    stub.chmod(0o755)

    runner = YanshiFitRunner(YanshiConfig(fit_bin=str(stub), timeout_sec=15, jobs=2), max_retries=0)
    res = runner.fit_plate({"schema_version": "crop-manifest/1.0", "plate_id": "p1", "plate_usable": True, "chars": []}, tmp_path / "run_1")
    assert res.returncode == 0
    assert (res.out_dir / "ir.json").exists()
    assert res.stdout_log.read_text(encoding="utf-8").strip() == "stub ok"
