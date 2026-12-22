"""Optional real-binary end-to-end regression suite (yanshi-fit -> fit_ingest -> font build -> raster QA).

Automatically runs when `YANSHI_FIT_BIN` is set or a compiled `../yanshi/target/release/yanshi-fit`
binary exists alongside the `mogu` repository; skips cleanly in environments without the Rust binary.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from mogu.compose.request_builder import build_style_fit_request
from mogu.config import MoguConfig, PathsConfig, YanshiConfig
from mogu.font.builder import build_ttf_font
from mogu.font.render import render_font_qa_sheets
from mogu.ingest.fit_ingest import ingest_fit_run
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository


def _resolve_yanshi_bin() -> Path | None:
    env_bin = os.environ.get("YANSHI_FIT_BIN", "").strip()
    if env_bin:
        p = Path(env_bin)
        if p.exists() and os.access(p, os.X_OK):
            return p
    sibling = Path(__file__).resolve().parents[2] / "yanshi" / "target" / "release" / "yanshi-fit"
    if sibling.exists() and os.access(sibling, os.X_OK):
        return sibling
    return None


def _find_cjk_font() -> str | None:
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/arphic/ukai.ttc",
        "/usr/share/fonts/truetype/arphic/uming.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _render_single_char_plate(char: str, out_path: Path, *, size: int = 192) -> Path:
    font_path = _find_cjk_font()
    img = Image.new("RGB", (size, size), (246, 243, 236))
    draw = ImageDraw.Draw(img)
    if font_path:
        font = ImageFont.truetype(font_path, int(size * 0.72))
        bbox = draw.textbbox((0, 0), char, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text(((size - tw) / 2 - bbox[0], (size - th) / 2 - bbox[1]), char, fill=(22, 20, 18), font=font)
    else:
        # Clean synthetic fallback ("三" horizontal bars) if no system CJK font is installed
        for y in (int(size * 0.25), int(size * 0.50), int(size * 0.75)):
            draw.rectangle([int(size * 0.18), y - 8, int(size * 0.82), y + 8], fill=(22, 20, 18))
    img.save(out_path)
    return out_path


def _image_ink_ratio(path: Path) -> float:
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return float(np.mean(arr < 180.0))


@pytest.mark.real_yanshi
def test_real_yanshi_fit_single_ingest_font_build_and_style_ab(tmp_path: Path) -> None:
    ybin = _resolve_yanshi_bin()
    if ybin is None:
        pytest.skip("Compiled yanshi-fit binary not found (set YANSHI_FIT_BIN to enable)")

    ws = tmp_path / "ws"
    cfg = MoguConfig(
        paths=PathsConfig(
            root=ws,
            os_v2=ws / "os_v2",
            runs=ws / "runs",
            plates=ws / "plates",
            legacy=ws / "legacy",
        ),
        yanshi=YanshiConfig(
            fit_bin=str(ybin),
            cli_protocol="auto",
            work_size=128,
            jobs=2,
            timeout_sec=120,
        ),
    )
    runner = YanshiFitRunner(cfg.yanshi, max_retries=0)
    assert runner.detect_protocol() == "yanshi_cli"

    # 1. Real yanshi-fit fit-single on 4 representative kaishu characters
    chars = ["永", "三", "山", "日"] if _find_cjk_font() else ["三"]
    repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
    blobs = BlobStore(cfg.paths.blobs_dir)

    width_errs: list[float] = []
    topo_ok_count = 0
    ingested_ids: list[str] = []

    try:
        for idx, ch in enumerate(chars):
            img_p = _render_single_char_plate(ch, tmp_path / f"char_{idx}.png")
            run_dir = ws / "runs" / f"fit_{idx}"
            res = runner.fit_single_cli(
                crop_image=img_p,
                char=ch,
                script="kaishu",
                run_dir=run_dir,
                work_size=128,
                master="ouyang_xun",
                work_id="jiuchenggong_e2e",
                plate_id=f"p{idx:02d}",
            )
            assert res.returncode == 0
            plate_ir = json.loads((res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
            assert len(plate_ir["glyphs"]) == 1
            m = plate_ir["glyphs"][0]["quality"]["metrics"]
            width_errs.append(float(m.get("width_rel_err", 0.0)))
            if m.get("topology_ok"):
                topo_ok_count += 1

            ing = ingest_fit_run(
                cfg,
                repo,
                blobs,
                run_dir=res.out_dir,
                master_id="ouyang_xun",
                work_id="jiuchenggong_e2e",
                enqueue_topology_failures=True,
            )
            assert ing["warnings"] == []
            ingested_ids.extend(ing["ingested"])

        mean_werr = sum(width_errs) / max(1, len(width_errs))
        topo_rate = topo_ok_count / max(1, len(chars))
        assert mean_werr <= 0.45, f"mean width_rel_err too high: {mean_werr:.3f}"
        assert topo_rate >= 0.75, f"topology pass rate too low: {topo_rate:.2f} ({topo_ok_count}/{len(chars)})"
        assert len(ingested_ids) == topo_ok_count

        # 2. Font build + raster QA from real ingested IRs
        rows = repo.query_glyphs(master_id="ouyang_xun")
        glyph_irs = [repo.load_ir(r) for r in rows]
        build_res = build_ttf_font(
            cfg,
            master_id="ouyang_xun",
            glyph_irs=glyph_irs,
            outline_cache_dir=ws / "outline_cache",
        )
        unique_chars = len({str(ir.get("char", "")) for ir in glyph_irs})
        assert build_res.compiled_count == unique_chars
        assert build_res.failed_glyphs == []

        qa_dir = ws / "qa"
        qa_res = render_font_qa_sheets(build_res.ttf_path, qa_dir, glyph_irs=glyph_irs)
        assert (qa_dir / "specimen_overview_p1.png").exists()
        assert (qa_dir / "specimen_vertical.png").exists()
        assert qa_res.get("structural_failures", []) == []

        # 3. Real style-fit A/B (style_strength=0.0 vs 1.0) verifying ink density stays bounded
        req_base = build_style_fit_request(cfg, "ouyang_xun", "天", "kaishu", num_candidates=1, style_strength=0.0)
        req_styled = build_style_fit_request(cfg, "ouyang_xun", "天", "kaishu", num_candidates=1, style_strength=1.0)
        res_base = runner.style_fit(req_base, ws / "runs" / "sf_base")
        res_styled = runner.style_fit(req_styled, ws / "runs" / "sf_styled")
        render_base = res_base.out_dir / "cand_000" / "render.png"
        render_styled = res_styled.out_dir / "cand_000" / "render.png"
        assert render_base.exists() and render_styled.exists()
        ink_base = _image_ink_ratio(render_base)
        ink_styled = _image_ink_ratio(render_styled)
        assert 0.03 <= ink_base <= 0.60, f"baseline ink ratio out of bounds: {ink_base:.3f}"
        assert 0.03 <= ink_styled <= 0.60, f"styled ink ratio out of bounds: {ink_styled:.3f}"
        assert abs(ink_styled - ink_base) <= 0.25, f"excessive ink ratio drift: base={ink_base:.3f} styled={ink_styled:.3f}"
    finally:
        repo.close()


@pytest.mark.real_yanshi
def test_real_yanshi_warm_paper_and_tight_border_single_char_regressions(tmp_path: Path) -> None:
    """Regression: warm sepia paper must not be stripped as red seal; single-char tight crop must keep edge strokes."""
    ybin = _resolve_yanshi_bin()
    if ybin is None:
        pytest.skip("Compiled yanshi-fit binary not found (set YANSHI_FIT_BIN to enable)")

    ws = tmp_path / "ws"
    cfg = MoguConfig(
        paths=PathsConfig(root=ws, os_v2=ws / "os_v2", runs=ws / "runs", plates=ws / "plates", legacy=ws / "legacy"),
        yanshi=YanshiConfig(fit_bin=str(ybin), cli_protocol="auto", work_size=128, jobs=1, timeout_sec=120),
    )
    runner = YanshiFitRunner(cfg.yanshi, max_retries=0)

    # 1) Warm sepia paper (similar to 《祭侄文稿》 paper tone) with dark ink "十"
    warm_path = tmp_path / "warm_shi.png"
    img = Image.new("RGB", (190, 170), (205, 165, 105))
    draw = ImageDraw.Draw(img)
    draw.rectangle([82, 15, 112, 150], fill=(22, 20, 18))
    draw.rectangle([20, 70, 170, 100], fill=(22, 20, 18))
    img.save(warm_path)

    # 2) Dark rubbing with a border-touching top stroke and an interior bottom stroke ("二")
    tight_path = tmp_path / "tight_er.png"
    img2 = Image.new("RGB", (190, 160), (40, 40, 40))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle([20, 0, 170, 22], fill=(235, 235, 230))
    draw2.rectangle([40, 110, 150, 140], fill=(235, 235, 230))
    img2.save(tight_path)

    for idx, (img_path, ch, run_name) in enumerate(
        [(warm_path, "十", "warm"), (tight_path, "二", "tight")]
    ):
        res = runner.fit_single_cli(
            crop_image=img_path,
            char=ch,
            script="kaishu",
            run_dir=ws / "runs" / f"{run_name}_{idx}",
            work_size=128,
            master="regression",
            work_id="real_scene_regression",
            plate_id=f"r{idx}",
        )
        assert res.returncode == 0, res.stderr_log.read_text(encoding="utf-8", errors="replace") if res.stderr_log.exists() else res.command
        ir_doc = json.loads((res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
        glyph = ir_doc["glyphs"][0]
        metrics = glyph["quality"]["metrics"]
        assert float(metrics.get("soft_iou", 0.0)) >= 0.45, f"{run_name}: soft_iou too low: {metrics}"
        assert int(metrics.get("actual_strokes", 0)) == 2, f"{run_name}: expected 2 strokes, got {metrics}"
