"""Shared pytest fixtures for Mogu v2 tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

from mogu.config import (
    FontsConfig,
    GatesConfig,
    MoguConfig,
    PathsConfig,
    VisionConfig,
    YanshiConfig,
)
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository


def make_sample_ir(
    *,
    char: str = "永",
    glyph_id: str = "ouyangxun/jiuchenggong/永/0",
    master: str = "ouyangxun",
    work: str = "jiuchenggong",
    script: str = "kai",
    provenance_grade: str = "authentic",
    width_scale: float = 1.0,
    confidence: float = 0.91,
) -> dict[str, Any]:
    """Create a valid, realistic callig-ir/2.0 GlyphIR with 3 well-formed strokes."""
    return {
        "schema_version": "callig-ir/2.0",
        "glyph_id": glyph_id,
        "char": char,
        "script": script,
        "variant": "traditional",
        "em_size": 1000,
        "source_to_em": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "source": {
            "plate_id": "plate_01",
            "crop_sha256": f"sha_{glyph_id}",
        },
        "provenance": {
            "master_id": master,
            "work_id": work,
            "provenance_grade": provenance_grade,
            "license": "MITNC-1.0",
        },
        "strokes": [
            {
                "stroke_index": 1,
                "kind": "heng",
                "centerline_em": [[220.0, 320.0], [500.0, 295.0], [760.0, 275.0]],
                "widths_em": [48.0 * width_scale, 40.0 * width_scale, 56.0 * width_scale],
                "entry_style": "hidden_tip",
                "exit_style": "square",
                "corner_style": "none",
                "confidence": 0.94,
            },
            {
                "stroke_index": 2,
                "kind": "shu",
                "centerline_em": [[500.0, 295.0], [502.0, 580.0], [495.0, 860.0]],
                "widths_em": [52.0 * width_scale, 48.0 * width_scale, 44.0 * width_scale],
                "entry_style": "round",
                "exit_style": "tapered",
                "corner_style": "folded",
                "confidence": 0.92,
            },
            {
                "stroke_index": 3,
                "kind": "na",
                "centerline_em": [[510.0, 480.0], [660.0, 650.0], [835.0, 815.0]],
                "widths_em": [36.0 * width_scale, 64.0 * width_scale, 24.0 * width_scale],
                "entry_style": "round",
                "exit_style": "tapered",
                "corner_style": "none",
                "confidence": 0.90,
            },
        ],
        "material": {
            "ink_density": 0.84,
            "paper_absorbency": 0.42,
            "brush_stiffness": 0.65,
            "wetness": 0.55,
        },
        "metrics": {
            "iou": 0.86,
            "coverage": 0.91,
            "edge_l1": 0.08,
            "residual_max": 0.14,
            "confidence": confidence,
        },
        "quality": {
            "accepted": False,
            "confidence": confidence,
        },
    }


def save_ir_to_repo(cfg: MoguConfig, repo: Repository, ir: dict[str, Any], *, accepted: bool = True) -> Path:
    ir_path = cfg.paths.glyphs_dir / f"{ir['glyph_id'].replace('/', '_')}.json"
    ir_path.parent.mkdir(parents=True, exist_ok=True)
    ir_path.write_text(json.dumps(ir, ensure_ascii=False, indent=2), encoding="utf-8")
    repo.insert_glyph(ir, ir_path)
    if accepted:
        repo.mark_accepted(ir["glyph_id"], True)
    return ir_path


def make_glyph_png(path: Path, *, shift_x: int = 0, size: int = 256) -> Path:
    """Create a deterministic synthetic calligraphy-like PNG."""
    img = Image.new("RGB", (size, size), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    s = size / 1000.0
    draw.line([(220 * s + shift_x, 320 * s), (760 * s + shift_x, 275 * s)], fill=(15, 15, 15), width=max(4, int(44 * s)))
    draw.line([(500 * s + shift_x, 295 * s), (495 * s + shift_x, 860 * s)], fill=(15, 15, 15), width=max(4, int(46 * s)))
    draw.line([(510 * s + shift_x, 480 * s), (835 * s + shift_x, 815 * s)], fill=(15, 15, 15), width=max(4, int(48 * s)))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)
    return path


@pytest.fixture
def tmp_cfg(tmp_path: Path) -> MoguConfig:
    os_v2 = tmp_path / "os" / "v2"
    paths = PathsConfig(
        root=tmp_path,
        os_v2=os_v2,
        runs=os_v2 / "runs",
        plates=os_v2 / "plates",
        legacy=tmp_path / "legacy",
    )
    cfg = MoguConfig(
        paths=paths,
        yanshi=YanshiConfig(),
        vision=VisionConfig(cache_dir=os_v2 / "vlm_cache"),
        gates=GatesConfig(),
        fonts=FontsConfig(),
    )
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def tmp_repo(tmp_cfg: MoguConfig) -> Repository:
    repo = Repository(tmp_cfg.paths.db_path, tmp_cfg.paths.os_v2)
    yield repo
    repo.close()


@pytest.fixture
def tmp_blobs(tmp_cfg: MoguConfig) -> BlobStore:
    return BlobStore(tmp_cfg.paths.blobs_dir)
