"""Tests for provenance anti-pollution, ingest confidence formula, and Curator manifest."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.config import MoguConfig
from mogu.ingest.curator import consume_crop_manifest
from mogu.ingest.fit_ingest import compute_ingest_confidence, ingest_fit_run
from mogu.ingest.provenance import (
    detect_self_reference,
    is_allowed_in_category_skeleton,
    is_allowed_in_style_pack,
    provenance_weight,
)
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository

from .conftest import make_sample_ir


def test_provenance_anti_pollution_rules() -> None:
    assert provenance_weight("authentic") == 1.0
    assert provenance_weight("tracing_copy") == 0.6
    assert provenance_weight("later_copy") == 0.3
    assert provenance_weight("imitation_A") == 0.25
    assert provenance_weight("synthetic") == 0.0

    assert is_allowed_in_style_pack("authentic") is True
    assert is_allowed_in_style_pack("tracing_copy", include_tracing_copy=True) is True
    assert is_allowed_in_style_pack("imitation_A") is False
    assert is_allowed_in_style_pack("synthetic") is False
    assert is_allowed_in_category_skeleton("authentic") is True
    assert is_allowed_in_category_skeleton("synthetic") is False
    assert detect_self_reference("abc", {"abc", "def"}) is True


def test_ingest_confidence_and_deduplication(
    tmp_cfg: MoguConfig, tmp_repo: Repository, tmp_blobs: BlobStore, tmp_path: Path
) -> None:
    conf = compute_ingest_confidence({"soft_iou": 0.88, "edge_chamfer_em": 1.2, "skeleton_dist_em": 1.0, "width_rel_err": 0.04, "kinematics_stability": 0.92})
    assert 0.80 < conf <= 1.0
    # 真实 yanshi IR 量纲（1000-em 坐标）不能把正常拟合压到 ~0.4。
    real_like = compute_ingest_confidence(
        {"soft_iou": 0.70, "edge_chamfer_em": 12.0, "skeleton_dist_em": 5.0, "width_rel_err": 0.42},
        fit_confidence=0.75,
    )
    assert 0.65 <= real_like <= 0.85
    weak_real = compute_ingest_confidence(
        {"soft_iou": 0.32, "edge_chamfer_em": 80.0, "skeleton_dist_em": 20.0, "width_rel_err": 0.72},
        fit_confidence=0.30,
    )
    assert weak_real < 0.50

    run_dir = tmp_path / "yanshi_run"
    g1 = run_dir / "g1"
    g1.mkdir(parents=True)
    ir = make_sample_ir(glyph_id="ouyangxun/jiuchenggong/永/0")
    (g1 / "ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")

    # Duplicate glyph with identical crop_sha256
    g2 = run_dir / "g2"
    g2.mkdir(parents=True)
    (g2 / "ir.json").write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")

    summary = ingest_fit_run(
        tmp_cfg,
        tmp_repo,
        tmp_blobs,
        run_dir=run_dir,
        master_id="ouyangxun",
        work_id="jiuchenggong",
        provenance_grade="authentic",
    )
    assert len(summary["ingested"]) == 1
    assert len(summary["skipped_duplicates"]) == 1


def test_curator_manifest_consumption_isolates_c_grade(tmp_path: Path) -> None:
    manifest = {
        "schema_version": "crop-manifest/1.0",
        "plate_id": "plate_001",
        "plate_usable": True,
        "reading_order": ["1", "2"],
        "chars": [
            {
                "order": 1,
                "crop_box": {"x": 100, "y": 100, "w": 200, "h": 210},
                "text": "永",
                "text_candidates": ["永"],
                "script": "kaishu",
                "variant": "traditional",
                "quality": "A",
                "is_imitation": False,
                "imitation_confidence": 0.05,
                "notes": "",
                "confidence": 0.95,
            },
            {
                "order": 2,
                "crop_box": {"x": 320, "y": 100, "w": 195, "h": 205},
                "text": "和",
                "text_candidates": ["和"],
                "script": "kaishu",
                "variant": "traditional",
                "quality": "C",
                "is_imitation": False,
                "imitation_confidence": 0.10,
                "notes": "heavily damaged",
                "confidence": 0.40,
            },
        ],
    }
    mpath = tmp_path / "crop_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    res = consume_crop_manifest(mpath, allow_c_grade=False)
    assert len(res["usable_chars"]) == 1
    assert len(res["isolated_c_chars"]) == 1
