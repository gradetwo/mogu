"""Offline tests for corpus Stage 0 visual screening and Stage 1 feature points."""
from __future__ import annotations

import json
import sqlite3
import zlib
from pathlib import Path

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")
import cv2
import numpy as np

from mogu.corpus.stage01 import (
    _STAGE0_COLS,
    _STAGE1_COLS,
    compute_stage0_from_crop,
    extract_stage1_from_mask,
    load_gray_image,
    run_stage01,
    summarize_stage01,
)
from mogu.store.db import init_db


def _draw_glyph(path: Path, w: int = 140, h: int = 140) -> None:
    img = np.full((h, w, 3), 255, dtype=np.uint8)
    # A simple 米-like multi-stroke glyph with thick black ink and margins.
    cv2.line(img, (24, 34), (116, 34), (20, 20, 20), 7)   # heng
    cv2.line(img, (70, 14), (70, 126), (20, 20, 20), 7)   # shu
    cv2.line(img, (70, 42), (24, 108), (20, 20, 20), 6)   # pie
    cv2.line(img, (70, 42), (116, 108), (20, 20, 20), 6)  # na
    cv2.line(img, (34, 118), (106, 118), (20, 20, 20), 5) # bottom heng
    cv2.imwrite(str(path), img)


def _make_db(tmp_path: Path):
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    return db, conn


def _insert_source(conn: sqlite3.Connection, *, source_id: str, dataset_id: str, meta: dict | None = None,
                   calligrapher: str = "测试作者", dynasty: str = "唐", script: str = "kai") -> None:
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, dynasty, script,
           script_label, metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?,?)""",
        (source_id, dataset_id, "test", calligrapher, dynasty, script, "楷书",
         json.dumps(meta or {}, ensure_ascii=False), "2026-01-01T00:00:00+00:00"),
    )


def _insert_char(conn: sqlite3.Connection, *, record_id: str, source_id: str, dataset_id: str, char: str,
                 bbox: list[float] | None = None, char_index: int = 0) -> None:
    conn.execute(
        """INSERT INTO corpus_characters(record_id, source_id, dataset_id, char, char_index, calligrapher,
           dynasty, script, bbox_norm_json, ground_truth_text, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (record_id, source_id, dataset_id, char, char_index, "测试作者", "唐", "kai",
         json.dumps(bbox) if bbox is not None else None, char, "2026-01-01T00:00:00+00:00"),
    )


def _insert_image(conn: sqlite3.Connection, *, source_id: str, dataset_id: str, rel: str, width: int, height: int) -> None:
    conn.execute(
        """INSERT INTO corpus_images(source_id, dataset_id, row_index, image_filename, local_relpath,
           image_width, image_height, file_bytes, sha256, status, fetched_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (source_id, dataset_id, 0, Path(rel).name, rel, width, height, 1, "0" * 64, "ok", "2026-01-01T00:00:00+00:00"),
    )


def test_stage01_good_glyph_and_resume(tmp_path: Path):
    cache = tmp_path / "cache"
    (cache / "images" / "callitrain").mkdir(parents=True)
    _draw_glyph(cache / "images" / "callitrain" / "row_00000.jpg")
    db, conn = _make_db(tmp_path)
    _insert_source(conn, source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain", meta={"quality": "clear"})
    _insert_char(conn, record_id="r0", source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain",
                 char="米", bbox=[0.1, 0.05, 0.9, 0.95])
    _insert_image(conn, source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain",
                  rel="images/callitrain/row_00000.jpg", width=140, height=140)
    conn.commit()
    conn.close()

    summary = run_stage01(db, cache, mode="stage01", workers=1, progress=False)
    assert summary["coverage"]["stage0_rows"] == 1
    assert summary["coverage"]["stage1_rows"] == 1
    assert summary["stage0"]["by_grade"].get("A") == 1
    assert summary["stage1"]["by_status"].get("ok") == 1

    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    r0 = con.execute("SELECT * FROM corpus_stage0 WHERE record_id='r0'").fetchone()
    r1 = con.execute("SELECT * FROM corpus_stage1 WHERE record_id='r0'").fetchone()
    assert r0["quality_grade"] == "A"
    assert r0["visual_gate_status"] == "PASS"
    assert r0["production_eligible"] == 1
    assert r0["reference_only"] == 0
    assert r0["ink_ratio"] > 0.02
    assert r0["blur_score"] > 20
    assert json.loads(r0["defect_tags_json"]) == []

    assert r1["status"] == "ok"
    assert r1["quality_grade"] == "A"
    assert r1["stroke_count"] >= 2
    structural = json.loads(r1["structural_json"])
    style = json.loads(r1["style_json"])
    assert {"ink_bbox", "optical_centroid", "zhonggong_ratio", "aspect_ratio", "ids_operator"} <= set(structural)
    assert {"kangjian_deg", "thick_thin_ratio", "ligature_rate", "ink_density", "has_horizontal_stroke"} <= set(style)
    strokes = json.loads(zlib.decompress(r1["stroke_keypoints_z"]).decode("utf-8"))
    assert len(strokes) == r1["stroke_count"]
    assert {"entry_pt", "body_samples", "exit_pt", "pressure_envelope", "stroke_class"} <= set(strokes[0])

    # resume: everything already present, no new processing
    summary2 = run_stage01(db, cache, mode="stage01", workers=1, skip_existing=True, progress=False)
    assert summary2["run"]["characters_processed"] == 0
    con.close()


def test_stage0_missing_image_and_blurry_metadata(tmp_path: Path):
    cache = tmp_path / "cache"
    cache.mkdir()
    db, conn = _make_db(tmp_path)
    _insert_source(conn, source_id="hcsu:bei:1", dataset_id="Tongji209/HCSU", meta={"quality": "blurry", "subset": "bei"})
    _insert_char(conn, record_id="hcsu1", source_id="hcsu:bei:1", dataset_id="Tongji209/HCSU", char="永", bbox=None)
    conn.commit()
    conn.close()

    summary = run_stage01(db, cache, mode="stage01", workers=1, progress=False)
    assert summary["stage0"]["by_grade"].get("C") == 1
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    r0 = con.execute("SELECT * FROM corpus_stage0 WHERE record_id='hcsu1'").fetchone()
    r1 = con.execute("SELECT * FROM corpus_stage1 WHERE record_id='hcsu1'").fetchone()
    assert "image_unavailable" in json.loads(r0["defect_tags_json"])
    assert r0["production_eligible"] == 0
    assert r1["status"] == "no_image"
    con.close()

    # Now provide the image and verify HCSU metadata quality caps grade to B / reference_only.
    db2, conn2 = _make_db(tmp_path / "second")
    (tmp_path / "second" / "cache").mkdir()
    _draw_glyph(tmp_path / "second" / "cache" / "yong.png", 160, 160)
    import cv2 as _cv2
    _blur_p = tmp_path / "second" / "cache" / "yong.png"
    _img_b = _cv2.imread(str(_blur_p), _cv2.IMREAD_GRAYSCALE)
    _img_soft = _cv2.GaussianBlur(_img_b, (15, 15), 4.0)
    _cv2.imwrite(str(_blur_p), _img_soft)
    _insert_source(conn2, source_id="hcsu:bei:1", dataset_id="Tongji209/HCSU", meta={"quality": "blurry", "subset": "bei"})
    _insert_char(conn2, record_id="hcsu1", source_id="hcsu:bei:1", dataset_id="Tongji209/HCSU", char="永")
    _insert_image(conn2, source_id="hcsu:bei:1", dataset_id="Tongji209/HCSU", rel="yong.png", width=160, height=160)
    conn2.commit()
    conn2.close()
    run_stage01(db2, tmp_path / "second" / "cache", mode="stage01", workers=1, progress=False)
    con2 = sqlite3.connect(db2)
    con2.row_factory = sqlite3.Row
    row = con2.execute("SELECT * FROM corpus_stage0 WHERE record_id='hcsu1'").fetchone()
    assert row["quality_grade"] == "B"
    assert row["visual_gate_status"] == "REVIEW"
    assert row["reference_only"] == 1
    assert row["production_eligible"] == 0
    assert bool({"source_quality_blurry", "soft_blur"} & set(json.loads(row["defect_tags_json"])))
    con2.close()


def test_stage0_defects_and_flat_image():
    flat = np.full((64, 64), 255, dtype=np.uint8)
    fields, _, _ = compute_stage0_from_crop(flat, 0.0, {}, "gtang666/CalliTrain", 64, 64)
    assert fields["quality_grade"] == "C"
    assert "flat_or_empty_image" in fields["defect_tags_json"]

    tiny = np.zeros((8, 8), dtype=np.uint8)
    fields2, _, _ = compute_stage0_from_crop(tiny, 0.6, {}, "gtang666/CalliTrain", 8, 8)
    assert fields2["quality_grade"] == "C"
    tags = json.loads(fields2["defect_tags_json"])
    assert "crop_too_small" in tags and "bbox_mostly_clipped" in tags


def test_transparent_png_composited_on_white(tmp_path: Path):
    rgba = np.zeros((60, 60, 4), dtype=np.uint8)
    cv2.line(rgba, (10, 10), (50, 50), (0, 0, 0, 255), 6)
    path = tmp_path / "alpha.png"
    cv2.imwrite(str(path), rgba)
    gray = load_gray_image(path)
    assert gray is not None and gray.shape == (60, 60)
    assert gray[0, 0] > 240  # transparent background -> white paper
    assert gray[29, 29] < 40  # opaque stroke -> dark ink


def test_stage1_mask_extraction_contract():
    mask = np.zeros((80, 80), dtype=bool)
    cv2.line(mask.view(np.uint8), (20, 16), (60, 16), 1, 5)
    cv2.line(mask.view(np.uint8), (40, 10), (40, 70), 1, 5)
    fp = extract_stage1_from_mask(mask, "十", "kai", {"ids_operator": "single", "stroke_count": 2})
    assert fp is not None
    assert fp["schema_version"] == "1.1.0"
    assert fp["structural_keypoints"]["benchmark_stroke_count"] == 2
    assert len(fp["stroke_keypoints"]) >= 1
    assert 0.0 <= fp["structural_keypoints"]["zhonggong_ratio"] <= 1.0
    assert fp["style_keypoints"]["has_horizontal_stroke"] is True


def test_cli_stage01_limit_and_summary(tmp_path: Path, capsys):
    from mogu.cli import main

    cache = tmp_path / "cache"
    (cache / "images" / "callitrain").mkdir(parents=True)
    _draw_glyph(cache / "images" / "callitrain" / "row_00000.jpg")
    db, conn = _make_db(tmp_path)
    _insert_source(conn, source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain")
    _insert_char(conn, record_id="r0", source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain",
                 char="米", bbox=[0.1, 0.05, 0.9, 0.95])
    _insert_image(conn, source_id="callitrain:row:0", dataset_id="gtang666/CalliTrain",
                  rel="images/callitrain/row_00000.jpg", width=140, height=140)
    conn.commit()
    conn.close()
    out = tmp_path / "summary.json"
    rc = main(["corpus", "stage01", "--db", str(db), "--cache-dir", str(cache), "--workers", "1", "--quiet", "--out", str(out)])
    assert rc == 0
    assert out.exists()
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["coverage"]["stage0_rows"] == 1
    assert data["coverage"]["stage1_rows"] == 1
    capsys.readouterr()
    rc2 = main(["corpus", "stage-summary", "--db", str(db), "--cache-dir", str(cache)])
    assert rc2 == 0
    out_text = capsys.readouterr().out
    assert '"stage0_rows": 1' in out_text

def test_process_pool_mode_works_and_shuts_down(tmp_path: Path):
    """Regression: ProcessPoolExecutor uses shutdown(), not close()/join()."""
    cache = tmp_path / "cache"
    (cache / "images" / "callitrain").mkdir(parents=True)
    db, conn = _make_db(tmp_path)
    for i in range(2):
        sid = f"callitrain:row:{i}"
        _draw_glyph(cache / "images" / "callitrain" / f"row_{i:05d}.jpg")
        _insert_source(conn, source_id=sid, dataset_id="gtang666/CalliTrain")
        _insert_char(conn, record_id=f"r{i}", source_id=sid, dataset_id="gtang666/CalliTrain",
                     char="米", bbox=[0.1, 0.05, 0.9, 0.95], char_index=i)
        _insert_image(conn, source_id=sid, dataset_id="gtang666/CalliTrain",
                      rel=f"images/callitrain/row_{i:05d}.jpg", width=140, height=140)
    conn.commit()
    conn.close()
    summary = run_stage01(db, cache, mode="stage01", workers=2, progress=False)
    assert summary["coverage"]["stage0_rows"] == 2
    assert summary["coverage"]["stage1_rows"] == 2
    assert summary["stage1"]["by_status"].get("ok") == 2
