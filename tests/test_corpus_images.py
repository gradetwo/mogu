"""Offline tests for corpus image cache fetching (HCSU zip matching / AES)."""
from __future__ import annotations

import io
import sqlite3
import zipfile
from pathlib import Path

import pytest

pytest.importorskip("PIL")
from PIL import Image

from mogu.corpus.images import fetch_corpus_images
from mogu.store.db import init_db


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (255, 255, 255)).save(buf, format="PNG")
    return buf.getvalue()


def _insert_hcsu_source(conn: sqlite3.Connection, prefix: str) -> None:
    conn.execute(
        """INSERT INTO corpus_sources(source_id, dataset_id, source_kind, calligrapher, script, script_label,
           image_filename, source_path, metadata_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
        (
            "hcsu:bei:00000",
            "Tongji209/HCSU",
            "isolated_character_dataset",
            "文徵明",
            "kai",
            "楷书",
            "勋.png",
            "bei.zip::文征明-楷书/勋.png",
            '{"subset":"bei","quality":"clear"}',
            "2026-01-01T00:00:00+00:00",
        ),
    )


def _make_db(tmp_path: Path) -> Path:
    db = tmp_path / "index.sqlite"
    conn = init_db(db)
    _insert_hcsu_source(conn, "hcsu:bei:00000")
    conn.commit()
    conn.close()
    return db


def test_hcsu_zip_matches_short_style_and_variant_author(tmp_path: Path):
    db = _make_db(tmp_path)
    cache = tmp_path / "cache"
    zdir = cache / "zips"
    zdir.mkdir(parents=True)
    with zipfile.ZipFile(zdir / "bei.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("文征明-楷/勋.png", _png_bytes())
    summary = fetch_corpus_images(db, cache, datasets=["hcsu"])
    assert summary["failed"] == 0
    assert summary["downloaded"] == 1
    con = sqlite3.connect(db)
    rel, status = con.execute("SELECT local_relpath, status FROM corpus_images WHERE source_id='hcsu:bei:00000'").fetchone()
    con.close()
    assert status == "ok"
    assert (cache / rel).is_file()


def test_hcsu_aes_zip_uses_public_password(tmp_path: Path):
    pyzipper = pytest.importorskip("pyzipper")
    from mogu.corpus.images import HCSU_ZIP_PASSWORD

    db = _make_db(tmp_path)
    cache = tmp_path / "cache"
    zdir = cache / "zips"
    zdir.mkdir(parents=True)
    zpath = zdir / "bei.zip"
    with pyzipper.AESZipFile(zpath, "w", compression=zipfile.ZIP_DEFLATED, encryption=pyzipper.WZ_AES) as zf:
        zf.setpassword(HCSU_ZIP_PASSWORD.encode("utf-8"))
        zf.writestr("文征明-楷/勋.png", _png_bytes())
    summary = fetch_corpus_images(db, cache, datasets=["hcsu"])
    assert summary["failed"] == 0
    assert summary["downloaded"] == 1
