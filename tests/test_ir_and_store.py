"""Tests for mogu.ir schemas, canonicalization, L0 migration, and mogu.store."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mogu.config import MoguConfig
from mogu.ir.canonical import canonical_sha256
from mogu.ir.migrate import migrate_l0_chassis
from mogu.ir.validate import ValidationError, validate_ir
from mogu.store.blobs import BlobStore
from mogu.store.repository import Repository

from .conftest import make_sample_ir, save_ir_to_repo


def test_callig_ir_v2_schema_valid_and_invalid() -> None:
    ir = make_sample_ir()
    validate_ir(ir)

    bad_no_strokes = dict(ir, strokes=[])
    with pytest.raises(ValidationError):
        validate_ir(bad_no_strokes)

    bad_grade = dict(ir, provenance={"master_id": "m", "work_id": "w", "provenance_grade": "unknown_grade"})
    with pytest.raises(ValidationError):
        validate_ir(bad_grade)


def test_canonical_sha256_is_key_order_invariant() -> None:
    a = {"b": 2, "a": {"y": 1, "x": 0}}
    b = {"a": {"x": 0, "y": 1}, "b": 2}
    assert canonical_sha256(a) == canonical_sha256(b)


def test_blob_store_and_repository_roundtrip(tmp_cfg: MoguConfig, tmp_repo: Repository, tmp_blobs: BlobStore) -> None:
    payload = b"mogu-test-blob-bytes"
    sha1, _p1 = tmp_blobs.put_bytes(payload, suffix=".bin")
    sha2, _p2 = tmp_blobs.put_bytes(payload, suffix=".bin")
    assert sha1 == sha2
    assert tmp_blobs.exists(sha1, suffix=".bin")

    ir = make_sample_ir()
    ir_path = save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)
    assert ir_path.exists()
    rows = tmp_repo.query_glyphs(master_id="ouyangxun", accepted=True)
    assert len(rows) == 1
    assert rows[0]["glyph_id"] == ir["glyph_id"]


def test_l0_chassis_migration_fixes_v1_bugs(tmp_path: Path) -> None:
    legacy = tmp_path / "topology_chassis_10k.jsonl"
    legacy_rows = [
        {
            "char": "永",
            "unicode": "U+6C38",
            "ids": "⿱丶水",
            "structure_op": "top_bottom",
            "components": [{"slot": "top", "radical": "丶"}, {"slot": "bottom", "radical": "水"}],
            "calligraphic_variants": [],
            "stroke_count": 5,
            "primary_stroke_index": 2,
            "stroke_roles": ["frame", "primary", "frame", "frame", "frame"],
            "topology_constraints": [],
        }
    ]
    legacy.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in legacy_rows) + "\n", encoding="utf-8")
    out = tmp_path / "chassis_10k.jsonl"
    summary = migrate_l0_chassis(legacy, out)
    assert summary["chars_migrated"] == 1
    migrated = json.loads(out.read_text(encoding="utf-8").splitlines()[0])
    assert migrated["ids_operator"] == "top_bottom"
    assert len(migrated["components"]) == 2
    assert len(migrated["stroke_order_priors"]) == 5
    assert migrated["components"][0]["radical"] == "丶"
