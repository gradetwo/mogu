"""Per-script canonical fallback hierarchy tests (corpus -> external -> legacy)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from mogu.stats.script_canonical import (
    corpus_canonical_row,
    direct_observed_canonical_row,
    external_font_canonical_row,
)


def _stroke(x0: float = 120.0) -> dict:
    return {
        "index": 1,
        "kind": "heng",
        "slot": 0,
        "centerline_mean_em": [[x0, 300.0], [x0 + 400.0, 310.0]],
        "width_mean_em": 64.0,
    }


def test_corpus_canonical_skips_mmah_contaminated_rows(tmp_path: Path) -> None:
    d = tmp_path / "running"
    d.mkdir()
    clean = {
        "char": "国", "script": "running", "source": "observed",
        "confidence": 0.93, "n_observed_glyphs": 20, "n_observed_masters": 3,
        "strokes": [_stroke()], "evidence": {"n_glyphs": 20},
    }
    contaminated = {
        "char": "军", "script": "running", "source": "observed",
        "confidence": 0.95, "n_observed_glyphs": 10, "strokes": [_stroke()],
        "evidence": {"canonical_medians": {"reason": "assembled_canonical"}},
    }
    (d / "skeleton.jsonl").write_text(
        json.dumps(contaminated, ensure_ascii=False) + "\n" + json.dumps(clean, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    got = corpus_canonical_row("国", "running", tmp_path)
    assert got is not None and got["source"] == "observed"
    assert corpus_canonical_row("军", "running", tmp_path) is None


def test_direct_observed_canonical_recovers_corpus_glyph(tmp_path: Path) -> None:
    os_v2 = tmp_path / "os_v2"
    ir_dir = os_v2 / "glyphs" / "corpus" / "seal"
    ir_dir.mkdir(parents=True)
    ir = {
        "char": "飞", "script": "seal",
        "strokes": [
            {
                "kind": "heng", "slot": 0,
                "centerline_em": [[100.0, 200.0], [500.0, 220.0]],
                "widths_em": [50.0, 54.0],
            },
            {
                "kind": "shu", "slot": 0,
                "centerline_em": [[300.0, 200.0], [300.0, 600.0]],
                "widths_em": [52.0, 56.0],
            },
        ],
        "metrics": {"layout": {"zhonggong_ratio": 0.35}},
    }
    ir_path = ir_dir / "g.json"
    ir_path.write_text(json.dumps(ir), encoding="utf-8")
    db = tmp_path / "index.sqlite"
    con = sqlite3.connect(db)
    con.execute(
        "CREATE TABLE glyphs (glyph_id TEXT, master_id TEXT, char TEXT, script TEXT, "
        "provenance_grade TEXT, ir_path TEXT, confidence REAL, accepted INTEGER)"
    )
    con.execute(
        "INSERT INTO glyphs VALUES (?,?,?,?,?,?,?,?)",
        ("g1", "m1", "飞", "seal", "authentic", str(ir_path), 0.91, 1),
    )
    con.commit()
    con.close()
    row = direct_observed_canonical_row("飞", "seal", db, os_v2)
    assert row is not None
    assert row["source"] == "observed_direct"
    assert row["evidence"]["script_canonical"]["origin"] == "corpus_observed_direct"
    assert len(row["strokes"]) == 2
    assert row["strokes"][0]["width_mean_em"] == 52.0


def test_external_font_fallback_is_empty_when_no_font_dir(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing"))
    assert external_font_canonical_row("国", "running", tmp_path / "os_v2") is None
