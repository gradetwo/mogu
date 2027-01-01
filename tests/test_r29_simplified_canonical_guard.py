"""Regression tests for simplified-canonical cleanliness and pre-prior guard snapshots."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.config import load_config
from mogu.corpus.bridge import skeleton_row_to_glyph_ir
from mogu.font.builder import build_ttf_font
from mogu.stats.canonical_medians import canonical_skeleton_strokes
from mogu.stats.script_canonical import corpus_canonical_row


def _row_ir(ch: str, shape: str, *, script: str = "running", gid: str = "") -> dict:
    raw = canonical_skeleton_strokes(shape)
    ir, reason = skeleton_row_to_glyph_ir(
        {"char": ch, "source": "observed", "strokes": raw, "builder_version": "r29-test"},
        script=script,
    )
    assert reason is None and ir is not None
    if gid:
        ir["glyph_id"] = gid
    return ir


def test_corpus_canonical_row_skips_traditional_median(tmp_path: Path) -> None:
    layer1 = tmp_path / "layer1_categories" / "running"
    layer1.mkdir(parents=True)
    rows = [
        {
            "char": "华",
            "script": "running",
            "source": "observed",
            "confidence": 0.9,
            "strokes": canonical_skeleton_strokes("華"),
            "evidence": {},
        },
        {
            "char": "军",
            "script": "running",
            "source": "observed",
            "confidence": 0.9,
            "strokes": canonical_skeleton_strokes("军"),
            "evidence": {},
        },
    ]
    (layer1 / "skeleton.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )
    assert corpus_canonical_row("华", "running", tmp_path / "layer1_categories") is None
    clean = corpus_canonical_row("军", "running", tmp_path / "layer1_categories")
    assert clean is not None and clean["char"] == "军"


def test_guard_classifies_raw_shape_before_prior_mutation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("MOGU_SCRIPT_FONTS_DIR", str(tmp_path / "missing_fonts"))
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    # Observed Traditional 愛 and an L1 fallback row that is also Traditional 愛
    # under Simplified 爱.  The fallback's shape guard must be evaluated before
    # brush priors rewrite endpoints (which previously made it look Simplified).
    primary = _row_ir("爱", "愛", script="running")
    polluting_l1 = _row_ir("爱", "愛", script="running", gid="category_running/skeleton/爱/polluted")
    res = build_ttf_font(
        cfg,
        master_id="r29_running",
        glyph_irs=[primary],
        charset="爱",
        script="running",
        build_id="r29_prior_snapshot",
        fallback_glyph_irs={"爱": polluting_l1},
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest["candidate_guard_stats"]
    assert stats["trad_downgraded"] >= 2, stats
    fb = {g["char"]: g for g in manifest["fallback_glyphs"]}
    assert fb["爱"]["fallback_source"] == "canonical_medians", fb


def test_direct_observed_prefers_clean_shape_over_high_confidence_plate(tmp_path: Path) -> None:
    import sqlite3

    from mogu.stats.canonical_medians import canonical_skeleton_strokes
    from mogu.stats.script_canonical import direct_observed_canonical_row

    corpus = tmp_path / "os_v2"
    ir_dir = corpus / "glyphs"
    ir_dir.mkdir(parents=True)

    def _write_ir(name: str, strokes: list[dict]) -> str:
        p = ir_dir / f"{name}.json"
        p.write_text(
            json.dumps({"char": "国", "strokes": strokes}, ensure_ascii=False), encoding="utf-8"
        )
        return str(p)

    clean = canonical_skeleton_strokes("国")
    # Drop one outer-box stroke: still a Simplified-like plate and within the
    # script distance gate, but a visibly broken scaffold.
    broken = [st for st in clean if st.get("slot") != 0]
    if len(broken) == len(clean):
        broken = clean[:-1]
    clean_path = _write_ir("clean", clean)
    broken_path = _write_ir("broken", broken)
    db = corpus / "index.sqlite"
    con = sqlite3.connect(str(db))
    con.execute(
        "CREATE TABLE glyphs (char TEXT, script TEXT, accepted INT, glyph_id TEXT, "
        "master_id TEXT, provenance_grade TEXT, ir_path TEXT, confidence REAL)"
    )
    con.executemany(
        "INSERT INTO glyphs VALUES (?,?,?,?,?,?,?,?)",
        [
            ("国", "running", 1, "broken", "m_bad", "authentic", broken_path, 0.99),
            ("国", "running", 1, "clean", "m_good", "authentic", clean_path, 0.80),
        ],
    )
    con.commit()
    con.close()
    row = direct_observed_canonical_row("国", "running", db, corpus)
    assert row is not None
    sc_ev = (row.get("evidence") or {}).get("script_canonical") or {}
    assert sc_ev.get("glyph_id") == "clean", sc_ev


def test_guard_rejects_missing_top_radical_edge_recession() -> None:
    from mogu.font.builder import evaluate_font_candidate_guard

    # 字 built from 子 drops the 宀 radical: height stays above the whole-axis
    # floor but the top edge recedes >22% while the span contracts <82%.
    raw = canonical_skeleton_strokes("子")
    assert (
        evaluate_font_candidate_guard({"char": "字", "strokes": raw}, char="字", script="kai")
        == "canonical_structural_downgraded"
    )
    assert (
        evaluate_font_candidate_guard(
            {"char": "字", "strokes": canonical_skeleton_strokes("字")}, char="字", script="kai"
        )
        is None
    )
