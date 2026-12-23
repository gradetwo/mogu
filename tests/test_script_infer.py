from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mogu.corpus.script_infer import infer_and_apply_scripts, infer_script_candidates
from mogu.corpus.stage3 import _build_unseen_template, _unseen_char_record, SCRIPT_STROKE_RULES, CANONICAL_SCRIPT_5


def _make_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE corpus_characters ("
        "record_id TEXT PRIMARY KEY, calligrapher TEXT, script TEXT, script_source TEXT)"
    )
    conn.execute(
        "CREATE TABLE corpus_stage1 (record_id TEXT PRIMARY KEY, calligrapher TEXT, script TEXT)"
    )
    rows = [
        ("1", "甲", "running", "dataset"),
        ("2", "甲", "running", "dataset"),
        ("3", "甲", "running", "dataset"),
        ("4", "甲", None, None),
        ("5", "甲", None, None),
        # ambiguous master: must remain unlabeled
        ("6", "乙", "kai", "dataset"),
        ("7", "乙", "kai", "dataset"),
        ("8", "乙", "cursive", "dataset"),
        ("9", "乙", None, None),
        # too little support: must remain unlabeled
        ("10", "丙", "seal", "dataset"),
        ("11", "丙", None, None),
        # no calligrapher: must remain unlabeled
        ("12", None, None, None),
    ]
    conn.executemany("INSERT INTO corpus_characters VALUES (?,?,?,?)", rows)
    conn.executemany(
        "INSERT INTO corpus_stage1 VALUES (?,?,?)",
        [(rid, who, scr) for rid, who, scr, _src in rows if rid in ("4", "5", "9", "11", "12")],
    )
    conn.commit()
    return conn


def test_infer_script_candidates_requires_support_and_purity() -> None:
    conn = _make_conn()
    cands = infer_script_candidates(conn, min_support=3, purity=0.8)
    assert [(c["calligrapher"], c["script"], c["support"], c["total"]) for c in cands] == [
        ("甲", "running", 3, 3)
    ]


def test_infer_and_apply_scripts_dry_run_and_write() -> None:
    conn = _make_conn()
    dry = infer_and_apply_scripts(conn, min_support=3, purity=0.8, write=False)
    assert dry["rows_inferred"] == 2
    assert dry["unlabeled_remaining"] == 5
    assert conn.execute("SELECT script FROM corpus_characters WHERE record_id='4'").fetchone()[0] is None

    done = infer_and_apply_scripts(conn, min_support=3, purity=0.8, write=True)
    assert done["rows_inferred"] == 2
    assert done["unlabeled_remaining"] == 3
    assert dry["stage1_rows_to_backfill"] == 2 and dry["stage2_requires_rerun"] is True
    assert done["stage1_rows_backfilled"] == 2
    assert conn.execute("SELECT script FROM corpus_stage1 WHERE record_id='4'").fetchone()[0] == "running"
    assert conn.execute("SELECT script FROM corpus_stage1 WHERE record_id='9'").fetchone()[0] is None
    script, source = conn.execute(
        "SELECT script, script_source FROM corpus_characters WHERE record_id='4'"
    ).fetchone()
    assert script == "running" and source.startswith("inferred_calligrapher_majority(3/3)")
    # Ambiguous master, low-support master and anonymous rows are untouched.
    assert conn.execute("SELECT script FROM corpus_characters WHERE record_id='9'").fetchone()[0] is None
    assert conn.execute("SELECT script FROM corpus_characters WHERE record_id='11'").fetchone()[0] is None
    assert conn.execute("SELECT script FROM corpus_characters WHERE record_id='12'").fetchone()[0] is None


def test_unseen_template_matches_uncached_record() -> None:
    cat = "running"
    rule = SCRIPT_STROKE_RULES[cat]
    prior = {
        "aspect_mean": 0.8, "aspect_var": 0.1, "kangjian_mean": -4.0, "kangjian_var": 2.0,
        "zhonggong_mean": 0.45, "zhonggong_var": 0.01,
    }
    stroke_keys = (
        "thick_thin", "ink_density", "arch", "ligature", "wobble", "stroke_radius", "stroke_len"
    )
    for k in stroke_keys:
        prior[f"{k}_mean"] = 0.5
        prior[f"{k}_var"] = 0.02
    chassis = {
        "char": "不", "in_gb2312": True, "ids": "⿱一丿丨丶", "ids_operator": "⿻",
        "components": ["一", "丿", "丨", "丶"], "stroke_count": 4,
        "stroke_order_priors": [{"class": "heng"}],
    }
    now = "2026-12-23T00:00:00Z"
    tpl = _build_unseen_template(cat, prior, 0.7, rule, None, now)
    cached = _unseen_char_record(cat, chassis, prior, 0.7, rule, now, template=tpl)
    fresh = _unseen_char_record(cat, chassis, prior, 0.7, rule, now)
    assert cached == fresh
    assert "_sc_json_by_count" in tpl and "不" in tpl["_sc_json_by_count"]
    assert json.loads(tpl["_sc_json_by_count"]["不"]) == fresh["stroke_count_prior"]


def test_canonical_scripts_have_stroke_rules() -> None:
    assert set(CANONICAL_SCRIPT_5) <= set(SCRIPT_STROKE_RULES)


def test_compose_script_inference_from_style_pack_and_id(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from mogu.cli import _infer_master_script

    (tmp_path / "m_1").mkdir()
    (tmp_path / "m_1" / "style_pack.json").write_text(json.dumps({"scripts": ["running"]}), encoding="utf-8")
    cfg = SimpleNamespace(paths=SimpleNamespace(layer2_dir=tmp_path))
    assert _infer_master_script(cfg, "m_1") == "running"
    cfg2 = SimpleNamespace(paths=SimpleNamespace(layer2_dir=tmp_path / "empty"))
    assert _infer_master_script(cfg2, "m_abc_cursive") == "cursive"
    assert _infer_master_script(cfg2, "m_unknown_id") == "kai"


def test_yanshi_font_qa_fit_bin_none_falls_back_to_path(tmp_path: Path, monkeypatch) -> None:
    from mogu.font import yanshi_qa

    ttf = tmp_path / "dummy.ttf"
    ttf.write_bytes(b"")
    captured: dict[str, object] = {}

    def fake_fit(img, ch, script, rdir, **kwargs):
        captured.update(kwargs)
        return {"glyphs": [{"quality": {"metrics": {}, "confidence": 0.9}}]}

    monkeypatch.setattr(yanshi_qa, "render_ttf_glyph_image", lambda *a, **k: None)
    monkeypatch.setattr(yanshi_qa, "run_fit_single", fake_fit)
    report = yanshi_qa.run_yanshi_font_qa(ttf, out_dir=tmp_path / "qa", chars=["不"], limit=1, fit_bin=None, progress=False)
    assert captured["fit_bin"] == "yanshi-fit"
    assert report["scored_count"] == 1


def test_yanshi_font_qa_empty_font_does_not_fabricate_sample(tmp_path: Path, monkeypatch) -> None:
    from mogu.font import yanshi_qa

    ttf = tmp_path / "empty.ttf"
    ttf.write_bytes(b"")
    monkeypatch.setattr(yanshi_qa, "_select_chars", lambda *a, **k: [])
    report = yanshi_qa.run_yanshi_font_qa(ttf, out_dir=tmp_path / "qa_empty", limit=4, fit_bin=None, progress=False)
    assert report["sampled_count"] == 0 and report["scored_count"] == 0
    assert report["passed"] is False
    assert report["failure_reason"] == "no_mapped_glyphs_in_ttf"
