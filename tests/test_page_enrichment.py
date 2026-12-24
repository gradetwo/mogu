"""Tests for page-image metadata enrichment heuristics."""
from __future__ import annotations

from collections import Counter

from mogu.corpus.page_enrichment import (
    apply_visual_labels,
    dynasty_for_author,
    enrich_row,
    extract_author,
    extract_work_titles,
    script_for_author,
    signature_candidate,
)


def test_extract_author_alias_at_signature_tail() -> None:
    authors = Counter({"于右任": 100, "林散之": 50})
    aliases = {"右任": "于右任", "散耳": "林散之"}
    author, meta = extract_author("江山如有待，天地更无私。鼎常先生，右任。", authors, aliases)
    assert author == "于右任"
    assert meta["source"] == "text_tail_alias"
    assert meta["confidence"] >= 0.75


def test_extract_author_full_name_and_candidate_fallback() -> None:
    authors = Counter({"董寿平": 10})
    author, meta = extract_author("荷风送香气，松月生夜凉。九十老人董寿平。", authors, {})
    assert author == "董寿平"
    assert meta["source"] == "text_full_name"
    author, meta = extract_author("身无媚骨休嫌瘦，家有残书不算穷。二〇〇一年元月，马识途。", authors, {})
    assert author is None
    assert meta["candidate"] == "马识途"


def test_work_title_marks_and_signature_candidate() -> None:
    assert extract_work_titles("张孝祥词《念奴娇•过洞庭》一首，周慧珺书。") == ["念奴娇•过洞庭"]
    assert signature_candidate("吉祥，如意。壬辰，选堂。") == "选堂"
    assert signature_candidate("") is None


def test_dynasty_and_script_priors_require_support() -> None:
    lexicon = {
        "dynasty": {"于右任": Counter({"民国": 90, "清": 10})},
        "script": {"于右任": Counter({"running": 80, "cursive": 20})},
    }
    dynasty, conf, src = dynasty_for_author("于右任", lexicon)
    assert dynasty == "民国" and conf == 0.9 and src == "author_dynasty_lookup"
    script, conf, total = script_for_author("于右任", lexicon)
    assert script == "running" and conf == 0.8 and total == 100
    # Too little evidence should not produce a script label.
    bad = {"dynasty": {}, "script": {"某人": Counter({"kai": 3})}}
    assert script_for_author("某人", bad) == (None, 0.0, 3)


def test_visual_review_fills_only_missing_script() -> None:
    lexicon = {"authors": Counter(), "aliases": {}, "dynasty": {}, "script": {}}
    rows = [
        {"source_id": "a", "ground_truth_text": "", "script": None},
        {"source_id": "b", "ground_truth_text": "", "script": "kai", "script_label": "楷书"},
    ]
    assert apply_visual_labels(rows, {"a": "seal", "b": "running"}) == 1
    a = enrich_row(rows[0], lexicon)
    b = enrich_row(rows[1], lexicon)
    assert (a["script"], a["script_label"], a["script_source"]) == ("seal", "篆书", "visual_review")
    assert a["script_confidence"] == 0.6
    assert (b["script"], b["script_source"]) == ("kai", "existing")
    assert "script" not in a["missing_fields"] and "script" not in b["missing_fields"]


def test_write_enrichment_applies_script_to_main_tables() -> None:
    import sqlite3

    from mogu.corpus.page_enrichment import write_enrichment

    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE corpus_sources (source_id TEXT PRIMARY KEY, calligrapher TEXT, dynasty TEXT,
            work_title TEXT, script TEXT, script_label TEXT);
        CREATE TABLE corpus_characters (record_id TEXT PRIMARY KEY, source_id TEXT, calligrapher TEXT,
            dynasty TEXT, work_title TEXT, script TEXT, script_label TEXT,
            calligrapher_source TEXT, dynasty_source TEXT, script_source TEXT);
        CREATE TABLE corpus_stage2 (record_id TEXT PRIMARY KEY, source_id TEXT, calligrapher TEXT);
        INSERT INTO corpus_sources(source_id) VALUES ('s1');
        INSERT INTO corpus_characters(record_id, source_id) VALUES ('r1', 's1');
        INSERT INTO corpus_stage2(record_id, source_id) VALUES ('r1', 's1');
        """
    )
    row = {
        "source_id": "s1", "dataset_id": "d", "script": "seal", "script_label": "篆书",
        "script_source": "visual_review", "script_confidence": 0.6,
        "author": "某人", "author_source": "signature_candidate", "author_confidence": 0.35,
        "dynasty": "清", "dynasty_source": "text_year_clue", "dynasty_confidence": 0.55,
        "work_title": "作品", "work_title_source": "text_book_title_mark", "work_title_confidence": 0.9,
    }
    out = write_enrichment(conn, [row], apply=True)
    assert out["updated_script_sources"] == 1 and out["updated_script_chars"] == 1
    src = conn.execute("SELECT script, script_label, calligrapher FROM corpus_sources WHERE source_id='s1'").fetchone()
    assert src == ("seal", "篆书", None)
    ch = conn.execute("SELECT script, script_label, script_source, calligrapher FROM corpus_characters WHERE record_id='r1'").fetchone()
    assert ch == ("seal", "篆书", "enrichment_visual_review", None)
