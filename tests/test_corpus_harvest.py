import gzip
import json
from pathlib import Path

from mogu.cli import main
from mogu.corpus.harvest import build_callitrain_records, build_hcsu_records
from mogu.corpus.records import (
    align_labels_to_lines,
    build_source_and_char_records,
    detect_signature_author,
    is_single_cjk,
    parse_choice_answer,
    summarize_records,
)
from mogu.corpus.store import CorpusStore


def _page(row=7, fn="10.jpg", image_path="23451.jpg", ref="天地玄黄 宇宙洪荒", shapes=None):
    return {
        "row": row,
        "fn": fn,
        "imagePath": image_path,
        "ref": ref,
        "raw": ["天地玄黄", "宇宙洪荒"],
        "shapes": shapes
        if shapes is not None
        else [
            {"label": "天", "points": [[0.1, 0.1], [0.2, 0.2]], "col": 0, "turn": 0},
            {"label": "地", "points": [[0.1, 0.25], [0.2, 0.35]], "col": 0, "turn": 1},
            {"label": "玄", "points": [[0.1, 0.4], [0.2, 0.5]], "col": 0, "turn": 2},
            {"label": "黄", "points": [[0.1, 0.55], [0.2, 0.65]], "col": 0, "turn": 3},
            {"label": "宇", "points": [[0.5, 0.1], [0.6, 0.2]], "col": 1, "turn": 0},
            {"label": "宙", "points": [[0.5, 0.25], [0.6, 0.35]], "col": 1, "turn": 1},
            {"label": "洪", "points": [[0.5, 0.4], [0.6, 0.5]], "col": 1, "turn": 2},
            {"label": "荒", "points": [[0.5, 0.55], [0.6, 0.65]], "col": 1, "turn": 3},
            {"label": "。", "points": [[0.8, 0.8], [0.9, 0.9]], "col": 2, "turn": 0},
        ],
        "w": 1000,
        "h": 2000,
    }


def test_cjk_and_choice_parsing():
    assert is_single_cjk("永")
    assert is_single_cjk("𣃁")  # CJK Extension B supplementary plane
    assert not is_single_cjk("□")
    assert not is_single_cjk("A")
    assert not is_single_cjk("永字")
    q = "<image>\n这篇书法作品的作者是:\nA: 溥侗\nB: 于右任\nC: 张廷玉."
    assert parse_choice_answer(q, "B") == "于右任"
    assert parse_choice_answer(q, "于右任") == "于右任"
    assert detect_signature_author("落款于右任", ["于右任", "启功"])[0] == "于右任"


def test_callitrain_full_mode_collects_every_page_without_limit():
    pages = [
        _page(row=1, fn="a.jpg", shapes=[{"label": "𣃁", "points": [[0.1, 0.1], [0.2, 0.2]]}]),
        _page(row=2, fn="b.jpg", shapes=[{"label": "地", "points": [[0.1, 0.1], [0.2, 0.2]]}]),
        _page(row=3, fn="c.jpg", shapes=[{"label": "□", "points": [[0.1, 0.1], [0.2, 0.2]]}]),
    ]
    recs, stats = build_callitrain_records(pages, {}, {}, limit=None, seed=1)
    chars = [r for r in recs if r["record_type"] == "character"]
    assert len(chars) == 2
    assert {c["char"] for c in chars} == {"𣃁", "地"}
    assert chars[0]["codepoint"].startswith("U+")
    assert stats["valid_shapes_available"] == 2
    assert stats["pages_used"] == 2  # page with only placeholder □ contributes no char record


def test_align_labels_to_lines():
    labels = list("天地玄黄宇宙洪荒")
    idx, texts = align_labels_to_lines(labels, ["天地玄黄", "宇宙洪荒"])
    assert idx == [0, 0, 0, 0, 1, 1, 1, 1]
    assert texts[0] == "天地玄黄" and texts[-1] == "宇宙洪荒"


def test_page_records_include_ground_truth_bbox_and_provenance():
    page = _page()
    src, chars = build_source_and_char_records(
        dataset_id="gtang666/CalliTrain",
        dataset_url="https://huggingface.co/datasets/gtang666/CalliTrain",
        source_id="callitrain:row:7",
        source_kind="page_level_dataset",
        license_name="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        commercial_use_allowed=True,
        image_url="https://example.org/viewer",
        source_file_url="https://example.org/train.parquet",
        source_path="hf://datasets/x/train.parquet#row=7&column=image",
        image_filename="10.jpg",
        image_width=1000,
        image_height=2000,
        work_title=None,
        calligrapher="王羲之",
        dynasty="晋",
        script="running",
        script_label="行书",
        ground_truth_text=page["ref"],
        raw_lines=page["raw"],
        shapes=page["shapes"],
        source_row_index=7,
    )
    assert len(chars) == 8  # punctuation filtered
    assert src["char_count_actual"] == 8
    assert chars[0]["char"] == "天"
    assert chars[0]["ground_truth_text"] == "天地玄黄 宇宙洪荒"
    assert chars[0]["line_text"] == "天地玄黄"
    assert chars[0]["bbox_norm"] == [0.1, 0.1, 0.2, 0.2]
    assert chars[0]["bbox_px"] == [100.0, 200.0, 200.0, 400.0]
    assert chars[0]["image_filename"] == "10.jpg"
    assert "train.parquet#row=7" in chars[0]["source_path"]


def test_hcsu_builder_preserves_explicit_author_dynasty_script():
    annotations = {
        "bei": [
            {
                "calligrapher": "欧阳询",
                "dynasty": "唐代",
                "script_type": "楷书",
                "filename": "九.png",
                "char": "九",
                "quality": "clear",
                "description": "test",
            }
        ],
        "tie": [],
    }
    records, meta = build_hcsu_records(annotations)
    chars = [r for r in records if r["record_type"] == "character"]
    assert len(chars) == 1
    c = chars[0]
    assert c["char"] == "九"
    assert c["calligrapher"] == "欧阳询"
    assert c["dynasty"] == "唐"
    assert c["script"] == "kai"
    assert c["commercial_use_allowed"] is False
    assert "bei.zip::欧阳询-楷书/九.png" == c["source_path"]
    assert meta["per_subset"] == {"bei": 1}


def test_callitrain_builder_prioritizes_metadata_and_signature():
    pages = [
        _page(row=1, fn="a.jpg", ref="某某落款于右任", shapes=[
            {"label": "天", "points": [[0.1, 0.1], [0.2, 0.2]]},
            {"label": "地", "points": [[0.1, 0.3], [0.2, 0.4]]},
        ]),
        _page(row=2, fn="b.jpg", ref="天地", shapes=[
            {"label": "玄", "points": [[0.1, 0.1], [0.2, 0.2]]},
            {"label": "黄", "points": [[0.1, 0.3], [0.2, 0.4]]},
        ]),
    ]
    bench = {"b.jpg": {"author": "王羲之", "style": "行书", "layout": "手卷"}}
    recs, stats = build_callitrain_records(pages, bench, {"王羲之": "晋"}, limit=3, seed=1)
    chars = [r for r in recs if r["record_type"] == "character"]
    assert len(chars) == 3
    assert stats["pages_used"] == 2  # page b first (2 chars), then 1 char from page a
    assert chars[0]["calligrapher"] == "王羲之"
    assert chars[0]["dynasty"] == "晋"
    assert chars[0]["script"] == "running"
    assert chars[0]["calligrapher_source"] == "callibench_annotation"
    assert chars[-1]["calligrapher"] == "于右任"
    assert chars[-1]["calligrapher_source"] == "signature_text_heuristic"
    summary = summarize_records(recs)
    assert summary["character_records"] == 3
    assert summary["source_records"] == 2
    assert summary["dynasty_coverage"] == 1.0


def test_corpus_store_ingest_idempotent_and_no_images(tmp_path):
    pages = [_page()]
    recs, _ = build_callitrain_records(pages, {}, {}, limit=100, seed=1)
    jsonl = tmp_path / "sample.jsonl.gz"
    with gzip.open(jsonl, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    store = CorpusStore(tmp_path / "index.sqlite")
    try:
        res1 = store.import_jsonl(jsonl)
        res2 = store.import_jsonl(jsonl)
        assert res1["characters_ingested"] == 8
        assert res2["characters_ingested"] == 8
        cov = store.coverage()
        assert cov["characters"] == 8
        assert cov["sources"] == 1
        assert cov["with_bbox"] == 8
        assert cov["with_ground_truth_text"] == 8
        assert cov["unique_chars"] == 8
        rows = store.query(char="天")
        assert len(rows) == 1
        assert rows[0]["bbox_norm"] == [0.1, 0.1, 0.2, 0.2]
        assert rows[0]["ground_truth_text"] == "天地玄黄 宇宙洪荒"
        # No image blob table / bytes are created by corpus ingestion.
        tables = {r[0] for r in store.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "corpus_characters" in tables and "corpus_sources" in tables
        assert "corpus_images" not in tables
    finally:
        store.close()


def test_corpus_store_replace_removes_stale_records(tmp_path):
    pages1 = [_page(row=1, fn="a.jpg", ref="天地", shapes=[
        {"label": "天", "points": [[0.1, 0.1], [0.2, 0.2]]},
    ])]
    pages2 = [_page(row=2, fn="b.jpg", ref="玄黄", shapes=[
        {"label": "玄", "points": [[0.1, 0.1], [0.2, 0.2]]},
    ])]
    f1 = tmp_path / "one.jsonl"
    f2 = tmp_path / "two.jsonl"
    for path, pages in ((f1, pages1), (f2, pages2)):
        recs, _ = build_callitrain_records(pages, {}, {}, limit=10, seed=1)
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8")
    store = CorpusStore(tmp_path / "index.sqlite")
    try:
        store.import_jsonl(f1)
        assert store.coverage()["characters"] == 1
        store.import_jsonl(f2, replace=True)
        cov = store.coverage()
        assert cov["characters"] == 1
        assert cov["sources"] == 1
        assert store.query(char="天") == []
        assert len(store.query(char="玄")) == 1
    finally:
        store.close()


def test_cli_corpus_import_and_stats(tmp_path, capsys):
    pages = [_page()]
    recs, _ = build_callitrain_records(pages, {}, {}, limit=100, seed=1)
    jsonl = tmp_path / "sample.jsonl.gz"
    with gzip.open(jsonl, "wt", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    db = tmp_path / "cli.sqlite"
    assert main(["corpus", "import", "--path", str(jsonl), "--db", str(db)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["coverage"]["characters"] == 8
    assert main(["corpus", "stats", "--db", str(db)]) == 0
    cov = json.loads(capsys.readouterr().out)
    assert cov["characters"] == 8
    assert main(["corpus", "query", "--db", str(db), "--char", "地", "--limit", "5"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 1 and rows[0]["char"] == "地"
