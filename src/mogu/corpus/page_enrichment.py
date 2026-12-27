"""Page-image metadata enrichment (one row per source page).

This module fills page-level gaps left by upstream corpus exports (CalliTrain /
CalliBench Full_page_ocr): author, dynasty, work title and script when there is
textual or corpus-internal evidence.  Every filled value carries provenance and
confidence; inferred values are never mixed silently with explicit labels.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

SCRIPT_LABELS = {
    "kai": "楷书",
    "running": "行书",
    "cursive": "草书",
    "clerical": "隶书",
    "seal": "篆书",
}
# Subjective assistant visual review is weaker than explicit labels/priors.
VISUAL_REVIEW_CONFIDENCE = 0.6

# Common calligrapher art names / courtesy names that occur in inscriptions.
# Only used for signature-tail or explicit "<name>书/题" matches.
MANUAL_AUTHOR_ALIASES: dict[str, str] = {
    "右任": "于右任", "大千": "张大千", "张爰": "张大千", "大千居士": "张大千",
    "散耳": "林散之", "选堂": "饶宗颐", "漱冥": "梁漱溟", "征明": "文徵明",
    "昌硕": "吴昌硕", "朴初": "赵朴初", "中石": "欧阳中石", "可染": "李可染",
    "悲鸿": "徐悲鸿", "白石": "齐白石", "抱石": "傅抱石", "宾虹": "黄宾虹",
    "天寿": "潘天寿", "俨少": "陆俨少", "抑非": "陆抑非", "慧珺": "周慧珺",
    "孟海": "沙孟海", "绍基": "何绍基", "之谦": "赵之谦", "石如": "邓石如",
    "秉绶": "伊秉绶", "南田": "恽寿平", "板桥": "郑燮", "山月": "关山月",
    "冠中": "吴冠中", "苦禅": "李苦禅", "炳森": "刘炳森", "冬龄": "王冬龄",
    "恭达": "言恭达", "宝麟": "曹宝麟", "人德": "华人德", "文俊": "丛文俊",
    "利明": "徐利明", "伯翔": "孙伯翔", "中南": "卢中南", "英章": "田英章",
    "廷龙": "顾廷龙", "永正": "陈永正", "星云": "星云", "张海": "张海",
}

_PUNCT_RE = re.compile(r"[，。；、,.;:：!?！？\s\n]+")
_CJK_RE = re.compile(r"^[\u3400-\u4dbf\u4e00-\u9fff]{1,8}$")
_TITLE_RE = re.compile(r"《([^》]{2,40})》")
_HONORIFIC_RE = re.compile(
    r"^(?:时年|年|岁|八十|九十|七十|六十|五十|四十|三十|二十|九|八|七|六|五|四|三|二|一|"
    r"老人|先生|女士|同志|仁兄|雅正|教正|法正|正之|雅属|属|属书|嘱书|属正|正|书|题|并书|敬书|谨书|写|画)+"
)
_TRAIL_HONORIFIC_RE = re.compile(
    r"(?:书|题|题识|并书|敬书|谨书|写|作|画|雅正|教正|法正|正之|雅属|属书|敬上|顿首)$"
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sqlite_db_path(conn: sqlite3.Connection) -> str:
    try:
        for _seq, name, fname in conn.execute("PRAGMA database_list").fetchall():
            if str(name) == "main" and fname:
                return str(fname)
    except Exception:
        pass
    return ""


def _resolve_enrich_lake(
    conn: sqlite3.Connection,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> Path | None:
    """Return the native lake dir when page enrichment should read/write Stage 2 there."""
    if str(stage_store or "auto").lower() == "sqlite":
        return None
    dbp = _sqlite_db_path(conn)
    if not dbp:
        if str(stage_store or "auto").lower() in ("parquet", "lake"):
            raise RuntimeError("native page enrichment needs a file-backed SQLite connection for the control tables")
        return None
    from mogu.store import lakehouse as _lh
    lake = _lh.resolve_stage_lake_dir(dbp, lake_dir, stage_store=stage_store)
    if lake is None:
        return None
    lake = Path(lake).resolve()
    if _lh.table_exists_native(lake, "corpus_stage2"):
        return lake
    if str(stage_store or "auto").lower() in ("parquet", "lake"):
        raise FileNotFoundError(f"native corpus_stage2 is missing under {lake}")
    return None


def _query_dicts(
    conn: sqlite3.Connection,
    lake: Path | None,
    sql: str,
    params: Iterable[Any] = (),
) -> list[dict[str, Any]]:
    params = list(params)
    if lake is not None:
        from mogu.store import lakehouse as _lh
        dbp = _sqlite_db_path(conn)
        cols, tuples = _lh.query_lake_tuples(dbp, lake, sql, params, include_sqlite=True)
        return [dict(zip(cols, r)) for r in tuples]
    cur = conn.execute(sql, params)
    cols = [str(d[0]) for d in (cur.description or [])]
    return [dict(zip(cols, r)) for r in cur.fetchall()]


def _backfill_native_stage2(
    lake: Path,
    db_path: str,
    author_by_source: dict[str, str],
) -> int:
    """Upsert calligrapher backfills into the Parquet-native Stage 2 table."""
    if not author_by_source:
        return 0
    from mogu.store import lakehouse as _lh

    src_ids = sorted(author_by_source)
    writer = _lh.ParquetStageWriter(
        lake, db_path, "corpus_stage2", mode="upsert", primary_key=("record_id",),
    )
    updated = 0
    qcon = _lh.open_query_connection(None, lake, include_sqlite=False)
    try:
        for i in range(0, len(src_ids), 200):
            chunk_ids = src_ids[i:i + 200]
            placeholders = ",".join("?" for _ in chunk_ids)
            cur = qcon.execute(
                f"SELECT * FROM corpus_stage2 WHERE source_id IN ({placeholders}) "
                "AND (calligrapher IS NULL OR TRIM(calligrapher) = '')",
                chunk_ids,
            )
            cols = [str(d[0]) for d in (cur.description or [])]
            while True:
                batch = cur.fetchmany(2000)
                if not batch:
                    break
                out_rows: list[dict[str, Any]] = []
                for raw in batch:
                    r = dict(zip(cols, raw))
                    author = author_by_source.get(str(r.get("source_id") or ""))
                    if not author:
                        continue
                    r["calligrapher"] = author
                    out_rows.append(r)
                if out_rows:
                    updated += writer.append(out_rows)
    finally:
        qcon.close()
    if updated:
        # Append-only parts are immediately visible through DuckDB views.  Only
        # compact once enough parts accumulate, to avoid rewriting the large
        # Stage 2 base after every small enrichment batch.
        try:
            _lh.maybe_compact_table(lake, "corpus_stage2", min_parts=8)
        except Exception:
            pass
        _lh.refresh_lake_duckdb(lake, db_path=None)
        _lh.update_lake_manifest(lake, db_path=db_path, native_tables=_lh.native_table_names(lake))
    return updated


def build_lexicon(
    conn: sqlite3.Connection,
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    """Build author/dynasty/script statistics from existing corpus rows.

    When the database uses the Parquet-native lake, Stage 2 is read through
    DuckDB (joined with the SQLite control tables) instead of an empty SQLite
    placeholder table.
    """
    lake = _resolve_enrich_lake(conn, lake_dir, stage_store)
    author_counts: Counter[str] = Counter()
    dynasty_counts: dict[str, Counter[str]] = defaultdict(Counter)
    script_counts: dict[str, Counter[str]] = defaultdict(Counter)

    has_enrichment = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_source_enrichment'"
    ).fetchone() is not None
    if has_enrichment:
        # Use the pre-enrichment author snapshot so that repeated runs never
        # feed newly inferred names back into the lexicon (prevents drift and
        # false full-name matches such as poem words containing an artist name).
        author_expr = "CASE WHEN e.source_id IS NOT NULL THEN e.original_calligrapher ELSE c.calligrapher END"
        join = "LEFT JOIN corpus_source_enrichment e ON e.source_id = c.source_id"
    else:
        author_expr = "c.calligrapher"
        join = ""
    rows = _query_dicts(
        conn, lake,
        f"""SELECT {author_expr} AS author, c.dynasty, s2.effective_script, COUNT(*) AS n
           FROM corpus_characters c JOIN corpus_stage2 s2 ON s2.record_id = c.record_id
           {join}
           WHERE {author_expr} IS NOT NULL AND TRIM({author_expr}) <> ''
           GROUP BY 1, 2, 3""",
    )
    for r in rows:
        author, dynasty, script, n = r["author"], r["dynasty"], r["effective_script"], r["n"]
        author = str(author).strip()
        author_counts[author] += int(n)
        if dynasty:
            dynasty_counts[author][str(dynasty).strip()] += int(n)
        if script in SCRIPT_LABELS:
            script_counts[author][str(script)] += int(n)

    if has_enrichment:
        source_rows = _query_dicts(
            conn, lake,
            """SELECT CASE WHEN e.source_id IS NOT NULL THEN e.original_calligrapher ELSE s.calligrapher END AS author,
                      CASE WHEN e.source_id IS NOT NULL THEN e.original_dynasty ELSE s.dynasty END AS dynasty
               FROM corpus_sources s LEFT JOIN corpus_source_enrichment e ON e.source_id = s.source_id""",
        )
    else:
        source_rows = _query_dicts(conn, lake, "SELECT calligrapher AS author, dynasty FROM corpus_sources")
    for r in source_rows:
        author, dynasty = r["author"], r["dynasty"]
        if author and dynasty:
            dynasty_counts[str(author).strip()][str(dynasty).strip()] += 100

    names = set(author_counts)
    aliases: dict[str, str] = dict(MANUAL_AUTHOR_ALIASES)
    # Automatically unique surname-stripped aliases; never override explicit map.
    auto: dict[str, set[str]] = defaultdict(set)
    for name in names:
        if len(name) >= 3:
            auto[name[-2:]].add(name)
    for alias, cands in auto.items():
        if len(cands) == 1 and alias not in aliases:
            aliases[alias] = next(iter(cands))
    return {
        "authors": author_counts,
        "author_names": sorted(names, key=len, reverse=True),
        "aliases": aliases,
        "dynasty": dynasty_counts,
        "script": script_counts,
    }


def extract_author(
    text: str,
    authors: Counter[str] | set[str] | Iterable[str],
    aliases: dict[str, str],
) -> tuple[str | None, dict[str, Any]]:
    """Extract the most likely author from inscription text and return provenance."""
    text = (text or "").strip()
    if not text:
        return None, {}
    author_set = set(authors)
    names = sorted(author_set, key=len, reverse=True)

    # 1) Full-name occurrences. Prefer the latest occurrence, but only accept a
    # mid-text hit when it is unique or adjacent to an inscription verb.
    hits: list[tuple[int, str]] = []
    for name in names:
        if not name:
            continue
        start = 0
        while True:
            pos = text.find(name, start)
            if pos < 0:
                break
            hits.append((pos, name))
            start = pos + len(name)
    if hits:
        hits.sort(key=lambda item: (item[0], len(item[1])), reverse=True)
        pos, name = hits[0]
        distinct = {h[1] for h in hits}
        explicit = re.search(re.escape(name) + r"(?:书|题|款|印|并书|题识)", text) is not None
        if len(distinct) == 1 or pos >= len(text) - 30 or explicit:
            confidence = 0.95 if explicit or pos >= len(text) - 12 else 0.8
            return name, {
                "source": "text_full_name",
                "confidence": confidence,
                "evidence": {"match": name, "char_offset": pos, "explicit_suffix": explicit},
            }

    # 2) Signature tail (after the last punctuation mark).
    parts = [part for part in _PUNCT_RE.split(text) if part.strip()] if text else []
    tail = parts[-1] if parts else ""
    tail_clean = tail.strip("（）()[]【】〈〉<>\"'“”‘’ ")
    for length in (4, 3, 2):
        if len(tail_clean) >= length:
            sub = tail_clean[-length:]
            if sub in author_set:
                return sub, {
                    "source": "text_tail_name",
                    "confidence": 0.85,
                    "evidence": {"match": sub, "tail": tail_clean[-30:]},
                }
            if sub in aliases:
                return aliases[sub], {
                    "source": "text_tail_alias",
                    "confidence": 0.75,
                    "evidence": {"alias": sub, "match": aliases[sub], "tail": tail_clean[-30:]},
                }

    # 3) Explicit "<name>书/题" near the end.
    for match in reversed(list(re.finditer(r"([\u4e00-\u9fff]{2,4})(?:书|题|款|并书|题识)", text))):
        cand = match.group(1)
        if cand in author_set:
            return cand, {
                "source": "text_explicit_suffix",
                "confidence": 0.85,
                "evidence": {"match": cand, "context": text[max(0, match.start() - 8): match.end() + 4]},
            }
        if cand in aliases:
            return aliases[cand], {
                "source": "text_explicit_suffix_alias",
                "confidence": 0.75,
                "evidence": {"alias": cand, "match": aliases[cand], "context": match.group(0)},
            }

    # 4) Low-confidence signature candidate (kept separately from verified names).
    guess = signature_candidate(text)
    if guess:
        return None, {
            "candidate": guess,
            "source": "signature_candidate",
            "confidence": 0.35,
            "evidence": {"tail": tail_clean[-30:], "candidate": guess},
        }
    return None, {}


def signature_candidate(text: str) -> str | None:
    """Best-effort author name at the end of a calligraphy inscription."""
    text = (text or "").strip()
    if not text:
        return None
    parts = [part for part in _PUNCT_RE.split(text) if part.strip()]
    tail = parts[-1].strip("（）()[]【】〈〉<>\"'“”‘’ ") if parts else ""
    if not tail:
        return None
    tail = _TRAIL_HONORIFIC_RE.sub("", tail)
    # Remove leading age/title phrases ("九十老人", "时年七十有三").
    tokens = [tail]
    for marker in ("老人", "先生", "女士", "同志", "仁兄", "居士", "山人", "老人"):
        if marker in tail:
            tokens.append(tail.split(marker)[-1])
    candidates: list[str] = []
    for token in tokens:
        token = token.strip("，。；、,.;:：!?！？ ")
        token = _HONORIFIC_RE.sub("", token)
        if 2 <= len(token) <= 4:
            candidates.append(token)
        elif len(token) > 4 and _CJK_RE.match(token):
            # A compact inscription tail with no punctuation ("...九十老人董寿平").
            # Take a short trailing name-sized suffix as a low-confidence candidate.
            for length in (4, 3, 2):
                candidates.append(token[-length:])
    for token in candidates:
        if not _CJK_RE.match(token):
            continue
        if token in {"九十", "七十", "八十", "六十", "五十", "四十", "三十", "二十", "老人", "先生", "同志", "仁兄", "雅正", "法正", "教正", "敬书", "并书", "题识", "年冬", "年春", "年夏", "年秋"}:
            continue
        return token
    return None



_CN_DIGIT = {"〇": "0", "零": "0", "一": "1", "二": "2", "三": "3", "四": "4", "五": "5", "六": "6", "七": "7", "八": "8", "九": "9"}


def extract_era_from_text(text: str) -> tuple[str | None, float]:
    """Approximate dynasty/era from explicit year or era-name clues in the inscription."""
    text = text or ""
    years: list[int] = []
    for m in re.finditer(r"(?<!\d)(19\d{2}|20\d{2})(?!\d)", text):
        years.append(int(m.group(1)))
    for m in re.finditer(r"(?:一[九]|[二一][〇零])([〇零一二三四五六七八九]{2,3})", text):
        digits = m.group(0)
        digits = "".join(_CN_DIGIT.get(ch, ch) for ch in digits)
        if len(digits) == 4 and digits.isdigit():
            years.append(int(digits))
    if years:
        year = max(years)
        if year >= 1949:
            return "现代", 0.65
        if year >= 1912:
            return "民国", 0.65
        if year >= 1900:
            return "清末民国", 0.55
    if re.search(r"民国", text):
        return "民国", 0.55
    if re.search(r"宣统|光绪|同治|咸丰|道光|嘉庆|乾隆|雍正|康熙", text):
        return "清", 0.55
    if "中华人民共和国" in text or "新中国" in text:
        return "现代", 0.55
    return None, 0.0

def extract_work_titles(text: str) -> list[str]:
    """Return explicit work titles marked with Chinese book-title brackets."""
    return [m.strip() for m in _TITLE_RE.findall(text or "") if m.strip()]


def dynasty_for_author(author: str | None, lexicon: dict[str, Any]) -> tuple[str | None, float, str | None]:
    if not author:
        return None, 0.0, None
    counter = lexicon["dynasty"].get(author)
    if not counter:
        return None, 0.0, None
    total = sum(counter.values())
    value, n = counter.most_common(1)[0]
    return value, round(n / total, 3), "author_dynasty_lookup"


def script_for_author(author: str | None, lexicon: dict[str, Any]) -> tuple[str | None, float, int]:
    if not author:
        return None, 0.0, 0
    counter = lexicon["script"].get(author)
    if not counter:
        return None, 0.0, 0
    total = sum(counter.values())
    value, n = counter.most_common(1)[0]
    if total < 5:
        return None, 0.0, total
    return value, round(n / total, 3), total


def load_visual_script_labels(path: Path | str) -> dict[str, str]:
    """Load a ``source_id -> script`` JSON map from visual review."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        items = data.items()
    else:  # list of {"source_id": ..., "script": ...}
        items = ((d.get("source_id"), d.get("script")) for d in data)
    out: dict[str, str] = {}
    for source_id, label in items:
        if source_id and label in SCRIPT_LABELS:
            out[str(source_id)] = str(label)
    return out


def apply_visual_labels(rows: list[dict[str, Any]], labels: dict[str, str]) -> int:
    """Attach visual-review labels only where no explicit/prior script exists."""
    n = 0
    for row in rows:
        if row.get("script") or row.get("visual_script"):
            continue
        label = labels.get(str(row.get("source_id")))
        if label in SCRIPT_LABELS:
            row["visual_script"] = label
            row["visual_script_label"] = SCRIPT_LABELS[label]
            n += 1
    return n


def collect_page_rows(
    conn: sqlite3.Connection,
    dataset_ids: list[str],
    *,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> list[dict[str, Any]]:
    """Aggregate one row per source page with unknown effective script."""
    lake = _resolve_enrich_lake(conn, lake_dir, stage_store)
    placeholders = ",".join("?" for _ in dataset_ids)
    has_enrichment = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='corpus_source_enrichment'"
    ).fetchone() is not None
    if has_enrichment:
        source_cols = """CASE WHEN e.source_id IS NOT NULL THEN e.original_calligrapher ELSE s.calligrapher END AS calligrapher,
                   CASE WHEN e.source_id IS NOT NULL THEN e.original_dynasty ELSE s.dynasty END AS dynasty,
                   CASE WHEN e.source_id IS NOT NULL THEN e.original_script ELSE s.script END AS script,
                   s.script_label,
                   CASE WHEN e.source_id IS NOT NULL AND e.script_source = 'visual_review' THEN e.script ELSE NULL END AS visual_script,
                   CASE WHEN e.source_id IS NOT NULL AND e.script_source = 'visual_review' THEN e.script_label ELSE NULL END AS visual_script_label,
                   CASE WHEN e.source_id IS NOT NULL THEN e.original_work_title ELSE s.work_title END AS work_title,
                   CASE WHEN e.source_id IS NOT NULL THEN e.original_layout ELSE s.layout END AS layout"""
        join = "LEFT JOIN corpus_source_enrichment e ON e.source_id = s.source_id"
    else:
        source_cols = """s.calligrapher, s.dynasty, s.script, s.script_label,
                   s.work_title, s.layout"""
        join = ""
    # DuckDB requires every selected non-aggregate column in GROUP BY; its
    # ``GROUP BY ALL`` expresses the original SQLite ``GROUP BY s.source_id``
    # functional-dependency grouping.  SQLite keeps its original clause.
    group_clause = "GROUP BY ALL" if lake is not None else "GROUP BY s.source_id"
    rows = _query_dicts(
        conn, lake,
        f"""SELECT s.source_id, s.dataset_id, s.image_filename, s.image_url, s.source_path,
                   s.image_width, s.image_height, s.license, s.commercial_use_allowed,
                   s.char_count_actual, {source_cols},
                   COUNT(c.record_id) AS char_count,
                   COUNT(DISTINCT c.char) AS unique_char_count,
                   GROUP_CONCAT(c.char, '') AS char_sequence,
                   GROUP_CONCAT(DISTINCT c.line_text) AS line_texts,
                   MAX(c.ground_truth_text) AS ground_truth_text,
                   GROUP_CONCAT(DISTINCT s2.effective_script) AS effective_scripts
            FROM corpus_sources s
            JOIN corpus_characters c ON c.source_id = s.source_id
            JOIN corpus_stage2 s2 ON s2.record_id = c.record_id
            {join}
            WHERE s.dataset_id IN ({placeholders})
            {group_clause}
            HAVING SUM(CASE WHEN s2.effective_script = 'unknown' THEN 1 ELSE 0 END) = COUNT(c.record_id)
            ORDER BY s.dataset_id, s.source_id""",
        dataset_ids,
    )
    out: list[dict[str, Any]] = []
    for d in rows:
        d["line_text"] = d.pop("line_texts") or ""
        out.append(d)
    return out


def enrich_row(row: dict[str, Any], lexicon: dict[str, Any]) -> dict[str, Any]:
    """Enrich one page row; returns a new dict ready for CSV / DB."""
    out = dict(row)
    text = out.get("ground_truth_text") or ""
    out["original_calligrapher"] = out.get("calligrapher")
    out["original_dynasty"] = out.get("dynasty")
    out["original_script"] = out.get("script")
    out["original_work_title"] = out.get("work_title")
    out["original_layout"] = out.get("layout")
    out["author"] = (str(out.get("calligrapher")).strip() if out.get("calligrapher") else None)
    out["author_source"] = "existing" if out["author"] else None
    out["author_confidence"] = 1.0 if out["author"] else 0.0
    out["author_guess"] = None
    out["author_guess_confidence"] = 0.0
    evidence: dict[str, Any] = {}

    if not out["author"]:
        author, meta = extract_author(text, lexicon["authors"], lexicon["aliases"])
        if author:
            out["author"] = author
            out["author_source"] = meta.get("source")
            out["author_confidence"] = float(meta.get("confidence", 0.0))
            evidence["author"] = meta.get("evidence", {})
        if meta.get("candidate"):
            out["author_guess"] = meta["candidate"]
            out["author_guess_confidence"] = float(meta.get("confidence", 0.35))
            evidence["author_guess"] = meta.get("evidence", {})
            if not out["author"]:
                # Keep the low-confidence signature candidate in the author
                # column, clearly marked, so every page has a usable lead.
                out["author"] = meta["candidate"]
                out["author_source"] = "signature_candidate"
                out["author_confidence"] = float(meta.get("confidence", 0.35))

    out["dynasty"] = (str(out.get("dynasty")).strip() if out.get("dynasty") else None)
    out["dynasty_source"] = "existing" if out["dynasty"] else None
    out["dynasty_confidence"] = 1.0 if out["dynasty"] else 0.0
    if not out["dynasty"]:
        dynasty, conf, src = dynasty_for_author(out.get("author"), lexicon)
        if dynasty:
            if out.get("author_source") == "signature_candidate":
                conf = round(conf * 0.35, 3)
                src = "author_dynasty_lookup_candidate"
            out["dynasty"], out["dynasty_confidence"], out["dynasty_source"] = dynasty, conf, src
            evidence["dynasty"] = {"source_author": out["author"], "confidence": conf}
    if not out["dynasty"]:
        era, conf = extract_era_from_text(text)
        if era:
            out["dynasty"], out["dynasty_confidence"], out["dynasty_source"] = era, conf, "text_year_clue"
            evidence["dynasty"] = {"era": era, "confidence": conf, "source": "text_year_clue"}

    titles = extract_work_titles(text)
    out["work_title"] = (str(out.get("work_title")).strip() if out.get("work_title") else None)
    out["work_title_source"] = "existing" if out["work_title"] else None
    out["work_title_confidence"] = 1.0 if out["work_title"] else 0.0
    out["work_title_candidates"] = "；".join(titles)
    if not out["work_title"] and titles:
        out["work_title"] = titles[-1] if len(titles) == 1 else "；".join(titles)
        out["work_title_source"] = "text_book_title_mark"
        out["work_title_confidence"] = 0.9
        evidence["work_title"] = {"matches": titles}

    out["script"] = (str(out.get("script")).strip() if out.get("script") else None)
    out["script_label"] = out.get("script_label") if out["script"] else None
    out["script_source"] = "existing" if out["script"] else None
    out["script_confidence"] = 1.0 if out["script"] else 0.0
    out["script_prior_total_chars"] = 0
    if not out["script"]:
        script, conf, total = script_for_author(out.get("author"), lexicon)
        if script:
            src = "author_script_prior"
            if out.get("author_source") == "signature_candidate":
                conf = round(conf * 0.35, 3)
                src = "author_script_prior_candidate"
            out["script"] = script
            out["script_label"] = SCRIPT_LABELS.get(script, script)
            out["script_source"] = src
            out["script_confidence"] = conf
            out["script_prior_total_chars"] = total
            evidence["script"] = {"source_author": out["author"], "confidence": conf, "support_chars": total}
    # Visual review is the fallback only when neither an explicit label nor an
    # author prior exists; it is preserved across idempotent re-runs.
    visual_script = out.pop("visual_script", None)
    visual_label = out.pop("visual_script_label", None)
    if not out["script"] and visual_script in SCRIPT_LABELS:
        out["script"] = visual_script
        out["script_label"] = visual_label or SCRIPT_LABELS[visual_script]
        out["script_source"] = "visual_review"
        out["script_confidence"] = VISUAL_REVIEW_CONFIDENCE
        evidence["script"] = {"source": "visual_review", "confidence": VISUAL_REVIEW_CONFIDENCE}

    out["layout"] = (str(out.get("layout")).strip() if out.get("layout") else None)
    out["layout_source"] = "existing" if out["layout"] else None

    missing: list[str] = []
    for field in ("author", "dynasty", "work_title", "script", "layout"):
        if not out.get(field):
            missing.append(field)
    out["missing_fields"] = ",".join(missing)
    out["evidence_json"] = json.dumps(evidence, ensure_ascii=False, sort_keys=True)
    out["updated_at"] = _now()
    return out


ENRICH_COLUMNS = [
    "source_id", "dataset_id", "image_filename", "image_url", "source_path",
    "image_width", "image_height", "license", "commercial_use_allowed",
    "char_count", "unique_char_count", "char_sequence", "ground_truth_text", "line_text",
    "original_calligrapher", "original_dynasty", "original_script", "original_work_title", "original_layout",
    "author", "author_source", "author_confidence", "author_guess", "author_guess_confidence",
    "dynasty", "dynasty_source", "dynasty_confidence",
    "work_title", "work_title_source", "work_title_confidence", "work_title_candidates",
    "script", "script_label", "script_source", "script_confidence", "script_prior_total_chars",
    "layout", "layout_source", "missing_fields", "evidence_json", "updated_at",
]


def ensure_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """CREATE TABLE IF NOT EXISTS corpus_source_enrichment (
            source_id TEXT PRIMARY KEY,
            dataset_id TEXT,
            image_filename TEXT,
            image_url TEXT,
            source_path TEXT,
            image_width INTEGER,
            image_height INTEGER,
            license TEXT,
            commercial_use_allowed INTEGER,
            char_count INTEGER,
            unique_char_count INTEGER,
            char_sequence TEXT,
            ground_truth_text TEXT,
            line_text TEXT,
            original_calligrapher TEXT,
            original_dynasty TEXT,
            original_script TEXT,
            original_work_title TEXT,
            original_layout TEXT,
            author TEXT,
            author_source TEXT,
            author_confidence REAL,
            author_guess TEXT,
            author_guess_confidence REAL,
            dynasty TEXT,
            dynasty_source TEXT,
            dynasty_confidence REAL,
            work_title TEXT,
            work_title_source TEXT,
            work_title_confidence REAL,
            work_title_candidates TEXT,
            script TEXT,
            script_label TEXT,
            script_source TEXT,
            script_confidence REAL,
            script_prior_total_chars INTEGER,
            layout TEXT,
            layout_source TEXT,
            missing_fields TEXT,
            evidence_json TEXT,
            updated_at TEXT
        )"""
    )


def write_enrichment(
    conn: sqlite3.Connection,
    rows: list[dict[str, Any]],
    *,
    apply: bool = True,
    lake_dir: str | Path | None = None,
    stage_store: str = "auto",
) -> dict[str, Any]:
    ensure_table(conn)
    lake = _resolve_enrich_lake(conn, lake_dir, stage_store)
    native_author_by_source: dict[str, str] = {}
    placeholders = ",".join("?" for _ in ENRICH_COLUMNS)
    sql = f"INSERT OR REPLACE INTO corpus_source_enrichment ({','.join(ENRICH_COLUMNS)}) VALUES ({placeholders})"
    conn.executemany(sql, [tuple(r.get(c) for c in ENRICH_COLUMNS) for r in rows])

    updated_sources = 0
    updated_chars = 0
    updated_stage2 = 0
    updated_script_sources = 0
    updated_script_chars = 0
    if apply:
        for r in rows:
            # Only propagate high-confidence explicit evidence; never overwrite.
            new_author = r["author"] if (r.get("author_confidence", 0) >= 0.75 and r.get("author_source") != "existing") else None
            new_dynasty = r["dynasty"] if (r.get("dynasty_confidence", 0) >= 0.8 and r.get("dynasty_source") != "existing") else None
            new_title = r["work_title"] if (r.get("work_title_confidence", 0) >= 0.8 and r.get("work_title_source") not in (None, "existing")) else None
            # Apply ALL enriched script labels (explicit author priors + visual review)
            # so Stage 1/2/3 actually consume them.  Provenance is preserved in
            # script_source (enrichment_<origin>) so weak labels remain auditable.
            new_script = r.get("script") if r.get("script_source") not in (None, "existing") else None
            script_src = f"enrichment_{r.get('script_source')}" if new_script else None
            new_label = r.get("script_label") if new_script else None
            if any((new_author, new_dynasty, new_title, new_script)):
                cur = conn.execute(
                    """UPDATE corpus_sources SET
                       calligrapher = COALESCE(NULLIF(calligrapher, ''), ?),
                       dynasty = COALESCE(dynasty, ?),
                       work_title = COALESCE(work_title, ?),
                       script = COALESCE(NULLIF(script, ''), ?),
                       script_label = CASE WHEN (script IS NULL OR script = '') AND ? IS NOT NULL THEN ? ELSE script_label END
                       WHERE source_id = ?""",
                    (new_author, new_dynasty, new_title, new_script, new_script, new_label, r["source_id"]),
                )
                updated_sources += cur.rowcount
                if new_script:
                    updated_script_sources += cur.rowcount
            # Sync back to character rows (script routing for Stage 1/2 + author for Stage 3).
            if any((new_author, new_dynasty, new_title, new_script)):
                cur = conn.execute(
                    """UPDATE corpus_characters SET
                       calligrapher = COALESCE(NULLIF(calligrapher, ''), ?),
                       dynasty = COALESCE(dynasty, ?),
                       work_title = COALESCE(work_title, ?),
                       script = COALESCE(NULLIF(script, ''), ?),
                       script_label = CASE WHEN (script IS NULL OR script = '') AND ? IS NOT NULL THEN ? ELSE script_label END,
                       calligrapher_source = CASE WHEN (calligrapher IS NULL OR calligrapher = '') AND ? IS NOT NULL THEN ? ELSE calligrapher_source END,
                       dynasty_source = CASE WHEN dynasty IS NULL AND ? IS NOT NULL THEN ? ELSE dynasty_source END,
                       script_source = CASE WHEN (script IS NULL OR script = '') AND ? IS NOT NULL THEN ? ELSE script_source END
                       WHERE source_id = ?""",
                    (new_author, new_dynasty, new_title, new_script, new_script, new_label,
                     new_author, r.get("author_source"), new_dynasty, r.get("dynasty_source"),
                     new_script, script_src, r["source_id"]),
                )
                updated_chars += cur.rowcount
                if new_script:
                    updated_script_chars += cur.rowcount
            if new_author:
                if lake is not None:
                    native_author_by_source[str(r["source_id"])] = str(new_author)
                else:
                    cur = conn.execute(
                        """UPDATE corpus_stage2 SET calligrapher = COALESCE(NULLIF(calligrapher, ''), ?)
                           WHERE source_id = ?""",
                        (new_author, r["source_id"]),
                    )
                    updated_stage2 += cur.rowcount
    if apply and lake is not None and native_author_by_source:
        updated_stage2 = _backfill_native_stage2(lake, _sqlite_db_path(conn), native_author_by_source)
    return {"rows": len(rows), "updated_sources": updated_sources, "updated_chars": updated_chars,
            "updated_stage2": updated_stage2, "updated_script_sources": updated_script_sources,
            "updated_script_chars": updated_script_chars,
            "stage2_storage": "parquet-native" if lake is not None else "sqlite"}


def export_enrichment(rows: list[dict[str, Any]], out_dir: Path) -> dict[str, str]:
    """Write CSV, JSONL and Parquet (if pyarrow is installed)."""
    import csv

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "page_metadata_enrichment.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=ENRICH_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    jsonl_path = out_dir / "page_metadata_enrichment.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps({c: r.get(c) for c in ENRICH_COLUMNS}, ensure_ascii=False) + "\n")

    result = {"csv": str(csv_path), "jsonl": str(jsonl_path)}
    try:
        import pandas as pd

        parquet_path = out_dir / "page_metadata_enrichment.parquet"
        pd.DataFrame([{c: r.get(c) for c in ENRICH_COLUMNS} for r in rows]).to_parquet(parquet_path, index=False)
        result["parquet"] = str(parquet_path)
    except Exception as exc:  # pragma: no cover - optional dependency
        result["parquet_error"] = str(exc)
    return result
