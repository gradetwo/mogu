"""SQLite registry/import/query layer for harvested calligraphy corpora."""

from __future__ import annotations

import gzip
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from mogu.store.db import connect, init_db

SOURCE_COLUMNS = [
    "source_id",
    "dataset_id",
    "dataset_url",
    "source_kind",
    "work_title",
    "calligrapher",
    "dynasty",
    "script",
    "script_label",
    "medium",
    "layout",
    "license",
    "license_url",
    "commercial_use_allowed",
    "image_url",
    "source_file_url",
    "source_path",
    "image_filename",
    "source_row_index",
    "source_order",
    "char_count_actual",
    "image_width",
    "image_height",
    "metadata_json",
    "created_at",
]

CHAR_COLUMNS = [
    "record_id",
    "source_id",
    "dataset_id",
    "char",
    "codepoint",
    "char_index",
    "line_index",
    "line_text",
    "ground_truth_text",
    "bbox_norm_json",
    "bbox_px_json",
    "polygon_norm_json",
    "col",
    "turn",
    "calligrapher",
    "dynasty",
    "script",
    "script_label",
    "work_title",
    "license",
    "commercial_use_allowed",
    "image_url",
    "source_file_url",
    "source_path",
    "image_filename",
    "image_width",
    "image_height",
    "metadata_confidence",
    "calligrapher_source",
    "dynasty_source",
    "script_source",
    "extraction_method",
    "raw_shape_json",
    "created_at",
]

ANNOTATION_COLUMNS = [
    "annotation_id",
    "source_id",
    "dataset_id",
    "config",
    "page_id",
    "question",
    "answer",
    "answer_raw",
    "target_label",
    "image_url",
    "source_file_url",
    "source_path",
    "image_filename",
    "license",
    "license_url",
    "commercial_use_allowed",
    "annotation_json",
    "source_row_index",
    "created_at",
]


def _json_dump(value: Any) -> str | None:
    if value is None:
        return None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class CorpusStore:
    """Persist corpus provenance + character metadata without storing image bytes."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        init_db(self.db_path).close()
        self.conn = connect(self.db_path)

    def close(self) -> None:
        self.conn.close()

    def _source_row_from_record(self, rec: dict[str, Any]) -> tuple[Any, ...]:
        meta = rec.get("metadata_json")
        if meta is None:
            meta = {
                "dataset_url": rec.get("dataset_url"),
                "source_kind": rec.get("source_kind"),
                "license_url": rec.get("license_url"),
                "layout": rec.get("layout"),
                "medium": rec.get("medium"),
            }
        created = rec.get("created_at") or datetime.now(timezone.utc).isoformat()
        return (
            rec.get("source_id"),
            rec.get("dataset_id"),
            rec.get("dataset_url"),
            rec.get("source_kind"),
            rec.get("work_title"),
            rec.get("calligrapher"),
            rec.get("dynasty"),
            rec.get("script"),
            rec.get("script_label"),
            rec.get("medium"),
            rec.get("layout"),
            rec.get("license"),
            rec.get("license_url"),
            int(bool(rec.get("commercial_use_allowed"))) if rec.get("commercial_use_allowed") is not None else None,
            rec.get("image_url"),
            rec.get("source_file_url"),
            rec.get("source_path"),
            rec.get("image_filename"),
            rec.get("source_row_index"),
            rec.get("source_order"),
            rec.get("char_count_actual"),
            rec.get("image_width"),
            rec.get("image_height"),
            meta if isinstance(meta, str) else _json_dump(meta),
            created,
        )

    def _source_row_from_char(self, rec: dict[str, Any]) -> tuple[Any, ...]:
        """Derive a source registry row when only self-contained character records are imported."""
        image = rec.get("image") if isinstance(rec.get("image"), dict) else {}
        src = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        created = rec.get("created_at") or datetime.now(timezone.utc).isoformat()
        meta = {
            "dataset_url": src.get("dataset_url"),
            "source_kind": src.get("source_kind"),
            "license_url": rec.get("license_url") or src.get("license_url"),
            "layout": (rec.get("metadata") or {}).get("layout") if isinstance(rec.get("metadata"), dict) else None,
            "medium": src.get("medium"),
            "derived_from_char_records": True,
        }
        return (
            rec.get("source_id"),
            rec.get("dataset_id"),
            src.get("dataset_url"),
            src.get("source_kind"),
            rec.get("work_title"),
            rec.get("calligrapher"),
            rec.get("dynasty"),
            rec.get("script"),
            rec.get("script_label"),
            src.get("medium"),
            (rec.get("metadata") or {}).get("layout") if isinstance(rec.get("metadata"), dict) else None,
            rec.get("license"),
            rec.get("license_url"),
            int(bool(rec.get("commercial_use_allowed"))) if rec.get("commercial_use_allowed") is not None else None,
            image.get("url") if image else rec.get("image_url"),
            image.get("source_file_url") if image else rec.get("source_file_url"),
            image.get("source_path") if image else rec.get("source_path"),
            image.get("filename") if image else rec.get("image_filename"),
            rec.get("source_row_index"),
            rec.get("source_order"),
            None,
            image.get("width") if image else rec.get("image_width"),
            image.get("height") if image else rec.get("image_height"),
            _json_dump(meta),
            created,
        )

    def _char_row(self, rec: dict[str, Any]) -> tuple[Any, ...]:
        metadata = rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
        image = rec.get("image") if isinstance(rec.get("image"), dict) else {}
        created = rec.get("created_at") or datetime.now(timezone.utc).isoformat()
        meta_confidence = rec.get("metadata_confidence")
        if meta_confidence is None:
            meta_confidence = metadata.get("confidence")
        raw_shape = rec.get("raw_shape_json")
        if raw_shape is None:
            raw_shape = rec.get("shape")
        return (
            rec.get("record_id"),
            rec.get("source_id"),
            rec.get("dataset_id"),
            rec.get("char"),
            rec.get("codepoint"),
            rec.get("char_index"),
            rec.get("line_index"),
            rec.get("line_text"),
            rec.get("ground_truth_text"),
            _json_dump(rec.get("bbox_norm")),
            _json_dump(rec.get("bbox_px")),
            _json_dump(rec.get("polygon_norm")),
            rec.get("col"),
            rec.get("turn"),
            rec.get("calligrapher"),
            rec.get("dynasty"),
            rec.get("script"),
            rec.get("script_label"),
            rec.get("work_title"),
            rec.get("license"),
            int(bool(rec.get("commercial_use_allowed"))) if rec.get("commercial_use_allowed") is not None else None,
            rec.get("image_url") or image.get("url"),
            rec.get("source_file_url") or image.get("source_file_url"),
            rec.get("source_path") or image.get("source_path"),
            rec.get("image_filename") or image.get("filename"),
            rec.get("image_width") or image.get("width"),
            rec.get("image_height") or image.get("height"),
            meta_confidence,
            rec.get("calligrapher_source") or metadata.get("calligrapher_source"),
            rec.get("dynasty_source") or metadata.get("dynasty_source"),
            rec.get("script_source") or metadata.get("script_source"),
            rec.get("extraction_method") or metadata.get("extraction_method"),
            raw_shape if isinstance(raw_shape, str) else _json_dump(raw_shape),
            created,
        )

    def _annotation_row(self, rec: dict[str, Any]) -> tuple[Any, ...]:
        created = rec.get("created_at") or datetime.now(timezone.utc).isoformat()
        ann = rec.get("annotation_json")
        if ann is None:
            ann = rec.get("annotation")
        return (
            rec.get("annotation_id"),
            rec.get("source_id"),
            rec.get("dataset_id"),
            rec.get("config"),
            rec.get("page_id"),
            rec.get("question"),
            rec.get("answer"),
            rec.get("answer_raw"),
            rec.get("target_label"),
            rec.get("image_url"),
            rec.get("source_file_url"),
            rec.get("source_path"),
            rec.get("image_filename"),
            rec.get("license"),
            rec.get("license_url"),
            int(bool(rec.get("commercial_use_allowed"))) if rec.get("commercial_use_allowed") is not None else None,
            ann if isinstance(ann, str) else _json_dump(ann),
            rec.get("source_row_index"),
            created,
        )

    def ingest_records(
        self, records: Iterable[dict[str, Any]], *, batch_size: int = 2000, replace: bool = False
    ) -> dict[str, int]:
        """Idempotently upsert source + character records into SQLite.

        ``replace=True`` clears the corpus tables first so a fresh harvest snapshot exactly
        replaces a prior snapshot rather than accumulating stale record_ids.
        """
        if replace:
            self.conn.execute("DELETE FROM corpus_annotations")
            self.conn.execute("DELETE FROM corpus_characters")
            self.conn.execute("DELETE FROM corpus_sources")
        src_sql = (
            f"INSERT OR REPLACE INTO corpus_sources ({','.join(SOURCE_COLUMNS)}) "
            f"VALUES ({','.join(['?'] * len(SOURCE_COLUMNS))})"
        )
        char_sql = (
            f"INSERT OR REPLACE INTO corpus_characters ({','.join(CHAR_COLUMNS)}) "
            f"VALUES ({','.join(['?'] * len(CHAR_COLUMNS))})"
        )
        ann_sql = (
            f"INSERT OR REPLACE INTO corpus_annotations ({','.join(ANNOTATION_COLUMNS)}) "
            f"VALUES ({','.join(['?'] * len(ANNOTATION_COLUMNS))})"
        )
        sources_batch: list[tuple[Any, ...]] = []
        chars_batch: list[tuple[Any, ...]] = []
        anns_batch: list[tuple[Any, ...]] = []
        n_src = n_char = n_ann = 0
        cur = self.conn.cursor()
        try:
            for rec in records:
                rtype = rec.get("record_type")
                if rtype == "source" or (rtype is None and "source_id" in rec and "char" not in rec):
                    sources_batch.append(self._source_row_from_record(rec))
                    n_src += 1
                elif rtype == "character" or (rtype is None and "char" in rec):
                    chars_batch.append(self._char_row(rec))
                    # Self-contained record import support: ensure source exists via derived row.
                    if rtype is None and not rec.get("_skip_source_derive"):
                        sources_batch.append(self._source_row_from_char(rec))
                    n_char += 1
                elif rtype == "annotation":
                    anns_batch.append(self._annotation_row(rec))
                    n_ann += 1
                if len(sources_batch) >= batch_size:
                    cur.executemany(src_sql, sources_batch)
                    sources_batch.clear()
                if len(chars_batch) >= batch_size:
                    cur.executemany(char_sql, chars_batch)
                    chars_batch.clear()
                if len(anns_batch) >= batch_size:
                    cur.executemany(ann_sql, anns_batch)
                    anns_batch.clear()
            if sources_batch:
                cur.executemany(src_sql, sources_batch)
            if chars_batch:
                cur.executemany(char_sql, chars_batch)
            if anns_batch:
                cur.executemany(ann_sql, anns_batch)
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            raise
        return {
            "sources_ingested": n_src,
            "characters_ingested": n_char,
            "annotations_ingested": n_ann,
        }

    def import_jsonl(self, path: str | Path, *, batch_size: int = 2000, replace: bool = False) -> dict[str, int]:
        path = Path(path)
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            return self.ingest_records(
                (json.loads(line) for line in f if line.strip()), batch_size=batch_size, replace=replace
            )

    def coverage(self) -> dict[str, Any]:
        cur = self.conn.execute("SELECT COUNT(*) FROM corpus_characters")
        total = int(cur.fetchone()[0])

        def scalar(sql: str, params: tuple[Any, ...] = ()) -> int:
            return int(self.conn.execute(sql, params).fetchone()[0] or 0)

        def grouped(col: str, limit: int = 30, table: str = "corpus_characters") -> list[dict[str, Any]]:
            rows = self.conn.execute(
                f"SELECT COALESCE(\"{col}\", 'unknown') AS k, COUNT(*) AS n FROM {table} "
                f"GROUP BY k ORDER BY n DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [{"value": r["k"], "count": int(r["n"])} for r in rows]

        ann_total = scalar("SELECT COUNT(*) FROM corpus_annotations")
        if total == 0:
            return {
                "characters": 0,
                "sources": scalar("SELECT COUNT(*) FROM corpus_sources"),
                "annotations": ann_total,
                "annotation_configs": grouped("config", table="corpus_annotations"),
            }

        return {
            "characters": total,
            "sources": scalar("SELECT COUNT(*) FROM corpus_sources"),
            "annotations": ann_total,
            "annotation_configs": grouped("config", table="corpus_annotations"),
            "pages_with_annotations": scalar(
                "SELECT COUNT(DISTINCT page_id) FROM corpus_annotations WHERE page_id IS NOT NULL AND page_id != ''"
            ),
            "unique_chars": scalar("SELECT COUNT(DISTINCT char) FROM corpus_characters"),
            "with_bbox": scalar("SELECT COUNT(*) FROM corpus_characters WHERE bbox_norm_json IS NOT NULL"),
            "with_ground_truth_text": scalar(
                "SELECT COUNT(*) FROM corpus_characters WHERE ground_truth_text IS NOT NULL AND ground_truth_text != ''"
            ),
            "with_calligrapher": scalar("SELECT COUNT(*) FROM corpus_characters WHERE calligrapher IS NOT NULL AND calligrapher != ''"),
            "with_dynasty": scalar("SELECT COUNT(*) FROM corpus_characters WHERE dynasty IS NOT NULL AND dynasty != ''"),
            "with_script": scalar("SELECT COUNT(*) FROM corpus_characters WHERE script IS NOT NULL AND script != ''"),
            "commercial_use_allowed": scalar("SELECT COUNT(*) FROM corpus_characters WHERE commercial_use_allowed = 1"),
            "by_dataset": grouped("dataset_id"),
            "by_license": grouped("license"),
            "by_script": grouped("script"),
            "by_dynasty": grouped("dynasty"),
            "top_calligraphers": grouped("calligrapher"),
            "top_chars": [
                {"char": r["char"], "count": int(r["n"])}
                for r in self.conn.execute(
                    "SELECT char, COUNT(*) AS n FROM corpus_characters GROUP BY char ORDER BY n DESC, char ASC LIMIT 30"
                ).fetchall()
            ],
            "image_rows_instore": 0,
            "image_policy": "metadata-only: image bytes are never written to SQLite or repo",
        }

    def query(self, *, char: str | None = None, calligrapher: str | None = None, script: str | None = None,
              dynasty: str | None = None, dataset_id: str | None = None, commercial_only: bool = False,
              limit: int = 20) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        for col, val in (
            ("char", char),
            ("calligrapher", calligrapher),
            ("script", script),
            ("dynasty", dynasty),
            ("dataset_id", dataset_id),
        ):
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        if commercial_only:
            where.append("commercial_use_allowed = 1")
        sql = "SELECT * FROM corpus_characters"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY record_id LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            for k in ("bbox_norm_json", "bbox_px_json", "polygon_norm_json", "raw_shape_json"):
                if d.get(k):
                    try:
                        d[k.replace("_json", "")] = json.loads(d[k])
                    except json.JSONDecodeError:
                        pass
            out.append(d)
        return out

    def query_annotations(
        self,
        *,
        config: str | None = None,
        page_id: str | None = None,
        source_id: str | None = None,
        dataset_id: str | None = None,
        target_label: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        where: list[str] = []
        params: list[Any] = []
        for col, val in (
            ("config", config),
            ("page_id", page_id),
            ("source_id", source_id),
            ("dataset_id", dataset_id),
            ("target_label", target_label),
        ):
            if val is not None:
                where.append(f"{col} = ?")
                params.append(val)
        sql = "SELECT * FROM corpus_annotations"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY annotation_id LIMIT ?"
        params.append(int(limit))
        rows = self.conn.execute(sql, params).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            d = dict(r)
            if d.get("annotation_json"):
                try:
                    d["annotation"] = json.loads(d["annotation_json"])
                except json.JSONDecodeError:
                    pass
            out.append(d)
        return out
