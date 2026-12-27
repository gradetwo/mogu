"""Domain repository encapsulating all SQLite & IR file transactions."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from mogu.ir import fast_json
from contextlib import contextmanager
from typing import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mogu.ir.canonical import atomic_write_json
from mogu.ir.validate import validate_ir, validate_verdict
from mogu.store.db import init_db


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Repository:
    def __init__(self, db_path: Path, os_v2_root: Path) -> None:
        self.db_path = Path(db_path)
        self.os_v2_root = Path(os_v2_root)
        self.conn = init_db(self.db_path)
        self._tx_depth = 0
        self._tx_created_files: list[list[Path]] = []
        self._tx_backups: list[list[tuple[Path, bytes]]] = []

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Batch repository writes with SAVEPOINT nesting, rollback file backups, and orphan cleanup."""
        self._tx_depth += 1
        depth = self._tx_depth
        sp_name = f"mogu_sp_{depth}"
        self._tx_created_files.append([])
        self._tx_backups.append([])
        if depth > 1:
            self.conn.execute(f"SAVEPOINT {sp_name}")
        try:
            yield
            if depth == 1:
                self.conn.commit()
            else:
                self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            if depth > 1:
                self._tx_created_files[-2].extend(self._tx_created_files[-1])
                self._tx_backups[-2].extend(self._tx_backups[-1])
        except Exception:
            if depth == 1:
                self.conn.rollback()
            else:
                self.conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name}")
                self.conn.execute(f"RELEASE SAVEPOINT {sp_name}")
            for path, old_bytes in reversed(self._tx_backups[-1]):
                if old_bytes is None:
                    continue
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    tmp_restore = path.with_name(f".{path.name}.restore.tmp")
                    tmp_restore.write_bytes(old_bytes)
                    tmp_restore.replace(path)
                except OSError:
                    pass
            for orphan in self._tx_created_files[-1]:
                try:
                    orphan.unlink(missing_ok=True)
                except OSError:
                    pass
            raise
        finally:
            self._tx_created_files.pop()
            self._tx_backups.pop()
            self._tx_depth -= 1

    @contextmanager
    def _write_scope(self) -> Iterator[None]:
        if self._tx_depth > 0:
            yield
        else:
            with self.conn:
                yield

    def close(self) -> None:
        self.conn.close()

    def insert_run(
        self,
        run_id: str,
        kind: str,
        *,
        status: str = "running",
        yanshi_version: str = "",
        config_hash: str = "",
        seed: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        with self._write_scope():
            self.conn.execute(
                """INSERT OR REPLACE INTO runs
                   (run_id, kind, status, yanshi_version, config_hash, seed, started_at, params_json)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, kind, status, yanshi_version, config_hash, seed, utc_now(), json.dumps(params or {}, ensure_ascii=False)),
            )

    def update_run_status(self, run_id: str, status: str) -> None:
        with self._write_scope():
            self.conn.execute(
                "UPDATE runs SET status = ? WHERE run_id = ?",
                (status, run_id),
            )

    def finish_run(self, run_id: str, status: str, error: str | None = None) -> None:
        with self._write_scope():
            self.conn.execute(
                "UPDATE runs SET status = ?, finished_at = ?, error = ? WHERE run_id = ?",
                (status, utc_now(), error, run_id),
            )

    def record_event(self, run_id: str, entity_id: str, state: str, detail: dict[str, Any] | None = None) -> None:
        with self._write_scope():
            self.conn.execute(
                "INSERT INTO events (run_id, entity_id, state, detail_json, created_at) VALUES (?, ?, ?, ?, ?)",
                (run_id, entity_id, state, json.dumps(detail or {}, ensure_ascii=False), utc_now()),
            )

    def find_duplicate_glyph(self, master_id: str, work_id: str, char: str, crop_sha256: str) -> dict[str, Any] | None:
        if not crop_sha256:
            return None
        row = self.conn.execute(
            """SELECT * FROM glyphs
               WHERE master_id = ? AND work_id = ? AND char = ? AND crop_sha256 = ?
               LIMIT 1""",
            (master_id, work_id, char, crop_sha256),
        ).fetchone()
        return dict(row) if row else None

    def insert_glyph(
        self,
        ir: dict[str, Any],
        ir_path: Path,
        *,
        fit_run_id: str = "",
        validate: bool = True,
        compact: bool = False,
    ) -> str:
        """Persist a GlyphIR JSON file and upsert its glyphs-table row.

        ``validate=False`` / ``compact=True`` are intended for bulk corpus bridges that
        have already validated the IR and prefer compact files (millions of characters).
        """
        if validate:
            validate_ir(ir)
        existed_before = ir_path.exists()
        if existed_before and self._tx_backups:
            try:
                self._tx_backups[-1].append((ir_path, ir_path.read_bytes()))
            except OSError:
                pass
        ir_sha = atomic_write_json(ir_path, ir, indent=None if compact else 2)
        if not existed_before and self._tx_created_files:
            self._tx_created_files[-1].append(ir_path)
        prov = ir["provenance"]
        src = ir.get("source", {})
        qual = ir.get("quality", {})
        accepted = qual.get("accepted")
        acc_int = None if accepted is None else (1 if accepted else 0)
        with self._write_scope():
            self.conn.execute(
                """INSERT OR REPLACE INTO glyphs
                   (glyph_id, master_id, work_id, char, script, variant, provenance_grade,
                    ir_path, ir_sha256, crop_sha256, confidence, accepted, source_plate_id, fit_run_id, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    ir["glyph_id"],
                    prov["master_id"],
                    prov["work_id"],
                    ir["char"],
                    ir["script"],
                    ir.get("variant", "traditional"),
                    prov["provenance_grade"],
                    str(ir_path),
                    ir_sha,
                    src.get("crop_sha256", ""),
                    float(qual.get("confidence", 0.0)),
                    acc_int,
                    src.get("plate_id", ""),
                    fit_run_id or prov.get("ingest_run_id", ""),
                    utc_now(),
                ),
            )
        return ir_sha

    def set_verdict(
        self,
        verdict: dict[str, Any],
        *,
        evidence_dir: str = "",
        raw_response_path: str = "",
    ) -> None:
        validate_verdict(verdict)
        task = verdict["task"]
        inp = verdict["inputs"]
        with self._write_scope():
            self.conn.execute(
                """INSERT OR REPLACE INTO verdicts
                   (verdict_id, glyph_id, role, round, verdict, overall_score, hard_veto_json,
                    evidence_dir, vlm_provider, vlm_model, prompt_version, raw_response_path, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    verdict["verdict_id"],
                    task["glyph_id"],
                    verdict["role"],
                    int(task["round"]),
                    verdict["verdict"],
                    float(verdict["scores"]["overall"]),
                    json.dumps(verdict["hard_veto"], ensure_ascii=False),
                    evidence_dir,
                    inp.get("provider", ""),
                    inp.get("model", ""),
                    inp.get("prompt_version", ""),
                    raw_response_path,
                    utc_now(),
                ),
            )

    def mark_accepted(self, glyph_id: str, accepted: bool, agent_review: dict[str, Any] | None = None) -> None:
        row = self.conn.execute("SELECT ir_path FROM glyphs WHERE glyph_id = ?", (glyph_id,)).fetchone()
        if not row:
            raise KeyError(f"Unknown glyph_id: {glyph_id}")
        ir_path = Path(row["ir_path"])
        old_bytes = ir_path.read_bytes() if ir_path.exists() else None
        if self._tx_backups and old_bytes is not None:
            self._tx_backups[-1].append((ir_path, old_bytes))
        ir = json.loads(old_bytes.decode("utf-8")) if old_bytes is not None else json.loads(ir_path.read_text(encoding="utf-8"))
        ir.setdefault("quality", {})["accepted"] = bool(accepted)
        if agent_review is not None:
            ir["quality"]["agent_review"] = agent_review
        ir_sha = atomic_write_json(ir_path, ir)
        try:
            with self._write_scope():
                self.conn.execute(
                    "UPDATE glyphs SET accepted = ?, ir_sha256 = ? WHERE glyph_id = ?",
                    (1 if accepted else 0, ir_sha, glyph_id),
                )
        except Exception:
            if self._tx_depth == 0 and old_bytes is not None:
                try:
                    tmp_r = ir_path.with_name(f".{ir_path.name}.restore.tmp")
                    tmp_r.write_bytes(old_bytes)
                    tmp_r.replace(ir_path)
                except OSError:
                    pass
            raise

    def query_glyphs(
        self,
        *,
        master_id: str | None = None,
        script: str | None = None,
        accepted: bool | None = None,
        min_confidence: float | None = None,
        grades: tuple[str, ...] | None = None,
        char: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if master_id is not None:
            clauses.append("master_id = ?")
            params.append(master_id)
        if script is not None:
            clauses.append("script = ?")
            params.append(script)
        if accepted is not None:
            clauses.append("accepted = ?")
            params.append(1 if accepted else 0)
        if min_confidence is not None:
            clauses.append("confidence >= ?")
            params.append(float(min_confidence))
        if grades:
            placeholders = ",".join("?" for _ in grades)
            clauses.append(f"provenance_grade IN ({placeholders})")
            params.extend(grades)
        if char is not None:
            clauses.append("char = ?")
            params.append(char)
        sql = "SELECT * FROM glyphs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY glyph_id"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def load_ir(self, glyph_row: dict[str, Any]) -> dict[str, Any]:
        return fast_json.loads_file(glyph_row["ir_path"])

    def load_irs_bulk(
        self,
        glyph_rows: list[dict[str, Any]],
        *,
        workers: int = 4,
        lake_dir: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Bulk-load GlyphIRs via fresh Parquet lake cache when available, else parallel fast JSON."""
        if not glyph_rows:
            return []
        cached: dict[str, dict[str, Any]] = {}
        if lake_dir is not None:
            try:
                from mogu.store.analytics import lake_is_fresh, load_glyph_irs_from_parquet, read_manifest
                # glyph_irs.parquet is a materialized snapshot of mutable IR files;
                # never serve it when the lake manifest no longer matches SQLite.
                # In Parquet-native mode lake_is_fresh checks stage tables rather
                # than the SQLite control fingerprint, so require an exact
                # ir_sha256 match before trusting cached glyph IRs.
                if lake_is_fresh(lake_dir, self.db_path):
                    m = read_manifest(lake_dir)
                    native_storage = (m.get("stage_storage") == "parquet")
                    expected_hashes = {
                        str(r["glyph_id"]): str(r.get("ir_sha256") or "")
                        for r in glyph_rows if r.get("ir_sha256")
                    }
                    cached = load_glyph_irs_from_parquet(
                        lake_dir,
                        [str(r["glyph_id"]) for r in glyph_rows],
                        expected_sha256=expected_hashes,
                        require_sha256=native_storage,
                    )
            except Exception:
                cached = {}
        if all(str(r["glyph_id"]) in cached for r in glyph_rows):
            return [cached[str(r["glyph_id"])] for r in glyph_rows]
        missing_idx = [i for i, r in enumerate(glyph_rows) if str(r["glyph_id"]) not in cached]
        if len(missing_idx) >= 16 and workers > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(missing_idx))) as pool:
                loaded_missing = list(pool.map(lambda i: fast_json.loads_file(glyph_rows[i]["ir_path"]), missing_idx))
        else:
            loaded_missing = [fast_json.loads_file(glyph_rows[i]["ir_path"]) for i in missing_idx]
        for i, doc in zip(missing_idx, loaded_missing):
            cached[str(glyph_rows[i]["glyph_id"])] = doc
        return [cached[str(r["glyph_id"])] for r in glyph_rows]

    def get_verdicts(self, glyph_id: str | None = None, role: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if glyph_id is not None:
            clauses.append("glyph_id = ?")
            params.append(glyph_id)
        if role is not None:
            clauses.append("role = ?")
            params.append(role)
        sql = "SELECT * FROM verdicts"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY created_at"
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def create_font_build(
        self,
        build_id: str,
        master_id: str,
        style: str,
        weight: str,
        ttf_path: Path,
        glyph_count: int,
        gb2312_coverage: int,
        qa_status: str,
        manifest_path: Path,
    ) -> None:
        with self._write_scope():
            self.conn.execute(
                """INSERT OR REPLACE INTO fonts
                   (build_id, master_id, style, weight, ttf_path, glyph_count, gb2312_coverage, qa_status, manifest_path, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    build_id,
                    master_id,
                    style,
                    weight,
                    str(ttf_path),
                    int(glyph_count),
                    int(gb2312_coverage),
                    qa_status,
                    str(manifest_path),
                    utc_now(),
                ),
            )


    def update_font_qa_status(self, build_id: str, qa_status: str) -> None:
        with self._write_scope():
            self.conn.execute(
                "UPDATE fonts SET qa_status = ? WHERE build_id = ?",
                (qa_status, build_id),
            )
