"""Human review queue (review_queue.jsonl) and human verdict writeback."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    msvcrt = None  # type: ignore[assignment]

from mogu.store.repository import Repository

_QUEUE_LOCKS_GUARD = threading.Lock()
_QUEUE_LOCKS: dict[str, threading.Lock] = {}


def _get_queue_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _QUEUE_LOCKS_GUARD:
        lock = _QUEUE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _QUEUE_LOCKS[key] = lock
        return lock


class HumanReviewQueue:
    def __init__(self, queue_path: Path) -> None:
        self.queue_path = queue_path
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = _get_queue_lock(self.queue_path)
        self._lock_file = self.queue_path.with_name(f".{self.queue_path.name}.lock")

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Acquire both intra-process threading lock and cross-process file lock (POSIX/Windows)."""
        with self._lock:
            if fcntl is not None:
                with self._lock_file.open("a+", encoding="utf-8") as lfh:
                    fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
                    try:
                        yield
                    finally:
                        fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
                return
            if msvcrt is not None:
                with self._lock_file.open("a+b") as lfh:
                    lfh.seek(0, os.SEEK_END)
                    if lfh.tell() == 0:
                        lfh.write(b"0")
                        lfh.flush()
                    lfh.seek(0)
                    while True:
                        try:
                            msvcrt.locking(lfh.fileno(), msvcrt.LK_NBLCK, 1)
                            break
                        except OSError:
                            time.sleep(0.02)
                    try:
                        yield
                    finally:
                        lfh.seek(0)
                        msvcrt.locking(lfh.fileno(), msvcrt.LK_UNLCK, 1)
                return
            # Last-resort fallback: intra-process lock only (platform lacks both file-lock APIs).
            yield

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        items: list[dict[str, Any]] = []
        with self.queue_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return items

    def _write_all(self, items: list[dict[str, Any]]) -> None:
        fd, tmp_name = tempfile.mkstemp(dir=str(self.queue_path.parent), prefix=".queue_", suffix=".jsonl")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                for item in items:
                    fh.write(json.dumps(item, ensure_ascii=False) + "\n")
            os.replace(tmp_name, self.queue_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    @staticmethod
    def _reason_code(reason: str, metadata: dict[str, Any] | None) -> str:
        meta = metadata or {}
        code = str(meta.get("reason_code") or meta.get("item_type") or "").strip()
        return code or reason.strip()

    def enqueue(
        self,
        *,
        glyph_id: str,
        reason: str,
        evidence_paths: list[str],
        agent_verdict_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        meta = dict(metadata or {})
        rcode = self._reason_code(reason, meta)
        meta.setdefault("reason_code", rcode)
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._locked():
            items = self._read_all()
            for existing in items:
                if existing.get("status") != "pending":
                    continue
                if existing.get("glyph_id") != glyph_id:
                    continue
                ex_code = self._reason_code(str(existing.get("reason") or ""), existing.get("metadata") if isinstance(existing.get("metadata"), dict) else None)
                if ex_code == rcode:
                    # Idempotent dedup: merge evidence_paths & latest metadata in place
                    merged_ev = list(dict.fromkeys([*(existing.get("evidence_paths") or []), *evidence_paths]))
                    existing["evidence_paths"] = merged_ev
                    existing["reason"] = reason
                    if agent_verdict_id is not None:
                        existing["agent_verdict_id"] = agent_verdict_id
                    ex_meta = dict(existing.get("metadata") or {})
                    ex_meta.update(meta)
                    existing["metadata"] = ex_meta
                    existing["updated_at"] = now_iso
                    existing["duplicate_count"] = int(existing.get("duplicate_count") or 0) + 1
                    self._write_all(items)
                    return existing
            item = {
                "item_id": f"rev_{uuid.uuid4().hex[:10]}",
                "glyph_id": glyph_id,
                "reason": reason,
                "reason_code": rcode,
                "evidence_paths": list(dict.fromkeys(evidence_paths)),
                "agent_verdict_id": agent_verdict_id,
                "metadata": meta,
                "status": "pending",
                "human_verdict": None,
                "human_note": "",
                "created_at": now_iso,
                "resolved_at": None,
            }
            items.append(item)
            self._write_all(items)
            return item

    def list_items(self, *, status: str | None = "pending") -> list[dict[str, Any]]:
        with self._locked():
            items = self._read_all()
        if status is None:
            return items
        return [i for i in items if i.get("status") == status]

    def retry(self, item_id: str, *, note: str = "") -> dict[str, Any]:
        """Re-open a resolved queue item for another review/processing pass."""
        with self._locked():
            items = self._read_all()
            target: dict[str, Any] | None = None
            for item in items:
                if item.get("item_id") == item_id:
                    item["status"] = "pending"
                    item["human_verdict"] = None
                    item["resolved_at"] = None
                    item["retry_count"] = int(item.get("retry_count") or 0) + 1
                    if note:
                        item["human_note"] = note
                    target = item
                    break
            if target is None:
                raise KeyError(f"Review queue item not found: {item_id}")
            self._write_all(items)
        return target

    def apply_human_verdict(
        self,
        item_id: str,
        *,
        verdict: str,
        note: str = "",
        repo: Repository | None = None,
    ) -> dict[str, Any]:
        if verdict not in ("pass", "reject", "revise"):
            raise ValueError(f"Invalid human verdict: {verdict!r}")
        with self._locked():
            items = self._read_all()
            target: dict[str, Any] | None = None
            for item in items:
                if item.get("item_id") == item_id:
                    target = item
                    break
            if target is None:
                raise KeyError(f"Review queue item not found: {item_id}")

            # Apply repository writeback BEFORE marking the queue item resolved.
            # If the repo write fails, the queue stays pending and can be retried safely.
            verdict_doc = None
            if repo is not None:
                verdict_doc = {
                    "schema_version": "agent-verdict/1.0",
                    "verdict_id": f"vh_{uuid.uuid4().hex[:12]}",
                    "role": "human",
                    "task": {"glyph_id": target["glyph_id"], "round": 1, "review_item_id": item_id},
                    "inputs": {"panel_sha256": "human_review", "evidence_paths": target.get("evidence_paths", []), "model": "human", "prompt_version": "human_1.0"},
                    "checklist": {},
                    "hard_veto": [] if verdict == "pass" else ["human_rejected"],
                    "verdict": verdict,
                    "scores": {"overall": 100.0 if verdict == "pass" else 0.0},
                    "defects": [],
                    "needs_human": False,
                    "confidence": 1.0,
                    "rationale": note or f"Human review decision: {verdict}",
                }
                repo.set_verdict(verdict_doc)
                if verdict == "pass":
                    repo.mark_accepted(target["glyph_id"], True, agent_review=verdict_doc)
                elif verdict == "reject":
                    repo.mark_accepted(target["glyph_id"], False, agent_review=verdict_doc)

            target["status"] = "resolved"
            target["human_verdict"] = verdict
            target["human_note"] = note
            target["resolved_at"] = datetime.now(timezone.utc).isoformat()
            if verdict_doc is not None:
                target["verdict_id"] = verdict_doc["verdict_id"]
            self._write_all(items)

        return target
