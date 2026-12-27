"""Idempotent step cache keyed by (stage, master_id, work_id, glyph_key, fit_version, input_hash, prompt_version)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from mogu.ir.canonical import canonical_sha256


def make_idempotency_key(
    *,
    stage: str,
    master_id: str,
    work_id: str,
    glyph_key: str,
    fit_version: str,
    input_hash: str,
    prompt_version: str = "",
) -> str:
    return canonical_sha256(
        {
            "stage": stage,
            "master_id": master_id,
            "work_id": work_id,
            "glyph_key": glyph_key,
            "fit_version": fit_version,
            "input_hash": input_hash,
            "prompt_version": prompt_version,
        }
    )


class IdempotencyCache:
    def __init__(self, cache_dir: Path) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._gc_lock = threading.Lock()
        self._writes = 0

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            path.unlink(missing_ok=True)
            return None
        except OSError:
            return None
        if not isinstance(data, dict):
            path.unlink(missing_ok=True)
            return None
        return data

    def put(self, key: str, result: dict[str, Any], *, max_entries: int = 10000) -> Path:
        path = self.cache_dir / f"{key}.json"
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(self.cache_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(result, ensure_ascii=False, separators=(",", ":")))
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        with self._gc_lock:
            self._writes = getattr(self, "_writes", 0) + 1
            should_gc = (self._writes % 250 == 0)
        if should_gc:
            with self._gc_lock:
                self.gc(max_entries=max_entries)
        return path

    def gc(self, *, max_entries: int = 10000, max_age_days: float = 30.0) -> dict[str, int]:
        """Evict expired or excess oldest cache entries."""
        if not self.cache_dir.exists():
            return {"removed_expired": 0, "removed_lru": 0, "remaining": 0}
        cutoff = time.time() - max(0.0, float(max_age_days)) * 86400.0
        entries: list[tuple[float, Path]] = []
        removed_expired = 0
        for f in self.cache_dir.glob("*.json"):
            try:
                st = f.stat()
                if max_age_days >= 0 and st.st_mtime < cutoff:
                    f.unlink(missing_ok=True)
                    removed_expired += 1
                else:
                    entries.append((st.st_mtime, f))
            except OSError:
                continue
        removed_lru = 0
        if max_entries >= 0 and len(entries) > max_entries:
            entries.sort(key=lambda item: item[0])
            excess = len(entries) - max_entries
            for _, f in entries[:excess]:
                f.unlink(missing_ok=True)
                removed_lru += 1
            entries = entries[excess:]
        return {"removed_expired": removed_expired, "removed_lru": removed_lru, "remaining": len(entries)}
