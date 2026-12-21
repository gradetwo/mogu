"""Idempotent step cache keyed by (stage, master_id, work_id, glyph_key, fit_version, input_hash, prompt_version)."""

from __future__ import annotations

import json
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

    def get(self, key: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{key}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def put(self, key: str, result: dict[str, Any]) -> Path:
        path = self.cache_dir / f"{key}.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return path
