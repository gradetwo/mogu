"""Canonical script normalization, glyph_id generation, affine checks, and hashing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import math
from pathlib import Path
from typing import Any

CANONICAL_SCRIPTS = ("kai", "running", "clerical", "seal", "cursive", "shoujin")

_SCRIPT_ALIASES = {
    "kai": "kai",
    "kaishu": "kai",
    "tang_kai": "kai",
    "shoujin": "shoujin",
    "shoujinti": "shoujin",
    "running": "running",
    "xingshu": "running",
    "song_xing": "running",
    "clerical": "clerical",
    "lishu": "clerical",
    "han_li": "clerical",
    "seal": "seal",
    "zhuanshu": "seal",
    "small_seal": "seal",
    "cursive": "cursive",
    "caoshu": "cursive",
    "tang_cao": "cursive",
}


def canonical_script(script: str) -> str:
    key = str(script or "").strip().lower()
    if key not in _SCRIPT_ALIASES:
        raise ValueError(f"Unsupported script '{script}'; expected one of {sorted(_SCRIPT_ALIASES)}")
    return _SCRIPT_ALIASES[key]


def make_glyph_id(master_id: str, work_id: str, char: str, instance: int = 0) -> str:
    m = str(master_id).strip()
    w = str(work_id).strip()
    c = str(char).strip()
    if not m or not w or not c:
        raise ValueError("master_id, work_id, and char must be non-empty")
    if instance < 0:
        raise ValueError("instance must be >= 0")
    return f"{m}/{w}/{c}/{int(instance)}"


def validate_affine_invertible(matrix: list[list[float]]) -> float:
    """Validate a 2x3 or 3x3 affine matrix has finite entries and non-zero determinant."""
    if not isinstance(matrix, list) or len(matrix) not in (2, 3):
        raise ValueError("source_to_em must be a 2x3 or 3x3 matrix")
    for row in matrix:
        if not isinstance(row, list) or len(row) != 3:
            raise ValueError("Each row of source_to_em must have length 3")
        for v in row:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Non-finite entry in source_to_em: {v}")
    a, b = float(matrix[0][0]), float(matrix[0][1])
    c, d = float(matrix[1][0]), float(matrix[1][1])
    det = a * d - b * c
    if abs(det) <= 1e-9:
        raise ValueError(f"source_to_em matrix is singular (det={det})")
    return det


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    encoded = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(encoded)


def atomic_write_json(path: Path, payload: Any, *, indent: int | None = 2) -> str:
    """Atomically write JSON to disk via unique sibling temp file and return its sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=indent)
    data = text.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return sha256_bytes(data)


canonical_sha256 = sha256_json
