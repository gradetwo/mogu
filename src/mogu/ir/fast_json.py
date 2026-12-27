"""Fast JSON serialization/deserialization with automatic orjson acceleration."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

try:
    import orjson as _orjson  # type: ignore[import-not-found]
except ImportError:
    _orjson = None

HAS_ORJSON: bool = _orjson is not None


def loads(data: str | bytes | bytearray | memoryview) -> Any:
    """Parse JSON from str or bytes using orjson when available."""
    if _orjson is not None:
        return _orjson.loads(data)
    if isinstance(data, (bytes, bytearray, memoryview)):
        return json.loads(bytes(data).decode("utf-8"))
    return json.loads(data)


def loads_file(path: Path | str) -> Any:
    """Read and parse a JSON file directly from raw bytes (avoids UTF-8 intermediate decode with orjson)."""
    p = Path(path)
    if _orjson is not None:
        return _orjson.loads(p.read_bytes())
    return json.loads(p.read_text(encoding="utf-8"))


def dumps(obj: Any, *, sort_keys: bool = False) -> str:
    """Compact UTF-8 JSON string serialization."""
    if _orjson is not None:
        opt = _orjson.OPT_SORT_KEYS if sort_keys else 0
        try:
            return _orjson.dumps(obj, option=opt).decode("utf-8")
        except TypeError:
            pass
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False)


def dumps_bytes(obj: Any, *, sort_keys: bool = False) -> bytes:
    """Compact UTF-8 JSON bytes serialization."""
    if _orjson is not None:
        opt = _orjson.OPT_SORT_KEYS if sort_keys else 0
        try:
            return _orjson.dumps(obj, option=opt)
        except TypeError:
            pass
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys, allow_nan=False).encode("utf-8")
