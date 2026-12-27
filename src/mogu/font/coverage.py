"""TTF coverage analysis: exact GB2312 (6,763 chars), empty glyphs, and duplicate outline checks."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

from fontTools.ttLib import TTFont


@lru_cache(maxsize=1)
def gb2312_hanzi_set() -> frozenset[str]:
    """Return the exact 6,763 Level-1 + Level-2 GB2312 Chinese characters."""
    chars: list[str] = []
    for lead in range(0xB0, 0xF8):
        for trail in range(0xA1, 0xFF):
            if lead == 0xD7 and trail >= 0xFA:
                continue
            try:
                ch = bytes([lead, trail]).decode("gb2312")
                if len(ch) == 1:
                    chars.append(ch)
            except UnicodeDecodeError:
                continue
    return frozenset(chars)


def _is_cjk(cp: int) -> bool:
    return (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x2A6DF)


def analyze_ttf_coverage(ttf_path: Path, *, font: TTFont | None = None) -> dict[str, Any]:
    """Inspect a compiled TTF for cmap coverage, GB2312 gaps, empty glyphs, and duplicate outlines."""
    owns_font = font is None
    if font is None:
        font = TTFont(str(ttf_path))
    try:
        cmap = font.getBestCmap() or {}
        glyf = font["glyf"] if "glyf" in font else None

        gb2312 = gb2312_hanzi_set()
        present_chars = {chr(cp) for cp in cmap}
        cjk_chars = {chr(cp) for cp in cmap if _is_cjk(cp)}
        gb2312_covered = gb2312 & present_chars
        gb2312_missing = sorted(gb2312 - present_chars)

        empty_glyphs: list[str] = []
        outline_hashes: dict[str, list[str]] = {}
        if glyf is not None:
            for cp, gname in cmap.items():
                if cp == 0x20:
                    continue
                g = glyf[gname]
                if g.numberOfContours == 0:
                    empty_glyphs.append(chr(cp))
                    continue
                coords, end_pts, flags = g.getCoordinates(glyf)
                hasher = hashlib.sha256()
                if hasattr(coords, "array"):
                    hasher.update(coords.array.tobytes())
                else:
                    hasher.update(repr(list(coords)).encode("ascii"))
                hasher.update(b"|")
                if hasattr(flags, "tobytes"):
                    hasher.update(flags.tobytes())
                else:
                    hasher.update(bytes(flags))
                hasher.update(b"|")
                hasher.update(repr(list(end_pts)).encode("ascii"))
                h = hasher.hexdigest()[:16]
                outline_hashes.setdefault(h, []).append(chr(cp))

        duplicate_groups = [chars for chars in outline_hashes.values() if len(chars) > 1]
    finally:
        if owns_font:
            font.close()

    return {
        "ttf_path": str(ttf_path),
        "total_codepoints": len(cmap),
        "cjk_count": len(cjk_chars),
        "gb2312_total": len(gb2312),
        "gb2312_covered": len(gb2312_covered),
        "gb2312_missing_count": len(gb2312_missing),
        "gb2312_coverage_rate": round(len(gb2312_covered) / max(1, len(gb2312)), 5),
        "gb2312_missing_sample": gb2312_missing[:100],
        "empty_glyphs": empty_glyphs,
        "duplicate_glyph_groups": duplicate_groups,
    }
