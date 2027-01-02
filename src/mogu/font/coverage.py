"""TTF coverage analysis: exact GB2312 (6,763 chars), empty glyphs, and duplicate outline checks."""

from __future__ import annotations

import hashlib
import unicodedata
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageFont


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
                if cp == 0x20 or chr(cp).isspace():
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


def _normalize_glyph_raster(mask: np.ndarray, *, norm_size: int = 48) -> tuple[np.ndarray | None, int | None]:
    """Return a translation/scale-invariant binary mask and 64-bit dHash for a glyph."""
    ys, xs = np.nonzero(mask > 40)
    if len(xs) == 0:
        return None, None
    crop = mask[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    inner = max(8, norm_size - 4)
    hh, ww = crop.shape[:2]
    scale = min(inner / max(1, ww), inner / max(1, hh))
    nw = max(1, int(round(ww * scale)))
    nh = max(1, int(round(hh * scale)))
    resample = getattr(Image, "Resampling", Image).BOX
    rz = np.asarray(Image.fromarray(crop.astype(np.uint8)).resize((nw, nh), resample), dtype=np.uint8)
    canvas = np.zeros((norm_size, norm_size), dtype=np.uint8)
    oy = (norm_size - nh) // 2
    ox = (norm_size - nw) // 2
    canvas[oy : oy + nh, ox : ox + nw] = rz
    binary = canvas > 40
    small = np.asarray(Image.fromarray(canvas).resize((9, 8), resample), dtype=np.uint8)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    dhash = int("".join("1" if bool(bit) else "0" for bit in bits), 2)
    return binary, dhash


def detect_near_duplicate_glyphs(
    ttf_path: Path,
    *,
    chars: list[str] | None = None,
    render_size: int = 96,
    norm_size: int = 48,
    iou_threshold: float = 0.90,
    dhash_max_distance: int = 6,
    max_pairs: int = 2000,
) -> dict[str, Any]:
    """Find visually near-duplicate glyphs that byte-exact outline checks miss.

    Each glyph is rendered through FreeType, cropped to its ink bbox, normalized
    into a centered ``norm_size`` canvas, and compared with both a 64-bit dHash
    candidate filter and mask IoU.  This catches duplicated/stolen source glyphs
    (e.g. 藁/槁, 仿/彷) as well as 2-UPM duplicate nudges that remain identical
    after raster normalization.  Returns a release-gate friendly report.
    """
    tt = TTFont(str(ttf_path))
    try:
        cmap = tt.getBestCmap() or {}
    finally:
        tt.close()
    if chars is None:
        chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20 and not chr(cp).isspace()]
    else:
        chars = [ch for ch in chars if ch and len(ch) == 1 and ord(ch) in cmap]

    fnt = ImageFont.truetype(str(ttf_path), size=int(render_size))
    kept_chars: list[str] = []
    masks: list[np.ndarray] = []
    dhashes: list[int] = []
    exact_buckets: dict[str, list[str]] = defaultdict(list)
    for ch in chars:
        try:
            try:
                m = fnt.getmask(ch, mode="L")
            except TypeError:
                m = fnt.getmask(ch)
            w, h = m.size
            if w <= 0 or h <= 0:
                continue
            raw = np.frombuffer(bytes(m), dtype=np.uint8)
            if raw.size == w * h:
                arr = raw.reshape(h, w)
            else:
                arr = np.asarray(m, dtype=np.uint8).reshape(h, w)
        except Exception:  # noqa: BLE001 - skip unrenderable codepoints, gate reports rest
            continue
        binary, dh = _normalize_glyph_raster(arr, norm_size=norm_size)
        if binary is None or dh is None:
            continue
        kept_chars.append(ch)
        masks.append(binary)
        dhashes.append(int(dh))
        exact_buckets[hashlib.md5(binary.tobytes()).hexdigest()[:16]].append(ch)
    exact_groups = sorted((sorted(v) for v in exact_buckets.values() if len(v) > 1))

    buckets: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i, dh in enumerate(dhashes):
        for k in range(4):
            buckets[(k, (dh >> (16 * k)) & 0xFFFF)].add(i)
    checked: set[tuple[int, int]] = set()
    pairs: list[dict[str, Any]] = []
    truncated = False
    for bucket in buckets.values():
        ids = sorted(bucket)
        if len(ids) < 2:
            continue
        for a_pos in range(len(ids)):
            i = ids[a_pos]
            for b_pos in range(a_pos + 1, len(ids)):
                j = ids[b_pos]
                if (i, j) in checked:
                    continue
                checked.add((i, j))
                # Half-width/full-width pairs (e.g. '|'/'｜', '{'/'｛') are legitimate
                # typographic width variants, not duplicated source glyphs.
                if unicodedata.normalize("NFKC", kept_chars[i]).replace("\u301c", "~") == unicodedata.normalize("NFKC", kept_chars[j]).replace("\u301c", "~"):
                    continue
                dist = int(dhashes[i] ^ dhashes[j]).bit_count()
                if dist > dhash_max_distance:
                    continue
                inter = int(np.logical_and(masks[i], masks[j]).sum())
                union = int(np.logical_or(masks[i], masks[j]).sum())
                iou = inter / max(1, union)
                if iou >= iou_threshold:
                    if len(pairs) >= max_pairs:
                        truncated = True
                        break
                    pairs.append(
                        {
                            "chars": [kept_chars[i], kept_chars[j]],
                            "iou": round(float(iou), 4),
                            "dhash_distance": dist,
                        }
                    )
            if truncated:
                break
        if truncated:
            break
    pairs.sort(key=lambda p: (-float(p["iou"]), p["chars"]))
    return {
        "ttf_path": str(ttf_path),
        "checked_count": len(kept_chars),
        "iou_threshold": iou_threshold,
        "exact_groups": exact_groups,
        "near_duplicate_pairs": pairs,
        "truncated": truncated,
    }
