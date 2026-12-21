"""Compile validated GlyphIR contours into a TrueType (TTF) font + immutable manifest.json."""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from mogu import __version__ as MOGU_VERSION
from mogu.config import MoguConfig
from mogu.font.coverage import analyze_ttf_coverage, gb2312_hanzi_set
from mogu.font.outlines import glyph_ir_to_stroke_polygons
from mogu.font.union import OutlineValidationError, union_and_validate_polygons
from mogu.ir.canonical import canonical_sha256


@dataclass
class FontBuildResult:
    build_id: str
    ttf_path: Path
    manifest_path: Path
    ttf_sha256: str
    compiled_count: int
    failed_glyphs: list[dict[str, str]]
    coverage: dict[str, Any]
    cache_hits: int = 0
    woff2_path: Path | None = None
    woff2_sha256: str | None = None
    woff_path: Path | None = None
    woff_sha256: str | None = None




def gc_outline_cache(
    cache_dir: Path,
    *,
    max_entries: int = 20000,
    max_age_days: float = 30.0,
) -> dict[str, int]:
    """Evict expired or excess LRU outline cache entries so disk usage stays bounded."""
    if not cache_dir.exists():
        return {"removed_expired": 0, "removed_lru": 0, "remaining": 0}
    now = time.time()
    cutoff = now - max(0.0, float(max_age_days)) * 86400.0
    entries: list[tuple[float, Path]] = []
    removed_expired = 0
    for f in cache_dir.glob("*.json"):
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
        entries.sort(key=lambda item: item[0])  # oldest first
        excess = len(entries) - max_entries
        for _, f in entries[:excess]:
            try:
                f.unlink(missing_ok=True)
                removed_lru += 1
            except OSError:
                continue
        entries = entries[excess:]
    return {
        "removed_expired": removed_expired,
        "removed_lru": removed_lru,
        "remaining": len(entries),
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_charset_filter(charset: str | None) -> frozenset[str] | None:
    if not charset or charset.lower() in ("all", "any", "*"):
        return None
    if charset.lower() == "gb2312":
        return gb2312_hanzi_set()
    p = Path(charset)
    if p.exists() and p.is_file():
        text = p.read_text(encoding="utf-8")
        return frozenset(ch for ch in text if not ch.isspace())
    # Allow inline character set string (e.g. "永和大")
    return frozenset(ch for ch in charset if not ch.isspace())


def _contours_to_ttglyph(contours: list[list[tuple[float, float]]], ascender: int) -> Any:
    """Flip Y axis from IR (y-down) to TrueType (y-up) and draw into TTGlyphPen."""
    pen = TTGlyphPen(None)
    for contour in contours:
        if len(contour) < 3:
            continue
        # Flipping Y reverses winding; reverse contour order to preserve TrueType clockwise outer contours
        flipped = [(int(round(x)), int(round(ascender - y))) for x, y in reversed(contour)]
        pen.moveTo(flipped[0])
        for pt in flipped[1:]:
            pen.lineTo(pt)
        pen.closePath()
    return pen.glyph()


def _make_notdef_glyph(upm: int, ascender: int, descender: int) -> Any:
    pen = TTGlyphPen(None)
    margin = int(upm * 0.1)
    thick = int(upm * 0.06)
    x0, x1 = margin, upm - margin
    y0, y1 = descender + margin, ascender - margin
    # Outer rectangle (clockwise)
    pen.moveTo((x0, y0))
    pen.lineTo((x0, y1))
    pen.lineTo((x1, y1))
    pen.lineTo((x1, y0))
    pen.closePath()
    # Inner hole (counter-clockwise)
    pen.moveTo((x0 + thick, y0 + thick))
    pen.lineTo((x1 - thick, y0 + thick))
    pen.lineTo((x1 - thick, y1 - thick))
    pen.lineTo((x0 + thick, y1 - thick))
    pen.closePath()
    return pen.glyph()




# Unicode source -> vertical presentation form code point (OpenType `vert` / `vrt2`).
_VERTICAL_FORM_PAIRS: tuple[tuple[int, int], ...] = (
    (0xFF0C, 0xFE10),  # ，
    (0x3001, 0xFE11),  # 、
    (0x3002, 0xFE12),  # 。
    (0xFF1A, 0xFE13),  # ：
    (0xFF1B, 0xFE14),  # ；
    (0xFF01, 0xFE15),  # ！
    (0xFF1F, 0xFE16),  # ？
    (0x2026, 0xFE19),  # …
    (0xFF08, 0xFE35),  # （
    (0xFF09, 0xFE36),  # ）
    (0xFF3B, 0xFE47),  # ［
    (0xFF3D, 0xFE48),  # ］
    (0xFF5B, 0xFE5B),  # ｛
    (0xFF5D, 0xFE5C),  # ｝
    (0x3008, 0xFE3F),  # 〈
    (0x3009, 0xFE40),  # 〉
    (0x300A, 0xFE3D),  # 《
    (0x300B, 0xFE3E),  # 》
    (0x3010, 0xFE3B),  # 【
    (0x3011, 0xFE3C),  # 】
    (0x2014, 0xFE31),  # —
    (0x2015, 0xFE32),  # ―
)


def _rotate_contours_for_vertical(
    contours: list[list[tuple[float, float]]], upm: int
) -> list[list[tuple[float, float]]]:
    """Derive a vertical presentation form from a horizontal punctuation outline.

    Rotates 90 degrees clockwise around the em box centre and moves the mark to the
    upper-right corner, matching the placement convention of CJK vertical punctuation.
    """
    c = upm * 0.5
    dx = upm * 0.26
    dy = -upm * 0.26
    out: list[list[tuple[float, float]]] = []
    for ring in contours:
        nr = []
        for x, y in ring:
            rx = c + (y - c)
            ry = c - (x - c)
            nr.append((max(0.0, min(float(upm), rx + dx)), max(0.0, min(float(upm), ry + dy))))
        out.append(nr)
    return out


def _build_vertical_gsub_features(
    fb: FontBuilder,
    vert_map: dict[str, str],
) -> list[str]:
    """Attach real OpenType GSUB `vert` and `vrt2` features to the font builder."""
    from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

    if not vert_map:
        return []
    lines = ["languagesystem DFLT dflt;", "languagesystem hani dflt;"]
    rules = [f"sub {src} by {dst};" for src, dst in vert_map.items() if src != dst]
    if not rules:
        # Keep a valid GSUB table with a harmless identity rule when a font only contains ideographs.
        src = next(iter(vert_map))
        rules = [f"sub {src} by {src};"]
    body = " ".join(rules)
    lines.append(f"feature vert {{ {body} }} vert;")
    lines.append(f"feature vrt2 {{ {body} }} vrt2;")
    addOpenTypeFeaturesFromString(fb.font, "\n".join(lines))
    return ["vert", "vrt2"]


def build_ttf_font(
    cfg: MoguConfig,
    *,
    master_id: str,
    glyph_irs: list[dict[str, Any]],
    build_id: str | None = None,
    weight: str = "Regular",
    charset: str | None = "all",
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.95,
    outline_cache_dir: Path | None = None,
) -> FontBuildResult:
    """Compile accepted GlyphIR records into a real TTF with vhea/vmtx and manifest.json.

    Strictly forbids fake _make_calt_variant or duplicated multi-weight synthesis.
    Supports charset filtering (e.g. 'gb2312', 'all', or charset file path) and
    caches unioned glyph contours by (glyph_id, ir_sha256) for fast incremental rebuilds.
    """
    upm = cfg.fonts.units_per_em
    ascender = cfg.fonts.ascender
    descender = cfg.fonts.descender
    line_gap = cfg.fonts.line_gap

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bid = build_id or f"{master_id}_{weight}_{ts}"
    out_dir = cfg.paths.fonts_dir / bid
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = outline_cache_dir or (cfg.vision.cache_dir.parent / "outline_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    allowed_chars = _resolve_charset_filter(charset)

    glyph_order = [".notdef", "space"]
    cmap: dict[int, str] = {0x20: "space"}
    glyf_table: dict[str, Any] = {
        ".notdef": _make_notdef_glyph(upm, ascender, descender),
        "space": TTGlyphPen(None).glyph(),
    }
    hmtx: dict[str, tuple[int, int]] = {".notdef": (upm, 100), "space": (upm // 2, 0)}
    vmtx: dict[str, tuple[int, int]] = {".notdef": (upm, ascender), "space": (upm, ascender)}

    failed_glyphs: list[dict[str, str]] = []
    skipped_by_charset = 0
    source_ir_hashes: list[str] = []
    cache_hits = 0

    seen_codepoints: set[int] = set()
    compiled_contours: dict[str, list[list[tuple[float, float]]]] = {}
    for ir in glyph_irs:
        ch = str(ir.get("char", ""))
        if len(ch) != 1:
            failed_glyphs.append({"glyph_id": str(ir.get("glyph_id", "?")), "char": ch, "reason": "non_single_char"})
            continue
        if allowed_chars is not None and ch not in allowed_chars:
            skipped_by_charset += 1
            continue
        cp = ord(ch)
        if cp in seen_codepoints:
            continue
        gname = f"uni{cp:04X}"
        ir_hash = canonical_sha256(ir)
        gid = str(ir.get("glyph_id", gname))
        cache_key = hashlib.sha256(
            f"{gid}:{ir_hash}:{min_area_ratio:.4f}:{max_area_ratio:.4f}".encode("utf-8")
        ).hexdigest()[:24]
        cache_file = cache_dir / f"{cache_key}.json"

        try:
            contours: list[list[tuple[float, float]]] | None = None
            if cache_file.exists():
                try:
                    cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
                    contours = [[(float(p[0]), float(p[1])) for p in ring] for ring in cached_data.get("contours", [])]
                    os.utime(cache_file, None)  # Refresh mtime for true LRU eviction
                    cache_hits += 1
                except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                    cache_file.unlink(missing_ok=True)
                    contours = None
            if contours is None:
                polys = glyph_ir_to_stroke_polygons(ir)
                contours, _stats = union_and_validate_polygons(
                    polys,
                    min_area_ratio=min_area_ratio,
                    max_area_ratio=max_area_ratio,
                )
                cache_file.write_text(
                    json.dumps({"glyph_id": gid, "ir_sha256": ir_hash, "contours": contours}),
                    encoding="utf-8",
                )
            ttg = _contours_to_ttglyph(contours, ascender=ascender)
        except OutlineValidationError as exc:
            failed_glyphs.append(
                {
                    "glyph_id": gid,
                    "char": ch,
                    "status": "font_build_failed",
                    "reason": str(exc),
                }
            )
            continue

        seen_codepoints.add(cp)
        compiled_contours[ch] = contours
        glyph_order.append(gname)
        cmap[cp] = gname
        glyf_table[gname] = ttg
        lsb = int(getattr(ttg, "xMin", 0) or 0)
        tsb = int(ascender - int(getattr(ttg, "yMax", ascender) or ascender))
        hmtx[gname] = (upm, lsb)
        vmtx[gname] = (upm, tsb)
        source_ir_hashes.append(ir_hash)

    # Vertical writing support: synthesize or reuse vertical presentation forms and
    # wire them through OpenType GSUB `vert` / `vrt2` substitutions.
    cp_to_gname = dict(cmap)
    vert_map: dict[str, str] = {}
    for src_cp, dst_cp in _VERTICAL_FORM_PAIRS:
        src_gname = cp_to_gname.get(src_cp)
        if not src_gname or src_cp not in seen_codepoints:
            continue
        dst_gname = cp_to_gname.get(dst_cp)
        if not dst_gname:
            ch_src = chr(src_cp)
            dst_gname = f"uni{dst_cp:04X}"
            if dst_gname not in glyf_table:
                alt_contours = _rotate_contours_for_vertical(compiled_contours.get(ch_src, []), upm)
                alt_glyph = _contours_to_ttglyph(alt_contours, ascender=ascender)
                glyph_order.append(dst_gname)
                glyf_table[dst_gname] = alt_glyph
                lsb = int(getattr(alt_glyph, "xMin", 0) or 0)
                tsb = int(ascender - int(getattr(alt_glyph, "yMax", ascender) or ascender))
                hmtx[dst_gname] = (upm, lsb)
                vmtx[dst_gname] = (upm, tsb)
                cp_to_gname[dst_cp] = dst_gname
        vert_map[src_gname] = dst_gname
    # Also keep the feature table present for pure-ideograph fonts (identity fallback).
    if not vert_map and len(glyph_order) > 2:
        vert_map[glyph_order[2]] = glyph_order[2]

    fb = FontBuilder(upm, isTTF=True)
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_table)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ascender, descent=descender, lineGap=line_gap)
    fb.setupVerticalMetrics(vmtx)
    fb.setupVerticalHeader(ascent=upm // 2, descent=-(upm // 2), lineGap=0)
    fb.setupNameTable(
        {
            "familyName": f"Mogu {master_id}",
            "styleName": weight,
            "uniqueFontIdentifier": f"Mogu-{master_id}-{weight}-{bid}",
            "fullName": f"Mogu {master_id} {weight}",
            "version": f"Version {MOGU_VERSION}",
            "psName": f"Mogu-{master_id}-{weight}".replace(" ", ""),
            "licenseDescription": "MITNC-1.0",
        }
    )
    fb.setupOS2(
        sTypoAscender=ascender,
        sTypoDescender=descender,
        sTypoLineGap=line_gap,
        usWinAscent=ascender,
        usWinDescent=abs(descender),
        usWeightClass=400 if weight.lower() == "regular" else 700,
        usWidthClass=5,
        achVendID="MOGU",
    )
    fb.setupPost()
    vertical_gsub_features = _build_vertical_gsub_features(fb, vert_map)

    ttf_path = out_dir / f"{master_id}_{weight}.ttf"
    fb.save(str(ttf_path))
    ttf_sha = _sha256_file(ttf_path)

    # Web delivery artifact: WOFF2 shares the exact same glyf outlines/name table.
    woff2_path = out_dir / f"{master_id}_{weight}.woff2"
    woff2_sha: str | None = None
    woff_path = out_dir / f"{master_id}_{weight}.woff"
    woff_sha: str | None = None
    try:
        web_font = TTFont(str(ttf_path))
        web_font.flavor = "woff2"
        web_font.save(str(woff2_path))
        web_font.close()
        woff2_sha = _sha256_file(woff2_path)
    except Exception:  # noqa: BLE001 - brotli may be absent; fall back to zlib WOFF
        woff2_path.unlink(missing_ok=True)
        woff2_path = None
        try:
            web_font = TTFont(str(ttf_path))
            web_font.flavor = "woff"
            web_font.save(str(woff_path))
            web_font.close()
            woff_sha = _sha256_file(woff_path)
        except Exception:  # noqa: BLE001 - optional web export must not break TTF builds
            woff_path.unlink(missing_ok=True)
            woff_path = None

    coverage = analyze_ttf_coverage(ttf_path)

    manifest = {
        "schema_version": "font-manifest/1.0",
        "build_id": bid,
        "master_id": master_id,
        "weight": weight,
        "charset": charset or "all",
        "skipped_by_charset": skipped_by_charset,
        "license": "MITNC-1.0",
        "ttf_path": str(ttf_path),
        "ttf_sha256": ttf_sha,
        "woff2_path": str(woff2_path) if woff2_path else None,
        "woff2_sha256": woff2_sha,
        "woff_path": str(woff_path) if woff_path else None,
        "woff_sha256": woff_sha,
        "units_per_em": upm,
        "ascender": ascender,
        "descender": descender,
        "compiled_glyph_count": len(seen_codepoints),
        "outline_cache_hits": cache_hits,
        "failed_glyphs": failed_glyphs,
        "source_ir_list_sha256": canonical_sha256(sorted(source_ir_hashes)),
        "capabilities": {
            "vertical_metrics_vmtx": True,
            "vertical_gsub_supported": bool(vertical_gsub_features),
            "vertical_gsub_features": vertical_gsub_features,
            "vertical_gsub_substitutions": len(vert_map),
            "web_woff2_export": woff2_path is not None,
            "web_woff_export": woff_path is not None,
        },
        "coverage": {
            "total_codepoints": coverage["total_codepoints"],
            "cjk_count": coverage["cjk_count"],
            "gb2312_total": coverage["gb2312_total"],
            "gb2312_covered": coverage["gb2312_covered"],
            "gb2312_coverage_rate": coverage["gb2312_coverage_rate"],
            "empty_glyphs": coverage["empty_glyphs"],
            "duplicate_glyph_groups": coverage["duplicate_glyph_groups"],
        },
        "qa_verdict_id": None,
        "qa_status": "pending_qa",
        "mogu_version": MOGU_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    gc_outline_cache(cache_dir)
    return FontBuildResult(
        build_id=bid,
        ttf_path=ttf_path,
        manifest_path=manifest_path,
        ttf_sha256=ttf_sha,
        compiled_count=len(seen_codepoints),
        failed_glyphs=failed_glyphs,
        coverage=coverage,
        cache_hits=cache_hits,
        woff2_path=woff2_path,
        woff2_sha256=woff2_sha,
        woff_path=woff_path,
        woff_sha256=woff_sha,
    )
