"""Compile validated GlyphIR contours into a TrueType (TTF) font + immutable manifest.json."""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pickle
import tempfile
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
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
    glyph = pen.glyph()
    if getattr(glyph, "numberOfContours", 0) > 0:
        glyph.recalcBounds(None)
    return glyph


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
    glyph = pen.glyph()
    if getattr(glyph, "numberOfContours", 0) > 0:
        glyph.recalcBounds(None)
    return glyph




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
    (0x300C, 0xFE41),  # 「
    (0x300D, 0xFE42),  # 」
    (0x300E, 0xFE43),  # 『
    (0x300F, 0xFE44),  # 』
    (0x3010, 0xFE3B),  # 【
    (0x3011, 0xFE3C),  # 】
    (0x2014, 0xFE31),  # —
    (0x2015, 0xFE32),  # ―
)

# CJK punctuation that stays upright and shifts toward upper-right in vertical typesetting
_VERTICAL_UPRIGHT_UPPER_RIGHT: frozenset[int] = frozenset({0xFF0C, 0x3001, 0x3002})
# CJK punctuation that stays upright and centered in vertical typesetting (never rotated sideways)
_VERTICAL_UPRIGHT_CENTERED: frozenset[int] = frozenset({0xFF1A, 0xFF1B, 0xFF01, 0xFF1F})


def _rotate_contours_for_vertical(
    contours: list[list[tuple[float, float]]], upm: int, src_cp: int | None = None
) -> list[list[tuple[float, float]]]:
    """Derive a typographically accurate vertical presentation form in IR y-down coordinates.

    - Commas / ideographic stops (，、。): stay upright, shifted to upper-right quadrant.
    - Colons / semicolons / exclamation / question (：；！？): stay upright, centered.
    - Brackets, quotes, dashes, ellipsis (（）「」『』《》【】—―…): rotate 90° clockwise
      around the em-box center: (x, y) -> (c - (y - c), c + (x - c)) in y-down space.
    """
    if not contours:
        return []
    all_pts = [pt for ring in contours for pt in ring]
    if not all_pts:
        return []
    xs = [p[0] for p in all_pts]
    ys = [p[1] for p in all_pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    c = upm * 0.5

    if src_cp in _VERTICAL_UPRIGHT_UPPER_RIGHT:
        target_cx = upm * 0.74
        target_cy = upm * 0.24
        dx, dy = target_cx - cx, target_cy - cy
        return [
            [(max(0.0, min(float(upm), x + dx)), max(0.0, min(float(upm), y + dy))) for x, y in ring]
            for ring in contours
        ]
    if src_cp in _VERTICAL_UPRIGHT_CENTERED:
        dx, dy = c - cx, c - cy
        return [
            [(max(0.0, min(float(upm), x + dx)), max(0.0, min(float(upm), y + dy))) for x, y in ring]
            for ring in contours
        ]

    # Rotate 90 degrees clockwise in IR y-down space around (cx, cy), then center in em box
    out: list[list[tuple[float, float]]] = []
    for ring in contours:
        nr = []
        for x, y in ring:
            rx = c - (y - cy)
            ry = c + (x - cx)
            nr.append((max(0.0, min(float(upm), rx)), max(0.0, min(float(upm), ry))))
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



def _compile_outline_worker(
    args: tuple[dict[str, Any], str, str, str, float, float],
) -> tuple[list[list[tuple[float, float]]] | None, str | None]:
    """Top-level picklable worker for multi-process cold glyph outline compilation."""
    ir_doc, gid_val, ir_hash_val, cfile_str, eff_min_area, max_area = args
    cfile = Path(cfile_str)
    try:
        polys = glyph_ir_to_stroke_polygons(ir_doc)
        ctrs, _stats = union_and_validate_polygons(
            polys,
            min_area_ratio=eff_min_area,
            max_area_ratio=max_area,
        )
        payload = json.dumps({"glyph_id": gid_val, "ir_sha256": ir_hash_val, "contours": ctrs})
        fd, tmp_name = tempfile.mkstemp(dir=str(cfile.parent), prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(payload)
            os.replace(tmp_name, cfile)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return ctrs, None
    except OutlineValidationError as exc:
        return None, str(exc)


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

    def _effective_min_area(ch_val: str) -> float:
        # CJK punctuation and symbols (、，。：；·—) legitimately occupy 0.3%–0.9% of the em box.
        cat = unicodedata.category(ch_val) if len(ch_val) == 1 else ""
        if cat.startswith(("P", "S")):
            return min(min_area_ratio, 0.002)
        return min_area_ratio

    def _compile_outline(
        ir_doc: dict[str, Any], ch_val: str, gid_val: str, ir_hash_val: str, cfile: Path
    ) -> tuple[list[list[tuple[float, float]]] | None, str | None]:
        try:
            polys = glyph_ir_to_stroke_polygons(ir_doc)
            ctrs, _stats = union_and_validate_polygons(
                polys,
                min_area_ratio=_effective_min_area(ch_val),
                max_area_ratio=max_area_ratio,
            )
            payload = json.dumps({"glyph_id": gid_val, "ir_sha256": ir_hash_val, "contours": ctrs})
            fd, tmp_name = tempfile.mkstemp(dir=str(cache_dir), prefix=".tmp_", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp_name, cfile)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
            return ctrs, None
        except OutlineValidationError as exc:
            return None, str(exc)

    def _make_entry(ir_doc: dict[str, Any], ch_val: str, cp_val: int) -> dict[str, Any]:
        gname_val = f"uni{cp_val:04X}"
        ir_hash_val = canonical_sha256(ir_doc)
        gid_val = str(ir_doc.get("glyph_id", gname_val))
        cache_key_val = hashlib.sha256(
            f"v2:{gid_val}:{ir_hash_val}:{_effective_min_area(ch_val):.4f}:{max_area_ratio:.4f}".encode("utf-8")
        ).hexdigest()[:24]
        return {
            "ir": ir_doc,
            "char": ch_val,
            "cp": cp_val,
            "gname": gname_val,
            "gid": gid_val,
            "ir_hash": ir_hash_val,
            "cache_file": cache_dir / f"{cache_key_val}.json",
            "contours": None,
            "error": None,
        }

    primary_entries: list[dict[str, Any]] = []
    primary_cps: set[int] = set()
    fallback_by_cp: dict[int, list[dict[str, Any]]] = {}
    for ir in glyph_irs:
        ch = str(ir.get("char", ""))
        if len(ch) != 1:
            failed_glyphs.append({"glyph_id": str(ir.get("glyph_id", "?")), "char": ch, "reason": "non_single_char"})
            continue
        if allowed_chars is not None and ch not in allowed_chars:
            skipped_by_charset += 1
            continue
        cp = ord(ch)
        entry = _make_entry(ir, ch, cp)
        if cp not in primary_cps:
            primary_cps.add(cp)
            primary_entries.append(entry)
        else:
            fallback_by_cp.setdefault(cp, []).append(entry)

    cold_entries: list[dict[str, Any]] = []
    for entry in primary_entries:
        cfile: Path = entry["cache_file"]
        if cfile.exists():
            try:
                cached_data = json.loads(cfile.read_text(encoding="utf-8"))
                entry["contours"] = [
                    [(float(p[0]), float(p[1])) for p in ring] for ring in cached_data.get("contours", [])
                ]
                os.utime(cfile, None)  # Refresh mtime for true LRU eviction
                cache_hits += 1
                continue
            except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                cfile.unlink(missing_ok=True)
        cold_entries.append(entry)

    if len(cold_entries) >= 32:
        workers = min(4, os.cpu_count() or 2, max(1, len(cold_entries) // 16))
        worker_args = [
            (e["ir"], e["gid"], e["ir_hash"], str(e["cache_file"]), _effective_min_area(e["char"]), max_area_ratio)
            for e in cold_entries
        ]
        try:
            mp_ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx) as pool:
                results = list(pool.map(_compile_outline_worker, worker_args, chunksize=8))
            for entry, (ctrs, err) in zip(cold_entries, results):
                entry["contours"] = ctrs
                entry["error"] = err
        except (BrokenProcessPool, pickle.PicklingError, TypeError, AttributeError, OSError, PermissionError, RuntimeError):
            for entry in cold_entries:
                ctrs, err = _compile_outline(entry["ir"], entry["char"], entry["gid"], entry["ir_hash"], entry["cache_file"])
                entry["contours"] = ctrs
                entry["error"] = err
    else:
        for entry in cold_entries:
            ctrs, err = _compile_outline(entry["ir"], entry["char"], entry["gid"], entry["ir_hash"], entry["cache_file"])
            entry["contours"] = ctrs
            entry["error"] = err

    seen_codepoints: set[int] = set()
    compiled_contours: dict[str, list[list[tuple[float, float]]]] = {}
    for entry in primary_entries:
        candidates = [entry] + fallback_by_cp.get(entry["cp"], [])
        for cand_idx, cand in enumerate(candidates):
            contours = cand["contours"]
            err = cand["error"]
            if cand_idx > 0:
                cfile = cand["cache_file"]
                if cfile.exists():
                    try:
                        cached_data = json.loads(cfile.read_text(encoding="utf-8"))
                        contours = [
                            [(float(p[0]), float(p[1])) for p in ring] for ring in cached_data.get("contours", [])
                        ]
                        os.utime(cfile, None)
                        cache_hits += 1
                    except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                        cfile.unlink(missing_ok=True)
                        contours = None
                if contours is None:
                    contours, err = _compile_outline(cand["ir"], cand["char"], cand["gid"], cand["ir_hash"], cfile)
            if err is not None or contours is None:
                failed_glyphs.append(
                    {
                        "glyph_id": cand["gid"],
                        "char": cand["char"],
                        "status": "font_build_failed",
                        "reason": err or "outline_compile_failed",
                    }
                )
                continue
            try:
                ttg = _contours_to_ttglyph(contours, ascender=ascender)
            except OutlineValidationError as exc:
                failed_glyphs.append(
                    {
                        "glyph_id": cand["gid"],
                        "char": cand["char"],
                        "status": "font_build_failed",
                        "reason": str(exc),
                    }
                )
                continue

            cp = cand["cp"]
            ch = cand["char"]
            gname = cand["gname"]
            seen_codepoints.add(cp)
            compiled_contours[ch] = contours
            glyph_order.append(gname)
            cmap[cp] = gname
            glyf_table[gname] = ttg
            lsb = int(getattr(ttg, "xMin", 0) or 0)
            tsb = int(ascender - int(getattr(ttg, "yMax", ascender) or ascender))
            hmtx[gname] = (upm, lsb)
            vmtx[gname] = (upm, tsb)
            source_ir_hashes.append(cand["ir_hash"])
            break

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
                alt_contours = _rotate_contours_for_vertical(compiled_contours.get(ch_src, []), upm, src_cp=src_cp)
                alt_glyph = _contours_to_ttglyph(alt_contours, ascender=ascender)
                glyph_order.append(dst_gname)
                glyf_table[dst_gname] = alt_glyph
                lsb = int(getattr(alt_glyph, "xMin", 0) or 0)
                tsb = int(ascender - int(getattr(alt_glyph, "yMax", ascender) or ascender))
                hmtx[dst_gname] = (upm, lsb)
                vmtx[dst_gname] = (upm, tsb)
                cp_to_gname[dst_cp] = dst_gname
                cmap[dst_cp] = dst_gname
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
