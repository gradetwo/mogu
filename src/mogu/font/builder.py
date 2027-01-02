"""Compile validated GlyphIR contours into a TrueType (TTF) font + immutable manifest.json."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import multiprocessing
import os
import re
import pickle
import tempfile
import time
import statistics
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from mogu.parallel import resolve_workers
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

from mogu import __version__ as MOGU_VERSION
from mogu.config import MoguConfig
from mogu.ir.canonical import atomic_write_json
from mogu.font.coverage import analyze_ttf_coverage, gb2312_hanzi_set
from mogu.font.chisel import resolve_chisel_profile, resolve_decarve_profile
from mogu.font.outlines import fit_quadratic_bezier_contours, glyph_ir_to_stroke_polygons
from mogu.font.homogenize import clamp_contours_to_safe_box, homogenize_glyph_contours
from mogu.font.union import OutlineValidationError, union_and_validate_polygons
from mogu.ir.canonical import canonical_sha256

logger = logging.getLogger(__name__)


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
    warnings: list[str] = field(default_factory=list)
    duplicate_glyphs: list[dict[str, Any]] = field(default_factory=list)
    fallback_glyphs: list[dict[str, Any]] = field(default_factory=list)


def _finite_float(value: Any, default: float) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def glyph_quality_rank(ir_doc: dict[str, Any]) -> tuple[Any, ...]:
    """Rank duplicate glyph candidates deterministically.

    Explicitly approved glyphs win first; otherwise prefer topology-valid fits, higher
    Soft-IoU/confidence, then unreviewed over explicitly rejected, then lower loss.
    """
    quality = ir_doc.get("quality") if isinstance(ir_doc.get("quality"), dict) else {}
    metrics = quality.get("metrics") if isinstance(quality.get("metrics"), dict) else {}
    accepted = quality.get("accepted")
    approved = 1 if accepted is True else 0
    not_rejected = 1 if accepted is not False else 0
    topo_ok = 1 if metrics.get("topology_ok") else 0
    count_ok = 1 if metrics.get("topology_count_ok", True) else 0
    iou = round(_finite_float(metrics.get("soft_iou"), 0.0), 6)
    # Corpus bridge stores Stage-1 geometry confidence under custom geometry_* keys
    # (keeping yanshi's topology_count_ok contract untouched).  Prefer clean geometry
    # and chassis-compatible stroke counts over noisier duplicates of the same char.
    geometry_level = str(metrics.get("geometry_level") or "").strip().lower()
    geom_ok = 1 if geometry_level != "low" else 0
    geom_count_ok = 1 if metrics.get("geometry_stroke_count_ok", True) else 0
    geom_score = round(_finite_float(metrics.get("geometry_score"), -1.0), 6)
    confidence = round(_finite_float(quality.get("confidence"), 0.0), 6)
    loss = round(_finite_float(metrics.get("total_loss"), 1e9), 6)
    return (
        approved, count_ok, topo_ok, iou, geom_ok, geom_count_ok,
        geom_score, confidence, not_rejected, -loss,
    )


def glyph_ir_is_better(cand: dict[str, Any], cur: dict[str, Any]) -> bool:
    """Shared deterministic duplicate-precedence comparator for builder and raster QA."""
    rc = glyph_quality_rank(cand)
    rr = glyph_quality_rank(cur)
    if rc != rr:
        return rc > rr
    return str(cand.get("glyph_id", "")) < str(cur.get("glyph_id", ""))




def glyph_style_descriptor(ir_doc: dict[str, Any]) -> tuple[float, float, float, float, float] | None:
    """Compute a compact script/style signature for variant-consistency selection.

    Dimensions: bbox aspect (w/h), vertical-stroke slant, mean brush width, ink density,
    and centreline curvature.  Used to prefer the variant closest to the master's median
    style so mixed script hands do not leak into one family.
    """
    strokes = ir_doc.get("strokes")
    if not isinstance(strokes, list) or not strokes:
        return None
    xs: list[float] = []
    ys: list[float] = []
    widths: list[float] = []
    slants: list[float] = []
    curve_terms: list[float] = []
    ink_area = 0.0
    for st in strokes:
        if not isinstance(st, dict):
            continue
        pts_raw = st.get("centerline_em") or st.get("centerline_simplified") or st.get("centerline_fine") or []
        pts: list[tuple[float, float]] = []
        for q in pts_raw:
            try:
                x, y = float(q[0]), float(q[1])
            except (TypeError, ValueError, IndexError):
                continue
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        if len(pts) < 2:
            continue
        wlist = [float(v) for v in (st.get("widths_em") or []) if isinstance(v, (int, float)) and math.isfinite(float(v))]
        wmean = (sum(wlist) / len(wlist)) if wlist else 60.0
        wmean = max(1.0, wmean)
        widths.append(wmean)
        xs.extend(p[0] for p in pts)
        ys.extend(p[1] for p in pts)
        arc = 0.0
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            arc += math.hypot(x1 - x0, y1 - y0)
        ink_area += arc * wmean
        chord = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
        if chord > 120.0:
            curve_terms.append(max(0.0, min(2.0, arc / max(1.0, chord) - 1.0)))
        dx = pts[-1][0] - pts[0][0]
        dy = pts[-1][1] - pts[0][1]
        if abs(dy) > 160.0 and abs(dy) >= abs(dx) * 1.2:
            slants.append(max(-1.5, min(1.5, dx / dy)))
    if len(xs) < 2 or not widths:
        return None
    w = max(1.0, max(xs) - min(xs))
    h = max(1.0, max(ys) - min(ys))
    aspect = max(0.2, min(5.0, w / h))
    stroke_w = max(0.005, min(0.35, (sum(widths) / len(widths)) / 1000.0))
    density = max(0.0, min(3.0, ink_area / (w * h)))
    slant = sum(slants) / len(slants) if slants else 0.0
    curvature = sum(curve_terms) / len(curve_terms) if curve_terms else 0.0
    return (round(aspect, 4), round(slant, 4), round(stroke_w, 4), round(density, 4), round(curvature, 4))


def _style_centroid(descs: list[tuple[float, ...]]) -> tuple[float, ...] | None:
    if not descs:
        return None
    return tuple(float(statistics.median(d[i] for d in descs)) for i in range(5))


def style_distance_to_centroid(desc: tuple[float, ...] | None, centroid: tuple[float, ...] | None) -> float:
    if desc is None or centroid is None:
        return 0.0
    # Scales roughly one standard deviation for natural calligraphy variation.
    scales = (0.28, 0.22, 0.035, 0.30, 0.38)
    return sum(abs(desc[i] - centroid[i]) / scales[i] for i in range(5))


def _stroke_mask(ir_doc: dict[str, Any], size: int = 56, corner_dwell_gain: float = 0.0) -> "Any | None":
    """Rasterise a GlyphIR's ribbon outlines into a normalised em-space boolean mask.

    Used only for consensus (medoid) variant selection; returns ``None`` when the
    outline cannot be derived so callers can fall back to the metadata ranking.
    """
    try:
        from PIL import Image, ImageDraw
    except Exception:  # pragma: no cover - PIL is a hard dependency in practice
        return None
    try:
        polys = glyph_ir_to_stroke_polygons(ir_doc, corner_dwell_gain=corner_dwell_gain)
    except Exception:
        return None
    if not polys:
        return None
    scale = size / 1000.0
    canvas = Image.new("1", (size, size), 0)
    draw = ImageDraw.Draw(canvas)
    drew = False
    for poly in polys:
        if len(poly) < 3:
            continue
        pts = [(float(x) * scale, float(y) * scale) for x, y in poly]
        draw.polygon(pts, fill=1)
        drew = True
    if not drew:
        return None
    arr = __import__("numpy").asarray(canvas, dtype=bool)
    if not arr.any():
        return None
    return arr


def _consensus_variant(entries: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Pick the medoid variant: the candidate with the highest mean outline IoU to peers.

    Metadata ranking (geometry score / coarse 5-dim style distance) cannot tell a
    well-formed 楷 form from a stray cursive variant of the same character; the medoid
    of the master's own variants is by construction the majority form.
    """
    if len(entries) < 3:
        return None
    masks: list[Any] = []
    valid: list[int] = []
    for idx, entry in enumerate(entries):
        m = _stroke_mask(entry.get("ir") or {})
        masks.append(m)
        if m is not None:
            valid.append(idx)
    if len(valid) < 3:
        return None
    best_idx: int | None = None
    best_score = -1.0
    for i in valid:
        mi = masks[i]
        total = 0.0
        count = 0
        for j in valid:
            if j == i:
                continue
            mj = masks[j]
            inter = int((mi & mj).sum())
            union = int((mi | mj).sum()) or 1
            total += inter / union
            count += 1
        score = total / max(1, count)
        if score > best_score + 1e-9:
            best_score = score
            best_idx = i
        elif abs(score - best_score) <= 1e-9 and best_idx is not None:
            if entries[i]["selection_key"] > entries[best_idx]["selection_key"]:
                best_idx = i
    return entries[best_idx] if best_idx is not None else None


def gc_outline_cache(
    cache_dir: Path,
    *,
    max_entries: int = 60000,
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


_NATIVE_WOFF2_STATE: dict[str, Any] = {"probed": False, "encoder": None}


def _load_native_woff2_encoder() -> tuple[Any, Any, Any] | None:
    """Locate the system libwoff2 encoder (C++ reference implementation) via ctypes.

    fontTools' WOFF2 writer spends roughly half of its wall time in the pure-Python
    glyf/loca table transform; libwoff2 performs the same transform in C++ and emits
    a standard WOFF2 stream (~2.2x faster end-to-end on a full GB2312 font).  Returns
    None when the shared library or its symbols are unavailable so the caller falls
    back to fontTools.  Set MOGU_WOFF2_ENCODER=fonttools to force the fallback.
    """
    if _NATIVE_WOFF2_STATE["probed"]:
        return _NATIVE_WOFF2_STATE["encoder"]
    _NATIVE_WOFF2_STATE["probed"] = True
    if os.environ.get("MOGU_WOFF2_ENCODER", "").strip().lower() in (
        "fonttools",
        "python",
        "off",
        "0",
        "false",
        "no",
    ):
        return None
    try:
        import ctypes
        import ctypes.util
    except Exception:  # noqa: BLE001 - optional accelerated path
        return None
    candidates: list[str] = []
    try:
        found = ctypes.util.find_library("woff2enc")
        if found:
            candidates.append(found)
    except Exception:  # noqa: BLE001
        pass
    candidates.extend(
        [
            "libwoff2enc.so.1",
            "libwoff2enc.so.1.0.2",
            "libwoff2enc.so",
            "/lib/x86_64-linux-gnu/libwoff2enc.so.1.0.2",
            "/usr/lib/x86_64-linux-gnu/libwoff2enc.so.1.0.2",
            "/usr/lib/libwoff2enc.so.1",
            "libwoff2enc.dylib",
            "/opt/homebrew/lib/libwoff2enc.dylib",
            "/usr/local/lib/libwoff2enc.dylib",
        ]
    )
    max_symbols = (
        "_ZN5woff222MaxWOFF2CompressedSizeEPKhm",
        "MaxWOFF2CompressedSize",
    )
    conv_symbols = (
        "_ZN5woff217ConvertTTFToWOFF2EPKhmPhPm",
        "_ZN5woff217ConvertTTFToWOFF2EPKhmPhPmRKNS_11WOFF2ParamsE",
        "ConvertTTFToWOFF2",
    )
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
        except OSError:
            continue
        mx_fn = None
        cv_fn = None
        for sym in max_symbols:
            try:
                fn = getattr(lib, sym)
            except AttributeError:
                continue
            fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_size_t
            mx_fn = fn
            break
        if mx_fn is None:
            continue
        for sym in conv_symbols:
            try:
                fn = getattr(lib, sym)
            except AttributeError:
                continue
            fn.argtypes = [
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_size_t),
            ]
            fn.restype = ctypes.c_bool
            cv_fn = fn
            break
        if cv_fn is None:
            continue
        _NATIVE_WOFF2_STATE["encoder"] = (lib, mx_fn, cv_fn)
        logger.debug("using native libwoff2 encoder from %s", cand)
        return _NATIVE_WOFF2_STATE["encoder"]
    return None


def _convert_ttf_to_woff2_native(ttf_path: Path, woff2_path: Path) -> bool:
    """Convert an already-saved TTF into WOFF2 via libwoff2; False if unavailable/failed."""
    enc = _load_native_woff2_encoder()
    if enc is None:
        return False
    try:
        import ctypes

        _lib, mx_fn, cv_fn = enc
        data = ttf_path.read_bytes()
        max_size = int(mx_fn(data, len(data)))
        if max_size <= 0:
            return False
        in_buf = ctypes.create_string_buffer(data, len(data))
        out_buf = ctypes.create_string_buffer(max_size)
        out_len = ctypes.c_size_t(max_size)
        ok = bool(
            cv_fn(
                ctypes.cast(in_buf, ctypes.c_void_p),
                len(data),
                ctypes.cast(out_buf, ctypes.c_void_p),
                ctypes.byref(out_len),
            )
        )
        if not ok or out_len.value <= 4:
            return False
        blob = out_buf.raw[: out_len.value]
        if blob[:4] != b"wOF2":
            return False
        tmp = woff2_path.with_name(woff2_path.name + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, woff2_path)
        return True
    except Exception as exc:  # noqa: BLE001 - native encoder is an optional fast path
        logger.debug("native woff2 conversion failed (%s); falling back to fontTools", exc)
        try:
            woff2_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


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


def _contours_to_ttglyph(
    contours: list[list[tuple[float, float]]],
    ascender: int,
    *,
    quadratic_bezier: bool = True,
    upm: float = 1000.0,
) -> Any:
    """Flip Y axis from IR (y-down, CCW outer / CW hole) to TrueType (y-up, CW outer / CCW hole).
    When quadratic_bezier=True, fits cusp-preserving quadratic B-spline contours via qCurveTo.
    """
    scale = max(0.5, float(upm) / 1000.0)
    hole_area_min = 240.0 * scale * scale
    hole_eff_w_min = 4.5 * scale
    outer_area_min = 220.0 * scale * scale
    outer_eff_w_min = 3.0 * scale

    prepared: list[tuple[list[tuple[int, int]], int, float]] = []
    max_outer_area = 0.0
    for contour in contours:
        if len(contour) < 3:
            continue
        raw_pts = [(int(round(x)), int(round(ascender - y))) for x, y in contour]
        dedup: list[tuple[int, int]] = []
        for pt in raw_pts:
            if not dedup or pt != dedup[-1]:
                dedup.append(pt)
        if len(dedup) > 1 and dedup[0] == dedup[-1]:
            dedup.pop()
        if len(dedup) < 3:
            continue
        area2 = sum(
            dedup[i][0] * dedup[(i + 1) % len(dedup)][1] - dedup[(i + 1) % len(dedup)][0] * dedup[i][1]
            for i in range(len(dedup))
        )
        if area2 == 0:
            continue
        perim = sum(
            math.hypot(dedup[(i + 1) % len(dedup)][0] - dedup[i][0], dedup[(i + 1) % len(dedup)][1] - dedup[i][1])
            for i in range(len(dedup))
        )
        eff_w = (abs(area2) / perim) if perim > 1e-6 else 0.0
        if area2 < 0:
            max_outer_area = max(max_outer_area, 0.5 * abs(area2))
        prepared.append((dedup, area2, eff_w))

    pen = TTGlyphPen(None)
    for dedup, area2, eff_w in prepared:
        area = 0.5 * abs(area2)
        if area2 > 0:
            # Drop microscopic boolean-union intersection pinholes / razor cracks.
            if area < hole_area_min or eff_w < hole_eff_w_min:
                continue
        elif max_outer_area >= 4.0 * area and (area < outer_area_min or eff_w < outer_eff_w_min):
            # Drop microscopic floating outer slivers while preserving sole/primary contours.
            continue
        emitted_q = False
        if quadratic_bezier and len(dedup) >= 6:
            try:
                q_rings = fit_quadratic_bezier_contours(
                    [[[float(px), float(py)] for px, py in dedup]],
                    cusp_angle_deg=55.0,
                    max_err_upm=0.8,
                )
                if q_rings and len(q_rings[0]) >= 3:
                    ring = q_rings[0]
                    on_idx = next((idx for idx, pt in enumerate(ring) if pt[2]), None)
                    if on_idx is not None:
                        ordered = ring[on_idx:] + ring[:on_idx]
                        p0 = (int(round(ordered[0][0])), int(round(ordered[0][1])))
                        pen.moveTo(p0)
                        off_buf: list[tuple[int, int]] = []
                        for rx, ry, is_on in ordered[1:]:
                            ipt = (int(round(rx)), int(round(ry)))
                            if is_on:
                                if off_buf:
                                    pen.qCurveTo(*off_buf, ipt)
                                    off_buf = []
                                else:
                                    pen.lineTo(ipt)
                            else:
                                off_buf.append(ipt)
                        if off_buf:
                            pen.qCurveTo(*off_buf, p0)
                        pen.closePath()
                        emitted_q = True
            except Exception:
                emitted_q = False
        if not emitted_q:
            pen.moveTo(dedup[0])
            for pt in dedup[1:]:
                pen.lineTo(pt)
            pen.closePath()
    glyph = pen.glyph()
    if getattr(glyph, "numberOfContours", 0) > 0:
        glyph.recalcBounds(None)
        if quadratic_bezier and contours:
            xs = [float(p[0]) for ring in contours for p in ring]
            ys = [float(ascender) - float(p[1]) for ring in contours for p in ring]
            if xs and ys:
                if (
                    glyph.xMin < min(xs) - 1.0
                    or glyph.xMax > max(xs) + 1.0
                    or glyph.yMin < min(ys) - 1.0
                    or glyph.yMax > max(ys) + 1.0
                ):
                    # Fitted quadratic control points inflated the glyf bbox past the safe
                    # outline; re-emit this glyph as an exact polygon outline.
                    return _contours_to_ttglyph(contours, ascender, quadratic_bezier=False)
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
    (0x3014, 0xFE39),  # 〔
    (0x3015, 0xFE3A),  # 〕
    (0x2014, 0xFE31),  # —
    (0x2015, 0xFE32),  # ―
)

# CJK punctuation that stays upright and shifts toward upper-right in vertical typesetting
_VERTICAL_UPRIGHT_UPPER_RIGHT: frozenset[int] = frozenset({0xFF0C, 0x3001, 0x3002})
# CJK punctuation that stays upright and centered in vertical typesetting (never rotated sideways)
_VERTICAL_UPRIGHT_CENTERED: frozenset[int] = frozenset({0xFF1A, 0xFF1B, 0xFF01, 0xFF1F})
# Vertical opening/closing brackets: scale to match calligraphic column width (~0.72 em)
# and tuck opening brackets into the lower half (hugging the following char) and closing
# brackets into the upper half (hugging the preceding char), per W3C CLREQ / GB/T 15834.
_VERTICAL_OPEN_BRACKETS: frozenset[int] = frozenset({
    0xFF08, 0xFF3B, 0xFF5B, 0x3008, 0x300A, 0x300C, 0x300E, 0x3010, 0x3014,
})
_VERTICAL_CLOSE_BRACKETS: frozenset[int] = frozenset({
    0xFF09, 0xFF3D, 0xFF5D, 0x3009, 0x300B, 0x300D, 0x300F, 0x3011, 0x3015,
})


def _rotate_contours_for_vertical(
    contours: list[list[tuple[float, float]]], upm: int, src_cp: int | None = None
) -> list[list[tuple[float, float]]]:
    """Derive a typographically accurate vertical presentation form in IR y-down coordinates.

    - Commas / ideographic stops (，、。): stay upright, shifted to upper-right quadrant.
    - Colons / semicolons / exclamation / question (：；！？): stay upright, centered
      (compact vertical cap for ：/； so they never tower over surrounding characters).
    - Opening/closing brackets (（）「」『』《》〈〉【】〔〕［］｛｝): rotate 90° CW,
      harmonize width to <= 0.72 em, and tuck opening brackets toward the bottom half
      (y_max = 0.90 em) and closing brackets toward the top half (y_min = 0.10 em).
    - Dashes / ellipsis / tilde / hyphen (—―…～－): rotate 90° CW centered on column axis.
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
        h = max(1.0, max(ys) - min(ys))
        scale = min(1.0, (upm * 0.56) / h) if src_cp in (0xFF1A, 0xFF1B) else 1.0
        return [
            [
                (
                    max(0.0, min(float(upm), c + (x - cx) * scale)),
                    max(0.0, min(float(upm), c + (y - cy) * scale)),
                )
                for x, y in ring
            ]
            for ring in contours
        ]

    # Rotate 90 degrees clockwise in IR y-down space around (cx, cy)
    bleed = 4.0 if src_cp in (0x2014, 0x2015) else 0.0
    rot: list[list[tuple[float, float]]] = [
        [(c - (y - cy), c + (x - cx)) for x, y in ring]
        for ring in contours
    ]
    if src_cp in _VERTICAL_OPEN_BRACKETS or src_cp in _VERTICAL_CLOSE_BRACKETS:
        rpts = [pt for ring in rot for pt in ring]
        rxs = [p[0] for p in rpts]
        rys = [p[1] for p in rpts]
        rw = max(1.0, max(rxs) - min(rxs))
        rcx = 0.5 * (min(rxs) + max(rxs))
        rcy = 0.5 * (min(rys) + max(rys))
        scale = min(1.0, (upm * 0.72) / rw)
        scaled = [
            [(c + (x - rcx) * scale, c + (y - rcy) * scale) for x, y in ring]
            for ring in rot
        ]
        s_ys = [p[1] for ring in scaled for p in ring]
        if src_cp in _VERTICAL_OPEN_BRACKETS:
            # Tuck opening bracket toward bottom of em-box (hugging following character)
            dy = (upm * 0.90) - max(s_ys)
        else:
            # Tuck closing bracket toward top of em-box (hugging preceding character)
            dy = (upm * 0.10) - min(s_ys)
        return [
            [(max(0.0, min(float(upm), x)), max(0.0, min(float(upm), y + dy))) for x, y in ring]
            for ring in scaled
        ]

    return [
        [
            (max(-bleed, min(float(upm) + bleed, rx)), max(-bleed, min(float(upm) + bleed, ry)))
            for rx, ry in ring
        ]
        for ring in rot
    ]


def _load_basic_glyphs() -> dict[str, Any]:
    """Load self-contained ASCII/full-width punctuation outlines (Noto Sans CJK SC)."""
    p = Path(__file__).with_name("basic_glyphs.json")
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


# Horizontal translation (in 1000-UPM units) for quote glyphs in the Noto SC
# extraction.  Per GB/T 15834 and W3C CLREQ for horizontal Simplified Chinese
# typography, opening quotes (U+2018/U+201C) sit on the right half of the
# fullwidth em-square (hugging the following character) and closing quotes
# (U+2019/U+201D) sit on the left half (hugging the preceding character).
# Noto Sans CJK SC already encodes these exact positions, so no shift is needed.
_BASIC_GLYPH_DX: dict[int, float] = {}

# Missing in the Noto extraction but part of GB2312/common Chinese punctuation.
_EXTRA_BASIC_GLYPHS: dict[int, dict[str, Any]] = {
    0x00B7: {"advance": 1000, "contours": []},  # filled by _middle_dot_contour()
}


def _middle_dot_contour(upm: float = 1000.0) -> list[list[float]]:
    """Return a clean, centred CJK middle dot (U+00B7) polygon."""
    cx = upm * 0.5
    cy = upm * 0.5
    rx = upm * 0.105
    ry = upm * 0.105
    pts: list[list[float]] = []
    for i in range(20):
        ang = 2.0 * math.pi * i / 20.0
        pts.append([round(cx + rx * math.cos(ang), 2), round(cy + ry * math.sin(ang), 2)])
    return pts


# Symmetric fullwidth CJK brackets whose raw Noto height (~920-956 em) towers over
# calligraphic ideographs (~680-735 em) in horizontal text; harmonize height to <= 0.78 em.
_HORIZONTAL_TALL_OPEN_BRACKETS: frozenset[int] = frozenset({
    0xFF08, 0xFF3B, 0xFF5B, 0x3008, 0x300A, 0x3010, 0x3014,
})
_HORIZONTAL_TALL_CLOSE_BRACKETS: frozenset[int] = frozenset({
    0xFF09, 0xFF3D, 0xFF5D, 0x3009, 0x300B, 0x3011, 0x3015,
})
# Optical scale for embedded ASCII Latin & digits so mixed CJK-Latin lines harmonize
# with calligraphic CJK ideographs (cap height ~674 em vs ~700-735 em CJK body).
_ASCII_OPTICAL_SCALE: float = 0.92


# Per-calligrapher optical sculpting profiles calibrated against authentic historical
# masterpieces (真迹) so full GB2312 builds preserve each master's signature proportions,
# silhouette aspect ratio, upward-right shoulder tilt (抗肩), and stroke crispness.
_CALLIGRAPHER_OPTICAL_PROFILES: dict[str, dict[str, float]] = {
    "jiuchenggong_oukai": {"sx": 1.04, "sy": 1.13, "shear_deg": 2.6, "inset_em": 3.4, "target_sw_em": 40.5, "round_open_em": 0.0, "round_close_em": 0.0},
    "lingfei_xiaokai": {"sx": 1.10, "sy": 1.12, "shear_deg": 2.2, "inset_em": 4.8, "target_sw_em": 29.5, "round_open_em": 0.0, "round_close_em": 0.0},
    "xuanhe_shoujin": {"sx": 1.08, "sy": 1.15, "shear_deg": 4.0, "inset_em": 2.4, "target_sw_em": 23.5, "round_open_em": 0.0, "round_close_em": 0.0},
    "dongpo_running": {"sx": 1.19, "sy": 1.02, "shear_deg": 3.8, "inset_em": 5.0, "target_sw_em": 50.0, "round_open_em": 7.0, "round_close_em": 4.0},
    "fushan_cursive": {"sx": 1.16, "sy": 1.11, "shear_deg": 1.8, "inset_em": 5.2, "target_sw_em": 57.0, "round_open_em": 11.5, "round_close_em": 5.5},
}


def _measure_ir_stroke_width(contours: list[list[tuple[float, float]]]) -> float:
    """Estimate effective stroke width (2 * net_area / total_perimeter) in IR coordinates."""
    net_area = 0.0
    total_perim = 0.0
    for ring in contours:
        n = len(ring)
        if n < 3:
            continue
        a2 = 0.0
        for i in range(n):
            x1, y1 = ring[i]
            x2, y2 = ring[(i + 1) % n]
            a2 += x1 * y2 - x2 * y1
            total_perim += math.hypot(x2 - x1, y2 - y1)
        net_area += a2 * 0.5
    if total_perim <= 10.0:
        return 0.0
    return 2.0 * abs(net_area) / total_perim


def sculpt_glyph_contours_for_calligrapher(
    contours: list[list[tuple[float, float]]],
    *,
    sx: float = 1.0,
    sy: float = 1.0,
    shear_deg: float = 0.0,
    inset_em: float = 0.0,
    target_sw_em: float = 0.0,
    round_open_em: float = 0.0,
    round_close_em: float = 0.0,
    upm: float = 1000.0,
) -> list[list[tuple[float, float]]]:
    """Apply authentic calligraphic proportion scaling, shoulder tilt, and safe optical thinning in IR y-down space."""
    if not contours:
        return contours
    cx = upm * 0.5
    cy = upm * 0.5
    tan_s = math.tan(math.radians(shear_deg)) if abs(shear_deg) > 1e-4 else 0.0
    xformed: list[list[tuple[float, float]]] = []
    for ring in contours:
        nr = []
        for x, y in ring:
            nx = cx + (x - cx) * sx
            ny = cy + (y - cy) * sy
            if tan_s:
                ny = ny - (nx - cx) * tan_s
            nr.append((nx, ny))
        xformed.append(nr)

    # Soft-clamp any extreme outlier cleanly within [24, upm-24] x [35, upm-35]
    pts = [pt for ring in xformed for pt in ring]
    if not pts:
        return contours
    min_x = min(pt[0] for pt in pts)
    max_x = max(pt[0] for pt in pts)
    min_y = min(pt[1] for pt in pts)
    max_y = max(pt[1] for pt in pts)
    pad_x, pad_top, pad_bot = 24.0, 35.0, 35.0
    max_w = upm - 2.0 * pad_x
    max_h = upm - pad_top - pad_bot
    w = max(1.0, max_x - min_x)
    h = max(1.0, max_y - min_y)
    if w > max_w or h > max_h:
        fit = min(max_w / w, max_h / h)
        gcx = 0.5 * (min_x + max_x)
        gcy = 0.5 * (min_y + max_y)
        xformed = [[(gcx + (x - gcx) * fit, gcy + (y - gcy) * fit) for x, y in r] for r in xformed]
        pts = [pt for ring in xformed for pt in ring]
        min_x = min(pt[0] for pt in pts)
        max_x = max(pt[0] for pt in pts)
        min_y = min(pt[1] for pt in pts)
        max_y = max(pt[1] for pt in pts)
    dx = 0.0
    if min_x < pad_x:
        dx = pad_x - min_x
    elif max_x > upm - pad_x:
        dx = (upm - pad_x) - max_x
    dy = 0.0
    if min_y < pad_top:
        dy = pad_top - min_y
    elif max_y > upm - pad_bot:
        dy = (upm - pad_bot) - max_y
    if abs(dx) > 0.1 or abs(dy) > 0.1:
        xformed = [[(x + dx, y + dy) for x, y in r] for r in xformed]

    # Stroke-width-adaptive optical thinning: skip thinning on already-delicate dense
    # glyphs (preventing pale/faint 20+ stroke chars) and gently increase inset on
    # over-heavy sparse glyphs so line-level optical grayness stays unified.
    eff_inset = float(inset_em)
    if target_sw_em > 1.0:
        cur_sw = _measure_ir_stroke_width(xformed)
        if cur_sw > 0.0:
            if cur_sw <= target_sw_em * 0.85:
                eff_inset = 0.0
            elif cur_sw > target_sw_em * 1.25:
                extra = (cur_sw - target_sw_em * 1.25) * 0.30
                eff_inset = min(eff_inset + extra, max(eff_inset * 2.2, 12.0))

    # Topology-preserving optical thinning (never snap a stroke or drop a dot)
    if eff_inset > 0.3:
        try:
            from shapely.geometry import Polygon
            from shapely.geometry.polygon import orient

            geom = None
            for ring in xformed:
                if len(ring) < 3:
                    continue
                poly = Polygon(ring).buffer(0)
                if poly.is_empty or poly.area < 1.0:
                    continue
                geom = poly if geom is None else geom.symmetric_difference(poly)
            if geom is not None and not geom.is_empty and geom.area > 100.0:
                orig_polys = (
                    [geom]
                    if geom.geom_type == "Polygon"
                    else [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                )
                eroded = geom.buffer(-float(eff_inset), join_style=2, mitre_limit=2.0)
                if not eroded.is_empty and eroded.area >= geom.area * 0.55:
                    new_polys = (
                        [eroded]
                        if eroded.geom_type == "Polygon"
                        else [g for g in getattr(eroded, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                    )
                    if len(new_polys) == len(orig_polys):
                        out: list[list[tuple[float, float]]] = []
                        for poly in new_polys:
                            op = orient(poly, sign=-1.0)
                            ext = [(round(float(x), 2), round(float(y), 2)) for x, y in list(op.exterior.coords)[:-1]]
                            if len(ext) >= 3:
                                out.append(ext)
                            for hole in op.interiors:
                                hr = [(round(float(x), 2), round(float(y), 2)) for x, y in list(hole.coords)[:-1]]
                                if len(hr) >= 3:
                                    out.append(hr)
                        if out:
                            return out
        except Exception:  # noqa: BLE001
            pass

    # Round brush-terminal morphology (篆籀圆转 / 卧笔圆润) for cursive & lush running scripts:
    # opening (-r then +r with round join_style=1) softens sharp triangular Kai serifs without
    # shrinking stroke bodies; closing (+r then -r) rounds harsh 90-degree inner Kai corners
    # while strictly preserving counter count (never clogging holes).
    if round_open_em > 0.5 or round_close_em > 0.5:
        try:
            from shapely.geometry import Polygon
            from shapely.geometry.polygon import orient

            geom = None
            for ring in xformed:
                if len(ring) < 3:
                    continue
                poly = Polygon(ring).buffer(0)
                if poly.is_empty or poly.area < 1.0:
                    continue
                geom = poly if geom is None else geom.symmetric_difference(poly)
            if geom is not None and not geom.is_empty and geom.area > 100.0:
                orig_polys = (
                    [geom]
                    if geom.geom_type == "Polygon"
                    else [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                )
                orig_holes = sum(len(list(p.interiors)) for p in orig_polys)
                cur = geom
                if round_open_em > 0.5:
                    opened = cur.buffer(-float(round_open_em), join_style=1, quad_segs=6).buffer(float(round_open_em), join_style=1, quad_segs=6)
                    if not opened.is_empty and opened.area >= cur.area * 0.72:
                        op_polys = (
                            [opened]
                            if opened.geom_type == "Polygon"
                            else [g for g in getattr(opened, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                        )
                        if len(op_polys) == len(orig_polys):
                            cur = opened
                        else:
                            r2 = float(round_open_em) * 0.55
                            opened2 = cur.buffer(-r2, join_style=1, quad_segs=6).buffer(r2, join_style=1, quad_segs=6)
                            if not opened2.is_empty and opened2.area >= cur.area * 0.78:
                                op2 = (
                                    [opened2]
                                    if opened2.geom_type == "Polygon"
                                    else [g for g in getattr(opened2, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                                )
                                if len(op2) == len(orig_polys):
                                    cur = opened2
                if round_close_em > 0.5:
                    closed = cur.buffer(float(round_close_em), join_style=1, quad_segs=6).buffer(-float(round_close_em), join_style=1, quad_segs=6)
                    if not closed.is_empty:
                        cl_polys = (
                            [closed]
                            if closed.geom_type == "Polygon"
                            else [g for g in getattr(closed, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                        )
                        if sum(len(list(p.interiors)) for p in cl_polys) >= orig_holes:
                            cur = closed
                cur_polys = (
                    [cur]
                    if cur.geom_type == "Polygon"
                    else [g for g in getattr(cur, "geoms", []) if g.geom_type == "Polygon" and g.area > 10.0]
                )
                out_r: list[list[tuple[float, float]]] = []
                for poly in cur_polys:
                    simp = poly.simplify(1.2, preserve_topology=True)
                    if not simp.is_empty and simp.geom_type == "Polygon" and simp.area >= poly.area * 0.95:
                        poly = simp
                    op = orient(poly, sign=-1.0)
                    ext = [(round(float(x), 2), round(float(y), 2)) for x, y in list(op.exterior.coords)[:-1]]
                    if len(ext) >= 3:
                        out_r.append(ext)
                    for hole in op.interiors:
                        hr = [(round(float(x), 2), round(float(y), 2)) for x, y in list(hole.coords)[:-1]]
                        if len(hr) >= 3:
                            out_r.append(hr)
                if out_r:
                    return out_r
        except Exception:  # noqa: BLE001
            pass
    return xformed


def apply_calligraphic_scroll_rhythm(
    tt: Any,
    style_key: str,
) -> dict[str, int]:
    """Apply authentic vertical scroll rhythm (proportional vmtx advances & organic sway) for running/cursive scripts.

    In historical running/cursive scrolls (《寒食帖》, 《草书孟浩然诗卷》), short glyphs like
    一/二/三/之/口 nestle closely in vertical columns while tall sweeping glyphs breathe naturally,
    and Fu Shan cursive exhibits gentle organic centerline sway (倾侧跌宕).
    """
    if style_key not in ("dongpo_running", "fushan_cursive"):
        return {"updated_vmtx": 0, "swayed": 0}
    if "vmtx" not in tt or "glyf" not in tt:
        return {"updated_vmtx": 0, "swayed": 0}

    upm = int(tt["head"].unitsPerEm)
    asc = int(tt["hhea"].ascent)
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"]
    cmap = tt.getBestCmap() or {}

    if style_key == "dongpo_running":
        min_vadv, max_vadv, v_pad, sway_amp = 860, 1020, 180, 0
    else:
        min_vadv, max_vadv, v_pad, sway_amp = 800, 1040, 175, 16

    updated_vmtx = 0
    swayed = 0
    for cp, gname in cmap.items():
        if not (0x4E00 <= cp <= 0x9FFF):
            continue
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            continue
        # Subtle deterministic centerline sway for Fu Shan cursive (safe inside [24, upm-24])
        if sway_amp > 0:
            # Deterministic pseudo-random offset in [-sway_amp, +sway_amp]
            hval = ((cp * 2654435761) >> 16) & 0xFFFF
            dx = int(round(((hval / 65535.0) * 2.0 - 1.0) * sway_amp))
            if dx != 0 and (gl.xMin + dx >= 24) and (gl.xMax + dx <= upm - 24):
                coords, end_pts, flags = gl.getCoordinates(glyf)
                for i in range(len(coords)):
                    coords[i] = (coords[i][0] + dx, coords[i][1])
                gl.coordinates = coords
                gl.recalcBounds(glyf)
                adv_h, _ = hmtx.metrics[gname]
                hmtx.metrics[gname] = (adv_h, int(gl.xMin))
                swayed += 1

        h = max(1, int(gl.yMax) - int(gl.yMin))
        vadv = max(min_vadv, min(max_vadv, h + v_pad))
        # Center vertical breathing room symmetrically above/below glyph ink
        tsb = int(round(0.5 * (vadv - h)))
        vmtx.metrics[gname] = (vadv, tsb)
        updated_vmtx += 1

    return {"updated_vmtx": updated_vmtx, "swayed": swayed}


# Optical face equalization targets for structured regular scripts (Kai / Shoujin).
# Running and cursive scripts (dongpo_running, fushan_cursive) are intentionally excluded
# so their authentic organic size variation (大小参差) is never flattened.
_KAI_OPTICAL_FACE_TARGETS: dict[str, dict[str, float]] = {
    "jiuchenggong_oukai": {
        "base_s": 736.0, "target_asp": 0.815, "max_w": 770.0, "max_h": 872.0,
        "pull_s": 0.88, "pull_asp": 0.42,
    },
    "lingfei_xiaokai": {
        "base_s": 766.0, "target_asp": 0.955, "max_w": 830.0, "max_h": 845.0,
        "pull_s": 0.88, "pull_asp": 0.42,
    },
    "xuanhe_shoujin": {
        "base_s": 756.0, "target_asp": 0.810, "max_w": 775.0, "max_h": 890.0,
        "pull_s": 0.88, "pull_asp": 0.42,
    },
}


def _glyph_complexity_and_centroid(
    glyf: Any,
    gname: str,
) -> tuple[float, float, float] | None:
    """Return (perimeter_over_diag_complexity, cx_ink, cy_ink) via polygon Green's theorem."""
    gl = glyf[gname]
    if getattr(gl, "numberOfContours", 0) <= 0:
        return None
    coords, end_pts, _flags = gl.getCoordinates(glyf)
    n_pts = len(coords)
    if n_pts < 3:
        return None
    area2 = 0.0
    mx = 0.0
    my = 0.0
    perim = 0.0
    start = 0
    for ep in end_pts:
        end = ep + 1
        cnt = end - start
        if cnt >= 3:
            for i in range(cnt):
                x0, y0 = float(coords[start + i][0]), float(coords[start + i][1])
                x1, y1 = float(coords[start + ((i + 1) % cnt)][0]), float(coords[start + ((i + 1) % cnt)][1])
                cross = x0 * y1 - x1 * y0
                area2 += cross
                mx += (x0 + x1) * cross
                my += (y0 + y1) * cross
                perim += math.hypot(x1 - x0, y1 - y0)
        start = end
    w = max(1.0, float(gl.xMax - gl.xMin))
    h = max(1.0, float(gl.yMax - gl.yMin))
    s_bb = math.sqrt(w * h)
    cx_bb = 0.5 * (float(gl.xMin) + float(gl.xMax))
    cy_bb = 0.5 * (float(gl.yMin) + float(gl.yMax))
    area = 0.5 * area2
    if abs(area) > 1e-3:
        if area < 0.0:
            area, mx, my = -area, -mx, -my
        cx_ink = mx / (6.0 * area)
        cy_ink = my / (6.0 * area)
    else:
        cx_ink, cy_ink = cx_bb, cy_bb
    return (perim / max(s_bb, 1.0), cx_ink, cy_ink)


def equalize_kai_optical_face(
    tt: Any,
    style_key: str,
) -> dict[str, float]:
    """Equalize optical face size for Kai/Shoujin scripts using classical 疏小密大 + 中宫一线 rules.

    Applies three coordinated adjustments while leaving flat/narrow 1-3 stroke glyphs (一/二/三/丨/刂)
    and running/cursive scripts untouched:
    1. Complexity-weighted optical face target (疏字收紧 -8.5% for 3-5 stroke chars like 上/之/斗/牛,
       密字放满 +6.0% for 11+ stroke dense chars like 壁/赋/徘/徊/窈/窕).
    2. Mild aspect harmonization (<= +/-7%) so narrow frames (明/月/间) and wide sweeps (之/兴)
       sit in a unified column envelope without distorting calligraphic character.
    3. Optical centroid plumb-line centering (55% ink centroid + 45% bbox center) so vertical
       columns align cleanly on a straight axis (中宫一线).
    """
    cfg = _KAI_OPTICAL_FACE_TARGETS.get(style_key)
    if not cfg or "glyf" not in tt:
        return {"adjusted": 0.0, "p95_p05_ratio": 0.0}

    upm = float(tt["head"].unitsPerEm)
    asc = float(tt["hhea"].ascent)
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"] if "vmtx" in tt else None
    cmap = tt.getBestCmap() or {}

    base_s = cfg["base_s"]
    target_asp = cfg["target_asp"]
    max_w = cfg["max_w"]
    max_h = cfg["max_h"]
    pull_s = cfg["pull_s"]
    pull_asp = cfg["pull_asp"]
    cx_dst = upm * 0.5
    cy_dst = asc - upm * 0.5  # TT y-up optical midline (380 for asc=880, upm=1000)

    adjusted = 0
    diags: list[float] = []
    for cp, gname in cmap.items():
        if not (0x4E00 <= cp <= 0x9FFF):
            continue
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            continue
        w = max(1.0, float(gl.xMax - gl.xMin))
        h = max(1.0, float(gl.yMax - gl.yMin))
        asp = w / h
        # Skip naturally flat/narrow 1-3 stroke glyphs (一/二/三/丨/刂)
        if asp > 1.55 or asp < 0.42:
            continue
        metrics = _glyph_complexity_and_centroid(glyf, gname)
        if metrics is None:
            continue
        comp, cx_ink, cy_ink = metrics
        s_bb = math.sqrt(w * h)

        # Classical Kai complexity weighting (疏小密大)
        if comp < 10.5:
            factor = 1.0 - 0.085 * min(1.0, (10.5 - comp) / 5.0)
        else:
            factor = 1.0 + 0.060 * min(1.0, (comp - 10.5) / 5.0)
        target_s = base_s * factor
        s_goal = s_bb + pull_s * (target_s - s_bb)
        base_scale = s_goal / max(s_bb, 1.0)

        # Mild aspect harmonization (+/-7% max)
        asp_ratio = (target_asp / max(asp, 0.1)) ** (pull_asp * 0.5)
        asp_ratio = max(0.93, min(1.07, asp_ratio))
        sx = base_scale * asp_ratio
        sy = base_scale / asp_ratio

        if w * sx > max_w:
            cap = max_w / (w * sx)
            sx *= cap
            sy *= max(cap, 0.94)
        if h * sy > max_h:
            cap = max_h / (h * sy)
            sy *= cap
            sx *= max(cap, 0.94)
        sx = max(0.84, min(1.16, sx))
        sy = max(0.84, min(1.16, sy))

        gcx_bb = 0.5 * (float(gl.xMin) + float(gl.xMax))
        gcy_bb = 0.5 * (float(gl.yMin) + float(gl.yMax))
        gcx = 0.55 * cx_ink + 0.45 * gcx_bb
        gcy = 0.55 * cy_ink + 0.45 * gcy_bb

        nx_min = cx_dst + (float(gl.xMin) - gcx) * sx
        nx_max = cx_dst + (float(gl.xMax) - gcx) * sx
        ny_min = cy_dst + (float(gl.yMin) - gcy) * sy
        ny_max = cy_dst + (float(gl.yMax) - gcy) * sy
        dx_fix = 0.0
        if nx_min < 48.0:
            dx_fix = 48.0 - nx_min
        elif nx_max > upm - 48.0:
            dx_fix = (upm - 48.0) - nx_max
        dy_fix = 0.0
        if ny_min < -96.0:
            dy_fix = -96.0 - ny_min
        elif ny_max > asc - 24.0:
            dy_fix = (asc - 24.0) - ny_max

        shift_mag = max(abs(cx_dst - gcx + dx_fix), abs(cy_dst - gcy + dy_fix))
        if abs(sx - 1.0) > 0.010 or abs(sy - 1.0) > 0.010 or shift_mag > 4.0:
            coords, _end_pts, _flags = gl.getCoordinates(glyf)
            for i in range(len(coords)):
                nx = int(round(cx_dst + (coords[i][0] - gcx) * sx + dx_fix))
                ny = int(round(cy_dst + (coords[i][1] - gcy) * sy + dy_fix))
                coords[i] = (nx, ny)
            gl.coordinates = coords
            gl.recalcBounds(glyf)
            adv_h, _ = hmtx.metrics[gname]
            hmtx.metrics[gname] = (adv_h, int(gl.xMin))
            if vmtx is not None:
                adv_v, _ = vmtx.metrics.get(gname, (int(upm), 0))
                vmtx.metrics[gname] = (adv_v, int(asc - gl.yMax))
            adjusted += 1

        fw = max(1.0, float(gl.xMax - gl.xMin))
        fh = max(1.0, float(gl.yMax - gl.yMin))
        diags.append(math.sqrt(fw * fh))

    diags.sort()
    n = len(diags)
    ratio = (diags[int(n * 0.95)] / diags[int(n * 0.05)]) if n >= 20 else 1.0
    return {"adjusted": float(adjusted), "p95_p05_ratio": round(ratio, 3)}


def normalize_glyf_winding_order(tt: Any) -> dict[str, int]:
    """Enforce TrueType spec contour winding across all glyf outlines (CW shells, CCW holes).

    In TrueType Y-up coordinates, even-depth outer shells must be clockwise (signed area < 0)
    and odd-depth interior counters/holes must be counter-clockwise (signed area > 0).
    Reversing a ring preserves quadratic Bezier curves exactly by keeping index 0 fixed and
    reversing points[1:] and flags[1:] together.
    """
    if "glyf" not in tt:
        return {"glyphs_fixed": 0, "contours_flipped": 0}
    from shapely.geometry import Polygon

    glyf = tt["glyf"]
    glyphs_fixed = 0
    contours_flipped = 0
    for gname in glyf.keys():
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            continue
        coords, end_pts, flags = gl.getCoordinates(glyf)
        rings: list[tuple[int, int, float, Any]] = []
        start = 0
        for ep in end_pts:
            end = ep + 1
            cnt = end - start
            pts = [(float(coords[i][0]), float(coords[i][1])) for i in range(start, end)]
            if cnt >= 3:
                a2 = sum(
                    pts[i][0] * pts[(i + 1) % cnt][1] - pts[(i + 1) % cnt][0] * pts[i][1]
                    for i in range(cnt)
                )
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                rings.append((start, end, a2 * 0.5, poly))
            else:
                rings.append((start, end, 0.0, None))
            start = end

        changed = False
        for i, (s_i, e_i, area_i, poly_i) in enumerate(rings):
            if poly_i is None or poly_i.is_empty or abs(area_i) < 1e-3:
                continue
            pt_test = poly_i.representative_point()
            depth = 0
            for j, (_s_j, _e_j, area_j, poly_j) in enumerate(rings):
                if i == j or poly_j is None or abs(area_j) <= abs(area_i):
                    continue
                if poly_j.contains(pt_test):
                    depth += 1
            # TrueType Y-up: even depth -> CW (area < 0); odd depth -> CCW (area > 0)
            want_negative = (depth % 2 == 0)
            if (want_negative and area_i > 0.0) or ((not want_negative) and area_i < 0.0):
                ring_c = [coords[k] for k in range(s_i, e_i)]
                ring_f = [flags[k] for k in range(s_i, e_i)]
                ring_c = [ring_c[0]] + ring_c[1:][::-1]
                ring_f = [ring_f[0]] + ring_f[1:][::-1]
                for offset, (pt, fl) in enumerate(zip(ring_c, ring_f)):
                    coords[s_i + offset] = pt
                    flags[s_i + offset] = fl
                changed = True
                contours_flipped += 1
        if changed:
            gl.coordinates = coords
            gl.flags = flags
            gl.recalcBounds(glyf)
            glyphs_fixed += 1
    return {"glyphs_fixed": glyphs_fixed, "contours_flipped": contours_flipped}


_KAI_STROKE_WEIGHT_GUARD: dict[str, dict[str, float]] = {
    "jiuchenggong_oukai": {"min_sw": 26.5, "max_sw": 49.0, "max_boost": 4.2, "max_trim": 14.0},
    "lingfei_xiaokai":    {"min_sw": 20.5, "max_sw": 36.0, "max_boost": 4.0, "max_trim": 12.0},
    "xuanhe_shoujin":     {"min_sw": 18.0, "max_sw": 29.0, "max_boost": 3.5, "max_trim": 14.0},
}


def harmonize_kai_stroke_weight_outliers(
    tt: Any,
    style_key: str,
) -> dict[str, int]:
    """Rescue broken/faint dense outliers and tame bloated sparse outliers in Kai/Shoujin fonts.

    Operates strictly on extreme stroke-width outliers (leaving normal glyphs and running/cursive
    scripts untouched) and guarantees TrueType CW-outer / CCW-hole winding on every rebuilt glyph.
    """
    cfg = _KAI_STROKE_WEIGHT_GUARD.get(style_key)
    if not cfg or "glyf" not in tt:
        return {"boosted": 0, "trimmed": 0}

    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from shapely.validation import make_valid

    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"] if "vmtx" in tt else None
    asc = float(tt["hhea"].ascent)
    upm = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap() or {}

    min_sw = cfg["min_sw"]
    max_sw = cfg["max_sw"]
    max_boost = cfg["max_boost"]
    max_trim = cfg["max_trim"]

    boosted = 0
    trimmed = 0

    for cp, gname in cmap.items():
        if not (0x4E00 <= cp <= 0x9FFF):
            continue
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            continue
        coords, end_pts, _flags = gl.getCoordinates(glyf)
        # Reconstruct exact shapely geometry (shells minus holes via even-odd nesting)
        rings: list[tuple[list[tuple[float, float]], float, Polygon]] = []
        start = 0
        for ep in end_pts:
            pts = [(float(coords[i][0]), float(coords[i][1])) for i in range(start, ep + 1)]
            start = ep + 1
            if len(pts) >= 3:
                poly = Polygon(pts)
                if not poly.is_valid:
                    fixed = make_valid(poly)
                    for sp in extract_polygons(fixed, min_area=1.0):
                        rings.append((pts, sp.area, sp))
                elif not poly.is_empty and poly.area > 1.0:
                    rings.append((pts, poly.area, poly))
        if not rings:
            continue

        # Sort largest first to build exact solid shape (even depth add, odd depth subtract)
        rings.sort(key=lambda r: -r[1])
        geom = None
        for i, (_pts, _area, poly_i) in enumerate(rings):
            pt_test = poly_i.representative_point()
            depth = sum(1 for j in range(i) if rings[j][2].contains(pt_test))
            if depth % 2 == 0:
                geom = poly_i if geom is None else geom.union(poly_i)
            elif geom is not None:
                geom = geom.difference(poly_i)
        if geom is None or geom.is_empty or geom.length <= 1.0:
            continue

        sw = 2.0 * geom.area / geom.length
        delta = 0.0
        if sw < min_sw:
            # Gentle positive boost to rescue faint/pinched dense strokes
            delta = min(max_boost, max(1.5, 0.55 * (min_sw - sw)))
            new_geom = geom.buffer(delta, join_style=2, mitre_limit=3.0, quad_segs=6)
            if new_geom.is_empty:
                continue
            polys = extract_polygons(new_geom, min_area=80.0)
            kept = [p.simplify(0.8, preserve_topology=True) for p in polys]
            if not kept:
                continue
            merged = unary_union(kept)
            if merged.area > geom.area * 1.65:
                new_geom = geom.buffer(delta * 0.55, join_style=2, mitre_limit=3.0, quad_segs=6)
                polys = extract_polygons(new_geom, min_area=80.0)
                kept = [p.simplify(0.8, preserve_topology=True) for p in polys]
                if not kept:
                    continue
        elif sw > max_sw:
            # Whisker-free selective thick-core slimming with strict bbox-preservation guard:
            # Uses round morphological opening (join_style=1) to isolate genuine thin strokes
            # (discarding tiny corner slivers < 180 em^2) and enforces >= 90% bbox width/height
            # preservation so delicate left sweeps (人/入/八/心) can NEVER be eroded away.
            # Always guard against the TRUE original glyph bbox (never post-repair bounds)
            orig_w = max(1.0, float(gl.xMax - gl.xMin))
            orig_h = max(1.0, float(gl.yMax - gl.yMin))
            r_protect = max(8.0, min_sw * 0.48)
            thick_seed = geom.buffer(-r_protect, join_style=1, quad_segs=8)
            if thick_seed.is_empty:
                continue
            opened_thick = thick_seed.buffer(r_protect + 1.2, join_style=1, quad_segs=8)
            orig_polys = extract_polygons(geom, min_area=80.0)
            orig_n = len(orig_polys)
            raw_thin = geom.difference(opened_thick)
            thin_list = extract_polygons(raw_thin, min_area=60.0)
            thin_parts = unary_union(thin_list) if thin_list else Polygon()

            best_kept: list[Any] | None = None
            step = 1.5
            cum = step
            while cum <= max_trim + 1e-6:
                slim_core = geom.buffer(-cum, join_style=1, quad_segs=8)
                cand = unary_union([slim_core, thin_parts]) if not thin_parts.is_empty else slim_core
                if cand.is_empty:
                    break
                c_polys = extract_polygons(cand, min_area=80.0)
                c_kept = [p.simplify(0.8, preserve_topology=True) for p in c_polys]
                if not c_kept or len(c_kept) != orig_n:
                    break
                c_merged = unary_union(c_kept)
                # Every original stroke component must survive with >= 30% of its original area
                # (prevents one thin stroke vanishing while another splits and keeping len == orig_n).
                if any(
                    c_merged.intersection(op).area < op.area * 0.30
                    for op in orig_polys
                    if op.geom_type == "Polygon" and op.area >= 80.0
                ):
                    break
                cb = c_merged.bounds
                if (cb[2] - cb[0]) < orig_w * 0.88 or (cb[3] - cb[1]) < orig_h * 0.88:
                    break
                if c_merged.area < geom.area * 0.35 or c_merged.length <= 1.0:
                    break
                best_kept = c_kept
                c_sw = 2.0 * c_merged.area / c_merged.length
                if c_sw <= max_sw:
                    break
                cum += step
            if not best_kept:
                continue
            kept = best_kept
            delta = -cum
        else:
            continue

        # Convert back to TrueType glyph with strict CW outer / CCW hole orientation
        out_contours: list[list[tuple[float, float]]] = []
        for p in kept:
            ext = list(p.exterior.coords)[:-1]
            if len(ext) >= 3:
                # Ensure CW in Y-up TT coords (signed area < 0)
                a2 = sum(ext[k][0]*ext[(k+1)%len(ext)][1] - ext[(k+1)%len(ext)][0]*ext[k][1] for k in range(len(ext)))
                if a2 > 0:
                    ext = ext[::-1]
                # _contours_to_ttglyph expects y-down (asc - y_tt)
                out_contours.append([(x, asc - y) for x, y in ext])
            for interior in p.interiors:
                hole = list(interior.coords)[:-1]
                if len(hole) >= 3 and Polygon(hole).area >= 45.0:
                    a2 = sum(hole[k][0]*hole[(k+1)%len(hole)][1] - hole[(k+1)%len(hole)][0]*hole[k][1] for k in range(len(hole)))
                    if a2 < 0:
                        hole = hole[::-1]
                    out_contours.append([(x, asc - y) for x, y in hole])
        if not out_contours:
            continue

        new_gl = _contours_to_ttglyph(out_contours, int(asc), quadratic_bezier=True)
        glyf[gname] = new_gl
        new_gl.recalcBounds(glyf)
        adv_h, _ = hmtx.metrics[gname]
        hmtx.metrics[gname] = (adv_h, int(new_gl.xMin))
        if vmtx is not None:
            adv_v, _ = vmtx.metrics.get(gname, (int(upm), 0))
            vmtx.metrics[gname] = (adv_v, int(asc - new_gl.yMax))
        if delta > 0:
            boosted += 1
        else:
            trimmed += 1

    return {"boosted": boosted, "trimmed": trimmed}


_NON_CJK_SW_TARGETS: dict[str, dict[str, float]] = {
    "jiuchenggong_oukai": {"ascii_max_sw": 52.0, "punct_max_sw": 54.0, "max_trim": 10.0},
    "lingfei_xiaokai":    {"ascii_max_sw": 38.0, "punct_max_sw": 40.0, "max_trim": 10.0},
    "xuanhe_shoujin":     {"ascii_max_sw": 31.0, "punct_max_sw": 34.0, "max_trim": 11.0},
}


def harmonize_non_cjk_stroke_weight(
    tt: Any,
    style_key: str,
) -> dict[str, int]:
    """Slim over-heavy ASCII and CJK punctuation glyphs so they match Kai/Shoujin body stroke weight."""
    cfg = _NON_CJK_SW_TARGETS.get(style_key)
    if not cfg or "glyf" not in tt:
        return {"ascii_trimmed": 0, "punct_trimmed": 0}

    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"] if "vmtx" in tt else None
    asc = float(tt["hhea"].ascent)
    upm = float(tt["head"].unitsPerEm)
    cmap = tt.getBestCmap() or {}

    punct_cps = {
        0x3001, 0x3002, 0x300A, 0x300B, 0x300C, 0x300D, 0x300E, 0x300F,
        0xFF01, 0xFF08, 0xFF09, 0xFF0C, 0xFF1A, 0xFF1B, 0xFF1F,
        0xFE3D, 0xFE3E, 0xFE3F, 0xFE40, 0xFE10, 0xFE11, 0xFE12, 0xFE13, 0xFE14,
    }
    ascii_trimmed = 0
    punct_trimmed = 0

    for cp, gname in cmap.items():
        is_ascii = 0x0021 <= cp <= 0x007E
        is_punct = cp in punct_cps
        if not (is_ascii or is_punct):
            continue
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            continue
        coords, end_pts, _ = gl.getCoordinates(glyf)
        rings = []
        start = 0
        for ep in end_pts:
            pts = [(float(coords[i][0]), float(coords[i][1])) for i in range(start, ep + 1)]
            start = ep + 1
            if len(pts) >= 3:
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area > 1.0:
                    rings.append((p.area, p))
        if not rings:
            continue
        rings.sort(key=lambda r: -r[0])
        geom = None
        for i, (_, p) in enumerate(rings):
            pt = p.representative_point()
            depth = sum(1 for j in range(i) if rings[j][1].contains(pt))
            geom = (p if geom is None else geom.union(p)) if depth % 2 == 0 else (geom.difference(p) if geom is not None else geom)
        if geom is None or geom.is_empty or geom.length <= 1.0:
            continue

        sw = 2.0 * geom.area / geom.length
        limit = cfg["ascii_max_sw"] if is_ascii else cfg["punct_max_sw"]
        if sw <= limit:
            continue

        orig_y_min = float(gl.yMin)
        orig_polys = extract_polygons(geom, min_area=40.0)
        orig_n = len(orig_polys)
        best_kept = None
        step = 1.5
        cum = step
        while cum <= cfg["max_trim"] + 1e-6:
            cand = geom.buffer(-cum, join_style=2, mitre_limit=3.0, quad_segs=6)
            if cand.is_empty:
                break
            c_polys = extract_polygons(cand, min_area=40.0)
            c_kept = [p.simplify(0.6, preserve_topology=True) for p in c_polys]
            if not c_kept or len(c_kept) != orig_n:
                break
            c_merged = unary_union(c_kept)
            if c_merged.area < geom.area * 0.35 or c_merged.length <= 1.0:
                break
            best_kept = c_kept
            if (2.0 * c_merged.area / c_merged.length) <= limit:
                break
            cum += step
        if not best_kept:
            continue

        out_contours = []
        for p in best_kept:
            ext = list(p.exterior.coords)[:-1]
            if len(ext) >= 3:
                a2 = sum(ext[k][0]*ext[(k+1)%len(ext)][1] - ext[(k+1)%len(ext)][0]*ext[k][1] for k in range(len(ext)))
                if a2 > 0:
                    ext = ext[::-1]
                out_contours.append([(x, asc - y) for x, y in ext])
            for interior in p.interiors:
                hole = list(interior.coords)[:-1]
                if len(hole) >= 3 and Polygon(hole).area >= 30.0:
                    a2 = sum(hole[k][0]*hole[(k+1)%len(hole)][1] - hole[(k+1)%len(hole)][0]*hole[k][1] for k in range(len(hole)))
                    if a2 < 0:
                        hole = hole[::-1]
                    out_contours.append([(x, asc - y) for x, y in hole])
        if not out_contours:
            continue

        new_gl = _contours_to_ttglyph(out_contours, int(asc), quadratic_bezier=True)
        # Re-anchor ASCII baseline if trimmed so letters/digits never float above y=0
        if is_ascii and abs(orig_y_min) <= 15.0:
            new_gl.recalcBounds(glyf)
            dy = int(round(orig_y_min - float(new_gl.yMin)))
            if dy != 0:
                coords_n, _ep_n, _fl_n = new_gl.getCoordinates(glyf)
                for idx_c in range(len(coords_n)):
                    coords_n[idx_c] = (coords_n[idx_c][0], coords_n[idx_c][1] + dy)
                new_gl.coordinates = coords_n
        glyf[gname] = new_gl
        new_gl.recalcBounds(glyf)
        adv_h, _ = hmtx.metrics[gname]
        hmtx.metrics[gname] = (adv_h, int(new_gl.xMin))
        if vmtx is not None and gname in vmtx.metrics:
            adv_v, _ = vmtx.metrics[gname]
            vmtx.metrics[gname] = (adv_v, int(asc - new_gl.yMax))
        if is_ascii:
            ascii_trimmed += 1
        else:
            punct_trimmed += 1

    return {"ascii_trimmed": ascii_trimmed, "punct_trimmed": punct_trimmed}


_MINIMAL_STROKE_CJK = frozenset(
    "一二乙丨丶丿乛乚十丁七八九人入几刀力匕卜厂又了乃刁乜儿匚卩厶"
    "三上下干工土士大寸小山川千万丈也于亡凡丸义之么丫夕久尸弓己已巳"
    "巾幺广弋才女子口氵亻刂冫冖讠阝廴凵冂勹犭扌艹纟钅饣辶彳忄灬亠宀"
)


def audit_font_visual_harmony(
    tt: Any,
    style_key: str,
    source_tt: Any = None,
) -> dict[str, Any]:
    """Shift-left visual harmony QA gate across TrueType winding, bounds, and stroke-weight balance."""
    from shapely.geometry import Polygon

    glyf = tt["glyf"]
    cmap = tt.getBestCmap() or {}
    bad_outer = 0
    bad_hole = 0
    oob = 0
    empty_cjk = 0
    tiny_pinholes: list[tuple[str, float]] = []
    thin_fragile: list[tuple[str, float]] = []
    oversized_cjk: list[tuple[str, int]] = []
    cjk_sws: list[tuple[str, float]] = []
    cjk_areas: list[tuple[str, float]] = []
    cjk_area_map: dict[int, float] = {}

    def _geom_and_winding(gname: str, target_glyf: Any = None) -> tuple[Any, bool, bool, float | None]:
        g_tbl = glyf if target_glyf is None else target_glyf
        gl = g_tbl[gname]
        coords, end_pts, _ = gl.getCoordinates(g_tbl)
        rings = []
        start = 0
        for ep in end_pts:
            pts = [(float(coords[i][0]), float(coords[i][1])) for i in range(start, ep + 1)]
            start = ep + 1
            if len(pts) >= 3:
                a2 = sum(pts[i][0]*pts[(i+1)%len(pts)][1] - pts[(i+1)%len(pts)][0]*pts[i][1] for i in range(len(pts)))
                p = Polygon(pts)
                if not p.is_valid:
                    p = p.buffer(0)
                for sp in extract_polygons(p, min_area=1.0):
                    rings.append((a2 * 0.5, sp.area, sp))
        rings.sort(key=lambda r: -r[1])
        geom = None
        bo = bh = False
        min_hole_area: float | None = None
        for i, (sa, pa, p) in enumerate(rings):
            pt = p.representative_point()
            depth = sum(1 for j in range(i) if rings[j][2].contains(pt))
            if depth % 2 == 0:
                if sa > 0:
                    bo = True
                geom = p if geom is None else geom.union(p)
            else:
                if sa < 0:
                    bh = True
                if 0.0 < pa < 220.0:
                    min_hole_area = pa if min_hole_area is None else min(min_hole_area, pa)
                if geom is not None:
                    geom = geom.difference(p)
        return geom, bo, bh, min_hole_area

    for cp, gname in cmap.items():
        if not (0x4E00 <= cp <= 0x9FFF):
            continue
        gl = glyf[gname]
        if getattr(gl, "numberOfContours", 0) <= 0:
            empty_cjk += 1
            continue
        if gl.yMin < -120 or gl.yMax > 880 or gl.xMin < 0 or gl.xMax > 1000:
            oob += 1
        bw = int(gl.xMax - gl.xMin)
        bh_box = int(gl.yMax - gl.yMin)
        if bw > 930 or bh_box > 930:
            oversized_cjk.append((chr(cp), max(bw, bh_box)))
        geom, bo, bh, min_hole = _geom_and_winding(gname)
        if bo:
            bad_outer += 1
        if bh:
            bad_hole += 1
        if min_hole is not None:
            tiny_pinholes.append((chr(cp), round(min_hole, 1)))
        if geom is not None and not geom.is_empty and geom.length > 1.0:
            ch = chr(cp)
            sw_val = 2.0 * geom.area / geom.length
            cjk_sws.append((ch, sw_val))
            cjk_areas.append((ch, geom.area))
            cjk_area_map[cp] = geom.area
            if geom.area > 5000.0 and sw_val < 16.0:
                thin_fragile.append((ch, round(sw_val, 1)))

    cjk_sws.sort(key=lambda x: x[1])
    cjk_areas.sort(key=lambda x: x[1])
    med = cjk_sws[len(cjk_sws) // 2][1] if cjk_sws else 1.0
    med_area = cjk_areas[len(cjk_areas) // 2][1] if cjk_areas else 0.0
    is_kai = style_key in _KAI_STROKE_WEIGHT_GUARD
    heavy = [(c, round(s, 1)) for c, s in cjk_sws if s > med * 1.42] if is_kai else []
    thin = [(c, round(s, 1)) for c, s in cjk_sws if s < med * 0.58] if is_kai else []

    # Low-ink / collapsed-body guard (catches missing strokes or GeometryCollection drops)
    low_ink_floor = max(14000.0, med_area * 0.14) if med_area > 0 else 0.0
    low_ink = [
        (c, round(a))
        for c, a in cjk_areas
        if a < low_ink_floor and c not in _MINIMAL_STROKE_CJK
    ]

    # Optional source-retention guard when source_tt is supplied
    source_drops: list[tuple[str, float]] = []
    if source_tt is not None:
        src_cmap = source_tt.getBestCmap() or {}
        src_glyf = source_tt["glyf"]
        min_ret = 0.28 if style_key == "xuanhe_shoujin" else (0.34 if is_kai else 0.52)
        for cp, out_area in cjk_area_map.items():
            sg = src_cmap.get(cp)
            if not sg or getattr(src_glyf[sg], "numberOfContours", 0) <= 0:
                continue
            s_geom, _, _, _ = _geom_and_winding(sg, src_glyf)
            if s_geom is not None and not s_geom.is_empty and s_geom.area >= 30000.0:
                ratio = out_area / s_geom.area
                if ratio < min_ret:
                    source_drops.append((chr(cp), round(ratio, 2)))
        source_drops.sort(key=lambda x: x[1])

    asc_sws = []
    asc_all: list[tuple[str, float]] = []
    for cp_a in range(0x30, 0x7B):
        ch_a = chr(cp_a)
        if not ch_a.isalnum():
            continue
        gn = cmap.get(cp_a)
        if gn and getattr(glyf[gn], "numberOfContours", 0) > 0:
            g, _, _, _ = _geom_and_winding(gn)
            if g is not None and not g.is_empty and g.length > 1.0:
                sw_a = 2.0 * g.area / g.length
                asc_all.append((ch_a, sw_a))
                if ch_a in "0123456789AHMXYagm":
                    asc_sws.append(sw_a)
    ascii_ratio = (sum(asc_sws) / len(asc_sws) / med) if asc_sws else 1.0
    asc_all_sorted = sorted(asc_all, key=lambda x: x[1])
    asc_med = asc_all_sorted[len(asc_all_sorted) // 2][1] if asc_all_sorted else 0.0
    ascii_sw_outliers = [
        (c, round(s, 1)) for c, s in asc_all_sorted if asc_med > 0 and s > asc_med * 1.32
    ]

    tiny_pinholes.sort(key=lambda x: x[1])
    thin_fragile.sort(key=lambda x: x[1])
    oversized_cjk.sort(key=lambda x: -x[1])

    passed = (
        bad_outer == 0
        and bad_hole == 0
        and oob == 0
        and empty_cjk == 0
        and len(thin) == 0
        and len(low_ink) == 0
        and len(source_drops) == 0
        and len(tiny_pinholes) == 0
        and len(thin_fragile) == 0
        and len(oversized_cjk) == 0
        and len(ascii_sw_outliers) == 0
    )
    if is_kai:
        passed = passed and (len(heavy) <= max(5, int(len(cjk_sws) * 0.005))) and (ascii_ratio <= 1.50)

    return {
        "passed": passed,
        "bad_outer_winding": bad_outer,
        "bad_hole_winding": bad_hole,
        "out_of_bounds": oob,
        "empty_cjk_glyphs": empty_cjk,
        "cjk_median_sw": round(med, 1),
        "cjk_median_area": round(med_area),
        "kai_heavy_outliers": len(heavy),
        "kai_thin_outliers": len(thin),
        "low_ink_outliers": len(low_ink),
        "worst_low_ink": low_ink[:8],
        "source_area_drop_outliers": len(source_drops),
        "worst_source_drops": source_drops[:8],
        "tiny_pinhole_outliers": len(tiny_pinholes),
        "worst_tiny_pinholes": tiny_pinholes[:8],
        "thin_fragile_outliers": len(thin_fragile),
        "worst_thin_fragile": thin_fragile[:8],
        "oversized_cjk_outliers": len(oversized_cjk),
        "worst_oversized_cjk": oversized_cjk[:8],
        "worst_heavy": heavy[-6:][::-1],
        "ascii_to_cjk_sw_ratio": round(ascii_ratio, 2),
        "ascii_sw_outliers": len(ascii_sw_outliers),
        "worst_ascii_sw": ascii_sw_outliers[-6:][::-1],
    }


def _adjust_basic_glyph_contours(
    cp: int,
    contours: list[list[tuple[float, float]]],
    *,
    upm: float = 1000.0,
    ascender: float = 880.0,
) -> list[list[tuple[float, float]]]:
    if not contours:
        return contours
    dx = _BASIC_GLYPH_DX.get(cp)
    if dx:
        contours = [[(x + dx, y) for x, y in ring] for ring in contours]

    # 1. Harmonize ASCII Latin & digits around the baseline (y_ir = ascender)
    if 0x21 <= cp <= 0x7E:
        s = _ASCII_OPTICAL_SCALE
        return [
            [(x * s, ascender + (y - ascender) * s) for x, y in ring]
            for ring in contours
        ]

    # 2. Harmonize tall symmetric horizontal CJK brackets to <= 0.78 em centered on midline
    if cp in _HORIZONTAL_TALL_OPEN_BRACKETS or cp in _HORIZONTAL_TALL_CLOSE_BRACKETS:
        pts = [pt for ring in contours for pt in ring]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        h = max(1.0, max(ys) - min(ys))
        scale = min(1.0, (upm * 0.78) / h)
        anchor_x = max(xs) if cp in _HORIZONTAL_TALL_OPEN_BRACKETS else min(xs)
        cy_src = 0.5 * (min(ys) + max(ys))
        cy_dst = upm * 0.5
        return [
            [
                (
                    anchor_x + (x - anchor_x) * scale,
                    cy_dst + (y - cy_src) * scale,
                )
                for x, y in ring
            ]
            for ring in contours
        ]

    # 3. Keep horizontal fullwidth semicolon (U+FF1B) within descender bounds (<= 0.64 em)
    if cp == 0xFF1B:
        pts = [pt for ring in contours for pt in ring]
        xs = [pt[0] for pt in pts]
        ys = [pt[1] for pt in pts]
        h = max(1.0, max(ys) - min(ys))
        if h > upm * 0.64:
            scale = (upm * 0.64) / h
            cx = 0.5 * (min(xs) + max(xs))
            cy_src = 0.5 * (min(ys) + max(ys))
            # Keep bottom safely above font descender (y_ir <= upm - 40 => y_tt >= -80)
            scaled = [
                [(cx + (x - cx) * scale, cy_src + (y - cy_src) * scale) for x, y in ring]
                for ring in contours
            ]
            s_max_y = max(pt[1] for ring in scaled for pt in ring)
            dy = min(0.0, (upm - 40.0) - s_max_y)
            return [[(x, y + dy) for x, y in ring] for ring in scaled]

    return contours


def _thin_basic_glyph_contours(
    contours: list[list[tuple[float, float]]],
    inset_em: float,
    *,
    preserve_baseline: bool = False,
) -> list[list[tuple[float, float]]]:
    """Optically thin basic Latin/digit/punctuation contours for slender calligraphic styles."""
    if inset_em <= 0.5 or not contours:
        return contours
    try:
        from shapely.geometry import Polygon
        from shapely.geometry.polygon import orient

        orig_max_y = max(pt[1] for ring in contours for pt in ring)
        geom = None
        for ring in contours:
            if len(ring) < 3:
                continue
            p = Polygon(ring).buffer(0)
            if p.is_empty or p.area < 1.0:
                continue
            geom = p if geom is None else geom.symmetric_difference(p)
        if geom is None or geom.is_empty or geom.area < 1.0:
            return contours
        orig_polys = [geom] if geom.geom_type == "Polygon" else [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and g.area > 1.0]
        if not orig_polys:
            return contours
        eroded = geom.buffer(-float(inset_em), join_style=2, mitre_limit=2.0)
        if eroded.is_empty or eroded.area < geom.area * 0.40:
            return contours
        new_polys = [eroded] if eroded.geom_type == "Polygon" else [g for g in getattr(eroded, "geoms", []) if g.geom_type == "Polygon" and g.area > 1.0]
        # Preserve component topology: never snap a stroke in two or drop a dot
        if len(new_polys) != len(orig_polys):
            return contours
        out: list[list[tuple[float, float]]] = []
        for poly in new_polys:
            op = orient(poly, sign=-1.0)
            ext = [(round(float(x), 2), round(float(y), 2)) for x, y in list(op.exterior.coords)[:-1]]
            if len(ext) >= 3:
                out.append(ext)
            for hole in op.interiors:
                hr = [(round(float(x), 2), round(float(y), 2)) for x, y in list(hole.coords)[:-1]]
                if len(hr) >= 3:
                    out.append(hr)
        if not out:
            return contours
        if preserve_baseline:
            # Uniform erosion lifts flat Latin/digit stems off the baseline by ~inset_em;
            # re-anchor bottom edge back onto the original baseline.
            new_max_y = max(pt[1] for ring in out for pt in ring)
            dy = max(0.0, min(float(inset_em) * 1.25, orig_max_y - new_max_y))
            if dy > 0.1:
                out = [[(x, round(y + dy, 2)) for x, y in ring] for ring in out]
        return out
    except Exception:  # noqa: BLE001
        return contours


def _inject_basic_glyphs(
    glyph_order: list[str],
    glyf_table: dict[str, Any],
    hmtx: dict[str, tuple[int, int]],
    vmtx: dict[str, tuple[int, int]],
    cmap: dict[int, str],
    *,
    ascender: int,
    upm: int,
    slender_inset_em: float = 0.0,
    out_contours: dict[int, list[list[tuple[float, float]]]] | None = None,
) -> int:
    """Add ASCII and full-width punctuation glyphs so the font is usable in layout."""
    data = _load_basic_glyphs()
    added = 0
    glyph_specs = dict(data.get("glyphs") or {})
    for cp_extra, spec_extra in _EXTRA_BASIC_GLYPHS.items():
        cp_hex_extra = f"{cp_extra:04X}"
        if cp_hex_extra not in glyph_specs:
            if cp_extra == 0x00B7:
                spec_extra = {
                    "advance": int(spec_extra.get("advance") or upm),
                    "contours": [_middle_dot_contour(float(upm))],
                }
            glyph_specs[cp_hex_extra] = spec_extra
    for cp_hex, spec in glyph_specs.items():
        try:
            cp = int(cp_hex, 16)
        except ValueError:
            continue
        if cp in cmap or cp == 0x20:
            continue
        gname = f"uni{cp_hex}"
        if gname in glyf_table:
            continue
        ctrs = [
            [(float(p[0]), float(p[1])) for p in ring]
            for ring in (spec.get("contours") or [])
        ]
        if cp in (0x2014, 0x2015):
            # GB/T 15834 seamless 2-em Chinese dash: full-em advance with 4-em overlap bleed
            # centered at CJK optical midline (y_canvas = upm * 0.5 -> y_tt = ascender - upm * 0.5).
            half_h = max(16.0, 31.0 - float(slender_inset_em))
            cy = float(upm) * 0.5
            ctrs = [[(-4.0, cy - half_h), (float(upm) + 4.0, cy - half_h), (float(upm) + 4.0, cy + half_h), (-4.0, cy + half_h)]]
        else:
            ctrs = _adjust_basic_glyph_contours(cp, ctrs, upm=float(upm), ascender=float(ascender))
            if slender_inset_em > 0.5:
                ctrs = _thin_basic_glyph_contours(
                    ctrs,
                    slender_inset_em,
                    preserve_baseline=(0x21 <= cp <= 0x7E),
                )
        if not ctrs:
            continue
        try:
            ttg = _contours_to_ttglyph(ctrs, ascender=ascender)
        except Exception:  # noqa: BLE001 - skip degenerate source contour
            continue
        if getattr(ttg, "numberOfContours", 0) <= 0:
            continue
        raw_adv = int(upm) if cp in (0x2014, 0x2015) else int(spec.get("advance") or upm)
        adv = max(1, int(round(raw_adv * _ASCII_OPTICAL_SCALE))) if (0x21 <= cp <= 0x7E) else raw_adv
        lsb = int(getattr(ttg, "xMin", 0) or 0)
        tsb = int(ascender - int(getattr(ttg, "yMax", ascender) or ascender))
        glyph_order.append(gname)
        glyf_table[gname] = ttg
        hmtx[gname] = (adv, lsb)
        vmtx[gname] = (int(upm), tsb)
        cmap[cp] = gname
        if out_contours is not None:
            out_contours[cp] = ctrs
        added += 1
    return added


def _build_vertical_gsub_features(
    fb: FontBuilder,
    vert_map: dict[str, str],
    calt_pairs: list[tuple[str, str]] | None = None,
) -> list[str]:
    """Attach real OpenType GSUB `vert`, `vrt2` and optional `calt` features in one FEA compile.

    FeaLib's addOpenTypeFeaturesFromString replaces the whole GSUB table, so vertical and
    calt features must be compiled together or the later call silently drops `vert`/`vrt2`.
    """
    from fontTools.feaLib.builder import addOpenTypeFeaturesFromString

    lines = ["languagesystem DFLT dflt;", "languagesystem hani dflt;"]
    has_vert = False
    if vert_map:
        has_vert = True
        rules = [f"sub {src} by {dst};" for src, dst in vert_map.items() if src != dst]
        if not rules:
            # Keep a valid GSUB table with a harmless identity rule when a font only contains ideographs.
            src = next(iter(vert_map))
            rules = [f"sub {src} by {src};"]
        body = " ".join(rules)
        lines.append(f"feature vert {{ {body} }} vert;")
        lines.append(f"feature vrt2 {{ {body} }} vrt2;")
    if calt_pairs:
        base_names = " ".join(b for b, _ in calt_pairs)
        alt_names = " ".join(a for _, a in calt_pairs)
        lines.append(f"@REPEAT_CHARS = [{base_names}];")
        lines.append(f"@REPEAT_CHARS_ALT1 = [{alt_names}];")
        lines.append("feature calt {")
        lines.append("    sub @REPEAT_CHARS @REPEAT_CHARS' by @REPEAT_CHARS_ALT1;")
        lines.append("} calt;")
        lines.append("feature ss01 {")
        lines.append("    sub @REPEAT_CHARS by @REPEAT_CHARS_ALT1;")
        lines.append("} ss01;")
    kern_map: dict[tuple[str, str], int] = {
        ("uni0041", "uni0056"): -60, ("uni0041", "uni0059"): -40,
        ("uni0046", "uni0041"): -50, ("uni0046", "uni0065"): -40,
        ("uni004C", "uni0054"): -60, ("uni0050", "uni0041"): -60,
        ("uni0054", "uni006F"): -50, ("uni0056", "uni0041"): -70,
        ("uni0056", "uni0065"): -50, ("uni0057", "uni0041"): -60,
        ("uni0059", "uni0061"): -40, ("uni0059", "uni006F"): -40,
        ("uni0030", "uni0030"): -20,
    }
    # CLREQ / GB/T 15834 consecutive CJK punctuation squeezing (avoids double-em gaps)
    _cjk_stops = ("uni3002", "uniFF0C", "uni3001", "uniFF1A", "uniFF1B", "uniFF01", "uniFF1F")
    _cjk_open = ("uni201C", "uni2018", "uni300A", "uniFF08", "uni3010", "uni300C", "uni300E")
    _cjk_close = ("uni201D", "uni2019", "uni300B", "uniFF09", "uni3011", "uni300D", "uni300F")
    for s in _cjk_stops:
        for c in ("uni201D", "uni2019"):
            kern_map[(s, c)] = -450
        for o in _cjk_open:
            kern_map[(s, o)] = -360
    for c in _cjk_close:
        for s in _cjk_stops:
            kern_map[(c, s)] = -420
        for o in _cjk_open:
            kern_map[(c, o)] = -400
        for c2 in _cjk_close:
            kern_map[(c, c2)] = -400
    for o in _cjk_open:
        for o2 in _cjk_open:
            kern_map[(o, o2)] = -360
    present = set(fb.font.getGlyphOrder())
    cjk_kern_pairs = [
        (a, b, v) for (a, b), v in kern_map.items()
        if a in present and b in present and (a in _cjk_stops or a in _cjk_open or a in _cjk_close)
    ]
    valid_kern = [(a, b, v) for (a, b), v in kern_map.items() if a in present and b in present]
    if valid_kern:
        lines.append("feature kern {")
        for a, b, v in valid_kern:
            lines.append(f"    pos {a} {b} {v};")
        lines.append("} kern;")
    # Geometry-driven OpenType `palt` (proportional horizontal CJK punctuation)
    # and `vpal` (proportional vertical CJK punctuation) with 80-em optical breathing margin.
    glyf_tbl = fb.font["glyf"] if "glyf" in fb.font else None
    upm_val = int(fb.font["head"].unitsPerEm) if "head" in fb.font else 1000
    asc_val = int(fb.font["hhea"].ascent) if "hhea" in fb.font else 880
    desc_val = int(fb.font["hhea"].descent) if "hhea" in fb.font else -120
    palt_rules: list[str] = []
    vpal_rules: list[str] = []
    if glyf_tbl is not None:
        for g in _cjk_open:
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                trim_l = max(0, min(420, int(glyf_tbl[g].xMin) - 80))
                if trim_l >= 60:
                    palt_rules.append(f"    pos {g} <-{trim_l} 0 -{trim_l} 0>;")
        for g in (*_cjk_close, *_cjk_stops):
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                trim_r = max(0, min(440, (upm_val - int(glyf_tbl[g].xMax)) - 80))
                if trim_r >= 60:
                    palt_rules.append(f"    pos {g} <0 0 -{trim_r} 0>;")
        _vert_open = ("uniFE3D", "uniFE3F", "uniFE35", "uniFE3B", "uniFE41", "uniFE43", "uniFE39")
        _vert_close = ("uniFE3E", "uniFE40", "uniFE36", "uniFE3C", "uniFE42", "uniFE44", "uniFE3A", "uniFE10", "uniFE11", "uniFE12")
        for g in _vert_open:
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                tsb = asc_val - int(glyf_tbl[g].yMax)
                trim_t = max(0, min(380, tsb - 80))
                if trim_t >= 60:
                    vpal_rules.append(f"    pos {g} <0 {trim_t} 0 -{trim_t}>;")
        for g in _vert_close:
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                bsb = int(glyf_tbl[g].yMin) - desc_val
                trim_b = max(0, min(380, bsb - 80))
                if trim_b >= 60:
                    vpal_rules.append(f"    pos {g} <0 0 0 -{trim_b}>;")
    halt_rules: list[str] = []
    vhal_rules: list[str] = []
    if glyf_tbl is not None:
        half_em = upm_val // 2
        for g in _cjk_open:
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                if int(glyf_tbl[g].xMin) >= half_em - 40:
                    halt_rules.append(f"    pos {g} <-{half_em} 0 -{half_em} 0>;")
        for g in (*_cjk_close, *_cjk_stops):
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                if int(glyf_tbl[g].xMax) <= half_em + 40:
                    halt_rules.append(f"    pos {g} <0 0 -{half_em} 0>;")
        for g in (*_vert_open, *_vert_close):
            if g in present and g in glyf_tbl and getattr(glyf_tbl[g], "numberOfContours", 0) > 0:
                gl = glyf_tbl[g]
                h = int(gl.yMax) - int(gl.yMin)
                tsb = asc_val - int(gl.yMax)
                bsb = int(gl.yMin) - desc_val
                if bsb >= half_em - 40:
                    vhal_rules.append(f"    pos {g} <0 0 0 -{half_em}>;")
                elif tsb >= half_em - 40:
                    vhal_rules.append(f"    pos {g} <0 {half_em} 0 -{half_em}>;")
                elif h <= half_em - 20:
                    dy = max(0, min(half_em, tsb - (half_em - h) // 2))
                    vhal_rules.append(f"    pos {g} <0 {dy} 0 -{half_em}>;")
    # Neutralize default CJK punctuation `kern` when `palt` or `halt` is active so HarfBuzz/browsers
    # (where `kern` is enabled by default) never double-squeeze consecutive punctuation into overlap.
    cancel_kern_rules = [f"    pos {a} {b} {-v};" for a, b, v in cjk_kern_pairs]
    if palt_rules:
        lines.append("feature palt {")
        lines.extend(palt_rules)
        if cancel_kern_rules:
            lines.append("  lookup palt_cancel_cjk_kern {")
            lines.extend(cancel_kern_rules)
            lines.append("  } palt_cancel_cjk_kern;")
        lines.append("} palt;")
    if vpal_rules:
        lines.append("feature vpal {")
        lines.extend(vpal_rules)
        lines.append("} vpal;")
    if halt_rules:
        lines.append("feature halt {")
        lines.extend(halt_rules)
        if cancel_kern_rules:
            lines.append("  lookup halt_cancel_cjk_kern {")
            lines.extend(cancel_kern_rules)
            lines.append("  } halt_cancel_cjk_kern;")
        lines.append("} halt;")
    if vhal_rules:
        lines.append("feature vhal {")
        lines.extend(vhal_rules)
        lines.append("} vhal;")
    if not has_vert and not calt_pairs and not valid_kern and not palt_rules and not vpal_rules and not halt_rules and not vhal_rules:
        return []
    addOpenTypeFeaturesFromString(fb.font, "\n".join(lines))
    feats = []
    if has_vert:
        feats.extend(["vert", "vrt2"])
    if valid_kern:
        feats.append("kern")
    if palt_rules:
        feats.append("palt")
    if vpal_rules:
        feats.append("vpal")
    if halt_rules:
        feats.append("halt")
    if vhal_rules:
        feats.append("vhal")
    return feats





# Preferred ink coverage band for compiled CJK glyphs (em-square ink area / em^2).
# Values outside the band are tried after other duplicate candidates; they are only
# used as a last resort so a character is never dropped from the cmap.
_PREFERRED_AREA_MIN = 0.012
_PREFERRED_AREA_MAX = 0.55
# Optical ink-weight normalisation (applied after candidate selection): heavy blobs are
# optically eroded and sparse glyphs gently expanded so the em ink ratio distribution
# converges (the v13 audit measured CV 28.8%-35.9%; release gate is <=15%).
_INK_NORM_TARGET = 0.24
_INK_NORM_TOLERANCE = 0.035
_INK_NORM_FACTOR_MIN = 0.50
_INK_NORM_FACTOR_MAX = 1.50
_INK_NORM_MAX_RETRIES = 2

# Final outline cache revision: bumped when post-compilation outline guards change.
_FINAL_CACHE_REV = 4
# Rubbing/Hough fence artifact guard.  A fence glyph emits many thin, tall contour
# slivers (w<25 UPM, h>=30 UPM, h/w>3.4), which come from high-frequency zigzag
# oscillation in Stage 1 Hough centreline tracking.  Detect and repair at compile
# time so the release gate ("vertical stripe artifacts = 0") holds without a
# multi-hour upstream stage rerun.
_FENCE_THIN_W = 25.0
_FENCE_THIN_H = 30.0
_FENCE_THIN_ASPECT = 3.4
_FENCE_MIN_THIN = 3


def _is_thin_bar_ring(ring: Any) -> bool:
    if not ring or len(ring) < 3:
        return False
    xs = [float(p[0]) for p in ring]
    ys = [float(p[1]) for p in ring]
    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    return w < _FENCE_THIN_W and h >= _FENCE_THIN_H and h / max(1.0, w) > _FENCE_THIN_ASPECT


def _thin_bar_contour_count(ctrs: Any) -> int:
    return sum(1 for ring in ctrs if _is_thin_bar_ring(ring))


def _ring_signed_area(ring: Any) -> float:
    n = len(ring)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x0, y0 = float(ring[i][0]), float(ring[i][1])
        x1, y1 = float(ring[(i + 1) % n][0]), float(ring[(i + 1) % n][1])
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def _filter_thin_bar_contours(ctrs: Any, min_keep_ratio: float = 0.55) -> Any:
    """Drop thin fence slivers only when sufficient real ink mass remains."""
    kept = [ring for ring in ctrs if not _is_thin_bar_ring(ring)]
    if not kept:
        return ctrs
    tot = sum(_ring_signed_area(ring) for ring in ctrs)
    kept_area = sum(_ring_signed_area(ring) for ring in kept)
    if tot > 1.0 and kept_area / tot < min_keep_ratio:
        return ctrs
    return kept


def _is_zigzag_stroke(centerline: Any, width: float) -> tuple[bool, int]:
    """Detect Hough spine oscillation: monotonic advance on one axis, rapid flips on the other."""
    pts = []
    for p in centerline or []:
        try:
            pts.append((float(p[0]), float(p[1])))
        except (TypeError, ValueError, IndexError):
            continue
    if len(pts) < 8 or width >= 22.0:
        return False, 0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    rx = max(xs) - min(xs)
    ry = max(ys) - min(ys)
    # In Hough spine oscillation the cross-axis excursion dwarfs the forward
    # advance, so the *shorter* span is the monotonic travel axis.
    axis = 0 if rx <= ry else 1
    mono = (abs(xs[-1] - xs[0]) / max(1.0, rx)) if axis == 0 else (abs(ys[-1] - ys[0]) / max(1.0, ry))
    cross = ys if axis == 0 else xs
    d = [cross[i + 1] - cross[i] for i in range(len(cross) - 1)]
    ad = [abs(v) for v in d]
    ad_sorted = sorted(ad)
    med_step = ad_sorted[len(ad_sorted) // 2] or 1.0
    flips = 0
    for i in range(len(d) - 1):
        if (
            d[i] * d[i + 1] < 0
            and ad[i] > med_step * 0.5
            and ad[i + 1] > med_step * 0.5
        ):
            flips += 1
    cross_std = (sum((v - sum(cross) / len(cross)) ** 2 for v in cross) / len(cross)) ** 0.5
    return bool(mono >= 0.55 and flips >= 4 and cross_std >= max(60.0, 4.0 * width)), axis


def _sanitize_zigzag_strokes(ir_doc: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Collapse oscillating Hough centreline spurs into a single median trend stroke."""
    strokes = ir_doc.get("strokes") or []
    if not strokes:
        return ir_doc, 0
    med_widths = []
    for st in strokes:
        if not isinstance(st, dict):
            continue
        ws = [float(x) for x in (st.get("widths_em") or []) if isinstance(x, (int, float))]
        if ws:
            ws.sort()
            med_widths.append(ws[len(ws) // 2])
    good = [w for w in med_widths if w >= 20.0]
    good.sort()
    target_w = good[len(good) // 2] if good else 40.0
    out = dict(ir_doc)
    new_strokes: list[Any] = []
    n_fixed = 0
    for st in strokes:
        if not isinstance(st, dict):
            new_strokes.append(st)
            continue
        ws = [float(x) for x in (st.get("widths_em") or []) if isinstance(x, (int, float))]
        w = (sorted(ws)[len(ws) // 2] if ws else 40.0)
        zig, axis = _is_zigzag_stroke(st.get("centerline_em") or [], w)
        if not zig:
            new_strokes.append(st)
            continue
        pts = []
        for p in st.get("centerline_em") or []:
            try:
                pts.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError, IndexError):
                continue
        vals = [p[axis] for p in pts]
        lo, hi = min(vals), max(vals)
        nb = 5
        edges = [lo + (hi - lo) * k / nb for k in range(nb + 1)]
        trend: list[list[float]] = []
        for k in range(nb):
            sel = [p for p in pts if edges[k] <= p[axis] < edges[k + 1] or (k == nb - 1 and p[axis] >= edges[k])]
            if not sel:
                continue
            cross_sorted = sorted(p[1 - axis] for p in sel)
            cm = cross_sorted[len(cross_sorted) // 2]
            main_sorted = sorted(p[axis] for p in sel)
            mm = main_sorted[len(main_sorted) // 2]
            trend.append([mm, cm] if axis == 0 else [cm, mm])
        if len(trend) < 2:
            new_strokes.append(st)
            continue
        ns = dict(st)
        ns["centerline_em"] = [[round(x, 1), round(y, 1)] for x, y in trend]
        rw = round(max(12.0, target_w * 0.65), 1)
        ns["widths_em"] = [rw] * len(trend)
        ns["width_left_em"] = [round(rw * 0.5, 1)] * len(trend)
        ns["width_right_em"] = [round(rw * 0.5, 1)] * len(trend)
        new_strokes.append(ns)
        n_fixed += 1
    out["strokes"] = new_strokes
    return out, n_fixed


def _strip_ir_frame_strokes(ir_doc: dict[str, Any]) -> tuple[dict[str, Any], int]:
    """Drop spurious top border-line strokes mis-segmented from scanned pages."""
    strokes = ir_doc.get("strokes") or []
    if not strokes:
        return ir_doc, 0
    keep: list[Any] = []
    removed = 0
    for st in strokes:
        if not isinstance(st, dict):
            keep.append(st)
            continue
        pts = []
        for p in st.get("centerline_em") or []:
            try:
                pts.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError, IndexError):
                continue
        drop = False
        if len(pts) >= 2:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ws = [float(x) for x in (st.get("widths_em") or []) if isinstance(x, (int, float))]
            wm = sorted(ws)[len(ws) // 2] if ws else 40.0
            if (
                (max(ys) - min(ys)) < 25.0
                and (sum(ys) / len(ys)) < 45.0
                and (max(xs) - min(xs)) > 800.0
                and wm < 45.0
            ):
                drop = True
        if drop:
            removed += 1
        else:
            keep.append(st)
    if not removed:
        return ir_doc, 0
    out = dict(ir_doc)
    out["strokes"] = keep
    return out, removed


def _guard_fence_artifacts(
    ctrs: Any,
    ir_doc: dict[str, Any],
    ch_val: str,
    compile_direct: Any,
    finalize_contours: Any,
) -> tuple[Any, str | None]:
    """Repair visible vertical-fence / barcode artifacts in compiled CJK outlines."""
    if not _is_cjk_ideograph(ch_val) or not ctrs:
        return ctrs, None
    n0 = _thin_bar_contour_count(ctrs)
    if n0 < _FENCE_MIN_THIN:
        return ctrs, None
    best_ctrs, best_n = ctrs, n0
    fixed_ir, n_fixed = _sanitize_zigzag_strokes(ir_doc or {})
    if n_fixed:
        try:
            c2 = compile_direct(fixed_ir, ch_val)
            c2 = finalize_contours(c2, ch_val, fixed_ir)
            n2 = _thin_bar_contour_count(c2)
            if n2 < best_n:
                best_ctrs, best_n = c2, n2
        except Exception:  # noqa: BLE001 - keep the original outline
            pass
    if best_n >= _FENCE_MIN_THIN:
        c3 = _filter_thin_bar_contours(best_ctrs)
        n3 = _thin_bar_contour_count(c3)
        if n3 < best_n:
            best_ctrs, best_n = c3, n3
    if best_ctrs is ctrs:
        return ctrs, None
    return best_ctrs, f"fence_guard:{ch_val}:{n0}->{best_n}"


def _load_lr_structure_chars(cfg: Any) -> set[str]:
    """Load GB2312 left-right (⿰) characters from the chassis structural priors."""
    try:
        p = Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl"
        if not p.exists():
            return set()
        gb = gb2312_hanzi_set()
        out: set[str] = set()
        with p.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("structure_op") == "⿰" or row.get("ids_operator") == "⿰":
                    ch = str(row.get("char") or "")
                    if ch in gb:
                        out.add(ch)
        return out
    except Exception:  # noqa: BLE001 - structural priors are optional
        return set()


def _is_cjk_ideograph(ch: str) -> bool:
    if len(ch) != 1:
        return False
    cp = ord(ch)
    return 0x3400 <= cp <= 0x9FFF


def _scale_stroke_widths_ir(ir_doc: dict[str, Any], factor: float) -> dict[str, Any]:
    """Return a copy of a glyph IR with every stroke width scaled by ``factor``.

    Scaling ribbon widths preserves stroke topology (unlike outline erosion, which can
    erase thin dots or collapse counters) and is the natural lever for optical ink-weight
    equalisation.
    """
    f = float(factor)
    out = dict(ir_doc)
    new_strokes: list[Any] = []
    width_keys = (
        "widths_em",
        "widths",
        "width_left_em",
        "width_right_em",
        "width_left",
        "width_right",
        "width_em",
    )
    for st in ir_doc.get("strokes") or []:
        if not isinstance(st, dict):
            new_strokes.append(st)
            continue
        ns = dict(st)
        for key in width_keys:
            v = ns.get(key)
            if isinstance(v, list):
                scaled = []
                for x in v:
                    if isinstance(x, (int, float)) and math.isfinite(float(x)):
                        scaled.append(float(x) * f)
                    else:
                        scaled.append(x)
                ns[key] = scaled
            elif isinstance(v, (int, float)) and math.isfinite(float(v)):
                ns[key] = float(v) * f
        new_strokes.append(ns)
    out["strokes"] = new_strokes
    return out


def _contour_net_area_ratio(contours: list[list[tuple[float, float]]] | list[list[list[float]]], upm: float) -> float:
    total = 0.0
    for ring in contours:
        n = len(ring)
        if n < 3:
            continue
        x0, y0 = float(ring[-1][0]), float(ring[-1][1])
        for pt in ring:
            x1, y1 = float(pt[0]), float(pt[1])
            total += x0 * y1 - x1 * y0
            x0, y0 = x1, y1
    return abs(0.5 * total) / max(1.0, float(upm) * float(upm))


def _contour_tight_bbox_ink_ratio(
    contours: list[list[tuple[float, float]]] | list[list[list[float]]], upm: float
) -> float:
    """Return net contour area divided by the glyph's tight bounding-box area."""
    xs: list[float] = []
    ys: list[float] = []
    for ring in contours:
        for pt in ring:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
    if not xs or not ys:
        return 0.0
    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    net_area = _contour_net_area_ratio(contours, float(upm)) * float(upm) * float(upm)
    return net_area / max(1.0, bw * bh)


def _contours_signature(contours: list[list[tuple[float, float]]] | list[list[list[float]]]) -> str:
    # Quantise to 0.5 UPM so byte-level duplicates (from shared source IRs) collapse.
    rings = []
    for ring in contours:
        rings.append(tuple((int(round(float(pt[0]) * 2)), int(round(float(pt[1]) * 2))) for pt in ring))
    return hashlib.sha1(repr(rings).encode("ascii", "ignore")).hexdigest()


def _nudge_contours(
    contours: list[list[tuple[float, float]]], dx: float, dy: float
) -> list[list[tuple[float, float]]]:
    return [
        [(round(float(pt[0]) + dx, 2), round(float(pt[1]) + dy, 2)) for pt in ring]
        for ring in contours
    ]


def _builder_effective_min_area(ch_val: str, min_area_ratio: float) -> float:
    """Effective min ink area for one compiled glyph (shared by serial/worker paths)."""
    cat = unicodedata.category(ch_val) if len(ch_val) == 1 else ""
    if cat.startswith(("P", "S")):
        return min(min_area_ratio, 0.002)
    return min_area_ratio


def _builder_finalize_contours(
    ctrs: Any,
    ch_val: str,
    ir_doc: dict[str, Any],
    *,
    upm: float,
    homogenize: bool,
) -> Any:
    """Run homogenisation + safe-box clamp on freshly unioned contours."""
    if homogenize and ctrs:
        prov = ir_doc.get("provenance") or {}
        is_auth = str(prov.get("provenance_grade") or "authentic") in ("authentic", "tracing_copy")
        n_strokes = len(ir_doc.get("strokes") or []) or 8
        hom_c = homogenize_glyph_contours(
            [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in ctrs],
            char=ch_val,
            stroke_count=n_strokes,
            is_authentic=is_auth,
            target_centroid=(float(upm) * 0.5, float(upm) * 0.5),
            upm=float(upm),
        )
        return [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in hom_c]
    if ctrs:
        hom_c = clamp_contours_to_safe_box(
            [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in ctrs],
            upm=float(upm),
        )
        return [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in hom_c]
    return ctrs


def _builder_compile_direct(
    ir_doc: dict[str, Any],
    ch_val: str,
    *,
    corner_dwell_gain: float,
    chisel_cfg: dict[str, Any] | None,
    decarve_cfg: dict[str, Any] | None,
    upm: float,
    min_area_ratio: float,
    max_area_ratio: float,
) -> Any:
    """Stroke-IR -> unioned contour rings (no homogenise step)."""
    polys = glyph_ir_to_stroke_polygons(
        ir_doc,
        corner_dwell_gain=float(corner_dwell_gain),
        chisel=chisel_cfg,
        decarve=decarve_cfg,
        upem=float(upm),
    )
    ctrs, _stats = union_and_validate_polygons(
        polys,
        min_area_ratio=_builder_effective_min_area(ch_val, min_area_ratio),
        max_area_ratio=max_area_ratio,
        upm=float(upm),
    )
    return ctrs


def _builder_normalize_ink_weight(
    cand: dict[str, Any],
    ctrs: Any,
    ch_val: str,
    ratio: float,
    ctx: dict[str, Any],
) -> tuple[Any, float, str | None]:
    """Optically pull a CJK glyph's ink ratio toward the active ink target."""
    upm = float(ctx["upm"])
    _eff_script = str(ctx.get("eff_script") or "kai")
    _ms_ink_target = ctx.get("ms_ink_target")
    style_program = ctx.get("style_program")
    homogenize = bool(ctx.get("homogenize"))
    chisel_cfg = ctx.get("chisel_cfg")
    decarve_cfg = ctx.get("decarve_cfg")
    corner_dwell_gain = float(ctx.get("corner_dwell_gain") or 0.0)
    min_area_ratio = float(ctx.get("min_area_ratio", 0.005))
    max_area_ratio = float(ctx.get("max_area_ratio", 0.95))

    def _finalize_contours(c2, ch2, ir2):
        return _builder_finalize_contours(c2, ch2, ir2, upm=upm, homogenize=homogenize)

    def _compile_direct(ir2, ch2):
        return _builder_compile_direct(
            ir2,
            ch2,
            corner_dwell_gain=corner_dwell_gain,
            chisel_cfg=chisel_cfg,
            decarve_cfg=decarve_cfg,
            upm=upm,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
        )

    if not _is_cjk_ideograph(ch_val):
        return ctrs, ratio, None
    if _ms_ink_target is None:
        _is_heavy_script = _eff_script in ("clerical", "seal")
        _gen_target = (
            _INK_NORM_TARGET * (0.84 if _eff_script == "seal" else 0.88)
            if _is_heavy_script
            else _INK_NORM_TARGET
        )
        _gen_n_st = len((cand.get("ir") or {}).get("strokes") or [])
        _gen_fmax = _INK_NORM_FACTOR_MAX
        if not _is_heavy_script:
            if _gen_n_st == 1:
                # 一/丨 keep a bold horizontal/vertical body; only moderate the
                # sparse taper instead of capping growth at 1.18x.
                _gen_target *= 0.85
            elif _gen_n_st == 2:
                _gen_target *= 0.70
            elif 3 <= _gen_n_st <= 4:
                _gen_target *= (0.45 + 0.085 * _gen_n_st)
                _gen_fmax = min(_gen_fmax, 1.18)
            elif 5 <= _gen_n_st <= 7:
                _gen_target *= (0.80 + 0.055 * (_gen_n_st - 4))
                _gen_fmax = min(_gen_fmax, 1.32)
        if _gen_n_st >= 13:
            _gen_target *= max(0.84, 1.0 - 0.015 * (_gen_n_st - 12))
        # Single/double-stroke glyphs (一/丨/二) always have near-1.0 tight-bbox
        # ink ratio, so the dense anti-clog cap would block all width scaling.
        _check_bb = (_is_heavy_script and _gen_n_st >= 3) or (_gen_n_st >= 13)
        _gen_fmin = 0.38 if _is_heavy_script else (0.45 if _gen_n_st >= 13 else _INK_NORM_FACTOR_MIN)
        _gen_bb_cap = 0.38 if _is_heavy_script else (0.42 if _gen_n_st >= 13 else 1.0)
        best_contours = ctrs
        best_ratio = ratio
        best_bb = _contour_tight_bbox_ink_ratio(ctrs, float(upm)) if _check_bb else 0.0
        if abs(best_ratio - _gen_target) <= _INK_NORM_TOLERANCE and best_bb <= _gen_bb_cap:
            return ctrs, ratio, None
        best_score = abs(best_ratio - _gen_target) + (max(0.0, best_bb - _gen_bb_cap) * 2.5 if _check_bb else 0.0)
        cum_factor = 1.0
        used_factor = 1.0
        for _attempt in range(max(3, _INK_NORM_MAX_RETRIES) if _check_bb else _INK_NORM_MAX_RETRIES):
            step = _gen_target / max(1e-4, best_ratio)
            if _check_bb and best_bb > _gen_bb_cap:
                step = min(step, (_gen_bb_cap / max(1e-4, best_bb)) ** 0.85)
            cum_factor = max(
                _gen_fmin,
                min(_gen_fmax, cum_factor * step),
            )
            try:
                adj_ir = _scale_stroke_widths_ir(cand.get("ir") or {}, cum_factor)
                c2 = _compile_direct(adj_ir, ch_val)
                c2 = _finalize_contours(c2, ch_val, adj_ir)
                r2 = _contour_net_area_ratio(c2, float(upm))
                bb2 = _contour_tight_bbox_ink_ratio(c2, float(upm)) if _check_bb else 0.0
            except Exception:  # noqa: BLE001 - keep the best available outline
                break
            used_factor = cum_factor
            s2 = abs(r2 - _gen_target) + (max(0.0, bb2 - _gen_bb_cap) * 2.5 if _check_bb else 0.0)
            if s2 < best_score:
                best_contours, best_ratio, best_bb, best_score = c2, r2, bb2, s2
            if abs(best_ratio - _gen_target) <= _INK_NORM_TOLERANCE and best_bb <= _gen_bb_cap:
                break
        warning = None
        if abs(best_ratio - _gen_target) > _INK_NORM_TOLERANCE * 2.0 and best_bb <= _gen_bb_cap:
            warning = f"ink_norm_capped:{ch_val}:{best_ratio:.4f}:f{used_factor:.3f}"
        return best_contours, best_ratio, warning

    # Opt-in multistage calibration path (archetype-aware)
    n_strokes = len((cand.get("ir") or {}).get("strokes") or [])
    _mp = (style_program.get("multistage_priors") or {}) if isinstance(style_program, dict) else {}
    _arch = str(_mp.get("brush_archetype") or "").strip().lower()
    is_wild_cursive = _arch == "wild_cursive"
    is_kai_uniform = _arch in ("stele_kai", "xiaokai")
    _is_heavy_script = _eff_script in ("clerical", "seal")
    ultra_slender = (not _is_heavy_script) and ((_arch == "shoujin") or (not is_kai_uniform and not is_wild_cursive and _ms_ink_target <= 0.095))
    slender = (not _is_heavy_script) and (ultra_slender or (not is_kai_uniform and not is_wild_cursive and _ms_ink_target < 0.19))

    glyph_target = _ms_ink_target
    if is_wild_cursive:
        # Fu Shan wild cursive: preserve natural light/heavy ink drama (浓淡枯润),
        # never flatten glyphs into Kai-like uniformity, while capping extreme dense mud.
        if 1 <= n_strokes <= 3:
            glyph_target *= (0.58 + 0.10 * n_strokes)
        elif n_strokes >= 13:
            glyph_target *= max(0.80, 1.0 - 0.022 * (n_strokes - 12))
        tol = 0.058
        fmin, fmax = 0.60, 1.24
        bb_cap = 0.385
    elif is_kai_uniform:
        # Jiuchenggong & Lingfei Kai: monotonic line-level optical grayness harmony.
        # Prevent 5-7 stroke chars (e.g. 记/旦/充/宁/六/年) from inflating into chubby strokes,
        # while keeping 12-24 stroke glyphs evenly balanced with 8-11 stroke neighbors.
        if 1 <= n_strokes <= 4:
            glyph_target *= (0.58 + 0.068 * n_strokes)   # 0.65..0.85
        elif 5 <= n_strokes <= 7:
            glyph_target *= (0.86 + 0.032 * (n_strokes - 4))  # 0.89..0.96
        elif n_strokes >= 14:
            glyph_target *= max(0.93, 1.0 - 0.008 * (n_strokes - 13))
        tol = 0.011
        fmin = 0.36
        if n_strokes <= 4:
            fmax = 1.12
        elif n_strokes <= 7:
            fmax = 1.16
        else:
            fmax = 1.36
        bb_cap = 0.265 if _arch == "xiaokai" else 0.310
    else:
        if 1 <= n_strokes <= 4:
            if _is_heavy_script:
                pass  # Seal/Clerical single strokes (一/丨) are intentionally bold.
            elif n_strokes == 1:
                glyph_target *= 0.85
            elif n_strokes == 2:
                glyph_target *= 0.72
            else:
                glyph_target *= (0.60 + 0.085 * n_strokes) if slender else (0.56 + 0.095 * n_strokes)
        elif ultra_slender and n_strokes >= 8:
            # Medium-to-dense Shoujin glyphs (8+ strokes, e.g. 教/集/象/家/属/确/效/般/验/癫/薇)
            # need proportionally more total em-ink and a higher width floor so iron-wire
            # strokes stay continuous instead of shattering into hairline speckles.
            glyph_target *= min(1.42, 1.0 + 0.032 * (n_strokes - 7))
        elif not slender and n_strokes >= 9:
            glyph_target *= max(0.84, 1.0 - 0.022 * (n_strokes - 8))
        tol = 0.022 if slender else _INK_NORM_TOLERANCE
        if ultra_slender and n_strokes >= 8:
            fmin = 0.50
        elif ultra_slender:
            fmin = 0.40
        else:
            fmin = 0.34 if slender else 0.45
        if _is_heavy_script:
            fmax = 1.50
        elif 1 <= n_strokes <= 3:
            fmax = 1.50 if n_strokes <= 2 else (1.18 if slender else 1.22)
        else:
            fmax = 1.45 if slender else 1.38
        bb_cap = 0.285 if slender else 0.385
        if _is_heavy_script and n_strokes <= 2:
            bb_cap = 1.0  # sparse horizontal/vertical bars are legitimately solid
    best_contours = ctrs
    best_ratio = ratio
    best_bb = _contour_tight_bbox_ink_ratio(ctrs, float(upm))
    if abs(best_ratio - glyph_target) <= tol and best_bb <= bb_cap:
        return ctrs, ratio, None
    best_score = abs(best_ratio - glyph_target) + max(0.0, best_bb - bb_cap) * 2.5
    cum_factor = 1.0
    used_factor = 1.0
    for _attempt in range(max(3, _INK_NORM_MAX_RETRIES)):
        step = glyph_target / max(1e-4, best_ratio)
        if best_bb > bb_cap:
            step = min(step, (bb_cap / max(1e-4, best_bb)) ** 0.85)
        cum_factor = max(fmin, min(fmax, cum_factor * step))
        try:
            adj_ir = _scale_stroke_widths_ir(cand.get("ir") or {}, cum_factor)
            c2 = _compile_direct(adj_ir, ch_val)
            c2 = _finalize_contours(c2, ch_val, adj_ir)
            r2 = _contour_net_area_ratio(c2, float(upm))
            bb2 = _contour_tight_bbox_ink_ratio(c2, float(upm))
        except Exception:  # noqa: BLE001 - keep the best available outline
            break
        used_factor = cum_factor
        s2 = abs(r2 - glyph_target) + max(0.0, bb2 - bb_cap) * 2.5
        if s2 < best_score:
            best_contours, best_ratio, best_bb, best_score = c2, r2, bb2, s2
        if abs(best_ratio - glyph_target) <= tol and best_bb <= bb_cap:
            break
    warning = None
    if abs(best_ratio - glyph_target) > tol * 2.2 and best_bb <= bb_cap:
        warning = f"ink_norm_capped:{ch_val}:{best_ratio:.4f}:f{used_factor:.3f}"
    return best_contours, best_ratio, warning



def _resolve_builder_workers() -> int:
    """Worker count for process-parallel glyph finalisation/brush-prior stages."""
    cpu = os.cpu_count() or 1
    raw = os.environ.get("MOGU_BUILDER_WORKERS", "").strip()
    if raw:
        try:
            n = int(raw)
            if n > 0:
                return max(1, min(n, max(1, cpu)))
        except ValueError:
            pass
    if cpu >= 8:
        return max(2, min(24, cpu // 4))
    return max(1, cpu)


_BRUSH_PRIOR_STATE: dict[str, Any] = {}


def _brush_prior_chunk_worker(job: tuple[int, int, int]) -> tuple[int, list[dict[str, Any]]]:
    """Per-process brush-prior injection for one slice of the inherited IR list."""
    k, a, b = job
    from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs

    irs = _BRUSH_PRIOR_STATE["flat"][a:b]
    return k, apply_brush_prior_to_glyph_irs(irs, _BRUSH_PRIOR_STATE["brush_prior"], _BRUSH_PRIOR_STATE["allowed_chars"])


_RAW_L1_GEOM_STATE: dict[str, Any] = {}


def _raw_l1_geometry_chunk(
    job: tuple[int, int, list[dict[str, Any]]],
) -> tuple[int, int, list[tuple[dict[str, Any], dict[str, Any]]]]:
    """Apply the master script-geometry grammar to a chunk of raw synthetic IRs."""
    k, a, irs = job
    profile = _RAW_L1_GEOM_STATE["profile"]
    out: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for ir in irs:
        out.append(
            _apply_script_geometry_to_ir(
                ir, profile, apply_script_width_scale=False, apply_aspect_force=False
            )
        )
    return k, a, out


_NEAR_DUP_STATE: dict[str, Any] = {}


def _near_dup_mask_chunk(job: tuple[int, int, int]) -> tuple[int, list[tuple[int, Any]]]:
    """Rasterise 24x24 normalised ink masks for a slice of candidate IRs."""
    k, a, b = job
    items = _NEAR_DUP_STATE["items"][a:b]
    import numpy as _np
    from PIL import Image as _Image

    out: list[tuple[int, Any]] = []
    for cp, ir_doc in items:
        try:
            m = _stroke_mask(ir_doc, size=64)
        except Exception:  # noqa: BLE001
            m = None
        if m is None:
            out.append((cp, None))
            continue
        arr = _np.asarray(m, dtype=bool)
        if not arr.any():
            out.append((cp, None))
            continue
        ys, xs = _np.nonzero(arr)
        crop = (
            arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] * 255
        ).astype(_np.uint8)
        out.append((cp, _np.asarray(_Image.fromarray(crop).resize((24, 24), _Image.BOX)) > 0))
    return k, out


_FIN_PREFETCH_STATE: dict[str, Any] = {}


def _finalize_prefetch_worker(job: tuple[int, int, int]) -> tuple[int, list[tuple[int, dict[str, Any]]]]:
    """Compile (when needed) and finalise every candidate assigned to this slice."""
    k, a, b = job
    tasks = _FIN_PREFETCH_STATE["tasks"][a:b]
    ctx = _FIN_PREFETCH_STATE["ctx"]
    out: list[tuple[int, dict[str, Any]]] = []
    for task in tasks:
        key = int(task["key"])
        try:
            contours = task.get("contours")
            cache_hit = False
            if contours is None:
                cfile_s = task.get("cache_file")
                if cfile_s:
                    cfile = Path(cfile_s)
                    if cfile.exists():
                        try:
                            cached = json.loads(cfile.read_text(encoding="utf-8"))
                            contours = [
                                [(float(p[0]), float(p[1])) for p in ring]
                                for ring in cached.get("contours", [])
                            ]
                            os.utime(cfile, None)
                            cache_hit = True
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                            cfile.unlink(missing_ok=True)
                            contours = None
                    if contours is None:
                        contours, cerr = _compile_outline_worker(tuple(task["compile_args"]))
                        if cerr is not None or contours is None:
                            out.append((key, {"kind": "compile_failed", "reason": cerr or "outline_compile_failed"}))
                            continue
            cand = {
                "char": task["char"],
                "ir": task["ir"],
                "gid": task["gid"],
                "ir_hash": task["ir_hash"],
            }
            res = _finalize_glyph_candidate(
                cand,
                contours,
                int(task.get("cand_idx", 0)),
                int(task["candidates_n"]),
                ctx,
                cache_path=task.get("final_cache_path"),
            )
            kind = res.get("kind")
            ir_out = res.get("ir")
            ir_changed = ir_out is not None and ir_out is not cand.get("ir")
            compact: dict[str, Any] = {
                "kind": kind,
                "warnings": res.get("warnings") or [],
                "area_ratio": res.get("area_ratio"),
                "reason": res.get("reason"),
                "dist": res.get("dist"),
                "cache_hit": cache_hit,
                "ir_changed": bool(ir_changed),
                "cache_path": task.get("final_cache_path"),
                "is_primary": bool(task.get("is_primary")),
            }
            if kind == "deferred_area":
                compact["contours"] = res.get("contours")
                if ir_changed:
                    compact["ir"] = ir_out
            elif kind == "ok":
                if task.get("is_primary"):
                    compact["contours"] = res.get("contours")
                if ir_changed:
                    compact["ir"] = ir_out
            else:
                if ir_changed:
                    compact["ir"] = ir_out
            out.append((key, compact))
        except Exception as exc:  # noqa: BLE001 - main falls back to inline path
            out.append((key, {"kind": "exception", "reason": f"{type(exc).__name__}: {exc}"}))
    return k, out


def _read_final_cache_contours(cache_path: Any) -> list[list[tuple[float, float]]] | None:
    if not cache_path:
        return None
    try:
        data = json.loads(Path(str(cache_path)).read_text(encoding="utf-8"))
        ctrs = data.get("contours")
        if not isinstance(ctrs, list) or not ctrs:
            return None
        return [[(float(p[0]), float(p[1])) for p in ring] for ring in ctrs]
    except Exception:  # noqa: BLE001
        return None


def _is_canonical_fallback_ir(ir_doc: dict[str, Any]) -> bool:
    prov = ir_doc.get("provenance") or {}
    return isinstance(prov, dict) and bool(prov.get("canonical_fallback"))


def _builder_guard_context(
    cfg: Any,
    script: str,
    ms_chamfer_max: float | None,
    ms_chamfer_explicit: bool,
    *,
    canon_counts: dict[str, int] | None = None,
    simp_trad_deltas: dict[str, tuple[int, int]] | None = None,
    canon_ink_proxy: Any | None = None,
    lr_structure_chars: set[str] | None = None,
    detect_traditional_in_simplified: Any | None = None,
    resources: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Self-contained context for the candidate-guard chain (serial + worker)."""
    res = resources if isinstance(resources, dict) and resources else _guard_canonical_resources()
    if canon_counts is None:
        try:
            canon_counts = res["canonical_stroke_counts"]()
        except Exception:  # noqa: BLE001
            canon_counts = {}
    if simp_trad_deltas is None:
        try:
            simp_trad_deltas = res["simplified_traditional_stroke_deltas"]()
        except Exception:  # noqa: BLE001
            simp_trad_deltas = {}
    if canon_ink_proxy is None:
        canon_ink_proxy = res["canonical_ink_proxy"]
    if lr_structure_chars is None:
        try:
            lr_structure_chars = _load_lr_structure_chars(cfg) if cfg is not None else set()
        except Exception:  # noqa: BLE001
            lr_structure_chars = set()
    if detect_traditional_in_simplified is None:
        try:
            from mogu.corpus.bridge import detect_traditional_in_simplified as _detect_fn

            detect_traditional_in_simplified = _detect_fn
        except Exception:  # noqa: BLE001
            detect_traditional_in_simplified = lambda *_a, **_k: False  # type: ignore[assignment]
    return {
        "cfg": cfg,
        "script": str(script or "kai"),
        "canon_counts": canon_counts,
        "canon_ink_proxy": canon_ink_proxy,
        "simp_trad_deltas": simp_trad_deltas,
        "lr_structure_chars": lr_structure_chars,
        "detect_traditional_in_simplified": detect_traditional_in_simplified,
        "resources": res,
        "ms_chamfer_max": ms_chamfer_max,
        "ms_chamfer_explicit": bool(ms_chamfer_explicit),
    }


def _evaluate_guard_reason_for_ir(
    ir_doc: dict[str, Any],
    ch: str,
    is_l1_fallback: bool,
    gctx: dict[str, Any],
) -> str | None:
    """Evaluate the full guard chain (incl. optional chamfer cap) for one candidate."""
    reason = evaluate_font_candidate_guard(
        ir_doc,
        char=ch,
        script=str(gctx.get("script") or "kai"),
        cfg=gctx.get("cfg"),
        is_l1_fallback=is_l1_fallback,
        canon_counts=gctx.get("canon_counts"),
        canon_ink_proxy=gctx.get("canon_ink_proxy"),
        simp_trad_deltas=gctx.get("simp_trad_deltas"),
        lr_structure_chars=gctx.get("lr_structure_chars"),
        detect_traditional_in_simplified=gctx.get("detect_traditional_in_simplified"),
        resources=gctx.get("resources"),
    )
    _prov_g = ir_doc.get("provenance") if isinstance(ir_doc.get("provenance"), dict) else {}
    _tier_g = str(_prov_g.get("generation_tier") or "")
    _observed_g = (
        _tier_g in ("tier1_authentic", "tier2_borrowed_stylefit")
        or str(_prov_g.get("provenance_grade") or "") in ("authentic", "calligraphy_observed")
    )
    _synthetic_l1_g = (
        _tier_g == "tier3_l1_stylefit"
        or str(_prov_g.get("generated_from") or "") == "mogu_l1_category_skeleton"
        or str(_prov_g.get("skeleton_source") or "") == "l1_skeleton"
    )
    if not reason and _synthetic_l1_g:
        try:
            from mogu.stats.skeleton_quality import is_degenerate_skeleton_strokes

            _sq_issue = str(_prov_g.get("skeleton_quality_issue") or "")
            if _sq_issue or is_degenerate_skeleton_strokes(ir_doc.get("strokes") or []):
                reason = "degenerate_skeleton_downgraded"
        except Exception:  # noqa: BLE001
            pass
    if (
        not reason
        and gctx.get("ms_chamfer_max") is not None
        and not _observed_g
        and (gctx.get("ms_chamfer_explicit") or not is_l1_fallback)
        and not _is_canonical_fallback_ir(ir_doc)
    ):
        try:
            _cd = gctx["resources"]["canonical_chamfer_distance"](ch, ir_doc.get("strokes") or [])
            if _cd is not None and float(_cd) > float(gctx["ms_chamfer_max"]):
                reason = "chamfer_legibility_downgraded"
        except Exception:  # noqa: BLE001
            pass
    return reason


_GUARD_WORKER_STATE: dict[str, Any] = {}


def _guard_worker_init(_payload: dict[str, Any]) -> None:
    # Fork workers inherit the parent's already-initialised canonical resources
    # (copy-on-write); rebuilding them per worker is a large startup regression.
    return None


def _guard_worker_chunk(
    job: tuple[int, int, list[dict[str, Any]], bool],
) -> tuple[int, int, list[str | None]]:
    k, a, irs, is_l1 = job
    gctx = _GUARD_WORKER_STATE["gctx"]
    out: list[str | None] = []
    for ir in irs:
        out.append(
            _evaluate_guard_reason_for_ir(ir, str(ir.get("char") or ""), bool(is_l1), gctx)
        )
    return k, a, out


def _finalize_glyph_candidate(
    cand: dict[str, Any],
    contours: Any,
    cand_idx: int,
    candidates_n: int,
    ctx: dict[str, Any],
    *,
    cache_path: Any | None = None,
) -> dict[str, Any]:
    """Finalise + ink-normalise + fence-guard one candidate outline.

    Pure per-glyph computation shared by the serial builder loop and the process-pool
    prefetch pass.  Returns a compact result dict instead of mutating builder state.
    """
    ch_val = str(cand.get("char") or "")
    ir_doc = cand.get("ir") or {}
    upm = float(ctx["upm"])
    homogenize = bool(ctx.get("homogenize"))
    warnings: list[str] = []
    try:
        contours = _builder_finalize_contours(contours, ch_val, ir_doc, upm=upm, homogenize=homogenize)
        eff_ir = ir_doc
        _ir_clean, _rm_frame = _strip_ir_frame_strokes(ir_doc)
        if _rm_frame:
            eff_ir = _ir_clean
            contours = _builder_finalize_contours(
                _builder_compile_direct(
                    eff_ir,
                    ch_val,
                    corner_dwell_gain=float(ctx.get("corner_dwell_gain") or 0.0),
                    chisel_cfg=ctx.get("chisel_cfg"),
                    decarve_cfg=ctx.get("decarve_cfg"),
                    upm=upm,
                    min_area_ratio=float(ctx.get("min_area_ratio", 0.005)),
                    max_area_ratio=float(ctx.get("max_area_ratio", 0.95)),
                ),
                ch_val,
                eff_ir,
                upm=upm,
                homogenize=homogenize,
            )
            warnings.append(f"frame_stroke_guard:{ch_val}:removed{_rm_frame}")
        area_ratio = _contour_net_area_ratio(contours, upm)
        _relaxed_axes = bool(ctx.get("relaxed_axes"))
        _raster_reason: str | None = None
        _ir_strokes_n = len(eff_ir.get("strokes") or [])
        _r_min_area = 0.05 if _relaxed_axes else 0.06
        if _ir_strokes_n <= 2:
            _r_min_area = min(_r_min_area, 0.02)
        _r_max_area = 0.50 if _relaxed_axes else 0.48
        if _is_cjk_ideograph(ch_val) and _ir_strokes_n >= 2 and (area_ratio < _r_min_area or area_ratio > _r_max_area):
            _raster_reason = f"raster_ink_area_out_of_range:{area_ratio:.4f}"
        if _raster_reason is None and _is_cjk_ideograph(ch_val) and candidates_n > 1:
            try:
                from mogu.stats.canonical_medians import canonical_bbox as _canonical_bbox

                _cb = _canonical_bbox(ch_val)
            except Exception:  # noqa: BLE001
                _cb = None
            if _cb is not None and contours:
                _allx = [float(pt[0]) for ring in contours for pt in ring]
                _ally = [float(pt[1]) for ring in contours for pt in ring]
                if _allx and _ally:
                    _cw = max(_allx) - min(_allx)
                    _chh = max(_ally) - min(_ally)
                    _refw = _cb[2] - _cb[0]
                    _refh = _cb[3] - _cb[1]
                    _r_axis_floor = 0.25 if _relaxed_axes else 0.58
                    if (_refw >= 250.0 and _cw < _r_axis_floor * _refw) or (_refh >= 250.0 and _chh < _r_axis_floor * _refh):
                        _raster_reason = f"raster_bbox_incomplete:{_cw:.0f}x{_chh:.0f}"
        if _raster_reason is not None and candidates_n > 1:
            return {
                "kind": "deferred_area",
                "reason": _raster_reason,
                "contours": contours,
                "dist": abs(area_ratio - 0.25),
                "ir": eff_ir,
                "warnings": warnings,
            }
        if area_ratio < _PREFERRED_AREA_MIN or area_ratio > _PREFERRED_AREA_MAX:
            reason = f"ink_area_out_of_preferred_range:{area_ratio:.4f}"
            return {
                "kind": "deferred_area",
                "reason": reason,
                "contours": contours,
                "dist": abs(area_ratio - 0.25),
                "ir": eff_ir,
                "warnings": warnings,
            }
        eff_cand = {"ir": eff_ir, "char": ch_val}
        contours, area_ratio, _nw = _builder_normalize_ink_weight(eff_cand, contours, ch_val, area_ratio, ctx)
        if _nw:
            warnings.append(_nw)

        def _compile_direct(ir2, ch2):
            return _builder_compile_direct(
                ir2,
                ch2,
                corner_dwell_gain=float(ctx.get("corner_dwell_gain") or 0.0),
                chisel_cfg=ctx.get("chisel_cfg"),
                decarve_cfg=ctx.get("decarve_cfg"),
                upm=upm,
                min_area_ratio=float(ctx.get("min_area_ratio", 0.005)),
                max_area_ratio=float(ctx.get("max_area_ratio", 0.95)),
            )

        def _finalize_contours(c2, ch2, ir2):
            return _builder_finalize_contours(c2, ch2, ir2, upm=upm, homogenize=homogenize)

        contours, _fg = _guard_fence_artifacts(contours, eff_ir, ch_val, _compile_direct, _finalize_contours)
        if _fg:
            warnings.append(_fg)
        area_ratio = _contour_net_area_ratio(contours, upm)
        if cache_path:
            try:
                _warn_join = "|".join(x for x in (_nw, _fg) if x) or None
                payload = json.dumps(
                    {
                        "rev": _FINAL_CACHE_REV,
                        "contours": contours,
                        "area_ratio": round(float(area_ratio), 6),
                        "warnings": [_warn_join] if _warn_join else [],
                    },
                    separators=(",", ":"),
                )
                _cp = Path(cache_path)
                _fd, _tmp_name = tempfile.mkstemp(dir=str(_cp.parent), prefix=".tmpf_", suffix=".json")
                try:
                    with os.fdopen(_fd, "w", encoding="utf-8") as _fh:
                        _fh.write(payload)
                    os.replace(_tmp_name, _cp)
                except Exception:
                    try:
                        os.unlink(_tmp_name)
                    except OSError:
                        pass
                    raise
            except Exception:  # noqa: BLE001 - cache write must never break build
                pass
        return {
            "kind": "ok",
            "contours": contours,
            "area_ratio": area_ratio,
            "warnings": warnings,
            "ir": eff_ir,
        }
    except OutlineValidationError as exc:
        return {"kind": "failed", "reason": str(exc), "contours": None, "warnings": warnings}


def _finalize_glyph_task_worker(
    task: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """Process-pool entry point: finalise one prefetched candidate."""
    try:
        res = _finalize_glyph_candidate(
            task["cand"],
            task["contours"],
            int(task.get("cand_idx", 0)),
            int(task["candidates_n"]),
            task["ctx"],
            cache_path=task.get("cache_path"),
        )
    except Exception as exc:  # noqa: BLE001 - surfaced to parent as per-glyph failure
        return int(task["key"]), {"kind": "exception", "reason": f"{type(exc).__name__}: {exc}"}
    return int(task["key"]), res


def _compile_alt_glyph_worker(
    args: tuple[str, str, dict[str, Any], float, float, int, bool, int, float, dict[str, Any] | None, dict[str, Any] | None],
) -> tuple[str, str, list[list[tuple[float, float]]]] | None:
    """Compile one alternate glyph (ss01/calt) outline in a worker process."""
    alt_ch, base_gname, alt_ir, min_area_ratio, max_area_ratio, upm, homogenize, _asc, corner_dwell_gain, chisel_cfg, decarve_cfg = args
    try:
        alt_polys = glyph_ir_to_stroke_polygons(
            alt_ir,
            corner_dwell_gain=corner_dwell_gain,
            chisel=chisel_cfg,
            decarve=decarve_cfg,
            upem=float(upm),
        )
        alt_contours, _ = union_and_validate_polygons(
            alt_polys,
            min_area_ratio=min_area_ratio,
            max_area_ratio=max_area_ratio,
            upm=float(upm),
        )
        if homogenize and alt_contours:
            alt_prov = alt_ir.get("provenance") or {}
            alt_auth = str(alt_prov.get("provenance_grade") or "authentic") in ("authentic", "tracing_copy")
            alt_contours_h = homogenize_glyph_contours(
                [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in alt_contours],
                char=str(alt_ch),
                stroke_count=len(alt_ir.get("strokes") or []) or 8,
                is_authentic=alt_auth,
                target_centroid=(float(upm) * 0.5, float(upm) * 0.5),
                upm=float(upm),
            )
            alt_contours = [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in alt_contours_h]
        elif alt_contours:
            alt_contours_h = clamp_contours_to_safe_box(
                [[[float(pt[0]), float(pt[1])] for pt in ring] for ring in alt_contours],
                upm=float(upm),
            )
            alt_contours = [[(float(pt[0]), float(pt[1])) for pt in ring] for ring in alt_contours_h]
        return (alt_ch, base_gname, alt_contours)
    except Exception:
        return None


def _compile_outline_worker(
    args: tuple[dict[str, Any], str, str, str, float, float, float, float, dict[str, Any] | None, dict[str, Any] | None],
) -> tuple[list[list[tuple[float, float]]] | None, str | None]:
    """Top-level picklable worker for multi-process cold glyph outline compilation."""
    ir_doc, gid_val, ir_hash_val, cfile_str, eff_min_area, max_area, upm_val, corner_dwell_gain, chisel_cfg, decarve_cfg = args
    cfile = Path(cfile_str)
    try:
        polys = glyph_ir_to_stroke_polygons(
            ir_doc,
            corner_dwell_gain=corner_dwell_gain,
            chisel=chisel_cfg,
            decarve=decarve_cfg,
            upem=float(upm_val),
        )
        ctrs, _stats = union_and_validate_polygons(
            polys,
            min_area_ratio=eff_min_area,
            max_area_ratio=max_area,
            upm=float(upm_val),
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






_CANON_FB_STATE: dict[str, Any] = {}


def _build_canonical_fallback_ir(
    ch_k: str, payload: dict[str, Any]
) -> dict[str, Any] | None:
    """Build one canonical fallback IR (skeleton selection -> topology -> geometry -> brush prior).

    Used both by the serial path and by forked process-pool workers; all inputs come
    from ``payload`` so behaviour is identical in parent and worker.
    """
    script = payload["script"]
    layer1_dir = Path(payload["layer1_dir"])
    db_path = payload["db_path"]
    os_v2_dir = payload["os_v2_dir"]
    _script_stroke_stats = payload["script_stroke_stats"]
    brush_prior = payload["brush_prior"]
    allowed_chars = payload["allowed_chars"]
    _script_profile = payload["script_profile"]
    _profile_source = payload["profile_source"]
    _primary_w_med = payload["primary_w_med"]
    physics_prior = payload["physics_prior"]
    _fallback_script = str(script or "kai").strip().lower()

    _fallback_origin = "canonical_medians"
    _fallback_source_label = "canonical_medians"
    _fallback_prov_extra: dict[str, Any] = {}
    _seed_ch = ch_k
    _script_topo_ev = None
    fb_ir = None
    try:
        from mogu.stats.canonical_medians import (
            canonical_skeleton_strokes,
            canonical_traditional_variants,
        )
        from mogu.stats.script_canonical import (
            corpus_canonical_row,
            direct_observed_canonical_row,
            external_font_canonical_row,
        )
        from mogu.corpus.bridge import skeleton_row_to_glyph_ir

        _canon_row = corpus_canonical_row(ch_k, str(script or "kai"), layer1_dir)
        _canon_origin_detail = "l1_corpus_skeleton"
        if _canon_row is None and direct_observed_canonical_row is not None:
            _canon_row = direct_observed_canonical_row(
                ch_k,
                str(script or "kai"),
                db_path,
                os_v2_dir,
            )
            if _canon_row is not None:
                _canon_origin_detail = "corpus_observed_direct"
        if _canon_row is not None:
            fb_ir, _fb_reason = skeleton_row_to_glyph_ir(
                _canon_row, script=script or "kai"
            )
            if fb_ir:
                _fallback_origin = "corpus_canonical"
                _fallback_source_label = "corpus_canonical"
                _fallback_prov_extra = {
                    "corpus_canonical_origin": _canon_origin_detail,
                    "corpus_canonical_source": str(_canon_row.get("source") or ""),
                    "corpus_canonical_confidence": _canon_row.get("confidence"),
                    "corpus_canonical_n_observed": _canon_row.get("n_observed_glyphs"),
                    "corpus_canonical_n_masters": _canon_row.get("n_observed_masters"),
                }
                if _canon_origin_detail == "corpus_observed_direct":
                    _fallback_prov_extra.update(
                        (_canon_row.get("evidence") or {}).get("script_canonical") or {}
                    )
        if fb_ir is None and external_font_canonical_row is not None:
            _ext_row = external_font_canonical_row(
                ch_k, str(script or "kai"), os_v2_dir
            )
            if _ext_row is not None:
                fb_ir, _fb_reason = skeleton_row_to_glyph_ir(
                    _ext_row, script=script or "kai"
                )
                if fb_ir:
                    _fallback_origin = "external_font_canonical"
                    _fallback_source_label = "external_font_canonical"
                    _fallback_prov_extra = dict(
                        (_ext_row.get("evidence") or {}).get("script_canonical") or {}
                    )
        if fb_ir is None:
            _seed_ch = ch_k
            if _fallback_script == "seal":
                try:
                    _tv = canonical_traditional_variants(ch_k)
                except Exception:  # noqa: BLE001
                    _tv = ()
                if _tv:
                    _seed_ch = str(_tv[0])
            canon_strokes = canonical_skeleton_strokes(
                _seed_ch, _script_stroke_stats, width_scale=1.0
            )
            if not canon_strokes:
                return None
            canon_strokes = _fit_canonical_strokes_to_em(canon_strokes)
            _script_topo_ev = None
            if _fallback_script != "kai":
                try:
                    from mogu.stats.script_topology import (
                        apply_script_topology_grammar,
                        load_topology_profile,
                    )

                    _topo_prof = payload.get("_topo_prof")
                    if not isinstance(_topo_prof, dict):
                        _topo_prof = load_topology_profile(
                            layer1_dir / _fallback_script,
                            _fallback_script,
                        )
                    _topo_rec = {
                        "char": ch_k,
                        "script": _fallback_script,
                        "source": "assembled",
                        "strokes": canon_strokes,
                        "layout": {},
                        "evidence": {},
                    }
                    apply_script_topology_grammar(
                        _topo_rec, profile=_topo_prof, force=True
                    )
                    canon_strokes = _topo_rec.get("strokes") or canon_strokes
                    _script_topo_ev = (
                        (_topo_rec.get("evidence") or {}).get("script_topology")
                    )
                except Exception:  # noqa: BLE001 - additive prior
                    _script_topo_ev = None
            _bridge_ev = {
                "canonical_medians": {"reason": "canonical_medians_builder_fallback"},
                "script_topology": _script_topo_ev or {"applied": True, "mode": "none"},
                "script_grammar": {"applied": True},
            }
            fb_ir, _fb_reason = skeleton_row_to_glyph_ir(
                {
                    "char": ch_k,
                    "source": "assembled",
                    "strokes": canon_strokes,
                    "builder_version": "canonical_medians_builder_fallback",
                    "n_observed_glyphs": 0,
                    "evidence": _bridge_ev,
                },
                script=script or "kai",
            )
    except Exception:  # noqa: BLE001
        fb_ir = None
        _script_topo_ev = None
    if not fb_ir:
        return None
    if _primary_w_med is not None and _fallback_origin == "canonical_medians":
        _fb_ws = [
            float(_w)
            for _fst in (fb_ir.get("strokes") or [])
            for _w in (_fst.get("widths_em") or [])
            if isinstance(_w, (int, float)) and float(_w) > 2.0
        ]
        if _fb_ws:
            _fb_w_med = float(sorted(_fb_ws)[len(_fb_ws) // 2])
            if _fb_w_med > 2.0:
                _w_ratio = max(0.58, min(1.32, _primary_w_med / _fb_w_med))
                if abs(_w_ratio - 1.0) > 0.04:
                    fb_ir = _scale_stroke_widths_ir(fb_ir, _w_ratio)
    prov = fb_ir.setdefault("provenance", {})
    if _fallback_origin == "corpus_canonical":
        prov["generated_from"] = "mogu_corpus_script_canonical_fallback"
        prov["skeleton_source"] = f"corpus_canonical_{_fallback_script}"
    elif _fallback_origin == "external_font_canonical":
        prov["generated_from"] = "mogu_external_font_canonical_fallback"
        prov["skeleton_source"] = "external_font_canonical"
    else:
        prov["generated_from"] = "mogu_canonical_medians_fallback"
        prov["skeleton_source"] = "canonical_medians"
    if _seed_ch != ch_k:
        prov["canonical_seed_char"] = _seed_ch
    prov["canonical_fallback"] = True
    prov["canonical_fallback_origin"] = _fallback_origin
    if _fallback_prov_extra:
        prov["canonical_fallback_source_detail"] = _fallback_prov_extra
    if _script_topo_ev:
        prov["fallback_script_topology"] = dict(_script_topo_ev)
    if _fallback_origin in ("corpus_canonical", "external_font_canonical"):
        fb_ir, _gram = _apply_script_geometry_to_ir(
            fb_ir,
            _script_profile,
            apply_script_width_scale=False,
            apply_aspect_force=False,
        )
    else:
        fb_ir, _gram = _apply_script_geometry_to_ir(fb_ir, _script_profile)
        fb_ir = _script_flavor_canonical_ir(fb_ir, script, profile=_script_profile)
    bp_g = 0
    bp_s = 0
    if brush_prior:
        try:
            from mogu.font.brush_prior import apply_brush_prior_to_glyph_irs

            fb_ir = apply_brush_prior_to_glyph_irs(
                [fb_ir], brush_prior, allowed_chars
            )[0]
            if (fb_ir.get("provenance") or {}).get("brush_prior_injected"):
                bp_g = 1
                bp_s = sum(
                    1
                    for _st in (fb_ir.get("strokes") or [])
                    if isinstance(_st, dict) and _st.get("brush_prior_applied") is True
                )
        except Exception:  # noqa: BLE001 - additive prior
            pass
        if _fallback_origin != "corpus_canonical" and _fallback_script == "seal" and len(fb_ir.get("strokes") or []) >= 8:
            try:
                fb_ir = _scale_stroke_widths_ir(fb_ir, 0.75)
            except Exception:  # noqa: BLE001
                pass
    prov = fb_ir.setdefault("provenance", {})
    prov["fallback_script_profile"] = {
        "script": _fallback_script,
        "source": _profile_source,
        "aspect_target": _script_profile.get("aspect_target"),
        "zhonggong": _script_profile.get("zhonggong"),
        "width_scale": _script_profile.get("width_scale"),
        "mean_width_em": _script_profile.get("mean_width_em"),
        "thick_thin_ratio": _script_profile.get("thick_thin_ratio"),
        "tip_floor": _script_profile.get("tip_floor"),
        "geometry": _gram,
    }
    if physics_prior:
        try:
            fb_ir = inject_physics_prior_tips([fb_ir], physics_prior)[0]
        except Exception:  # noqa: BLE001
            pass
    return {
        "fb_ir": fb_ir,
        "origin": _fallback_origin,
        "source_label": _fallback_source_label,
        "bp_glyphs": bp_g,
        "bp_strokes": bp_s,
    }


def _canonical_fb_worker_chunk(job: tuple[int, int, list[tuple[int, str]]]) -> tuple[int, int, list[Any]]:
    _k, _a, items = job
    out: list[Any] = []
    for cp, ch_k in items:
        try:
            out.append(_build_canonical_fallback_ir(ch_k, _CANON_FB_STATE))
        except Exception:  # noqa: BLE001
            out.append(None)
    return _k, _a, out


def inject_physics_prior_tips(
    glyph_irs: list[dict[str, Any]],
    physics_prior: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """将名家 2.1 逆物理先验的笔尖微轮廓注入桥接 IR 的 stroke。

    corpus_bridge_v1 的 IR 只有中心线 + 宽度、无 `tips` 字段，导致 outlines.py 的
    2.1 TipMicroContourIr 端点合成器从未生效。此函数用 style_pack.physics_prior
    的 `tip_micro` 中位数与 `styles` 藏露锋主比例补齐缺失的 tips / entry_style /
    exit_style，不改中心线与宽度，让已重录的物理先验真正进入字体轮廓。
    已有 2.1 fit-plate `tips` 的 stroke 保持不变。
    """
    if not isinstance(physics_prior, dict) or not physics_prior:
        return glyph_irs
    raw_tm = physics_prior.get("tip_micro")
    raw_styles = physics_prior.get("styles")
    if not isinstance(raw_tm, dict) and not isinstance(raw_styles, dict):
        return glyph_irs
    tm = raw_tm if isinstance(raw_tm, dict) else {}
    def _med(key: str, default: float, aliases: tuple[str, ...] = ()) -> float:
        d = tm.get(key)
        if d is None:
            for alias in aliases:
                d = tm.get(alias)
                if d is not None:
                    break
        if isinstance(d, dict) and d.get("median") is not None:
            try:
                return float(d["median"])
            except (TypeError, ValueError):
                return default
        return default
    l_bulge = _med("shoulder_bulge_left", 0.0, ("left_shoulder_bulge",))
    r_bulge = _med("shoulder_bulge_right", 0.0, ("right_shoulder_bulge",))
    tip = {
        "protrusion_em": _med("protrusion_em", 20.0),
        "apex_sharpness": _med("apex_sharpness", 0.45),
        "cut_angle_deg": _med("cut_angle_deg", 0.0),
        "bevel_flatness": _med("bevel_flatness", 0.0),
        "apex_lateral_offset": _med("apex_lateral_offset", 0.0),
        "shoulder_bulge_left": l_bulge,
        "shoulder_bulge_right": r_bulge,
        "left_shoulder_bulge": l_bulge,
        "right_shoulder_bulge": r_bulge,
    }
    styles = physics_prior.get("styles")
    if not isinstance(styles, dict):
        styles = {}
    entry_r = styles.get("entry") if isinstance(styles.get("entry"), dict) else {}
    exit_r = styles.get("exit") if isinstance(styles.get("exit"), dict) else {}
    def _ratio(dist: dict[str, Any], name: str) -> float:
        item = dist.get(name)
        return float(item.get("ratio", 0.0)) if isinstance(item, dict) else 0.0
    entry_style = "lufeng" if _ratio(entry_r, "lufeng") > _ratio(entry_r, "cangfeng") else "cangfeng"
    exit_style = "chufeng" if _ratio(exit_r, "chufeng") > _ratio(exit_r, "huifeng") else "huifeng"
    out: list[dict[str, Any]] = []
    for ir in glyph_irs:
        ir2 = dict(ir)
        strokes = ir.get("strokes")
        if isinstance(strokes, list):
            new_strokes = []
            for st in strokes:
                st2 = dict(st)
                if not isinstance(st2.get("tips"), dict):
                    st2["tips"] = {"entry_micro": dict(tip), "exit_micro": dict(tip)}
                st2.setdefault("entry_style", entry_style)
                st2.setdefault("exit_style", exit_style)
                new_strokes.append(st2)
            ir2["strokes"] = new_strokes
        out.append(ir2)
    return out


def _has_dense_vertical_stroke_cluster(strokes: list[dict[str, Any]]) -> bool:
    """Detect mis-segmented glyphs dominated by >=4 full-height parallel vertical strokes.

    v18 seal 流/湔/潦/瀑 etc. had normal bbox/global ink and low-ish Chamfer distance
    but had 5-8 nearly full-height straight vertical strokes (comb/strip appearance).
    Valid vertical-heavy characters (川/非/州) have <=3 such strokes, so requiring at
    least 4 long straight verticals covering >=32% of strokes catches the corruption
    without rejecting legitimate dense vertical calligraphy (川/册 fall back safely to
    canonical if rejected).
    """
    if not strokes or len(strokes) < 4:
        return False
    xs: list[float] = []
    ys: list[float] = []
    per: list[tuple[float, float, float, float, int]] = []
    for st in strokes:
        pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
        coords: list[tuple[float, float]] = []
        for pt in pts:
            try:
                coords.append((float(pt[0]), float(pt[1])))
            except (TypeError, ValueError, IndexError):
                continue
        if len(coords) < 2:
            continue
        px = [p[0] for p in coords]
        py = [p[1] for p in coords]
        xs.extend(px)
        ys.extend(py)
        per.append((min(px), max(px), min(py), max(py), len(coords)))
    if not xs or not ys:
        return False
    W = max(xs) - min(xs)
    H = max(ys) - min(ys)
    if H < 300.0 or W < 100.0:
        return False
    span_ref = max(W, H)
    long_verticals = 0
    for x0, x1, y0, y1, npts in per:
        if npts < 4:
            continue
        if (y1 - y0) >= 0.55 * H and (x1 - x0) <= 0.16 * span_ref:
            long_verticals += 1
    return long_verticals >= 4 and (long_verticals / float(len(per))) >= 0.32


def has_vertical_spike_tangle(mask: Any, *, script: str | None = None) -> bool:
    """Detect high-frequency vertical-spike / comb-tangle corruption on a binary mask.

    Catches mis-traced glyphs whose interior collapses into dense 1-pixel-wide
    vertical needles (e.g. broken seal/clerical scans with normal outer bbox and
    global ink ratio) while leaving legitimate dense vertical strokes (川/册/非/黼)
    untouched.  ``script='seal'`` raises the needle threshold because regular
    Seal-script vertical columns legitimately form dense 1-pixel-wide strokes
    (俨/储/匾/嵘 were false positives under the generic Kai-oriented threshold).
    """
    if mask is None:
        return False
    np_mod = __import__("numpy")
    arr = (np_mod.asarray(mask) > 0).astype(np_mod.uint8)
    if arr.ndim != 2:
        return False
    ink = int(arr.sum())
    if ink < 40:
        return False
    ys, xs = np_mod.nonzero(arr)
    crop = arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    h, w = crop.shape
    if h < 16 or w < 16:
        return False
    trans = (crop[:, 1:] > crop[:, :-1]).sum(axis=1) + crop[:, 0]
    is_seal = str(script or "").strip().lower() == "seal"
    min_max_trans = 11 if is_seal else 7
    min_p90_trans = 10.5 if is_seal else 5.5
    if int(trans.max()) < min_max_trans:
        return False
    if float(np_mod.percentile(trans, 90)) < min_p90_trans:
        return False
    p90_t = float(np_mod.percentile(trans, 90))
    padded = np_mod.pad(crop, ((0, 0), (1, 1)), mode="constant")
    needles_1px = int(((padded[:, 1:-1] == 1) & (padded[:, :-2] == 0) & (padded[:, 2:] == 0)).sum())
    needle_frac = needles_1px / float(ink)
    if is_seal:
        # Seal vertical columns legitimately produce dense 1px needles; only a
        # full-height comb with >=11 simultaneous transitions per row is corruption
        # (俨/储/匾/嵘 sit around 6-9 and are no longer false positives).
        return True
    if needle_frac >= 0.034:
        return True
    if p90_t >= 8.0:
        p2 = np_mod.pad(crop, ((0, 0), (1, 2)), mode="constant")
        needles_2px = int(
            ((p2[:, 1:-2] == 1) & (p2[:, 2:-1] == 1) & (p2[:, :-3] == 0) & (p2[:, 3:] == 0)).sum()
        ) * 2
        return ((needles_1px + needles_2px) / float(ink)) >= 0.45
    return False


def _fit_canonical_strokes_to_em(
    strokes: list[dict[str, Any]], *, target_span: float = 840.0, center: float = 500.0
) -> list[dict[str, Any]]:
    """Uniformly scale/center canonical-median centerlines into the em square.

    MakeMeAHanzi medians are intentionally tight (e.g. 口 ~445x381) while observed
    master skeletons/IRs are normalized to the em box (~900x900).  Using raw
    medians as fallback caused simple/common characters to shrink to 30-50% of
    their previous area.  Fit the longest bbox axis to ``target_span`` (preserving
    aspect ratio and stroke topology) and scale ribbon widths by the same factor
    so large simple glyphs keep proportional brush weight.
    """
    if not strokes:
        return strokes
    xs: list[float] = []
    ys: list[float] = []
    for st in strokes:
        pts = st.get("centerline_mean_em") or st.get("centerline_em") or []
        for p in pts:
            try:
                xs.append(float(p[0]))
                ys.append(float(p[1]))
            except (TypeError, ValueError, IndexError):
                continue
    if not xs or not ys:
        return strokes
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    span = max(x1 - x0, y1 - y0)
    if span <= 1e-6:
        return strokes
    scale = float(target_span) / span
    # Guard against pathological tiny/degenerate canvases while keeping simple chars
    # (口/日/田/皿) large enough to avoid the v18 shrink regression.
    scale = max(0.55, min(2.6, scale))
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    out: list[dict[str, Any]] = []
    for st in strokes:
        ns = dict(st)
        for key in ("centerline_mean_em", "centerline_em"):
            pts = st.get(key)
            if isinstance(pts, list) and pts:
                ns[key] = [
                    [round((float(p[0]) - cx) * scale + center, 2), round((float(p[1]) - cy) * scale + center, 2)]
                    for p in pts
                ]
        for key in ("width_mean_em", "width_em"):
            w = ns.get(key)
            if isinstance(w, (int, float)):
                ns[key] = round(float(w) * scale, 2)
        for key in ("widths_em", "width_left_em", "width_right_em"):
            arr = ns.get(key)
            if isinstance(arr, list) and arr:
                ns[key] = [
                    round(float(x) * scale, 2) if isinstance(x, (int, float)) else x for x in arr
                ]
        out.append(ns)
    return out


def _load_script_style_pack(cfg: MoguConfig, master_id: str, script: str | None = None) -> dict[str, Any] | None:
    try:
        p = cfg.paths.layer2_dir / str(master_id) / "style_pack.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    if script:
        try:
            from mogu.font.brush_prior import load_style_pack_for_font

            return load_style_pack_for_font(cfg, master_id, script)
        except Exception as exc:  # noqa: BLE001 - optional aggregate style pack
            logger.warning(
                "aggregate style pack load failed for %s/%s: %s",
                master_id, script, exc,
            )
    return None


def _load_script_stroke_stats(cfg: MoguConfig, script: str | None) -> dict[str, Any] | None:
    sc = str(script or "kai").strip().lower()
    try:
        p = cfg.paths.layer1_dir / sc / "stroke_stats.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return None


def _apply_script_geometry_to_ir(
    ir_doc: dict[str, Any],
    profile: dict[str, Any],
    *,
    apply_script_width_scale: bool = True,
    apply_aspect_force: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply script geometry grammar to a GlyphIR without adding non-schema keys."""
    try:
        from mogu.stats.script_grammar import apply_script_geometry_grammar

        tmp = {
            "char": str(ir_doc.get("char") or ""),
            "script": str(ir_doc.get("script") or profile.get("script") or "kai"),
            "source": "assembled",
            "strokes": copy.deepcopy(ir_doc.get("strokes") or []),
            "layout": copy.deepcopy((ir_doc.get("metrics") or {}).get("layout") or {}),
            "evidence": {},
        }
        apply_script_geometry_grammar(
            tmp,
            profile=profile,
            force=True,
            apply_script_width_scale=apply_script_width_scale,
            apply_aspect_force=apply_aspect_force,
        )
        ir_doc = dict(ir_doc)
        ir_doc["strokes"] = tmp["strokes"]
        if tmp.get("layout"):
            ir_doc.setdefault("metrics", {})["layout"] = tmp["layout"]
        gram = (tmp.get("evidence") or {}).get("script_grammar") or {}
        return ir_doc, gram
    except Exception:  # noqa: BLE001 - geometry prior is additive
        return ir_doc, {}


def _script_flavor_canonical_ir(
    ir_doc: dict[str, Any],
    script: str | None,
    *,
    profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Add script-aware brush weight/taper to canonical-median fallback IRs.

    The raw canonical medians are uniform single-line skeletons with Kai
    proportions; used as a fallback for Simplified/Traditional or structurally
    broken glyphs they can look like hard-pen geometry next to brush calligraphy.
    ``profile`` comes from the live L2 style pack (aspect/zhonggong/width) and falls
    back to measured per-script constants.  Geometry (aspect/center) is applied by
    :func:`_apply_script_geometry_to_ir`; this only applies width/taper changes.
    """
    sc = str(script or "kai").strip().lower()
    if not isinstance(profile, dict) or not profile:
        try:
            from mogu.stats.script_grammar import SCRIPT_FALLBACK_PROFILES
            profile = dict(SCRIPT_FALLBACK_PROFILES.get(sc, SCRIPT_FALLBACK_PROFILES["kai"]))
        except Exception:  # noqa: BLE001
            profile = {}
    base_scale = float(profile.get("width_scale", {"kai": 0.92, "running": 0.88, "cursive": 0.84, "clerical": 0.96, "seal": 0.86, "shoujin": 0.46}.get(sc, 0.92)))
    tip_floor = float(profile.get("tip_floor", {"kai": 0.72, "running": 0.66, "cursive": 0.60, "clerical": 0.78, "seal": 0.88, "shoujin": 0.42}.get(sc, 0.72)))
    target_mean: float | None = None
    try:
        tm = float(profile.get("mean_width_em")) if profile.get("mean_width_em") is not None else None
        if tm is not None and math.isfinite(tm) and 8.0 <= tm <= 220.0:
            target_mean = tm
    except (TypeError, ValueError):
        target_mean = None

    def _raw_width_mean(st: dict[str, Any]) -> float | None:
        ws = st.get("widths_em")
        if isinstance(ws, list) and ws:
            vals = [float(x) for x in ws if isinstance(x, (int, float)) and math.isfinite(float(x))]
            if vals:
                return sum(vals) / len(vals)
        wl, wr = st.get("width_left_em"), st.get("width_right_em")
        if isinstance(wl, list) and isinstance(wr, list) and wl and wr:
            m = min(len(wl), len(wr))
            vals = [float(wl[i]) + float(wr[i]) for i in range(m)]
            if vals:
                return sum(vals) / len(vals)
        wm = st.get("width_mean_em")
        if isinstance(wm, (int, float)) and math.isfinite(float(wm)):
            return float(wm)
        return None

    raw_strokes = [st for st in (ir_doc.get("strokes") or []) if isinstance(st, dict)]
    width_correction = 1.0
    if target_mean is not None:
        # Static per-script width_scale under-weights canonical fallbacks relative
        # to the live master pack (measured mean_width_em).  Restore the measured
        # mean ink weight while keeping per-stroke taper shape intact.
        raw_vals = [v for v in (_raw_width_mean(st) for st in raw_strokes) if v is not None]
        proj_vals: list[float] = []
        for st, rv in zip(raw_strokes, [_raw_width_mean(st) for st in raw_strokes]):
            if rv is None:
                continue
            pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
            n = len(pts)
            if n < 2:
                proj_vals.append(rv * base_scale)
                continue
            fs = [
                base_scale * (tip_floor + (1.0 - tip_floor) * min(1.0, min(i, n - 1 - i) / max(1.0, (n - 1) * 0.22)))
                for i in range(n)
            ]
            proj_vals.append(rv * (sum(fs) / len(fs)))
        if raw_vals and proj_vals:
            raw_mean = sum(raw_vals) / len(raw_vals)
            proj_mean = sum(proj_vals) / len(proj_vals)
            if raw_mean > 1e-6 and proj_mean > 1e-6:
                width_correction = max(0.5, min(2.2, target_mean / proj_mean))
    out = dict(ir_doc)
    new_strokes: list[dict[str, Any]] = []
    for st in ir_doc.get("strokes") or []:
        if not isinstance(st, dict):
            new_strokes.append(st)
            continue
        st2 = dict(st)
        pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
        n = len(pts)
        if n >= 2:
            factors: list[float] = []
            for i in range(n):
                t = min(i, n - 1 - i) / max(1.0, (n - 1) * 0.22)
                taper = tip_floor + (1.0 - tip_floor) * min(1.0, t)
                factors.append(base_scale * width_correction * taper)
            scaled_any = False
            for key in ("widths_em", "width_left_em", "width_right_em"):
                arr = st.get(key)
                if isinstance(arr, list) and len(arr) == n:
                    st2[key] = [round(max(4.5 if sc == "shoujin" else 12.0, float(w) * float(f)), 2) for w, f in zip(arr, factors)]
                    scaled_any = True
            wmean = st.get("width_mean_em")
            if wmean is not None:
                try:
                    if scaled_any and isinstance(st2.get("widths_em"), list) and st2["widths_em"]:
                        st2["width_mean_em"] = round(sum(st2["widths_em"]) / len(st2["widths_em"]), 2)
                    else:
                        st2["width_mean_em"] = round(max(12.0, float(wmean) * base_scale * width_correction), 2)
                except (TypeError, ValueError):
                    pass
        new_strokes.append(st2)
    out["strokes"] = new_strokes
    return out


_GENERATION_TIER_RANK: dict[str, int] = {
    "tier1_authentic": 4,
    "tier2_borrowed_stylefit": 3,
    "tier3_l1_stylefit": 2,
    "tier4_canonical_stylefit": 1,
}


def _generation_tier_score(ir_doc: dict[str, Any]) -> int:
    prov = ir_doc.get("provenance") if isinstance(ir_doc, dict) else None
    if not isinstance(prov, dict):
        return 0
    return _GENERATION_TIER_RANK.get(str(prov.get("generation_tier") or ""), 0)


def _guard_has_local_ink_blob(mask: Any) -> bool:
    """Detect 16x16 flooded white-space pockets missed by global ink-ratio QA."""
    if mask is None or mask.shape[0] < 64 or mask.shape[1] < 64:
        return False
    a = __import__("numpy").asarray(mask, dtype=float)
    if float(a.mean()) > 0.55:
        return False
    flooded = 0
    for by in (8, 24, 40):
        for bx in (8, 24, 40):
            if float(a[by : by + 16, bx : bx + 16].mean()) > 0.90:
                flooded += 1
    return flooded >= 2


def _guard_strokes_centerline_bbox(
    strokes: list[dict[str, Any]],
) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []
    for st in strokes:
        pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
        for pt in pts:
            try:
                xs.append(float(pt[0]))
                ys.append(float(pt[1]))
            except (TypeError, ValueError, IndexError):
                continue
    if not xs or not ys:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def _guard_strokes_ink_proxy(strokes: list[dict[str, Any]]) -> float:
    total = 0.0
    for st in strokes:
        pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
        length = 0.0
        for a, b in zip(pts, pts[1:]):
            try:
                length += math.hypot(float(b[0]) - float(a[0]), float(b[1]) - float(a[1]))
            except (TypeError, ValueError, IndexError):
                continue
        if length <= 0.0:
            continue
        w = st.get("width_mean_em")
        if w is None:
            wr = st.get("widths_em")
            if isinstance(wr, list) and wr:
                nums = [float(x) for x in wr if isinstance(x, (int, float))]
                w = sum(nums) / len(nums) if nums else 62.0
            else:
                w = 62.0
        total += length * float(w)
    return total


def _guard_canonical_resources() -> dict[str, Any]:
    """Lazy canonical/script topology resources shared by builder and guard probes."""
    try:
        from mogu.stats.canonical_medians import (
            canonical_bbox,
            canonical_chamfer_distance,
            canonical_ink_proxy,
            canonical_simplified_traditional_distances,
            canonical_skeleton_strokes,
            canonical_stroke_counts,
            canonical_traditional_variants,
            simplified_traditional_stroke_deltas,
        )
        from mogu.stats.script_topology import (
            script_topology_reference_count,
            topology_reference_chamfer,
        )

        return {
            "canonical_bbox": canonical_bbox,
            "canonical_chamfer_distance": canonical_chamfer_distance,
            "canonical_ink_proxy": canonical_ink_proxy,
            "canonical_simplified_traditional_distances": canonical_simplified_traditional_distances,
            "canonical_skeleton_strokes": canonical_skeleton_strokes,
            "canonical_stroke_counts": canonical_stroke_counts,
            "canonical_traditional_variants": canonical_traditional_variants,
            "simplified_traditional_stroke_deltas": simplified_traditional_stroke_deltas,
            "script_topology_reference_count": script_topology_reference_count,
            "topology_reference_chamfer": topology_reference_chamfer,
        }
    except Exception:  # noqa: BLE001
        return {
            "canonical_bbox": lambda _ch: None,
            "canonical_chamfer_distance": lambda _ch, _s, **_k: None,
            "canonical_ink_proxy": lambda _ch: None,
            "canonical_simplified_traditional_distances": lambda _ch, _s, **_k: (None, None),
            "canonical_skeleton_strokes": lambda _ch, _stats=None, **_k: [],
            "canonical_stroke_counts": lambda: {},
            "canonical_traditional_variants": lambda _ch: (),
            "simplified_traditional_stroke_deltas": lambda: {},
            "script_topology_reference_count": lambda _ch, _s: 0,
            "topology_reference_chamfer": lambda _ch, _s, _st, **_k: None,
        }


def _guard_traditional_like(
    ch: str,
    strokes: list[dict[str, Any]],
    *,
    simp_trad_deltas: dict[str, tuple[int, int]],
    detect_traditional_in_simplified: Any,
    canonical_traditional_variants: Any,
    canonical_simplified_traditional_distances: Any,
) -> bool:
    """True when a Simplified codepoint carries its Traditional glyph form."""
    if not strokes:
        return False
    obs_n = len(strokes)
    pair = simp_trad_deltas.get(ch)
    if pair:
        simp_n, trad_n = pair
        # A severely truncated plate (e.g. one stroke of 风) has no meaningful
        # Traditional/Simplified topology; leave it to the structural guards so
        # the downgrade reason stays canonical_* instead of trad_*.
        if obs_n <= max(1, simp_n // 2):
            return False
        # Only trust the stroke-count heuristic when it genuinely sees the
        # Traditional topology.  A bare ``obs_n > simp_n + 2`` check misclassified
        # legitimately over-segmented Simplified calligraphy (志/险/见) as
        # Traditional and caused the v27 style-collapse regression.
        if trad_n - simp_n >= 3 and detect_traditional_in_simplified(ch, obs_n):
            return True
    variants = canonical_traditional_variants(ch)
    if not variants:
        return False
    try:
        # Aspect-normalized shape comparison removes the seal/cursive narrow
        # proportions and em-box scaling differences that previously made
        # Traditional forms look close to Simplified medians.
        d_simp, d_trad = canonical_simplified_traditional_distances(
            ch, strokes, normalize=True, preserve_aspect=False
        )
    except Exception:  # noqa: BLE001
        d_simp, d_trad = None, None
    if d_simp is not None and d_trad is not None:
        if d_trad <= 2.8 and d_trad + 0.25 <= d_simp and d_trad <= 0.72 * d_simp:
            return True
        # Simplified must be *clearly* the closer scaffold.  Shared radicals and
        # outer boxes dilute the margin on many Traditional forms (國/詩/該/復),
        # and Traditional corpus medians can even sit 0.02 cells closer than the
        # Simplified median (running 國).  Near-ties are therefore rejected and
        # resolved by the clean Simplified fallback chain instead of gambling on
        # a Traditional corpus plate.
        if d_trad <= d_simp + 0.10:
            return True
        # When the plate also carries an extra-stroke Traditional topology
        # (running 华 n=9 vs simp=6; 華=11), the shape margin can still be small
        # (ds 2.09 vs dt 2.21) because shared strokes dilute Chamfer.  Relax the
        # distance margin only in this +3-stroke case; over-segmented healthy
        # Simplified plates (险 n=12) sit much closer to their own median.
        if pair and obs_n >= pair[0] + 3 and d_trad <= d_simp + 0.35:
            return True
    elif variants:
        return False
    if pair and obs_n >= pair[0] + 3 and abs(obs_n - pair[1]) <= 1:
        return True
    return False


def evaluate_font_candidate_guard(
    ir_doc: dict[str, Any],
    *,
    char: str | None = None,
    script: str = "kai",
    cfg: Any = None,
    is_l1_fallback: bool = False,
    canon_counts: dict[str, int] | None = None,
    canon_ink_proxy: Any | None = None,
    simp_trad_deltas: dict[str, tuple[int, int]] | None = None,
    lr_structure_chars: set[str] | None = None,
    detect_traditional_in_simplified: Any | None = None,
    resources: dict[str, Any] | None = None,
) -> str | None:
    """Evaluate the production font guard chain and return a downgrade reason.

    Returns ``None`` when the IR passes (including explicit canonical fallbacks) or
    one of the ``candidate_guard_stats`` reason keys when it must be downgraded.
    Builder and pipeline/T3-T4 heuristic recovery share this single implementation.
    """
    ir = ir_doc if isinstance(ir_doc, dict) else {}
    prov = ir.get("provenance") or {}
    if isinstance(prov, dict) and prov.get("canonical_fallback"):
        return None
    ch = str(char if char is not None else ir.get("char") or "")
    if len(ch) != 1:
        return None
    res = resources or _guard_canonical_resources()
    if canon_counts is None:
        try:
            canon_counts = res["canonical_stroke_counts"]()
        except Exception:  # noqa: BLE001
            canon_counts = {}
    if canon_ink_proxy is None:
        canon_ink_proxy = res["canonical_ink_proxy"]
    if simp_trad_deltas is None:
        try:
            simp_trad_deltas = res["simplified_traditional_stroke_deltas"]()
        except Exception:  # noqa: BLE001
            simp_trad_deltas = {}
    if lr_structure_chars is None:
        lr_structure_chars = _load_lr_structure_chars(cfg) if cfg is not None else set()
    if detect_traditional_in_simplified is None:
        try:
            from mogu.corpus.bridge import detect_traditional_in_simplified as detect_fn
        except Exception:  # noqa: BLE001
            detect_fn = lambda *_a, **_k: False  # type: ignore[assignment]
    else:
        detect_fn = detect_traditional_in_simplified
    script_n = str(script or "kai").strip().lower()
    exempt_modern_simp = script_n in ("seal", "cursive")
    relaxed_axes = exempt_modern_simp
    strokes = ir.get("strokes") or []
    # Seal script legitimately uses Traditional / pre-Qin forms.  For a Simplified
    # codepoint that has a canonical Traditional variant, prefer the Traditional
    # scaffold when a candidate is essentially the Simplified canonical skeleton
    # (this is what left seal 飞/书 as modern Simplified shapes in v26).
    if script_n == "seal":
        try:
            variants = res["canonical_traditional_variants"](ch)
            if variants:
                d_simp, d_trad = res["canonical_simplified_traditional_distances"](
                    ch, strokes, normalize=True, preserve_aspect=False
                )
                if (
                    d_simp is not None
                    and d_trad is not None
                    and d_simp <= 2.2
                    and d_trad >= d_simp + 0.8
                    and d_simp <= 0.55 * d_trad
                ):
                    return "trad_variant_preferred"
        except Exception:  # noqa: BLE001
            pass
    # Cursive shares the Traditional-form risk on Simplified codepoints (国/华),
    # while structural/ink guards stay relaxed for its connected strokes.
    if script_n != "seal" and _guard_traditional_like(
        ch,
        strokes,
        simp_trad_deltas=simp_trad_deltas,
        detect_traditional_in_simplified=detect_fn,
        canonical_traditional_variants=res["canonical_traditional_variants"],
        canonical_simplified_traditional_distances=res["canonical_simplified_traditional_distances"],
    ):
        return "trad_downgraded"
    mask_arr = _stroke_mask(ir, size=64)
    if has_vertical_spike_tangle(mask_arr, script=script_n):
        return "vertical_spike_downgraded"
    if script_n != "seal" and _has_dense_vertical_stroke_cluster(strokes):
        return "vertical_cluster_downgraded"
    prov_doc = ir.get("provenance") or {}
    is_l1_skeleton = bool(
        isinstance(prov_doc, dict)
        and str(prov_doc.get("generated_from") or "") == "mogu_l1_category_skeleton"
    )
    check_structure = (not is_l1_fallback) or is_l1_skeleton
    canon_n = canon_counts.get(ch) if (check_structure and not exempt_modern_simp) else None
    if canon_n:
        obs_n = len(strokes)
        guard_script = script_n
        if guard_script == "kai":
            ref_n = canon_n
        else:
            try:
                ref_n = int(res["script_topology_reference_count"](ch, guard_script) or canon_n)
            except Exception:  # noqa: BLE001
                ref_n = canon_n
        try:
            if guard_script == "kai":
                d64 = res["canonical_chamfer_distance"](
                    ch, strokes, normalize=True, preserve_aspect=False
                )
            else:
                d64 = res["topology_reference_chamfer"](
                    ch, guard_script, strokes, normalize=True, preserve_aspect=False
                )
        except Exception:  # noqa: BLE001
            d64 = None
        if d64 is not None:
            diff = abs(obs_n - ref_n)
            if guard_script == "running":
                l1_d, l1_d2 = 3.2, 2.6
                obs_d2, obs_d1, obs_d0 = 4.6, 5.0, 5.8
            elif guard_script == "clerical":
                l1_d, l1_d2 = 3.0, 2.4
                obs_d2, obs_d1, obs_d0 = 4.2, 4.6, 5.4
            elif guard_script == "cursive":
                l1_d, l1_d2 = 3.0, 2.4
                obs_d2, obs_d1, obs_d0 = 4.0, 4.4, 5.2
            elif guard_script == "seal":
                l1_d, l1_d2 = 2.8, 2.2
                obs_d2, obs_d1, obs_d0 = 3.8, 4.2, 5.0
            else:
                l1_d, l1_d2 = 1.5, 1.2
                obs_d2, obs_d1, obs_d0 = 2.6, 3.0, 3.6
            if is_l1_skeleton:
                if d64 > l1_d or (diff >= 2 and d64 > l1_d2):
                    return "canonical_structural_downgraded"
            else:
                if (diff > 2 and d64 > obs_d2) or (diff >= 1 and d64 > obs_d1) or d64 > obs_d0:
                    return "canonical_structural_downgraded"
    cp_proxy = canon_ink_proxy(ch) if (check_structure and not exempt_modern_simp) else None
    if cp_proxy and strokes:
        cand_proxy = _guard_strokes_ink_proxy(strokes)
        if cand_proxy > 0.0:
            pr = cand_proxy / cp_proxy
            pr_min = 0.20 if relaxed_axes else 0.35
            pr_max = 2.6 if relaxed_axes else 2.0
            if pr < pr_min or pr > pr_max:
                return "canonical_incomplete_downgraded"
    cb = res["canonical_bbox"](ch) if check_structure else None
    sb = _guard_strokes_centerline_bbox(strokes)
    if cb is not None and sb is not None:
        cw, chh = cb[2] - cb[0], cb[3] - cb[1]
        sw, sh = sb[2] - sb[0], sb[3] - sb[1]
        axis_floor = 0.25 if relaxed_axes else 0.62
        if (cw >= 250.0 and sw < axis_floor * cw) or (chh >= 250.0 and sh < axis_floor * chh):
            return "canonical_incomplete_downgraded"
        # Whole-axis shrinkage above misses partial radical drops (e.g. missing
        # 宀/艹 leaves a 22%+ empty band at the top while height is still 70% of
        # the canonical box).  Mirror style_program.check_glyph_structural_completeness:
        # require both a large edge recession and a contracted candidate span so
        # legitimate calligraphy margins/tall-narrow proportions stay accepted.
        if not relaxed_axes and cw >= 250.0 and chh >= 250.0:
            edge_tol = 0.22
            if (
                ((sb[1] - cb[1]) / chh > edge_tol and sh < 0.82 * chh)
                or ((cb[3] - sb[3]) / chh > edge_tol and sh < 0.82 * chh)
                or ((sb[0] - cb[0]) / cw > edge_tol and sw < 0.82 * cw)
                or ((cb[2] - sb[2]) / cw > edge_tol and sw < 0.82 * cw)
            ):
                return "canonical_structural_downgraded"
    if not exempt_modern_simp and ch in lr_structure_chars:
        if mask_arr is not None and mask_arr.shape[0] >= 16:
            np_mod = __import__("numpy")
            ys, xs = np_mod.nonzero(mask_arr)
            if len(xs) >= 8:
                crop = mask_arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
                w = crop.shape[1]
                left_ink = float(crop[:, : max(1, w // 3)].mean())
                right_ink = float(crop[:, (2 * w) // 3 :].mean())
                if left_ink < 0.03 and right_ink > 0.10:
                    return "left_radical_downgraded"
    if _guard_has_local_ink_blob(mask_arr):
        return "local_blob_downgraded"
    return None


def make_font_guard_probe(cfg: Any, script: str | None = "kai") -> Any:
    """Build a cached single-argument guard probe for pipeline recovery hooks."""
    res = _guard_canonical_resources()
    try:
        canon_counts = res["canonical_stroke_counts"]()
    except Exception:  # noqa: BLE001
        canon_counts = {}
    try:
        deltas = res["simplified_traditional_stroke_deltas"]()
    except Exception:  # noqa: BLE001
        deltas = {}
    lr_chars = _load_lr_structure_chars(cfg) if cfg is not None else set()
    script_n = str(script or "kai").strip().lower()

    def _probe(ir_doc: dict[str, Any], ch: str | None = None) -> bool:
        return (
            evaluate_font_candidate_guard(
                ir_doc,
                char=ch,
                script=script_n,
                cfg=cfg,
                canon_counts=canon_counts,
                simp_trad_deltas=deltas,
                lr_structure_chars=lr_chars,
                resources=res,
            )
            is None
        )

    return _probe


def build_ttf_font(
    cfg: MoguConfig,
    *,
    master_id: str,
    glyph_irs: list[dict[str, Any]],
    physics_prior: dict[str, Any] | None = None,
    style_pack: dict[str, Any] | None = None,
    style_program: dict[str, Any] | None = None,
    build_id: str | None = None,
    weight: str = "Regular",
    charset: str | None = "all",
    # 0.005 keeps degenerate/dot noise out while allowing genuinely sparse 1-2 stroke
    # calligraphic glyphs (e.g. 八/人/一) whose brush ink can be ~0.6% of the em square.
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.95,
    outline_cache_dir: Path | None = None,
    script: str | None = None,
    homogenize: bool = False,
    exemplar_taming: float = 0.45,
    synth_rhythm: float = 0.35,
    alt_glyph_irs: dict[str, dict[str, Any]] | None = None,
    fallback_glyph_irs: dict[str, dict[str, Any]] | None = None,
    style_transfer_fn: Any | None = None,
    corner_dwell_gain: float = 0.0,
    chisel: Any = None,
    decarve: Any = None,
    inject_basic_glyphs: bool = True,
) -> FontBuildResult:
    """Compile accepted GlyphIR records into a real TTF with vhea/vmtx and manifest.json.

    Strictly forbids fake _make_calt_variant or duplicated multi-weight synthesis.
    Supports charset filtering (e.g. 'gb2312', 'all', or charset file path) and
    caches unioned glyph contours by (glyph_id, ir_sha256) for fast incremental rebuilds.
    ``fallback_glyph_irs`` supplies per-character backup IRs (typically L1 category
    skeletons) tried when every observed duplicate fails outline validation.
    """
    resolved_chisel = resolve_chisel_profile(chisel)
    resolved_decarve = resolve_decarve_profile(decarve)
    chisel_cfg: dict[str, Any] | None = resolved_chisel.to_dict() if resolved_chisel is not None else None
    decarve_cfg: dict[str, Any] | None = resolved_decarve.to_dict() if resolved_decarve is not None else None
    _chisel_tag = f":ch{canonical_sha256(chisel_cfg)[:8]}" if chisel_cfg is not None else ""
    _decarve_tag = f":dc{canonical_sha256(decarve_cfg)[:8]}" if decarve_cfg is not None else ""

    # Inject measured brush priors BEFORE physics-prior tip micro-contours:
    # inject_physics_prior_tips() sets entry_style/exit_style on every stroke, and
    # apply_brush_prior_to_glyph_irs() intentionally skips styled strokes.  Running
    # tips first silently disabled brush-prior injection (0 glyphs injected).
    # L1 skeleton / canonical fallback IRs only carry uniform widths and no terminal
    # styles.  Inject measured per-kind width/asymmetry profiles and entry/exit styles
    # from the real L1 stats + (master or aggregated same-script) L2 style pack so
    # unseen characters ship with real corpus brush dynamics instead of flat lines.
    allowed_chars = _resolve_charset_filter(charset)
    _prof_enabled = bool(os.environ.get("MOGU_PROFILE_BUILD"))
    _prof_last = [time.perf_counter()]

    def _prof_mark(label: str) -> None:
        if not _prof_enabled:
            return
        _now = time.perf_counter()
        print(f"[build_profile] {label}: {_now - _prof_last[0]:.2f}s", flush=True)
        _prof_last[0] = _now
    brush_prior: dict[str, Any] | None = None
    brush_prior_manifest: dict[str, Any] = {"applied": False}
    synthetic_geometry_manifest: dict[str, Any] = {"applied": False}
    style_program_manifest: dict[str, Any] = {
        "available": bool(isinstance(style_program, dict) and style_program),
        "compiled": False,
        "merged_for_prior": False,
    }
    _prog_for_prior: dict[str, Any] | None = (
        style_program if isinstance(style_program, dict) and style_program else None
    )
    _sp_for_prior: dict[str, Any] | None = None
    try:
        from mogu.font.brush_prior import (
            apply_brush_prior_to_glyph_irs,
            derive_brush_prior,
            load_style_pack_for_font,
        )

        _sc_for_prior = script
        if not _sc_for_prior:
            _sc_for_prior = next(
                (str(g.get("script") or g.get("script_category") or "") for g in glyph_irs if g.get("script") or g.get("script_category")),
                "kai",
            )
        _sc_for_prior = str(_sc_for_prior or "kai").strip().lower()
        _sp_for_prior = style_pack if isinstance(style_pack, dict) and style_pack else load_style_pack_for_font(cfg, master_id, _sc_for_prior)
        if _prog_for_prior is None and isinstance(_sp_for_prior, dict) and _sp_for_prior:
            try:
                from mogu.compose.style_program import compile_style_program

                _prog_for_prior = compile_style_program(
                    _sp_for_prior, master_id=master_id, script=_sc_for_prior
                )
                style_program_manifest["compiled"] = True
            except Exception as exc:  # noqa: BLE001
                logger.debug("style_program compile in builder skipped: %s", exc)
        if isinstance(_prog_for_prior, dict) and _prog_for_prior.get("stroke_primitives"):
            style_program_manifest["available"] = True
            # Direct ``font build`` / builder callers can hand in a raw compiled
            # program and a small style pack without going through the tiered
            # pipeline.  Perform the same same-script residual adaptation here so
            # those builds consume the larger family prior instead of noisy
            # small-sample measurements.  Already-adapted programs pass through.
            try:
                if (
                    _prog_for_prior.get("base_master_id") is None
                    and _prog_for_prior.get("shrinkage_alpha") is None
                    and isinstance(_sp_for_prior, dict)
                    and _sp_for_prior
                ):
                    target_n = int(_prog_for_prior.get("glyph_count") or 0)
                    low_sample = bool(
                        (style_pack or {}).get("low_sample")
                        if isinstance(style_pack, dict)
                        else False
                    ) or bool(_sp_for_prior.get("low_sample"))
                    if target_n > 0 and (target_n < 500 or low_sample):
                        from mogu.compose.style_program import (
                            adapt_style_program_residual,
                            resolve_base_style_program,
                        )

                        base_prog = resolve_base_style_program(
                            master_id=master_id,
                            script=_sc_for_prior,
                            layer2_dir=Path(cfg.paths.layer2_dir),
                        )
                        try:
                            base_n = int((base_prog or {}).get("glyph_count") or 0)
                        except (TypeError, ValueError):
                            base_n = 0
                        if isinstance(base_prog, dict) and base_n > target_n:
                            adapted_prog, _deltas, _ms = adapt_style_program_residual(
                                base_prog,
                                _sp_for_prior,
                                target_master_id=master_id,
                            )
                            adapted_prog["script"] = _sc_for_prior
                            _prog_for_prior = adapted_prog
            except Exception as exc:  # noqa: BLE001 - adaptation is optional prior
                logger.debug("builder style_program residual adaptation skipped: %s", exc)
            try:
                from mogu.compose.style_program import merge_style_program_into_style_pack

                _sp_for_prior = merge_style_program_into_style_pack(_sp_for_prior, _prog_for_prior)
                style_program_manifest["merged_for_prior"] = bool(
                    isinstance(_sp_for_prior, dict) and _sp_for_prior.get("style_tokens")
                )
                style_program_manifest["master_id"] = _prog_for_prior.get("master_id")
                style_program_manifest["fingerprint"] = _sp_for_prior.get("style_program_fingerprint")
                style_program_manifest["stroke_kinds"] = sorted(
                    (_prog_for_prior.get("stroke_primitives") or {}).keys()
                )
                if _prog_for_prior.get("base_master_id") or _prog_for_prior.get("shrinkage_alpha") is not None:
                    style_program_manifest["adapted"] = True
                    style_program_manifest["base_master_id"] = _prog_for_prior.get("base_master_id")
                    style_program_manifest["shrinkage_alpha"] = _prog_for_prior.get("shrinkage_alpha")
            except Exception as exc:  # noqa: BLE001
                logger.debug("style_program merge skipped: %s", exc)
        # Raw synthetic L1-category primary glyphs (and the fallback copies passed
        # to the builder) previously skipped the live master style-pack geometry
        # profile: only canonical fallbacks received aspect/zhonggong/tilt from
        # the master pack, so full-charset L1 fill used category-wide proportions.
        # Apply the measured profile once to still-unstyled synthetic L1 IRs;
        # style-fit-transferred glyphs already target the master and are untouched.
        if isinstance(_sp_for_prior, dict) and _sp_for_prior and isinstance(_sp_for_prior.get("style_tokens"), dict):
            try:
                from mogu.stats.script_grammar import profile_from_style_pack

                _syn_profile = profile_from_style_pack(_sp_for_prior, _sc_for_prior)

                def _is_raw_synthetic_l1(_ir: Any) -> bool:
                    if not isinstance(_ir, dict):
                        return False
                    _prov = _ir.get("provenance") if isinstance(_ir.get("provenance"), dict) else {}
                    if str(_prov.get("generated_from") or "") != "mogu_l1_category_skeleton":
                        return False
                    if _prov.get("borrowed_from_master"):
                        return False
                    if _prov.get("style_transfer_strength") is not None:
                        return False
                    if str(_prov.get("provenance_grade") or "synthetic") not in ("synthetic", "generated", ""):
                        return False
                    return True

                def _apply_raw_l1_geometry(_irs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
                    _out: list[dict[str, Any]] = list(_irs)
                    _todo_idx: list[int] = []
                    _todo: list[dict[str, Any]] = []
                    for _i, _ir in enumerate(_irs):
                        if not _is_raw_synthetic_l1(_ir):
                            continue
                        _ch = str(_ir.get("char") or "")
                        if allowed_chars is not None and _ch not in allowed_chars:
                            continue
                        _todo_idx.append(_i)
                        _todo.append(_ir)
                    if not _todo:
                        return _out, 0
                    _results: list[Any] = [None] * len(_todo)
                    _workers = _resolve_builder_workers()
                    if _workers > 1 and len(_todo) >= 24:
                        try:
                            _n_todo = len(_todo)
                            _chunk_n = max(_workers, min(_n_todo, max(1, _n_todo // 64)))
                            _bounds = [(i * _n_todo) // _chunk_n for i in range(_chunk_n + 1)]
                            _jobs: list[tuple[int, int, list[dict[str, Any]]]] = []
                            for _ci in range(_chunk_n):
                                _a, _b = _bounds[_ci], _bounds[_ci + 1]
                                if _b > _a:
                                    _jobs.append((len(_jobs), _a, _todo[_a:_b]))
                            _RAW_L1_GEOM_STATE.clear()
                            _RAW_L1_GEOM_STATE["profile"] = _syn_profile
                            _mp_ctx = multiprocessing.get_context("fork")
                            with ProcessPoolExecutor(
                                max_workers=min(_workers, len(_jobs)), mp_context=_mp_ctx
                            ) as _pool:
                                _outs = list(_pool.map(_raw_l1_geometry_chunk, _jobs, chunksize=1))
                            for _k, _a, _sub in _outs:
                                for _off, _val in enumerate(_sub):
                                    _results[_a + _off] = _val
                        except Exception as _exc:  # noqa: BLE001 - fall back to serial
                            logger.warning("parallel raw L1 geometry failed (%s); falling back to serial", _exc)
                            _results = [None] * len(_todo)
                    _n = 0
                    for _j, _i in enumerate(_todo_idx):
                        _val = _results[_j]
                        if _val is None:
                            _val = _apply_script_geometry_to_ir(
                                _todo[_j],
                                _syn_profile,
                                apply_script_width_scale=False,
                                apply_aspect_force=False,
                            )
                        _new_ir, _gram = _val
                        if _gram:
                            _prov = dict(_new_ir.get("provenance") or {})
                            _prov["raw_synthetic_geometry_grammar"] = _gram
                            _new_ir["provenance"] = _prov
                            _n += 1
                        _out[_i] = _new_ir
                    return _out, _n

                glyph_irs, _syn_geom_n_primary = _apply_raw_l1_geometry(glyph_irs)
                _syn_geom_n_alt = 0
                if alt_glyph_irs:
                    _alt_items = list(alt_glyph_irs.items())
                    _alt_irs2, _syn_geom_n_alt = _apply_raw_l1_geometry([v for _, v in _alt_items])
                    alt_glyph_irs = {k: v for (k, _), v in zip(_alt_items, _alt_irs2)}
                _syn_geom_n_fb = 0
                if fallback_glyph_irs:
                    _fb_keys = list(fallback_glyph_irs.keys())
                    _fb_irs2, _syn_geom_n_fb = _apply_raw_l1_geometry([fallback_glyph_irs[k] for k in _fb_keys])
                    fallback_glyph_irs = {k: v for k, v in zip(_fb_keys, _fb_irs2)}
                _syn_total = _syn_geom_n_primary + _syn_geom_n_alt + _syn_geom_n_fb
                synthetic_geometry_manifest = {
                    "applied": bool(_syn_total > 0),
                    "script": _sc_for_prior,
                    "glyphs": _syn_total,
                    "primary_glyphs": _syn_geom_n_primary,
                    "alternate_glyphs": _syn_geom_n_alt,
                    "fallback_glyphs": _syn_geom_n_fb,
                    "profile": {
                        "source": "style_pack",
                        "aspect_target": _syn_profile.get("aspect_target"),
                        "zhonggong": _syn_profile.get("zhonggong"),
                        "tilt_deg": _syn_profile.get("tilt_deg"),
                        "mean_width_em": _syn_profile.get("mean_width_em"),
                        "thick_thin_ratio": _syn_profile.get("thick_thin_ratio"),
                    },
                }
            except Exception as exc:  # noqa: BLE001 - geometry prior is additive
                logger.debug("raw synthetic L1 geometry prior skipped: %s", exc)
        brush_prior = derive_brush_prior(_sp_for_prior, cfg.paths.layer1_dir, _sc_for_prior)

        def _apply_brush_prior_batches(
            batches: list[list[dict[str, Any]]],
        ) -> list[list[dict[str, Any]]]:
            flat: list[dict[str, Any]] = []
            slots: list[tuple[int, int]] = []
            for _b in batches:
                slots.append((len(flat), len(flat) + len(_b)))
                flat.extend(_b)
            if not flat:
                return [[] for _ in batches]
            n_flat = len(flat)
            workers = _resolve_builder_workers()
            out_flat: list[dict[str, Any]] | None = None
            if workers > 1 and n_flat >= 32:
                try:
                    chunk_n = max(workers, min(n_flat, max(1, n_flat // 64)))
                    bounds = [(i * n_flat) // chunk_n for i in range(chunk_n + 1)]
                    jobs: list[tuple[int, int, int]] = []
                    for k in range(chunk_n):
                        a, b = bounds[k], bounds[k + 1]
                        if b > a:
                            jobs.append((len(jobs), a, b))
                    _BRUSH_PRIOR_STATE.clear()
                    _BRUSH_PRIOR_STATE.update(
                        flat=flat, brush_prior=brush_prior, allowed_chars=allowed_chars
                    )
                    mp_ctx = multiprocessing.get_context("fork")
                    with ProcessPoolExecutor(
                        max_workers=min(workers, len(jobs)), mp_context=mp_ctx
                    ) as pool:
                        outs = list(pool.map(_brush_prior_chunk_worker, jobs, chunksize=1))
                    out_flat = [None] * n_flat  # type: ignore[list-item]
                    for _k, _a, _b in jobs:
                        _o = outs[_k][1]
                        out_flat[_a:_b] = _o
                except Exception as exc:  # noqa: BLE001 - fall back to serial
                    logger.warning("parallel brush prior failed (%s); falling back to serial", exc)
                    out_flat = None
            if out_flat is None:
                out_flat = apply_brush_prior_to_glyph_irs(flat, brush_prior, allowed_chars)
            return [out_flat[a:b] for a, b in slots]

        _alt_bp_keys = (
            [ch_k for ch_k in alt_glyph_irs if allowed_chars is None or str(ch_k) in allowed_chars]
            if alt_glyph_irs
            else []
        )
        _fb_bp_keys = (
            [ch_k for ch_k in fallback_glyph_irs if allowed_chars is None or str(ch_k) in allowed_chars]
            if fallback_glyph_irs
            else []
        )
        _bp_batches = [
            list(glyph_irs),
            [alt_glyph_irs[k] for k in _alt_bp_keys],
            [fallback_glyph_irs[k] for k in _fb_bp_keys],
        ]
        _bp_out = _apply_brush_prior_batches(_bp_batches)
        glyph_irs = _bp_out[0]
        if alt_glyph_irs:
            alt_glyph_irs = {k: v for k, v in zip(_alt_bp_keys, _bp_out[1])}
        if fallback_glyph_irs:
            fallback_glyph_irs = {k: v for k, v in zip(_fb_bp_keys, _bp_out[2])}

        def _bp_stats(irs: list[dict[str, Any]]) -> tuple[int, int]:
            g_n = 0
            s_n = 0
            for _ir in irs:
                if not isinstance(_ir, dict):
                    continue
                hit = bool((_ir.get("provenance") or {}).get("brush_prior_injected"))
                if hit:
                    g_n += 1
                for _st in _ir.get("strokes") or []:
                    if isinstance(_st, dict) and _st.get("brush_prior_applied") is True:
                        s_n += 1
            return g_n, s_n

        _g_main, _s_main = _bp_stats(glyph_irs)
        _g_alt, _s_alt = _bp_stats(list((alt_glyph_irs or {}).values()))
        _g_fb, _s_fb = _bp_stats(list((fallback_glyph_irs or {}).values()))
        brush_prior_manifest = {
            "applied": bool((_g_main + _g_alt + _g_fb) > 0),
            "schema_version": str((brush_prior or {}).get("schema_version") or ""),
            "source": (brush_prior or {}).get("source") or {},
            "glyphs_injected": _g_main + _g_alt + _g_fb,
            "strokes_injected": _s_main + _s_alt + _s_fb,
            "primary": {"glyphs": _g_main, "strokes": _s_main},
            "alternate": {"glyphs": _g_alt, "strokes": _s_alt},
            "fallback": {"glyphs": _g_fb, "strokes": _s_fb},
        }
    except Exception as exc:  # noqa: BLE001 - additive prior must never break font compilation
        logger.warning("brush prior injection failed for %s: %s", master_id, exc, exc_info=True)
        brush_prior_manifest = {
            "applied": False,
            "error": f"{type(exc).__name__}: {exc}",
        }
    _prof_mark("brush_prior")
    # After brush priors have shaped synthetic strokes, fill 2.1 tip micro-contours.
    # inject_physics_prior_tips uses setdefault for entry/exit styles, so measured
    # brush-prior styles are preserved while missing tip micro-contours are filled.
    glyph_irs = inject_physics_prior_tips(glyph_irs, physics_prior)
    if alt_glyph_irs:
        alt_glyph_irs = {
            ch_k: inject_physics_prior_tips([ir], physics_prior)[0]
            for ch_k, ir in alt_glyph_irs.items()
        }
    if fallback_glyph_irs:
        fallback_glyph_irs = {
            str(ch_k): inject_physics_prior_tips([ir], physics_prior)[0]
            for ch_k, ir in fallback_glyph_irs.items()
            if isinstance(ir, dict) and len(str(ch_k)) == 1
        }
    _prof_mark("physics_tips")
    _style_descs = [d for d in (glyph_style_descriptor(g) for g in glyph_irs) if d is not None]
    style_centroid = _style_centroid(_style_descs)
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

    glyph_order = [".notdef", "space", "uni3000"]
    cmap: dict[int, str] = {0x20: "space", 0xA0: "space", 0x3000: "uni3000"}
    glyf_table: dict[str, Any] = {
        ".notdef": _make_notdef_glyph(upm, ascender, descender),
        "space": TTGlyphPen(None).glyph(),
        "uni3000": TTGlyphPen(None).glyph(),
    }
    hmtx: dict[str, tuple[int, int]] = {".notdef": (upm, 100), "space": (upm // 2, 0), "uni3000": (upm, 0)}
    vmtx: dict[str, tuple[int, int]] = {".notdef": (upm, ascender), "space": (upm, ascender), "uni3000": (upm, ascender)}

    failed_glyphs: list[dict[str, str]] = []
    skipped_by_charset = 0
    skipped_by_charset_chars: list[str] = []
    source_ir_hashes: list[str] = []
    cache_hits = 0

    def _effective_min_area(ch_val: str) -> float:
        # CJK punctuation and symbols (、，。：；·—) legitimately occupy 0.3%–0.9% of the em box.
        return _builder_effective_min_area(ch_val, min_area_ratio)

    def _compile_outline(
        ir_doc: dict[str, Any], ch_val: str, gid_val: str, ir_hash_val: str, cfile: Path
    ) -> tuple[list[list[tuple[float, float]]] | None, str | None]:
        try:
            polys = glyph_ir_to_stroke_polygons(ir_doc, corner_dwell_gain=corner_dwell_gain, chisel=chisel_cfg, decarve=decarve_cfg, upem=float(upm))
            ctrs, _stats = union_and_validate_polygons(
                polys,
                min_area_ratio=_effective_min_area(ch_val),
                max_area_ratio=max_area_ratio,
                upm=float(upm),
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

    def _finalize_contours(ctrs, ch_val: str, ir_doc: dict[str, Any]):
        """Run homogenisation + safe-box clamp on freshly unioned contours."""
        return _builder_finalize_contours(ctrs, ch_val, ir_doc, upm=float(upm), homogenize=bool(homogenize))

    def _compile_direct(ir_doc: dict[str, Any], ch_val: str):
        return _builder_compile_direct(
            ir_doc,
            ch_val,
            corner_dwell_gain=float(corner_dwell_gain or 0.0),
            chisel_cfg=chisel_cfg,
            decarve_cfg=decarve_cfg,
            upm=float(upm),
            min_area_ratio=float(min_area_ratio),
            max_area_ratio=float(max_area_ratio),
        )

    # Strictly opt-in multistage ink-target calibration: activates ONLY when the
    # caller passes a style_program carrying multistage_priors.recommended_builder_ink_target.
    # Builds without multistage_priors remain 100% bit-for-bit identical to default _INK_NORM_TARGET.
    _eff_script = str(script or _sc_for_prior or "kai").strip().lower()
    # Default chamfer gate applies to Kai only.  For non-Kai scripts the legacy
    # canonical reference is raw Kai geometry, so 84-91% of healthy corpus-derived
    # L1 skeletons exceeded the old 1.48-1.75 thresholds (e.g. running 飞).  Non-Kai
    # masters keep the guard only when an explicit calibrated profile supplies it.
    _DEFAULT_SCRIPT_CHAMFER_MAX: dict[str, float] = {
        "kai": 1.38,
    }
    _ms_ink_target: float | None = None
    _ms_chamfer_max: float | None = None
    for _cand_prog in (style_program, _prog_for_prior):
        if isinstance(_cand_prog, dict):
            _ms_priors = _cand_prog.get("multistage_priors")
            if isinstance(_ms_priors, dict):
                if (
                    _ms_ink_target is None
                    and _ms_priors.get("recommended_builder_ink_target") is not None
                ):
                    try:
                        _ms_ink_target = max(
                            0.065,
                            min(0.32, float(_ms_priors["recommended_builder_ink_target"])),
                        )
                    except (TypeError, ValueError):
                        pass
                if (
                    _ms_chamfer_max is None
                    and _ms_priors.get("recommended_chamfer_max") is not None
                ):
                    try:
                        _ms_chamfer_max = max(
                            0.5,
                            min(5.0, float(_ms_priors["recommended_chamfer_max"])),
                        )
                    except (TypeError, ValueError):
                        pass
    _ms_chamfer_explicit = _ms_chamfer_max is not None
    if _ms_chamfer_max is None and fallback_glyph_irs is not None:
        _ms_chamfer_max = _DEFAULT_SCRIPT_CHAMFER_MAX.get(_eff_script)

    def _normalize_ink_weight(
        cand: dict[str, Any], ctrs, ch_val: str, ratio: float
    ) -> tuple[Any, float, str | None]:
        return _builder_normalize_ink_weight(cand, ctrs, ch_val, ratio, _fin_ctx)
    def _make_entry(ir_doc: dict[str, Any], ch_val: str, cp_val: int) -> dict[str, Any]:
        gname_val = f"uni{cp_val:04X}"
        ir_hash_val = canonical_sha256(ir_doc)
        gid_val = str(ir_doc.get("glyph_id", gname_val))
        _cd_gain = float(corner_dwell_gain or 0.0)
        _upm_tag = f":upm{int(upm)}" if int(upm) != 1000 else ""
        _ck_prefix = (
            f"v4:{gid_val}:{ir_hash_val}:{_effective_min_area(ch_val):.4f}:{max_area_ratio:.4f}:cd{_cd_gain:.4f}"
            if _cd_gain > 0.0
            else f"v2:{gid_val}:{ir_hash_val}:{_effective_min_area(ch_val):.4f}:{max_area_ratio:.4f}"
        ) + _upm_tag + _chisel_tag + _decarve_tag
        cache_key_val = hashlib.sha256(_ck_prefix.encode("utf-8")).hexdigest()[:24]
        _ms_ink_tag = f":msink{_ms_ink_target:.4f}" if _ms_ink_target is not None else ""
        _final_tag = hashlib.sha256(
            (
                f"final-v1:{cache_key_val}:hom{int(bool(homogenize))}"
                f":ex{float(exemplar_taming):.4f}:sr{float(synth_rhythm):.4f}"
                f":norm{_INK_NORM_TARGET:.4f}:{_INK_NORM_TOLERANCE:.4f}"
                f":{_INK_NORM_FACTOR_MIN:.3f}:{_INK_NORM_FACTOR_MAX:.3f}:{_INK_NORM_MAX_RETRIES}"
                f"{_ms_ink_tag}"
            ).encode("utf-8")
        ).hexdigest()[:24]
        desc = glyph_style_descriptor(ir_doc)
        rank = glyph_quality_rank(ir_doc)
        sdist = style_distance_to_centroid(desc, style_centroid)
        # Quality gates stay primary; among equally valid variants prefer the one closest
        # to the master's median style so mixed hands/scripts are not selected arbitrarily.
        tier_score = _generation_tier_score(ir_doc)
        selection_key = (tier_score, rank[0], rank[1], rank[2], -round(sdist, 5)) + tuple(rank[3:])
        return {
            "ir": ir_doc,
            "char": ch_val,
            "cp": cp_val,
            "gname": gname_val,
            "gid": gid_val,
            "ir_hash": ir_hash_val,
            "cache_file": cache_dir / f"{cache_key_val}.json",
            "final_cache_file": cache_dir / f"f_{_final_tag}.json",
            "contours": None,
            "error": None,
            "rank": rank,
            "style": desc,
            "style_dist": round(sdist, 5),
            "selection_key": selection_key,
        }

    def _entry_is_better(cand: dict[str, Any], cur: dict[str, Any]) -> bool:
        if cand["selection_key"] != cur["selection_key"]:
            return cand["selection_key"] > cur["selection_key"]
        return str(cand["gid"]) < str(cur["gid"])

    try:
        from mogu.corpus.bridge import detect_traditional_in_simplified
    except Exception:  # noqa: BLE001
        detect_traditional_in_simplified = lambda *_a, **_k: False  # type: ignore[assignment]
    lr_structure_chars = _load_lr_structure_chars(cfg)
    _resolved_script = str(
        script or (glyph_irs[0].get("script") if glyph_irs else "kai") or "kai"
    ).strip().lower()
    # Seal (pre-Qin/traditional pictographic topology) and cursive (heavily
    # abbreviated/ligatured) intentionally diverge from modern Simplified Kai
    # canonical skeletons even after aspect-ratio normalization.
    _exempt_modern_simp = _resolved_script in ("seal", "cursive")
    _relaxed_axes = _exempt_modern_simp
    _fin_ctx: dict[str, Any] = {
        "upm": float(upm),
        "homogenize": bool(homogenize),
        "chisel_cfg": chisel_cfg,
        "decarve_cfg": decarve_cfg,
        "corner_dwell_gain": float(corner_dwell_gain or 0.0),
        "min_area_ratio": float(min_area_ratio),
        "max_area_ratio": float(max_area_ratio),
        "eff_script": _eff_script,
        "ms_ink_target": _ms_ink_target,
        "style_program": style_program if isinstance(style_program, dict) else None,
        "relaxed_axes": bool(_relaxed_axes),
    }
    candidate_guard_stats = {
        "trad_downgraded": 0,
        "left_radical_downgraded": 0,
        "canonical_structural_downgraded": 0,
        "canonical_incomplete_downgraded": 0,
        "vertical_spike_downgraded": 0,
        "vertical_cluster_downgraded": 0,
        "local_blob_downgraded": 0,
        "chamfer_legibility_downgraded": 0,
        "degenerate_skeleton_downgraded": 0,
        "near_duplicate_repaired": 0,
        "duplicate_outline_fallback_repaired": 0,
        "canonical_fallbacks_added": 0,
    }
    try:
        from mogu.stats.canonical_medians import (
            canonical_bbox,
            canonical_chamfer_distance,
            canonical_ink_proxy,
            canonical_simplified_traditional_distances,
            canonical_skeleton_strokes,
            canonical_stroke_counts,
            canonical_traditional_variants,
            simplified_traditional_stroke_deltas,
        )
        from mogu.stats.script_topology import (
            script_topology_reference_count,
            topology_reference_chamfer,
        )
        _canon_counts = canonical_stroke_counts()
        _canon_ink_proxy = canonical_ink_proxy
        _simp_trad_deltas = simplified_traditional_stroke_deltas()
    except Exception:  # noqa: BLE001
        _canon_counts = {}
        _simp_trad_deltas = {}
        _canon_ink_proxy = lambda _ch: None  # type: ignore[assignment]

        def canonical_bbox(_ch: str):  # type: ignore[misc]
            return None

        def canonical_chamfer_distance(_ch: str, _strokes: Any, **_k: Any):  # type: ignore[misc]
            return None

        def canonical_simplified_traditional_distances(_ch: str, _strokes: Any, **_k: Any):  # type: ignore[misc]
            return None, None

        def canonical_skeleton_strokes(_ch: str, _stats: Any = None, **_k: Any):  # type: ignore[misc]
            return []

        def canonical_stroke_counts() -> dict[str, int]:  # type: ignore[misc]
            return {}

        def simplified_traditional_stroke_deltas() -> dict[str, tuple[int, int]]:  # type: ignore[misc]
            return {}

        def canonical_traditional_variants(_ch: str):  # type: ignore[misc]
            return ()

        def script_topology_reference_count(_ch: str, _script: str):  # type: ignore[misc]
            return 0

        def topology_reference_chamfer(_ch: str, _script: str, _strokes: Any, **_k: Any):  # type: ignore[misc]
            return None

    def _is_canonical_fallback(ir_doc: dict[str, Any]) -> bool:
        prov = ir_doc.get("provenance") or {}
        return isinstance(prov, dict) and bool(prov.get("canonical_fallback"))

    _guard_resources = {
        "canonical_bbox": canonical_bbox,
        "canonical_chamfer_distance": canonical_chamfer_distance,
        "canonical_ink_proxy": _canon_ink_proxy,
        "canonical_simplified_traditional_distances": canonical_simplified_traditional_distances,
        "canonical_skeleton_strokes": canonical_skeleton_strokes,
        "canonical_stroke_counts": canonical_stroke_counts,
        "canonical_traditional_variants": canonical_traditional_variants,
        "simplified_traditional_stroke_deltas": simplified_traditional_stroke_deltas,
        "script_topology_reference_count": script_topology_reference_count,
        "topology_reference_chamfer": topology_reference_chamfer,
    }

    _guard_ctx = _builder_guard_context(
        cfg,
        _resolved_script,
        _ms_chamfer_max,
        _ms_chamfer_explicit,
        canon_counts=_canon_counts,
        simp_trad_deltas=_simp_trad_deltas,
        canon_ink_proxy=_canon_ink_proxy,
        lr_structure_chars=lr_structure_chars,
        detect_traditional_in_simplified=detect_traditional_in_simplified,
        resources=_guard_resources,
    )

    def _apply_candidate_guards(
        entry: dict[str, Any],
        *,
        is_l1_fallback: bool = False,
        reason: str | None = None,
        reason_precomputed: bool = False,
    ) -> None:
        if not reason_precomputed:
            reason = _evaluate_guard_reason_for_ir(entry["ir"], entry["char"], is_l1_fallback, _guard_ctx)
        if reason:
            entry["selection_key"] = (-10,)
            candidate_guard_stats[reason] = candidate_guard_stats.get(reason, 0) + 1

    def _prefetch_guard_reasons(
        irs: list[dict[str, Any]], is_l1_fallback: bool
    ) -> list[str | None]:
        n = len(irs)
        if n == 0:
            return []
        reasons: list[str | None] = [None] * n
        done = [False] * n
        workers = _resolve_builder_workers()
        if workers > 1 and n >= 24:
            try:
                # Warm the canonical / script-topology tables and lazy imports in the
                # parent before forking.  Otherwise every fork worker rebuilds those
                # module-level tables on its first guard evaluation (measured as a
                # ~4x per-worker startup cost that cancels out the parallel speedup).
                for _wi in range(min(n, 3)):
                    _wir = irs[_wi]
                    _evaluate_guard_reason_for_ir(
                        _wir, str(_wir.get("char") or ""), bool(is_l1_fallback), _guard_ctx
                    )
                chunk_n = max(workers, min(n, max(1, n // 64)))
                bounds = [(i * n) // chunk_n for i in range(chunk_n + 1)]
                jobs: list[tuple[int, int, list[dict[str, Any]], bool]] = []
                for k in range(chunk_n):
                    a, b = bounds[k], bounds[k + 1]
                    if b > a:
                        jobs.append((k, a, irs[a:b], bool(is_l1_fallback)))
                # Fork lets workers reuse the parent's loaded canonical tables
                # via copy-on-write (no per-worker reload/import).
                _GUARD_WORKER_STATE.clear()
                _GUARD_WORKER_STATE.update(gctx=_guard_ctx, is_l1_fallback=bool(is_l1_fallback))
                mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(
                    max_workers=min(workers, len(jobs)),
                    mp_context=mp_ctx,
                    initializer=_guard_worker_init,
                    initargs=({},),
                ) as pool:
                    outs = list(pool.map(_guard_worker_chunk, jobs))
                for _k, a, sub in outs:
                    for off, reason in enumerate(sub):
                        reasons[a + off] = reason
                        done[a + off] = True
            except Exception as exc:  # noqa: BLE001 - fall back to serial evaluation
                logger.warning("parallel guard evaluation failed (%s); falling back to serial", exc)
        for i in range(n):
            if not done[i]:
                ir = irs[i]
                reasons[i] = _evaluate_guard_reason_for_ir(
                    ir, str(ir.get("char") or ""), is_l1_fallback, _guard_ctx
                )
        return reasons

    primary_entries: list[dict[str, Any]] = []
    primary_index: dict[int, int] = {}
    duplicate_groups: dict[int, list[dict[str, Any]]] = {}
    fallback_by_cp: dict[int, list[dict[str, Any]]] = {}
    _primary_guard_reasons = _prefetch_guard_reasons(glyph_irs, False)
    for _gi, ir in enumerate(glyph_irs):
        ch = str(ir.get("char", ""))
        if len(ch) != 1:
            failed_glyphs.append({"glyph_id": str(ir.get("glyph_id", "?")), "char": ch, "reason": "non_single_char"})
            continue
        if allowed_chars is not None and ch not in allowed_chars:
            skipped_by_charset += 1
            if len(skipped_by_charset_chars) < 500:
                skipped_by_charset_chars.append(ch)
            continue
        cp = ord(ch)
        entry = _make_entry(ir, ch, cp)
        _apply_candidate_guards(
            entry,
            reason=_primary_guard_reasons[_gi],
            reason_precomputed=True,
        )
        if cp not in primary_index:
            primary_index[cp] = len(primary_entries)
            primary_entries.append(entry)
            duplicate_groups[cp] = [entry]
        else:
            duplicate_groups[cp].append(entry)
            pi = primary_index[cp]
            cur = primary_entries[pi]
            if _entry_is_better(entry, cur):
                fallback_by_cp.setdefault(cp, []).append(cur)
                primary_entries[pi] = entry
            else:
                fallback_by_cp.setdefault(cp, []).append(entry)
    # Consensus (medoid) re-selection among equal-quality duplicates.  A master's
    # variants of one character can include stray cursive forms that still carry good
    # geometry metadata; picking the medoid of the outlines yields the majority form.
    consensus_swapped = 0
    for cp, group in duplicate_groups.items():
        if len(group) < 3:
            continue
        best_prefix = max(e["rank"][:3] for e in group)
        eligible = [e for e in group if e["rank"][:3] == best_prefix]
        if len(eligible) < 3:
            continue
        winner = _consensus_variant(eligible)
        if winner is None:
            continue
        pi = primary_index[cp]
        cur = primary_entries[pi]
        if winner["gid"] == cur["gid"]:
            continue
        fb = [e for e in fallback_by_cp.get(cp, []) if e["gid"] != winner["gid"]]
        fb.append(cur)
        fallback_by_cp[cp] = fb
        primary_entries[pi] = winner
        consensus_swapped += 1
    # L1 category skeletons act as last-resort compile fallbacks for observed
    # glyphs whose contour union fails validation (e.g. degenerate ink area),
    # avoiding missing GB2312 codepoints in an otherwise healthy font.
    _fb_guard_entries = []
    if fallback_glyph_irs:
        for ch_k, fb_ir in fallback_glyph_irs.items():
            cp = ord(ch_k)
            if cp not in primary_index:
                continue
            if allowed_chars is not None and ch_k not in allowed_chars:
                continue
            _fb_guard_entries.append((ch_k, cp, fb_ir))
    _fb_guard_reasons = _prefetch_guard_reasons(
        [fb_ir for _ch_k, _cp, fb_ir in _fb_guard_entries], True
    )
    for _fbi, (ch_k, cp, fb_ir) in enumerate(_fb_guard_entries):
        fb_entry = _make_entry(fb_ir, ch_k, cp)
        _apply_candidate_guards(
            fb_entry,
            is_l1_fallback=True,
            reason=_fb_guard_reasons[_fbi],
            reason_precomputed=True,
        )
        fb_entry["fallback_source"] = "l1_skeleton"
        fallback_by_cp.setdefault(cp, []).append(fb_entry)
    for cp, lst in fallback_by_cp.items():
        lst.sort(key=lambda e: e["selection_key"], reverse=True)

    # Every character compiled in a production skeleton context gets a deterministic
    # canonical-median fallback built from the correct Simplified centerlines.  It is
    # only compiled when topology/raster guards reject all higher-ranked candidates
    # (Traditional forms under Simplified codepoints, wrong-char plates, collapsed
    # radicals, sparse dots, ink blobs, or missing major bbox axes).
    _prof_mark("entries_guards")
    need_canonical: set[int] = set(primary_index) if (_canon_counts and fallback_glyph_irs is not None) else set()
    _canon_bp_glyphs = 0
    _canon_bp_strokes = 0
    if need_canonical:
        try:
            from mogu.corpus.bridge import skeleton_row_to_glyph_ir
            from mogu.stats.script_grammar import profile_from_style_pack
        except Exception:  # noqa: BLE001
            skeleton_row_to_glyph_ir = None  # type: ignore[assignment]
            profile_from_style_pack = None  # type: ignore[assignment]
        if skeleton_row_to_glyph_ir is not None:
            # Reuse the effective pack already built for brush prior (respects a
            # caller-supplied style_pack and its adapted/residual program) instead
            # of reloading a raw disk pack and losing that adaptation.
            _effective_pack = (
                _sp_for_prior
                if isinstance(_sp_for_prior, dict) and _sp_for_prior.get("style_tokens")
                else None
            )
            if _effective_pack is not None:
                _script_pack = _effective_pack
            else:
                _script_pack = _load_script_style_pack(cfg, master_id, script)
                if isinstance(_prog_for_prior, dict) and _prog_for_prior.get("stroke_primitives"):
                    try:
                        from mogu.compose.style_program import merge_style_program_into_style_pack

                        _script_pack = merge_style_program_into_style_pack(_script_pack, _prog_for_prior)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("style_program merge skipped for script profile: %s", exc)
            _script_stroke_stats = _load_script_stroke_stats(cfg, script)
            _script_profile = (
                profile_from_style_pack(_script_pack, script)
                if profile_from_style_pack is not None
                else {}
            )
            _profile_source = (
                "style_pack"
                if isinstance(_script_pack, dict) and _script_pack.get("style_tokens")
                else "script_constant"
            )
            _primary_w_samples: list[float] = []
            for _pe in primary_entries:
                if _pe.get("selection_key") == (-10,):
                    continue
                for _pst in ((_pe.get("ir") or {}).get("strokes") or []):
                    for _pw in (_pst.get("widths_em") or []):
                        try:
                            _pwf = float(_pw)
                            if _pwf > 2.0:
                                _primary_w_samples.append(_pwf)
                        except (TypeError, ValueError):
                            pass
            _primary_w_med: float | None = (
                float(sorted(_primary_w_samples)[len(_primary_w_samples) // 2])
                if len(_primary_w_samples) >= 8
                else None
            )
            _fb_items: list[tuple[int, str]] = []
            for cp in sorted(need_canonical):
                ch_k = chr(cp)
                if not ch_k or ch_k not in _canon_counts:
                    continue
                if allowed_chars is not None and ch_k not in allowed_chars:
                    continue
                _fb_items.append((cp, ch_k))
            _fb_payload: dict[str, Any] = {
                "script": script,
                "layer1_dir": cfg.paths.layer1_dir,
                "db_path": cfg.paths.db_path,
                "os_v2_dir": cfg.paths.os_v2,
                "script_stroke_stats": _script_stroke_stats,
                "brush_prior": brush_prior,
                "allowed_chars": allowed_chars,
                "script_profile": _script_profile,
                "profile_source": _profile_source,
                "primary_w_med": _primary_w_med,
                "physics_prior": physics_prior,
            }
            _fb_results: list[Any] = [None] * len(_fb_items)
            if _fb_items:
                _fb_workers = _resolve_builder_workers()
                if _fb_workers > 1 and len(_fb_items) >= 16 and hasattr(os, "fork"):
                    try:
                        n_fb = len(_fb_items)
                        _chunk_n = max(_fb_workers, min(n_fb, max(1, n_fb // 64)))
                        _bounds = [(i * n_fb) // _chunk_n for i in range(_chunk_n + 1)]
                        _jobs: list[tuple[int, int, list[tuple[int, str]]]] = []
                        for _ci in range(_chunk_n):
                            _a, _b = _bounds[_ci], _bounds[_ci + 1]
                            if _b > _a:
                                _jobs.append((len(_jobs), _a, _fb_items[_a:_b]))
                        _CANON_FB_STATE.clear()
                        _CANON_FB_STATE.update(_fb_payload)
                        _mp_ctx = multiprocessing.get_context("fork")
                        with ProcessPoolExecutor(
                            max_workers=min(_fb_workers, len(_jobs)), mp_context=_mp_ctx
                        ) as _pool:
                            _outs = list(_pool.map(_canonical_fb_worker_chunk, _jobs, chunksize=1))
                        for _k, _a, _sub in _outs:
                            for _off, _res in enumerate(_sub):
                                _fb_results[_a + _off] = _res
                        logger.info(
                            "canonical fallback stage: %d glyphs processed with %d workers",
                            len(_fb_items), min(_fb_workers, len(_jobs)),
                        )
                    except Exception as exc:  # noqa: BLE001 - fall back to serial
                        logger.warning("parallel canonical fallback failed (%s); falling back to serial", exc)
                        _fb_results = [
                            _build_canonical_fallback_ir(_ch, _fb_payload) for _cp, _ch in _fb_items
                        ]
                else:
                    _fb_results = [
                        _build_canonical_fallback_ir(_ch, _fb_payload) for _cp, _ch in _fb_items
                    ]
            # Prefetch guard reasons for all canonical fallback IRs in parallel, then
            # assemble entries deterministically in sorted codepoint order.
            _fb_guard_irs = [
                _res["fb_ir"] for _res in _fb_results if isinstance(_res, dict) and _res.get("fb_ir")
            ]
            _fb_guard_reasons = _prefetch_guard_reasons(_fb_guard_irs, True) if _fb_guard_irs else []
            _fb_ri = 0
            for (_cp, _ch_k), _res in zip(_fb_items, _fb_results):
                if not isinstance(_res, dict):
                    continue
                fb_ir = _res["fb_ir"]
                _fallback_origin = str(_res["origin"])
                _fallback_source_label = str(_res["source_label"])
                _canon_bp_glyphs += int(_res.get("bp_glyphs") or 0)
                _canon_bp_strokes += int(_res.get("bp_strokes") or 0)
                fb_entry = _make_entry(fb_ir, _ch_k, _cp)
                _apply_candidate_guards(
                    fb_entry,
                    is_l1_fallback=True,
                    reason=_fb_guard_reasons[_fb_ri] if _fb_ri < len(_fb_guard_reasons) else None,
                    reason_precomputed=True,
                )
                _fb_ri += 1
                # Rank canonical repairs above demoted candidates (-10,) but below any
                # healthy observed/L1 candidate, so it only takes over when guards or
                # raster validation reject the primary alternatives.
                fb_entry["selection_key"] = (-1,)
                fb_entry["fallback_source"] = _fallback_source_label
                fb_entry["canonical_fallback_origin"] = _fallback_origin
                fallback_by_cp.setdefault(_cp, []).append(fb_entry)
                candidate_guard_stats["canonical_fallbacks_added"] += 1
                if _fallback_origin == "corpus_canonical":
                    candidate_guard_stats["corpus_canonical_fallbacks_added"] = (
                        int(candidate_guard_stats.get("corpus_canonical_fallbacks_added", 0)) + 1
                    )
                elif _fallback_origin == "external_font_canonical":
                    candidate_guard_stats["external_font_canonical_fallbacks_added"] = (
                        int(candidate_guard_stats.get("external_font_canonical_fallbacks_added", 0)) + 1
                    )
            for cp, lst in fallback_by_cp.items():
                lst.sort(key=lambda e: e["selection_key"], reverse=True)

    if _canon_bp_glyphs or _canon_bp_strokes:
        _base_g = int(brush_prior_manifest.get("glyphs_injected", 0) or 0)
        _base_s = int(brush_prior_manifest.get("strokes_injected", 0) or 0)
        brush_prior_manifest["applied"] = True
        brush_prior_manifest["glyphs_injected"] = _base_g + _canon_bp_glyphs
        brush_prior_manifest["strokes_injected"] = _base_s + _canon_bp_strokes
        brush_prior_manifest["canonical_fallback"] = {
            "glyphs": _canon_bp_glyphs,
            "strokes": _canon_bp_strokes,
        }

    _prof_mark("canonical_fallbacks")
    # Near-duplicate repair: rare characters sometimes share a mislabelled plate or
    # collapsed L1 median (v18 seal 锎/锏, 荃/莶, 伦/伧 ...; clerical 伙/夥).
    # Detect visually near-identical candidate outlines via 24x24 IoU and, when the
    # canonical medians are genuinely distinct, force the worse-fitting character to
    # its canonical fallback instead of emitting two near-identical glyphs.
    try:
        import numpy as _np_nd
        from PIL import Image as _PILImage

        def _candidate_norm_mask(ir_doc: dict[str, Any]) -> Any | None:
            try:
                m = _stroke_mask(ir_doc, size=64)
            except Exception:  # noqa: BLE001
                return None
            if m is None:
                return None
            arr = _np_nd.asarray(m, dtype=bool)
            if not arr.any():
                return None
            ys, xs = _np_nd.nonzero(arr)
            crop = (arr[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1] * 255).astype(_np_nd.uint8)
            return _np_nd.asarray(_PILImage.fromarray(crop).resize((24, 24), _PILImage.BOX)) > 0

        def _mask_dhash(mask: Any) -> int:
            crop = (mask.astype(_np_nd.uint8) * 255)
            small = _np_nd.asarray(_PILImage.fromarray(crop).resize((9, 8), _PILImage.BOX))
            dh = 0
            for r in range(8):
                for c in range(8):
                    dh = (dh << 1) | int(small[r, c] > small[r, c + 1])
            return dh

        def _canonical_mask24(ch: str) -> Any | None:
            try:
                cst = canonical_skeleton_strokes(ch, width_scale=0.9)
                if not cst:
                    return None
                ir_c, _r = skeleton_row_to_glyph_ir(
                    {"char": ch, "source": "assembled", "strokes": cst,
                     "builder_version": "near_dup_canonical_probe"},
                    script=script or "kai",
                )
            except Exception:  # noqa: BLE001
                return None
            if not ir_c:
                return None
            return _candidate_norm_mask(ir_c)

        best_by_cp: dict[int, dict[str, Any]] = {}
        for cp, entry in primary_index.items():
            cands = sorted(
                [primary_entries[entry]] + list(fallback_by_cp.get(cp, [])),
                key=lambda e: e.get("selection_key") or (),
                reverse=True,
            )
            if cands:
                best_by_cp[cp] = cands[0]
        masks: dict[int, Any] = {}
        _nd_items: list[tuple[int, dict[str, Any]]] = []
        for cp, cand in best_by_cp.items():
            if _is_canonical_fallback(cand.get("ir") or {}):
                continue
            _nd_items.append((cp, cand.get("ir") or {}))
        _nd_done = False
        _nd_workers = _resolve_builder_workers()
        if _nd_items and _nd_workers > 1 and len(_nd_items) >= 32:
            try:
                _n_nd = len(_nd_items)
                _chunk_n = max(_nd_workers, min(_n_nd, max(1, _n_nd // 64)))
                _bounds = [(i * _n_nd) // _chunk_n for i in range(_chunk_n + 1)]
                _nd_jobs: list[tuple[int, int, int]] = []
                for _ci in range(_chunk_n):
                    _a, _b = _bounds[_ci], _bounds[_ci + 1]
                    if _b > _a:
                        _nd_jobs.append((len(_nd_jobs), _a, _b))
                _NEAR_DUP_STATE.clear()
                _NEAR_DUP_STATE["items"] = _nd_items
                _mp_ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(
                    max_workers=min(_nd_workers, len(_nd_jobs)), mp_context=_mp_ctx
                ) as _pool:
                    _nd_outs = list(_pool.map(_near_dup_mask_chunk, _nd_jobs, chunksize=1))
                for _k, _sub in _nd_outs:
                    for _cp, _m in _sub:
                        if _m is not None:
                            masks[_cp] = _m
                _nd_done = True
            except Exception as _exc:  # noqa: BLE001 - fall back to serial
                logger.warning("parallel near-dup masks failed (%s); falling back to serial", _exc)
                masks = {}
        if not _nd_done:
            for cp, ir_doc in _nd_items:
                m = _candidate_norm_mask(ir_doc)
                if m is not None:
                    masks[cp] = m
        buckets: dict[tuple[int, int], list[int]] = {}
        for cp, m in masks.items():
            dh = _mask_dhash(m)
            for shift in (0, 16, 32, 48):
                buckets.setdefault((shift, (dh >> shift) & 0xFFFF), []).append(cp)
        seen_pairs: set[tuple[int, int]] = set()
        repaired_cps: set[int] = set()
        canon_mask_cache: dict[str, Any | None] = {}
        for key, cps in buckets.items():
            if len(cps) < 2 or len(cps) > 400:
                continue
            for i in range(len(cps)):
                for j in range(i + 1, len(cps)):
                    cpa, cpb = cps[i], cps[j]
                    pair_key = (min(cpa, cpb), max(cpa, cpb))
                    if pair_key in seen_pairs:
                        continue
                    seen_pairs.add(pair_key)
                    A, B = masks[cpa], masks[cpb]
                    inter = int((A & B).sum())
                    uni = int((A | B).sum())
                    if uni <= 0 or inter / float(uni) < 0.85:
                        continue
                    cha, chb = chr(cpa), chr(cpb)
                    ca = canon_mask_cache.setdefault(cha, _canonical_mask24(cha))
                    cb = canon_mask_cache.setdefault(chb, _canonical_mask24(chb))
                    if ca is not None and cb is not None:
                        ci = int((ca & cb).sum())
                        cu = int((ca | cb).sum())
                        if cu > 0 and ci / float(cu) >= 0.82:
                            continue
                    # Pick the candidate less faithful to canonical as the repair target.
                    sides: list[tuple[float, int]] = []
                    for cp_x, ch_x in ((cpa, cha), (cpb, chb)):
                        if cp_x in repaired_cps:
                            continue
                        c_x = best_by_cp.get(cp_x)
                        if not c_x or _is_canonical_fallback(c_x.get("ir") or {}):
                            continue
                        try:
                            dx = canonical_chamfer_distance(
                                ch_x, (c_x.get("ir") or {}).get("strokes") or [],
                                normalize=True, preserve_aspect=False,
                            )
                        except Exception:  # noqa: BLE001
                            dx = None
                        sides.append((float(dx) if dx is not None else 99.0, cp_x))
                    if not sides:
                        continue
                    sides.sort(reverse=True)
                    cp_fix = sides[0][1]
                    fix_cands = fallback_by_cp.get(cp_fix, [])
                    canon_entry = next(
                        (e for e in fix_cands if str(e.get("fallback_source") or "") == "canonical_medians"),
                        None,
                    )
                    if canon_entry is None:
                        continue
                    # Verify canonical replacement actually separates the pair.
                    new_mask = _candidate_norm_mask(canon_entry.get("ir") or {})
                    other_cp = cpb if cp_fix == cpa else cpa
                    other_mask = masks.get(other_cp)
                    if new_mask is not None and other_mask is not None:
                        ni = int((new_mask & other_mask).sum())
                        nu = int((new_mask | other_mask).sum())
                        if nu > 0 and ni / float(nu) >= 0.85:
                            continue
                    # Demote all non-canonical candidates for this codepoint; rank the
                    # canonical repair above them (-1,) so the main loop picks it.
                    for e in [primary_entries[primary_index[cp_fix]]] + list(fix_cands):
                        if _is_canonical_fallback(e.get("ir") or {}):
                            e["selection_key"] = (-1,)
                        else:
                            e["selection_key"] = (-10,)
                    repaired_cps.add(cp_fix)
                    candidate_guard_stats["near_duplicate_repaired"] += 1
                    best_by_cp[cp_fix] = canon_entry
    except Exception:  # noqa: BLE001 - repair is additive, never break font build
        pass

    _prof_mark("near_dup_repair")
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

    if len(cold_entries) >= 8:
        workers = resolve_workers(item_count=max(1, len(cold_entries) // 8))
        worker_args = [
            (e["ir"], e["gid"], e["ir_hash"], str(e["cache_file"]), _effective_min_area(e["char"]), max_area_ratio, float(upm), float(corner_dwell_gain), chisel_cfg, decarve_cfg)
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

    _prof_mark("outline_compile")
    seen_codepoints: set[int] = set()
    compiled_contours: dict[str, list[list[tuple[float, float]]]] = {}
    chosen_by_cp: dict[int, str] = {}
    chosen_by_cp_hash: dict[int, str] = {}
    chosen_cand_by_char: dict[str, dict[str, Any]] = {}
    fallback_glyphs: list[dict[str, Any]] = []
    build_warnings: list[str] = []
    seen_outline_sigs: dict[str, str] = {}
    duplicate_nudged_chars: list[str] = []
    final_cache_hits = 0

    def _load_final_outline_cache(cand: dict[str, Any]):
        fpath = cand.get("final_cache_file")
        if not isinstance(fpath, Path) or not fpath.exists():
            return None
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if int(data.get("rev") or 0) != _FINAL_CACHE_REV:
                return None
            ctrs = data.get("contours")
            ratio = data.get("area_ratio")
            if not isinstance(ctrs, list) or not isinstance(ratio, (int, float)):
                return None
            contours_loaded = [
                [(float(pt[0]), float(pt[1])) for pt in ring] for ring in ctrs
            ]
            if not contours_loaded:
                return None
            os.utime(fpath, None)
            return contours_loaded, float(ratio), [str(w) for w in (data.get("warnings") or [])]
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
            try:
                fpath.unlink(missing_ok=True)
            except OSError:
                pass
            return None

    def _save_final_outline_cache(
        cand: dict[str, Any], contours: Any, ratio: float, warning: str | None
    ) -> None:
        fpath = cand.get("final_cache_file")
        if not isinstance(fpath, Path):
            return
        try:
            payload = json.dumps(
                {
                    "rev": _FINAL_CACHE_REV,
                    "contours": contours,
                    "area_ratio": round(float(ratio), 6),
                    "warnings": [warning] if warning else [],
                },
                separators=(",", ":"),
            )
            fd, tmp_name = tempfile.mkstemp(dir=str(fpath.parent), prefix=".tmpf_", suffix=".json")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                os.replace(tmp_name, fpath)
            except Exception:
                try:
                    os.unlink(tmp_name)
                except OSError:
                    pass
                raise
        except Exception:  # noqa: BLE001 - cache write must never break build
            pass

    # Process-parallel prefetch of the per-glyph finalise/normalise/fence stage.
    # Only pure per-candidate work runs in workers; selection, duplicate detection
    # and glyph ordering stay sequential and deterministic in this process.
    _prefetched: dict[int, dict[str, Any]] = {}
    _pf_tasks: list[dict[str, Any]] = []
    for _pf_entry in primary_entries:
        _pf_cands = sorted(
            [_pf_entry] + list(fallback_by_cp.get(_pf_entry["cp"], [])),
            key=lambda e: e.get("selection_key") or (),
            reverse=True,
        )
        for _ci, _cand in enumerate(_pf_cands):
            _is_prim = _cand is _pf_entry
            if _is_prim and (
                _cand.get("error") is not None or _cand.get("contours") is None
            ):
                continue
            _pf_cache = _cand.get("final_cache_file")
            if isinstance(_pf_cache, Path) and _pf_cache.exists():
                continue
            _pf_tasks.append(
                {
                    "key": id(_cand),
                    "char": _cand["char"],
                    "ir": _cand.get("ir"),
                    "gid": str(_cand.get("gid")),
                    "ir_hash": _cand.get("ir_hash"),
                    "contours": _cand.get("contours") if _is_prim else None,
                    "is_primary": _is_prim,
                    "cand_idx": _ci,
                    "candidates_n": len(_pf_cands),
                    "cache_file": str(_cand.get("cache_file")),
                    "final_cache_path": str(_pf_cache) if isinstance(_pf_cache, Path) else None,
                    "compile_args": None
                    if _is_prim
                    else (
                        _cand.get("ir"),
                        str(_cand.get("gid")),
                        str(_cand.get("ir_hash")),
                        str(_cand.get("cache_file")),
                        _effective_min_area(_cand["char"]),
                        max_area_ratio,
                        float(upm),
                        float(corner_dwell_gain or 0.0),
                        chisel_cfg,
                        decarve_cfg,
                    ),
                }
            )
    _pf_workers = _resolve_builder_workers()
    if _pf_tasks and _pf_workers > 1 and len(_pf_tasks) >= 8:
        try:
            _n_pf = len(_pf_tasks)
            _chunk_n = max(_pf_workers, min(_n_pf, max(1, _n_pf // 64)))
            _bounds = [(i * _n_pf) // _chunk_n for i in range(_chunk_n + 1)]
            _pf_jobs: list[tuple[int, int, int]] = []
            for _ci in range(_chunk_n):
                _a, _b = _bounds[_ci], _bounds[_ci + 1]
                if _b > _a:
                    _pf_jobs.append((len(_pf_jobs), _a, _b))
            _FIN_PREFETCH_STATE.clear()
            _FIN_PREFETCH_STATE["tasks"] = _pf_tasks
            _FIN_PREFETCH_STATE["ctx"] = _fin_ctx
            _mp_ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(
                max_workers=min(_pf_workers, len(_pf_jobs)), mp_context=_mp_ctx
            ) as _pool:
                _pf_done = list(_pool.map(_finalize_prefetch_worker, _pf_jobs, chunksize=1))
            for _k, _sub in _pf_done:
                for _key, _res in _sub:
                    if _res.get("kind") == "exception":
                        continue
                    _prefetched[_key] = _res
            logger.info(
                "builder finalize prefetch: %d/%d candidates processed with %d workers",
                len(_prefetched), len(_pf_tasks), min(_pf_workers, len(_pf_jobs)),
            )
        except Exception as exc:  # noqa: BLE001 - fall back to inline serial computation
            logger.warning("builder finalize prefetch failed (%s); computing inline", exc)
            _prefetched = {}

    _prof_mark("finalize_prefetch")
    for entry in primary_entries:
        candidates = sorted(
            [entry] + list(fallback_by_cp.get(entry["cp"], [])),
            key=lambda e: e.get("selection_key") or (),
            reverse=True,
        )
        candidate_failures: list[dict[str, str]] = []
        deferred_area: list[dict[str, Any]] = []
        deferred_dup: list[dict[str, Any]] = []
        compiled = False
        for cand_idx, cand in enumerate(candidates):
            contours = cand["contours"]
            err = cand["error"]
            _res_cand = _prefetched.pop(id(cand), None)
            if _res_cand is not None and _res_cand.get("kind") == "compile_failed":
                candidate_failures.append(
                    {
                        "glyph_id": str(cand["gid"]),
                        "char": cand["char"],
                        "status": "font_build_failed",
                        "reason": _res_cand.get("reason") or "outline_compile_failed",
                    }
                )
                continue
            if _res_cand is None:
                if cand_idx > 0 or contours is None:
                    cfile = cand["cache_file"]
                    if cfile.exists():
                        try:
                            cached_data = json.loads(cfile.read_text(encoding="utf-8"))
                            contours = [
                                [(float(p[0]), float(p[1])) for p in ring] for ring in cached_data.get("contours", [])
                            ]
                            os.utime(cfile, None)  # Refresh mtime for true LRU eviction
                            cache_hits += 1
                        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OSError):
                            cfile.unlink(missing_ok=True)
                            contours = None
                    if contours is None:
                        contours, err = _compile_outline(cand["ir"], cand["char"], cand["gid"], cand["ir_hash"], cfile)
                if err is not None or contours is None:
                    candidate_failures.append(
                        {
                            "glyph_id": str(cand["gid"]),
                            "char": cand["char"],
                            "status": "font_build_failed",
                            "reason": err or "outline_compile_failed",
                        }
                    )
                    continue
            try:
                ch_val = str(cand.get("char") or "")
                if _res_cand is not None:
                    # Worker already finalised (and cached) this candidate; consume the
                    # returned result directly instead of re-reading the cache file.
                    if _res_cand.get("kind") == "failed":
                        raise OutlineValidationError(str(_res_cand.get("reason") or "outline_finalize_failed"))
                    if _res_cand.get("warnings"):
                        build_warnings.extend(_res_cand["warnings"])
                    if _res_cand.get("ir_changed") and _res_cand.get("ir") is not None:
                        cand = dict(cand)
                        cand["ir"] = _res_cand["ir"]
                    if _res_cand.get("cache_hit"):
                        cache_hits += 1
                    if _res_cand.get("kind") == "deferred_area":
                        candidate_failures.append(
                            {
                                "glyph_id": str(cand["gid"]),
                                "char": cand["char"],
                                "status": "font_build_skipped",
                                "reason": _res_cand["reason"],
                            }
                        )
                        deferred_area.append(
                            {
                                "cand": cand,
                                "contours": _res_cand["contours"],
                                "dist": _res_cand["dist"],
                            }
                        )
                        continue
                    contours = _res_cand.get("contours")
                    if contours is None:
                        contours = _read_final_cache_contours(_res_cand.get("cache_path"))
                    if contours is None:
                        _res_cand = None
                    else:
                        area_ratio = _res_cand["area_ratio"]
                if _res_cand is None:
                    _final_cached = _load_final_outline_cache(cand)
                    if _final_cached is not None:
                        contours, area_ratio, _nw_list = _final_cached
                        final_cache_hits += 1
                        for _nw_cached in _nw_list:
                            build_warnings.append(_nw_cached)
                    else:
                        _res_cand = _finalize_glyph_candidate(
                            cand,
                            contours,
                            cand_idx,
                            len(candidates),
                            _fin_ctx,
                            cache_path=cand.get("final_cache_file"),
                        )
                        if _res_cand.get("kind") == "failed":
                            raise OutlineValidationError(str(_res_cand.get("reason") or "outline_finalize_failed"))
                        if _res_cand.get("warnings"):
                            build_warnings.extend(_res_cand["warnings"])
                        if _res_cand.get("ir") is not None and _res_cand.get("ir") is not cand.get("ir"):
                            cand = dict(cand)
                            cand["ir"] = _res_cand["ir"]
                        if _res_cand.get("kind") == "deferred_area":
                            candidate_failures.append(
                                {
                                    "glyph_id": str(cand["gid"]),
                                    "char": cand["char"],
                                    "status": "font_build_skipped",
                                    "reason": _res_cand["reason"],
                                }
                            )
                            deferred_area.append(
                                {
                                    "cand": cand,
                                    "contours": _res_cand["contours"],
                                    "dist": _res_cand["dist"],
                                }
                            )
                            continue
                        contours = _res_cand["contours"]
                        area_ratio = _res_cand["area_ratio"]
                sig = _contours_signature(contours)
                other = seen_outline_sigs.get(sig)
                if other is not None and other != cand["char"]:
                    reason = f"duplicate_outline_of:{other}"
                    if cand_idx < len(candidates) - 1:
                        candidate_failures.append({
                            "glyph_id": str(cand["gid"]), "char": cand["char"],
                            "status": "font_build_skipped", "reason": reason,
                        })
                        deferred_dup.append({"cand": cand, "contours": contours, "sig": sig})
                        continue
                    deferred_dup.append({"cand": cand, "contours": contours, "sig": sig})
                    candidate_failures.append({
                        "glyph_id": str(cand["gid"]), "char": cand["char"],
                        "status": "font_build_skipped", "reason": reason,
                    })
                    continue
                ttg = _contours_to_ttglyph(contours, ascender=ascender)
            except OutlineValidationError as exc:
                candidate_failures.append(
                    {
                        "glyph_id": str(cand["gid"]),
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
            chosen_by_cp[cp] = str(cand["gid"])
            chosen_by_cp_hash[cp] = cand["ir_hash"]
            chosen_cand_by_char[ch] = cand
            seen_outline_sigs[sig] = ch
            compiled_contours[ch] = contours
            glyph_order.append(gname)
            cmap[cp] = gname
            glyf_table[gname] = ttg
            lsb = int(getattr(ttg, "xMin", 0) or 0)
            tsb = int(ascender - int(getattr(ttg, "yMax", ascender) or ascender))
            hmtx[gname] = (upm, lsb)
            vmtx[gname] = (upm, tsb)
            source_ir_hashes.append(cand["ir_hash"])
            if str(cand["gid"]) != str(entry["gid"]):
                _fb_rec: dict[str, Any] = {
                    "char": ch,
                    "primary_glyph_id": str(entry["gid"]),
                    "selected_glyph_id": str(cand["gid"]),
                    "fallback_source": str(cand.get("fallback_source") or "duplicate_variant"),
                    "primary_errors": candidate_failures,
                }
                _sel_prov = (cand.get("ir") or {}).get("provenance") or {}
                if isinstance(_sel_prov.get("fallback_script_profile"), dict):
                    _fb_rec["fallback_script_profile"] = dict(_sel_prov["fallback_script_profile"])
                fallback_glyphs.append(_fb_rec)
            compiled = True
            break
        if not compiled and deferred_area:
            # All candidates fell outside the preferred ink band: keep the closest one
            # rather than silently dropping a GB2312 codepoint.
            _da = min(deferred_area, key=lambda d: d["dist"])
            _cand_da = _da["cand"]
            _ctrs_da = _da["contours"]
            _ctrs_da, _ratio_da, _nw_da = _normalize_ink_weight(
                _cand_da,
                _ctrs_da,
                str(_cand_da.get("char") or ""),
                _contour_net_area_ratio(_ctrs_da, float(upm)),
            )
            if _nw_da:
                build_warnings.append(_nw_da)
            _ctrs_da, _fg_da = _guard_fence_artifacts(
                _ctrs_da,
                _cand_da.get("ir") or {},
                str(_cand_da.get("char") or ""),
                _compile_direct,
                _finalize_contours,
            )
            if _fg_da:
                build_warnings.append(_fg_da)
            try:
                _ttg_da = _contours_to_ttglyph(_ctrs_da, ascender=ascender)
            except OutlineValidationError:
                _ttg_da = None
            if _ttg_da is not None:
                _sig_da = _contours_signature(_ctrs_da)
                _other_da = seen_outline_sigs.get(_sig_da)
                if _other_da is not None and _other_da != _cand_da["char"]:
                    deferred_dup.append({"cand": _cand_da, "contours": _ctrs_da, "sig": _sig_da})
                else:
                    cp_da, ch_da, gname_da = _cand_da["cp"], _cand_da["char"], _cand_da["gname"]
                    seen_outline_sigs[_sig_da] = ch_da
                    seen_codepoints.add(cp_da)
                    chosen_by_cp[cp_da] = str(_cand_da["gid"])
                    chosen_by_cp_hash[cp_da] = _cand_da["ir_hash"]
                    chosen_cand_by_char[ch_da] = _cand_da
                    compiled_contours[ch_da] = _ctrs_da
                    glyph_order.append(gname_da)
                    cmap[cp_da] = gname_da
                    glyf_table[gname_da] = _ttg_da
                    lsb = int(getattr(_ttg_da, "xMin", 0) or 0)
                    tsb = int(ascender - int(getattr(_ttg_da, "yMax", ascender) or ascender))
                    hmtx[gname_da] = (upm, lsb)
                    vmtx[gname_da] = (upm, tsb)
                    source_ir_hashes.append(_cand_da["ir_hash"])
                    compiled = True
                    build_warnings.append(
                        f"ink_band_relaxed:{ch_da} ink_area={_contour_net_area_ratio(_ctrs_da, float(upm)):.4f}"
                    )
        if not compiled and deferred_dup:
            # Cross-character outline collision survived every alternate candidate
            # (e.g. corpus 菰 vectorized to the same geometry as 菇).  A 2-UPM nudge
            # leaves a near-duplicate that fails release QA, so first synthesize a
            # genuinely different last-resort outline: external native font, then
            # canonical medians + script topology.
            _dd = deferred_dup[0]
            _cand_dd = _dd["cand"]
            cp_dd = _cand_dd["cp"]
            ch_dd = str(_cand_dd["char"])
            _repaired_dup = False
            try:
                from mogu.corpus.bridge import skeleton_row_to_glyph_ir as _row_to_ir

                _repair_candidates: list[tuple[str, dict[str, Any] | None]] = []
                try:
                    from mogu.stats.script_canonical import external_font_canonical_row

                    _ext_row = external_font_canonical_row(
                        ch_dd, str(script or _resolved_script or "kai"), cfg.paths.os_v2
                    )
                    if isinstance(_ext_row, dict):
                        _repair_candidates.append(("external_font_canonical", _ext_row))
                except Exception:  # noqa: BLE001
                    pass
                try:
                    _canon_st = canonical_skeleton_strokes(ch_dd, None, width_scale=1.0)
                    if _canon_st:
                        _canon_st = _fit_canonical_strokes_to_em(_canon_st)
                        _rep_s = str(script or _resolved_script or "kai").strip().lower()
                        _rep_topo = None
                        if _rep_s != "kai":
                            try:
                                from mogu.stats.script_topology import (
                                    apply_script_topology_grammar,
                                    load_topology_profile,
                                )

                                _p = load_topology_profile(cfg.paths.layer1_dir / _rep_s, _rep_s)
                                _rec = {
                                    "char": ch_dd,
                                    "script": _rep_s,
                                    "source": "assembled",
                                    "strokes": _canon_st,
                                    "layout": {},
                                    "evidence": {},
                                }
                                apply_script_topology_grammar(_rec, profile=_p, force=True)
                                _canon_st = _rec.get("strokes") or _canon_st
                                _rep_topo = (_rec.get("evidence") or {}).get("script_topology")
                            except Exception:  # noqa: BLE001
                                _rep_topo = None
                        _repair_candidates.append((
                            "canonical_medians",
                            {
                                "char": ch_dd,
                                "source": "assembled",
                                "strokes": _canon_st,
                                "builder_version": "canonical_medians_collision_repair",
                                "n_observed_glyphs": 0,
                                "evidence": {
                                    "canonical_medians": {"reason": "duplicate_outline_collision_repair"},
                                    "script_topology": _rep_topo or {"applied": True, "mode": "none"},
                                    "script_grammar": {"applied": True},
                                },
                            },
                        ))
                except Exception:  # noqa: BLE001
                    pass
                if fallback_glyph_irs is None:
                    # Low-level builder calls without category/skeleton fallbacks
                    # retain the legacy deterministic nudge contract (exercised by
                    # QA tests that construct the near-duplicate record directly).
                    _repair_candidates = []
                for _rep_origin, _rep_row in _repair_candidates:
                    if not isinstance(_rep_row, dict):
                        continue
                    _rep_ir, _rr = _row_to_ir(_rep_row, script=script or _resolved_script or "kai")
                    if not _rep_ir:
                        continue
                    try:
                        _rep_entry = _make_entry(_rep_ir, ch_dd, cp_dd)
                        _rc = _compile_direct(_rep_ir, ch_dd)
                        _rc = _finalize_contours(_rc, ch_dd, _rep_ir)
                        _rc, _rratio, _rnw = _normalize_ink_weight(
                            _rep_entry, _rc, ch_dd, _contour_net_area_ratio(_rc, float(upm))
                        )
                        if _rnw:
                            build_warnings.append(_rnw)
                        _rc, _rfg = _guard_fence_artifacts(
                            _rc, _rep_ir, ch_dd, _compile_direct, _finalize_contours
                        )
                        if _rfg:
                            build_warnings.append(_rfg)
                        _rsig = _contours_signature(_rc)
                        _rother = seen_outline_sigs.get(_rsig)
                        if _rother is not None and _rother != ch_dd:
                            continue
                        _rttg = _contours_to_ttglyph(_rc, ascender=ascender)
                    except Exception:  # noqa: BLE001
                        continue
                    seen_outline_sigs[_rsig] = ch_dd
                    seen_codepoints.add(cp_dd)
                    chosen_by_cp[cp_dd] = str(_rep_entry["gid"])
                    chosen_by_cp_hash[cp_dd] = _rep_entry["ir_hash"]
                    chosen_cand_by_char[ch_dd] = _rep_entry
                    compiled_contours[ch_dd] = _rc
                    gname_dd = _rep_entry["gname"]
                    glyph_order.append(gname_dd)
                    cmap[cp_dd] = gname_dd
                    glyf_table[gname_dd] = _rttg
                    lsb = int(getattr(_rttg, "xMin", 0) or 0)
                    tsb = int(ascender - int(getattr(_rttg, "yMax", ascender) or ascender))
                    hmtx[gname_dd] = (upm, lsb)
                    vmtx[gname_dd] = (upm, tsb)
                    source_ir_hashes.append(_rep_entry["ir_hash"])
                    fallback_glyphs.append({
                        "char": ch_dd,
                        "primary_glyph_id": str(entry["gid"]),
                        "selected_glyph_id": str(_rep_entry["gid"]),
                        "fallback_source": _rep_origin,
                        "primary_errors": candidate_failures,
                        "collision_repair": True,
                    })
                    candidate_guard_stats["duplicate_outline_fallback_repaired"] += 1
                    if _rep_origin == "external_font_canonical":
                        candidate_guard_stats["external_font_canonical_fallbacks_added"] = (
                            int(candidate_guard_stats.get("external_font_canonical_fallbacks_added", 0)) + 1
                        )
                    compiled = True
                    _repaired_dup = True
                    build_warnings.append(f"duplicate_outline_repaired:{ch_dd}:{_rep_origin}")
                    break
            except Exception:  # noqa: BLE001
                _repaired_dup = False
            if not _repaired_dup:
                # Last resort: deterministic sub-pixel offset so distinct codepoints
                # never share byte-identical glyf outlines (QA will still report near-dup).
                dx_dd = 2.0 if (cp_dd & 1) else -2.0
                _ctrs_dd = _nudge_contours(_dd["contours"], dx_dd, 0.0)
                try:
                    _ttg_dd = _contours_to_ttglyph(_ctrs_dd, ascender=ascender)
                except OutlineValidationError:
                    _ttg_dd = None
                if _ttg_dd is not None:
                    gname_dd = _cand_dd["gname"]
                    seen_codepoints.add(cp_dd)
                    chosen_by_cp[cp_dd] = str(_cand_dd["gid"])
                    chosen_by_cp_hash[cp_dd] = _cand_dd["ir_hash"]
                    chosen_cand_by_char[ch_dd] = _cand_dd
                    compiled_contours[ch_dd] = _ctrs_dd
                    glyph_order.append(gname_dd)
                    cmap[cp_dd] = gname_dd
                    glyf_table[gname_dd] = _ttg_dd
                    lsb = int(getattr(_ttg_dd, "xMin", 0) or 0)
                    tsb = int(ascender - int(getattr(_ttg_dd, "yMax", ascender) or ascender))
                    hmtx[gname_dd] = (upm, lsb)
                    vmtx[gname_dd] = (upm, tsb)
                    source_ir_hashes.append(_cand_dd["ir_hash"])
                    duplicate_nudged_chars.append(ch_dd)
                    compiled = True
                    build_warnings.append(f"duplicate_outline_nudged:{ch_dd} dx={dx_dd}")
        if not compiled:
            failed_glyphs.extend(candidate_failures)

    _prof_mark("finalize_loop")
    # Tier 3/4 fallback entries (L1 category skeleton / canonical medians) are
    # synthesized inside this builder, after the pipeline's glyph_irs style-transfer
    # pass.  Apply the same real-trace style transfer lazily only to fallback glyphs
    # that actually won selection, so unseen/fallback output never ships raw canonical
    # Kai geometry.
    fallback_style_transfer_stats = {
        "tier3_l1_skeleton_styled": 0,
        "tier4_canonical_styled": 0,
        "style_transfer_failed": 0,
        "style_transfer_duplicate_rejected": 0,
    }
    if style_transfer_fn is not None and fallback_glyphs:
        for fg in fallback_glyphs:
            fg_ch = str(fg.get("char") or "")
            fg_src = str(fg.get("fallback_source") or "")
            if fg_src not in (
                "canonical_medians",
                "l1_skeleton",
                "corpus_canonical",
                "external_font_canonical",
            ):
                continue
            cand_fb = chosen_cand_by_char.get(fg_ch)
            if cand_fb is None:
                continue
            tier_fb = (
                "tier4_canonical_stylefit"
                if fg_src in ("canonical_medians", "external_font_canonical")
                else "tier3_l1_stylefit"
            )
            try:
                styled_ir = style_transfer_fn(cand_fb.get("ir") or {}, fg_ch, tier_fb)
            except Exception:  # noqa: BLE001 - additive transfer must never break build
                styled_ir = None
            if not isinstance(styled_ir, dict) or not (styled_ir.get("strokes") or []):
                fallback_style_transfer_stats["style_transfer_failed"] += 1
                continue
            try:
                new_ctrs = _finalize_contours(
                    _compile_direct(styled_ir, fg_ch), fg_ch, styled_ir
                )
                new_cand_fb = dict(cand_fb)
                new_cand_fb["ir"] = styled_ir
                new_cand_fb["ir_hash"] = canonical_sha256(styled_ir)
                new_ratio = _contour_net_area_ratio(new_ctrs, float(upm))
                new_ctrs, new_ratio, _nw_fb = _normalize_ink_weight(
                    new_cand_fb, new_ctrs, fg_ch, new_ratio
                )
                if _nw_fb:
                    build_warnings.append(_nw_fb)
                new_ctrs, _fg_fb = _guard_fence_artifacts(
                    new_ctrs, styled_ir, fg_ch, _compile_direct, _finalize_contours
                )
                if _fg_fb:
                    build_warnings.append(_fg_fb)
                new_ttg_fb = _contours_to_ttglyph(new_ctrs, ascender=ascender)
                gname_fb = str(cand_fb.get("gname") or cmap.get(cand_fb["cp"]) or "")
                if not gname_fb:
                    raise OutlineValidationError(f"missing glyph name for fallback {fg_ch}")
                new_sig_fb = _contours_signature(new_ctrs)
                _dup_fb = seen_outline_sigs.get(new_sig_fb)
                if _dup_fb is not None and _dup_fb != fg_ch:
                    # Style transfer can collapse two distinct fallback inputs onto the
                    # same fitted outline (e.g. yanshi returning one shared glyph for
                    # clerical 菇/菰).  This loop runs after the duplicate gate, so reject
                    # the collision here and keep the distinct raw fallback contour.
                    fallback_style_transfer_stats["style_transfer_duplicate_rejected"] += 1
                    build_warnings.append(
                        f"fallback_style_transfer_duplicate_rejected:{fg_ch}:{_dup_fb}"
                    )
                    continue
                old_ctrs_fb = compiled_contours.get(fg_ch) or []
                if old_ctrs_fb:
                    old_sig_fb = _contours_signature(old_ctrs_fb)
                    if seen_outline_sigs.get(old_sig_fb) == fg_ch:
                        seen_outline_sigs.pop(old_sig_fb, None)
                seen_outline_sigs[new_sig_fb] = fg_ch
                glyf_table[gname_fb] = new_ttg_fb
                compiled_contours[fg_ch] = new_ctrs
                cand_fb["ir"] = styled_ir
                cand_fb["ir_hash"] = new_cand_fb["ir_hash"]
                chosen_by_cp_hash[cand_fb["cp"]] = new_cand_fb["ir_hash"]
                hmtx[gname_fb] = (upm, int(getattr(new_ttg_fb, "xMin", 0) or 0))
                vmtx[gname_fb] = (
                    upm,
                    int(ascender - int(getattr(new_ttg_fb, "yMax", ascender) or ascender)),
                )
                fg["style_transfer_tier"] = tier_fb
                fg["style_transfer_applied"] = True
                if fg_src in ("canonical_medians", "external_font_canonical"):
                    fallback_style_transfer_stats["tier4_canonical_styled"] += 1
                else:
                    fallback_style_transfer_stats["tier3_l1_skeleton_styled"] += 1
            except Exception as exc:  # noqa: BLE001
                fallback_style_transfer_stats["style_transfer_failed"] += 1
                build_warnings.append(f"fallback_style_transfer_failed:{fg_ch}:{exc}")

    duplicate_glyphs: list[dict[str, Any]] = []
    _prof_mark("fallback_style_transfer")
    for cp in sorted(duplicate_groups):
        group = duplicate_groups[cp]
        if len(group) <= 1:
            continue
        chosen_gid = chosen_by_cp.get(cp)
        candidate_gids = [str(e["gid"]) for e in group]
        rec = {
            "char": chr(cp),
            "selected_glyph_id": chosen_gid,
            "candidate_glyph_ids": candidate_gids,
            "skipped_glyph_ids": [g for g in candidate_gids if g != chosen_gid],
            "policy": "accepted>topology_count>topology>style_consistency>soft_iou>confidence>(-loss), tie-break glyph_id",
        }
        duplicate_glyphs.append(rec)
        if chosen_gid is not None:
            build_warnings.append(
                f"duplicate char '{chr(cp)}': selected {chosen_gid}; skipped "
                f"{len(candidate_gids) - 1} weaker variant(s)"
            )

    if skipped_by_charset:
        build_warnings.append(
            f"skipped_by_charset: {skipped_by_charset} accepted glyph(s) were outside charset '{charset}' "
            f"(sample={''.join(skipped_by_charset_chars[:24])})"
        )
    if not seen_codepoints:
        build_warnings.append(
            "no_compiled_glyphs: every input glyph was skipped by charset/filter or failed "
            "validation; the generated TTF contains no usable CJK glyphs"
        )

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
                if not alt_contours:
                    continue
                try:
                    alt_glyph = _contours_to_ttglyph(alt_contours, ascender=ascender)
                except Exception:  # noqa: BLE001
                    continue
                if getattr(alt_glyph, "numberOfContours", 0) <= 0:
                    continue
                glyph_order.append(dst_gname)
                glyf_table[dst_gname] = alt_glyph
                lsb = int(getattr(alt_glyph, "xMin", 0) or 0)
                tsb = int(ascender - int(getattr(alt_glyph, "yMax", ascender) or ascender))
                hmtx[dst_gname] = (upm, lsb)
                vmtx[dst_gname] = (upm, tsb)
                cp_to_gname[dst_cp] = dst_gname
                cmap[dst_cp] = dst_gname
        if dst_gname in glyf_table:
            vert_map[src_gname] = dst_gname
    # Also keep the feature table present for pure-ideograph fonts (identity fallback).
    if not vert_map and len(glyph_order) > 2:
        vert_map[glyph_order[2]] = glyph_order[2]

    base_outline_sigs: dict[str, str] = {
        gname: _contours_signature([
            [(float(p[0]), float(p[1])) for p in ring] for ring in compiled_contours[ch_name]
        ])
        for cp_name, gname in cmap.items()
        for ch_name in [chr(cp_name)]
        if ch_name in compiled_contours and gname in glyph_order
    }
    # An alternate glyph must not duplicate *any* primary or previously accepted
    # alternate outline.  Comparing only against its own base let a variant such as
    # 仿.alt1 silently collide with another character's primary outline (彷).
    seen_glyph_outline_sigs: set[str] = set(base_outline_sigs.values()) | set(seen_outline_sigs)
    fb = FontBuilder(upm, isTTF=True)
    calt_pairs: list[tuple[str, str]] = []
    if alt_glyph_irs:
        _all_primary_ir_hashes = set(chosen_by_cp_hash.values())
        alt_tasks = []
        for alt_ch, alt_ir in alt_glyph_irs.items():
            if not alt_ch or len(alt_ch) != 1:
                continue
            cp_alt = ord(alt_ch)
            base_gname = cmap.get(cp_alt)
            if not base_gname:
                continue
            # An alt variant identical to the primary IR is pure redundancy; identical to
            # another character's primary IR is a cross-character outline collision.
            _alt_ir_hash = canonical_sha256(alt_ir)
            if chosen_by_cp_hash.get(cp_alt) and _alt_ir_hash == chosen_by_cp_hash.get(cp_alt):
                continue
            if _alt_ir_hash in _all_primary_ir_hashes:
                build_warnings.append(f"alt_global_outline_collision:{alt_ch}")
                continue
            alt_tasks.append((
                alt_ch, base_gname, alt_ir,
                _PREFERRED_AREA_MIN, _PREFERRED_AREA_MAX, upm, homogenize, ascender, float(corner_dwell_gain),
                chisel_cfg, decarve_cfg,
            ))
        alt_compiled: list[tuple[str, str, list[list[tuple[float, float]]]] | None] = []
        alt_workers = resolve_workers(item_count=len(alt_tasks))
        if alt_workers > 1 and len(alt_tasks) >= 8:
            try:
                mp_ctx = multiprocessing.get_context("spawn")
                with ProcessPoolExecutor(max_workers=min(alt_workers, len(alt_tasks)), mp_context=mp_ctx) as pool:
                    alt_compiled = list(pool.map(_compile_alt_glyph_worker, alt_tasks, chunksize=8))
            except (BrokenProcessPool, OSError, RuntimeError, pickle.PicklingError, TypeError, AttributeError, PermissionError):
                alt_compiled = [_compile_alt_glyph_worker(t) for t in alt_tasks]
        else:
            alt_compiled = [_compile_alt_glyph_worker(t) for t in alt_tasks]

        for item in alt_compiled:
            if item is None:
                continue
            _alt_ch, base_gname, alt_contours = item
            try:
                alt_sig = _contours_signature(alt_contours)
                if alt_sig == base_outline_sigs.get(base_gname):
                    continue
                if alt_sig in seen_glyph_outline_sigs:
                    build_warnings.append(f"alt_global_outline_collision:{_alt_ch}")
                    continue
                alt_tt = _contours_to_ttglyph(alt_contours, ascender=ascender)
                if getattr(alt_tt, "numberOfContours", 0) > 0:
                    alt_gname = f"{base_gname}.alt1"
                    if alt_gname not in glyf_table:
                        glyph_order.append(alt_gname)
                        glyf_table[alt_gname] = alt_tt
                        base_adv_h = hmtx.get(base_gname, (upm, 0))[0]
                        base_adv_v = vmtx.get(base_gname, (upm, 0))[0]
                        alt_lsb = int(getattr(alt_tt, "xMin", 0) or 0)
                        alt_tsb = int(ascender - int(getattr(alt_tt, "yMax", ascender) or ascender))
                        hmtx[alt_gname] = (base_adv_h, alt_lsb)
                        vmtx[alt_gname] = (base_adv_v, alt_tsb)
                        calt_pairs.append((base_gname, alt_gname))
                        seen_glyph_outline_sigs.add(alt_sig)
            except Exception:
                continue
    # Final contour-level fence guard across every compile path (primary, fallback,
    # deferred and duplicate-nudge).  Guarantees no emitted CJK glyph keeps >=3 thin
    # tall slivers, regardless of which candidate supplied its outline.
    final_fence_fixed = 0
    for cp_f, gname_f in list(cmap.items()):
        if not (0x3400 <= cp_f <= 0x9FFF):
            continue
        ch_f = chr(cp_f)
        ctrs_f = compiled_contours.get(ch_f)
        if not ctrs_f:
            continue
        n_f = _thin_bar_contour_count(ctrs_f)
        if n_f < _FENCE_MIN_THIN:
            continue
        c2_f = _filter_thin_bar_contours(ctrs_f)
        n2_f = _thin_bar_contour_count(c2_f)
        if n2_f >= n_f:
            continue
        try:
            ttg_f = _contours_to_ttglyph(c2_f, ascender=ascender)
        except Exception:  # noqa: BLE001
            continue
        glyf_table[gname_f] = ttg_f
        compiled_contours[ch_f] = c2_f
        build_warnings.append(f"final_fence_guard:{ch_f}:{n_f}->{n2_f}")
        final_fence_fixed += 1

    _mp_basic = (style_program.get("multistage_priors") or {}) if isinstance(style_program, dict) else {}
    _arch_basic = str(_mp_basic.get("brush_archetype") or "").strip().lower()
    _slender_inset_em = 0.0
    if _eff_script not in ("clerical", "seal"):
        if _arch_basic == "shoujin" or (_ms_ink_target is not None and _ms_ink_target <= 0.095):
            _slender_inset_em = 14.0
        elif _arch_basic == "xiaokai" or (_ms_ink_target is not None and _ms_ink_target <= 0.135):
            _slender_inset_em = 9.0
    _basic_contours: dict[int, list[list[tuple[float, float]]]] = {}
    basic_glyphs_added = (
        _inject_basic_glyphs(
            glyph_order, glyf_table, hmtx, vmtx, cmap,
            ascender=ascender, upm=int(upm),
            slender_inset_em=_slender_inset_em,
            out_contours=_basic_contours,
        )
        if inject_basic_glyphs
        else 0
    )
    # Synthesize vertical presentation forms for injected basic punctuation so
    # GSUB `vert`/`vrt2` actually rotates brackets/dashes/ellipsis and shifts
    # commas/stops to upper-right in vertical Chinese typesetting.
    _real_vert_added = False
    for src_cp, dst_cp in _VERTICAL_FORM_PAIRS:
        src_gname = cmap.get(src_cp)
        if not src_gname or src_gname in vert_map:
            continue
        src_ctrs = _basic_contours.get(src_cp)
        if not src_ctrs:
            continue
        dst_gname = cmap.get(dst_cp)
        if not dst_gname:
            dst_gname = f"uni{dst_cp:04X}"
            if dst_gname not in glyf_table:
                alt_contours = _rotate_contours_for_vertical(src_ctrs, int(upm), src_cp=src_cp)
                if not alt_contours:
                    continue
                try:
                    alt_glyph = _contours_to_ttglyph(alt_contours, ascender=ascender)
                except Exception:  # noqa: BLE001
                    continue
                if getattr(alt_glyph, "numberOfContours", 0) <= 0:
                    continue
                glyph_order.append(dst_gname)
                glyf_table[dst_gname] = alt_glyph
                lsb = int(getattr(alt_glyph, "xMin", 0) or 0)
                tsb = int(ascender - int(getattr(alt_glyph, "yMax", ascender) or ascender))
                hmtx[dst_gname] = (int(upm), lsb)
                vmtx[dst_gname] = (int(upm), tsb)
                cmap[dst_cp] = dst_gname
        if dst_gname in glyf_table and dst_gname != src_gname:
            vert_map[src_gname] = dst_gname
            _real_vert_added = True
    # Also wire unencoded vertical quote glyphs (U+2018/2019/201C/201D -> *.vert)
    for q_cp in (0x2018, 0x2019, 0x201C, 0x201D, 0xFF5E, 0xFF0D):
        src_gname = cmap.get(q_cp)
        src_ctrs = _basic_contours.get(q_cp)
        if not src_gname or not src_ctrs or src_gname in vert_map:
            continue
        dst_gname = f"{src_gname}.vert"
        if dst_gname not in glyf_table:
            alt_contours = _rotate_contours_for_vertical(src_ctrs, int(upm), src_cp=q_cp)
            if not alt_contours:
                continue
            try:
                alt_glyph = _contours_to_ttglyph(alt_contours, ascender=ascender)
            except Exception:  # noqa: BLE001
                continue
            if getattr(alt_glyph, "numberOfContours", 0) <= 0:
                continue
            glyph_order.append(dst_gname)
            glyf_table[dst_gname] = alt_glyph
            lsb = int(getattr(alt_glyph, "xMin", 0) or 0)
            tsb = int(ascender - int(getattr(alt_glyph, "yMax", ascender) or ascender))
            hmtx[dst_gname] = (int(upm), lsb)
            vmtx[dst_gname] = (int(upm), tsb)
        if dst_gname in glyf_table:
            vert_map[src_gname] = dst_gname
            _real_vert_added = True
    if _real_vert_added:
        # Remove any placeholder identity rule now that real vertical mappings exist
        for _k in [k for k, v in vert_map.items() if k == v]:
            del vert_map[_k]
    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)
    fb.setupGlyf(glyf_table)
    fb.setupHorizontalMetrics(hmtx)
    fb.setupHorizontalHeader(ascent=ascender, descent=descender, lineGap=line_gap)
    fb.setupVerticalMetrics(vmtx)
    fb.setupVerticalHeader(ascent=upm // 2, descent=-(upm // 2), lineGap=0)
    _MASTER_DISPLAY_NAMES = {
        "xuanhe_shoujin": ("Xuanhe Shoujin", "玄和瘦金体", "XuanheShoujin"),
        "dongpo_running": ("Dongpo Running", "东坡行书", "DongpoRunning"),
        "jiuchenggong_oukai": ("Jiuchenggong Oukai", "九成宫欧楷", "JiuchenggongOukai"),
        "lingfei_xiaokai": ("Lingfei Xiaokai", "灵飞经小楷", "LingfeiXiaokai"),
        "fushan_cursive": ("Fushan Cursive", "傅山草书", "FushanCursive"),
    }
    _GENERIC_SCRIPT_DISPLAY_NAMES = {
        "kai": ("Mogu Kai", "墨骨楷书", "MoguKai"),
        "running": ("Mogu Xing", "墨骨行书", "MoguXing"),
        "cursive": ("Mogu Cao", "墨骨草书", "MoguCao"),
        "clerical": ("Mogu Li", "墨骨隶书", "MoguLi"),
        "seal": ("Mogu Zhuan", "墨骨篆书", "MoguZhuan"),
    }
    _mid_key = str(master_id or "").strip().lower()
    _generic_script_match = re.fullmatch(r"(?:m_[0-9a-f]+_)?(kai|running|cursive|clerical|seal)", _mid_key)
    if _mid_key in _MASTER_DISPLAY_NAMES:
        _en_fam, _zh_fam, _ps_base = _MASTER_DISPLAY_NAMES[_mid_key]
    elif _generic_script_match:
        _en_fam, _zh_fam, _ps_base = _GENERIC_SCRIPT_DISPLAY_NAMES[_generic_script_match.group(1)]
    else:
        _en_fam = "Mogu " + " ".join(w.capitalize() for w in re.split(r"[^A-Za-z0-9]+", str(master_id or "Calligraphy")) if w)
        _zh_fam = None
        _ps_base = re.sub(r"[^A-Za-z0-9]+", "", _en_fam) or "MoguCalligraphy"
    _ps_name = f"{_ps_base}-{weight}"[:63]
    fb.setupNameTable(
        {
            "familyName": _en_fam,
            "styleName": weight,
            "uniqueFontIdentifier": f"{_ps_name}-{bid}",
            "fullName": f"{_en_fam} {weight}",
            "version": f"Version {MOGU_VERSION}",
            "psName": _ps_name,
            "licenseDescription": "MITNC-1.0",
        }
    )
    _nt = fb.font["name"]
    _nt.setName(_en_fam, 16, 3, 1, 0x0409)
    _nt.setName(weight, 17, 3, 1, 0x0409)
    if _zh_fam:
        _nt.setName(_zh_fam, 1, 3, 1, 0x0804)
        _nt.setName(weight, 2, 3, 1, 0x0804)
        _nt.setName(f"{_zh_fam} {weight}", 4, 3, 1, 0x0804)
        _nt.setName(_zh_fam, 16, 3, 1, 0x0804)
        _nt.setName(weight, 17, 3, 1, 0x0804)
    _WEIGHT_CLASS_MAP = {
        "thin": 100,
        "extralight": 200,
        "ultralight": 200,
        "light": 300,
        "regular": 400,
        "normal": 400,
        "medium": 500,
        "semibold": 600,
        "demibold": 600,
        "bold": 700,
        "extrabold": 800,
        "ultrabold": 800,
        "black": 900,
        "heavy": 900,
    }
    win_ascent = max(
        [ascender] + [int(getattr(g, "yMax", ascender) or ascender) for g in glyf_table.values() if getattr(g, "numberOfContours", 0) > 0]
    )
    win_descent = max(
        [abs(descender)] + [abs(min(0, int(getattr(g, "yMin", descender) or descender))) for g in glyf_table.values() if getattr(g, "numberOfContours", 0) > 0]
    )
    _h_glyph = glyf_table.get(cmap.get(ord("H"), ""))
    _x_glyph = glyf_table.get(cmap.get(ord("x"), ""))
    _cap_height = int(getattr(_h_glyph, "yMax", 0) or 0) if getattr(_h_glyph, "numberOfContours", 0) > 0 else int(round(ascender * 0.82))
    _x_height = int(getattr(_x_glyph, "yMax", 0) or 0) if getattr(_x_glyph, "numberOfContours", 0) > 0 else int(round(ascender * 0.60))
    _is_slender = "shoujin" in str(master_id).lower()
    _rule_thick = 40 if _is_slender else 50
    fb.setupOS2(
        version=4,
        sTypoAscender=ascender,
        sTypoDescender=descender,
        sTypoLineGap=line_gap,
        usWinAscent=win_ascent,
        usWinDescent=win_descent,
        usWeightClass=_WEIGHT_CLASS_MAP.get(weight.strip().lower().replace(" ", "").replace("-", ""), 400),
        usWidthClass=5,
        fsType=0,  # Installable embedding (open-source MITNC-1.0 compliance)
        yStrikeoutPosition=320,
        yStrikeoutSize=_rule_thick,
        achVendID="MOGU",
        fsSelection=(1 << 6) | (1 << 7),  # REGULAR | USE_TYPO_METRICS (cross-platform line height parity)
        sCapHeight=_cap_height,
        sxHeight=_x_height,
        ulCodePageRange1=(1 << 0) | (1 << 18),  # Latin-1 (1252) + Simplified Chinese GB2312 (936)
    )
    try:
        _pan = fb.font["OS/2"].panose
        _pan.bFamilyType = 2
        _pan.bWeight = 4 if _is_slender else 5
        fb.font["OS/2"].recalcUnicodeRanges(fb.font)
        fb.font["head"].flags |= 1 << 3  # Force ppem to integer values for crisp CJK rendering
        fb.font["head"].lowestRecPPEM = 8
    except Exception:  # noqa: BLE001
        pass
    fb.setupPost(underlinePosition=-100, underlineThickness=_rule_thick)
    try:
        from fontTools.ttLib import newTable
        from fontTools.ttLib.tables import otTables

        gasp_tbl = newTable("gasp")
        gasp_tbl.version = 1
        gasp_tbl.gaspRange = {65535: 0x000F}
        fb.font["gasp"] = gasp_tbl

    except Exception:  # noqa: BLE001 - optional hinting/OpenType metadata
        pass
    vertical_gsub_features = _build_vertical_gsub_features(fb, vert_map, calt_pairs)
    try:
        from fontTools.ttLib import newTable
        from fontTools.ttLib.tables import otTables

        gdef_tbl = newTable("GDEF")
        gdef_tbl.table = otTables.GDEF()
        gdef_tbl.table.Version = 0x00010000
        gdef_tbl.table.GlyphClassDef = otTables.GlyphClassDef()
        gdef_tbl.table.GlyphClassDef.classDefs = {
            gn: 1 for gn in fb.font.getGlyphOrder() if gn != ".notdef"
        }
        gdef_tbl.table.AttachList = None
        gdef_tbl.table.LigCaretList = None
        gdef_tbl.table.MarkAttachClassDef = None
        fb.font["GDEF"] = gdef_tbl
    except Exception:  # noqa: BLE001
        pass

    ttf_path = out_dir / f"{master_id}_{weight}.ttf"
    fb.save(str(ttf_path))
    ttf_sha = _sha256_file(ttf_path)

    # Web delivery artifact: WOFF2 shares the exact same glyf outlines/name table.
    woff2_path = out_dir / f"{master_id}_{weight}.woff2"
    woff2_sha: str | None = None
    woff_path = out_dir / f"{master_id}_{weight}.woff"
    woff_sha: str | None = None
    web_font = fb.font
    if _convert_ttf_to_woff2_native(ttf_path, woff2_path):
        woff2_sha = _sha256_file(woff2_path)
    else:
        try:
            web_font.flavor = "woff2"
            web_font.save(str(woff2_path))
            woff2_sha = _sha256_file(woff2_path)
        except Exception:  # noqa: BLE001 - brotli may be absent; fall back to zlib WOFF
            woff2_path.unlink(missing_ok=True)
            woff2_path = None
            try:
                web_font.flavor = "woff"
                web_font.save(str(woff_path))
                woff_sha = _sha256_file(woff_path)
            except Exception:  # noqa: BLE001 - optional web export must not break TTF builds
                woff_path.unlink(missing_ok=True)
                woff_path = None
        finally:
            web_font.flavor = None

    coverage = analyze_ttf_coverage(ttf_path, font=web_font)
    web_font.close()

    # Stage 2B/3 page-layout priors (char gap, column pitch, glyph size) for downstream layout.
    layout_hints: dict[str, float] = {}
    layout_source: dict[str, Any] | None = None
    try:
        from mogu.compose.morphology_prior import build_morphology_prior

        first_script = script
        if not first_script and glyph_irs:
            first_script = glyph_irs[0].get("script") or glyph_irs[0].get("script_category")
        prior = build_morphology_prior(
            cfg, script=first_script or "kai", char="", master_id=master_id
        )
        if prior:
            layout_hints = dict(prior.get("layout_hints") or {})
            layout_source = dict(prior.get("sources") or {})
    except Exception:
        layout_hints = {}
        layout_source = None

    manifest = {
        "schema_version": "font-manifest/1.0",
        "build_id": bid,
        "master_id": master_id,
        "weight": weight,
        "charset": charset or "all",
        "skipped_by_charset": skipped_by_charset,
        "skipped_by_charset_chars": skipped_by_charset_chars,
        "style_consistency_selection": {
            "enabled": style_centroid is not None,
            "centroid": list(style_centroid) if style_centroid is not None else None,
            "dimensions": ["aspect", "vertical_slant", "brush_width", "ink_density", "curvature"],
            "policy": "quality gates first; among equal-rank variants choose minimum distance to master median style",
            "consensus_reselected": consensus_swapped,
        },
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
        "corner_dwell_gain": float(corner_dwell_gain or 0.0),
        "chisel_profile": chisel_cfg,
        "decarve_profile": decarve_cfg,
        "outline_cache_hits": cache_hits,
        "final_outline_cache_hits": final_cache_hits,
        "failed_glyphs": failed_glyphs,
        "fallback_glyphs": fallback_glyphs,
        "fallback_style_transfer_stats": fallback_style_transfer_stats,
        "brush_prior_injection": brush_prior_manifest,
        "synthetic_geometry_prior": synthetic_geometry_manifest,
        "style_program": style_program_manifest,
        "duplicate_glyphs": duplicate_glyphs,
        "warnings": build_warnings,
        "candidate_guard_stats": candidate_guard_stats,
        "basic_glyphs_added": basic_glyphs_added,
        "final_fence_guard_fixed": final_fence_fixed,
        "source_ir_list_sha256": canonical_sha256(sorted(source_ir_hashes)),
        "capabilities": {
            "vertical_metrics_vmtx": True,
            "vertical_gsub_supported": bool(vertical_gsub_features),
            "vertical_gsub_features": vertical_gsub_features,
            "vertical_gsub_substitutions": len(vert_map),
            "repeat_calt_supported": bool(calt_pairs),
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
        "morphology_layout_hints": layout_hints,
        "morphology_layout_source": layout_source,
        "qa_verdict_id": None,
        "qa_status": "pending_qa",
        "mogu_version": MOGU_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = out_dir / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    gc_outline_cache(cache_dir)
    _prof_mark("assembly_save")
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
        warnings=build_warnings,
        duplicate_glyphs=duplicate_glyphs,
        fallback_glyphs=fallback_glyphs,
    )


def extract_polygons(geom: Any, min_area: float = 0.0) -> list[Any]:
    """Recursively extract all valid Polygon objects from Polygon/MultiPolygon/GeometryCollection."""
    if geom is None or geom.is_empty:
        return []
    gt = getattr(geom, "geom_type", "")
    if gt == "Polygon":
        return [geom] if geom.area > min_area else []
    if gt in ("MultiPolygon", "GeometryCollection") or hasattr(geom, "geoms"):
        out: list[Any] = []
        for sub in geom.geoms:
            out.extend(extract_polygons(sub, min_area=min_area))
        return out
    return []


def heal_stroke_pinholes(
    geom: Any,
    min_hole_area: float = 380.0,
    min_hole_sw: float = 13.5,
) -> Any:
    """Fill tiny stone-grain pinholes and dry-brush slits inside strokes while keeping real counters."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    polys = extract_polygons(geom, min_area=15.0)
    cleaned = []
    for p in polys:
        kept_holes = []
        for interior in p.interiors:
            hp = Polygon(interior)
            h_area = hp.area
            h_sw = 2.0 * h_area / max(hp.length, 1.0)
            if h_area >= min_hole_area and h_sw >= min_hole_sw:
                kept_holes.append(list(interior.coords))
        cleaned.append(Polygon(p.exterior.coords, kept_holes))
    return unary_union(cleaned) if cleaned else geom


def slim_geometry_zero_dead_zone(
    geom: Any,
    target_sw: float,
    join_style: int = 2,
    max_passes: int = 6,
    min_hole_area: float = 380.0,
    min_hole_sw: float = 13.5,
) -> Any:
    """Per-component thickness-selective slimming with zero dead zone.

    Protects strokes narrower than ~1.04*target_sw via morphological opening while
    iteratively slimming thicker regions by at most 0.24*target_sw per pass so
    medium strokes never break or disappear.
    """
    from shapely.ops import unary_union
    from shapely.validation import make_valid

    healed = heal_stroke_pinholes(geom, min_hole_area=min_hole_area, min_hole_sw=min_hole_sw)
    orig_polys = extract_polygons(healed, min_area=15.0)
    if not orig_polys:
        return healed

    r_keep = max(12.0, 0.52 * target_sw)
    max_step = max(4.0, 0.24 * target_sw)
    out_polys = []
    for p in orig_polys:
        cur = p
        for _ in range(max_passes):
            sw_c = 2.0 * cur.area / max(cur.length, 1.0)
            if sw_c <= target_sw * 1.04:
                break
            opened = cur.buffer(-r_keep, join_style=1, quad_segs=4).buffer(r_keep, join_style=1, quad_segs=4)
            if opened.is_empty:
                break
            raw_thin = cur.difference(opened)
            t_list = extract_polygons(raw_thin, min_area=45.0)
            thin_guard = unary_union(t_list) if t_list else None
            trim = min(max_step, 0.45 * (sw_c - target_sw))
            if trim < 1.2:
                break
            try:
                eroded = cur.buffer(-trim, join_style=join_style, mitre_limit=3.0, quad_segs=6)
                if eroded.is_empty:
                    break
                if thin_guard is not None and not thin_guard.is_empty:
                    cand = unary_union([make_valid(eroded), make_valid(thin_guard)])
                else:
                    cand = make_valid(eroded)
            except Exception:
                break
            c_list = extract_polygons(cand, min_area=20.0)
            if not c_list:
                break
            cur = unary_union(c_list)
        out_polys.append(cur)
    return unary_union(out_polys)
