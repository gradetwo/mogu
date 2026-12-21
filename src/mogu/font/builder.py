"""Compile validated GlyphIR contours into a TrueType (TTF) font + immutable manifest.json."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.ttGlyphPen import TTGlyphPen

from mogu import __version__ as MOGU_VERSION
from mogu.config import MoguConfig
from mogu.font.coverage import analyze_ttf_coverage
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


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


def build_ttf_font(
    cfg: MoguConfig,
    *,
    master_id: str,
    glyph_irs: list[dict[str, Any]],
    build_id: str | None = None,
    weight: str = "Regular",
    min_area_ratio: float = 0.01,
    max_area_ratio: float = 0.95,
) -> FontBuildResult:
    """Compile accepted GlyphIR records into a real TTF with vhea/vmtx and manifest.json.

    Strictly forbids fake _make_calt_variant or duplicated multi-weight synthesis.
    """
    upm = cfg.fonts.units_per_em
    ascender = cfg.fonts.ascender
    descender = cfg.fonts.descender
    line_gap = cfg.fonts.line_gap

    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bid = build_id or f"{master_id}_{weight}_{ts}"
    out_dir = cfg.paths.fonts_dir / bid
    out_dir.mkdir(parents=True, exist_ok=True)

    glyph_order = [".notdef", "space"]
    cmap: dict[int, str] = {0x20: "space"}
    glyf_table: dict[str, Any] = {
        ".notdef": _make_notdef_glyph(upm, ascender, descender),
        "space": TTGlyphPen(None).glyph(),
    }
    hmtx: dict[str, tuple[int, int]] = {".notdef": (upm, 100), "space": (upm // 2, 0)}
    vmtx: dict[str, tuple[int, int]] = {".notdef": (upm, ascender), "space": (upm, ascender)}

    failed_glyphs: list[dict[str, str]] = []
    source_ir_hashes: list[str] = []

    seen_codepoints: set[int] = set()
    for ir in glyph_irs:
        ch = str(ir.get("char", ""))
        if len(ch) != 1:
            failed_glyphs.append({"glyph_id": str(ir.get("glyph_id", "?")), "char": ch, "reason": "non_single_char"})
            continue
        cp = ord(ch)
        if cp in seen_codepoints:
            continue
        gname = f"uni{cp:04X}"
        try:
            polys = glyph_ir_to_stroke_polygons(ir)
            contours, _stats = union_and_validate_polygons(
                polys,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
            )
            ttg = _contours_to_ttglyph(contours, ascender=ascender)
        except OutlineValidationError as exc:
            failed_glyphs.append(
                {
                    "glyph_id": str(ir.get("glyph_id", "?")),
                    "char": ch,
                    "status": "font_build_failed",
                    "reason": str(exc),
                }
            )
            continue

        seen_codepoints.add(cp)
        glyph_order.append(gname)
        cmap[cp] = gname
        glyf_table[gname] = ttg
        lsb = int(getattr(ttg, "xMin", 0) or 0)
        tsb = int(ascender - int(getattr(ttg, "yMax", ascender) or ascender))
        hmtx[gname] = (upm, lsb)
        vmtx[gname] = (upm, tsb)
        source_ir_hashes.append(canonical_sha256(ir))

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

    ttf_path = out_dir / f"{master_id}_{weight}.ttf"
    fb.save(str(ttf_path))
    ttf_sha = _sha256_file(ttf_path)
    coverage = analyze_ttf_coverage(ttf_path)

    manifest = {
        "schema_version": "font-manifest/1.0",
        "build_id": bid,
        "master_id": master_id,
        "weight": weight,
        "license": "MITNC-1.0",
        "ttf_path": str(ttf_path),
        "ttf_sha256": ttf_sha,
        "units_per_em": upm,
        "ascender": ascender,
        "descender": descender,
        "compiled_glyph_count": len(seen_codepoints),
        "failed_glyphs": failed_glyphs,
        "source_ir_list_sha256": canonical_sha256(sorted(source_ir_hashes)),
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

    return FontBuildResult(
        build_id=bid,
        ttf_path=ttf_path,
        manifest_path=manifest_path,
        ttf_sha256=ttf_sha,
        compiled_count=len(seen_codepoints),
        failed_glyphs=failed_glyphs,
        coverage=coverage,
    )
