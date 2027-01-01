"""Regression tests for v16 visual audit fixes (simplified/traditional, corruption, punctuation)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from fontTools.pens.recordingPen import RecordingPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

from mogu.config import load_config
from mogu.corpus.bridge import (
    detect_traditional_in_simplified,
    skeleton_row_to_glyph_ir,
)
from mogu.font.builder import (
    _middle_dot_contour,
    _script_flavor_canonical_ir,
    build_ttf_font,
)
from mogu.stats.canonical_medians import (
    canonical_centerlines,
    canonical_skeleton_strokes,
    canonical_simplified_traditional_distances,
    canonical_traditional_variants,
    simplified_traditional_map,
    simplified_traditional_stroke_deltas,
)


def _cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    cfg = load_config(cfg_path)
    cfg.ensure_dirs()
    return cfg


def _shape_ir(ch: str, shape_ch: str, *, source: str = "observed", script: str = "kai") -> dict:
    ir, reason = skeleton_row_to_glyph_ir(
        {
            "char": ch,
            "source": source,
            "strokes": canonical_skeleton_strokes(shape_ch),
            "builder_version": "audit-test",
        },
        script=script,
    )
    assert reason is None and ir is not None, (ch, reason)
    ir["glyph_id"] = f"audit-test/{ch}/{shape_ch}"
    return ir


def _glyph_mask(ttf_path: Path, ch: str, size: int = 96) -> np.ndarray:
    font = TTFont(str(ttf_path))
    cmap = font.getBestCmap() or {}
    gname = cmap[ord(ch)]
    pen = RecordingPen()
    font.getGlyphSet()[gname].draw(pen)
    contours: list[list[list[float]]] = []
    cur: list[list[float]] = []
    for op, pts in pen.value:
        if op == "moveTo":
            if cur:
                contours.append(cur)
            cur = [list(pts[0])]
        elif op in ("lineTo", "qCurveTo", "curveTo"):
            cur.extend(list(p) for p in pts if p is not None)
        elif op in ("closePath", "endPath"):
            if cur:
                contours.append(cur)
                cur = []
    if cur:
        contours.append(cur)
    font.close()
    arr = np.zeros((size, size), dtype=np.uint8)
    for ring in contours:
        if len(ring) < 3:
            continue
        p = np.array([[int(round(x * size / 1000.0)), int(round(size - y * size / 1000.0))] for x, y in ring], dtype=np.int32)
        m = Image.new("L", (size, size), 0)
        ImageDraw.Draw(m).polygon([tuple(q) for q in p.tolist()], fill=1)
        arr ^= np.asarray(m, dtype=np.uint8)
    return arr


def _canonical_mask(ch: str, size: int = 96, width: int = 6) -> np.ndarray:
    lines = canonical_centerlines(ch) or []
    img = Image.new("L", (size, size), 0)
    draw = ImageDraw.Draw(img)
    for _slot, pts in lines:
        xy = [(x * size / 1000.0, y * size / 1000.0) for x, y in pts]
        if len(xy) >= 2:
            draw.line(xy, fill=1, width=width, joint="curve")
    return np.asarray(img, dtype=np.uint8)


def _mask_f1(cand: np.ndarray, ref: np.ndarray, dilate: int = 2) -> float:
    def _dilate(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        for dy in range(-dilate, dilate + 1):
            for dx in range(-dilate, dilate + 1):
                shifted = np.roll(np.roll(a, dy, axis=0), dx, axis=1)
                out |= shifted
        return out

    dc = _dilate(cand) > 0
    dr = _dilate(ref) > 0
    rec = float((cand.astype(bool) & dr).sum()) / max(1, int(cand.sum()))
    prec = float((ref.astype(bool) & dc).sum()) / max(1, int(ref.sum()))
    return 2.0 * rec * prec / max(1e-9, rec + prec)


def test_simplified_traditional_map_and_shape_discrimination() -> None:
    smap = simplified_traditional_map()
    assert len(smap) > 2000
    assert "愛" in smap.get("爱", ())
    deltas = simplified_traditional_stroke_deltas()
    assert deltas["爱"] == (10, 13)
    assert deltas["忆"] == (4, 16)
    assert "憶" in canonical_traditional_variants("忆")

    # Traditional canonical scaffold must be closer to Traditional than Simplified medians.
    trad_strokes = canonical_skeleton_strokes("愛")
    d_simp, d_trad = canonical_simplified_traditional_distances("爱", trad_strokes)
    assert d_simp is not None and d_trad is not None
    assert d_trad + 0.25 <= d_simp
    # Simplified scaffold stays on the Simplified side.
    simp_strokes = canonical_skeleton_strokes("爱")
    d_simp2, d_trad2 = canonical_simplified_traditional_distances("爱", simp_strokes)
    assert d_simp2 == 0.0 and d_trad2 is not None and d_trad2 > d_simp2

    # Bridge guard must consult the expanded OpenCC table, not only the legacy 85-char dict.
    assert detect_traditional_in_simplified("爱", 13) is True
    assert detect_traditional_in_simplified("忆", 16) is True


def test_builder_replaces_traditional_and_corrupt_glyphs_with_canonical(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    irs = [
        _shape_ir("爱", "愛"),
        _shape_ir("国", "國", source="mixed"),
    ]
    bar, reason = skeleton_row_to_glyph_ir(
        {
            "char": "皿",
            "source": "observed",
            "strokes": [{"centerline_mean_em": [[100, 500], [900, 500]], "width_mean_em": 70}],
            "builder_version": "audit-test",
        },
        script="kai",
    )
    assert reason is None and bar is not None
    bar["glyph_id"] = "audit-test/皿/bar"
    irs.append(bar)

    res = build_ttf_font(
        cfg,
        master_id="audit_gate",
        glyph_irs=irs,
        charset="爱国皿",
        script="kai",
        build_id="b_v16_guard",
        fallback_glyph_irs={},  # simulate production L1 skeleton fallback context
    )
    assert res.failed_glyphs == []
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    stats = manifest["candidate_guard_stats"]
    assert stats["trad_downgraded"] >= 2
    assert stats["canonical_fallbacks_added"] >= 3

    # Traditional 爱/国 and collapsed 皿 must all select the canonical fallback.
    fb_by_char = {g["char"]: g for g in manifest["fallback_glyphs"]}
    for ch in ("爱", "国", "皿"):
        assert fb_by_char[ch]["fallback_source"] == "canonical_medians"
        assert "canonical" in fb_by_char[ch]["selected_glyph_id"] or fb_by_char[ch]["selected_glyph_id"].startswith("category_")

    # Collapsed one-bar 皿 must become a full-height canonical 皿.
    font = TTFont(str(res.ttf_path))
    cmap = font.getBestCmap() or {}
    glyf = font["glyf"]
    g = glyf[cmap[ord("皿")]]
    assert (g.yMax - g.yMin) > 250, (g.yMin, g.yMax)
    assert (g.xMax - g.xMin) > 350
    font.close()


def test_canonical_fallback_script_flavor_tapers_widths_without_moving_centerline() -> None:
    ir = _shape_ir("爱", "爱")
    flav = _script_flavor_canonical_ir(ir, "running")
    assert len(flav["strokes"]) == len(ir["strokes"])
    for s0, s1 in zip(ir["strokes"], flav["strokes"]):
        assert s0["centerline_em"] == s1["centerline_em"]
        w0 = s0["widths_em"]
        w1 = s1["widths_em"]
        assert len(w1) == len(w0)
        assert max(w1) <= w0[0] + 1e-6
        if len(w1) >= 3:
            assert w1[0] < w1[len(w1) // 2]  # tapered tip vs. fuller middle
        else:
            assert w1[0] < w0[0]
    # Original IR must not be mutated.
    assert ir["strokes"][0]["widths_em"][0] > flav["strokes"][0]["widths_em"][0]


def test_middle_dot_and_quote_placement_in_injected_basic_glyphs(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path)
    ir = _shape_ir("永", "永")
    res = build_ttf_font(
        cfg,
        master_id="audit_punct",
        glyph_irs=[ir],
        charset="永",
        script="kai",
        build_id="b_v16_punct",
    )
    font = TTFont(str(res.ttf_path))
    cmap = font.getBestCmap() or {}
    glyf = font["glyf"]

    assert 0x00B7 in cmap
    gdot = glyf[cmap[0x00B7]]
    cx = 0.5 * (gdot.xMin + gdot.xMax)
    assert 450 <= cx <= 550 and (gdot.xMax - gdot.xMin) >= 180

    g2018 = glyf[cmap[0x2018]]
    g2019 = glyf[cmap[0x2019]]
    g201c = glyf[cmap[0x201C]]
    g201d = glyf[cmap[0x201D]]
    # GB/T 15834 / CLREQ: opening quotes hug right side, closing quotes hug left side
    assert g2018.xMin > 600 and g2018.xMax > 700
    assert g2019.xMin < 300 and g2019.xMax < 400
    assert g201c.xMin > 550 and g201c.xMax > 850
    assert g201d.xMin < 150 and g201d.xMax < 450
    font.close()

    contour = _middle_dot_contour(1000.0)
    assert len(contour) >= 12
    xs = [p[0] for p in contour]
    ys = [p[1] for p in contour]
    assert abs(0.5 * (min(xs) + max(xs)) - 500.0) < 1.0
    assert abs(0.5 * (min(ys) + max(ys)) - 500.0) < 1.0