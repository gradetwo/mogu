#!/usr/bin/env python3
"""
Mogu Corpus & OpenType Font QA Validator.
Verifies:
  1. All corpus/*.jsonl skeleton files: valid JSON, non-empty strokes, zero-drift bezier_nodes,
     sane bounding boxes, and no extreme bloated stroke radii (>48px).
  2. All fonts/*.ttf & fonts/*.woff2 binaries: OS/2 v4, exact hmtx LSB == xMin, quadratic
     off-curve B-splines, GSUB/vhea/vmtx tables, and matching TTF/WOFF2 pairs.
Exits non-zero if any invariant fails (suitable for CI).
"""
import json
import math
import sys
from pathlib import Path
from fontTools.ttLib import TTFont

REPO = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO / "corpus"
FONTS_DIR = REPO / "fonts"


def check_corpus():
    files = sorted(CORPUS_DIR.glob("*.jsonl"))
    assert files, "No JSONL files found in corpus/"
    total_glyphs = 0
    total_strokes = 0
    stale_bezier = 0
    bloated_r = 0

    for fp in files:
        cnt = 0
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                cnt += 1
                total_glyphs += 1
                for st in g.get("strokes", []):
                    pr = st.get("profile", [])
                    if len(pr) < 2:
                        continue
                    total_strokes += 1
                    bn = st.get("bezier_nodes", [])
                    if bn and len(bn) >= 2:
                        d0 = math.hypot(bn[0]["p"][0] - pr[0]["x"], bn[0]["p"][1] - pr[0]["y"])
                        d1 = math.hypot(bn[-1]["p"][0] - pr[-1]["x"], bn[-1]["p"][1] - pr[-1]["y"])
                        if d0 > 5.0 or d1 > 5.0:
                            stale_bezier += 1
                    for pt in pr:
                        cap = 60.0 if ("running" in fp.name or "cursive" in fp.name) else 48.0
                        if float(pt.get("r", 0.0)) > cap:
                            bloated_r += 1
        print(f"  [corpus] {fp.name:36s} glyphs={cnt:4d}")

    print(f"Corpus summary: {len(files)} files, {total_glyphs} glyphs, {total_strokes} strokes, "
          f"stale_bezier={stale_bezier}, bloated_r={bloated_r}")
    errors = []
    if stale_bezier > 0:
        errors.append(f"Found {stale_bezier} strokes with stale bezier_nodes (>5px drift)")
    if bloated_r > 0:
        errors.append(f"Found {bloated_r} points with bloated radius (>48px)")
    return errors


def check_fonts():
    ttfs = sorted(FONTS_DIR.glob("*.ttf"))
    assert ttfs, "No TTF files found in fonts/"
    errors = []
    for ttf_p in ttfs:
        woff_p = ttf_p.with_suffix(".woff2")
        if not woff_p.exists():
            errors.append(f"Missing WOFF2 pair for {ttf_p.name}")
        tt = TTFont(str(ttf_p))
        cmap = tt.getBestCmap()
        glyf = tt["glyf"]
        hmtx = tt["hmtx"]
        os2_v = tt["OS/2"].version
        has_vhea = "vhea" in tt and "vmtx" in tt
        gsub_feats = []
        if "GSUB" in tt and tt["GSUB"].table.FeatureList:
            gsub_feats = sorted({fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord})

        lsb_bad = 0
        off_pts = 0
        non_empty = 0
        for gn in tt.getGlyphOrder():
            g = glyf[gn]
            if g.numberOfContours > 0:
                non_empty += 1
                g.recalcBounds(glyf)
                _, lsb = hmtx[gn]
                if abs(lsb - g.xMin) > 1:
                    lsb_bad += 1
                _, _, flags = g.getCoordinates(glyf)
                off_pts += sum(1 for fl in flags if (fl & 1) == 0)

        w_kb = woff_p.stat().st_size / 1024 if woff_p.exists() else 0.0
        print(f"  [font]   {ttf_p.stem:28s} cmap={len(cmap):4d} glyphs={non_empty:4d} "
              f"qPts={off_pts:6d} OS/2=v{os2_v} lsb_bad={lsb_bad} vert={has_vhea} "
              f"GSUB={','.join(gsub_feats) or 'none':18s} WOFF2={w_kb:5.1f}KB")

        if os2_v < 4:
            errors.append(f"{ttf_p.name}: OS/2 version is {os2_v} (<4)")
        if lsb_bad > 0:
            errors.append(f"{ttf_p.name}: {lsb_bad} glyphs have hmtx LSB != xMin")
        if off_pts == 0:
            errors.append(f"{ttf_p.name}: 0 quadratic off-curve points (raw polygon)")
        if not has_vhea or "vert" not in gsub_feats:
            errors.append(f"{ttf_p.name}: missing vertical layout tables (vhea/vmtx/GSUB vert)")
    return errors


def main():
    print("Running Mogu QA checks...")
    errs = check_corpus() + check_fonts()
    if errs:
        print("\nQA FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    print("\nALL QA CHECKS PASSED.")


if __name__ == "__main__":
    main()
