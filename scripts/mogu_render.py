#!/usr/bin/env python3
"""
Mogu Skeleton-to-SVG Renderer.
Renders any character from corpus/*.jsonl into a crisp, standalone variable-width calligraphic SVG.

Usage:
  python3 scripts/mogu_render.py 王 --corpus corpus/mogu_clerical_caoquan_48.jsonl -o wang.svg
  python3 scripts/mogu_render.py 穠 --corpus corpus/mogu_shoujin_nongfang_40.jsonl -o nong.svg --centerline
"""
import argparse
import json
import math
from pathlib import Path


def stroke_to_svg_path(profile):
    """Convert a variable-width stroke profile into a closed left/right ribbon SVG path."""
    n = len(profile)
    if n < 2:
        return ""
    left_pts = []
    right_pts = []
    for i, p in enumerate(profile):
        x, y = float(p["x"]), float(p["y"])
        r_l = float(p.get("r_left", p.get("r", 10.0)))
        r_r = float(p.get("r_right", p.get("r", 10.0)))
        if i == 0:
            dx, dy = float(profile[1]["x"]) - x, float(profile[1]["y"]) - y
        elif i == n - 1:
            dx, dy = x - float(profile[n - 2]["x"]), y - float(profile[n - 2]["y"])
        else:
            dx, dy = float(profile[i + 1]["x"]) - float(profile[i - 1]["x"]), float(profile[i + 1]["y"]) - float(profile[i - 1]["y"])
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            nx, ny = 0.0, -1.0
        else:
            nx, ny = -dy / norm, dx / norm
        left_pts.append((x + nx * r_l, y + ny * r_l))
        right_pts.append((x - nx * r_r, y - ny * r_r))

    poly = left_pts + list(reversed(right_pts))
    cmds = [f"M {poly[0][0]:.1f} {poly[0][1]:.1f}"]
    for x, y in poly[1:]:
        cmds.append(f"L {x:.1f} {y:.1f}")
    cmds.append("Z")
    return " ".join(cmds)


def render_glyph_svg(glyph, show_centerline=False, ink="#141210", bg="#f7f3ea"):
    paths = []
    centerlines = []
    for st in glyph.get("strokes", []):
        pr = st.get("profile", [])
        d = stroke_to_svg_path(pr)
        if d:
            paths.append(f'  <path d="{d}" fill="{ink}" stroke="{ink}" stroke-width="1.5" stroke-linejoin="round"/>')
        if show_centerline and len(pr) >= 2:
            pts_str = " ".join(f'{float(p["x"]):.1f},{float(p["y"]):.1f}' for p in pr)
            centerlines.append(f'  <polyline points="{pts_str}" fill="none" stroke="#c83e2b" stroke-width="2.5" stroke-linecap="round"/>')

    grid = (
        f'  <rect width="1000" height="1000" fill="{bg}"/>\n'
        f'  <rect x="60" y="60" width="880" height="880" fill="none" stroke="#e2d9c8" stroke-width="2"/>\n'
        f'  <line x1="500" y1="60" x2="500" y2="940" stroke="#ebe3d5" stroke-width="1.5" stroke-dasharray="10 8"/>\n'
        f'  <line x1="60" y1="500" x2="940" y2="500" stroke="#ebe3d5" stroke-width="1.5" stroke-dasharray="10 8"/>'
    )
    body = "\n".join(paths + centerlines)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" width="512" height="512">\n'
        f"{grid}\n{body}\n</svg>\n"
    )


def find_glyph(char, corpus_path=None):
    repo = Path(__file__).resolve().parent.parent
    files = [Path(corpus_path)] if corpus_path else sorted((repo / "corpus").glob("*.jsonl"))
    for fp in files:
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                if g.get("char") == char:
                    return g, fp.name
    return None, None


def main():
    ap = argparse.ArgumentParser(description="Render a Mogu skeleton glyph to standalone SVG.")
    ap.add_argument("char", help="Chinese character to render")
    ap.add_argument("--corpus", help="Optional path to specific corpus/*.jsonl")
    ap.add_argument("-o", "--output", required=True, help="Output SVG path")
    ap.add_argument("--centerline", action="store_true", help="Overlay red skeleton centerlines")
    args = ap.parse_args()

    g, src = find_glyph(args.char, args.corpus)
    if g is None:
        raise SystemExit(f"Character '{args.char}' not found.")
    svg = render_glyph_svg(g, show_centerline=args.centerline)
    Path(args.output).write_text(svg, encoding="utf-8")
    print(f"Rendered '{args.char}' from {src} ({len(g['strokes'])} strokes) -> {args.output}")


if __name__ == "__main__":
    main()
