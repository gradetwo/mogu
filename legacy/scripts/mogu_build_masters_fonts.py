#!/usr/bin/env python3
"""
Mogu Masters OpenType Font Compiler (TTF + WOFF2).
Compiles the 3 OCR-aligned classical master corpora into production OpenType fonts:
  1. Mogu-Chibi-Regular.{ttf,woff2}   (元·赵孟頫《行书赤壁二赋》)
  2. Mogu-Kuaixue-Regular.{ttf,woff2} (晋·王羲之《快雪时晴帖》)
  3. Mogu-Yiying-Regular.{ttf,woff2}  (东汉《乙瑛碑》拓本)

Features:
  - Filters out low_conf noise fragments before cmap generation
  - True quadratic B-spline outlines (glyf), OS/2 v4, exact hmtx lsb == xMin, vhea/vmtx
  - Preserves duplicate historical character instances as .alt1 / .alt2 with real GSUB calt + ss01/ss02 + vert
  - Renders real PIL.ImageFont.truetype visual verification specimen
"""
import json, math, sys
from collections import defaultdict
from pathlib import Path
from fontTools.ttLib import TTFont
from fontTools.feaLib.builder import addOpenTypeFeaturesFromString
from fontTools.pens.ttGlyphPen import TTGlyphPen
from shapely.ops import unary_union
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/working_dir/c_5909c37f92c7c998")
REPO = ROOT / "mogu"
CORPUS = REPO / "corpus"
FONTS_DIR = REPO / "fonts"
OUT = ROOT / "artifacts/file_generation/ttl=63d/output"
V6 = ROOT / "artifacts/file_generation/ttl=63d/intermediate/v6_native"

sys.path.insert(0, str(ROOT / "artifacts/file_generation/ttl=63d/intermediate/shoujin_poc"))
sys.path.insert(0, str(V6))
import build_v12_quadratic_opentype as b12

FONT_SPECS = [
    {
        "corpus": "mogu_running_chibi_zhaomengfu.jsonl",
        "stem": "Mogu-Chibi-Regular",
        "family": "Mogu Chibi",
        "style": "Regular",
        "css_family": "Mogu Chibi",
        "title": "Mogu Chibi (元·赵孟頫《行书赤壁二赋》)",
        "scale_r": 1.06,
        "min_r": 12.0,
        "sample_lines": [
            "赤壁賦 壬戌之秋 七月既望 蘇子與客泛舟遊於赤壁之下",
            "清風徐來 水波不興 舉酒屬客 誦明月之詩 歌窈窕之章",
        ],
    },
    {
        "corpus": "mogu_running_kuaixue_wangxizhi.jsonl",
        "stem": "Mogu-Kuaixue-Regular",
        "family": "Mogu Kuaixue",
        "style": "Regular",
        "css_family": "Mogu Kuaixue",
        "title": "Mogu Kuaixue (晋·王羲之《快雪时晴帖》)",
        "scale_r": 1.08,
        "min_r": 12.0,
        "sample_lines": [
            "羲之頓首 快雪時 安善未果為結 次 王羲之頓首 山陰張",
        ],
    },
    {
        "corpus": "mogu_clerical_yiying_40.jsonl",
        "stem": "Mogu-Yiying-Regular",
        "family": "Mogu Yiying",
        "style": "Regular",
        "css_family": "Mogu Yiying",
        "title": "Mogu Yiying (东汉《乙瑛碑》拓本)",
        "scale_r": 1.05,
        "min_r": 12.0,
        "sample_lines": [
            "司徒臣雄 司空臣戒 稽首言 魯前相瑛",
            "春秋饗禮 財王家 廟有掌 褒侯",
        ],
    },
]


def load_grouped_glyphs(jsonl_path):
    """Load OCR-verified/corrected glyphs grouped by char, sorted descending by OCR confidence."""
    by_char = defaultdict(list)
    total = 0
    skipped = 0
    for line in open(jsonl_path, encoding="utf-8"):
        if not line.strip():
            continue
        total += 1
        g = json.loads(line)
        oa = g.get("ocr_align", {})
        ch = g.get("char", "")
        if oa.get("status") == "low_conf" or len(ch) != 1 or not ("\u4e00" <= ch <= "\u9fff"):
            skipped += 1
            continue
        conf = float(oa.get("confidence", 0.5))
        by_char[ch].append((conf, g))

    primaries = {}
    ranked = {}
    for ch, items in by_char.items():
        items.sort(key=lambda t: t[0], reverse=True)
        primaries[ch] = items[0][1]
        ranked[ch] = [it[1] for it in items]
    return primaries, ranked, total, skipped


def build_alt_ttglyph(g_rec, scale_r, min_r):
    sps = [sp for st in g_rec["strokes"] if (sp := b12.b10.stroke_to_shapely(st, scale_r, min_r)) is not None]
    merged = unary_union(sps) if sps else None
    if merged is not None and not merged.is_empty and merged.area < 105000.0:
        boost = min(1.36, math.sqrt(112000.0 / max(merged.area, 40000.0)))
        sps2 = [
            sp
            for st in g_rec["strokes"]
            if (sp := b12.b10.stroke_to_shapely(st, scale_r * boost, min_r * min(1.28, boost))) is not None
        ]
        if sps2:
            merged = unary_union(sps2)
    pen = TTGlyphPen(None)
    if merged is not None and not merged.is_empty:
        b12.add_shapely_quadratic_to_pen(merged, pen, tol=2.2)
    tg = pen.glyph()
    tg.recalcBounds(None)
    lsb = tg.xMin if tg.numberOfContours > 0 else 0
    tsb = (880 - tg.yMax) if tg.numberOfContours > 0 else 0
    return tg, lsb, tsb


def compile_master_font(spec):
    primaries, ranked, total, skipped = load_grouped_glyphs(CORPUS / spec["corpus"])
    ttf_p = FONTS_DIR / f"{spec['stem']}.ttf"
    woff_p = FONTS_DIR / f"{spec['stem']}.woff2"

    # 1. Base quadratic B-spline OpenType build
    b12.build_v12_font_weight(
        records=list(primaries.values()),
        out_ttf=ttf_p,
        out_woff2=woff_p,
        family_name=spec["family"],
        style_name=spec["style"],
        weight_scale=spec["scale_r"],
        min_r=spec["min_r"],
        us_weight=400,
    )

    # 2. Inject duplicate-character alternates (.alt1, .alt2) + GSUB calt/ss01/ss02 + preserve vert
    tt = TTFont(str(ttf_p))
    cmap = tt.getBestCmap()
    glyf = tt["glyf"]
    hmtx = tt["hmtx"]
    vmtx = tt["vmtx"] if "vmtx" in tt else None
    glyph_order = list(tt.getGlyphOrder())

    alt1_pairs = []
    alt2_pairs = []
    for ch, g_list in sorted(ranked.items()):
        if len(g_list) < 2 or ord(ch) not in cmap:
            continue
        base_gn = cmap[ord(ch)]
        tg1, lsb1, tsb1 = build_alt_ttglyph(g_list[1], spec["scale_r"], spec["min_r"])
        if tg1 is not None and tg1.numberOfContours > 0:
            alt1_gn = f"{base_gn}.alt1"
            glyph_order.append(alt1_gn)
            glyf[alt1_gn] = tg1
            hmtx[alt1_gn] = (1000, lsb1)
            if vmtx is not None:
                vmtx[alt1_gn] = (1000, tsb1)
            alt1_pairs.append((base_gn, alt1_gn))
        if len(g_list) >= 3:
            tg2, lsb2, tsb2 = build_alt_ttglyph(g_list[2], spec["scale_r"], spec["min_r"])
            if tg2 is not None and tg2.numberOfContours > 0:
                alt2_gn = f"{base_gn}.alt2"
                glyph_order.append(alt2_gn)
                glyf[alt2_gn] = tg2
                hmtx[alt2_gn] = (1000, lsb2)
                if vmtx is not None:
                    vmtx[alt2_gn] = (1000, tsb2)
                alt2_pairs.append((base_gn, alt2_gn))

    tt.setGlyphOrder(glyph_order)

    # Rebuild GSUB cleanly (preserving existing vert + adding ss01, ss02, calt)
    fea_lines = ["languagesystem DFLT dflt;", "languagesystem hani dflt;"]
    vert_subs = []
    if "GSUB" in tt and tt["GSUB"].table.LookupList:
        for lkp in tt["GSUB"].table.LookupList.Lookup:
            for st in lkp.SubTable:
                if hasattr(st, "mapping"):
                    for k, v in st.mapping.items():
                        vert_subs.append((k, v))
    if vert_subs:
        fea_lines.append("feature vert {")
        for k, v in vert_subs:
            fea_lines.append(f"  sub {k} by {v};")
        fea_lines.append("} vert;")

    if alt1_pairs:
        fea_lines.append("feature ss01 {")
        for b, a1 in alt1_pairs:
            fea_lines.append(f"  sub {b} by {a1};")
        fea_lines.append("} ss01;")
        alt2_dict = dict(alt2_pairs)
        fea_lines.append("feature calt {")
        for b, a1 in alt1_pairs:
            if b in alt2_dict:
                fea_lines.append(f"  sub {a1} {b}' by {alt2_dict[b]};")
            fea_lines.append(f"  sub {b} {b}' by {a1};")
        fea_lines.append("} calt;")

    if alt2_pairs:
        fea_lines.append("feature ss02 {")
        for b, a2 in alt2_pairs:
            fea_lines.append(f"  sub {b} by {a2};")
        fea_lines.append("} ss02;")

    if "GSUB" in tt:
        del tt["GSUB"]
    addOpenTypeFeaturesFromString(tt, "\n".join(fea_lines))
    tt["maxp"].numGlyphs = len(glyph_order)
    os2 = tt["OS/2"]
    os2.version = 4
    os2.sxHeight = getattr(os2, "sxHeight", 500) or 500
    os2.sCapHeight = getattr(os2, "sCapHeight", 720) or 720
    os2.usDefaultChar = 0
    os2.usBreakChar = 32
    os2.usMaxContext = max(3, getattr(os2, "usMaxContext", 0) or 0)
    tt.save(str(ttf_p))

    tt_w = TTFont(str(ttf_p))
    tt_w.flavor = "woff2"
    tt_w.save(str(woff_p))

    # Self-audit
    chk = TTFont(str(ttf_p))
    feats = sorted(set(fr.FeatureTag for fr in chk["GSUB"].table.FeatureList.FeatureRecord)) if "GSUB" in chk else []
    lsb_bad = 0
    for gn in chk.getGlyphOrder():
        g = chk["glyf"][gn]
        if g.numberOfContours > 0:
            g.recalcBounds(chk["glyf"])
            if chk["hmtx"][gn][1] != g.xMin:
                lsb_bad += 1
    info = {
        "stem": spec["stem"],
        "total_corpus": total,
        "skipped_low_conf": skipped,
        "unique_cjk": len(primaries),
        "total_glyphs": len(chk.getGlyphOrder()),
        "alt1": len(alt1_pairs),
        "alt2": len(alt2_pairs),
        "gsub": feats,
        "os2_ver": chk["OS/2"].version,
        "lsb_bad": lsb_bad,
        "ttf_kb": round(ttf_p.stat().st_size / 1024.0, 1),
        "woff2_kb": round(woff_p.stat().st_size / 1024.0, 1),
        "chars": "".join(primaries.keys()),
    }
    print(f"[FONT] {spec['stem']:22s} unique={info['unique_cjk']:2d} glyphs={info['total_glyphs']:3d} alt1={info['alt1']:2d} alt2={info['alt2']} GSUB={info['gsub']} lsb_bad={lsb_bad} TTF={info['ttf_kb']}KB WOFF2={info['woff2_kb']}KB")
    return info


def update_mogu_css():
    css_p = FONTS_DIR / "mogu.css"
    css = css_p.read_text(encoding="utf-8")
    css = css.replace("10 OpenType WOFF2 Fonts", "13 OpenType WOFF2 Fonts")
    additions = []
    for sp in FONT_SPECS:
        block = (
            f'@font-face {{\n'
            f'  font-family: "{sp["css_family"]}";\n'
            f'  src: url("./{sp["stem"]}.woff2") format("woff2");\n'
            f'  font-weight: 400;\n'
            f'  font-style: normal;\n'
            f'  font-display: swap;\n'
            f'}}\n'
        )
        if f'{sp["stem"]}.woff2' not in css:
            additions.append(block)
    if additions:
        anchor = ".mogu-calt {"
        if anchor in css:
            css = css.replace(anchor, "\n".join(additions) + "\n" + anchor)
        else:
            css = css.rstrip() + "\n\n" + "\n".join(additions)
        css_p.write_text(css, encoding="utf-8")
        print(f"Updated {css_p.name} with {len(additions)} new @font-face rules.")


def render_real_ttf_specimen(infos):
    """Render real compiled TTF specimen using PIL.ImageFont.truetype (zero simulation)."""
    W, H = 1400, 960
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    f_ui = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 16)
    f_hdr = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 20)
    f_sub = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 13)

    dr.rectangle([0, 0, W, 54], fill=(26, 24, 22))
    dr.text((24, 15), "Mogu (墨骨) — 3 Newly Compiled Master OpenType TTF Specimen (Real PIL.ImageFont.truetype Rendering)", fill=(242, 232, 212), font=f_hdr)

    y = 72
    for sp, info in zip(FONT_SPECS, infos):
        ttf_p = FONTS_DIR / f"{sp['stem']}.ttf"
        f_ttf = ImageFont.truetype(str(ttf_p), 54)
        f_ttf_sm = ImageFont.truetype(str(ttf_p), 40)

        meta = f"{sp['title']}  |  {info['unique_cjk']} CJK + {info['alt1']} alt1 / {info['alt2']} alt2  |  GSUB: {','.join(info['gsub'])}  |  WOFF2: {info['woff2_kb']} KB"
        dr.text((24, y), meta, fill=(145, 48, 28), font=f_ui)
        y += 28

        # Render full available unique CJK charset from the real TTF in wrapped rows
        chars = info["chars"]
        per_row = 22
        for start in range(0, min(len(chars), 66), per_row):
            chunk = chars[start:start + per_row]
            dr.text((24, y), chunk, fill=(18, 16, 15), font=f_ttf)
            y += 66

        # Render a real classical phrase using only chars present in the font's cmap
        tt = TTFont(str(ttf_p))
        cmap = tt.getBestCmap()
        phrase = "".join(c for c in sp["sample_lines"][0] if c == " " or ord(c) in cmap)
        dr.text((24, y), f"真迹句例: ", fill=(70, 75, 85), font=f_sub)
        dr.text((100, y - 6), phrase, fill=(32, 46, 72), font=f_ttf_sm)
        y += 62
        dr.line([(24, y), (W - 24, y)], fill=(215, 206, 192))
        y += 16

    out_p = OUT / "mogu_3new_fonts_real_ttf_specimen.jpg"
    im.save(out_p, quality=93)
    print(f"Saved real TTF specimen: {out_p.name} ({im.size})")


def main():
    infos = [compile_master_font(sp) for sp in FONT_SPECS]
    update_mogu_css()
    render_real_ttf_specimen(infos)
    (REPO / "features/masters_fonts_build_report.json").write_text(
        json.dumps(infos, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
