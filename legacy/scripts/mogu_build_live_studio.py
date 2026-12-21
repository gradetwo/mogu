#!/usr/bin/env python3
"""
Build the standalone offline Mogu Live Type Studio (`studio/mogu_live_type_studio.html`)
embedding all 13 compiled WOFF2 fonts with live OpenType (`calt`, `ss01`, `ss02`, `vert`)
controls, authentic cmap-verified presets, per-font full glyph drawers, and a 13-font
side-by-side specimen view.
"""
import base64
import json
from pathlib import Path
from fontTools.ttLib import TTFont

ROOT = Path(__file__).resolve().parent.parent
FONTS_DIR = ROOT / "fonts"
OUT_HTML = ROOT / "studio" / "mogu_live_type_studio.html"

FONT_SPECS = [
    {
        "id": "shoujin-regular",
        "file": "Mogu-Shoujin-Regular.woff2",
        "ttf": "Mogu-Shoujin-Regular.ttf",
        "family": "Mogu Shoujin",
        "weight": 400,
        "group": "shoujin",
        "label": "瘦金·标准",
        "sub": "北宋·宋徽宗",
        "desc": "秾芳诗卷与瘦金体标准字重，铁画银钩、兰叶撇捺，含 1,332 常用汉字。",
        "preset": "丹青难下笔，造化独留功。翩翩逐晚风，零露如醉，霞照似融。",
    },
    {
        "id": "shoujin-light",
        "file": "Mogu-Shoujin-Light.woff2",
        "ttf": "Mogu-Shoujin-Light.ttf",
        "family": "Mogu Shoujin",
        "weight": 300,
        "group": "shoujin",
        "label": "瘦金·细体",
        "sub": "Light 300",
        "desc": "轻盈锋锐的细瘦金字重，适合高分辨率标题与雅致留白排版。",
        "preset": "天地玄黄，宇宙洪荒，日月盈昃，辰宿列张。寒来暑往，秋收冬藏。",
    },
    {
        "id": "shoujin-bold",
        "file": "Mogu-Shoujin-Bold.woff2",
        "ttf": "Mogu-Shoujin-Bold.ttf",
        "family": "Mogu Shoujin",
        "weight": 700,
        "group": "shoujin",
        "label": "瘦金·粗体",
        "sub": "Bold 700",
        "desc": "加重墨量而保留鹤膝兰叶骨力，适合大字海报与展陈标题。",
        "preset": "龙师火帝，鸟官人皇。始制文字，乃服衣裳。鳞潜羽翔，推位让国，有虞陶唐。",
    },
    {
        "id": "shoujin-reading",
        "file": "Mogu-Shoujin-Reading.woff2",
        "ttf": "Mogu-Shoujin-Reading.ttf",
        "family": "Mogu Shoujin Reading",
        "weight": 400,
        "group": "shoujin",
        "label": "瘦金·阅读版",
        "sub": "Reading · calt/ss01",
        "desc": "专为正文阅读调优中宫与灰度，内置 calt 上下文和谐变体与 ss01。",
        "preset": "秾芳依翠萼，一庭中。日月盈昃，辰宿列张。寒来暑往，秋收冬藏。",
    },
    {
        "id": "shoujin-display",
        "file": "Mogu-Shoujin-Display.woff2",
        "ttf": "Mogu-Shoujin-Display.ttf",
        "family": "Mogu Shoujin Display",
        "weight": 400,
        "group": "shoujin",
        "label": "瘦金·展示版",
        "sub": "Display · calt/ss01",
        "desc": "高对比展示字形，强化起收笔顿挫与锋芒，支持 calt 与 ss01。",
        "preset": "云腾致雨，露结为霜。金生丽水，玉出昆冈。剑号巨阙，珠称夜光。",
    },
    {
        "id": "jiuchenggong",
        "file": "Mogu-Jiuchenggong-Regular.woff2",
        "ttf": "Mogu-Jiuchenggong-Regular.ttf",
        "family": "Mogu Jiuchenggong",
        "weight": 400,
        "group": "masters",
        "label": "唐楷·九成宫",
        "sub": "初唐·欧阳询",
        "desc": "欧阳询《九成宫醴泉铭》峻拔险绝之唐楷骨架，端庄劲健。",
        "preset": "高閣周建，長廊起。抗殿絕壑為池，跨水架楹，分岩竦闕。千尋碧壁，雲宇相照，金臺映暉。",
    },
    {
        "id": "caoquan",
        "file": "Mogu-Caoquan-Regular.woff2",
        "ttf": "Mogu-Caoquan-Regular.ttf",
        "family": "Mogu Caoquan",
        "weight": 400,
        "group": "masters",
        "label": "汉隶·曹全碑",
        "sub": "东汉·隶书典范",
        "desc": "《曹全碑》秀逸舒展、蚕头燕尾之汉隶风骨，横画波磔分明。",
        "preset": "漢王安定，敦煌布於西州。曹家宗室，子孫安居，扶風右輔，武定郊都。",
    },
    {
        "id": "caoquan-harmony",
        "file": "Mogu-Caoquan-Harmony.woff2",
        "ttf": "Mogu-Caoquan-Harmony.ttf",
        "family": "Mogu Caoquan Harmony",
        "weight": 400,
        "group": "masters",
        "label": "汉隶·曹全和谐版",
        "sub": "Harmony · calt/ss01/ss02",
        "desc": "在曹全碑真迹骨架上加入多字并排节奏和谐与 calt/ss01/ss02 变体。",
        "preset": "漢王安定，曹家宗室。子孫安居，扶風右輔，布於西州郊都，敦煌竟際。",
    },
    {
        "id": "yiying",
        "file": "Mogu-Yiying-Regular.woff2",
        "ttf": "Mogu-Yiying-Regular.ttf",
        "family": "Mogu Yiying",
        "weight": 400,
        "group": "masters",
        "label": "汉隶·乙瑛碑",
        "sub": "东汉·孔庙百石卒史碑",
        "desc": "《乙瑛碑》方正凝练、骨肉匀适的庙堂汉隶，支持 calt 与 ss01。",
        "preset": "司徒臣雄，司空臣戒，稽首言：魯前相瑛，崇廟禮，掌春秋，經緯繫藝，讚述褒財。",
    },
    {
        "id": "hanshi",
        "file": "Mogu-Hanshi-Regular.woff2",
        "ttf": "Mogu-Hanshi-Regular.ttf",
        "family": "Mogu Hanshi",
        "weight": 400,
        "group": "masters",
        "label": "宋行·寒食帖",
        "sub": "北宋·苏轼",
        "desc": "苏轼《黄州寒食诗帖》沉郁顿挫之行书神采，大小错落有致。",
        "preset": "自我來黃州，已過三寒食。欲雨花春，江海入戶，破竈燒濕葦，臥聞烏瑟蕭。",
    },
    {
        "id": "chibi",
        "file": "Mogu-Chibi-Regular.woff2",
        "ttf": "Mogu-Chibi-Regular.ttf",
        "family": "Mogu Chibi",
        "weight": 400,
        "group": "masters",
        "label": "元行·赤壁赋",
        "sub": "元·赵孟頫 · calt/ss01/ss02",
        "desc": "元·赵孟頫《行书赤壁二赋》妍美流丽之行楷骨架，含 79 实收汉字与 calt/ss01/ss02。",
        "preset": "壬戌之秋，七月既望，蘇子與客泛舟游於赤壁。清風徐來，水波不興，舉酒屬客，誦明月之詩，歌窈窕之章。",
    },
    {
        "id": "kuaixue",
        "file": "Mogu-Kuaixue-Regular.woff2",
        "ttf": "Mogu-Kuaixue-Regular.ttf",
        "family": "Mogu Kuaixue",
        "weight": 400,
        "group": "masters",
        "label": "晋行·快雪时晴帖",
        "sub": "东晋·王羲之 · calt/ss01",
        "desc": "王羲之《快雪时晴帖》圆劲古雅之晋人行楷，含 22 真迹字与 calt/ss01。",
        "preset": "羲之頓首：雪時晴，安善。未果為結，次。山陰張。",
    },
    {
        "id": "shiguwen",
        "file": "Mogu-Shiguwen-Regular.woff2",
        "ttf": "Mogu-Shiguwen-Regular.ttf",
        "family": "Mogu Shiguwen",
        "weight": 400,
        "group": "masters",
        "label": "大篆·石鼓文",
        "sub": "先秦·吴昌硕临",
        "desc": "先秦大篆《石鼓文·汧殹》苍浑古朴之金石线条，中锋圆劲。",
        "preset": "汧殹沔沔，彼淖淵。鰋鯉處之，君子漁之。漫漫鯊魚，其游遫遫，黃白鮮佳，孔庶又樂。",
    },
]

PUNCT = set("，。、：；！？「」『』（）—…· \n\t")


def filter_or_build_preset(raw_preset, cjk_chars):
    """Keep characters present in the font's real cmap; if <60% match, synthesize clean line from cmap."""
    cjk_set = set(cjk_chars)
    cjk_in_raw = [c for c in raw_preset if c not in PUNCT]
    hit = [c for c in cjk_in_raw if c in cjk_set]
    if cjk_in_raw and len(hit) / len(cjk_in_raw) >= 0.72:
        # Filter out any rare missing character cleanly so studio displays 100% authentic glyphs
        cleaned = []
        for c in raw_preset:
            if c in cjk_set or c in PUNCT:
                cleaned.append(c)
        text = "".join(cleaned)
        # Clean accidental double punctuation
        for p in ("，，", "。。", "、、", "，。", "。，"):
            text = text.replace(p, p[0])
        return text.strip("，、 ")
    # Fallback: build a clean rhythmic specimen directly from the font's real CJK cmap
    take = cjk_chars[:32]
    chunks = ["".join(take[i : i + 4]) for i in range(0, len(take), 4)]
    out = []
    for idx, ch in enumerate(chunks):
        out.append(ch + ("。" if idx % 2 == 1 else "，"))
    return "".join(out)


def build():
    css_faces = []
    meta_list = []

    for spec in FONT_SPECS:
        woff_p = FONTS_DIR / spec["file"]
        ttf_p = FONTS_DIR / spec["ttf"]
        assert woff_p.exists(), f"Missing {woff_p}"
        assert ttf_p.exists(), f"Missing {ttf_p}"

        b64 = base64.b64encode(woff_p.read_bytes()).decode("ascii")
        css_faces.append(
            f'@font-face{{\n'
            f'  font-family:"{spec["family"]}";\n'
            f'  src:url("data:font/woff2;base64,{b64}") format("woff2");\n'
            f'  font-weight:{spec["weight"]};\n'
            f'  font-style:normal;\n'
            f'  font-display:swap;\n'
            f'}}'
        )

        tt = TTFont(str(ttf_p))
        cmap = tt.getBestCmap() or {}
        cjk = [chr(cp) for cp in sorted(cmap) if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF]
        feats = []
        if "GSUB" in tt and tt["GSUB"].table.FeatureList:
            feats = sorted({fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord})

        miss = [c for c in spec["preset"] if "\u4e00" <= c <= "\u9fff" and c not in set(cjk)]
        assert not miss, f"{spec['id']} preset missing cmap chars: {''.join(miss)}"
        preset = spec["preset"]
        meta_list.append({
            "id": spec["id"],
            "family": spec["family"],
            "weight": spec["weight"],
            "group": spec["group"],
            "label": spec["label"],
            "sub": spec["sub"],
            "desc": spec["desc"],
            "cjkCount": len(cjk),
            "woffKB": round(woff_p.stat().st_size / 1024.0, 1),
            "features": feats,
            "preset": preset,
            "sampleGlyphs": "".join(cjk[:120]),
            "allCjk": "".join(cjk),
        })
        print(f"  [studio] {spec['id']:18s} cjk={len(cjk):4d} feats={','.join(feats):18s} preset={preset[:22]}")

    font_css = "\n".join(css_faces)
    meta_json = json.dumps(meta_list, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1.0">
<title>墨骨 Mogu · 十三体实时排印工坊</title>
<style>
{font_css}
:root {{
  --bg: #121210;
  --panel: #1a1917;
  --panel-2: #22201d;
  --border: #2e2b26;
  --text: #ece7dc;
  --muted: #9e9689;
  --accent: #c85a32;
  --accent-soft: rgba(200, 90, 50, 0.16);
  --green: #69a67a;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; height: 100%;
  background: var(--bg); color: var(--text);
  font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans SC", "Microsoft YaHei", sans-serif;
  -webkit-font-smoothing: antialiased;
}}
.app {{
  display: grid;
  grid-template-columns: 310px 1fr;
  min-height: 100vh;
}}
@media (max-width: 900px) {{
  .app {{ grid-template-columns: 1fr; }}
  .sidebar {{ border-right: none; border-bottom: 1px solid var(--border); max-height: none; }}
}}
.sidebar {{
  background: var(--panel);
  border-right: 1px solid var(--border);
  padding: 18px 16px 24px;
  overflow-y: auto;
  max-height: 100vh;
  display: flex;
  flex-direction: column;
  gap: 16px;
}}
.brand {{
  display: flex; align-items: baseline; justify-content: space-between;
  border-bottom: 1px solid var(--border); padding-bottom: 12px;
}}
.brand h1 {{
  margin: 0; font-size: 18px; letter-spacing: 0.06em; font-weight: 600;
}}
.brand span {{
  font-size: 11px; color: var(--muted); background: var(--panel-2);
  padding: 2px 7px; border-radius: 999px; border: 1px solid var(--border);
}}
.sec-title {{
  font-size: 11px; color: var(--muted); letter-spacing: 0.08em;
  text-transform: uppercase; margin: 0 0 8px 2px;
}}
.font-list {{
  display: flex; flex-direction: column; gap: 6px;
}}
.font-btn {{
  width: 100%; text-align: left; cursor: pointer;
  background: var(--panel-2); color: var(--text);
  border: 1px solid var(--border); border-radius: 8px;
  padding: 8px 10px; display: flex; justify-content: space-between; align-items: center;
  transition: border-color .15s, background .15s;
}}
.font-btn:hover {{ border-color: #4a453c; }}
.font-btn.active {{
  border-color: var(--accent); background: var(--accent-soft);
}}
.font-btn .name {{ font-size: 13px; font-weight: 500; }}
.font-btn .sub {{ font-size: 11px; color: var(--muted); margin-top: 2px; }}
.font-btn .badge {{
  font-size: 10px; color: var(--muted); white-space: nowrap;
  padding: 2px 6px; border-radius: 4px; background: rgba(255,255,255,0.04);
}}
.controls {{
  display: flex; flex-direction: column; gap: 10px;
  background: var(--panel-2); border: 1px solid var(--border);
  border-radius: 10px; padding: 12px;
}}
.ctrl-row {{ display: flex; flex-direction: column; gap: 4px; }}
.ctrl-head {{
  display: flex; justify-content: space-between; font-size: 12px; color: var(--muted);
}}
.ctrl-head strong {{ color: var(--text); font-weight: 500; }}
input[type="range"] {{
  width: 100%; accent-color: var(--accent); cursor: pointer;
}}
.toggles {{
  display: grid; grid-template-columns: 1fr 1fr; gap: 6px;
}}
.toggle-btn {{
  cursor: pointer; font-size: 12px; padding: 7px 8px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--panel); color: var(--muted);
  display: flex; align-items: center; justify-content: space-between;
  transition: all .15s;
}}
.toggle-btn.on {{
  border-color: var(--accent); color: var(--text); background: var(--accent-soft);
}}
.toggle-btn:disabled {{ opacity: 0.35; cursor: not-allowed; }}
.themes {{
  display: grid; grid-template-columns: repeat(4, 1fr); gap: 6px;
}}
.theme-chip {{
  cursor: pointer; border-radius: 6px; padding: 6px 4px; font-size: 11px;
  text-align: center; border: 1px solid var(--border);
}}
.theme-chip.active {{ outline: 2px solid var(--accent); outline-offset: 1px; }}

.main {{
  display: flex; flex-direction: column; min-width: 0;
  background: #161513;
}}
.topbar {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 10px; padding: 12px 20px; border-bottom: 1px solid var(--border);
  background: var(--panel);
}}
.tabs {{ display: flex; gap: 6px; }}
.tab-btn {{
  cursor: pointer; padding: 6px 12px; border-radius: 6px; font-size: 12px;
  border: 1px solid var(--border); background: var(--panel-2); color: var(--muted);
}}
.tab-btn.active {{
  background: var(--accent); color: #fff; border-color: var(--accent);
}}
.meta-bar {{
  display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12px; color: var(--muted);
}}
.pill {{
  padding: 3px 8px; border-radius: 999px; background: var(--panel-2);
  border: 1px solid var(--border); font-size: 11px; color: var(--text);
}}
.pill.good {{ border-color: rgba(105,166,122,0.45); color: #9ad8ab; }}
.pill.warn {{ border-color: rgba(212,163,76,0.45); color: #e8c37e; }}

.stage-wrap {{
  flex: 1; padding: 20px; overflow: auto; display: flex; flex-direction: column; gap: 16px;
}}
.paper {{
  flex: 1; min-height: 420px; border-radius: 12px;
  padding: 36px 40px; position: relative;
  border: 1px solid rgba(0,0,0,0.12);
  box-shadow: 0 12px 36px rgba(0,0,0,0.35);
  transition: background .2s, color .2s;
  overflow: auto;
}}
.paper.xuan {{ background: #f6efe0; color: #1b1815; }}
.paper.antique {{ background: #fbfaf5; color: #151412; }}
.paper.rubbing {{ background: #141311; color: #e6d8b5; border-color: #2d2922; }}
.paper.celadon {{ background: #e8ece8; color: #18201c; }}

.editor {{
  width: 100%; height: 100%; min-height: 340px;
  border: none; outline: none; resize: none; background: transparent; color: inherit;
  white-space: pre-wrap; word-break: break-all;
}}
.editor.vertical {{
  writing-mode: vertical-rl;
  text-orientation: mixed;
  height: 460px;
  overflow-x: auto;
}}
.action-strip {{
  display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
  gap: 8px; font-size: 12px; color: var(--muted);
}}
.mini-btn {{
  cursor: pointer; font-size: 12px; padding: 6px 10px; border-radius: 6px;
  background: var(--panel-2); color: var(--text); border: 1px solid var(--border);
}}
.mini-btn:hover {{ border-color: var(--accent); }}

.glyph-drawer {{
  background: var(--panel); border: 1px solid var(--border);
  border-radius: 10px; padding: 14px 16px;
}}
.glyph-grid {{
  display: flex; flex-wrap: wrap; gap: 6px; max-height: 180px; overflow-y: auto;
  margin-top: 8px;
}}
.g-cell {{
  width: 40px; height: 40px; display: flex; align-items: center; justify-content: center;
  border-radius: 6px; border: 1px solid var(--border); background: var(--panel-2);
  cursor: pointer; font-size: 24px; color: var(--text);
  transition: border-color .12s, transform .12s;
}}
.g-cell:hover {{ border-color: var(--accent); transform: scale(1.06); }}

.specimen-list {{
  display: flex; flex-direction: column; gap: 12px;
}}
.spec-card {{
  border-radius: 10px; padding: 16px 20px; border: 1px solid var(--border);
  background: #f6efe0; color: #1b1815;
}}
.spec-card.rubbing {{ background: #141311; color: #e6d8b5; }}
.spec-head {{
  display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
  gap: 8px; margin-bottom: 10px; padding-bottom: 8px;
  border-bottom: 1px dashed rgba(128,120,105,0.3);
  font-size: 12px; opacity: 0.8;
}}
.spec-line {{
  font-size: 38px; line-height: 1.5; word-break: break-all;
}}
.hidden {{ display: none !important; }}
</style>
</head>
<body>
<div class="app">
  <aside class="sidebar">
    <div class="brand">
      <h1>墨骨 Mogu</h1>
      <span>13 WOFF2 · 离线工坊</span>
    </div>

    <div>
      <div class="sec-title">瘦金体家族（5 版）</div>
      <div class="font-list" id="list-shoujin"></div>
    </div>

    <div>
      <div class="sec-title">历代名碑名帖（8 款）</div>
      <div class="font-list" id="list-masters"></div>
    </div>

    <div class="controls">
      <div class="sec-title" style="margin-bottom:2px">排印与 OpenType 控制</div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>字号</span><strong id="val-size">64px</strong></div>
        <input id="rng-size" type="range" min="24" max="156" value="64">
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>行高</span><strong id="val-lh">1.55</strong></div>
        <input id="rng-lh" type="range" min="110" max="240" value="155">
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>字距</span><strong id="val-ls">0.04em</strong></div>
        <input id="rng-ls" type="range" min="-5" max="40" value="4">
      </div>

      <div class="toggles">
        <button class="toggle-btn on" id="btn-calt" title="上下文替代与和谐排印"><span>calt 和谐</span><b id="st-calt">ON</b></button>
        <button class="toggle-btn" id="btn-vert" title="竖排 + GSUB vert"><span>vert 竖排</span><b id="st-vert">OFF</b></button>
        <button class="toggle-btn" id="btn-ss01" title="风格变体集 01"><span>ss01 变体</span><b id="st-ss01">OFF</b></button>
        <button class="toggle-btn" id="btn-ss02" title="风格变体集 02"><span>ss02 变体</span><b id="st-ss02">OFF</b></button>
      </div>

      <div>
        <div class="sec-title" style="margin-top:4px">宣纸与拓片底色</div>
        <div class="themes" id="theme-bar">
          <div class="theme-chip active" data-theme="xuan" style="background:#f6efe0;color:#1b1815">生宣</div>
          <div class="theme-chip" data-theme="antique" style="background:#fbfaf5;color:#151412">熟宣</div>
          <div class="theme-chip" data-theme="rubbing" style="background:#141311;color:#e6d8b5">拓片</div>
          <div class="theme-chip" data-theme="celadon" style="background:#e8ece8;color:#18201c">青瓷</div>
        </div>
      </div>
    </div>
  </aside>

  <main class="main">
    <div class="topbar">
      <div class="tabs">
        <button class="tab-btn active" id="tab-single">单字体试排</button>
        <button class="tab-btn" id="tab-all13">十三体同览</button>
      </div>
      <div class="meta-bar" id="meta-bar"></div>
    </div>

    <div class="stage-wrap" id="view-single">
      <div class="action-strip">
        <div id="font-desc"></div>
        <div style="display:flex;gap:6px;flex-wrap:wrap">
          <button class="mini-btn" id="btn-preset">恢复本碑真迹范文</button>
          <button class="mini-btn" id="btn-allchars">填入本字体实收字</button>
          <button class="mini-btn" id="btn-toggle-drawer">展开/收起字表</button>
        </div>
      </div>

      <div class="paper xuan" id="paper">
        <div class="editor" id="editor" contenteditable="true" spellcheck="false"></div>
      </div>

      <div class="glyph-drawer" id="glyph-drawer">
        <div style="display:flex;justify-content:space-between;align-items:center;font-size:12px;color:var(--muted)">
          <span id="drawer-title">本字体实收汉字（点击插入光标处）</span>
          <span id="coverage-note"></span>
        </div>
        <div class="glyph-grid" id="glyph-grid"></div>
      </div>
    </div>

    <div class="stage-wrap hidden" id="view-all13">
      <div class="action-strip">
        <div>十三款 WOFF2 字体全部内嵌，每栏均以该字体实收真迹字排印，开启上方 OpenType 开关可实时联动。</div>
      </div>
      <div class="specimen-list" id="specimen-list"></div>
    </div>
  </main>
</div>

<script>
const FONTS = {meta_json};
const state = {{
  fontId: FONTS[0].id,
  size: 64,
  lh: 1.55,
  ls: 0.04,
  calt: true,
  vert: false,
  ss01: false,
  ss02: false,
  theme: "xuan",
  tab: "single",
  drawerOpen: true,
}};

const elShoujin = document.getElementById("list-shoujin");
const elMasters = document.getElementById("list-masters");
const elEditor = document.getElementById("editor");
const elPaper = document.getElementById("paper");
const elMeta = document.getElementById("meta-bar");
const elDesc = document.getElementById("font-desc");
const elGrid = document.getElementById("glyph-grid");
const elDrawer = document.getElementById("glyph-drawer");
const elDrawerTitle = document.getElementById("drawer-title");
const elCov = document.getElementById("coverage-note");
const elSpecList = document.getElementById("specimen-list");

function getFont() {{
  return FONTS.find(f => f.id === state.fontId) || FONTS[0];
}}

function renderSidebar() {{
  elShoujin.innerHTML = "";
  elMasters.innerHTML = "";
  for (const f of FONTS) {{
    const btn = document.createElement("button");
    btn.className = "font-btn" + (f.id === state.fontId ? " active" : "");
    btn.innerHTML = `
      <div>
        <div class="name">${{f.label}}</div>
        <div class="sub">${{f.sub}}</div>
      </div>
      <span class="badge">${{f.cjkCount}}字</span>
    `;
    btn.onclick = () => selectFont(f.id);
    (f.group === "shoujin" ? elShoujin : elMasters).appendChild(btn);
  }}
}}

function featureString(f) {{
  const parts = [];
  if (f.features.includes("calt")) parts.push(`"calt" ${{state.calt ? 1 : 0}}`);
  if (f.features.includes("ss01")) parts.push(`"ss01" ${{state.ss01 ? 1 : 0}}`);
  if (f.features.includes("ss02")) parts.push(`"ss02" ${{state.ss02 ? 1 : 0}}`);
  if (state.vert && f.features.includes("vert")) parts.push(`"vert" 1`);
  return parts.join(", ") || "normal";
}}

function updateCoverage() {{
  const f = getFont();
  const txt = elEditor.innerText || "";
  const set = new Set(f.allCjk);
  let total = 0, hit = 0;
  for (const ch of txt) {{
    const cp = ch.codePointAt(0);
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF)) {{
      total++;
      if (set.has(ch)) hit++;
    }}
  }}
  if (total === 0) {{
    elCov.textContent = "输入汉字以检测实收字覆盖率";
    return;
  }}
  const pct = Math.round((hit / total) * 100);
  elCov.textContent = `当前文本实收命中：${{hit}} / ${{total}}（${{pct}}%）` + (hit < total ? " · 未收录字回退系统字体" : " · 100% 真迹字形");
}}

function applyStyle() {{
  const f = getFont();
  elEditor.style.fontFamily = `"${{f.family}}", "Songti SC", "Noto Serif CJK SC", serif`;
  elEditor.style.fontWeight = String(f.weight);
  elEditor.style.fontSize = state.size + "px";
  elEditor.style.lineHeight = String(state.lh);
  elEditor.style.letterSpacing = state.ls + "em";
  elEditor.style.fontFeatureSettings = featureString(f);
  elEditor.classList.toggle("vertical", state.vert);

  elPaper.className = "paper " + state.theme;

  // Toggle buttons availability
  for (const feat of ["calt", "ss01", "ss02"]) {{
    const btn = document.getElementById("btn-" + feat);
    const st = document.getElementById("st-" + feat);
    const supported = f.features.includes(feat);
    btn.disabled = !supported;
    btn.classList.toggle("on", supported && state[feat]);
    st.textContent = supported ? (state[feat] ? "ON" : "OFF") : "N/A";
  }}
  const btnVert = document.getElementById("btn-vert");
  btnVert.classList.toggle("on", state.vert);
  document.getElementById("st-vert").textContent = state.vert ? "ON" : "OFF";

  // Meta pills
  elMeta.innerHTML = `
    <span class="pill">${{f.family}} (${{f.weight}})</span>
    <span class="pill good">${{f.cjkCount}} 实收汉字</span>
    <span class="pill">GSUB: ${{f.features.join(" / ") || "none"}}</span>
    <span class="pill">WOFF2 ${{f.woffKB}} KB</span>
  `;
  elDesc.textContent = f.desc;
  updateCoverage();
  if (state.tab === "all13") renderAll13();
}}

function renderGlyphDrawer() {{
  const f = getFont();
  elDrawerTitle.textContent = `${{f.label}} · 实收汉字预览（显示前 ${{Math.min(f.cjkCount, 120)}} / ${{f.cjkCount}} 字，点击插入）`;
  elGrid.innerHTML = "";
  for (const ch of f.sampleGlyphs) {{
    const d = document.createElement("div");
    d.className = "g-cell";
    d.textContent = ch;
    d.style.fontFamily = `"${{f.family}}", serif`;
    d.style.fontWeight = String(f.weight);
    d.onclick = () => {{
      elEditor.innerText += ch;
      updateCoverage();
    }};
    elGrid.appendChild(d);
  }}
}}

function selectFont(id) {{
  state.fontId = id;
  const f = getFont();
  elEditor.innerText = f.preset;
  renderSidebar();
  renderGlyphDrawer();
  applyStyle();
}}

function renderAll13() {{
  elSpecList.innerHTML = "";
  for (const f of FONTS) {{
    const card = document.createElement("div");
    card.className = "spec-card" + (state.theme === "rubbing" ? " rubbing" : "");
    const fs = featureString(f);
    card.innerHTML = `
      <div class="spec-head">
        <strong>${{f.label}} · ${{f.sub}}</strong>
        <span>${{f.family}} (${{f.weight}}) · ${{f.cjkCount}}字 · GSUB: ${{f.features.join("/")}} · ${{f.woffKB}} KB</span>
      </div>
      <div class="spec-line" style='font-family:"${{f.family}}",serif;font-weight:${{f.weight}};font-feature-settings:${{fs}}'>${{f.preset}}</div>
    `;
    elSpecList.appendChild(card);
  }}
}}

// Bind controls
document.getElementById("rng-size").oninput = e => {{
  state.size = Number(e.target.value);
  document.getElementById("val-size").textContent = state.size + "px";
  applyStyle();
}};
document.getElementById("rng-lh").oninput = e => {{
  state.lh = Number(e.target.value) / 100;
  document.getElementById("val-lh").textContent = state.lh.toFixed(2);
  applyStyle();
}};
document.getElementById("rng-ls").oninput = e => {{
  state.ls = Number(e.target.value) / 100;
  document.getElementById("val-ls").textContent = state.ls.toFixed(2) + "em";
  applyStyle();
}};
for (const key of ["calt", "vert", "ss01", "ss02"]) {{
  document.getElementById("btn-" + key).onclick = () => {{
    state[key] = !state[key];
    applyStyle();
  }};
}}
document.querySelectorAll(".theme-chip").forEach(chip => {{
  chip.onclick = () => {{
    document.querySelectorAll(".theme-chip").forEach(c => c.classList.remove("active"));
    chip.classList.add("active");
    state.theme = chip.dataset.theme;
    applyStyle();
  }};
}});
document.getElementById("btn-preset").onclick = () => {{
  elEditor.innerText = getFont().preset;
  updateCoverage();
}};
document.getElementById("btn-allchars").onclick = () => {{
  const f = getFont();
  elEditor.innerText = f.allCjk.slice(0, 160);
  updateCoverage();
}};
document.getElementById("btn-toggle-drawer").onclick = () => {{
  state.drawerOpen = !state.drawerOpen;
  elDrawer.classList.toggle("hidden", !state.drawerOpen);
}};
document.getElementById("tab-single").onclick = () => {{
  state.tab = "single";
  document.getElementById("tab-single").classList.add("active");
  document.getElementById("tab-all13").classList.remove("active");
  document.getElementById("view-single").classList.remove("hidden");
  document.getElementById("view-all13").classList.add("hidden");
}};
document.getElementById("tab-all13").onclick = () => {{
  state.tab = "all13";
  document.getElementById("tab-all13").classList.add("active");
  document.getElementById("tab-single").classList.remove("active");
  document.getElementById("view-all13").classList.remove("hidden");
  document.getElementById("view-single").classList.add("hidden");
  renderAll13();
}};
elEditor.addEventListener("input", updateCoverage);

selectFont(FONTS[0].id);
</script>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB, 13 embedded WOFF2 fonts)")


if __name__ == "__main__":
    build()
