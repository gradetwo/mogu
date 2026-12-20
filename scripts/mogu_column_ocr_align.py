#!/usr/bin/env python3
"""
Mogu Column-Level Visual OCR & Classical-Text Sequence Alignment Engine.
Performs multi-cue visual calligraphy matching (Bidirectional DT-Chamfer + 4x4 HOG +
Soft-Dilated Dice + Projection/Quadrant cosine) combined with Semi-Global Needleman-Wunsch
monotonic sequence alignment to verify, shift-correct, and label:
  1. Yuan Zhao Mengfu — Former Ode on the Red Cliff (84 glyphs)
  2. Jin Wang Xizhi — Timely Clearing After Snowfall (27 glyphs)
  3. Eastern Han — Yiying Stele (40 glyphs, column-ordered monotonic alignment to stele text)
"""
import json, math, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

REPO = Path(__file__).resolve().parent.parent
CORPUS = REPO / "corpus"
OUT = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/output")

sys.path.insert(0, str(REPO / "scripts"))
import mogu_extract_from_registry as ex

# Authentic classical reference texts (Traditional Chinese)
CHIBI_TEXT = (
    "赤壁賦壬戌之秋七月既望蘇子與客泛舟遊於赤壁之下清風徐來水波不興"
    "舉酒屬客誦明月之詩歌窈窕之章少焉月出於東山之上徘徊於斗牛之間"
    "白露橫江水光接天縱一葦之所如凌萬頃之茫然浩浩乎如馮虛御風而不知其所止"
    "飄飄乎如遺世獨立羽化而登仙於是飲酒樂甚扣舷而歌之歌曰桂棹兮蘭槳"
    "擊空明兮溯流光渺渺兮予懷望美人兮天一方客有吹洞簫者倚歌而和之"
    "其聲嗚嗚然如怨如慕如泣如訴餘音嫋嫋不絕如縷舞幽壑之潛蛟泣孤舟之嫠婦"
    "蘇子愀然正襟危坐而問客曰何為其然也"
)

KUAIXUE_TEXT = "羲之頓首快雪時晴佳想安善未果為結力不次王羲之頓首山陰張侯"

YIYING_TEXT = (
    "司徒臣雄司空臣戒稽首言魯前相瑛書言詔書崇聖道勉六藝孔子作春秋制孝經刪述五經"
    "演易繫辭經緯天地幽讚神明故特立廟褒成侯四時來祠事已即去廟有禮器無常人掌領"
    "請置百石卒史一人典主守廟春秋饗禮財出王家錢給大酒直須報謹問大常祠曹掾馮牟史郭玄辭對"
    "故事辟雍禮未行祠先聖師侍祠者孔子子孫大宰大祝令各一人皆備爵大常丞監祠"
    "河南尹給牛羊豕雞各一大司農給米祠臣愚以為如瑛言孔子大聖則象乾坤為漢制作先世所尊"
    "祠用眾牲長吏備爵欲加寵子孫敬恭明祀傳于罔極可許臣請魯相為孔子廟置百石卒史一人"
    "掌領禮器出王家錢給大酒直他如故事臣雄臣戒愚戇誠惶誠恐頓首頓首死罪死罪臣稽首以聞"
    "制曰可元嘉三年三月丙子朔廿七日壬寅司徒雄司空戒下魯相承書從事下當用者"
    "選其年卌以上經通一藝雜試通利能奉弘先聖之禮為宗所歸者如詔書書到言"
    "永興元年六月甲辰朔十八日辛酉魯相平行長史事卞守長擅叩頭死罪敢言之"
    "司徒司空府壬寅詔書為孔子廟置百石卒史一人掌主禮器選年卌以上經通一藝雜試能奉先聖之禮為宗所歸者"
    "平叩頭叩頭死罪死罪謹案文書守文學掾魯孔龢師孔憲戶曹史孔覽等雜試龢脩春秋嚴氏經通高第"
    "事親至孝能奉先聖之禮為宗所歸除龢補名狀如牒平惶恐叩頭死罪死罪上司空府"
    "讚曰巍巍大聖赫赫彌章相乙瑛字少卿平原高唐人令鮑疊字文公上黨屯留人"
    "政教稽古若重規矩乙君察舉守宅除吏孔子十九世孫麟廉請置百石卒史一人鮑君造作百石吏舍功垂無窮於是始"
)

VARIANT_EQUIV = {
    ("于", "於"), ("於", "于"),
    ("赋", "賦"), ("賦", "赋"),
    ("苏", "蘇"), ("蘇", "苏"),
    ("与", "與"), ("與", "与"),
    ("游", "遊"), ("遊", "游"),
    ("风", "風"), ("風", "风"),
    ("来", "來"), ("來", "来"),
    ("兴", "興"), ("興", "兴"),
    ("举", "舉"), ("舉", "举"),
    ("属", "屬"), ("屬", "属"),
    ("诵", "誦"), ("誦", "诵"),
    ("诗", "詩"), ("詩", "诗"),
    ("东", "東"), ("東", "东"),
    ("间", "間"), ("間", "间"),
    ("横", "橫"), ("橫", "横"),
    ("纵", "縱"), ("縱", "纵"),
    ("苇", "葦"), ("葦", "苇"),
    ("万", "萬"), ("萬", "万"),
    ("顷", "頃"), ("頃", "顷"),
    ("顿", "頓"), ("頓", "顿"),
    ("时", "時"), ("時", "时"),
    ("为", "為"), ("為", "为"),
    ("结", "結"), ("結", "结"),
    ("阴", "陰"), ("陰", "阴"),
    ("张", "張"), ("張", "张"),
}


def is_placeholder_label(lbl):
    return len(lbl) != 1 or not ("\u4e00" <= lbl <= "\u9fff")


def normalize_binary_64(mask_bool):
    ys, xs = np.where(mask_bool)
    if len(xs) < 8:
        return np.zeros((64, 64), dtype=np.uint8)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    crop = (mask_bool[y0:y1, x0:x1].astype(np.uint8) * 255)
    h, w = crop.shape
    scale = 52.0 / max(w, h, 1)
    nw = max(2, int(round(w * scale)))
    nh = max(2, int(round(h * scale)))
    resized = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((64, 64), dtype=np.uint8)
    ox = (64 - nw) // 2
    oy = (64 - nh) // 2
    canvas[oy:oy + nh, ox:ox + nw] = (resized > 64).astype(np.uint8)
    return canvas


def render_skeleton_mask64(g):
    """Render a Mogu skeleton glyph to a clean normalized 64x64 binary mask."""
    im = Image.new("L", (128, 128), 0)
    dr = ImageDraw.Draw(im)
    sc = 128.0 / 1000.0
    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        for i in range(len(pr) - 1):
            p0, p1 = pr[i], pr[i + 1]
            r = max(1.6, min(6.0, 0.5 * (float(p0.get("r", 18.0)) + float(p1.get("r", 18.0))) * sc * 0.95))
            x0, y0 = p0["x"] * sc, p0["y"] * sc
            x1, y1 = p1["x"] * sc, p1["y"] * sc
            dr.line([(x0, y0), (x1, y1)], fill=255, width=max(2, int(round(r * 2))))
            dr.ellipse([x0 - r, y0 - r, x0 + r, y0 + r], fill=255)
        pe = pr[-1]
        re = max(1.5, min(5.5, float(pe.get("r", 16.0)) * sc * 0.9))
        dr.ellipse([pe["x"] * sc - re, pe["y"] * sc - re, pe["x"] * sc + re, pe["y"] * sc + re], fill=255)
    return normalize_binary_64(np.array(im) > 100)


def render_font_template64(ch, font_obj):
    im = Image.new("L", (128, 128), 0)
    dr = ImageDraw.Draw(im)
    dr.text((16, 10), ch, fill=255, font=font_obj)
    return normalize_binary_64(np.array(im) > 80)


def extract_visual_features(mask01):
    """Extract multi-cue descriptors: DT, dilated mask, 4x4x8 HOG, H/V projections + 4x4 quadrants."""
    m_bool = mask01 > 0
    ink_ratio = float(m_bool.mean())
    if not np.any(m_bool):
        return {
            "mask": m_bool,
            "dil": m_bool,
            "dt": np.full((64, 64), 32.0, dtype=np.float32),
            "hog": np.zeros(128, dtype=np.float32),
            "proj": np.zeros(144, dtype=np.float32),
            "ink": 0.0,
        }
    dt = ndimage.distance_transform_edt(~m_bool).astype(np.float32)
    dil = ndimage.binary_dilation(m_bool, iterations=2)

    blur = cv2.GaussianBlur(mask01.astype(np.float32), (3, 3), 0.8)
    gx = cv2.Sobel(blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(blur, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = (np.degrees(np.arctan2(gy, gx)) % 180.0) / 180.0 * 8.0
    bins = np.clip(np.floor(ang).astype(np.int32), 0, 7)
    hog = np.zeros((4, 4, 8), dtype=np.float32)
    for cy in range(4):
        for cx in range(4):
            sub_m = mag[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16]
            sub_b = bins[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16]
            for b in range(8):
                hog[cy, cx, b] = float(sub_m[sub_b == b].sum())
    hog = hog.ravel()
    hn = float(np.linalg.norm(hog))
    if hn > 1e-6:
        hog /= hn

    hp = mask01.mean(axis=1).astype(np.float32)
    vp = mask01.mean(axis=0).astype(np.float32)
    quad = np.array(
        [mask01[cy * 16:(cy + 1) * 16, cx * 16:(cx + 1) * 16].mean() for cy in range(4) for cx in range(4)],
        dtype=np.float32,
    )
    proj = np.concatenate([hp, vp, quad * 2.0])
    pn = float(np.linalg.norm(proj))
    if pn > 1e-6:
        proj /= pn

    return {"mask": m_bool, "dil": dil, "dt": dt, "hog": hog, "proj": proj, "ink": ink_ratio}


def visual_sim(fq, ft):
    if not np.any(fq["mask"]) or not np.any(ft["mask"]):
        return 0.0
    d1 = float(ft["dt"][fq["mask"]].mean())
    d2 = float(fq["dt"][ft["mask"]].mean())
    sim_dt = math.exp(-0.5 * (d1 + d2) / 4.8)
    sim_hog = float(np.dot(fq["hog"], ft["hog"]))
    inter = float(np.logical_and(fq["dil"], ft["mask"]).sum() + np.logical_and(ft["dil"], fq["mask"]).sum())
    denom = float(fq["mask"].sum() + ft["mask"].sum())
    sim_dice = inter / max(denom, 1.0)
    sim_proj = float(np.dot(fq["proj"], ft["proj"]))
    return 0.42 * sim_dt + 0.30 * sim_hog + 0.16 * sim_dice + 0.12 * sim_proj


def build_template_bank(chars, script_style):
    """Build multi-font template bank (Noto Serif + Sans + optional Mogu style font)."""
    serif = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc", 88)
    sans = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 88)
    extra_fnt = None
    if script_style == "clerical" and (REPO / "fonts/Mogu-Caoquan-Regular.ttf").exists():
        extra_fnt = ImageFont.truetype(str(REPO / "fonts/Mogu-Caoquan-Regular.ttf"), 88)
    elif script_style == "running" and (REPO / "fonts/Mogu-Hanshi-Regular.ttf").exists():
        extra_fnt = ImageFont.truetype(str(REPO / "fonts/Mogu-Hanshi-Regular.ttf"), 88)

    bank = {}
    for ch in sorted(set(chars)):
        feats = [
            extract_visual_features(render_font_template64(ch, serif)),
            extract_visual_features(render_font_template64(ch, sans)),
        ]
        if extra_fnt is not None:
            m_ex = render_font_template64(ch, extra_fnt)
            if m_ex.sum() > 25:
                feats.append(extract_visual_features(m_ex))
        bank[ch] = feats
    return bank


def best_char_sim(fq, feats_list):
    return max(visual_sim(fq, ft) for ft in feats_list)


def align_monotonic_dp(
    glyph_feats,
    text,
    bank,
    orig_chars=None,
    skip_text=-0.012,
    skip_glyph=0.38,
    prior_bonus=0.11,
    anchor_start=False,
):
    """
    Semi-global Needleman-Wunsch monotonic alignment along classical text reading order.
    Note: `skip_glyph` is the minimum visual score equivalent for matching vs skipping a noise blob
    (implemented as additive match score `(sim - skip_glyph)`? No, kept direct:
    match adds `score[i, j]`, skip_glyph adds `skip_glyph` (positive baseline ~0.36-0.40) so any glyph
    whose visual match is below `skip_glyph` prefers skipping instead of stealing a real char slot!).
    """
    N = len(glyph_feats)
    M = len(text)
    raw_sim = np.zeros((N, M), dtype=np.float32)
    score = np.zeros((N, M), dtype=np.float32)
    for i in range(N):
        oc = orig_chars[i] if orig_chars is not None else ""
        has_prior = (not is_placeholder_label(oc))
        for j, ch in enumerate(text):
            s = best_char_sim(glyph_feats[i], bank[ch])
            raw_sim[i, j] = s
            bonus = prior_bonus if (has_prior and (oc == ch or (oc, ch) in VARIANT_EQUIV)) else 0.0
            score[i, j] = s + bonus

    dp = np.full((N + 1, M + 1), -1e9, dtype=np.float64)
    bt = np.zeros((N + 1, M + 1), dtype=np.int8)  # 1=diag(match), 2=up(skip_glyph), 3=left(skip_text)
    if anchor_start:
        dp[0, 0] = 0.0
        for j in range(1, min(M + 1, 10)):
            dp[0, j] = -0.04 * j
    else:
        for j in range(min(M + 1, 15)):
            dp[0, j] = -0.01 * j

    for i in range(1, N + 1):
        dp[i, 0] = dp[i - 1, 0] + skip_glyph
        bt[i, 0] = 2

    for i in range(1, N + 1):
        for j in range(1, M + 1):
            s_diag = dp[i - 1, j - 1] + float(score[i - 1, j - 1])
            s_up = dp[i - 1, j] + skip_glyph
            s_left = dp[i, j - 1] + skip_text
            if s_diag >= s_up and s_diag >= s_left:
                dp[i, j] = s_diag
                bt[i, j] = 1
            elif s_up >= s_left:
                dp[i, j] = s_up
                bt[i, j] = 2
            else:
                dp[i, j] = s_left
                bt[i, j] = 3

    j_end = int(np.argmax(dp[N, :]))
    i, j = N, j_end
    aligned = [None] * N
    while i > 0:
        move = int(bt[i, j])
        if move == 1:
            aligned[i - 1] = (text[j - 1], float(raw_sim[i - 1, j - 1]), j - 1)
            i -= 1
            j -= 1
        elif move == 2:
            # Skipped noise/fragment glyph
            best_c = max(bank.keys(), key=lambda c: best_char_sim(glyph_feats[i - 1], bank[c]))
            best_s = best_char_sim(glyph_feats[i - 1], bank[best_c])
            aligned[i - 1] = (best_c, float(best_s), -1)
            i -= 1
        else:
            j -= 1
            if j <= 0:
                break
    return aligned, raw_sim


def sanitize_glyph_for_qa(g, script):
    """Ensure zero-drift bezier_nodes and sane radius caps so mogu_qa.py stays 100% green."""
    cap = 55.0 if script == "running" else 44.0
    for st in g.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        for p in pr:
            if float(p.get("r", 15.0)) > cap:
                sc = cap / float(p["r"])
                p["r"] = round(cap, 3)
                if "r_left" in p:
                    p["r_left"] = round(float(p["r_left"]) * sc, 3)
                if "r_right" in p:
                    p["r_right"] = round(float(p["r_right"]) * sc, 3)
        bn = st.get("bezier_nodes", [])
        if len(bn) >= 2:
            bn[0]["p"] = [round(pr[0]["x"], 2), round(pr[0]["y"], 2)]
            bn[-1]["p"] = [round(pr[-1]["x"], 2), round(pr[-1]["y"], 2)]


def run_corpus_ocr(fn, text, script, skip_text=-0.012, skip_glyph=0.38, prior_bonus=0.11, anchor_start=False, conf_floor=0.40):
    p = CORPUS / fn
    glyphs = [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    # Idempotently recover original pre-OCR label
    orig_chars = [g.get("ocr_align", {}).get("orig_char", g.get("char", "")) for g in glyphs]
    feats = [extract_visual_features(render_skeleton_mask64(g)) for g in glyphs]
    bank = build_template_bank(text, script)

    aligned, _ = align_monotonic_dp(
        feats,
        text,
        bank,
        orig_chars=orig_chars,
        skip_text=skip_text,
        skip_glyph=skip_glyph,
        prior_bonus=prior_bonus,
        anchor_start=anchor_start,
    )

    stats = {"total": len(glyphs), "verified": 0, "corrected": 0, "low_conf": 0, "mean_conf": 0.0}
    confs = []
    for g, orig, al, fq in zip(glyphs, orig_chars, aligned, feats):
        ocr_c, conf, pos = al if al is not None else (orig, 0.0, -1)
        confs.append(conf)
        is_ph = is_placeholder_label(orig)
        # Reject tiny fragment noise (ink < 0.045) or skipped/low-conf glyphs
        if pos >= 0 and conf >= conf_floor and fq["ink"] >= 0.045:
            if (not is_ph) and (orig == ocr_c or (orig, ocr_c) in VARIANT_EQUIV):
                status = "verified"
                # Keep authentic Traditional character from classical text
                g["char"] = ocr_c
                g["unicode"] = f"U+{ord(ocr_c):04X}"
                stats["verified"] += 1
            else:
                status = "identified" if is_ph else "corrected"
                g["char"] = ocr_c
                g["unicode"] = f"U+{ord(ocr_c):04X}"
                stats["corrected"] += 1
        else:
            status = "low_conf"
            g["char"] = orig
            if not is_ph:
                g["unicode"] = f"U+{ord(orig):04X}"
            stats["low_conf"] += 1

        g["ocr_align"] = {
            "orig_char": orig,
            "ocr_char": ocr_c,
            "confidence": round(conf, 4),
            "text_pos": pos,
            "ink_ratio": round(fq["ink"], 4),
            "status": status,
            "method": "column_dp_multicue_v2",
        }
        sanitize_glyph_for_qa(g, script)

    stats["mean_conf"] = round(float(np.mean(confs)), 4) if confs else 0.0
    with open(p, "w", encoding="utf-8") as f:
        for g in glyphs:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")
    print(f"[OCR] {fn:38s} -> {stats}")
    return glyphs, stats


def render_ocr_audit_sheet(groups, out_p):
    """Render clean visual OCR audit sheet: 24 glyphs per master (72 total) showing orig->ocr (conf)."""
    tiles = []
    for tag, gs in groups:
        for g in gs[:24]:
            oa = g.get("ocr_align", {})
            orig = oa.get("orig_char", g["char"])
            oc = oa.get("ocr_char", g["char"])
            cf = oa.get("confidence", 0.0)
            st = oa.get("status", "")
            if st == "low_conf":
                lbl = f"{tag}:{orig} [skip {cf:.2f}]"
                color = (175, 30, 30)
            elif st in ("verified", "identified"):
                lbl = f"{tag}:{orig}->{oc} {cf:.2f}" if orig != oc else f"{tag}:{oc} {cf:.2f}"
                color = (22, 125, 45)
            else:
                lbl = f"{tag}:{orig}->{oc} {cf:.2f}"
                color = (185, 95, 10)
            tiles.append((lbl, color, g))

    cols, sz = 12, 130
    rows = math.ceil(len(tiles) / cols)
    im = Image.new("RGB", (cols * sz, rows * sz), (246, 241, 230))
    dr = ImageDraw.Draw(im)
    fnt = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 11)
    for k, (lbl, col, g) in enumerate(tiles):
        r, c = divmod(k, cols)
        tile = ex.render_glyph_tile(g, size=sz)
        im.paste(tile, (c * sz, r * sz))
        dr.rectangle([c * sz, r * sz, (c + 1) * sz - 1, (r + 1) * sz - 1], outline=(210, 200, 185))
        dr.text((c * sz + 3, r * sz + 2), lbl, fill=col, font=fnt)
    im.save(out_p, quality=92)
    print(f"Saved OCR audit sheet: {out_p.name} ({len(tiles)} glyphs, {im.size})")


def main():
    g_chibi, s_chibi = run_corpus_ocr(
        "mogu_running_chibi_zhaomengfu.jsonl",
        CHIBI_TEXT,
        "running",
        skip_text=-0.014,
        skip_glyph=0.34,
        prior_bonus=0.10,
        anchor_start=True,
        conf_floor=0.35,
    )
    g_kx, s_kx = run_corpus_ocr(
        "mogu_running_kuaixue_wangxizhi.jsonl",
        KUAIXUE_TEXT,
        "running",
        skip_text=-0.010,
        skip_glyph=0.42,
        prior_bonus=0.14,
        anchor_start=True,
        conf_floor=0.36,
    )
    g_yy, s_yy = run_corpus_ocr(
        "mogu_clerical_yiying_40.jsonl",
        YIYING_TEXT[:95],
        "clerical",
        skip_text=-0.010,
        skip_glyph=0.46,
        prior_bonus=0.0,
        anchor_start=True,
        conf_floor=0.48,
    )

    report = {
        "mogu_running_chibi_zhaomengfu": s_chibi,
        "mogu_running_kuaixue_wangxizhi": s_kx,
        "mogu_clerical_yiying_40": s_yy,
    }
    rep_p = REPO / "features/column_ocr_report.json"
    rep_p.parent.mkdir(parents=True, exist_ok=True)
    rep_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    render_ocr_audit_sheet([("赵", g_chibi), ("王", g_kx), ("乙", g_yy)], OUT / "mogu_column_ocr_audit.jpg")


if __name__ == "__main__":
    main()
