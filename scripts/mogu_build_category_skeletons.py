#!/usr/bin/env python3
"""
Mogu Stage 1 & 2 Builder — Category-Level Self-Made Master Skeletons
Builds 6 authentic script-category master skeleton libraries (`os/layer0_categories/<family>.master_skeleton.json`)
directly from public-domain calligraphy rubbings/exemplars, replacing Arphic (文鼎 PL Kaiti) printed medians
as the primary structural & stroke-spine source.

Emits MANDATORY visual inspection images:
  - artifacts/visual_qa/stage1_category_master_radicals.jpg
  - artifacts/visual_qa/stage2_category_stroke_atoms.jpg
"""

import json, math, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
OUT_CAT_DIR = ROOT / "os" / "layer0_categories"
RAD_DIR = ROOT / "os" / "layer2" / "radical_banks"
VIS_DIR = ROOT / "artifacts" / "visual_qa"
OUT_CAT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn
import mogu_subchar_harvester as harv
import mogu_os_engine as eng

# Public-domain exemplar pools per script category
CATEGORY_CORPORA = {
    "shoujin": [
        "mogu_shoujin_qianziwen_1000.jsonl",
        "mogu_shoujin_nongfang_40.jsonl",
        "mogu_shoujin_ids_32.jsonl",
    ],
    "kai": [
        "mogu_kai_jiuchenggong_54.jsonl",
    ],
    "clerical": [
        "mogu_clerical_caoquan_48.jsonl",
        "mogu_clerical_yiying_40.jsonl",
        "zhaozhiqian_clerical8_pilot.jsonl",
    ],
    "running": [
        "mogu_running_chibi_zhaomengfu.jsonl",
        "mogu_running_hanshi_46.jsonl",
        "mogu_running_kuaixue_wangxizhi.jsonl",
    ],
    "seal": [
        "mogu_seal_lezhilun_72.jsonl",
        "mogu_seal_shiguwen_50.jsonl",
    ],
    "cursive": [
        "mogu_cursive_shupu_40.jsonl",
    ],
}

# Pool existing harvested radical banks into their script category
CATEGORY_RAD_BANKS = {
    "shoujin":  ["huizong_shoujin_full.radicals.json", "huizong_nongfang_scarce40.radicals.json"],
    "kai":      ["ouyangxun_jiuchenggong.radicals.json"],
    "clerical": ["caoquan_clerical.radicals.json", "zhaozhiqian_clerical_pilot8.radicals.json"],
    "running":  ["sushi_hanshi.radicals.json"],
    "seal":     [],
    "cursive":  [],
}

STROKE_TYPES = ["heng", "shu", "pie", "na", "dian", "ti"]
CAT_LABELS = {
    "shoujin":  "Shoujin (瘦金大类)",
    "kai":      "Kai (楷书大类)",
    "clerical": "Clerical (隶书大类)",
    "running":  "Running (行书大类)",
    "seal":     "Seal (篆书大类)",
    "cursive":  "Cursive (草书大类)",
}


def load_glyphs(family):
    glyphs = []
    for fn in CATEGORY_CORPORA[family]:
        p = CORPUS_DIR / fn
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                if g.get("strokes"):
                    glyphs.append(g)
    return glyphs


def classify_stroke_geom(pr):
    if len(pr) < 3:
        return None
    dx = pr[-1]["x"] - pr[0]["x"]
    dy = pr[-1]["y"] - pr[0]["y"]
    chord = math.hypot(dx, dy)
    arc = sum(math.hypot(pr[i]["x"] - pr[i - 1]["x"], pr[i]["y"] - pr[i - 1]["y"]) for i in range(1, len(pr)))
    if chord < 18.0:
        return None
    # Skip compound hooked/bent strokes when extracting pure primitive atoms
    if arc / max(chord, 1e-6) > 1.32:
        return None
    ang = math.degrees(math.atan2(dy, dx))
    if chord < 115.0 and 15.0 <= ang <= 75.0:
        return "dian"
    if -22.0 <= ang <= 22.0 and chord >= 90.0:
        return "heng"
    if 68.0 <= ang <= 112.0 and chord >= 90.0:
        return "shu"
    if 112.0 < ang <= 165.0 and chord >= 85.0:
        return "pie"
    if 22.0 < ang < 68.0 and chord >= 115.0:
        return "na"
    if -65.0 <= ang < -22.0 and chord >= 55.0:
        return "ti"
    return None


def resample_profile(pr, k=20):
    xs = np.array([p["x"] for p in pr], dtype=float)
    ys = np.array([p["y"] for p in pr], dtype=float)
    rs = np.array([float(p.get("r", 15.0)) for p in pr], dtype=float)
    lens = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = cum[-1]
    if tot < 1e-6:
        return None
    ts = np.linspace(0.0, tot, k)
    return np.interp(ts, cum, xs), np.interp(ts, cum, ys), np.interp(ts, cum, rs)


def extract_category_atoms(glyphs, family):
    buckets = defaultdict(list)
    angles = defaultdict(list)
    for g in glyphs:
        for st in g.get("strokes", []):
            pr = st.get("profile", [])
            st_type = classify_stroke_geom(pr)
            if not st_type:
                continue
            res = resample_profile(pr, k=24)
            if res is None:
                continue
            xs, ys, rs = res
            dx, dy = xs[-1] - xs[0], ys[-1] - ys[0]
            chord = math.hypot(dx, dy)
            if chord < 1e-6:
                continue
            ux, uy = dx / chord, dy / chord
            nx, ny = -uy, ux
            # Normalized perpendicular deviation relative to chord length
            d_perp = ((xs - xs[0]) * nx + (ys - ys[0]) * ny) / chord
            # Normalized thickness envelope relative to mean stroke radius
            r_mean = float(np.mean(rs))
            if r_mean < 1.0:
                continue
            r_env = rs / r_mean
            # Filter wild outliers so the category master spine stays graceful & clean
            if np.max(np.abs(d_perp)) > 0.22:
                continue
            buckets[st_type].append((d_perp, r_env, chord, r_mean))
            angles[st_type].append(math.degrees(math.atan2(dy, dx)))

    atoms = {}
    for st_type in STROKE_TYPES:
        items = buckets.get(st_type, [])
        if not items:
            # Graceful fallback for missing primitive in cursive/seal
            t = np.linspace(0.0, 1.0, 24)
            atoms[st_type] = {
                "sample_count": 0,
                "median_angle_deg": 0.0,
                "median_chord": 300.0,
                "median_r": 18.0,
                "d_perp_norm": [0.0] * 24,
                "r_env_norm": [round(float(0.85 + 0.25 * math.sin(math.pi * ti)), 4) for ti in t],
            }
            continue
        dp_mat = np.array([x[0] for x in items], dtype=float)
        re_mat = np.array([x[1] for x in items], dtype=float)
        # Use robust median across real authentic strokes (immune to stone-rubbing outliers!)
        med_dp = np.median(dp_mat, axis=0)
        med_dp[0] = 0.0
        med_dp[-1] = 0.0
        med_re = np.median(re_mat, axis=0)
        # One light smoothing pass for silky-clean category master curve
        sm_dp = med_dp.copy()
        sm_re = med_re.copy()
        for i in range(1, len(med_dp) - 1):
            sm_dp[i] = 0.25 * med_dp[i - 1] + 0.50 * med_dp[i] + 0.25 * med_dp[i + 1]
            sm_re[i] = 0.25 * med_re[i - 1] + 0.50 * med_re[i] + 0.25 * med_re[i + 1]

        atoms[st_type] = {
            "sample_count": len(items),
            "median_angle_deg": round(float(np.median(angles[st_type])), 2),
            "median_chord": round(float(np.median([x[2] for x in items])), 1),
            "median_r": round(float(np.median([x[3] for x in items])), 2),
            "d_perp_norm": [round(float(v), 5) for v in sm_dp],
            "r_env_norm": [round(float(v), 4) for v in sm_re],
        }
    return atoms


def compute_category_stance(glyphs):
    ars, ws, hs, rs = [], [], [], []
    for g in glyphs:
        pts = [p for st in g.get("strokes", []) for p in st.get("profile", [])]
        if len(pts) < 4:
            continue
        xs = [p["x"] for p in pts]
        ys = [p["y"] for p in pts]
        w = max(xs) - min(xs)
        h = max(ys) - min(ys)
        if w < 100 or h < 100:
            continue
        ars.append(w / h)
        ws.append(w)
        hs.append(h)
        rs.append(float(np.median([p.get("r", 15.0) for p in pts])))
    return {
        "exemplar_count": len(glyphs),
        "median_aspect": round(float(np.median(ars)), 3) if ars else 1.0,
        "median_bbox_w": round(float(np.median(ws)), 1) if ws else 720.0,
        "median_bbox_h": round(float(np.median(hs)), 1) if hs else 720.0,
        "median_r": round(float(np.median(rs)), 2) if rs else 18.0,
    }


def _radical_quality_score(rad_obj, mmh):
    sts = rad_obj.get("strokes", [])
    if len(sts) < 2:
        return -10.0
    score = 0.0
    # Prefer native (non-migrated) slot harvests
    if not rad_obj.get("migrated_from_slot"):
        score += 3.0
    # Prefer matching canonical stroke count
    r_ch = rad_obj.get("radical") or ""
    if r_ch in mmh and len(sts) == len(mmh[r_ch].get("strokes", [])):
        score += 2.5
    # Check stroke cleanliness (reasonable aspect, no tiny fragments)
    ar = float(rad_obj.get("aspect", 1.0))
    if 0.32 <= ar <= 2.8:
        score += 1.0
    else:
        score -= 2.0
    # Prefer smooth radii without spikes
    all_rs = [float(pt[2]) for st in sts for pt in st.get("pts", []) if len(pt) >= 3]
    if all_rs and max(all_rs) <= 0.085:
        score += 1.0
    # Strongly prefer lowest geometric distortion vs canonical reference
    if r_ch in mmh:
        err = eng._radical_stroke_geom_max_err(rad_obj, r_ch, mmh)
        score -= err * 10.0
    return score


_RECT_BOX_RADICALS = set("日曰口目田白四皿贝貝见見且月")


def _passes_category_radical_gate(r_ch, obj, mmh, family):
    sts = obj.get("strokes", [])
    if len(sts) < 2:
        return False
    # Reject unverified non-standard / Extension-B radicals absent from MMH (e.g. 𡗗 with missing stroke)
    if mmh and r_ch not in mmh:
        return False
    if mmh and r_ch in mmh:
        exp_n = len(mmh[r_ch].get("strokes", []))
        if family == "running":
            # Small radicals (<=4 strokes, e.g. 口/日/冫/亻) must keep exact stroke count so they stay legible;
            # larger radicals (>=5 strokes) may allow at most 1 merged stroke (连笔)
            if exp_n <= 4:
                if len(sts) != exp_n:
                    return False
            elif not (exp_n - 1 <= len(sts) <= exp_n):
                return False
        elif family == "seal":
            if not (max(2, exp_n - 1) <= len(sts) <= exp_n):
                return False
        else:
            if len(sts) != exp_n:
                return False
        if len(sts) == exp_n:
            err = eng._radical_stroke_geom_max_err(obj, r_ch, mmh)
            max_err = {
                "shoujin": 0.24,
                "kai": 0.30,
                "clerical": 0.34,
                "running": 0.26,
                "seal": 0.36,
            }.get(family, 0.28)
            if err > max_err:
                return False
        # Structural leg-balance guard for rectangular enclosures (日/口/目/田/白/月 etc.):
        # rejects malformed slices where one vertical leg stops far short (e.g. 嘗 -> 日@bottom)
        if r_ch in _RECT_BOX_RADICALS and len(sts) >= 3:
            s0_pts = sts[0].get("pts", [])
            if len(s0_pts) >= 2:
                s0_ys = [pt[1] for pt in s0_pts]
                left_span = max(s0_ys) - min(s0_ys)
                left_bot = max(s0_ys)
                # Find right-side vertical / zhe stroke with largest vertical span & right x
                right_cands = []
                for st in sts[1:]:
                    pts = st.get("pts", [])
                    if len(pts) >= 2:
                        ys = [pt[1] for pt in pts]
                        xs = [pt[0] for pt in pts]
                        if (max(ys) - min(ys)) >= 0.45 and max(xs) >= 0.55:
                            right_cands.append((max(ys) - min(ys), max(ys)))
                if right_cands:
                    right_cands.sort(reverse=True)
                    _, right_bot = right_cands[0]
                    if left_span < 0.58 or abs(left_bot - right_bot) > 0.22:
                        return False
    return True


def _geom_to_pseudo_glyph(rad_ch, geom):
    """Convert normalized radical geometry back into a pseudo-glyph for 2nd-level recursive slicing."""
    ar = max(0.35, min(2.4, float(geom.get("aspect", 1.0))))
    gw, gh = (700.0, 700.0 / ar) if ar >= 1.0 else (700.0 * ar, 700.0)
    ox, oy = 500.0 - 0.5 * gw, 500.0 - 0.5 * gh
    out_sts = []
    for st in geom.get("strokes", []):
        prof = [{"x": ox + pt[0] * gw, "y": oy + pt[1] * gh, "r": max(6.0, pt[2] * max(gw, gh))} for pt in st.get("pts", [])]
        if len(prof) >= 2:
            out_sts.append({"stroke_type": st.get("type", "heng"), "profile": prof})
    return {"char": rad_ch, "strokes": out_sts}


def pool_category_radicals(family, glyphs, mmh, chassis_map=None, heng_ang=-4.5):
    merged = {}
    scores = {}

    def _consider(key, r_ch, obj):
        if not _passes_category_radical_gate(r_ch, obj, mmh, family):
            return
        obj["radical"] = r_ch
        sc = _radical_quality_score(obj, mmh)
        if key not in merged or sc > scores[key]:
            merged[key] = obj
            scores[key] = sc

    # 1. Pool existing harvested radical banks for this script family
    for fn in CATEGORY_RAD_BANKS.get(family, []):
        p = RAD_DIR / fn
        if not p.exists():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for key, obj in d.get("radicals", {}).items():
            r_ch = key.split("@", 1)[0]
            _consider(key, r_ch, obj)

    # 2. Directly harvest sub-character (@left/@right/@top/@bottom) & @single radicals
    #    from ALL authentic corpora in this script family, plus 2nd-level recursive sub-slicing
    if chassis_map is not None:
        for g in glyphs:
            ch = g.get("char", "")
            if not ch or len(ch) != 1 or ord(ch) < 0x4E00:
                continue
            crec = chassis_map.get(ch)
            if crec:
                # Always also consider whole exemplar as @single if clean
                norm_full = harv.normalize_strokes(g.get("strokes", []))
                if norm_full:
                    norm_full["source_char"] = ch
                    norm_full["provenance"] = f"category_master:{family}"
                    _consider(f"{ch}@single", ch, norm_full)
                for rad, slot, geom in harv.slice_component_strokes(g, crec, chassis_map):
                    geom["source_char"] = ch
                    geom["provenance"] = f"category_master:{family}"
                    _consider(f"{rad}@{slot}", rad, geom)
                    # 2nd-level recursive harvest on composite sub-components (>= 4 strokes)
                    sub_rec = chassis_map.get(rad)
                    if sub_rec and len(geom.get("strokes", [])) >= 4 and len(sub_rec.get("components", [])) >= 2:
                        pg = _geom_to_pseudo_glyph(rad, geom)
                        for s_rad, s_slot, s_geom in harv.slice_component_strokes(pg, sub_rec, chassis_map):
                            s_geom["source_char"] = ch
                            s_geom["provenance"] = f"category_master_rec:{family}"
                            _consider(f"{s_rad}@{s_slot}", s_rad, s_geom)
            else:
                norm_full = harv.normalize_strokes(g.get("strokes", []))
                if norm_full:
                    norm_full["source_char"] = ch
                    norm_full["provenance"] = f"category_master:{family}"
                    _consider(f"{ch}@single", ch, norm_full)

    # 3. Same-axis homologous slot migration (single <-> left/right for vertical-compatible,
    #    single <-> top/bottom for horizontal-compatible) across all labeled script families
    if family != "cursive":
        left_cands = set("木氵扌亻人口日月火土王女言金糸禾米石竹足车贝马鸟山示衣心讠钅纟目田虫耳舟鱼门尸广厂又寸力刀十白立文方子弓巾牛犬歹止革骨食")
        right_cands = set("木口日月火土王女言金糸禾米石竹足车贝马鸟山心目田力寸斤欠攵页见戈立文方子又刀刂卩阝人大小中十白石生正止古可司包主平半本令合同名各吉周青非")
        top_cands = set("艹竹雨宀广厂穴立日木禾山石人八大士工干夭白田四西十土口王文方心目又力刀止正古可合云元公分")
        bot_cands = set("心口日月木土火水皿贝女儿子寸力工大土石米禾言金糸车马鸟虫又十人八小山立文方白田目止正生主平")
        rad_slots = defaultdict(list)
        for k in list(merged.keys()):
            r_ch, sl = k.split("@", 1)
            rad_slots[r_ch].append(sl)
        pseudo_dna = {"macro_metrics": {"kangjian_deg": heng_ang}}
        versatile_sq = set("口日月木火土王田目白石山立言金心女子寸力又十八人大中止正古可合生主平贝见车马鸟虫米禾斤欠攵戈文方巾牛犬食")
        for r_ch, slots in list(rad_slots.items()):
            # Allow guarded cross-axis fallback source only when source radical has balanced aspect (0.58..1.65)
            def _balanced_fallback():
                for cand_sl in ("single", "top", "bottom", "left", "right"):
                    if cand_sl in slots:
                        ar0 = float(merged[f"{r_ch}@{cand_sl}"].get("aspect", 1.0))
                        if 0.58 <= ar0 <= 1.65:
                            return cand_sl
                return None
            # Vertical-axis slots (left / right) from single or opposite vertical slot (or balanced square cross-axis)
            v_src = "single" if "single" in slots else ("left" if "left" in slots else ("right" if "right" in slots else (_balanced_fallback() if r_ch in versatile_sq else None)))
            if v_src is not None:
                if r_ch in left_cands and "left" not in slots:
                    m_geom = harv.migrate_radical_slot(r_ch, v_src, "left", merged[f"{r_ch}@{v_src}"], pseudo_dna)
                    m_geom["source_char"] = merged[f"{r_ch}@{v_src}"].get("source_char", r_ch)
                    m_geom["provenance"] = f"category_master_migrated:{family}"
                    _consider(f"{r_ch}@left", r_ch, m_geom)
                if r_ch in right_cands and "right" not in slots:
                    m_geom = harv.migrate_radical_slot(r_ch, v_src, "right", merged[f"{r_ch}@{v_src}"], pseudo_dna)
                    m_geom["source_char"] = merged[f"{r_ch}@{v_src}"].get("source_char", r_ch)
                    m_geom["provenance"] = f"category_master_migrated:{family}"
                    _consider(f"{r_ch}@right", r_ch, m_geom)
            # Horizontal-axis slots (top / bottom) from single or opposite horizontal slot (or balanced square cross-axis)
            h_src = "single" if "single" in slots else ("top" if "top" in slots else ("bottom" if "bottom" in slots else (_balanced_fallback() if r_ch in versatile_sq else None)))
            if h_src is not None:
                if r_ch in top_cands and "top" not in slots:
                    m_geom = harv.migrate_radical_slot(r_ch, h_src, "top", merged[f"{r_ch}@{h_src}"], pseudo_dna)
                    m_geom["source_char"] = merged[f"{r_ch}@{h_src}"].get("source_char", r_ch)
                    m_geom["provenance"] = f"category_master_migrated:{family}"
                    _consider(f"{r_ch}@top", r_ch, m_geom)
                if r_ch in bot_cands and "bottom" not in slots:
                    m_geom = harv.migrate_radical_slot(r_ch, h_src, "bottom", merged[f"{r_ch}@{h_src}"], pseudo_dna)
                    m_geom["source_char"] = merged[f"{r_ch}@{h_src}"].get("source_char", r_ch)
                    m_geom["provenance"] = f"category_master_migrated:{family}"
                    _consider(f"{r_ch}@bottom", r_ch, m_geom)

    return merged


def render_stage1_radicals(cat_banks, raw_glyphs_by_fam=None):
    """Render Stage 1 mandatory visual inspection sheet: harvested authentic master radicals per category."""
    families = ["shoujin", "kai", "clerical", "running", "seal", "cursive"]
    COLS, SZ = 10, 108
    LEFT_W, TOP_H = 210, 56
    W = LEFT_W + COLS * SZ + 16
    H = TOP_H + len(families) * (SZ + 10) + 16
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    f_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    f_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)

    dr.text((18, 16), "STAGE 1 VISUAL QA — Self-Made Category Master Radicals (100% Authentic Rubbings, 0% Arphic)", fill=(28, 26, 24), font=f_title)

    for r, fam in enumerate(families):
        y0 = TOP_H + r * (SZ + 10)
        bank = cat_banks[fam]
        rads = bank["master_radicals"]
        dr.text((16, y0 + 26), fam.upper(), fill=(140, 48, 28), font=f_lbl)
        dr.text((16, y0 + 48), f"{len(rads)} radicals", fill=(90, 82, 74), font=f_sm)
        dr.text((16, y0 + 66), f"{bank['stance']['exemplar_count']} exemplars", fill=(110, 102, 92), font=f_sm)

        if not rads and raw_glyphs_by_fam and raw_glyphs_by_fam.get(fam):
            dr.text((16, y0 + 82), "unlabeled crops (atoms active)", fill=(155, 65, 35), font=f_sm)
            specs = raw_glyphs_by_fam[fam][:10]
            for c, g_sp in enumerate(specs):
                x0 = LEFT_W + c * SZ
                dr.rectangle([x0, y0, x0 + SZ - 6, y0 + SZ - 6], fill=(252, 248, 240), outline=(215, 198, 178))
                norm_sp = harv.normalize_strokes(g_sp.get("strokes", []))
                if norm_sp:
                    pad = 14
                    inner = SZ - 6 - 2 * pad
                    ar = max(0.35, min(2.4, float(norm_sp.get("aspect", 1.0))))
                    gw, gh = (inner, inner / ar) if ar >= 1.0 else (inner * ar, inner)
                    ox = x0 + pad + 0.5 * (inner - gw)
                    oy = y0 + pad + 0.5 * (inner - gh)
                    for st in norm_sp["strokes"]:
                        pts = st.get("pts", [])
                        for i in range(1, len(pts)):
                            p0, p1 = pts[i - 1], pts[i]
                            ax, ay = ox + p0[0] * gw, oy + p0[1] * gh
                            bx, by = ox + p1[0] * gw, oy + p1[1] * gh
                            w_px = max(2, int(round(max(p0[2], 0.020) * max(gw, gh) * 1.35)))
                            dr.line([(ax, ay), (bx, by)], fill=(65, 58, 52), width=w_px)
                dr.text((x0 + 4, y0 + 2), f"sp{c+1:02d}", fill=(140, 75, 45), font=f_sm)
            continue

        # Pick 10 diverse, representative radicals (prefer non-@single sub-components first!)
        sub_keys = [k for k in rads.keys() if "@single" not in k]
        single_keys = [k for k in rads.keys() if "@single" in k]
        picked = (sub_keys[:10] + single_keys[:max(0, 10 - len(sub_keys))])[:10]

        for c, key in enumerate(picked):
            x0 = LEFT_W + c * SZ
            dr.rectangle([x0, y0, x0 + SZ - 6, y0 + SZ - 6], fill=(255, 253, 248), outline=(220, 212, 198))
            obj = rads[key]
            # Draw radical strokes cleanly inside cell
            pad = 14
            inner = SZ - 6 - 2 * pad
            ar = max(0.35, min(2.4, float(obj.get("aspect", 1.0))))
            if ar >= 1.0:
                gw, gh = inner, inner / ar
            else:
                gh, gw = inner, inner * ar
            ox = x0 + pad + 0.5 * (inner - gw)
            oy = y0 + pad + 0.5 * (inner - gh)
            for st in obj["strokes"]:
                pts = st.get("pts", [])
                if len(pts) < 2:
                    continue
                for i in range(1, len(pts)):
                    p0, p1 = pts[i - 1], pts[i]
                    ax, ay = ox + p0[0] * gw, oy + p0[1] * gh
                    bx, by = ox + p1[0] * gw, oy + p1[1] * gh
                    r0 = p0[2] if len(p0) >= 3 else 0.03
                    w_px = max(2, int(round(max(r0, 0.022) * max(gw, gh) * 1.45)))
                    dr.line([(ax, ay), (bx, by)], fill=(22, 20, 18), width=w_px)
                    rad = w_px // 2
                    dr.ellipse([bx - rad, by - rad, bx + rad, by + rad], fill=(22, 20, 18))
            dr.text((x0 + 4, y0 + 2), key.split("@")[1][:4], fill=(130, 50, 30), font=f_sm)

    out_p = VIS_DIR / "stage1_category_master_radicals.jpg"
    im.save(out_p, quality=93)
    return out_p


def render_stage2_stroke_atoms(cat_banks):
    """Render Stage 2 mandatory visual inspection sheet: Arphic flat line (red) vs Category Master Spine (black)."""
    families = ["shoujin", "kai", "clerical", "running", "seal", "cursive"]
    COLS, SZ = len(STROKE_TYPES), 146
    LEFT_W, TOP_H = 190, 62
    W = LEFT_W + COLS * SZ + 18
    H = TOP_H + len(families) * (SZ + 10) + 16
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    f_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
    f_lbl = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 14)
    f_sm = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)

    dr.text((18, 16), "STAGE 2 VISUAL QA — Authentic Category Stroke Spines (Black) vs Flat Straight Baseline (Red)", fill=(28, 26, 24), font=f_title)
    for c, st_t in enumerate(STROKE_TYPES):
        dr.text((LEFT_W + c * SZ + 46, 40), st_t.upper(), fill=(140, 48, 28), font=f_lbl)

    for r, fam in enumerate(families):
        y0 = TOP_H + r * (SZ + 10)
        atoms = cat_banks[fam]["master_stroke_atoms"]
        dr.text((16, y0 + 50), fam.upper(), fill=(28, 26, 24), font=f_lbl)
        dr.text((16, y0 + 70), f"ar={cat_banks[fam]['stance']['median_aspect']:.2f} r={cat_banks[fam]['stance']['median_r']:.1f}", fill=(95, 88, 78), font=f_sm)

        for c, st_t in enumerate(STROKE_TYPES):
            x0 = LEFT_W + c * SZ
            dr.rectangle([x0, y0, x0 + SZ - 8, y0 + SZ - 8], fill=(255, 253, 248), outline=(220, 212, 198))
            a = atoms[st_t]
            ang = math.radians(a["median_angle_deg"])
            # Idealized chord inside cell
            cx, cy = x0 + (SZ - 8) * 0.5, y0 + (SZ - 8) * 0.5
            L = (SZ - 8) * 0.68
            ux, uy = math.cos(ang), math.sin(ang)
            nx, ny = -uy, ux
            p_start = (cx - 0.5 * L * ux, cy - 0.5 * L * uy)
            p_end   = (cx + 0.5 * L * ux, cy + 0.5 * L * uy)

            # Draw red flat reference chord (what sterile geometric/printed baseline looks like)
            dr.line([p_start, p_end], fill=(210, 75, 65), width=2)

            # Draw authentic category master stroke spine + thickness envelope
            dp = a["d_perp_norm"]
            re = a["r_env_norm"]
            base_w = max(5.0, min(11.0, a["median_r"] * 0.36))
            pts = []
            for i in range(len(dp)):
                t = i / max(1, len(dp) - 1)
                px = p_start[0] + t * L * ux + dp[i] * L * nx
                py = p_start[1] + t * L * uy + dp[i] * L * ny
                pts.append((px, py, max(1.5, base_w * re[i] * 0.5)))
            for i in range(1, len(pts)):
                w_px = max(2, int(round(pts[i][2] + pts[i - 1][2])))
                dr.line([(pts[i - 1][0], pts[i - 1][1]), (pts[i][0], pts[i][1])], fill=(20, 18, 16), width=w_px)
                rr = w_px * 0.5
                dr.ellipse([pts[i][0] - rr, pts[i][1] - rr, pts[i][0] + rr, pts[i][1] + rr], fill=(20, 18, 16))
            dr.text((x0 + 5, y0 + 3), f"n={a['sample_count']} {a['median_angle_deg']:+.0f}°", fill=(100, 92, 82), font=f_sm)

    out_p = VIS_DIR / "stage2_category_stroke_atoms.jpg"
    im.save(out_p, quality=93)
    return out_p


def main():
    mmh = syn.load_mmh_medians()
    chassis_map = harv.load_chassis()
    cat_banks = {}
    raw_glyphs_by_fam = {}
    for fam in ["shoujin", "kai", "clerical", "running", "seal", "cursive"]:
        glyphs = load_glyphs(fam)
        raw_glyphs_by_fam[fam] = glyphs
        stance = compute_category_stance(glyphs)
        atoms = extract_category_atoms(glyphs, fam)
        heng_ang = atoms.get("heng", {}).get("median_angle_deg", -4.5)
        radicals = pool_category_radicals(fam, glyphs, mmh, chassis_map=chassis_map, heng_ang=heng_ang)
        bank = {
            "schema_version": "1.0.0",
            "script_family": fam,
            "source_corpora": CATEGORY_CORPORA[fam],
            "stance": stance,
            "master_stroke_atoms": atoms,
            "master_radicals": radicals,
        }
        if fam == "cursive" and not radicals:
            motifs = {"simple": [], "medium": [], "complex": []}
            for g_c in glyphs:
                n_s = len(g_c.get("strokes", []))
                norm_c = harv.normalize_strokes(g_c.get("strokes", []))
                if not norm_c:
                    continue
                norm_c["source_label"] = g_c.get("char", "")
                bkey = "simple" if n_s <= 6 else ("medium" if n_s <= 12 else "complex")
                motifs[bkey].append(norm_c)
            bank["master_motifs"] = motifs
            bank["radical_bank_note"] = f"40 unlabeled Shupu crops (草01-草40); authentic cursive stroke atoms + {sum(len(v) for v in motifs.values())} structural motifs active, no fabricated CJK labels"
        cat_banks[fam] = bank
        out_json = OUT_CAT_DIR / f"{fam}.master_skeleton.json"
        out_json.write_text(json.dumps(bank, ensure_ascii=False), encoding="utf-8")
        sub_cnt = sum(1 for k in radicals if "@single" not in k)
        print(f"  [category] {fam:10s} exemplars={stance['exemplar_count']:4d} ar={stance['median_aspect']:.2f} r={stance['median_r']:4.1f} radicals={len(radicals):4d} (sub={sub_cnt:4d}) heng_ang={atoms['heng']['median_angle_deg']:+5.1f}° (n={atoms['heng']['sample_count']})")

    s1 = render_stage1_radicals(cat_banks, raw_glyphs_by_fam=raw_glyphs_by_fam)
    s2 = render_stage2_stroke_atoms(cat_banks)
    print("Saved visual QA images:")
    print(" ", s1)
    print(" ", s2)


if __name__ == "__main__":
    main()
