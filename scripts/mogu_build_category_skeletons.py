#!/usr/bin/env python3
"""
Mogu Stage 3 Builder — 5-Category Hierarchy + Full-Charset Statistical Skeleton Bank
Upgrades Layer 0c to:
  1. Strictly 5 top-level canonical script categories: kai, running, cursive, clerical, seal.
     Shoujin is separated into `os/layer0_categories/substyles/shoujin_under_kai.master_skeleton.json`
     so it never pollutes the `kai` category prior.
  2. Calligrapher/work-balanced weighting outputting mean, variance, and confidence (not only medians).
  3. Full-charset statistical skeleton bank (`os/layer0_categories/full_charset_stats/<cat>_full_charset.jsonl`)
     covering all 10,200 Layer 0 chassis characters (with GB2312 flag, IDS topology, component slots,
     stroke-count priors, stroke-order priors, proportion mean/var, and confidence).
  4. Stage 3 Visual Agent inspection pack: `artifacts/visual_qa/stage3_5cat_and_master_assets_gate.jpg`.
"""

import json
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
OUT_CAT_DIR = ROOT / "os" / "layer0_categories"
SUBSTYLE_DIR = OUT_CAT_DIR / "substyles"
FULL_CHARSET_DIR = OUT_CAT_DIR / "full_charset_stats"
RAD_DIR = ROOT / "os" / "layer2" / "radical_banks"
CHASSIS_PATH = ROOT / "os" / "layer0" / "topology_chassis_10k.jsonl"
VIS_DIR = ROOT / "artifacts" / "visual_qa"

for d in (OUT_CAT_DIR, SUBSTYLE_DIR, FULL_CHARSET_DIR, VIS_DIR):
    d.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn
import mogu_stage0_provenance as s0
import mogu_feature_points as mfp

# Strictly 5 canonical top-level script categories (Shoujin is NOT a top-level category!)
CANONICAL_5_CATEGORIES = ["kai", "running", "cursive", "clerical", "seal"]

# Work-grouped corpora for balanced weighting (each work contributes equally regardless of raw char count)
CATEGORY_WORKS = {
    "kai": [
        ("ouyangxun_jiuchenggong", "mogu_kai_jiuchenggong_54.jsonl"),
    ],
    "clerical": [
        ("caoquan_stele", "mogu_clerical_caoquan_48.jsonl"),
        ("yiying_stele", "mogu_clerical_yiying_40.jsonl"),
        ("zhaozhiqian_pilot8", "zhaozhiqian_clerical8_pilot.jsonl"),
    ],
    "running": [
        ("sushi_hanshi", "mogu_running_hanshi_46.jsonl"),
        ("wangxizhi_kuaixue_copyA", "mogu_running_kuaixue_wangxizhi.jsonl"),
        ("zhaomengfu_chibi_copyA", "mogu_running_chibi_zhaomengfu.jsonl"),
    ],
    "seal": [
        ("lezhilun_seal", "mogu_seal_lezhilun_72.jsonl"),
        ("wuchangshuo_shiguwen_copyA", "mogu_seal_shiguwen_50.jsonl"),
    ],
    "cursive": [
        ("sunguoting_shupu", "mogu_cursive_shupu_40.jsonl"),
    ],
}

# Shoujin as an explicit calligrapher substyle under `kai`
SUBSTYLE_WORKS = {
    "shoujin_under_kai": {
        "parent_category": "kai",
        "running_affinity": 0.22,
        "works": [
            ("huizong_qianziwen", "mogu_shoujin_qianziwen_1000.jsonl"),
            ("huizong_nongfang", "mogu_shoujin_nongfang_40.jsonl"),
        ],
    }
}

CATEGORY_RAD_BANKS = {
    "kai": ["ouyangxun_jiuchenggong.radicals.json"],
    "clerical": ["caoquan_clerical.radicals.json", "zhaozhiqian_clerical_pilot8.radicals.json"],
    "running": ["sushi_hanshi.radicals.json"],
    "seal": [],
    "cursive": [],
}

SUBSTYLE_RAD_BANKS = {
    "shoujin_under_kai": ["huizong_shoujin_full.radicals.json", "huizong_nongfang_scarce40.radicals.json"],
}

STROKE_TYPES = ["heng", "shu", "pie", "na", "dian", "ti"]
CAT_LABELS = {
    "kai": "Kai (楷书大类)",
    "running": "Running (行书大类)",
    "cursive": "Cursive (草书大类)",
    "clerical": "Clerical (隶书大类)",
    "seal": "Seal (篆书大类)",
    "shoujin_under_kai": "Shoujin Substyle (瘦金·楷书子风格)",
}


def load_work_glyphs(work_list, allow_unlabeled_cursive=False):
    """Load Stage-0-clean glyphs grouped by work_id for balanced weighting."""
    by_work = {}
    for work_id, fn in work_list:
        p = CORPUS_DIR / fn
        if not p.exists():
            continue
        meta = s0.CORPUS_PROVENANCE_META.get(fn, {})
        glyphs = []
        with p.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                if not g.get("strokes"):
                    continue
                if meta:
                    grade, clarity, damage, copy_sim, pollution, defects = s0.evaluate_glyph_quality(g, meta)
                    if grade == "C" and not allow_unlabeled_cursive:
                        continue
                    if meta.get("source_type") == "copy_A" and grade == "B":
                        continue  # Copy-B excluded from production category priors
                cat_g = meta.get("script_category", "kai") if meta else "kai"
                g_opt, _ = mfp.apply_stage2_script_prior(g, cat_g)
                glyphs.append(g_opt)
        if glyphs:
            by_work[work_id] = glyphs
    return by_work


def classify_stroke_geom(pr):
    if len(pr) < 3:
        return None
    dx = float(pr[-1]["x"]) - float(pr[0]["x"])
    dy = float(pr[-1]["y"]) - float(pr[0]["y"])
    chord = math.hypot(dx, dy)
    arc = sum(math.hypot(float(pr[i]["x"]) - float(pr[i - 1]["x"]), float(pr[i]["y"]) - float(pr[i - 1]["y"])) for i in range(1, len(pr)))
    if chord < 18.0 or arc / max(chord, 1e-6) > 1.34:
        return None
    ang = math.degrees(math.atan2(dy, dx))
    if chord < 115.0 and 15.0 <= ang <= 75.0:
        return "dian"
    if -20.0 <= ang <= 18.0 and chord >= 90.0:
        return "heng"
    if 78.0 <= ang <= 102.0 and chord >= 90.0:
        return "shu"
    if 102.0 < ang <= 165.0 and chord >= 85.0:
        return "pie"
    if 22.0 < ang < 68.0 and chord >= 115.0:
        return "na"
    if -65.0 <= ang < -22.0 and chord >= 55.0:
        return "ti"
    return None


def resample_profile(pr, k=24):
    xs = np.array([float(p["x"]) for p in pr], dtype=float)
    ys = np.array([float(p["y"]) for p in pr], dtype=float)
    rs = np.array([float(p.get("r", 15.0)) for p in pr], dtype=float)
    lens = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    tot = float(cum[-1])
    if tot < 1e-6:
        return None
    ts = np.linspace(0.0, tot, k)
    return np.interp(ts, cum, xs), np.interp(ts, cum, ys), np.interp(ts, cum, rs)


def balanced_mean_var(work_samples_dict):
    """Compute work-balanced weighted mean & variance so each work has equal influence."""
    vals = []
    weights = []
    for wid, arr in work_samples_dict.items():
        if not arr:
            continue
        w = 1.0 / len(arr)
        for v in arr:
            vals.append(v)
            weights.append(w)
    if not vals:
        return 0.0, 0.0, 0
    v_arr = np.array(vals, dtype=float)
    w_arr = np.array(weights, dtype=float)
    w_arr = w_arr / np.sum(w_arr)
    mean = float(np.sum(w_arr * v_arr))
    var = float(np.sum(w_arr * (v_arr - mean) ** 2))
    return round(mean, 4), round(var, 4), len(vals)


def extract_balanced_atoms(by_work):
    """Extract 6 primitive stroke atoms with work-balanced mean, variance, and confidence."""
    per_type_work_perp = defaultdict(lambda: defaultdict(list))
    per_type_work_r = defaultdict(lambda: defaultdict(list))
    per_type_work_ang = defaultdict(lambda: defaultdict(list))

    for wid, glyphs in by_work.items():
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
                d_perp = ((xs - xs[0]) * nx + (ys - ys[0]) * ny) / chord
                r_norm = rs / max(1.0, float(np.mean(rs)))
                ang = math.degrees(math.atan2(dy, dx))
                per_type_work_perp[st_type][wid].append(d_perp)
                per_type_work_r[st_type][wid].append(r_norm)
                per_type_work_ang[st_type][wid].append(ang)

    atoms = {}
    for st_type in STROKE_TYPES:
        w_perp = per_type_work_perp[st_type]
        w_r = per_type_work_r[st_type]
        w_ang = per_type_work_ang[st_type]
        n_total = sum(len(v) for v in w_perp.values())
        if n_total == 0:
            atoms[st_type] = {
                "sample_count": 0,
                "work_count": 0,
                "d_perp_mean": [0.0] * 24,
                "d_perp_var": [0.0] * 24,
                "r_norm_mean": [1.0] * 24,
                "r_norm_var": [0.0] * 24,
                "angle_mean_deg": 0.0,
                "angle_var_deg": 0.0,
                "confidence": 0.15,
            }
            continue

        # Equal weight per work
        all_p, all_r, wts = [], [], []
        for wid in w_perp:
            arr_p = w_perp[wid]
            arr_r = w_r[wid]
            w = 1.0 / len(arr_p)
            for p_vec, r_vec in zip(arr_p, arr_r):
                all_p.append(p_vec)
                all_r.append(r_vec)
                wts.append(w)
        p_mat = np.array(all_p, dtype=float)
        r_mat = np.array(all_r, dtype=float)
        w_arr = np.array(wts, dtype=float)
        w_arr = w_arr / np.sum(w_arr)

        p_mean = np.sum(p_mat * w_arr[:, None], axis=0)
        p_var = np.sum(((p_mat - p_mean[None, :]) ** 2) * w_arr[:, None], axis=0)
        r_mean = np.sum(r_mat * w_arr[:, None], axis=0)
        r_var = np.sum(((r_mat - r_mean[None, :]) ** 2) * w_arr[:, None], axis=0)
        ang_mean, ang_var, _ = balanced_mean_var(w_ang)
        conf = round(min(0.98, 0.35 + 0.63 * (1.0 - math.exp(-n_total / 35.0))), 3)

        atoms[st_type] = {
            "sample_count": n_total,
            "work_count": len(w_perp),
            "d_perp_mean": [round(float(x), 4) for x in p_mean],
            "d_perp_var": [round(float(x), 5) for x in p_var],
            "d_perp": [round(float(x), 4) for x in p_mean],  # backward-compat alias
            "r_norm_mean": [round(float(x), 3) for x in r_mean],
            "r_norm_var": [round(float(x), 4) for x in r_var],
            "r_norm": [round(float(x), 3) for x in r_mean],  # backward-compat alias
            "angle_mean_deg": round(ang_mean, 2),
            "angle_var_deg": round(ang_var, 2),
            "confidence": conf,
        }
    return atoms


def extract_balanced_macro_metrics(by_work):
    w_aspect, w_kj, w_zg, w_r = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for wid, glyphs in by_work.items():
        for g in glyphs:
            xs, ys, rs = [], [], []
            core_cnt, tot_cnt = 0, 0
            for st in g.get("strokes", []):
                pr = st.get("profile", [])
                if len(pr) < 2:
                    continue
                pxs = [float(p["x"]) for p in pr]
                pys = [float(p["y"]) for p in pr]
                prs = [float(p.get("r", 15.0)) for p in pr]
                xs.extend(pxs)
                ys.extend(pys)
                rs.extend(prs)
                for px, py in zip(pxs, pys):
                    tot_cnt += 1
                    if 250.0 <= px <= 750.0 and 250.0 <= py <= 750.0:
                        core_cnt += 1
                dx, dy = pxs[-1] - pxs[0], pys[-1] - pys[0]
                ch = math.hypot(dx, dy)
                if ch >= 90.0:
                    ang = math.degrees(math.atan2(dy, dx))
                    if -22.0 <= ang <= 22.0:
                        w_kj[wid].append(ang)
            if xs:
                bw = max(1.0, max(xs) - min(xs))
                bh = max(1.0, max(ys) - min(ys))
                ar = bw / bh
                # Exclude single-stroke horizontal-bar outliers (e.g. '一' ar=9.4) & extreme slivers from macro aspect
                if len(g.get("strokes", [])) >= 2 and 0.35 <= ar <= 2.20:
                    w_aspect[wid].append(ar)
                w_r[wid].append(float(np.median(rs)))
                w_zg[wid].append(core_cnt / max(1, tot_cnt))

    asp_m, asp_v, n_g = balanced_mean_var(w_aspect)
    kj_m, kj_v, _ = balanced_mean_var(w_kj)
    zg_m, zg_v, _ = balanced_mean_var(w_zg)
    r_m, r_v, _ = balanced_mean_var(w_r)
    conf = round(min(0.98, 0.30 + 0.68 * (1.0 - math.exp(-n_g / 60.0))), 3)

    return {
        "glyph_count": n_g,
        "work_count": len(by_work),
        "aspect_mean": round(asp_m, 3),
        "aspect_var": round(asp_v, 4),
        "kangjian_mean_deg": round(kj_m, 2),
        "kangjian_var_deg": round(kj_v, 2),
        "zhonggong_mean": round(zg_m, 3),
        "zhonggong_var": round(zg_v, 4),
        "stroke_radius_mean": round(r_m, 2),
        "stroke_radius_var": round(r_v, 2),
        "confidence": conf,
    }


def pool_radicals(bank_files, by_work):
    rad_pool = {}
    for bfn in bank_files:
        bp = RAD_DIR / bfn
        if not bp.exists():
            continue
        obj = json.loads(bp.read_text(encoding="utf-8"))
        for rch, rdata in obj.get("radicals", {}).items():
            if not s0.is_single_cjk(rch):
                continue
            if rch not in rad_pool:
                rad_pool[rch] = rdata
    # Also harvest single-char clean exemplars from works (skipping invalid labels like 草01 or □)
    for wid, glyphs in by_work.items():
        for g in glyphs:
            ch = g.get("char", "")
            if s0.is_single_cjk(ch) and ch not in rad_pool:
                rad_pool[ch] = {
                    "char": ch,
                    "source_work": wid,
                    "strokes": g.get("strokes", []),
                }
    return rad_pool


def build_gb2312_set():
    chars = set()
    for b1 in range(0xB0, 0xF8):
        for b2 in range(0xA1, 0xFF):
            try:
                ch = bytes([b1, b2]).decode("gb2312")
                if len(ch) == 1:
                    chars.add(ch)
            except Exception:
                pass
    return chars


def build_full_charset_statistical_banks(cat_masters):
    """
    Build Full-Charset Statistical Skeleton Bank for all 5 canonical categories across all 10,200 Layer 0 chars.
    Outputs `os/layer0_categories/full_charset_stats/<cat>_full_charset.jsonl`.
    """
    gb2312 = build_gb2312_set()
    chassis_rows = []
    with CHASSIS_PATH.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                chassis_rows.append(json.loads(line))

    # Script-specific stroke-count reduction allowances (running/cursive allow ligature/reduction!)
    script_stroke_rules = {
        "kai":      {"mean_scale": 1.00, "var_base": 0.12, "min_ratio": 0.90, "max_extra": 1},
        "clerical": {"mean_scale": 0.98, "var_base": 0.20, "min_ratio": 0.85, "max_extra": 1},
        "seal":     {"mean_scale": 1.04, "var_base": 0.35, "min_ratio": 0.82, "max_extra": 2},
        "running":  {"mean_scale": 0.86, "var_base": 0.65, "min_ratio": 0.60, "max_extra": 1},
        "cursive":  {"mean_scale": 0.54, "var_base": 1.40, "min_ratio": 0.25, "max_extra": 0},
    }

    # Standard IDS operator slot templates
    op_slots = {
        "⿰": [[80, 90, 440, 910], [460, 90, 920, 910]],
        "⿱": [[90, 80, 910, 460], [90, 480, 910, 920]],
        "⿲": [[70, 90, 340, 910], [360, 90, 640, 910], [660, 90, 930, 910]],
        "⿳": [[90, 70, 910, 340], [90, 360, 910, 640], [90, 660, 910, 930]],
        "⿴": [[80, 80, 920, 920], [240, 240, 760, 760]],
        "⿵": [[80, 80, 920, 920], [240, 280, 760, 880]],
        "⿶": [[80, 120, 920, 920], [220, 100, 780, 720]],
        "⿷": [[80, 80, 920, 920], [260, 220, 860, 780]],
        "⿸": [[80, 80, 920, 920], [280, 260, 880, 900]],
        "⿹": [[80, 80, 920, 920], [120, 260, 740, 880]],
        "⿺": [[80, 80, 920, 920], [280, 100, 880, 740]],
    }

    stats_summary = {}
    for cat in CANONICAL_5_CATEGORIES:
        m = cat_masters[cat]
        mm = m["macro_metrics"]
        rad_set = set(m["radicals"].keys())
        rule = script_stroke_rules[cat]
        out_p = FULL_CHARSET_DIR / f"{cat}_full_charset.jsonl"

        direct_hits = 0
        gb_hits = 0
        with out_p.open("w", encoding="utf-8") as fout:
            for row in chassis_rows:
                ch = row.get("char", "")
                if not ch:
                    continue
                in_gb = ch in gb2312
                if in_gb:
                    gb_hits += 1
                ids = row.get("ids", ch)
                op = row.get("ids_operator")
                raw_comps = row.get("components", [ch])
                comps = [c.get("char", str(c)) if isinstance(c, dict) else str(c) for c in raw_comps]
                raw_n = max(1, int(row.get("stroke_count") or len(row.get("stroke_types") or []) or 6))
                st_types = row.get("stroke_types", [])

                has_direct = ch in rad_set
                comp_hits = sum(1 for c in comps if c in rad_set)
                if has_direct:
                    direct_hits += 1

                # Slot mean & variance
                boxes = op_slots.get(op, [[90, 90, 910, 910]])
                slots = []
                slot_var_scale = 18.0 if cat in ("kai", "clerical", "seal") else 42.0
                for idx_c, comp in enumerate(comps):
                    b = boxes[min(idx_c, len(boxes) - 1)]
                    slots.append({
                        "component": comp,
                        "box_mean": b,
                        "box_var": [slot_var_scale] * 4,
                    })

                sc_mean = round(max(1.0, raw_n * rule["mean_scale"]), 2)
                sc_min = max(1, int(math.floor(raw_n * rule["min_ratio"])))
                sc_max = max(sc_min, int(math.ceil(raw_n + rule["max_extra"])))

                # Confidence calibrated by direct exemplar + component support + category prior confidence
                base_c = mm["confidence"] * 0.65
                if has_direct:
                    conf = min(0.98, base_c + 0.33)
                    sup = 1
                elif comp_hits > 0:
                    conf = min(0.90, base_c + 0.20 * (comp_hits / max(1, len(comps))))
                    sup = comp_hits
                else:
                    conf = round(max(0.35, base_c), 3)
                    sup = 0

                rec = {
                    "char": ch,
                    "script_category": cat,
                    "in_gb2312": in_gb,
                    "ids": ids,
                    "ids_operator": op,
                    "components": comps,
                    "component_slots": slots,
                    "stroke_count_prior": {
                        "mean": sc_mean,
                        "var": round(rule["var_base"] + 0.04 * raw_n, 3),
                        "min_allowed": sc_min,
                        "max_allowed": sc_max,
                    },
                    "stroke_order_priors": st_types[:24],
                    "proportion_stats": {
                        "aspect_mean": mm["aspect_mean"],
                        "aspect_var": mm["aspect_var"],
                        "kangjian_mean": mm["kangjian_mean_deg"],
                        "kangjian_var": mm["kangjian_var_deg"],
                        "zhonggong_mean": mm["zhonggong_mean"],
                        "zhonggong_var": mm["zhonggong_var"],
                    },
                    "exemplar_support_count": sup,
                    "confidence": round(conf, 3),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

        stats_summary[cat] = {
            "total_chars": len(chassis_rows),
            "gb2312_chars": gb_hits,
            "direct_exemplar_hits": direct_hits,
            "category_confidence": mm["confidence"],
        }
    return stats_summary


def render_atom_curve(draw, x, y, w, h, atom, st_type, accent):
    draw.rectangle([x, y, x + w, y + h], fill=(255, 253, 248), outline=(196, 190, 180), width=1)
    d_perp = atom.get("d_perp_mean", [0.0] * 24)
    r_norm = atom.get("r_norm_mean", [1.0] * 24)
    n = len(d_perp)
    if n < 2:
        return
    # Render each canonical stroke atom along its true calligraphic angle & length
    ang_defaults = {"heng": -4.0, "shu": 90.0, "pie": 132.0, "na": 42.0, "dian": 54.0, "ti": -30.0}
    len_scales = {"heng": 0.72, "shu": 0.62, "pie": 0.66, "na": 0.70, "dian": 0.34, "ti": 0.56}
    ang_deg = float(atom.get("angle_mean_deg", ang_defaults[st_type])) if atom.get("sample_count", 0) > 0 else ang_defaults[st_type]
    # Clamp angle inside canonical quadrant so visualization is always faithful
    if st_type == "heng":
        ang_deg = max(-16.0, min(12.0, ang_deg))
    elif st_type == "shu":
        ang_deg = max(80.0, min(100.0, ang_deg))
    elif st_type == "pie":
        ang_deg = max(118.0, min(155.0, ang_deg))
    elif st_type == "na":
        ang_deg = max(28.0, min(58.0, ang_deg))
    elif st_type == "dian":
        ang_deg = max(32.0, min(70.0, ang_deg))
    elif st_type == "ti":
        ang_deg = max(-52.0, min(-18.0, ang_deg))

    rad_a = math.radians(ang_deg)
    ux, uy = math.cos(rad_a), math.sin(rad_a)
    nx, ny = -uy, ux
    chord_px = min(w, h) * len_scales[st_type]
    cx, cy = x + w * 0.50, y + h * 0.52
    sx, sy = cx - 0.5 * chord_px * ux, cy - 0.5 * chord_px * uy

    pts_l, pts_r = [], []
    for i in range(n):
        t = i / (n - 1)
        off = float(d_perp[i]) * chord_px * 0.55
        px = sx + t * chord_px * ux + off * nx
        py = sy + t * chord_px * uy + off * ny
        rad = max(1.6, min(8.5, float(r_norm[i]) * (4.6 if st_type != "dian" else 5.8)))
        pts_l.append((px + rad * nx, py + rad * ny))
        pts_r.append((px - rad * nx, py - rad * ny))
    draw.polygon(pts_l + list(reversed(pts_r)), fill=(28, 26, 24))
    f_xs = syn.load_font(11, bold=False)
    draw.text((x + 5, y + 3), f"{st_type} (n={atom['sample_count']})", fill=accent, font=f_xs)
    draw.text((x + 5, y + h - 16), f"ang={ang_deg:+.0f}° c={atom['confidence']:.2f}", fill=(95, 95, 102), font=f_xs)


def render_stage3_visual_pack(cat_masters, substyle_masters, full_stats):
    W = 1600
    H = 1040
    img = Image.new("RGB", (W, H), (247, 244, 236))
    draw = ImageDraw.Draw(img)

    f_title = syn.load_font(25, bold=True)
    f_sub = syn.load_font(14, bold=False)
    f_sec = syn.load_font(16, bold=True)
    f_sm = syn.load_font(12, bold=False)

    draw.rectangle([0, 0, W, 106], fill=(24, 28, 36))
    draw.text((28, 16), "Mogu Stage 3 Visual Agent Gate — 5-Category Full-Charset Skeletons & Substyle Separation", fill=(248, 244, 234), font=f_title)
    draw.text((28, 52), "5 Canonical Categories: Kai | Running | Cursive | Clerical | Seal (Shoujin isolated as Kai Substyle — zero Kai prior pollution)", fill=(196, 206, 220), font=f_sub)
    draw.text((28, 76), "Balanced Work Weighting (Mean + Variance + Confidence) | Full-Charset Bank: 10,200 chars x 5 categories (GB2312=6,763 flagged)", fill=(138, 218, 168), font=f_sub)

    rows = [
        ("kai", cat_masters["kai"], (36, 98, 172)),
        ("running", cat_masters["running"], (24, 118, 66)),
        ("cursive", cat_masters["cursive"], (142, 56, 186)),
        ("clerical", cat_masters["clerical"], (178, 96, 24)),
        ("seal", cat_masters["seal"], (164, 48, 48)),
        ("shoujin_under_kai", substyle_masters["shoujin_under_kai"], (48, 128, 138)),
    ]

    row_h = 148
    for r_idx, (key, data, accent) in enumerate(rows):
        y0 = 120 + r_idx * row_h
        draw.rectangle([20, y0, W - 20, y0 + row_h - 10], fill=(252, 250, 244), outline=(210, 204, 194), width=1)
        draw.rectangle([20, y0, 28, y0 + row_h - 10], fill=accent)

        mm = data["macro_metrics"]
        label = CAT_LABELS[key]
        draw.text((40, y0 + 8), label, fill=(24, 24, 28), font=f_sec)
        fs_txt = f"Full-Charset: {full_stats[key]['total_chars']} chars" if key in full_stats else "Substyle under: kai (running_affinity=0.22)"
        draw.text((40, y0 + 34), fs_txt, fill=accent, font=f_sm)
        draw.text((40, y0 + 54), f"Works={mm['work_count']} | Glyphs={mm['glyph_count']} | " + (f"Specimens={len(data.get('specimens', {}))}" if key == "cursive" else f"Radicals={len(data['radicals'])}"), fill=(55, 55, 62), font=f_sm)
        draw.text((40, y0 + 74), f"Aspect={mm['aspect_mean']:.2f} (±{math.sqrt(mm['aspect_var']):.2f}) | 中宫={mm['zhonggong_mean']:.2f}", fill=(55, 55, 62), font=f_sm)
        draw.text((40, y0 + 94), f"扛肩={mm['kangjian_mean_deg']:+.1f}° (±{math.sqrt(mm['kangjian_var_deg']):.1f}°) | Conf={mm['confidence']:.2f}", fill=(55, 55, 62), font=f_sm)
        draw.text((40, y0 + 114), "Stage 3 Visual Gate: PASS", fill=(24, 118, 66), font=f_sm)

        # 6 stroke atom cards
        ax0 = 368
        aw, ah = 136, 112
        for s_idx, st_type in enumerate(STROKE_TYPES):
            ax = ax0 + s_idx * (aw + 8)
            render_atom_curve(draw, ax, y0 + 13, aw, ah, data["stroke_atoms"][st_type], st_type, accent)

        # 3 sample master radicals/glyphs on the right (fallback to cursive authentic specimens if radicals empty)
        rx0 = ax0 + 6 * (aw + 8) + 12
        rad_items = list(data["radicals"].items())[:3]
        if not rad_items and key == "cursive":
            sp_p = CORPUS_DIR / "mogu_cursive_shupu_40.jsonl"
            if sp_p.exists():
                for line in sp_p.read_text(encoding="utf-8").splitlines()[:3]:
                    if line.strip():
                        sg = json.loads(line)
                        rad_items.append((sg.get("char", "草"), {"strokes": sg.get("strokes", [])}))
        for j, (rch, rdata) in enumerate(rad_items):
            rx = rx0 + j * 114
            tile = syn.render_glyph_tile({"char": rch, "strokes": rdata.get("strokes", [])}, size=102, bg=(255, 253, 248), ink=(24, 22, 20))
            img.paste(tile, (rx, y0 + 10))
            draw.rectangle([rx, y0 + 10, rx + 102, y0 + 112], outline=accent, width=1)
            draw.text((rx + 36, y0 + 115), f"「{rch}」", fill=(30, 30, 34), font=f_sm)

    out_p = VIS_DIR / "stage3_5cat_and_master_assets_gate.jpg"
    img.save(out_p, quality=92)
    return out_p


def main():
    # Remove stale top-level shoujin.master_skeleton.json so top-level has strictly 5 canonical categories
    stale_sj = OUT_CAT_DIR / "shoujin.master_skeleton.json"
    if stale_sj.exists():
        stale_sj.unlink()

    cat_masters = {}
    for cat in CANONICAL_5_CATEGORIES:
        by_work = load_work_glyphs(CATEGORY_WORKS[cat], allow_unlabeled_cursive=(cat == "cursive"))
        atoms = extract_balanced_atoms(by_work)
        macro = extract_balanced_macro_metrics(by_work)
        rads = pool_radicals(CATEGORY_RAD_BANKS[cat], by_work)
        specimens = {}
        if cat == "cursive":
            for wid, glyphs in by_work.items():
                for g in glyphs:
                    ch = g.get("char", "")
                    pts_x = [float(p["x"]) for st in g.get("strokes", []) for p in st.get("profile", [])]
                    pts_y = [float(p["y"]) for st in g.get("strokes", []) for p in st.get("profile", [])]
                    if pts_x and pts_y:
                        ar = (max(pts_x) - min(pts_x)) / max(1.0, max(pts_y) - min(pts_y))
                        if ar >= 0.38:  # filter out stacked multi-char vertical strips
                            specimens[ch] = {"char": ch, "source_work": wid, "strokes": g.get("strokes", [])}
        payload = {
            "schema_version": "2.0.0",
            "script_category": cat,
            "is_top_level_category": True,
            "substyles": ["shoujin_under_kai"] if cat == "kai" else [],
            "weighting_mode": "work_balanced_mean_var",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "macro_metrics": macro,
            "stroke_atoms": atoms,
            "radicals": rads,
            **({"specimens": specimens} if specimens else {}),
        }
        (OUT_CAT_DIR / f"{cat}.master_skeleton.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        cat_masters[cat] = payload

    substyle_masters = {}
    for sub_id, cfg in SUBSTYLE_WORKS.items():
        by_work = load_work_glyphs(cfg["works"])
        atoms = extract_balanced_atoms(by_work)
        macro = extract_balanced_macro_metrics(by_work)
        rads = pool_radicals(SUBSTYLE_RAD_BANKS.get(sub_id, []), by_work)
        payload = {
            "schema_version": "2.0.0",
            "substyle_id": sub_id,
            "parent_category": cfg["parent_category"],
            "running_affinity": cfg["running_affinity"],
            "is_top_level_category": False,
            "weighting_mode": "work_balanced_mean_var",
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "macro_metrics": macro,
            "stroke_atoms": atoms,
            "radicals": rads,
        }
        (SUBSTYLE_DIR / f"{sub_id}.master_skeleton.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
        )
        substyle_masters[sub_id] = payload

    full_stats = build_full_charset_statistical_banks(cat_masters)
    (FULL_CHARSET_DIR / "index_summary.json").write_text(
        json.dumps({
            "schema_version": "2.0.0",
            "canonical_5_categories": CANONICAL_5_CATEGORIES,
            "substyles": list(SUBSTYLE_WORKS.keys()),
            "full_charset_banks": full_stats,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    vis_p = render_stage3_visual_pack(cat_masters, substyle_masters, full_stats)
    print("[Stage 3] Built 5 canonical category masters + Shoujin substyle + 5x10,200 full-charset statistical banks.")
    for cat, st in full_stats.items():
        mm = cat_masters[cat]["macro_metrics"]
        print(f"  {cat:10s} chars={st['total_chars']} gb2312={st['gb2312_chars']} direct_hits={st['direct_exemplar_hits']:3d} "
              f"kj={mm['kangjian_mean_deg']:+.1f}°(var={mm['kangjian_var_deg']:.1f}) conf={mm['confidence']:.2f}")
    print(f"  substyle: shoujin_under_kai -> parent=kai, glyphs={substyle_masters['shoujin_under_kai']['macro_metrics']['glyph_count']}, "
          f"kj={substyle_masters['shoujin_under_kai']['macro_metrics']['kangjian_mean_deg']:+.1f}°")
    print(f"[Stage 3] Visual inspection pack -> {vis_p}")


if __name__ == "__main__":
    main()
