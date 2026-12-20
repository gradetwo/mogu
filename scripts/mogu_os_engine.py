#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Unified 6-Pillar Multi-Calligrapher Engine
Implements all 6 production requirements end-to-end:
  1. Three-Layer Decoupled Architecture:
       Layer 0 (os/layer0/topology_chassis_10k.jsonl + calligraphic_variants.json)
       Layer 1 (os/layer1/bases/*.json + calligraphers/*.json + stroke_atoms/*.atoms.json)
       Layer 2 (verbatim exemplars + os/layer2/radical_banks/*.radicals.json)
  2. Sub-Character Harvesting & Cross-Slot Homologous Radical Assembly (real exemplar radical skeletons
     assembled directly into unseen characters before falling back to stroke-atom synthesis).
  3. Lineage Base Inheritance + Empirical-Bayes Residual Adaptation (shrinkage by exemplar count so
     40-char scarce masters inherit cleanly from their historical lineage base without printing-Kai fallback).
  4. Calligraphic Variant Topology & Trad->Simp Style-Consistent Dimensionality Reduction.
  5. Bidirectional Typesetting Homogenization:
       - exemplar_taming (0..1): aligns raw exemplars to horizontal baseline / fill ratio / optical density
       - synth_rhythm (0..1): injects deterministic hash-seeded exemplar micro-rhythm into synthesized glyphs
  6. Lossless Semantic Delta Override Replay (os/overrides/*.delta.json):
       supports shift_component, scale_component, adjust_kangjian, tweak_pressure.
"""
import argparse, hashlib, json, math, copy, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn

CHASSIS_PATH = ROOT / "os/layer0/topology_chassis_10k.jsonl"
VARIANTS_PATH = ROOT / "os/layer0/calligraphic_variants.json"
BASES_DIR = ROOT / "os/layer1/bases"
CALLIG_DIR = ROOT / "os/layer1/calligraphers"
RADICAL_DIR = ROOT / "os/layer2/radical_banks"
OVERRIDE_DIR = ROOT / "os/overrides"

CORPORA_MAP = {
    "huizong_shoujin_full": [
        ROOT / "corpus/mogu_shoujin_qianziwen_1000.jsonl",
        ROOT / "corpus/mogu_shoujin_nongfang_40.jsonl",
    ],
    "huizong_nongfang_scarce40": [ROOT / "corpus/mogu_shoujin_nongfang_40.jsonl"],
    "ouyangxun_jiuchenggong": [ROOT / "corpus/mogu_kai_jiuchenggong_54.jsonl"],
    "sushi_hanshi": [ROOT / "corpus/mogu_running_hanshi_46.jsonl"],
    "caoquan_clerical": [ROOT / "corpus/mogu_clerical_caoquan_48.jsonl"],
    "zhaozhiqian_clerical_pilot8": [ROOT / "corpus/zhaozhiqian_clerical8_pilot.jsonl"],
}

OVERRIDE_MAP = {
    "huizong_shoujin_full": OVERRIDE_DIR / "huizong_shoujin.delta.json",
    "huizong_nongfang_scarce40": OVERRIDE_DIR / "huizong_shoujin.delta.json",
}


def load_chassis_map():
    m = {}
    with open(CHASSIS_PATH, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                m[r["char"]] = r
    return m


def load_verbatim_map(cid):
    vm = {}
    for p in CORPORA_MAP.get(cid, []):
        if p.exists():
            with open(p, encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        g = json.loads(line)
                        ch = g.get("char")
                        if ch and ch not in vm:
                            vm[ch] = g
    return vm


def load_radical_bank(cid):
    p = RADICAL_DIR / f"{cid}.radicals.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"radicals": {}}


def load_overrides(cid):
    p = OVERRIDE_MAP.get(cid)
    if not p or not p.exists():
        return {}
    obj = json.loads(p.read_text(encoding="utf-8"))
    return {item["char"]: item for item in obj.get("delta_overrides", [])}


def empirical_bayes_dna(dna, base, n_exemplars):
    """Layer 1 Lineage Base + Residual Adaptation with sample-size shrinkage w = n / (n + 25)."""
    w = float(n_exemplars) / (float(n_exemplars) + 25.0)
    b_m = base.get("macro_metrics", {})
    d_m = dna.get("macro_metrics", dna.get("observed_metrics", {}))
    eff = {}
    for k in set(list(b_m.keys()) + list(d_m.keys())):
        bv = b_m.get(k)
        dv = d_m.get(k)
        if isinstance(bv, (int, float)) and isinstance(dv, (int, float)):
            eff[k] = round(bv * (1.0 - w) + dv * w, 4)
        elif dv is not None:
            eff[k] = dv
        else:
            eff[k] = bv
    out = copy.deepcopy(dna)
    out["effective_macro_metrics"] = eff
    out["residual_weight"] = round(w, 3)
    return out


def _derive_canonical_component_boxes(ch, op, r0, r1, chassis_map, mmh, is_clerical=False, is_shoujin=False):
    """Derive exact canonical component bounding boxes from Layer 0 mmh strokes (prevents stretched 口 / towering 日!)."""
    # Canvas box matching synthesize_glyph script proportions
    if is_clerical:
        cb_w, cb_h = 810.0, 645.0
    elif is_shoujin:
        cb_w, cb_h = 690.0, 790.0
    else:
        cb_w, cb_h = 750.0, 760.0
    cb_ox, cb_oy = (1000.0 - cb_w) * 0.5, (1000.0 - cb_h) * 0.5

    if ch in mmh and mmh[ch].get("strokes"):
        m_sts = mmh[ch]["strokes"]
        c0_n = chassis_map.get(r0, {}).get("stroke_count")
        c1_n = chassis_map.get(r1, {}).get("stroke_count")
        scored = []
        for idx, st in enumerate(m_sts):
            cx = float(np.mean([p[0] for p in st]))
            cy = float(np.mean([p[1] for p in st]))
            scored.append((cx if op == "⿰" else cy, idx, st))
        if c0_n and c1_n and abs((c0_n + c1_n) - len(m_sts)) <= 1 and c0_n < len(m_sts):
            scored.sort(key=lambda t: t[0])
            p0 = [t[2] for t in scored[:c0_n]]
            p1 = [t[2] for t in scored[c0_n:]]
        else:
            thr = 0.43 if op == "⿰" else 0.45
            p0 = [t[2] for t in scored if t[0] < thr]
            p1 = [t[2] for t in scored if t[0] >= thr]
        if p0 and p1:
            def _bbox(part):
                xs = [p[0] for st in part for p in st]
                ys = [p[1] for st in part for p in st]
                x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                return (
                    cb_ox + x0 * cb_w,
                    cb_oy + y0 * cb_h,
                    max(80.0, (x1 - x0) * cb_w),
                    max(95.0, (y1 - y0) * cb_h),
                )
            b0, b1 = _bbox(p0), _bbox(p1)
            # Enforce gentle non-overlap separation gap between components
            if op == "⿰":
                gap = b1[0] - (b0[0] + b0[2])
                if gap < 22.0:
                    shift = (22.0 - gap) * 0.5
                    b0 = (max(65.0, b0[0] - shift * 0.6), b0[1], max(80.0, b0[2] - shift * 0.4), b0[3])
                    b1 = (min(860.0, b1[0] + shift * 0.6), b1[1], max(95.0, b1[2] - shift * 0.4), b1[3])
            else:
                gap = b1[1] - (b0[1] + b0[3])
                if gap < 22.0:
                    shift = (22.0 - gap) * 0.5
                    b0 = (b0[0], max(65.0, b0[1] - shift * 0.6), b0[2], max(80.0, b0[3] - shift * 0.4))
                    b1 = (b1[0], min(860.0, b1[1] + shift * 0.6), b1[2], max(95.0, b1[3] - shift * 0.4))
            return [b0, b1]

    if op == "⿰":
        return [(cb_ox, cb_oy + 10.0, cb_w * 0.36, cb_h - 20.0), (cb_ox + cb_w * 0.42, cb_oy, cb_w * 0.58, cb_h)]
    return [(cb_ox + 15.0, cb_oy, cb_w - 30.0, cb_h * 0.40), (cb_ox, cb_oy + cb_h * 0.45, cb_w, cb_h * 0.55)]


def assemble_from_radical_bank(ch, chassis_rec, rad_bank, effective_dna, chassis_map=None, mmh=None, atom_bank=None):
    """Tier B: Assemble an unseen character directly from harvested / migrated real exemplar radicals."""
    op = chassis_rec.get("structure_op", "single")
    comps = chassis_rec.get("components", [])
    rads = rad_bank.get("radicals", {})
    if op not in ("⿰", "⿱") or len(comps) != 2:
        return None
    r0, s0 = comps[0]["radical"], comps[0]["slot"]
    r1, s1 = comps[1]["radical"], comps[1]["slot"]
    def _is_cjk(ch_s):
        if len(ch_s) != 1:
            return False
        cp = ord(ch_s)
        return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0x20000 <= cp <= 0x2FFFF)
    if not (_is_cjk(r0) and _is_cjk(r1)):
        return None
    g0 = rads.get(f"{r0}@{s0}") or rads.get(f"{r0}@single")
    g1 = rads.get(f"{r1}@{s1}") or rads.get(f"{r1}@single")
    if g0 is None or g1 is None:
        return None

    cid = str((atom_bank or {}).get("calligrapher_id", effective_dna.get("calligrapher_id", "")))
    is_clerical = "clerical" in cid
    is_shoujin = ("shoujin" in cid) or ("nongfang" in cid)

    boxes = _derive_canonical_component_boxes(
        ch, op, r0, r1, chassis_map or {}, mmh or {}, is_clerical=is_clerical, is_shoujin=is_shoujin
    )

    # Target harmonious optical radius for the assembled character (prevents mismatched thick/thin radicals!)
    tot_strokes = len(g0["strokes"]) + len(g1["strokes"])
    if atom_bank:
        target_r = float(atom_bank.get("glyph_r_median_u", 16.0))
    else:
        target_r = 15.5 if is_shoujin else (21.0 if is_clerical else 20.0)
    if is_clerical:
        target_r = min(target_r, 20.5)
        dens = 1.0 if tot_strokes <= 5 else max(0.64, 1.0 - 0.04 * (tot_strokes - 5))
    elif is_shoujin:
        target_r = max(target_r, 14.8)
        dens = 1.0 if tot_strokes <= 6 else max(0.80, 1.0 - 0.025 * (tot_strokes - 6))
    else:
        dens = 1.0 if tot_strokes <= 6 else max(0.70, 1.0 - 0.032 * (tot_strokes - 6))
    target_r *= dens

    strokes = []
    idx = 0
    for (g_rad, (bx, by, bw, bh)) in ((g0, boxes[0]), (g1, boxes[1])):
        rad_rs = [p[2] for st in g_rad["strokes"] for p in st["pts"] if p[2] > 1e-4]
        rad_med = float(np.median(rad_rs)) if rad_rs else 0.016
        # Scale slightly for very compact radicals like 口
        comp_scale = max(0.84, min(1.05, math.sqrt(max(bw, bh) / 600.0)))
        for st in g_rad["strokes"]:
            prof = []
            pts = st["pts"]
            n = len(pts)
            for k, (ux, uy, ur) in enumerate(pts):
                # Harmonize radius to target_r while preserving every original brush taper & modulation
                rel = ur / max(rad_med, 1e-4)
                r_px = max(5.5, min(28.0, target_r * comp_scale * rel))
                prof.append({
                    "s": round(k / max(1, n - 1), 5),
                    "x": round(bx + ux * bw, 2),
                    "y": round(by + uy * bh, 2),
                    "r": round(r_px, 3),
                    "left_r": round(r_px * 1.03, 3),
                    "right_r": round(r_px * 0.97, 3),
                    "pressure": round(min(1.0, r_px / 34.0), 3),
                })
            strokes.append({
                "stroke_index": idx,
                "stroke_type": st.get("type", "heng"),
                "source": f"subchar_harvest:{g_rad.get('source_char','?')}",
                "bezier_nodes": syn.build_bezier_nodes(prof),
                "profile": prof,
                "terminals": {},
            })
            idx += 1

    return {
        "char": ch,
        "unicode": f"U+{ord(ch):04X}",
        "provenance_tier": "tier_b_subchar_harvested",
        "source_radicals": [f"{r0}@{s0}<-{g0.get('source_char','?')}", f"{r1}@{s1}<-{g1.get('source_char','?')}"],
        "strokes": strokes,
    }


def apply_homogenization(glyph, is_exemplar, exemplar_taming=0.45, synth_rhythm=0.35):
    """Pillar 5: Bidirectional typesetting homogenization (tame raw exemplars + inject rhythm into synth)."""
    sts = glyph.get("strokes", [])
    if not sts:
        return glyph
    xs = [p["x"] for st in sts for p in st.get("profile", [])]
    ys = [p["y"] for st in sts for p in st.get("profile", [])]
    if not xs:
        return glyph
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    w, h = max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    if is_exemplar and exemplar_taming > 0.0:
        # Gently pull exemplar center toward (500, 500) and fill span toward 760u
        target_span = 760.0
        cur_span = max(w, h)
        s_raw = target_span / max(cur_span, 1.0)
        sc = 1.0 + exemplar_taming * (max(0.84, min(1.22, s_raw)) - 1.0)
        ncx = cx + exemplar_taming * (500.0 - cx)
        ncy = cy + exemplar_taming * (500.0 - cy)
        for st in sts:
            for p in st["profile"]:
                p["x"] = round(max(45.0, min(955.0, ncx + (p["x"] - cx) * sc)), 2)
                p["y"] = round(max(45.0, min(955.0, ncy + (p["y"] - cy) * sc)), 2)
        glyph["homogenization"] = {"mode": "exemplar_tamed", "taming": exemplar_taming}
    elif (not is_exemplar) and synth_rhythm > 0.0:
        # Deterministic hash-seeded micro-rhythm so synthesized glyphs feel hand-written alongside exemplars
        h_int = int(hashlib.sha256(glyph["char"].encode("utf-8")).hexdigest()[:8], 16)
        u1 = ((h_int % 1000) / 1000.0) * 2.0 - 1.0
        u2 = (((h_int >> 10) % 1000) / 1000.0) * 2.0 - 1.0
        u3 = (((h_int >> 20) % 1000) / 1000.0) * 2.0 - 1.0
        dx = u1 * 14.0 * synth_rhythm
        dy = u2 * 14.0 * synth_rhythm
        sc = 1.0 + u3 * 0.045 * synth_rhythm
        rot = math.radians(u1 * 1.4 * synth_rhythm)
        ca, sa = math.cos(rot), math.sin(rot)
        for st in sts:
            for p in st["profile"]:
                rx, ry = (p["x"] - cx) * sc, (p["y"] - cy) * sc
                p["x"] = round(max(45.0, min(955.0, cx + dx + rx * ca - ry * sa)), 2)
                p["y"] = round(max(45.0, min(955.0, cy + dy + rx * sa + ry * ca)), 2)
        glyph["homogenization"] = {"mode": "synth_rhythm_injected", "rhythm": synth_rhythm}
    return glyph


def select_target_strokes(glyph, target):
    sts = glyph.get("strokes", [])
    n = len(sts)
    if not sts:
        return []
    if target.startswith("stroke:"):
        idx = int(target.split(":")[1])
        return [idx] if 0 <= idx < n else []
    # Spatial component selectors (left/right/top/bottom/inner)
    xs_all = [p["x"] for st in sts for p in st["profile"]]
    ys_all = [p["y"] for st in sts for p in st["profile"]]
    gx0, gx1 = min(xs_all), max(xs_all)
    gy0, gy1 = min(ys_all), max(ys_all)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)
    picked = []
    for i, st in enumerate(sts):
        sxs = [p["x"] for p in st["profile"]]
        sys_p = [p["y"] for p in st["profile"]]
        cx = (float(np.mean(sxs)) - gx0) / gw
        cy = (float(np.mean(sys_p)) - gy0) / gh
        sw = (max(sxs) - min(sxs)) / gw
        sh = (max(sys_p) - min(sys_p)) / gh
        if target == "left" and cx < 0.45:
            picked.append(i)
        elif target == "right" and cx >= 0.45:
            picked.append(i)
        elif target == "top" and cy < 0.45:
            picked.append(i)
        elif target == "bottom" and cy >= 0.45:
            picked.append(i)
        elif target == "inner" and (0.20 <= cx <= 0.85 and 0.22 <= cy <= 0.90) and (sw <= 0.65 and sh <= 0.65):
            picked.append(i)
    return picked


def apply_semantic_delta_override(glyph, override_rec):
    """Pillar 6: Deterministic lossless semantic delta override replay."""
    if not override_rec:
        return glyph, 0
    sts = glyph.get("strokes", [])
    applied = 0
    for op_item in override_rec.get("ops", []):
        op = op_item.get("op")
        target = op_item.get("target", "")
        params = op_item.get("params", {})
        idxs = select_target_strokes(glyph, target)
        if not idxs:
            continue
        pts_all = [(p["x"], p["y"]) for i in idxs for p in sts[i]["profile"]]
        cx = float(np.mean([pt[0] for pt in pts_all]))
        cy = float(np.mean([pt[1] for pt in pts_all]))
        if op == "shift_component":
            dx, dy = float(params.get("dx_u", 0.0)), float(params.get("dy_u", 0.0))
            for i in idxs:
                for p in sts[i]["profile"]:
                    p["x"] = round(max(45.0, min(955.0, p["x"] + dx)), 2)
                    p["y"] = round(max(45.0, min(955.0, p["y"] + dy)), 2)
            applied += 1
        elif op == "scale_component":
            sx, sy = float(params.get("scale_x", 1.0)), float(params.get("scale_y", 1.0))
            for i in idxs:
                for p in sts[i]["profile"]:
                    p["x"] = round(max(45.0, min(955.0, cx + (p["x"] - cx) * sx)), 2)
                    p["y"] = round(max(45.0, min(955.0, cy + (p["y"] - cy) * sy)), 2)
            applied += 1
        elif op == "adjust_kangjian":
            rot = math.radians(float(params.get("delta_deg", 0.0)))
            ca, sa = math.cos(rot), math.sin(rot)
            for i in idxs:
                for p in sts[i]["profile"]:
                    rx, ry = p["x"] - cx, p["y"] - cy
                    p["x"] = round(max(45.0, min(955.0, cx + rx * ca - ry * sa)), 2)
                    p["y"] = round(max(45.0, min(955.0, cy + rx * sa + ry * ca)), 2)
            applied += 1
        elif op == "tweak_pressure":
            flare = float(params.get("exit_flare", 1.0))
            for i in idxs:
                pr = sts[i]["profile"]
                n = len(pr)
                for k, p in enumerate(pr):
                    if k >= int(0.65 * n):
                        w = (k - 0.65 * n) / max(1.0, 0.35 * n)
                        sc = 1.0 + w * (flare - 1.0)
                        p["r"] = round(min(42.0, p["r"] * sc), 3)
                        if "left_r" in p:
                            p["left_r"] = round(min(44.0, p["left_r"] * sc), 3)
                        if "right_r" in p:
                            p["right_r"] = round(min(44.0, p["right_r"] * sc), 3)
            applied += 1
    if applied > 0:
        for st in sts:
            st["bezier_nodes"] = syn.build_bezier_nodes(st["profile"])
        glyph["delta_override_applied"] = applied
    return glyph, applied


def solve_character(ch, cid, chassis_map, mmh, dna, base, atom_bank, verbatim_map, rad_bank, overrides_map,
                    exemplar_taming=0.45, synth_rhythm=0.35, use_overrides=True):
    # Tier A: Verbatim Real Exemplar
    if ch in verbatim_map:
        g = copy.deepcopy(verbatim_map[ch])
        g["provenance_tier"] = "tier_a_verbatim_exemplar"
        apply_homogenization(g, is_exemplar=True, exemplar_taming=exemplar_taming, synth_rhythm=0.0)
    else:
        # Tier B: Sub-Character Harvested / Cross-Slot Migrated Radical Assembly
        crec = chassis_map.get(ch)
        g = assemble_from_radical_bank(ch, crec, rad_bank, dna, chassis_map=chassis_map, mmh=mmh, atom_bank=atom_bank) if crec else None
        if g is None:
            # Tier C: Lineage Base + Residual DNA + Stroke-Organ Atom Synthesis (zero print-Kai fallback!)
            g = syn.synthesize_glyph(ch, mmh, dna, base, atom_bank, verbatim_map={})
            if g is not None:
                g["provenance_tier"] = "tier_c_lineage_residual_atom"
        if g is not None:
            apply_homogenization(g, is_exemplar=False, exemplar_taming=0.0, synth_rhythm=synth_rhythm)

    if g is not None and use_overrides and ch in overrides_map:
        apply_semantic_delta_override(g, overrides_map[ch])
    return g


def _load_ui_font(size, bold=False):
    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc" if bold else "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    for fp in candidates:
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_6pillar_proof(chassis_map, mmh):
    """Render a crisp 4-row visual proof demonstrating all 6 pillars across 3 scarce calligraphers + delta overrides."""
    # 18 chars: 4 real Nongfang exemplars + 4 Tier-B sub-char harvested + 2 IDS + 4 rare unseen + 4 Trad->Simp
    sample_chars = list("芳庭中風仲晴和烛柏梅舟鬼鹿革语铁门马")
    cids = [
        ("huizong_nongfang_scarce40", "1. 徽宗秾芳极小样本 (39字真迹 + 褚薛瘦硬基座): 真迹直通 | 亚字收割拼装 | 生僻推演 | 繁→简一致降维"),
        ("ouyangxun_jiuchenggong",    "2. 欧阳询九成宫 (53字真迹 + 欧楷基座): 同套底盘零改代码跨书家推演"),
        ("caoquan_clerical",          "3. 汉隶曹全碑 (43字真迹 + 汉隶基座): 同套底盘零改代码跨书体推演 (蚕头燕尾)"),
    ]

    f_title = _load_ui_font(18, bold=True)
    f_sub   = _load_ui_font(13, bold=False)
    f_row   = _load_ui_font(15, bold=True)

    TILE = 110
    W = TILE * len(sample_chars) + 40
    H = 92 + len(cids) * (TILE + 48) + (TILE + 58)
    im = Image.new("RGB", (W, H), (247, 243, 234))
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, W, 76], fill=(28, 26, 24))
    dr.text((20, 12), "Mogu 墨骨书法操作系统 · 六大架构支柱端到端实测 (Layer 0 万字底盘 + 9 大书风基座 + 亚字级收割 + 排版同质化 + 无损 Delta 重放)", font=f_title, fill=(242, 232, 212))

    # Color legend bar
    lx = 20
    for col, lbl in [
        ((160, 45, 30), "红标 Tier-A: Layer 2 真迹原字直通 (经驯化校准)"),
        ((25, 115, 65), "绿标 Tier-B: 亚字级收割/跨位迁移拼装"),
        ((45, 85, 155), "蓝标 Tier-C: 书风基座 + 残差 DNA 推演 (零退回印刷楷体)"),
    ]:
        dr.rectangle([lx, 48, lx + 16, 60], fill=col)
        dr.text((lx + 22, 45), lbl, font=f_sub, fill=(215, 205, 190))
        lx += 395

    y = 90
    tier_colors = {
        "tier_a_verbatim_exemplar": (160, 45, 30),
        "tier_b_subchar_harvested": (25, 115, 65),
        "tier_c_lineage_residual_atom": (45, 85, 155),
    }

    summary = {}
    for cid, label in cids:
        dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        base_id = dna.get("inherits_base", "base/tang_chu_slender").split("/")[-1]
        base = json.loads((BASES_DIR / f"{base_id}.json").read_text(encoding="utf-8"))
        vmap = load_verbatim_map(cid)
        eff_dna = empirical_bayes_dna(dna, base, len(vmap))
        atom_bank = syn.load_atom_bank(cid)
        rad_bank = load_radical_bank(cid)
        ov_map = load_overrides(cid)

        dr.text((20, y), label, font=f_row, fill=(130, 48, 28))
        y += 26
        tiers_cnt = {}
        for idx, ch in enumerate(sample_chars):
            g = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map)
            if g:
                tile = syn.render_glyph_tile(g, size=TILE)
                im.paste(tile, (20 + idx * TILE, y))
                t = g.get("provenance_tier", "tier_c_lineage_residual_atom")
                tiers_cnt[t] = tiers_cnt.get(t, 0) + 1
                col = tier_colors.get(t, (100, 100, 100))
                dr.rectangle([20 + idx * TILE, y, 20 + (idx + 1) * TILE - 1, y + TILE - 1], outline=(215, 206, 190))
                dr.rectangle([20 + idx * TILE, y + TILE - 5, 20 + (idx + 1) * TILE - 1, y + TILE - 1], fill=col)
        summary[cid] = tiers_cnt
        y += TILE + 22

    # Row 4: Lossless Semantic Delta Override Before vs After on 之, 為, 風, 柏
    dr.text((20, y), "4. 无损语义级增量精修重放 (红框: 底层求解基线 | 绿框: 叠加 huizong_shoujin.delta.json — 之 / 為 / 風 / 柏)", font=f_row, fill=(130, 48, 28))
    y += 26
    cid = "huizong_shoujin_full"
    dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
    base = json.loads((BASES_DIR / f"{dna['inherits_base'].split('/')[-1]}.json").read_text(encoding="utf-8"))
    vmap = load_verbatim_map(cid)
    eff_dna = empirical_bayes_dna(dna, base, len(vmap))
    atom_bank = syn.load_atom_bank(cid)
    rad_bank = load_radical_bank(cid)
    ov_map = load_overrides(cid)
    ov_applied = 0
    for k, ch in enumerate(["之", "為", "風", "柏"]):
        g_raw = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map, use_overrides=False)
        g_ov  = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map, use_overrides=True)
        if g_ov and g_ov.get("delta_override_applied", 0) > 0:
            ov_applied += 1
        bx = 20 + k * (TILE * 2 + 24)
        im.paste(syn.render_glyph_tile(g_raw, size=TILE), (bx, y))
        im.paste(syn.render_glyph_tile(g_ov, size=TILE), (bx + TILE + 4, y))
        dr.rectangle([bx, y, bx + TILE - 1, y + TILE - 1], outline=(180, 70, 60))
        dr.rectangle([bx + TILE + 4, y, bx + 2 * TILE + 3, y + TILE - 1], outline=(30, 130, 65))

    out_p = ROOT / "assets/os_6pillar_proof.jpg"
    im.save(out_p, quality=93)
    print(f"Saved 6-pillar visual proof: {out_p} ({im.size})")
    print("Tier breakdown:", summary, "| delta_overrides_verified:", ov_applied)
    return out_p


def main():
    ap = argparse.ArgumentParser(description="Mogu 6-Pillar Calligraphy OS Engine")
    ap.add_argument("--calligrapher", default="huizong_nongfang_scarce40")
    ap.add_argument("--chars", default="")
    ap.add_argument("--taming", type=float, default=0.45)
    ap.add_argument("--rhythm", type=float, default=0.35)
    ap.add_argument("--proof", action="store_true", help="Render 6-pillar visual proof sheet")
    args = ap.parse_args()

    chassis_map = load_chassis_map()
    mmh = syn.load_mmh_medians()
    if args.proof or not args.chars:
        render_6pillar_proof(chassis_map, mmh)
    else:
        cid = args.calligrapher
        dna = json.loads((CALLIG_DIR / f"{cid}.json").read_text(encoding="utf-8"))
        base = json.loads((BASES_DIR / f"{dna['inherits_base'].split('/')[-1]}.json").read_text(encoding="utf-8"))
        vmap = load_verbatim_map(cid)
        eff_dna = empirical_bayes_dna(dna, base, len(vmap))
        atom_bank = syn.load_atom_bank(cid)
        rad_bank = load_radical_bank(cid)
        ov_map = load_overrides(cid)
        for ch in args.chars:
            g = solve_character(ch, cid, chassis_map, mmh, eff_dna, base, atom_bank, vmap, rad_bank, ov_map,
                                exemplar_taming=args.taming, synth_rhythm=args.rhythm)
            if g:
                print(f"{ch}: tier={g.get('provenance_tier')} strokes={len(g['strokes'])} delta={g.get('delta_override_applied', 0)}")


if __name__ == "__main__":
    main()
