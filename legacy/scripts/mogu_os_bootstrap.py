#!/usr/bin/env python3
"""
Mogu Calligraphy OS Bootstrapper
Builds Layer 0 (calligraphic variants + Trad->Simp radical maps + IDS index),
Layer 1 (6 historical heritage bases + live-extracted calligrapher DNA packages with residual shrinkage),
Layer 2 (sub-character radical harvesting + cross-position transfer coverage on scarce samples),
and Lossless Delta Override manifests directly from Mogu's real corpus and BabelStone IDS.
"""
import json, math, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
CORPUS = ROOT / "corpus"
IDS_FILE = ROOT / "registry/reference/babelstone_ids.txt"
OS_DIR = ROOT / "os"

IDC_OPS = set("⿰⿱⿲⿳⿴⿵⿶⿷⿸⿹⿺⿻⿼⿽⿾⿿㇯")
IDC_ARITY = {
    "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3,
    "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
    "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2,
    "⿼": 2, "⿽": 2, "⿾": 1, "⿿": 1, "㇯": 2,
}
IDC_SLOTS = {
    "⿰": ["left", "right"],
    "⿱": ["top", "bottom"],
    "⿲": ["left", "middle", "right"],
    "⿳": ["top", "middle", "bottom"],
    "⿴": ["surround", "inner"],
    "⿵": ["surround", "inner"],
    "⿶": ["surround", "inner"],
    "⿷": ["surround", "inner"],
    "⿸": ["surround", "inner"],
    "⿹": ["surround", "inner"],
    "⿺": ["surround", "inner"],
    "⿻": ["inner", "inner"],
    "⿼": ["surround", "inner"],
    "⿽": ["surround", "inner"],
    "⿾": ["standalone"],
    "⿿": ["standalone"],
    "㇯": ["standalone", "inner"],
}


def load_ids_map():
    """Parse BabelStone Unicode 16.0 IDS table -> {char: primary_ids_string}."""
    ids_map = {}
    with open(IDS_FILE, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            ch = parts[1].strip()
            raw = parts[2].strip()
            # Strip BabelStone region annotations like $(GHTJKPV), [G], ^...$
            raw = re.sub(r"\$\([^)]*\)", "", raw)
            raw = re.sub(r"\[[^\]]+\]", "", raw).strip("^$ \t")
            if len(ch) == 1 and raw:
                ids_map[ch] = raw
    return ids_map


def _tokenize_ids(ids_str):
    """Tokenize IDS string into atomic tokens (keeping {N} unencoded placeholders intact)."""
    tokens = []
    i, n = 0, len(ids_str)
    while i < n:
        if ids_str[i] == "{":
            j = ids_str.find("}", i + 1)
            if j != -1:
                tokens.append(ids_str[i:j + 1])
                i = j + 1
                continue
        tokens.append(ids_str[i])
        i += 1
    return tokens


def parse_ids_components(ids_str):
    """Extract (component, slot) pairs from a Unicode 16.0 IDS string, skipping {N} placeholders."""
    if not ids_str:
        return []
    tokens = _tokenize_ids(ids_str)
    if not tokens:
        return []
    op = tokens[0]
    if op not in IDC_ARITY:
        if not (op.startswith("{") and op.endswith("}")) and op != "？":
            return [(op, "standalone")]
        return []

    pos = [1]
    def read_node():
        if pos[0] >= len(tokens):
            return []
        t = tokens[pos[0]]
        pos[0] += 1
        if t in IDC_ARITY:
            leaves = []
            for _ in range(IDC_ARITY[t]):
                leaves.extend(read_node())
            return leaves
        if t.startswith("{") and t.endswith("}"):
            return []
        if t in IDC_OPS or t == "？":
            return []
        return [t]

    children = [read_node() for _ in range(IDC_ARITY[op])]
    slots = IDC_SLOTS[op]
    out = []
    for leaves, sl in zip(children, slots):
        for leaf in leaves:
            out.append((leaf, sl))
    return out


def extract_dna_metrics(jsonl_paths):
    """Compute real structural & stroke-prototype DNA directly from skeleton JSONLs."""
    ars, zgs, kjs = [], [], []
    kj_top, kj_mid, kj_bot = [], [], []
    stroke_rs = defaultdict(list)
    glyph_rs = []
    chars = []

    for jp in jsonl_paths:
        with open(jp, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                ch = g.get("char", "")
                if ch:
                    chars.append(ch)
                sts = g.get("strokes", [])
                xs, ys, rs = [], [], []
                for st in sts:
                    pr = st.get("profile", [])
                    if len(pr) < 2:
                        continue
                    sxs = [p["x"] for p in pr]
                    sys_ = [p["y"] for p in pr]
                    srs = [float(p.get("r", 14.0)) for p in pr]
                    xs.extend(sxs); ys.extend(sys_); rs.extend(srs)
                    st_type = st.get("stroke_type", "heng")
                    stroke_rs[st_type].append(float(np.median(srs)))

                    if st_type == "heng" and len(pr) >= 4:
                        dx, dy = pr[-1]["x"] - pr[0]["x"], pr[-1]["y"] - pr[0]["y"]
                        chord = math.hypot(dx, dy)
                        if chord >= 60.0:
                            ang = math.degrees(math.atan2(dy, dx))
                            if abs(ang) <= 22.0:
                                kjs.append(ang)
                                my = 0.5 * (pr[0]["y"] + pr[-1]["y"])
                                if my < 360: kj_top.append(ang)
                                elif my > 640: kj_bot.append(ang)
                                else: kj_mid.append(ang)
                if xs and ys:
                    w = max(1.0, max(xs) - min(xs))
                    h = max(1.0, max(ys) - min(ys))
                    ars.append(w / h)
                    # Zhonggong ratio: IQR span / full span
                    iqr_x = float(np.percentile(xs, 75) - np.percentile(xs, 25))
                    iqr_y = float(np.percentile(ys, 75) - np.percentile(ys, 25))
                    zgs.append(0.5 * (iqr_x / w + iqr_y / h))
                    glyph_rs.append(float(np.median(rs)))

    g_rmed = float(np.median(glyph_rs)) if glyph_rs else 16.0
    protos = {}
    for st_type, vals in sorted(stroke_rs.items()):
        rm = float(np.median(vals))
        protos[st_type] = {
            "r_median_u": round(rm, 2),
            "r_ratio_to_glyph": round(rm / max(g_rmed, 1.0), 3),
        }

    return {
        "chars": sorted(set(chars)),
        "verbatim_count": len(set(chars)),
        "aspect_ratio_mean": round(float(np.mean(ars)) if ars else 0.92, 3),
        "aspect_ratio_std": round(float(np.std(ars)) if ars else 0.14, 3),
        "zhonggong_ratio": round(float(np.mean(zgs)) if zgs else 0.56, 3),
        "kangjian_deg_mean": round(float(np.median(kjs)) if kjs else -4.0, 2),
        "kangjian_curve": {
            "top_deg": round(float(np.median(kj_top)) if kj_top else -4.5, 2),
            "mid_deg": round(float(np.median(kj_mid)) if kj_mid else -4.0, 2),
            "bottom_deg": round(float(np.median(kj_bot)) if kj_bot else -2.5, 2),
        },
        "stroke_prototypes": protos,
    }


def build_layer0_variants():
    """Layer 0: Historical calligraphic variant topologies + Trad->Simp radical style transfer rules."""
    variants = {
        "辶": {
            "radical": "辶",
            "variants": [
                {"variant_id": "chuo_stele_2dot", "era_scripts": ["tang_kai", "wei_stele"], "stroke_count": 4, "description": "唐楷/魏碑双点走之底，捺脚一波三折"},
                {"variant_id": "chuo_shoujin_crisp", "era_scripts": ["song_shoujin"], "stroke_count": 3, "description": "瘦金单点利落折挑，平捺细腰重按"},
                {"variant_id": "chuo_running_s", "era_scripts": ["song_running", "jin_running"], "stroke_count": 2, "description": "行书连笔 S 形走之底"},
            ],
        },
        "艹": {
            "radical": "艹",
            "variants": [
                {"variant_id": "cao_4stroke_stele", "era_scripts": ["han_clerical", "tang_kai"], "stroke_count": 4, "description": "古碑双横断开四笔草字头（十+十）"},
                {"variant_id": "cao_3stroke_kai", "era_scripts": ["song_shoujin", "ming_kai"], "stroke_count": 3, "description": "三笔通横草字头"},
                {"variant_id": "cao_2stroke_run", "era_scripts": ["song_running"], "stroke_count": 2, "description": "行书两笔连带草字头"},
            ],
        },
        "雨": {
            "radical": "雨",
            "variants": [
                {"variant_id": "yu_kai_4dot", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 8, "description": "楷书四点分明雨字头"},
                {"variant_id": "yu_run_2dot", "era_scripts": ["song_running"], "stroke_count": 6, "description": "行书省并为左右连点"},
            ],
        },
        "貝": {
            "radical": "貝",
            "variants": [
                {"variant_id": "bei_kai_full", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 7, "description": "楷书目字三横+撇点"},
                {"variant_id": "bei_run_compact", "era_scripts": ["song_running"], "stroke_count": 5, "description": "行楷内横连带省并"},
            ],
        },
        "馬": {
            "radical": "馬",
            "variants": [
                {"variant_id": "ma_kai_4dot", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 10, "description": "正楷四点底马字"},
                {"variant_id": "ma_run_wave", "era_scripts": ["song_running"], "stroke_count": 6, "description": "行书四点化作波浪连横"},
            ],
        },
        "鳥": {
            "radical": "鳥",
            "variants": [
                {"variant_id": "niao_kai_full", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 11, "description": "正楷四点底鸟字"},
                {"variant_id": "niao_run_wave", "era_scripts": ["song_running"], "stroke_count": 7, "description": "行书四点连横省并"},
            ],
        },
        "門": {
            "radical": "門",
            "variants": [
                {"variant_id": "men_kai_sym", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 8, "description": "正楷左右双户八笔门框"},
                {"variant_id": "men_run_bridge", "era_scripts": ["song_running"], "stroke_count": 4, "description": "行草简笔拱门结构"},
            ],
        },
        "心": {
            "radical": "心",
            "variants": [
                {"variant_id": "xin_kai_level", "era_scripts": ["tang_kai", "song_shoujin"], "stroke_count": 4, "description": "楷书卧钩沉稳三点呼应"},
                {"variant_id": "xin_tie_elevated", "era_scripts": ["song_running", "jin_kai"], "stroke_count": 3, "description": "帖学卧钩轻挑、中右两点连带"},
            ],
        },
    }

    trad_to_simp = [
        {"trad": "言", "simp": "讠", "slots": ["left"], "inherited_features": ["top_dot_angle", "kangjian_deg", "ti_exit_angle"], "reduction_rule": "compress 言 3 horizontals + 口 into single dot + zhe_ti inheriting 言's vertical spine & lift"},
        {"trad": "金", "simp": "钅", "slots": ["left"], "inherited_features": ["pie_curve", "kangjian_deg", "shu_ti_hook"], "reduction_rule": "preserve top pie sweep & 2 short horizontals from 金, replace lower dots with crisp shu_ti"},
        {"trad": "糸", "simp": "纟", "slots": ["left"], "inherited_features": ["pie_zhe_angle", "ti_exit_angle", "r_ratio"], "reduction_rule": "preserve double pie_zhe rhythm of 糸 and unify lower 3 dots into single upward ti"},
        {"trad": "門", "simp": "门", "slots": ["surround", "standalone"], "inherited_features": ["left_shu_lean", "right_zhe_gou_tension", "top_dot_weight"], "reduction_rule": "keep outer door frame of 門, reduce inner double-耳 bars to top-left accent dot"},
        {"trad": "馬", "simp": "马", "slots": ["left", "right", "standalone"], "inherited_features": ["zhe_gou_curve", "bottom_heng_kangjian"], "reduction_rule": "inherit outer zhe_gou silhouette of 馬 and collapse 4 bottom dots into single taut heng"},
        {"trad": "鳥", "simp": "鸟", "slots": ["right", "standalone"], "inherited_features": ["top_pie_angle", "zhe_gou_belly", "bottom_heng_kangjian"], "reduction_rule": "preserve bird head dot/zhe_gou contour of 鳥 and collapse 4 dots into single heng"},
        {"trad": "貝", "simp": "贝", "slots": ["left", "right", "bottom", "standalone"], "inherited_features": ["outer_frame_ratio", "pie_na_balance"], "reduction_rule": "remove inner 2 horizontals of 目 in 貝, center vertical pie + accent dot"},
        {"trad": "車", "simp": "车", "slots": ["left", "right", "standalone"], "inherited_features": ["kangjian_deg", "central_shu_taper"], "reduction_rule": "collapse 日 box of 車 into single pie_zhe + horizontal crossbar"},
        {"trad": "頁", "simp": "页", "slots": ["right", "standalone"], "inherited_features": ["top_heng_kangjian", "bei_frame_ratio"], "reduction_rule": "preserve top heng+pie of 頁 and apply 貝->贝 inner reduction"},
        {"trad": "風", "simp": "风", "slots": ["surround", "standalone"], "inherited_features": ["ji_frame_sweep", "inner_cross_angle"], "reduction_rule": "preserve outer 几 sweep of 風 verbatim, replace inner 虫 with crisp pie+dian cross"},
        {"trad": "食", "simp": "饣", "slots": ["left"], "inherited_features": ["pie_sweep", "zhe_gou_crispness"], "reduction_rule": "preserve top pie of 食 and condense lower 良 into heng_gou + shu_ti"},
        {"trad": "見", "simp": "见", "slots": ["right", "standalone"], "inherited_features": ["wan_gou_sweep", "outer_frame_ratio"], "reduction_rule": "apply 目->门-frame reduction while preserving bottom pie + shu_wan_gou verbatim"},
        {"trad": "韋", "simp": "韦", "slots": ["right", "standalone"], "inherited_features": ["kangjian_deg", "shu_spine"], "reduction_rule": "collapse upper/lower boxes of 韋 into dual horizontals + heng_zhe_gou + central shu"},
        {"trad": "魚", "simp": "鱼", "slots": ["left", "right", "standalone"], "inherited_features": ["top_dao_angle", "tian_box_ratio", "bottom_heng_kangjian"], "reduction_rule": "preserve top ⺈ + 田 of 魚 verbatim, collapse 4 bottom dots into single heng"},
    ]

    return {
        "schema_version": "mogu-os/layer0/1.0",
        "ids_source": "registry/reference/babelstone_ids.txt",
        "calligraphic_variants": variants,
        "trad_to_simp_radicals": trad_to_simp,
    }


def harvest_subcharacters(chars, ids_map, trad_to_simp_map, eval_pool_ids):
    """
    Sub-Character Harvesting:
    Given a small set of verbatim manuscript characters, harvest all component radicals + slots,
    apply cross-position transfer rules (e.g. standalone 木 -> left 木) & Trad->Simp radical rules,
    and measure exact unseen-character coverage across eval_pool_ids (common 10k / full CJK).
    """
    harvested = defaultdict(lambda: {"slots": set(), "sources": []})
    for ch in chars:
        harvested[ch]["slots"].add("standalone")
        harvested[ch]["sources"].append(ch)
        if ch in ids_map:
            for comp, slot in parse_ids_components(ids_map[ch]):
                harvested[comp]["slots"].add(slot)
                if ch not in harvested[comp]["sources"]:
                    harvested[comp]["sources"].append(ch)

    # Cross-position transfer: any standalone radical with known side/top/bottom transform transfers automatically
    transfer_defaults = {
        "木": [("left", 0.42, 0.96, +2.5, True), ("bottom", 0.92, 0.48, 0.0, False)],
        "火": [("left", 0.40, 0.92, +2.0, True), ("bottom", 0.90, 0.46, 0.0, False)],
        "土": [("left", 0.40, 0.88, +3.0, True), ("bottom", 0.94, 0.45, 0.0, False)],
        "王": [("left", 0.40, 0.90, +3.0, True)],
        "日": [("left", 0.38, 0.82, +2.0, False), ("top", 0.72, 0.36, 0.0, False)],
        "月": [("left", 0.38, 0.94, +1.5, False), ("bottom", 0.65, 0.50, 0.0, False)],
        "口": [("left", 0.36, 0.52, +2.0, False), ("bottom", 0.55, 0.36, 0.0, False)],
        "人": [("left", 0.36, 0.94, +1.5, False), ("top", 0.88, 0.38, 0.0, False)],
        "女": [("left", 0.42, 0.92, +2.5, True), ("bottom", 0.88, 0.48, 0.0, False)],
        "水": [("left", 0.34, 0.92, +2.0, False)],
        "手": [("left", 0.38, 0.94, +2.5, False)],
        "心": [("left", 0.34, 0.90, +1.5, False), ("bottom", 0.86, 0.36, 0.0, False)],
        "山": [("left", 0.38, 0.72, +2.0, False), ("top", 0.78, 0.32, 0.0, False)],
        "石": [("left", 0.42, 0.86, +2.0, False)],
        "禾": [("left", 0.42, 0.95, +2.5, True)],
        "竹": [("top", 0.92, 0.34, 0.0, False)],
    }

    # Expand harvested radical set with Trad->Simp derived radicals
    derived_simp = set()
    for trad, simp in trad_to_simp_map.items():
        if trad in harvested:
            derived_simp.add(simp)

    all_radicals = set(harvested.keys()) | derived_simp
    verbatim_set = set(chars)

    # Evaluate coverage on eval_pool_ids (common CJK characters with IDS decomposition)
    full_synth = 0
    partial_synth = 0
    sample_synthesized = []
    for ch, ids_str in eval_pool_ids.items():
        if ch in verbatim_set:
            continue
        has_unencoded = "{" in ids_str
        comps = [c for c, _ in parse_ids_components(ids_str)]
        if not comps:
            continue
        hits = sum(1 for c in comps if c in all_radicals)
        if hits == len(comps) and not has_unencoded:
            full_synth += 1
            if len(sample_synthesized) < 20:
                sample_synthesized.append(ch)
        elif hits >= 1:
            partial_synth += 1

    radical_entries = []
    for rad, info in sorted(harvested.items(), key=lambda kv: (-len(kv[1]["sources"]), kv[0])):
        slots = sorted(info["slots"])
        transfers = []
        if rad in transfer_defaults:
            for t_slot, sx, sy, dk, tuck in transfer_defaults[rad]:
                if t_slot not in info["slots"]:
                    transfers.append({
                        "target_slot": t_slot,
                        "scale_x": sx, "scale_y": sy,
                        "kangjian_delta_deg": dk,
                        "last_stroke_tuck": tuck,
                    })
        radical_entries.append({
            "radical": rad,
            "slot": slots[0],
            "observed_slots": slots,
            "source_chars": info["sources"][:8],
            "confidence": round(min(1.0, 0.65 + 0.1 * len(info["sources"])), 2),
            "transfer_targets": transfers,
        })

    return {
        "verbatim_count": len(verbatim_set),
        "harvested_unique_radicals": len(harvested),
        "derived_simp_radicals": sorted(derived_simp),
        "eval_pool_size": len(eval_pool_ids),
        "full_radical_coverage_unseen": full_synth,
        "partial_radical_coverage_unseen": partial_synth,
        "amplification_ratio_partial": round((len(verbatim_set) + full_synth + partial_synth) / max(1, len(verbatim_set)), 1),
        "sample_fully_synthesizable": sample_synthesized,
        "harvested_radicals": radical_entries[:120],  # compact top-120 for clean repo JSON
    }


def main():
    for d in ["layer0", "layer1/bases", "layer1/calligraphers", "layer2/harvested", "overrides"]:
        (OS_DIR / d).mkdir(parents=True, exist_ok=True)

    ids_map = load_ids_map()
    print(f"Loaded BabelStone Unicode 16.0 IDS: {len(ids_map):,} entries")

    # Build a 10,000-char common CJK evaluation pool (CJK Unified Ideographs U+4E00..U+9FFF with IDS)
    common_cjk = {ch: ids_map[ch] for ch in ids_map if 0x4E00 <= ord(ch) <= 0x9FFF}
    # Take first 10,000 standard CJK entries for consistent benchmark
    eval_10k = dict(list(common_cjk.items())[:10000])

    # 1. Layer 0
    l0 = build_layer0_variants()
    (OS_DIR / "layer0/calligraphic_variants.json").write_text(json.dumps(l0, ensure_ascii=False, indent=2), encoding="utf-8")
    t2s_map = {x["trad"]: x["simp"] for x in l0["trad_to_simp_radicals"]}

    # 2. Layer 1 — 6 Historical Heritage Bases
    bases = [
        ("tang_ou_kai", "唐楷 · 欧体险峻基座", "Tang", "kai", 0.88, 0.52, -3.5, {"辶": "chuo_stele_2dot", "艹": "cao_4stroke_stele", "門": "men_kai_sym"}),
        ("tang_chu_slender", "唐楷 · 褚薛瘦硬基座", "Tang", "shoujin", 0.86, 0.50, -5.8, {"辶": "chuo_shoujin_crisp", "艹": "cao_3stroke_kai", "心": "xin_kai_level"}),
        ("song_shangyi_running", "北宋 · 尚意行楷基座", "Song", "running", 0.96, 0.60, -4.2, {"辶": "chuo_running_s", "艹": "cao_2stroke_run", "門": "men_run_bridge", "心": "xin_tie_elevated"}),
        ("han_caoquan_clerical", "东汉 · 秀逸汉隶基座", "Han", "clerical", 1.18, 0.64, -0.5, {"艹": "cao_4stroke_stele"}),
        ("preqin_seal", "先秦 · 石鼓大篆基座", "Pre-Qin", "seal", 0.78, 0.58, 0.0, {}),
        ("tang_sun_cursive", "初唐 · 书谱今草基座", "Tang", "cursive", 0.84, 0.62, -6.0, {"辶": "chuo_running_s"}),
    ]
    for bid, name, era, fam, ar, zg, kj, binds in bases:
        bobj = {
            "schema_version": "mogu-os/layer1/1.0",
            "dna_id": f"base/{bid}",
            "kind": "historical_base",
            "display_name": name,
            "era": era,
            "script_family": fam,
            "inherits_base": None,
            "structure": {
                "aspect_ratio_mean": ar,
                "aspect_ratio_std": 0.12,
                "zhonggong_ratio": zg,
                "kangjian_deg_mean": kj,
                "kangjian_curve": {"top_deg": round(kj - 0.8, 2), "mid_deg": kj, "bottom_deg": round(kj * 0.5, 2)},
                "interlock_bias": {"lr_tuck_ratio": 0.08 if fam in ("kai", "shoujin") else 0.04, "tb_tuck_ratio": 0.06},
            },
            "stroke_prototypes": {},
            "topology_bindings": binds,
            "harmonization": {
                "verbatim_taming": {"center_pull": 0.85, "optical_size_align": 0.80, "density_equalize": 0.75},
                "inferred_jitter": {"centroid_jitter_u": 8.0, "slant_jitter_deg": 0.8, "pressure_variance": 0.06},
            },
        }
        (OS_DIR / f"layer1/bases/{bid}.json").write_text(json.dumps(bobj, ensure_ascii=False, indent=2), encoding="utf-8")

    # 3. Layer 1 Calligrapher DNA packages + Layer 2 Sub-Character Harvesting (including scarce-sample benchmarks!)
    calligraphers = [
        ("huizong_shoujin_full", "宋徽宗 · 瘦金全库", "Northern Song", "shoujin", "base/tang_chu_slender",
         [CORPUS / "mogu_shoujin_qianziwen_1000.jsonl", CORPUS / "mogu_shoujin_nongfang_40.jsonl"]),
        ("huizong_nongfang_scarce40", "宋徽宗 · 秾芳诗卷（40字极小样本）", "Northern Song", "shoujin", "base/tang_chu_slender",
         [CORPUS / "mogu_shoujin_nongfang_40.jsonl"]),
        ("ouyangxun_jiuchenggong", "欧阳询 · 九成宫（54字样本）", "Tang", "kai", "base/tang_ou_kai",
         [CORPUS / "mogu_kai_jiuchenggong_54.jsonl"]),
        ("sushi_hanshi", "苏轼 · 寒食帖（46字样本）", "Northern Song", "running", "base/song_shangyi_running",
         [CORPUS / "mogu_running_hanshi_46.jsonl"]),
        ("caoquan_clerical", "东汉 · 曹全碑（48字样本）", "Eastern Han", "clerical", "base/han_caoquan_clerical",
         [CORPUS / "mogu_clerical_caoquan_48.jsonl"]),
        ("zhaozhiqian_clerical_pilot8", "赵之谦 · 隶书（8字超稀缺样本）", "Qing", "clerical", "base/han_caoquan_clerical",
         [CORPUS / "zhaozhiqian_clerical8_pilot.jsonl"]),
    ]

    summary_rows = []
    for cid, name, era, fam, base_id, jpaths in calligraphers:
        m = extract_dna_metrics(jpaths)
        N = m["verbatim_count"]
        lam = round(N / (N + 80.0), 3)  # Bayesian shrinkage toward inherited historical base
        dna = {
            "schema_version": "mogu-os/layer1/1.0",
            "dna_id": f"calligrapher/{cid}",
            "kind": "calligrapher_dna",
            "display_name": name,
            "era": era,
            "script_family": fam,
            "inherits_base": base_id,
            "sample_stats": {
                "verbatim_glyph_count": N,
                "residual_shrinkage_lambda": lam,
                "source_corpora": [p.name for p in jpaths],
            },
            "structure": {
                "aspect_ratio_mean": m["aspect_ratio_mean"],
                "aspect_ratio_std": m["aspect_ratio_std"],
                "zhonggong_ratio": m["zhonggong_ratio"],
                "kangjian_deg_mean": m["kangjian_deg_mean"],
                "kangjian_curve": m["kangjian_curve"],
                "interlock_bias": {"lr_tuck_ratio": 0.10 if fam == "shoujin" else 0.06, "tb_tuck_ratio": 0.07},
            },
            "stroke_prototypes": m["stroke_prototypes"],
            "topology_bindings": {"辶": "chuo_shoujin_crisp" if fam == "shoujin" else ("chuo_running_s" if fam == "running" else "chuo_stele_2dot")},
            "harmonization": {
                "verbatim_taming": {"center_pull": 0.88, "optical_size_align": 0.85, "density_equalize": 0.80},
                "inferred_jitter": {"centroid_jitter_u": 10.0 if fam == "running" else 6.0, "slant_jitter_deg": 1.2 if fam == "running" else 0.6, "pressure_variance": 0.08},
            },
        }
        (OS_DIR / f"layer1/calligraphers/{cid}.json").write_text(json.dumps(dna, ensure_ascii=False, indent=2), encoding="utf-8")

        # Sub-character radical harvesting
        harv = harvest_subcharacters(m["chars"], ids_map, t2s_map, eval_10k)
        harv_doc = {
            "schema_version": "mogu-os/layer2/1.0",
            "calligrapher_dna_id": f"calligrapher/{cid}",
            **harv,
        }
        (OS_DIR / f"layer2/harvested/{cid}.json").write_text(json.dumps(harv_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        summary_rows.append((cid, N, lam, harv["harvested_unique_radicals"], harv["full_radical_coverage_unseen"], harv["partial_radical_coverage_unseen"], m["kangjian_deg_mean"], m["aspect_ratio_mean"]))

    # 4. Lossless Semantic Delta Overrides example (Huizong Shoujin)
    delta = {
        "schema_version": "mogu-os/layer2/1.0",
        "calligrapher_dna_id": "calligrapher/huizong_shoujin_full",
        "delta_overrides": [
            {
                "char": "之",
                "note": "首点居中略高、平捺一波三折伸展至右缘",
                "ops": [
                    {"op": "shift_component", "target": "stroke:0", "params": {"dx_u": 12, "dy_u": -18}},
                    {"op": "tweak_pressure", "target": "stroke:2", "params": {"exit_flare": 1.18}},
                ],
            },
            {
                "char": "為",
                "note": "四点底紧凑收敛并强化外折钩张力",
                "ops": [
                    {"op": "scale_component", "target": "bottom", "params": {"scale_x": 0.90, "scale_y": 0.88}},
                    {"op": "adjust_kangjian", "target": "stroke:4", "params": {"delta_deg": -2.0}},
                ],
            },
            {
                "char": "風",
                "note": "外几字框舒展，内部虫字略微上提避让右钩",
                "ops": [
                    {"op": "scale_component", "target": "inner", "params": {"scale_x": 0.86, "scale_y": 0.86}},
                    {"op": "shift_component", "target": "inner", "params": {"dx_u": -14, "dy_u": -20}},
                ],
            },
            {
                "char": "柏",
                "note": "木字旁收窄抗肩，白字底横严密封口",
                "ops": [
                    {"op": "scale_component", "target": "left", "params": {"scale_x": 0.92, "scale_y": 1.0}},
                    {"op": "adjust_kangjian", "target": "left", "params": {"delta_deg": -1.5}},
                ],
            },
        ],
    }
    (OS_DIR / "overrides/huizong_shoujin.delta.json").write_text(json.dumps(delta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== MOGU CALLIGRAPHY OS — LIVE BOOTSTRAP SUMMARY (10,000 CJK BENCHMARK) ===")
    for cid, N, lam, rads, full_s, part_s, kj, ar in summary_rows:
        print(f"  {cid:30s} N={N:4d} lambda={lam:.3f} radicals={rads:4d} full_unseen={full_s:4d} partial_unseen={part_s:4d} kangjian={kj:+5.1f}° AR={ar:.2f}")


if __name__ == "__main__":
    main()
