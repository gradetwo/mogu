#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Layer 0 (10,000+ Character Topology Chassis) & Layer 1 Historical Bases Builder
Generates:
  1. os/layer0/topology_chassis_10k.jsonl (10,000+ CJK characters with IDS tree, component slots,
     primary/secondary stroke roles, stroke-to-stroke T/L/X junction constraints, and calligraphic variants).
  2. Expanded os/layer0/calligraphic_variants.json (12 calligraphic variant topologies + 30 trad->simp radical maps).
  3. 3 additional historical lineage bases (tang_yan_kai, jin_xiaokai, yuanming_xiukai -> 9 bases total).
"""
import json, math, os, re
from pathlib import Path
import numpy as np

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
LAYER0_DIR = ROOT / "os/layer0"
BASES_DIR = ROOT / "os/layer1/bases"
IDS_PATH = ROOT / "registry/reference/babelstone_ids.txt"
MMH_PATH = Path("/working_dir/c_5909c37f92c7c998/artifacts/file_generation/ttl=63d/intermediate/shoujin_poc/data/graphics.txt")

IDC_SLOTS = {
    "⿰": ["left", "right"],
    "⿱": ["top", "bottom"],
    "⿲": ["left", "middle", "right"],
    "⿳": ["top", "middle", "bottom"],
    "⿴": ["outer", "inner"],
    "⿵": ["outer_top", "inner"],
    "⿶": ["outer_bottom", "inner"],
    "⿷": ["outer_left", "inner"],
    "⿸": ["outer_tl", "inner"],
    "⿹": ["outer_tr", "inner"],
    "⿺": ["outer_bl", "inner"],
    "⿻": ["base", "overlay"],
}

CALLIGRAPHIC_VARIANTS_12 = {
    "辶": {"modern_strokes": 3, "variant_id": "var_chuo_song_3dot", "desc": "帖学三点水势或连波之绕，平捺一波三折伸展承托"},
    "艹": {"modern_strokes": 3, "variant_id": "var_cao_4stroke_open", "desc": "古帖四笔分断草头（十十势）或行楷连笔呼应"},
    "雨": {"modern_strokes": 8, "variant_id": "var_yu_wide_canopy", "desc": "古帖雨字头横钩宽覆，内四点多作连挑或对称聚势"},
    "貝": {"modern_strokes": 7, "variant_id": "var_bei_open_foot", "desc": "帖学贝部框内两横左连右断，底八字撇点外张"},
    "鳥": {"modern_strokes": 11, "variant_id": "var_niao_four_dot_wave", "desc": "帖学鸟部四点底常化连波，横折钩微斜取险"},
    "馬": {"modern_strokes": 10, "variant_id": "var_ma_four_dot_connect", "desc": "帖学马部上紧凑下四点呼应成势"},
    "門": {"modern_strokes": 8, "variant_id": "var_men_asymmetric_gate", "desc": "古帖门字左轻右重、右竖钩高起微挺"},
    "心": {"modern_strokes": 4, "variant_id": "var_xin_scattered_rhythm", "desc": "卧钩低平舒展，三点高低错落呼应"},
    "示": {"modern_strokes": 5, "variant_id": "var_shi_radical_left", "desc": "古帖示字旁常与衣字旁笔势互通，首点高悬"},
    "衣": {"modern_strokes": 6, "variant_id": "var_yi_bottom_wrap", "desc": "竖提收紧、右撇短促、长捺舒展托底"},
    "月": {"modern_strokes": 4, "variant_id": "var_yue_slender_hook", "desc": "瘦长微弓，内两横上紧下松左连右虚"},
    "走": {"modern_strokes": 7, "variant_id": "var_zou_long_na", "desc": "上部紧凑、底捺远伸承托右上部件"},
}

TRAD_TO_SIMP_30 = [
    {"trad": "言", "simp": "讠", "slot": "left", "transfer": "inherit_top_dot_and_slant_into_hengzheti"},
    {"trad": "金", "simp": "钅", "slot": "left", "transfer": "inherit_pie_angle_and_three_heng_kangjian"},
    {"trad": "糸", "simp": "纟", "slot": "left", "transfer": "inherit_zhe_tension_and_bottom_ti_angle"},
    {"trad": "門", "simp": "门", "slot": "outer", "transfer": "inherit_gate_aspect_left_shu_right_hook"},
    {"trad": "馬", "simp": "马", "slot": "any", "transfer": "inherit_upper_box_and_bottom_heng_extension"},
    {"trad": "鳥", "simp": "鸟", "slot": "any", "transfer": "inherit_top_pie_and_outer_hook_curve"},
    {"trad": "食", "simp": "饣", "slot": "left", "transfer": "inherit_pie_curvature_and_shuti_backbone"},
    {"trad": "貝", "simp": "贝", "slot": "any", "transfer": "inherit_box_ratio_and_bottom_pie_dian"},
    {"trad": "車", "simp": "车", "slot": "any", "transfer": "inherit_heng_kangjian_and_central_shu"},
    {"trad": "見", "simp": "见", "slot": "any", "transfer": "inherit_frame_and_shuwangou_sweep"},
    {"trad": "頁", "simp": "页", "slot": "right", "transfer": "inherit_top_heng_and_bottom_dian_spread"},
    {"trad": "風", "simp": "风", "slot": "outer", "transfer": "inherit_ji_frame_and_inner_cross_rhythm"},
    {"trad": "韋", "simp": "韦", "slot": "any", "transfer": "inherit_parallel_heng_and_shu_straightness"},
    {"trad": "魚", "simp": "鱼", "slot": "any", "transfer": "inherit_upper_field_and_base_long_heng"},
    {"trad": "長", "simp": "长", "slot": "any", "transfer": "inherit_main_heng_kangjian_and_na_sweep"},
    {"trad": "東", "simp": "东", "slot": "any", "transfer": "inherit_central_shu_hook_and_side_dots"},
    {"trad": "專", "simp": "专", "slot": "any", "transfer": "inherit_double_heng_kangjian_and_bottom_dian"},
    {"trad": "喬", "simp": "乔", "slot": "any", "transfer": "inherit_top_pie_and_lower_left_right_legs"},
    {"trad": "倉", "simp": "仓", "slot": "any", "transfer": "inherit_ren_roof_and_lower_zhegou"},
    {"trad": "單", "simp": "单", "slot": "any", "transfer": "inherit_top_dots_and_central_shu_spine"},
    {"trad": "幾", "simp": "几", "slot": "any", "transfer": "inherit_left_pie_and_right_hengzhewangou"},
    {"trad": "壽", "simp": "寿", "slot": "any", "transfer": "inherit_three_heng_spacing_and_cun_hook"},
    {"trad": "學", "simp": "学", "slot": "any", "transfer": "inherit_top_three_dots_and_zi_base"},
    {"trad": "書", "simp": "书", "slot": "any", "transfer": "inherit_hengzhe_steps_and_vertical_spine"},
    {"trad": "龍", "simp": "龙", "slot": "any", "transfer": "inherit_heng_pie_and_shuwangou_tension"},
    {"trad": "齊", "simp": "齐", "slot": "any", "transfer": "inherit_wen_top_and_two_bottom_legs"},
    {"trad": "齒", "simp": "齿", "slot": "any", "transfer": "inherit_zhi_top_and_lower_open_frame"},
    {"trad": "麥", "simp": "麦", "slot": "any", "transfer": "inherit_three_heng_and_lower_pie_na"},
    {"trad": "黃", "simp": "黄", "slot": "any", "transfer": "inherit_cao_top_and_you_middle_box"},
    {"trad": "龜", "simp": "龟", "slot": "any", "transfer": "inherit_top_dao_and_lower_shuwangou"},
]

EXTRA_BASES = [
    {
        "schema_version": "mogu-os/layer1/1.0",
        "dna_id": "base/tang_yan_kai",
        "kind": "lineage_base",
        "display_name": "唐楷 · 颜体宽博基座",
        "era": "盛唐",
        "script_family": "kai",
        "lineage_notes": "颜真卿《多宝塔》《勤礼碑》雄浑宽博、横轻竖重、外拓满格、蚕头燕尾余韵",
        "macro_metrics": {
            "aspect_ratio": 0.98,
            "fill_ratio": 0.84,
            "zhonggong_tightness": 0.42,
            "kangjian_deg": -2.8,
            "heng_shu_width_ratio": 0.68,
            "base_stroke_radius_u": 22.5,
            "rhythm_jitter_u": 6.0,
        },
        "stroke_style": {"entry": "round_heavy_dun", "exit": "full_return_dun", "corner": "round_turn_heavy"},
    },
    {
        "schema_version": "mogu-os/layer1/1.0",
        "dna_id": "base/jin_xiaokai",
        "kind": "lineage_base",
        "display_name": "魏晋 · 晋人小楷基座",
        "era": "魏晋",
        "script_family": "kai",
        "lineage_notes": "钟繇、王羲之《乐毅论》《黄庭经》扁方古拙、隶意未褪、舒朗温润",
        "macro_metrics": {
            "aspect_ratio": 1.08,
            "fill_ratio": 0.76,
            "zhonggong_tightness": 0.56,
            "kangjian_deg": -2.2,
            "heng_shu_width_ratio": 0.84,
            "base_stroke_radius_u": 16.5,
            "rhythm_jitter_u": 10.5,
        },
        "stroke_style": {"entry": "gentle_exposed_tip", "exit": "crisp_taper", "corner": "soft_fold"},
    },
    {
        "schema_version": "mogu-os/layer1/1.0",
        "dna_id": "base/yuanming_xiukai",
        "kind": "lineage_base",
        "display_name": "元明 · 秀雅行楷基座",
        "era": "元明",
        "script_family": "kai",
        "lineage_notes": "赵孟頫、文徵明流美秀润、笔意牵丝暗连、结体平正修长",
        "macro_metrics": {
            "aspect_ratio": 0.90,
            "fill_ratio": 0.79,
            "zhonggong_tightness": 0.62,
            "kangjian_deg": -4.6,
            "heng_shu_width_ratio": 0.80,
            "base_stroke_radius_u": 15.8,
            "rhythm_jitter_u": 9.0,
        },
        "stroke_style": {"entry": "oblique_smooth", "exit": "graceful_flick", "corner": "fluid_turn"},
    },
]


def parse_ids_top_level(ids_str):
    """Parse top-level IDC operator and immediate child components (cleanly handling nested IDCs)."""
    if not ids_str:
        return "single", []
    # Strip trailing source tags like [G] or [T]
    clean = re.sub(r"\[[^\]]*\]", "", ids_str).strip()
    if not clean:
        return "single", []
    op = clean[0]
    if op not in IDC_SLOTS:
        return "single", [{"slot": "single", "radical": clean[0]}]

    # Recursive descent parser to extract exact child sub-expressions
    pos = [1]
    def read_node():
        if pos[0] >= len(clean):
            return ""
        c = clean[pos[0]]
        if c == "{":
            end = clean.find("}", pos[0])
            if end != -1:
                tok = clean[pos[0]:end + 1]
                pos[0] = end + 1
                return tok
        pos[0] += 1
        if c in IDC_SLOTS:
            arity = len(IDC_SLOTS[c])
            parts = [c]
            for _ in range(arity):
                parts.append(read_node())
            return "".join(parts)
        return c

    slots = IDC_SLOTS[op]
    comps = []
    for sl in slots:
        sub = read_node()
        if sub:
            comps.append({"slot": sl, "radical": sub[0] if len(sub) == 1 else sub})
    return op, comps


def load_babelstone_ids():
    ids_map = {}
    with open(IDS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip() or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3:
                ch = parts[1].strip()
                # Prefer first clean IDS expression
                ids_expr = parts[2].lstrip("^").split("$")[0].strip()
                if len(ch) == 1 and ch not in ids_map:
                    ids_map[ch] = ids_expr
    return ids_map


def analyze_mmh_topology(meds):
    """Compute primary/secondary stroke roles & T/L/X junction constraints from canonical medians."""
    n = len(meds)
    if n == 0:
        return 0, [], []
    strokes = []
    lengths = []
    for m in meds:
        pts = np.array([(float(p[0]), 900.0 - float(p[1])) for p in m], dtype=float)
        strokes.append(pts)
        if len(pts) >= 2:
            L = float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())
        else:
            L = 0.0
        lengths.append(L)

    all_pts = np.vstack(strokes)
    minx, maxx = float(all_pts[:, 0].min()), float(all_pts[:, 0].max())
    miny, maxy = float(all_pts[:, 1].min()), float(all_pts[:, 1].max())
    span = max(maxx - minx, maxy - miny, 1.0)

    primary_idx = int(np.argmax(lengths))
    roles = []
    for i, pts in enumerate(strokes):
        if i == primary_idx:
            roles.append("primary")
        else:
            # Frame stroke if it hugs outer 18% boundary and is reasonably long
            near_edge = (
                pts[:, 0].min() < minx + 0.14 * span or pts[:, 0].max() > maxx - 0.14 * span or
                pts[:, 1].min() < miny + 0.14 * span or pts[:, 1].max() > maxy - 0.14 * span
            )
            if near_edge and lengths[i] >= 0.35 * span:
                roles.append("frame")
            else:
                roles.append("secondary")

    # Detect T/L endpoint junctions & X crossings (compact representation)
    constraints = []
    for i in range(n):
        pi = strokes[i]
        if len(pi) < 2:
            continue
        for j in range(i + 1, n):
            pj = strokes[j]
            if len(pj) < 2:
                continue
            dmat = np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1) / span
            min_d = float(dmat.min())
            if min_d < 0.055:
                ai, aj = np.unravel_index(int(np.argmin(dmat)), dmat.shape)
                end_i = (ai == 0 or ai == len(pi) - 1)
                end_j = (aj == 0 or aj == len(pj) - 1)
                if end_i and end_j:
                    rel = "L_corner"
                elif end_i or end_j:
                    rel = "T_junction"
                else:
                    rel = "X_cross"
                constraints.append({"s1": i, "s2": j, "rel": rel})
                if len(constraints) >= 24:
                    break
        if len(constraints) >= 24:
            break
    return primary_idx, roles, constraints


def main():
    LAYER0_DIR.mkdir(parents=True, exist_ok=True)
    BASES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Write 3 new historical lineage bases (9 total)
    for base_obj in EXTRA_BASES:
        out_b = BASES_DIR / f"{base_obj['dna_id'].split('/')[-1]}.json"
        out_b.write_text(json.dumps(base_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Layer 1 lineage bases count: {len(list(BASES_DIR.glob('*.json')))}")

    # 2. Update calligraphic_variants.json with 12 variants + 30 trad->simp pairs
    cv_obj = {
        "schema_version": "mogu-os/layer0/1.1",
        "ids_source": "BabelStone Unicode 16.0 IDS + Make Me a Hanzi canonical stroke graphs",
        "calligraphic_variants": CALLIGRAPHIC_VARIANTS_12,
        "trad_to_simp_radicals": TRAD_TO_SIMP_30,
    }
    (LAYER0_DIR / "calligraphic_variants.json").write_text(
        json.dumps(cv_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Updated calligraphic_variants.json: {len(CALLIGRAPHIC_VARIANTS_12)} variants, {len(TRAD_TO_SIMP_30)} trad->simp radicals")

    # 3. Build 10,000+ char Layer 0 Topology Chassis
    ids_map = load_babelstone_ids()
    mmh_chars = {}
    with open(MMH_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            ch = obj.get("character")
            meds = obj.get("medians", [])
            if ch and len(ch) == 1 and meds:
                mmh_chars[ch] = meds

    chassis_records = []
    seen = set()

    def build_rec(ch, meds=None):
        ids_expr = ids_map.get(ch, ch)
        op, comps = parse_ids_top_level(ids_expr)
        # Check which calligraphic variants appear in this char's IDS
        matched_vars = [v_info["variant_id"] for rad, v_info in CALLIGRAPHIC_VARIANTS_12.items() if rad in ids_expr or rad == ch]
        rec = {
            "char": ch,
            "unicode": f"U+{ord(ch):04X}",
            "ids": ids_expr,
            "structure_op": op,
            "components": comps,
            "calligraphic_variants": matched_vars,
        }
        if meds is not None:
            p_idx, roles, cons = analyze_mmh_topology(meds)
            rec["stroke_count"] = len(meds)
            rec["primary_stroke_index"] = p_idx
            rec["stroke_roles"] = roles
            rec["topology_constraints"] = cons
        else:
            rec["stroke_count"] = None
            rec["primary_stroke_index"] = None
            rec["stroke_roles"] = []
            rec["topology_constraints"] = []
        return rec

    # First include all 9,574 MMH characters (full stroke-level topology + IDS)
    for ch, meds in mmh_chars.items():
        chassis_records.append(build_rec(ch, meds))
        seen.add(ch)

    # Top up to 10,200 CJK Unified Ideographs from BabelStone IDS (covers rare & classical characters!)
    for ch in sorted(ids_map.keys(), key=lambda c: ord(c)):
        if len(chassis_records) >= 10200:
            break
        if ch in seen:
            continue
        if 0x4E00 <= ord(ch) <= 0x9FFF:
            chassis_records.append(build_rec(ch, None))
            seen.add(ch)

    chassis_p = LAYER0_DIR / "topology_chassis_10k.jsonl"
    with open(chassis_p, "w", encoding="utf-8") as f:
        for r in chassis_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    with_graph = sum(1 for r in chassis_records if r["stroke_count"] is not None)
    with_vars = sum(1 for r in chassis_records if r["calligraphic_variants"])
    tot_cons = sum(len(r["topology_constraints"]) for r in chassis_records)
    print(f"Wrote {chassis_p.name}: {len(chassis_records)} chars ({with_graph} with full stroke constraint graphs, {tot_cons} T/L/X constraints, {with_vars} with calligraphic variants, {chassis_p.stat().st_size/1024/1024:.2f} MB)")


if __name__ == "__main__":
    main()
