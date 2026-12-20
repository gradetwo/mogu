#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Sub-Character Radical Harvester & Cross-Slot / Trad->Simp Radical Migrator
Slices ACTUAL stroke sub-skeletons of radicals out of sparse exemplar corpora (e.g. 40-char Nongfang,
48-char Caoquan, 54-char Jiuchenggong, 46-char Hanshi) and stores normalized radical geometries in
os/layer2/radical_banks/<calligrapher>.radicals.json, plus performs:
  1. Cross-slot homologous radical migration (e.g. standalone/bottom 木 -> compressed left 木 with 捺->点).
  2. Trad->Simp radical style transfer (e.g. harvested 言/金/糸/門/馬/鳥 -> style-matched 讠/钅/纟/门/马/鸟).
"""
import json, math, copy
from pathlib import Path
import numpy as np

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
CHASSIS_PATH = ROOT / "os/layer0/topology_chassis_10k.jsonl"
VARIANTS_PATH = ROOT / "os/layer0/calligraphic_variants.json"
BANK_DIR = ROOT / "os/layer2/radical_banks"
CALLIG_DIR = ROOT / "os/layer1/calligraphers"

CORPORA = {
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

# Slot bounding-box split heuristics inside [0, 1] x [0, 1] normalized glyph coordinates
SLOT_BOXES = {
    "⿰": [("left", (0.0, 0.0, 0.44, 1.0)), ("right", (0.38, 0.0, 1.0, 1.0))],
    "⿱": [("top", (0.0, 0.0, 1.0, 0.46)), ("bottom", (0.0, 0.40, 1.0, 1.0))],
    "⿲": [("left", (0.0, 0.0, 0.36, 1.0)), ("middle", (0.30, 0.0, 0.70, 1.0)), ("right", (0.64, 0.0, 1.0, 1.0))],
    "⿳": [("top", (0.0, 0.0, 1.0, 0.36)), ("middle", (0.0, 0.30, 1.0, 0.70)), ("bottom", (0.0, 0.64, 1.0, 1.0))],
    "⿸": [("outer_tl", (0.0, 0.0, 1.0, 1.0)), ("inner", (0.28, 0.28, 1.0, 1.0))],
    "⿵": [("outer_top", (0.0, 0.0, 1.0, 1.0)), ("inner", (0.20, 0.25, 0.80, 1.0))],
    "⿴": [("outer", (0.0, 0.0, 1.0, 1.0)), ("inner", (0.20, 0.20, 0.80, 0.80))],
}


def load_chassis():
    m = {}
    with open(CHASSIS_PATH, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            m[r["char"]] = r
    return m


def normalize_strokes(strokes):
    """Normalize a list of strokes into [0,1]x[0,1] local radical coordinates (preserving r relative to span)."""
    xs = [p["x"] for st in strokes for p in st.get("profile", [])]
    ys = [p["y"] for st in strokes for p in st.get("profile", [])]
    if not xs:
        return None
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    w = max(x1 - x0, 20.0)
    h = max(y1 - y0, 20.0)
    span = max(w, h)
    norm_sts = []
    for st in strokes:
        pr = st.get("profile", [])
        if len(pr) < 2:
            continue
        pts = [
            [
                round((p["x"] - x0) / w, 4),
                round((p["y"] - y0) / h, 4),
                round(float(p.get("r", 15.0)) / 1000.0, 4),
            ]
            for p in pr
        ]
        norm_sts.append({"type": st.get("stroke_type", "heng"), "pts": pts})
    if not norm_sts:
        return None
    return {"aspect": round(w / h, 3), "stroke_count": len(norm_sts), "strokes": norm_sts}


def slice_component_strokes(glyph, chassis_rec, chassis_map):
    """Spatially slice real strokes of `glyph` into its IDS top-level components."""
    sts = glyph.get("strokes", [])
    if not sts:
        return []
    op = chassis_rec.get("structure_op", "single")
    comps = chassis_rec.get("components", [])
    results = []

    # Standalone glyph is itself a valid radical in 'single' slot!
    norm_full = normalize_strokes(sts)
    if norm_full:
        results.append((glyph["char"], "single", norm_full))

    if op not in ("⿰", "⿱") or len(comps) != 2:
        return results

    # Compute normalized stroke centroids inside the glyph's bounding box
    all_x = [p["x"] for st in sts for p in st.get("profile", [])]
    all_y = [p["y"] for st in sts for p in st.get("profile", [])]
    if not all_x:
        return results
    gx0, gx1 = min(all_x), max(all_x)
    gy0, gy1 = min(all_y), max(all_y)
    gw, gh = max(gx1 - gx0, 1.0), max(gy1 - gy0, 1.0)

    # Expected stroke counts from chassis for accurate proportional partitioning
    r0_ch, r1_ch = comps[0]["radical"], comps[1]["radical"]
    def _is_cjk(ch_s):
        if len(ch_s) != 1:
            return False
        cp = ord(ch_s)
        return (0x2E80 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF) or (0x20000 <= cp <= 0x2FFFF)
    if not (_is_cjk(r0_ch) and _is_cjk(r1_ch)):
        return results
    c0_n = chassis_map.get(r0_ch, {}).get("stroke_count")
    c1_n = chassis_map.get(r1_ch, {}).get("stroke_count")

    scored = []
    for idx, st in enumerate(sts):
        pr = st.get("profile", [])
        cx = float(np.mean([p["x"] for p in pr]))
        cy = float(np.mean([p["y"] for p in pr]))
        nx = (cx - gx0) / gw
        ny = (cy - gy0) / gh
        key = nx if op == "⿰" else ny
        scored.append((key, idx, st))

    # Partition by canonical stroke count if available & consistent, else by spatial midpoint
    n_tot = len(sts)
    if c0_n and c1_n and abs((c0_n + c1_n) - n_tot) <= 1 and c0_n < n_tot:
        # Sort by spatial axis (left->right or top->bottom) and split at c0_n
        scored.sort(key=lambda t: t[0])
        part0 = [t[2] for t in scored[:c0_n]]
        part1 = [t[2] for t in scored[c0_n:]]
    else:
        thresh = 0.43 if op == "⿰" else 0.45
        part0 = [t[2] for t in scored if t[0] < thresh]
        part1 = [t[2] for t in scored if t[0] >= thresh]

    # Strict canonical stroke-count quality gate: never harvest cursive/merged/broken partial radicals
    if part0 and len(r0_ch) == 1 and (c0_n is None or len(part0) == c0_n):
        n0 = normalize_strokes(part0)
        if n0:
            results.append((r0_ch, comps[0]["slot"], n0))
    if part1 and len(r1_ch) == 1 and (c1_n is None or len(part1) == c1_n):
        n1 = normalize_strokes(part1)
        if n1:
            results.append((r1_ch, comps[1]["slot"], n1))
    return results


def migrate_radical_slot(rad_ch, src_slot, dst_slot, geom, dna):
    """Cross-slot homologous migration (e.g. standalone/bottom 木 -> compressed left 木 with 捺->点)."""
    new_g = copy.deepcopy(geom)
    kangjian = float(dna.get("macro_metrics", {}).get("kangjian_deg", -4.5))
    tilt_rad = math.radians(kangjian * 0.5)

    if dst_slot == "left":
        # Compress horizontally, apply subtle upward 扛肩 on horizontals, and tuck right-bottom 捺 into 点
        new_g["aspect"] = round(max(0.32, min(0.58, geom["aspect"] * 0.55)), 3)
        for st in new_g["strokes"]:
            pts = st["pts"]
            if st["type"] == "na" and len(pts) >= 4:
                # Shorten right-descending 捺 into tucked calligraphic 点 (e.g. 木/禾/火/米 left radical)
                p0 = pts[0]
                p_end = pts[-1]
                nx = p0[0] + 0.45 * (p_end[0] - p0[0])
                ny = p0[1] + 0.48 * (p_end[1] - p0[1])
                st["pts"] = [
                    [round(p0[0] + (nx - p0[0]) * (k / 5.0), 4),
                     round(p0[1] + (ny - p0[1]) * (k / 5.0), 4),
                     pts[min(len(pts)-1, int(k * len(pts) / 5))][2]]
                    for k in range(6)
                ]
                st["type"] = "dian"
            elif st["type"] == "heng":
                mx = 0.5 * (pts[0][0] + pts[-1][0])
                for p in pts:
                    p[1] = round(max(0.0, min(1.0, p[1] + (p[0] - mx) * math.tan(tilt_rad) * 0.35)), 4)
    elif dst_slot == "top":
        new_g["aspect"] = round(min(2.2, geom["aspect"] * 1.35), 3)
    elif dst_slot == "bottom":
        new_g["aspect"] = round(min(2.1, geom["aspect"] * 1.25), 3)
    new_g["migrated_from_slot"] = src_slot
    return new_g


def harvest_calligrapher(cid, paths, chassis_map, trad_to_simp):
    dna_p = CALLIG_DIR / f"{cid}.json"
    dna = json.loads(dna_p.read_text(encoding="utf-8")) if dna_p.exists() else {}

    # radical_key = f"{rad}@{slot}" -> best extracted geometry
    bank = {}
    exemplar_chars = set()

    for p in paths:
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                ch = g.get("char", "")
                if not ch:
                    continue
                exemplar_chars.add(ch)
                crec = chassis_map.get(ch)
                if not crec:
                    continue
                for rad, slot, geom in slice_component_strokes(g, crec, chassis_map):
                    key = f"{rad}@{slot}"
                    if key not in bank:
                        geom["source_char"] = ch
                        geom["provenance"] = "harvested_exemplar"
                        bank[key] = geom

    # Cross-slot migration: for any radical present in 'single'/'bottom'/'right' but missing 'left',
    # auto-generate migrated '<rad>@left' for classic left-radical candidates!
    left_candidates = set("木氵扌亻口日日月火土王女言金糸禾米石竹足车贝马鸟山石示衣心")
    migrated_cnt = 0
    existing_keys = list(bank.keys())
    rad_slots = {}
    for k in existing_keys:
        r, sl = k.split("@", 1)
        rad_slots.setdefault(r, []).append(sl)

    for r, slots in rad_slots.items():
        if r in left_candidates and "left" not in slots:
            src_slot = "single" if "single" in slots else slots[0]
            m_geom = migrate_radical_slot(r, src_slot, "left", bank[f"{r}@{src_slot}"], dna)
            m_geom["provenance"] = "cross_slot_migrated"
            bank[f"{r}@left"] = m_geom
            migrated_cnt += 1

    # Trad->Simp style transfer tags (record which simplified radicals can inherit real traditional exemplar style)
    derived_simp = []
    for pair in trad_to_simp:
        tr, sp, sl = pair["trad"], pair["simp"], pair["slot"]
        if tr in rad_slots:
            src_sl = sl if sl in rad_slots[tr] else rad_slots[tr][0]
            derived_simp.append({
                "trad": tr, "simp": sp, "slot": sl,
                "source_radical_key": f"{tr}@{src_sl}",
                "source_char": bank[f"{tr}@{src_sl}"].get("source_char", tr),
                "transfer_rule": pair["transfer"],
            })

    out_obj = {
        "schema_version": "mogu-os/radical-bank/1.0",
        "calligrapher_id": cid,
        "exemplar_count": len(exemplar_chars),
        "harvested_radical_slots": len(bank),
        "unique_radicals": len({k.split("@")[0] for k in bank}),
        "cross_slot_migrated_count": migrated_cnt,
        "trad_to_simp_derived_count": len(derived_simp),
        "trad_to_simp_derived": derived_simp,
        "radicals": bank,
    }
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    out_p = BANK_DIR / f"{cid}.radicals.json"
    out_p.write_text(json.dumps(out_obj, ensure_ascii=False), encoding="utf-8")
    return out_obj


def main():
    chassis_map = load_chassis()
    cv = json.loads(VARIANTS_PATH.read_text(encoding="utf-8"))
    t2s = cv.get("trad_to_simp_radicals", [])
    print("=== SUB-CHARACTER RADICAL HARVESTING (REAL STROKE SUB-SKELETONS) ===")
    for cid, paths in CORPORA.items():
        res = harvest_calligrapher(cid, paths, chassis_map, t2s)
        print(
            f"  {cid:30s} exemplars={res['exemplar_count']:4d} -> "
            f"unique_radicals={res['unique_radicals']:4d} (slots={res['harvested_radical_slots']:4d}, "
            f"migrated_left={res['cross_slot_migrated_count']:2d}, trad2simp={res['trad_to_simp_derived_count']:2d})"
        )


if __name__ == "__main__":
    main()
