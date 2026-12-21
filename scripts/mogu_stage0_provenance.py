#!/usr/bin/env python3
"""
Mogu Stage 0 — Source Quality, Provenance & Imitation Bank Gate (No Copyright Tiering)
Replaces copyright-based tiering with quality & style-attribution metadata:
  - source_type: authentic (真迹) | copy_A (高保真临摹) | copy_B (一般临摹) | synthetic (合成)
  - quality_grade: A (production) | B (reference only) | C (quarantined)
  - 5-category script hierarchy: kai | running | cursive | clerical | seal
    (Shoujin is mapped to script_category="kai", substyle="shoujin")

Outputs:
  - registry/provenance_quality_catalog.jsonl
  - registry/provenance_summary.json
  - os/layer2/imitation_bank/copy_A_imitations.json
  - os/layer2/imitation_bank/copy_B_reference_only.json
  - os/layer2/imitation_bank/quarantined_C_grade.json
  - artifacts/visual_qa/stage0_source_and_copy_gate.jpg
"""

import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
REG_DIR = ROOT / "registry"
IMIT_DIR = ROOT / "os" / "layer2" / "imitation_bank"
VIS_DIR = ROOT / "artifacts" / "visual_qa"
IMIT_DIR.mkdir(parents=True, exist_ok=True)
VIS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "scripts"))
import mogu_os_synthesize as syn

# Corpus-level provenance truth table (no copyright tiering; strictly source type & script hierarchy)
CORPUS_PROVENANCE_META = {
    "mogu_shoujin_qianziwen_1000.jsonl": {
        "source_type": "authentic", "script_category": "kai", "substyle": "shoujin",
        "calligrapher": "宋徽宗（赵佶）", "calligrapher_id": "huizong_shoujin_full",
        "work": "楷书千字文（瘦金体）", "medium": "ink_manuscript",
    },
    "mogu_shoujin_nongfang_40.jsonl": {
        "source_type": "authentic", "script_category": "kai", "substyle": "shoujin_large",
        "calligrapher": "宋徽宗（赵佶）", "calligrapher_id": "huizong_nongfang_scarce40",
        "work": "秾芳诗卷", "medium": "ink_manuscript",
    },
    "mogu_shoujin_ids_32.jsonl": {
        "source_type": "synthetic", "script_category": "kai", "substyle": "shoujin",
        "calligrapher": "Mogu IDS 部件合成", "calligrapher_id": "huizong_shoujin_full",
        "work": "瘦金体零样本 IDS 扩字", "medium": "vector_skeleton",
    },
    "mogu_kai_jiuchenggong_54.jsonl": {
        "source_type": "authentic", "script_category": "kai", "substyle": "tang_kai",
        "calligrapher": "欧阳询", "calligrapher_id": "ouyangxun_jiuchenggong",
        "work": "九成宫醴泉铭", "medium": "stone_rubbing",
    },
    "mogu_clerical_caoquan_48.jsonl": {
        "source_type": "authentic", "script_category": "clerical", "substyle": "han_li",
        "calligrapher": "汉隶名碑", "calligrapher_id": "caoquan_clerical",
        "work": "曹全碑", "medium": "stone_rubbing",
    },
    "mogu_clerical_yiying_40.jsonl": {
        "source_type": "authentic", "script_category": "clerical", "substyle": "han_li",
        "calligrapher": "汉隶名碑", "calligrapher_id": "caoquan_clerical",
        "work": "乙瑛碑", "medium": "stone_rubbing",
    },
    "zhaozhiqian_clerical8_pilot.jsonl": {
        "source_type": "authentic", "script_category": "clerical", "substyle": "qing_li",
        "calligrapher": "赵之谦", "calligrapher_id": "zhaozhiqian_clerical_pilot8",
        "work": "赵之谦隶书小样本", "medium": "ink_manuscript",
    },
    "mogu_running_hanshi_46.jsonl": {
        "source_type": "authentic", "script_category": "running", "substyle": "song_xing",
        "calligrapher": "苏轼", "calligrapher_id": "sushi_hanshi",
        "work": "寒食帖", "medium": "ink_manuscript",
    },
    "mogu_running_kuaixue_wangxizhi.jsonl": {
        "source_type": "copy_A", "script_category": "running", "substyle": "jin_xing_tang_tracing",
        "calligrapher": "王羲之（唐双钩廓填摹本）", "calligrapher_id": "wangxizhi_kuaixue",
        "work": "快雪时晴帖（唐摹本）", "medium": "ink_tracing_copy",
    },
    "mogu_running_chibi_zhaomengfu.jsonl": {
        "source_type": "copy_A", "script_category": "running", "substyle": "yuan_xing_retro",
        "calligrapher": "赵孟頫（临晋唐法脉）", "calligrapher_id": "zhaomengfu_chibi",
        "work": "前后赤壁赋", "medium": "ink_manuscript",
    },
    "mogu_seal_lezhilun_72.jsonl": {
        "source_type": "authentic", "script_category": "seal", "substyle": "small_seal",
        "calligrapher": "篆书名刻", "calligrapher_id": "seal_lezhilun",
        "work": "乐志论篆刻", "medium": "stone_rubbing",
    },
    "mogu_seal_shiguwen_50.jsonl": {
        "source_type": "copy_A", "script_category": "seal", "substyle": "wu_changshuo_copy",
        "calligrapher": "吴昌硕（临石鼓文）", "calligrapher_id": "wuchangshuo_shiguwen",
        "work": "临石鼓文", "medium": "ink_copy", "personal_style_prior": 0.08,
    },
    "mogu_cursive_shupu_40.jsonl": {
        "source_type": "authentic", "script_category": "cursive", "substyle": "tang_cao",
        "calligrapher": "孙过庭", "calligrapher_id": "sunguoting_shupu",
        "work": "书谱", "medium": "ink_manuscript",
    },
}


def is_single_cjk(ch):
    return isinstance(ch, str) and len(ch) == 1 and ("\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf")


def normalize_script_category(raw_family):
    if raw_family == "shoujin":
        return "kai", "shoujin"
    if raw_family in ("kai", "running", "cursive", "clerical", "seal"):
        return raw_family, ""
    if raw_family in ("multi_script", "structural_ids"):
        return raw_family, ""
    return "multi_script", raw_family or ""


def classify_registry_source(row):
    """Map legacy registry row into Stage 0 quality/provenance record (no copyright tiering)."""
    cat, substyle = normalize_script_category(row.get("script_family", "multi_script"))
    title = str(row.get("title", ""))
    callig = str(row.get("calligrapher", ""))
    medium = str(row.get("medium", "unknown"))
    combined = f"{title} {callig}"

    # Determine source_type from provenance cues (no copyright logic)
    if "合成" in combined or "IDS" in title or medium == "vector_skeleton":
        source_type = "synthetic"
    elif any(k in combined for k in ("临", "摹", "仿", "双钩", "响拓", "copy", "tracing")):
        # High-fidelity historic tracing / master copy vs general copy
        if any(k in combined for k in ("唐摹", "吴昌硕", "赵孟頫", "冯承素", "褚遂良", "双钩", "神龙")):
            source_type = "copy_A"
        else:
            source_type = "copy_B"
    else:
        source_type = "authentic"

    # Estimate clarity & damage heuristics from medium & format
    fmt = row.get("format", "")
    if fmt == "skeleton":
        clarity, damage = 0.94, 0.04
    elif medium in ("ink_manuscript", "ink_tracing_copy", "ink_copy"):
        clarity, damage = 0.88, 0.08
    elif medium in ("stone_rubbing", "bronze_inscription"):
        clarity, damage = 0.80, 0.16
    elif medium == "oracle_bone":
        clarity, damage = 0.72, 0.24
    elif fmt == "pdf":
        clarity, damage = 0.76, 0.14
    else:
        clarity, damage = 0.78, 0.15

    copy_sim = None
    pollution = None
    if source_type == "copy_A":
        copy_sim, pollution = 0.89, 0.11
    elif source_type == "copy_B":
        copy_sim, pollution = 0.71, 0.29

    defect_tags = []
    if damage > 0.20:
        defect_tags.append("surface_erosion")
    if source_type == "copy_B":
        defect_tags.append("personal_style_drift_risk")
    if source_type == "synthetic":
        defect_tags.append("synthetic_source")

    if source_type == "authentic" and clarity >= 0.75 and damage <= 0.22:
        grade = "A"
        prod_ok = True
        ref_only = False
        gate = "PASS"
    elif source_type == "copy_A" and (copy_sim or 0.0) >= 0.82 and (pollution or 1.0) <= 0.18:
        grade = "A"
        prod_ok = True
        ref_only = False
        gate = "PASS"
    elif source_type == "copy_B" or (clarity >= 0.65 and damage <= 0.28):
        grade = "B"
        prod_ok = False
        ref_only = True
        gate = "PASS"
    else:
        grade = "C"
        prod_ok = False
        ref_only = False
        gate = "QUARANTINE"

    return {
        "id": row.get("id", ""),
        "source_type": source_type,
        "quality_grade": grade,
        "work": title,
        "calligrapher": callig,
        "script_category": cat,
        "substyle": substyle,
        "medium": medium,
        "clarity_score": round(clarity, 3),
        "damage_ratio": round(damage, 3),
        "copy_similarity": copy_sim,
        "personal_pollution": pollution,
        "production_eligible": prod_ok,
        "reference_only": ref_only,
        "visual_gate_status": gate,
        "defect_tags": defect_tags,
    }


def evaluate_glyph_quality(g, meta):
    """Per-glyph Stage 0 quality, damage, and imitation screening."""
    ch = g.get("char", "")
    strokes = g.get("strokes", [])
    defects = []

    if not is_single_cjk(ch):
        defects.append(f"invalid_char_label:{ch}")

    n_st = len(strokes)
    if n_st == 0:
        defects.append("empty_strokes")
        return "C", 0.0, 1.0, None, None, defects

    xs, ys, rs = [], [], []
    short_fragments = 0
    for st in strokes:
        pr = st.get("profile", [])
        if len(pr) < 2:
            short_fragments += 1
            continue
        p_xs = [float(p["x"]) for p in pr]
        p_ys = [float(p["y"]) for p in pr]
        p_rs = [float(p.get("r", 15.0)) for p in pr]
        arc = sum(math.hypot(p_xs[i] - p_xs[i - 1], p_ys[i] - p_ys[i - 1]) for i in range(1, len(p_xs)))
        if arc < 12.0:
            short_fragments += 1
        xs.extend(p_xs)
        ys.extend(p_ys)
        rs.extend(p_rs)

    if not xs:
        defects.append("empty_geometry")
        return "C", 0.0, 1.0, None, None, defects

    w = max(xs) - min(xs)
    h = max(ys) - min(ys)
    r_med = float(np.median(rs))
    r_max = float(np.max(rs))
    frag_ratio = short_fragments / max(1, n_st)

    if max(w, h) < 180 or (n_st >= 3 and (w < 130 or h < 130)):
        defects.append("severely_clipped_bbox")
    if frag_ratio > 0.35:
        defects.append("fragmented_strokes")
    if r_max > 62.0:
        defects.append("ink_blot_radius")

    clarity = max(0.35, min(0.99, 0.96 - 0.35 * frag_ratio - (0.12 if w < 220 or h < 220 else 0.0)))
    damage = min(1.0, 0.04 + 0.45 * frag_ratio + (0.20 if w < 180 or h < 180 else 0.0))

    source_type = meta["source_type"]
    copy_sim = None
    pollution = None
    if source_type in ("copy_A", "copy_B"):
        # Measure structural centering & stroke-width regularity as proxy for imitation fidelity
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        center_err = math.hypot(cx - 500.0, cy - 500.0) / 500.0
        r_cv = float(np.std(rs) / max(1.0, np.mean(rs)))
        aspect = w / max(1.0, h)
        aspect_dev = abs(math.log(max(0.25, min(4.0, aspect))))
        p_prior = float(meta.get("personal_style_prior", 0.0))
        copy_sim = round(max(0.52, min(0.97, 0.96 - p_prior - 0.35 * center_err - 0.20 * max(0.0, r_cv - 0.26) - 0.16 * max(0.0, aspect_dev - 0.30))), 3)
        pollution = round(max(0.03, min(0.48, 1.0 - copy_sim)), 3)
        if copy_sim < 0.84 or pollution > 0.16:
            defects.append("imitation_style_drift")

    if any(d.startswith("invalid_char_label") or d in ("empty_strokes", "empty_geometry", "severely_clipped_bbox") for d in defects):
        return "C", round(clarity, 3), round(damage, 3), copy_sim, pollution, defects
    if source_type in ("copy_A", "copy_B") and (copy_sim is not None and copy_sim < 0.84):
        return "B", round(clarity, 3), round(damage, 3), copy_sim, pollution, defects
    if defects:
        return "B", round(clarity, 3), round(damage, 3), copy_sim, pollution, defects
    return "A", round(clarity, 3), round(damage, 3), copy_sim, pollution, defects


def render_stage0_visual_pack(samples_by_bucket, summary_stats):
    """Render Stage 0 visual inspection pack for Visual Agent hard gate."""
    W = 1600
    tile = 136
    cols = 8
    buckets = [
        ("authentic_A", "Authentic Gold (真迹 A 级 — 准入直出/校准/DNA 提取)", (24, 118, 66)),
        ("copy_A",      "High-Fidelity Copy-A (高保真临摹 A 级 — 视觉通过，准入缺字/部首补丁)", (36, 98, 172)),
        ("copy_B",      "General Copy-B (一般临摹 B 级 — 仅作参考，禁止直接入生产)", (184, 118, 22)),
        ("synthetic",   "Synthetic Marked (合成字标记 — 隔离标注，不混入真迹库)", (118, 66, 168)),
        ("quarantine_C","Quarantined C-Grade (C 级异常/错标/残损 — 视觉门禁隔离)", (186, 42, 42)),
    ]
    header_h = 112
    row_h = 222
    H = header_h + len(buckets) * row_h + 36
    img = Image.new("RGB", (W, H), (247, 244, 236))
    draw = ImageDraw.Draw(img)

    f_title = syn.load_font(26, bold=True)
    f_sub = syn.load_font(15, bold=False)
    f_sec = syn.load_font(17, bold=True)
    f_sm = syn.load_font(12, bold=False)
    f_badge = syn.load_font(12, bold=True)

    draw.rectangle([0, 0, W, header_h], fill=(24, 28, 36))
    draw.text((28, 18), "Mogu Stage 0 Visual Agent Gate — Source Provenance, Quality & Imitation Screening", fill=(248, 244, 234), font=f_title)
    sub = (
        f"No Copyright Tiering | 5-Category Hierarchy (Shoujin -> Kai Substyle) | "
        f"Corpus Glyphs: Authentic-A={summary_stats['authentic_A']}, Copy-A={summary_stats['copy_A']}, "
        f"Copy-B={summary_stats['copy_B']}, Synthetic={summary_stats['synthetic']}, Quarantined-C={summary_stats['quarantine_C']}"
    )
    draw.text((28, 56), sub, fill=(196, 206, 220), font=f_sub)
    draw.text((28, 80), "Gate Rule: C-grade quarantined; Copy-B reference-only; Authentic-A & Copy-A pass to Stage 1-4.", fill=(138, 218, 168), font=f_sub)

    for b_idx, (bkey, btitle, accent) in enumerate(buckets):
        y0 = header_h + b_idx * row_h + 10
        draw.rectangle([20, y0, W - 20, y0 + 28], fill=(236, 231, 220))
        draw.rectangle([20, y0, 28, y0 + 28], fill=accent)
        draw.text((38, y0 + 4), btitle, fill=(30, 30, 34), font=f_sec)

        items = samples_by_bucket.get(bkey, [])[:cols]
        if not items:
            draw.text((40, y0 + 82), "(No items in this bucket)", fill=(120, 120, 120), font=f_sub)
            continue

        gap = 18
        sx = 32
        ty = y0 + 36
        for idx, rec in enumerate(items):
            x = sx + idx * (tile + gap + 34)
            if x + tile + 20 > W:
                break
            g = rec["glyph"]
            t_img = syn.render_glyph_tile(g, size=tile, bg=(255, 253, 248), ink=(22, 20, 18))
            img.paste(t_img, (x, ty))
            draw.rectangle([x, ty, x + tile, ty + tile], outline=accent, width=2)
            # Badge top-right
            badge = f"{rec['quality_grade']} | {rec['script_category']}"
            draw.rectangle([x + 2, ty + 2, x + tile - 2, ty + 20], fill=accent)
            draw.text((x + 6, ty + 3), badge, fill=(255, 255, 255), font=f_badge)

            ch_disp = rec["char"]
            work_short = rec["work"][:7]
            sim_str = f"sim={rec['copy_similarity']:.2f}" if rec["copy_similarity"] is not None else f"clr={rec['clarity_score']:.2f}"
            draw.text((x, ty + tile + 4), f"{ch_disp} · {work_short}", fill=(25, 25, 28), font=f_sm)
            draw.text((x, ty + tile + 19), f"{sim_str}  dmg={rec['damage_ratio']:.2f}", fill=(85, 85, 92), font=f_sm)

    out_p = VIS_DIR / "stage0_source_and_copy_gate.jpg"
    img.save(out_p, quality=92)
    return out_p


def main():
    # 1. Re-classify full 2,673 registry into Stage 0 provenance/quality catalog
    reg_in = REG_DIR / "raw_sources_catalog.jsonl"
    reg_out = REG_DIR / "provenance_quality_catalog.jsonl"
    reg_records = []
    by_source_type = Counter()
    by_grade = Counter()
    by_cat = Counter()
    by_substyle = Counter()

    with reg_in.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            rec = classify_registry_source(row)
            reg_records.append(rec)
            by_source_type[rec["source_type"]] += 1
            by_grade[rec["quality_grade"]] += 1
            by_cat[rec["script_category"]] += 1
            if rec["substyle"]:
                by_substyle[rec["substyle"]] += 1

    with reg_out.open("w", encoding="utf-8") as f:
        for rec in reg_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # 2. Screen all 13 local corpora -> authentic / copy_A / copy_B / synthetic / quarantine_C
    copy_a_bank = defaultdict(list)
    copy_b_bank = defaultdict(list)
    quarantined = []
    samples_by_bucket = defaultdict(list)
    bucket_counts = Counter()

    for fname, meta in CORPUS_PROVENANCE_META.items():
        fp = CORPUS_DIR / fname
        if not fp.exists():
            continue
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                grade, clarity, damage, copy_sim, pollution, defects = evaluate_glyph_quality(g, meta)
                src_type = meta["source_type"]
                # Downgrade copy_A glyph to copy_B if its individual fidelity failed threshold
                if src_type == "copy_A" and grade == "B":
                    src_type = "copy_B"

                rec_meta = {
                    "char": g.get("char", ""),
                    "corpus_file": fname,
                    "calligrapher": meta["calligrapher"],
                    "calligrapher_id": meta["calligrapher_id"],
                    "work": meta["work"],
                    "script_category": meta["script_category"],
                    "substyle": meta["substyle"],
                    "medium": meta["medium"],
                    "source_type": src_type,
                    "quality_grade": grade,
                    "clarity_score": clarity,
                    "damage_ratio": damage,
                    "copy_similarity": copy_sim,
                    "personal_pollution": pollution,
                    "defect_tags": defects,
                    "production_eligible": (grade == "A" and src_type in ("authentic", "copy_A")),
                }

                if grade == "C":
                    bucket = "quarantine_C"
                    quarantined.append(rec_meta)
                elif src_type == "synthetic":
                    bucket = "synthetic"
                elif src_type == "copy_A":
                    bucket = "copy_A"
                    copy_a_bank[meta["script_category"]].append({**rec_meta, "strokes": g.get("strokes", [])})
                elif src_type == "copy_B":
                    bucket = "copy_B"
                    copy_b_bank[meta["script_category"]].append({**rec_meta, "strokes": g.get("strokes", [])})
                else:
                    bucket = "authentic_A"

                bucket_counts[bucket] += 1
                if len(samples_by_bucket[bucket]) < 24:
                    # Prefer diverse corpora in visual pack
                    if sum(1 for x in samples_by_bucket[bucket] if x["corpus_file"] == fname) < 3:
                        samples_by_bucket[bucket].append({**rec_meta, "glyph": g})

    # Write imitation banks & quarantine log
    (IMIT_DIR / "copy_A_imitations.json").write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "source_type": "copy_A",
            "production_eligible": True,
            "total_glyphs": sum(len(v) for v in copy_a_bank.values()),
            "by_category": dict(copy_a_bank),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (IMIT_DIR / "copy_B_reference_only.json").write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "source_type": "copy_B",
            "production_eligible": False,
            "reference_only": True,
            "total_glyphs": sum(len(v) for v in copy_b_bank.values()),
            "by_category": dict(copy_b_bank),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (IMIT_DIR / "quarantined_C_grade.json").write_text(
        json.dumps({
            "schema_version": "1.0.0",
            "quality_grade": "C",
            "production_eligible": False,
            "total_quarantined": len(quarantined),
            "items": quarantined,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    prov_summary = {
        "schema_version": "1.0.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "copyright_tiering_removed": True,
        "script_hierarchy": ["kai", "running", "cursive", "clerical", "seal"],
        "shoujin_mapped_under": "kai/shoujin",
        "registry_total": len(reg_records),
        "registry_by_source_type": dict(by_source_type),
        "registry_by_grade": dict(by_grade),
        "registry_by_script_category": dict(by_cat),
        "corpus_glyphs_screened": sum(bucket_counts.values()),
        "corpus_by_bucket": dict(bucket_counts),
        "imitation_bank_copy_A_count": sum(len(v) for v in copy_a_bank.values()),
        "imitation_bank_copy_B_count": sum(len(v) for v in copy_b_bank.values()),
        "quarantined_C_count": len(quarantined),
    }
    (REG_DIR / "provenance_summary.json").write_text(json.dumps(prov_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    vis_path = render_stage0_visual_pack(samples_by_bucket, bucket_counts)
    print(f"[Stage 0] Screened {len(reg_records)} registry sources & {sum(bucket_counts.values())} corpus glyphs.")
    print(f"[Stage 0] Buckets: {dict(bucket_counts)}")
    print(f"[Stage 0] Copy-A bank: {prov_summary['imitation_bank_copy_A_count']} glyphs | Copy-B ref: {prov_summary['imitation_bank_copy_B_count']} | Quarantined-C: {len(quarantined)}")
    print(f"[Stage 0] Visual inspection pack -> {vis_path}")


if __name__ == "__main__":
    main()
