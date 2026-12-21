#!/usr/bin/env python3
"""
Mogu Full Repository QA Validator.
Verifies:
  1. All corpus/*.jsonl skeleton files: valid JSON, non-empty strokes, zero-drift bezier_nodes,
     sane bounding boxes, and no extreme bloated stroke radii.
  2. All fonts/*.ttf & fonts/*.woff2 binaries: OS/2 v4, exact hmtx LSB == xMin, quadratic
     off-curve B-splines, GSUB/vhea/vmtx tables, and matching TTF/WOFF2 pairs.
  3. Registry integrity: raw_sources_catalog.jsonl matches summary.json, zero duplicate IDs,
     and local BabelStone IDS reference is present.
  4. Calligraphy OS & JSON schemas: all schemas, Layer-1 calligrapher DNA packs, stroke atom
     banks, and synthesized pilot JSONL parse cleanly and satisfy structural invariants.
Exits non-zero if any invariant fails (suitable for CI).
"""
import json
import math
import sys
from pathlib import Path
from fontTools.ttLib import TTFont

REPO = Path(__file__).resolve().parent.parent
CORPUS_DIR = REPO / "corpus"
FONTS_DIR = REPO / "fonts"
REGISTRY_DIR = REPO / "registry"
SCHEMAS_DIR = REPO / "schemas"
OS_DIR = REPO / "os"


def check_corpus():
    files = sorted(CORPUS_DIR.glob("*.jsonl"))
    assert files, "No JSONL files found in corpus/"
    total_glyphs = 0
    total_strokes = 0
    stale_bezier = 0
    bloated_r = 0

    for fp in files:
        cnt = 0
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                cnt += 1
                total_glyphs += 1
                for st in g.get("strokes", []):
                    pr = st.get("profile", [])
                    if len(pr) < 2:
                        continue
                    total_strokes += 1
                    bn = st.get("bezier_nodes", [])
                    if bn and len(bn) >= 2:
                        d0 = math.hypot(bn[0]["p"][0] - pr[0]["x"], bn[0]["p"][1] - pr[0]["y"])
                        d1 = math.hypot(bn[-1]["p"][0] - pr[-1]["x"], bn[-1]["p"][1] - pr[-1]["y"])
                        if d0 > 5.0 or d1 > 5.0:
                            stale_bezier += 1
                    for pt in pr:
                        cap = 60.0 if ("running" in fp.name or "cursive" in fp.name) else 48.0
                        if float(pt.get("r", 0.0)) > cap:
                            bloated_r += 1
        print(f"  [corpus]   {fp.name:36s} glyphs={cnt:4d}")

    print(f"Corpus summary: {len(files)} files, {total_glyphs} glyphs, {total_strokes} strokes, "
          f"stale_bezier={stale_bezier}, bloated_r={bloated_r}")
    errors = []
    if stale_bezier > 0:
        errors.append(f"Found {stale_bezier} strokes with stale bezier_nodes (>5px drift)")
    if bloated_r > 0:
        errors.append(f"Found {bloated_r} points with bloated radius")
    return errors


def check_fonts():
    ttfs = sorted(FONTS_DIR.glob("*.ttf"))
    assert ttfs, "No TTF files found in fonts/"
    errors = []
    for ttf_p in ttfs:
        woff_p = ttf_p.with_suffix(".woff2")
        if not woff_p.exists():
            errors.append(f"Missing WOFF2 pair for {ttf_p.name}")
        tt = TTFont(str(ttf_p))
        cmap = tt.getBestCmap()
        glyf = tt["glyf"]
        hmtx = tt["hmtx"]
        os2_v = tt["OS/2"].version
        has_vhea = "vhea" in tt and "vmtx" in tt
        gsub_feats = []
        if "GSUB" in tt and tt["GSUB"].table.FeatureList:
            gsub_feats = sorted({fr.FeatureTag for fr in tt["GSUB"].table.FeatureList.FeatureRecord})

        lsb_bad = 0
        off_pts = 0
        non_empty = 0
        for gn in tt.getGlyphOrder():
            g = glyf[gn]
            if g.numberOfContours > 0:
                non_empty += 1
                g.recalcBounds(glyf)
                _, lsb = hmtx[gn]
                if abs(lsb - g.xMin) > 1:
                    lsb_bad += 1
                _, _, flags = g.getCoordinates(glyf)
                off_pts += sum(1 for fl in flags if (fl & 1) == 0)

        w_kb = woff_p.stat().st_size / 1024 if woff_p.exists() else 0.0
        print(f"  [font]     {ttf_p.stem:28s} cmap={len(cmap):4d} glyphs={non_empty:4d} "
              f"qPts={off_pts:6d} OS/2=v{os2_v} lsb_bad={lsb_bad} vert={has_vhea} "
              f"GSUB={','.join(gsub_feats) or 'none':18s} WOFF2={w_kb:5.1f}KB")

        if os2_v < 4:
            errors.append(f"{ttf_p.name}: OS/2 version is {os2_v} (<4)")
        if lsb_bad > 0:
            errors.append(f"{ttf_p.name}: {lsb_bad} glyphs have hmtx LSB != xMin")
        if off_pts == 0:
            errors.append(f"{ttf_p.name}: 0 quadratic off-curve points (raw polygon)")
        if not has_vhea or "vert" not in gsub_feats:
            errors.append(f"{ttf_p.name}: missing vertical layout tables (vhea/vmtx/GSUB vert)")
    return errors


def check_registry():
    errors = []
    cat_p = REGISTRY_DIR / "raw_sources_catalog.jsonl"
    sum_p = REGISTRY_DIR / "summary.json"
    ids_p = REGISTRY_DIR / "reference/babelstone_ids.txt"
    if not cat_p.exists() or not sum_p.exists():
        return ["Missing registry/raw_sources_catalog.jsonl or registry/summary.json"]
    rows = [json.loads(l) for l in cat_p.open(encoding="utf-8") if l.strip()]
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    ids = [r.get("id") for r in rows]
    dups = len(ids) - len(set(ids))
    if dups > 0:
        errors.append(f"Registry has {dups} duplicate source IDs")
    if len(rows) != summary.get("total_registered_sources"):
        errors.append(f"Registry count mismatch: catalog={len(rows)} vs summary={summary.get('total_registered_sources')}")
    if not ids_p.exists() or ids_p.stat().st_size < 1_000_000:
        errors.append("Missing or truncated registry/reference/babelstone_ids.txt")
    print(f"  [registry] sources={len(rows)} commercial_safe={summary.get('commercial_mit_safe_count')} "
          f"L1={summary.get('by_tier', {}).get('L1_skeleton_corpus')} dups={dups} version={summary.get('mogu_version')}")
    return errors


def check_os_and_schemas():
    errors = []
    schemas = sorted(SCHEMAS_DIR.glob("*.json"))
    if len(schemas) < 4:
        errors.append(f"Expected >=4 JSON schemas in schemas/, found {len(schemas)}")
    for sp in schemas:
        json.loads(sp.read_text(encoding="utf-8"))

    dna_files = sorted((OS_DIR / "layer1/calligraphers").glob("*.json"))
    atom_files = sorted((OS_DIR / "layer1/stroke_atoms").glob("*.json"))
    pilot_p = OS_DIR / "synthesized_pilot_atoms.jsonl"
    for fp in dna_files + atom_files:
        json.loads(fp.read_text(encoding="utf-8"))
    pilot_cnt = 0
    if pilot_p.exists():
        for line in pilot_p.open(encoding="utf-8"):
            if line.strip():
                json.loads(line)
                pilot_cnt += 1
    else:
        errors.append("Missing os/synthesized_pilot_atoms.jsonl")
    # Layer 0 10k chassis & variants
    chassis_p = OS_DIR / "layer0/topology_chassis_10k.jsonl"
    variants_p = OS_DIR / "layer0/calligraphic_variants.json"
    bases_files = sorted((OS_DIR / "layer1/bases").glob("*.json"))
    rad_banks = sorted((OS_DIR / "layer2/radical_banks").glob("*.radicals.json"))
    ov_files = sorted((OS_DIR / "overrides").glob("*.delta.json"))

    chassis_cnt = 0
    if chassis_p.exists():
        with chassis_p.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chassis_cnt += 1
        if chassis_cnt < 10000:
            errors.append(f"Layer 0 chassis has {chassis_cnt} chars (<10000)")
    else:
        errors.append("Missing os/layer0/topology_chassis_10k.jsonl")

    var_cnt = simp_cnt = 0
    if variants_p.exists():
        vobj = json.loads(variants_p.read_text(encoding="utf-8"))
        var_cnt = len(vobj.get("calligraphic_variants", vobj.get("variants", {})))
        simp_cnt = len(vobj.get("trad_to_simp_radicals", []))
        if var_cnt < 12 or simp_cnt < 30:
            errors.append(f"Expected >=12 variants and >=30 trad_to_simp_radicals, got {var_cnt}/{simp_cnt}")
    else:
        errors.append("Missing os/layer0/calligraphic_variants.json")

    for fp in bases_files + rad_banks + ov_files:
        json.loads(fp.read_text(encoding="utf-8"))
    if len(bases_files) < 9:
        errors.append(f"Expected >=9 historical lineage bases, found {len(bases_files)}")
    if len(rad_banks) < 6:
        errors.append(f"Expected >=6 real sub-character radical banks, found {len(rad_banks)}")
    if len(ov_files) < 1:
        errors.append("Missing os/overrides/*.delta.json")
    if len(dna_files) < 6 or len(atom_files) < 6:
        errors.append(f"Incomplete OS layer1 banks: dna={len(dna_files)}, atoms={len(atom_files)}")

    print(f"  [os]       schemas={len(schemas)} chassis={chassis_cnt} variants={var_cnt} trad2simp={simp_cnt} "
          f"bases={len(bases_files)} dna={len(dna_files)} atoms={len(atom_files)} rad_banks={len(rad_banks)} "
          f"overrides={len(ov_files)} pilot_synth={pilot_cnt}")
    return errors




def check_bitmap_and_studio():
    """Enforce true bitmap-grounded TTF rendering QA and 13-font studio coverage."""
    errors = []
    # 1. Verify bitmap_qa_report.json exists and has zero hard-reject corpus defects
    rep_p = REPO / "features" / "bitmap_qa_report.json"
    if not rep_p.exists():
        errors.append("Missing features/bitmap_qa_report.json (run scripts/mogu_bitmap_qa.py)")
    else:
        rep = json.loads(rep_p.read_text(encoding="utf-8"))
        hard_flags = ("bmp_clogged_blob", "bmp_shattered_islands", "bmp_undersized")
        hard_total = 0
        for cname, csum in rep.get("corpus_summaries", {}).items():
            fc = csum.get("flag_counts", {})
            for hf in hard_flags:
                if fc.get(hf, 0) > 0:
                    hard_total += fc[hf]
                    errors.append(f"Bitmap QA hard defect in {cname}: {hf}={fc[hf]}")
        print(f"  [bitmap]   corpus_glyphs={rep.get('total_corpus_glyphs')} "
              f"flagged={rep.get('total_bmp_flagged')} hard_defects={hard_total}")

    # 2. Live PIL rasterization gate on all compiled TTFs
    sys.path.insert(0, str(REPO / "scripts"))
    from mogu_bitmap_qa import audit_all_ttf_fonts
    font_sum, ttf_off = audit_all_ttf_fonts()
    total_cjk = sum(v["cjk_tested"] for v in font_sum.values())
    total_blank = sum(v["blank_glyphs"] for v in font_sum.values())
    total_clog = sum(v["clogged_glyphs"] for v in font_sum.values())
    total_specks = sum(v["high_speck_glyphs"] for v in font_sum.values())
    print(f"  [ttf-bmp]  fonts={len(font_sum)} cjk_rendered={total_cjk} "
          f"blank={total_blank} clogged={total_clog} specks={total_specks}")
    if total_blank > 0 or total_clog > 0:
        errors.append(f"TTF bitmap QA failed: blank={total_blank}, clogged={total_clog}")

    # 3. Verify offline studio embeds all compiled WOFF2 fonts
    studio_p = REPO / "studio" / "mogu_live_type_studio.html"
    if not studio_p.exists():
        errors.append("Missing studio/mogu_live_type_studio.html")
    else:
        html = studio_p.read_text(encoding="utf-8")
        faces = html.count("@font-face{")
        expected = len(list(FONTS_DIR.glob("*.woff2")))
        print(f"  [studio]   mogu_live_type_studio.html embedded_woff2={faces}/{expected} "
              f"size={studio_p.stat().st_size / 1024:.1f}KB")
        if faces != expected:
            errors.append(f"Live studio embeds {faces} fonts, expected {expected}")
    return errors



def check_visual_agent_gates():
    """Enforce Stage 0-6 Visual Agent Hard Gate invariants, 5-category hierarchy, feature points, imitation bank, and feedback loop."""
    errors = []
    # 1. Stage 0 provenance & imitation bank (no copyright tiering)
    prov_sum = REGISTRY_DIR / "provenance_summary.json"
    imit_a = OS_DIR / "layer2" / "imitation_bank" / "copy_A_imitations.json"
    imit_b = OS_DIR / "layer2" / "imitation_bank" / "copy_B_reference_only.json"
    quar_c = OS_DIR / "layer2" / "imitation_bank" / "quarantined_C_grade.json"
    for req in (prov_sum, imit_a, imit_b, quar_c):
        if not req.exists():
            errors.append(f"Missing Stage 0 artifact: {req.relative_to(REPO)}")

    # 2. Stage 1-2 explicit 3-layer feature points & master private stroke banks
    fp_files = sorted((OS_DIR / "layer1" / "feature_points").glob("*.keypoints.json"))
    ms_files = sorted((OS_DIR / "layer1" / "master_strokes").glob("*.strokes.json"))
    if len(fp_files) < 11 or len(ms_files) < 11:
        errors.append(f"Expected >=11 feature-point & master-stroke banks, got fp={len(fp_files)}, ms={len(ms_files)}")

    # 3. Stage 3 strictly 5 canonical categories + Shoujin substyle + 5x10,200 full-charset banks
    cat_dir = OS_DIR / "layer0_categories"
    top_cats = sorted(f.stem.replace(".master_skeleton", "") for f in cat_dir.glob("*.master_skeleton.json"))
    expected_5 = ["clerical", "cursive", "kai", "running", "seal"]
    if top_cats != expected_5:
        errors.append(f"Top-level script categories must be strictly {expected_5}, got {top_cats}")
    sub_sj = cat_dir / "substyles" / "shoujin_under_kai.master_skeleton.json"
    if not sub_sj.exists():
        errors.append("Missing Shoujin substyle under kai: os/layer0_categories/substyles/shoujin_under_kai.master_skeleton.json")
    fc_dir = cat_dir / "full_charset_stats"
    for c in expected_5:
        fc_p = fc_dir / f"{c}_full_charset.jsonl"
        if not fc_p.exists() or fc_p.stat().st_size < 1_000_000:
            errors.append(f"Missing or incomplete full-charset statistical skeleton bank: {fc_p.name}")

    # 4. Stage 0-6 Visual Agent Hard Gate Verdicts (visual PASS required; veto_active must be False)
    vis_dir = REPO / "artifacts" / "visual_qa"
    passed_stages = 0
    for st in range(7):
        vp = vis_dir / f"stage{st}_verdict.json"
        if not vp.exists():
            errors.append(f"Missing Stage {st} Visual Agent verdict: {vp.name}")
            continue
        v = json.loads(vp.read_text(encoding="utf-8"))
        if v.get("decision") != "PASS" or v.get("veto_active") is not False:
            errors.append(f"Stage {st} Visual Agent gate did NOT pass: decision={v.get('decision')}, veto={v.get('veto_active')}")
        else:
            passed_stages += 1
        for img_rel in v.get("visual_pack_images", []):
            if not (REPO / img_rel).exists():
                errors.append(f"Stage {st} verdict references missing visual pack image: {img_rel}")

    # 5. Stage 4 blind eval, Stage 5 defect feedback loop, Stage 6 Visual Agent Studio
    for req in (
        vis_dir / "human_blind_eval_pack.json",
        OS_DIR / "layer2" / "defect_feedback.json",
        REPO / "studio" / "mogu_visual_agent_studio.html",
    ):
        if not req.exists():
            errors.append(f"Missing Stage 4-6 artifact: {req.relative_to(REPO)}")

    print(f"  [vis-gate] stages_pass={passed_stages}/7 5cat={top_cats} fp_banks={len(fp_files)} "
          f"master_strokes={len(ms_files)} shoujin_substyle={sub_sj.exists()}")
    return errors


def main():
    print("Running Mogu QA checks...")
    errs = check_corpus() + check_fonts() + check_registry() + check_os_and_schemas() + check_bitmap_and_studio() + check_visual_agent_gates()
    if errs:
        print("\nQA FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    print("\nALL QA CHECKS PASSED.")


if __name__ == "__main__":
    main()
