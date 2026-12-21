#!/usr/bin/env python3
"""
Mogu Stage 1-3 Performance Benchmark: Pure Python Baseline vs C++17 Native Accelerator.
Measures identical workloads on all 1,500 Stage-0-passing glyphs (15,354 strokes, 332,452 pts)
and 5 x 10,200 = 51,000 full-charset statistical skeleton records.
"""

import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import mogu_stage0_provenance as s0
import mogu_feature_points as mfp
import mogu_build_category_skeletons as mcs
import mogu_native_accel as acc


def main():
    packed = acc.load_or_build_packed_corpora(ROOT / "corpus", s0)
    pts = packed["pts"]
    st_off = packed["stroke_offsets"]
    g_off = packed["glyph_st_offsets"]
    g_cat = packed["glyph_cat_id"]
    g_rsc = packed["glyph_ref_sc"]
    g_meta = packed["glyph_meta"]
    n_glyphs = len(g_meta)
    n_strokes = len(st_off) - 1

    # Materialize Python glyph dicts once (excluded from both timers so we compare pure compute fairly)
    py_glyphs = []
    for gi in range(n_glyphs):
        g = mfp._reconstruct_glyph_from_packed(gi, pts, st_off, None, None, g_off, g_meta[gi]["char"])
        py_glyphs.append((g, g_meta[gi]["cat"], g_meta[gi]["cid"], g_meta[gi]["substyle"]))

    # 1. Stage 2 Prior Optimization (1,500 glyphs)
    t0 = time.perf_counter()
    py_opt = [mfp.apply_stage2_script_prior(g, cat)[0] for g, cat, _, _ in py_glyphs]
    t_py_s2 = time.perf_counter() - t0

    # Warmup + 3-run median for C++17 Stage 2
    acc.run_stage2_prior_native(pts, st_off, g_off, g_cat, g_rsc)
    times_s2 = []
    for _ in range(3):
        t0 = time.perf_counter()
        pts_opt, st_act, st_len, g_si, g_sd = acc.run_stage2_prior_native(pts, st_off, g_off, g_cat, g_rsc)
        times_s2.append(time.perf_counter() - t0)
    t_cpp_s2 = float(np.median(times_s2))

    # 2. Stage 1 Feature-Point Extraction (1,500 glyphs)
    t0 = time.perf_counter()
    for (g_o, (_, cat, cid, sub)) in zip(py_opt, py_glyphs):
        mfp.extract_glyph_feature_points(g_o, cid, cat, sub)
    t_py_s1 = time.perf_counter() - t0

    acc.run_stage1_features_native(pts_opt, st_off, st_len, st_act, g_off, g_cat)
    times_s1 = []
    for _ in range(3):
        t0 = time.perf_counter()
        acc.run_stage1_features_native(pts_opt, st_off, st_len, st_act, g_off, g_cat)
        times_s1.append(time.perf_counter() - t0)
    t_cpp_s1 = float(np.median(times_s1))

    # 3. Stage 3 Balanced Atom Extraction (15,354 strokes)
    by_work_py = {"all": py_opt}
    t0 = time.perf_counter()
    # Force pure Python path by calling classify + resample directly
    mcs.extract_balanced_atoms(by_work_py)
    t_py_s3_atoms = time.perf_counter() - t0

    st_wid = np.zeros(n_strokes, dtype=np.int32)
    acc.run_stage3_atoms_native(pts_opt, st_off, st_len, st_act, st_wid, 1)
    times_s3a = []
    for _ in range(3):
        t0 = time.perf_counter()
        acc.run_stage3_atoms_native(pts_opt, st_off, st_len, st_act, st_wid, 1)
        times_s3a.append(time.perf_counter() - t0)
    t_cpp_s3_atoms = float(np.median(times_s3a))

    # 4. Stage 3 Full-Charset JSONL Writer (5 x 10,200 = 51,000 records)
    cc = mcs._load_or_build_chassis_cache()
    raw_sc = np.ascontiguousarray(np.array(cc["raw_sc"], dtype=np.int32))
    sup_arr = np.zeros(len(cc["chars"]), dtype=np.int32)
    blob_o, off_o, len_o = acc.pack_prefix_blob([s.encode("utf-8") for s in cc["pref_orth"]])

    with tempfile.TemporaryDirectory() as td:
        # Python json.dumps baseline (5 x 10,200)
        t0 = time.perf_counter()
        for ci in range(5):
            out_py = Path(td) / f"py_{ci}.jsonl"
            with out_py.open("w", encoding="utf-8") as fout:
                for i in range(len(cc["chars"])):
                    rec = {
                        "char": cc["chars"][i], "script_category": "kai", "in_gb2312": True,
                        "stroke_count_prior": {"mean": float(raw_sc[i]), "var": 0.5, "min_allowed": int(raw_sc[i]), "max_allowed": int(raw_sc[i]) + 1},
                        "proportion_stats": {"aspect_mean": 0.99, "aspect_var": 0.03, "kangjian_mean": -5.5, "kangjian_var": 69.8, "zhonggong_mean": 0.70, "zhonggong_var": 0.01},
                        "exemplar_support_count": 0, "confidence": 0.70,
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
        t_py_jsonl = time.perf_counter() - t0

        # C++17 buffered writer (5 x 10,200)
        t0 = time.perf_counter()
        for ci in range(5):
            out_cpp = Path(td) / f"cpp_{ci}.jsonl"
            acc.write_full_charset_jsonl_flat_native(
                str(out_cpp), "kai", blob_o, off_o, len_o, raw_sc, sup_arr,
                1.0, 0.9, 1.15, 0.12, 0.99, 0.03, -5.5, 69.8, 0.70, 0.01, 0.455
            )
        t_cpp_jsonl = time.perf_counter() - t0

    tot_py = t_py_s2 + t_py_s1 + t_py_s3_atoms + t_py_jsonl
    tot_cpp = t_cpp_s2 + t_cpp_s1 + t_cpp_s3_atoms + t_cpp_jsonl

    report = {
        "workload": {"glyphs": n_glyphs, "strokes": n_strokes, "points": int(len(pts)), "full_charset_records": len(cc["chars"]) * 5},
        "stage2_prior": {"python_ms": round(t_py_s2 * 1000, 2), "cpp17_ms": round(t_cpp_s2 * 1000, 2), "speedup_x": round(t_py_s2 / max(1e-9, t_cpp_s2), 1)},
        "stage1_features": {"python_ms": round(t_py_s1 * 1000, 2), "cpp17_ms": round(t_cpp_s1 * 1000, 2), "speedup_x": round(t_py_s1 / max(1e-9, t_cpp_s1), 1)},
        "stage3_atoms": {"python_ms": round(t_py_s3_atoms * 1000, 2), "cpp17_ms": round(t_cpp_s3_atoms * 1000, 2), "speedup_x": round(t_py_s3_atoms / max(1e-9, t_cpp_s3_atoms), 1)},
        "stage3_jsonl_51k": {"python_ms": round(t_py_jsonl * 1000, 2), "cpp17_ms": round(t_cpp_jsonl * 1000, 2), "speedup_x": round(t_py_jsonl / max(1e-9, t_cpp_jsonl), 1)},
        "total_core_compute": {"python_ms": round(tot_py * 1000, 2), "cpp17_ms": round(tot_cpp * 1000, 2), "speedup_x": round(tot_py / max(1e-9, tot_cpp), 1)},
    }
    out_p = ROOT / "artifacts" / "visual_qa" / "stage13_perf_benchmark.json"
    out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
