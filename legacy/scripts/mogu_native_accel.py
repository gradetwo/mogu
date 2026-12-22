#!/usr/bin/env python3
"""
Mogu C++17 Native Accelerator Bridge for Stage 1-3 Pipelines.
Wraps `scripts/libmogu_native.so` with zero-copy NumPy/ctypes bindings + binary corpus cache.
"""

import ctypes
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = ROOT / "scripts" / "libmogu_native.so"
CACHE_DIR = ROOT / "artifacts" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

CAT_TO_ID = {"kai": 0, "clerical": 1, "seal": 2, "running": 3, "cursive": 4}
ID_TO_STROKE_CLASS = ["heng", "shu", "pie", "na", "dian", "ti", "zhe", "gou", "complex"]
STROKE_TYPES_6 = ["heng", "shu", "pie", "na", "dian", "ti"]

_LIB = None


def get_native_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    if not LIB_PATH.exists():
        raise FileNotFoundError(f"Native library missing: {LIB_PATH}")
    lib = ctypes.CDLL(str(LIB_PATH))

    c_dbl_p = ctypes.POINTER(ctypes.c_double)
    c_int_p = ctypes.POINTER(ctypes.c_int)

    lib.mogu_stage2_prior_batch.argtypes = [
        c_dbl_p, c_int_p, c_int_p, c_int_p, c_int_p, ctypes.c_int,
        c_int_p, c_int_p, c_int_p, c_dbl_p,
    ]
    lib.mogu_stage2_prior_batch.restype = None

    lib.mogu_stage1_features_batch.argtypes = [
        c_dbl_p, c_int_p, c_int_p, c_int_p, c_int_p, c_int_p, ctypes.c_int,
        c_int_p, c_int_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p,
    ]
    lib.mogu_stage1_features_batch.restype = None

    lib.mogu_stage3_atoms_batch.argtypes = [
        c_dbl_p, c_int_p, c_int_p, c_int_p, c_int_p, ctypes.c_int, ctypes.c_int,
        c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_dbl_p, c_int_p, c_int_p,
    ]
    lib.mogu_stage3_atoms_batch.restype = None

    lib.mogu_write_full_charset_jsonl.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_char_p),
        c_int_p, c_int_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
    ]
    lib.mogu_write_full_charset_jsonl.restype = ctypes.c_int

    lib.mogu_write_full_charset_jsonl_flat.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, c_int_p, c_int_p,
        c_int_p, c_int_p, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double,
    ]
    lib.mogu_write_full_charset_jsonl_flat.restype = ctypes.c_int

    _LIB = lib
    return lib


def _corpus_fingerprint(corpus_dir: Path, meta_map: dict) -> str:
    h = hashlib.sha256()
    for fname in sorted(meta_map.keys()):
        if meta_map[fname].get("source_type") == "synthetic":
            continue
        p = corpus_dir / fname
        if p.exists():
            st = p.stat()
            h.update(f"{fname}:{st.st_size}:{int(st.st_mtime)}".encode())
    return h.hexdigest()[:16]


def build_packed_corpora(corpus_dir: Path, s0_module):
    """Build contiguous Stage-0-passing arrays in memory (no cache writes/deletes)."""
    ref_sc_map = s0_module.load_benchmark_stroke_counts()
    pts_list = []
    stroke_offsets = [0]
    glyph_st_offsets = [0]
    glyph_cat_id = []
    glyph_ref_sc = []
    glyph_meta = []
    cid_meta = {}

    for fname, meta in s0_module.CORPUS_PROVENANCE_META.items():
        if meta["source_type"] == "synthetic":
            continue
        fp = corpus_dir / fname
        if not fp.exists():
            continue
        cid = meta["calligrapher_id"]
        cat = meta["script_category"]
        cid_meta[cid] = meta
        cat_id = CAT_TO_ID.get(cat, 0)
        with fp.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g = json.loads(line)
                grade, clarity, damage, copy_sim, pollution, defects = s0_module.evaluate_glyph_quality(g, meta)
                if grade == "C":
                    continue
                if meta["source_type"] == "copy_A" and grade == "B":
                    continue
                ch = g.get("char", "")
                strokes = g.get("strokes", [])
                for st in strokes:
                    pr = st.get("profile", [])
                    for p in pr:
                        r = float(p.get("r", 15.0))
                        pts_list.append((
                            float(p["x"]),
                            float(p["y"]),
                            r,
                            float(p.get("r_left", r)),
                            float(p.get("r_right", r)),
                        ))
                    stroke_offsets.append(len(pts_list))
                glyph_st_offsets.append(len(stroke_offsets) - 1)
                glyph_cat_id.append(cat_id)
                glyph_ref_sc.append(int(ref_sc_map.get(ch, -1)))
                glyph_meta.append({
                    "char": ch,
                    "cid": cid,
                    "cat": cat,
                    "substyle": meta["substyle"],
                    "source_type": meta["source_type"],
                    "work": meta["work"],
                    "fname": fname,
                    "grade": grade,
                    "clarity": round(float(clarity), 4),
                })

    return {
        "pts": np.ascontiguousarray(np.array(pts_list, dtype=np.float64)),
        "stroke_offsets": np.ascontiguousarray(np.array(stroke_offsets, dtype=np.int32)),
        "glyph_st_offsets": np.ascontiguousarray(np.array(glyph_st_offsets, dtype=np.int32)),
        "glyph_cat_id": np.ascontiguousarray(np.array(glyph_cat_id, dtype=np.int32)),
        "glyph_ref_sc": np.ascontiguousarray(np.array(glyph_ref_sc, dtype=np.int32)),
        "glyph_meta": glyph_meta,
        "cid_meta": cid_meta,
        "cache_hit": False,
    }


def load_or_build_packed_corpora(corpus_dir: Path, s0_module, *, use_cache: bool = True):
    """
    Load all Stage-0-passing non-synthetic glyphs as contiguous C-order NumPy arrays.
    Uses a binary .npz + metadata cache invalidated automatically by corpus mtime/size.
    Pass ``use_cache=False`` for read-only visual audits (builds in memory, leaves cache untouched).
    """
    if not use_cache:
        return build_packed_corpora(corpus_dir, s0_module)

    fp_hash = _corpus_fingerprint(corpus_dir, s0_module.CORPUS_PROVENANCE_META)
    npz_path = CACHE_DIR / f"stage0_packed_{fp_hash}.npz"
    meta_path = CACHE_DIR / f"stage0_packed_{fp_hash}.json"

    if npz_path.exists() and meta_path.exists():
        arrs = np.load(npz_path, allow_pickle=False)
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "pts": np.ascontiguousarray(arrs["pts"], dtype=np.float64),
            "stroke_offsets": np.ascontiguousarray(arrs["stroke_offsets"], dtype=np.int32),
            "glyph_st_offsets": np.ascontiguousarray(arrs["glyph_st_offsets"], dtype=np.int32),
            "glyph_cat_id": np.ascontiguousarray(arrs["glyph_cat_id"], dtype=np.int32),
            "glyph_ref_sc": np.ascontiguousarray(arrs["glyph_ref_sc"], dtype=np.int32),
            "glyph_meta": meta["glyph_meta"],
            "cid_meta": meta["cid_meta"],
            "cache_hit": True,
        }

    packed = build_packed_corpora(corpus_dir, s0_module)
    pts_arr = packed["pts"]
    st_off = packed["stroke_offsets"]
    g_off = packed["glyph_st_offsets"]
    g_cat = packed["glyph_cat_id"]
    g_rsc = packed["glyph_ref_sc"]

    # Clean stale caches
    for old in CACHE_DIR.glob("stage0_packed_*"):
        old.unlink(missing_ok=True)
    np.savez(npz_path, pts=pts_arr, stroke_offsets=st_off, glyph_st_offsets=g_off, glyph_cat_id=g_cat, glyph_ref_sc=g_rsc)
    meta_path.write_text(json.dumps({"glyph_meta": packed["glyph_meta"], "cid_meta": packed["cid_meta"]}, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return packed


def run_stage2_prior_native(pts, stroke_offsets, glyph_st_offsets, glyph_cat_id, glyph_ref_sc):
    lib = get_native_lib()
    n_glyphs = len(glyph_cat_id)
    n_strokes = len(stroke_offsets) - 1
    pts_out = np.ascontiguousarray(pts.copy(), dtype=np.float64)
    st_active = np.zeros(n_strokes, dtype=np.int32)
    st_new_len = np.zeros(n_strokes, dtype=np.int32)
    g_stats_i = np.zeros((n_glyphs, 6), dtype=np.int32)
    g_stats_d = np.zeros((n_glyphs, 2), dtype=np.float64)

    lib.mogu_stage2_prior_batch(
        pts_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        stroke_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        glyph_st_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        glyph_cat_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        glyph_ref_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(n_glyphs),
        st_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_new_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        g_stats_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        g_stats_d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return pts_out, st_active, st_new_len, g_stats_i, g_stats_d


def run_stage1_features_native(pts, stroke_offsets, st_len, st_active, glyph_st_offsets, glyph_cat_id):
    lib = get_native_lib()
    n_glyphs = len(glyph_cat_id)
    n_strokes = len(stroke_offsets) - 1

    st_cls = np.zeros(n_strokes, dtype=np.int32)
    st_flags = np.zeros((n_strokes, 3), dtype=np.int32)
    st_scalars = np.zeros((n_strokes, 7), dtype=np.float64)
    st_turns = np.zeros((n_strokes, 8), dtype=np.float64)
    st_spine12 = np.zeros((n_strokes, 36), dtype=np.float64)
    st_bank16 = np.zeros((n_strokes, 64), dtype=np.float64)
    g_macro = np.zeros((n_glyphs, 10), dtype=np.float64)

    lib.mogu_stage1_features_batch(
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        stroke_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        glyph_st_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        glyph_cat_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(n_glyphs),
        st_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_scalars.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        st_turns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        st_spine12.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        st_bank16.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        g_macro.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return st_cls, st_flags, st_scalars, st_turns, st_spine12, st_bank16, g_macro


def run_stage3_atoms_native(pts, stroke_offsets, st_len, st_active, st_work_id, n_works):
    lib = get_native_lib()
    n_strokes = len(stroke_offsets) - 1
    dp_m = np.zeros((6, 24), dtype=np.float64)
    dp_v = np.zeros((6, 24), dtype=np.float64)
    rn_m = np.zeros((6, 24), dtype=np.float64)
    rn_v = np.zeros((6, 24), dtype=np.float64)
    ang_m = np.zeros(6, dtype=np.float64)
    ang_v = np.zeros(6, dtype=np.float64)
    cnts = np.zeros(6, dtype=np.int32)
    wcnts = np.zeros(6, dtype=np.int32)

    lib.mogu_stage3_atoms_batch(
        pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        stroke_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_len.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_active.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        st_work_id.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(n_strokes),
        ctypes.c_int(n_works),
        dp_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        dp_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rn_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        rn_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ang_m.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ang_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        wcnts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return dp_m, dp_v, rn_m, rn_v, ang_m, ang_v, cnts, wcnts


def write_full_charset_jsonl_native(
    out_path: str, cat_name: str, prefixes_bytes: list,
    raw_sc: np.ndarray, sup_arr: np.ndarray,
    scale: float, min_r: float, max_r: float, var_base: float,
    aspect_m: float, aspect_v: float, kj_m: float, kj_v: float, zg_m: float, zg_v: float,
    base_conf: float,
):
    lib = get_native_lib()
    n = len(prefixes_bytes)
    arr_c = (ctypes.c_char_p * n)(*prefixes_bytes)
    rc = lib.mogu_write_full_charset_jsonl(
        out_path.encode("utf-8"),
        cat_name.encode("utf-8"),
        arr_c,
        raw_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sup_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(n),
        ctypes.c_double(scale), ctypes.c_double(min_r), ctypes.c_double(max_r), ctypes.c_double(var_base),
        ctypes.c_double(aspect_m), ctypes.c_double(aspect_v),
        ctypes.c_double(kj_m), ctypes.c_double(kj_v),
        ctypes.c_double(zg_m), ctypes.c_double(zg_v),
        ctypes.c_double(base_conf),
    )
    if rc != 0:
        raise RuntimeError(f"mogu_write_full_charset_jsonl failed with rc={rc}")


def pack_prefix_blob(prefixes_bytes: list):
    offsets = np.empty(len(prefixes_bytes), dtype=np.int32)
    lens = np.empty(len(prefixes_bytes), dtype=np.int32)
    cur = 0
    for i, b in enumerate(prefixes_bytes):
        offsets[i] = cur
        lb = len(b)
        lens[i] = lb
        cur += lb
    blob = b"".join(prefixes_bytes)
    return blob, offsets, lens


def write_full_charset_jsonl_flat_native(
    out_path: str, cat_name: str, blob: bytes, offsets: np.ndarray, lens: np.ndarray,
    raw_sc: np.ndarray, sup_arr: np.ndarray,
    scale: float, min_r: float, max_r: float, var_base: float,
    aspect_m: float, aspect_v: float, kj_m: float, kj_v: float, zg_m: float, zg_v: float,
    base_conf: float,
):
    lib = get_native_lib()
    rc = lib.mogu_write_full_charset_jsonl_flat(
        out_path.encode("utf-8"), cat_name.encode("utf-8"), blob,
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        raw_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sup_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        ctypes.c_int(len(offsets)),
        ctypes.c_double(scale), ctypes.c_double(min_r), ctypes.c_double(max_r), ctypes.c_double(var_base),
        ctypes.c_double(aspect_m), ctypes.c_double(aspect_v),
        ctypes.c_double(kj_m), ctypes.c_double(kj_v),
        ctypes.c_double(zg_m), ctypes.c_double(zg_v),
        ctypes.c_double(base_conf),
    )
    if rc != 0:
        raise RuntimeError(f"mogu_write_full_charset_jsonl_flat failed with rc={rc}")


def score_stage4_candidates_native(
    n_strokes: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    bw: np.ndarray,
    bh: np.ndarray,
    zg: np.ndarray,
    kj: np.ndarray,
    r_min: np.ndarray,
    r_max: np.ndarray,
    prov_bonus: np.ndarray,
    tgt_kj: np.ndarray,
    tgt_zg: np.ndarray,
):
    """Batch C++17 OpenMP Stage 4 pairwise candidate scorer."""
    lib = get_native_lib()
    n = int(len(n_strokes))
    ns = np.ascontiguousarray(n_strokes, dtype=np.int32)
    f_cx = np.ascontiguousarray(cx, dtype=np.float64)
    f_cy = np.ascontiguousarray(cy, dtype=np.float64)
    f_bw = np.ascontiguousarray(bw, dtype=np.float64)
    f_bh = np.ascontiguousarray(bh, dtype=np.float64)
    f_zg = np.ascontiguousarray(zg, dtype=np.float64)
    f_kj = np.ascontiguousarray(kj, dtype=np.float64)
    f_rmin = np.ascontiguousarray(r_min, dtype=np.float64)
    f_rmax = np.ascontiguousarray(r_max, dtype=np.float64)
    f_pb = np.ascontiguousarray(prov_bonus, dtype=np.float64)
    f_tkj = np.ascontiguousarray(tgt_kj, dtype=np.float64)
    f_tzg = np.ascontiguousarray(tgt_zg, dtype=np.float64)

    out_struct = np.empty(n, dtype=np.float64)
    out_brush = np.empty(n, dtype=np.float64)
    out_style = np.empty(n, dtype=np.float64)
    out_read = np.empty(n, dtype=np.float64)
    out_total = np.empty(n, dtype=np.float64)

    lib.mogu_stage4_score_candidates_batch(
        ctypes.c_int(n),
        ns.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        f_cx.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_cy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_bw.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_bh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_zg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_kj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_rmin.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_rmax.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_pb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_tkj.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        f_tzg.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_struct.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_brush.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_style.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_read.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_total.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_struct, out_brush, out_style, out_read, out_total


STAGE5_FLAG_BLANK = 1
STAGE5_FLAG_CLOG = 2
STAGE5_FLAG_SPARSE = 4
STAGE5_FLAG_CLIP = 8
STAGE5_FLAG_OFF_CENTER = 16


def audit_stage5_bitmaps_native(bitmaps: np.ndarray, ink_thr: int = 128):
    """Batch C++17 OpenMP Stage 5 raster bitmap defect auditor over [N, H, W] uint8."""
    lib = get_native_lib()
    arr = np.ascontiguousarray(bitmaps, dtype=np.uint8)
    n, h, w = arr.shape
    out_ink = np.empty(n, dtype=np.float64)
    out_bbox = np.empty(4 * n, dtype=np.int32)
    out_centroid = np.empty(2 * n, dtype=np.float64)
    out_flags = np.empty(n, dtype=np.int32)

    lib.mogu_stage5_bitmap_audit_batch(
        arr.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)),
        ctypes.c_int(n),
        ctypes.c_int(h),
        ctypes.c_int(w),
        ctypes.c_ubyte(ink_thr),
        out_ink.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_bbox.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_centroid.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_flags.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    return out_ink, out_bbox.reshape(n, 4), out_centroid.reshape(n, 2), out_flags
