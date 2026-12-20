#!/usr/bin/env python3
"""
Mogu Calligraphy OS — Atomic Stroke & Brush-Tip Organ Bank Extractor
Extracts transferable, generalizable stroke-level atoms directly from real manuscript corpora:
  - entry_organ (0%..15%): width ratio, peak position, entry deflection angle, tip class
  - body_organ (15%..85%): waist ratio, single-mode arch ratio, L/R side-brush asymmetry, median slant
  - exit_organ (85%..100%): exit width ratio, flare position, exit deflection angle, exit class
  - r_curve_32[32]: real median normalized width envelope along s in [0, 1]
  - asym_curve_32[32]: real median (r_left - r_right) / r side-brush profile along s in [0, 1]
"""
import json, math
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path("/working_dir/c_5909c37f92c7c998/mogu")
OS_DIR = ROOT / "os"
ATOM_DIR = OS_DIR / "layer1/stroke_atoms"
ATOM_DIR.mkdir(parents=True, exist_ok=True)


def resample_1d(s_vals, y_vals, k=32):
    ts = np.linspace(0.0, 1.0, k)
    return np.interp(ts, s_vals, y_vals)


def measure_stroke_organs(prof):
    n = len(prof)
    if n < 5:
        return None
    xs = np.array([float(p["x"]) for p in prof])
    ys = np.array([float(p["y"]) for p in prof])
    rs = np.array([max(1.0, float(p.get("r", 12.0))) for p in prof])
    rl = np.array([max(0.5, float(p.get("r_left", p.get("r", 12.0)))) for p in prof])
    rr = np.array([max(0.5, float(p.get("r_right", p.get("r", 12.0)))) for p in prof])

    diffs = np.hypot(np.diff(xs), np.diff(ys))
    cum = np.concatenate([[0.0], np.cumsum(diffs)])
    tot = float(cum[-1])
    if tot < 18.0:
        return None
    s = cum / tot

    # Normalize width relative to stroke's own 50th percentile (waist baseline)
    r_med = float(np.median(rs))
    r_norm = rs / max(r_med, 1.0)
    asym = (rl - rr) / np.maximum(rs, 1.0)

    r32 = resample_1d(s, r_norm, 32)
    a32 = resample_1d(s, asym, 32)

    # Chord & arch ratio
    dx, dy = xs[-1] - xs[0], ys[-1] - ys[0]
    chord = math.hypot(dx, dy)
    slant_deg = math.degrees(math.atan2(dy, dx))
    arch_ratio = 0.0
    if chord > 20.0:
        ux, uy = dx / chord, dy / chord
        nx, ny = -uy, ux
        perp = (xs - xs[0]) * nx + (ys - ys[0]) * ny
        # Signed arch at mid-stroke
        arch_ratio = float(np.mean(perp[n // 3 : 2 * n // 3 + 1])) / chord

    # Entry deflection (first 15% vs body 20..80%)
    i_b0 = max(1, int(0.18 * (n - 1)))
    i_b1 = min(n - 1, max(i_b0 + 1, int(0.82 * (n - 1))))
    vb = (xs[i_b1] - xs[i_b0], ys[i_b1] - ys[i_b0])
    v_en = (xs[i_b0] - xs[0], ys[i_b0] - ys[0])
    v_ex = (xs[-1] - xs[i_b1], ys[-1] - ys[i_b1])

    def signed_ang(v1, v2):
        n1, n2 = math.hypot(*v1), math.hypot(*v2)
        if n1 < 1e-4 or n2 < 1e-4:
            return 0.0
        dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
        cross = v1[0] * v2[1] - v1[1] * v2[0]
        return math.degrees(math.acos(dot)) * (1.0 if cross >= 0 else -1.0)

    en_deg = signed_ang(vb, v_en)
    ex_deg = signed_ang(vb, v_ex)

    return {
        "r_med": r_med,
        "r32": r32,
        "a32": a32,
        "slant_deg": slant_deg,
        "arch_ratio": arch_ratio,
        "en_deg": en_deg,
        "ex_deg": ex_deg,
    }


def classify_entry(r32, script):
    en_slice = r32[:6]  # 0..16%
    en_max = float(en_slice.max())
    en_start = float(en_slice[0])
    if script == "clerical" and en_max >= 1.10:
        return "silkworm_head"
    if en_start < 0.58:
        return "sharp_tip"
    if en_max >= 1.15:
        return "square_chisel"
    return "round_hidden"


def classify_exit(r32, ex_deg, st_type, script):
    ex_slice = r32[25:]  # 80..100%
    ex_max = float(ex_slice.max())
    ex_end = float(ex_slice[-1])
    if abs(ex_deg) > 35.0:
        return "hook_flick"
    if st_type in ("pie", "ti") or ex_end < 0.45:
        return "needle_tip"
    if script == "clerical" and st_type in ("heng", "na") and ex_max >= 1.05:
        return "swallow_tail"
    if ex_max >= 1.12:
        return "heavy_dunbi"
    return "round_stop"


def extract_bank_for_dna(dna_path):
    dna = json.loads(dna_path.read_text(encoding="utf-8"))
    cid = dna["dna_id"].split("/", 1)[1]
    script = dna["script_family"]
    corpora = dna.get("sample_stats", {}).get("source_corpora", [])

    by_type = defaultdict(list)
    all_rs = []
    tot_strokes = 0

    for fn in corpora:
        cp = ROOT / "corpus" / fn
        if not cp.exists():
            continue
        for line in open(cp, encoding="utf-8"):
            if not line.strip():
                continue
            g = json.loads(line)
            for st in g.get("strokes", []):
                st_type = st.get("stroke_type", "heng")
                m = measure_stroke_organs(st.get("profile", []))
                if m is None:
                    continue
                by_type[st_type].append(m)
                all_rs.append(m["r_med"])
                tot_strokes += 1

    glyph_r_med = round(float(np.median(all_rs)), 3) if all_rs else 15.0
    atoms = {}
    for st_type, items in sorted(by_type.items()):
        r32_med = np.median(np.stack([x["r32"] for x in items], axis=0), axis=0)
        a32_med = np.median(np.stack([x["a32"] for x in items], axis=0), axis=0)
        # Smooth 3-tap lightly to remove sampling noise while preserving sharp entry/exit peaks
        r32_sm = r32_med.copy()
        for i in range(1, 31):
            r32_sm[i] = 0.2 * r32_med[i - 1] + 0.6 * r32_med[i] + 0.2 * r32_med[i + 1]

        en_slice = r32_sm[:6]
        bd_slice = r32_sm[6:26]
        ex_slice = r32_sm[26:]

        en_deg = float(np.median([x["en_deg"] for x in items]))
        ex_deg = float(np.median([x["ex_deg"] for x in items]))

        atoms[st_type] = {
            "count": len(items),
            "r_median_u": round(float(np.median([x["r_med"] for x in items])), 3),
            "entry_organ": {
                "style": classify_entry(r32_sm, script),
                "width_ratio": round(float(en_slice.max()), 3),
                "peak_pos_s": round(float(np.argmax(en_slice)) / 31.0, 3),
                "deflection_deg": round(en_deg, 2),
            },
            "body_organ": {
                "waist_ratio": round(float(np.median(bd_slice)), 3),
                "arch_ratio": round(float(np.median([x["arch_ratio"] for x in items])), 4),
                "asymmetry_lr": round(float(np.median(a32_med[6:26])), 4),
                "slant_deg_median": round(float(np.median([x["slant_deg"] for x in items])), 2),
            },
            "exit_organ": {
                "style": classify_exit(r32_sm, ex_deg, st_type, script),
                "width_ratio": round(float(ex_slice.max()), 3),
                "flare_pos_s": round((26.0 + float(np.argmax(ex_slice))) / 31.0, 3),
                "deflection_deg": round(ex_deg, 2),
            },
            "r_curve_32": [round(float(v), 4) for v in r32_sm],
            "asym_curve_32": [round(float(v), 4) for v in a32_med],
        }

    bank = {
        "schema_version": "mogu-os/stroke-atoms/1.0",
        "calligrapher_id": cid,
        "display_name": dna["display_name"],
        "script_family": script,
        "source_corpora": corpora,
        "total_strokes_analyzed": tot_strokes,
        "glyph_r_median_u": glyph_r_med,
        "atoms": atoms,
    }
    out_p = ATOM_DIR / f"{cid}.atoms.json"
    out_p.write_text(json.dumps(bank, ensure_ascii=False, indent=2), encoding="utf-8")
    return bank


def main():
    print("=== EXTRACTING ATOMIC STROKE & BRUSH-TIP ORGAN BANKS ===")
    for dp in sorted((OS_DIR / "layer1/calligraphers").glob("*.json")):
        bank = extract_bank_for_dna(dp)
        heng = bank["atoms"].get("heng", {})
        h_en = heng.get("entry_organ", {})
        h_bd = heng.get("body_organ", {})
        h_ex = heng.get("exit_organ", {})
        print(
            f"  {bank['calligrapher_id']:28s} strokes={bank['total_strokes_analyzed']:5d} "
            f"glyph_r={bank['glyph_r_median_u']:5.1f} | heng: "
            f"en={h_en.get('style','-'):13s}({h_en.get('width_ratio',0):.2f}) "
            f"waist={h_bd.get('waist_ratio',0):.2f} slant={h_bd.get('slant_deg_median',0):5.1f}° "
            f"asym={h_bd.get('asymmetry_lr',0):+.3f} "
            f"ex={h_ex.get('style','-'):12s}({h_ex.get('width_ratio',0):.2f})"
        )


if __name__ == "__main__":
    main()
