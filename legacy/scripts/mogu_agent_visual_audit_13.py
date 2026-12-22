#!/usr/bin/env python3
"""
Agent-Friendly Visual Inspection & Forensic Comparison Suite for Mogu Stages 1-3.

Generates 4 high-clarity artifacts designed specifically for visual-agent comparison:
  1. artifacts/visual_qa/agent_s1_outliers_and_slots.jpg
     - Surfaces Stage 1 feature-extraction outliers: zero kangjian (legit no-horizontal
       vs true heng-class fallback), extreme zhonggong, extreme thick/thin ratios,
       and non-single-char labels.
  2. artifacts/visual_qa/agent_s2_true_ink_diff.jpg
     - True 4-column diff per glyph on the production Stage 2 path (C++17 native batch
       or Python fallback): [Before] | [After] | [Signed Pixel Diff] | [Spine Overlay].
  3. artifacts/visual_qa/agent_s3_atoms_with_variance.jpg
     - Zero-clipping 6x6 matrix (5 categories + shoujin substyle x 6 stroke types),
       rendering mean spine + +/-1 sigma band + entry/exit caps + LOW-N / LOW-CONF /
       HIGH-BOW / MISSING-DATA / NO-RADICALS warnings.
  4. artifacts/visual_qa/agent_s13_audit_report.json
     - Structured machine-readable summary of all discovered Stage 1-3 issues & outliers.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = ROOT if (ROOT / "corpus").exists() else ROOT.parent
CORPUS_DIR = DATA_ROOT / "corpus"
REG_DIR = DATA_ROOT / "registry"
sys.path.insert(0, str(ROOT / "scripts"))

import mogu_feature_points as fp  # noqa: E402
import mogu_native_accel as acc  # noqa: E402
import mogu_stage0_provenance as s0  # noqa: E402

VIS_DIR = ROOT / "artifacts" / "visual_qa"
FP_DIR = ROOT / "os" / "layer1" / "feature_points"
CAT_DIR = ROOT / "os" / "layer0_categories"

FONT_CN_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if not Path(FONT_CN_PATH).exists():
    for cand in [
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]:
        if Path(cand).exists():
            FONT_CN_PATH = cand
            break

FONT_UI_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_UI_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


def render_ink_canvas(glyph: dict, size: int = 240, pad: int = 12, color=(20, 20, 20), bg=(255, 255, 255)) -> Image.Image:
    """Render glyph using segment quads + node discs (zero even-odd self-intersection holes)."""
    im = Image.new("RGB", (size, size), bg)
    dr = ImageDraw.Draw(im)
    scale = (size - 2 * pad) / 1000.0
    for st in glyph.get("strokes", []):
        pr = st.get("profile", [])
        if not pr:
            continue
        pts = [(pad + p["x"] * scale, pad + p["y"] * scale, max(0.9, float(p.get("r", 12.0)) * scale)) for p in pr]
        if len(pts) == 1:
            x, y, r = pts[0]
            dr.ellipse([x - r, y - r, x + r, y + r], fill=color)
            continue
        for i in range(len(pts) - 1):
            x0, y0, r0 = pts[i]
            x1, y1, r1 = pts[i + 1]
            dx, dy = x1 - x0, y1 - y0
            ln = math.hypot(dx, dy)
            if ln < 1e-4:
                dr.ellipse([x0 - r0, y0 - r0, x0 + r0, y0 + r0], fill=color)
                continue
            nx, ny = -dy / ln, dx / ln
            quad = [
                (x0 + nx * r0, y0 + ny * r0),
                (x1 + nx * r1, y1 + ny * r1),
                (x1 - nx * r1, y1 - ny * r1),
                (x0 - nx * r0, y0 - ny * r0),
            ]
            dr.polygon(quad, fill=color)
            dr.ellipse([x0 - r0, y0 - r0, x0 + r0, y0 + r0], fill=color)
        xl, yl, rl = pts[-1]
        dr.ellipse([xl - rl, yl - rl, xl + rl, yl + rl], fill=color)
    return im


def make_diff_heatmap(im_before: Image.Image, im_after: Image.Image) -> Image.Image:
    """
    Create crisp signed pixel diff heatmap:
      - Unchanged ink = soft neutral gray
      - Removed ink (Before only) = vivid red (225, 45, 45)
      - Added ink (After only) = vivid green (22, 165, 65)
      - Background = warm off-white
    """
    a = np.array(im_before.convert("L")) < 200
    b = np.array(im_after.convert("L")) < 200
    out = np.full((a.shape[0], a.shape[1], 3), (250, 248, 242), dtype=np.uint8)
    both = a & b
    removed = a & (~b)
    added = (~a) & b
    out[both] = (175, 178, 185)
    out[removed] = (225, 45, 45)
    out[added] = (22, 165, 65)
    return Image.fromarray(out, mode="RGB")


def render_spine_overlay(im_after: Image.Image, g_before: dict, g_after: dict, size: int = 240, pad: int = 12) -> Image.Image:
    """Render soft after-ink with Before spine in orange-red and After spine in crisp blue."""
    gray = np.array(im_after.convert("L"), dtype=float)
    soft = np.clip(255.0 - (255.0 - gray) * 0.25, 0, 255).astype(np.uint8)
    base = Image.fromarray(np.stack([soft, soft, soft], axis=-1), mode="RGB")
    dr = ImageDraw.Draw(base)
    scale = (size - 2 * pad) / 1000.0
    for st in g_before.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) >= 2:
            pts = [(pad + p["x"] * scale, pad + p["y"] * scale) for p in pr]
            dr.line(pts, fill=(230, 80, 35), width=2)
    for st in g_after.get("strokes", []):
        pr = st.get("profile", [])
        if len(pr) >= 2:
            pts = [(pad + p["x"] * scale, pad + p["y"] * scale) for p in pr]
            dr.line(pts, fill=(20, 110, 225), width=2)
    return base


_CHAR_RE = re.compile(rb'"char"\s*:\s*"((?:\\.|[^"\\])*)"')


def _build_raw_locator() -> dict[tuple[str, str], tuple[Path, int, int]]:
    """Lightweight byte-offset index of raw glyphs, avoiding a full 60MB JSON parse per tile."""
    locator: dict[tuple[str, str], tuple[Path, int, int]] = {}
    if not CORPUS_DIR.exists():
        return locator
    for fname, w in s0.CORPUS_PROVENANCE_META.items():
        fp_c = CORPUS_DIR / fname
        if not fp_c.exists():
            continue
        cid = w["calligrapher_id"]
        offset = 0
        with fp_c.open("rb") as f:
            for line in f:
                m = _CHAR_RE.search(line)
                if m:
                    try:
                        ch = json.loads(b'"' + m.group(1) + b'"')
                    except Exception:
                        ch = m.group(1).decode("utf-8", errors="replace")
                    if ch:
                        locator[(cid, ch)] = (fp_c, offset, len(line))
                offset += len(line)
    return locator


def _load_raw_glyph(locator: dict, cid: str, ch: str) -> dict | None:
    rec = locator.get((cid, ch))
    if not rec:
        return None
    path, offset, length = rec
    with path.open("rb") as f:
        f.seek(offset)
        return json.loads(f.read(length).decode("utf-8"))


def _classify_kangjian(g: dict) -> tuple[bool, bool]:
    """Return (has_heng_class, is_zero_kangjian).

    ``has_horizontal_stroke`` in legacy keypoint JSONs was derived from a wrong
    ``type`` field and is therefore False even for 11 glyphs with a heng-class
    stroke.  Reading ``stroke_class`` directly keeps the visual audit honest.
    """
    sk = g.get("style_keypoints", {})
    kj = float(sk.get("kangjian_deg", 0.0))
    has_heng_class = any(
        s.get("stroke_class") == "heng" for s in g.get("stroke_keypoints", [])
    )
    return has_heng_class, abs(kj) < 1e-6


def build_stage1_audit():
    report = {
        "files": {},
        "total_glyphs": 0,
        "zero_kj_total": 0,
        "no_horizontal_total": 0,
        "degenerate_zero_kj_total": 0,
        "flag_mismatch_total": 0,
        # Backward-compatible key now reports only true heng-class zero fallbacks.
        "fake_zero_kj_total": 0,
        "extreme_tt": [],
        "extreme_zg": [],
        "non_single_char": [],
    }
    candidates = []

    for kp_path in sorted(FP_DIR.glob("*.keypoints.json")):
        d = json.loads(kp_path.read_text(encoding="utf-8"))
        cid = d["calligrapher_id"]
        gs = d["glyphs"]
        zero_kj = 0
        no_h_zero = 0
        deg_zero = 0
        flag_mismatch = 0
        nz_kj_vals = []
        non1 = 0
        for g in gs:
            ch = g["char"]
            sk = g["style_keypoints"]
            tk = g["structural_keypoints"]
            kj = float(sk.get("kangjian_deg", 0.0))
            tt = float(sk.get("thick_thin_ratio", 1.0))
            zg = float(tk.get("zhonggong_ratio", 0.7))
            has_heng_class, is_zero = _classify_kangjian(g)
            if has_heng_class and sk.get("has_horizontal_stroke") is False:
                flag_mismatch += 1
            if is_zero:
                zero_kj += 1
                if has_heng_class:
                    deg_zero += 1
                else:
                    no_h_zero += 1
            else:
                nz_kj_vals.append(kj)
            if len(ch) != 1:
                non1 += 1
                report["non_single_char"].append({"calligrapher_id": cid, "char": ch})
            if tt > 3.2:
                report["extreme_tt"].append({"calligrapher_id": cid, "char": ch, "tt": tt})
            if zg < 0.35 or zg > 0.94:
                report["extreme_zg"].append({"calligrapher_id": cid, "char": ch, "zg": zg})
            # Score for visual spotlighting
            anom = 0.0
            tag = ""
            if len(ch) != 1:
                anom = 10.0; tag = "NON-1CHAR"
            elif tt > 3.2:
                anom = 5.0 + tt; tag = f"TT={tt:.2f}"
            elif zg < 0.38 or zg > 0.93:
                anom = 5.0 + abs(zg - 0.7) * 5; tag = f"ZG={zg:.2f}"
            elif is_zero and has_heng_class:
                anom = 7.5; tag = "KJ=0.0(DEG)"
            elif is_zero:
                anom = 2.0; tag = "NO-HENG"
            elif abs(kj) > 17.0:
                anom = 4.0 + abs(kj) / 10.0; tag = f"KJ={kj:+.1f}"
            if anom > 0:
                candidates.append((anom, tag, cid, ch, g))

        agg_kj = float(d.get("aggregate_stats", {}).get("kangjian_mean", 0.0))
        nz_mean = float(np.mean(nz_kj_vals)) if nz_kj_vals else 0.0
        report["total_glyphs"] += len(gs)
        report["zero_kj_total"] += zero_kj
        report["no_horizontal_total"] += no_h_zero
        report["degenerate_zero_kj_total"] += deg_zero
        report["fake_zero_kj_total"] = report["degenerate_zero_kj_total"]
        report["flag_mismatch_total"] += flag_mismatch
        report["files"][cid] = {
            "glyphs": len(gs),
            "kj_zero_count": zero_kj,
            "kj_zero_pct": round(100.0 * zero_kj / max(1, len(gs)), 1),
            "no_horizontal_count": no_h_zero,
            "degenerate_zero_count": deg_zero,
            "flag_mismatch_count": flag_mismatch,
            "agg_kangjian_mean": round(agg_kj, 2),
            "nonzero_kangjian_mean": round(nz_mean, 2),
            "agg_vs_valid_mean_deg": round(agg_kj - nz_mean, 2),
            "kj_dilution_deg": round(agg_kj - nz_mean, 2),
            "non_single_char_count": non1,
        }

    # Build a lightweight byte-offset index; only the <=12 picked tiles are fully parsed.
    locator = _build_raw_locator()
    candidates.sort(key=lambda x: -x[0])
    picked = []
    seen_bucket = set()
    seen_glyph = set()
    for item in candidates:
        cid, ch = item[2], item[3]
        bucket = (cid, item[1].split("=")[0])
        if bucket in seen_bucket or (cid, ch) in seen_glyph or (cid, ch) not in locator:
            continue
        seen_bucket.add(bucket)
        seen_glyph.add((cid, ch))
        picked.append(item)
        if len(picked) >= 12:
            break

    # Render contact sheet (6x2 @ 200px)
    f_title = _font(FONT_UI_BOLD, 24)
    f_sub = _font(FONT_UI_PATH, 14)
    f_cn = _font(FONT_CN_PATH, 14)
    f_sm = _font(FONT_UI_PATH, 12)
    TW, TH = 210, 270
    cols, rows = 6, 2
    W = cols * TW + 40
    H = 96 + rows * TH + 170
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)

    dr.rectangle([0, 0, W, 74], fill=(24, 30, 38))
    dr.text((20, 14), "Agent Stage 1 Audit — Keypoint Outliers, Kangjian Zero Classification & Non-Single Labels", fill=(245, 245, 245), font=f_title)
    dr.text(
        (20, 48),
        f"Scanned {report['total_glyphs']} glyphs | zero-kj: {report['zero_kj_total']} (no-H: {report['no_horizontal_total']}, degenerate: {report['degenerate_zero_kj_total']}) | non-1char: {len(report['non_single_char'])} | extreme_TT: {len(report['extreme_tt'])}",
        fill=(140, 225, 175),
        font=f_sub,
    )

    for idx, (anom, tag, cid, ch, kp_g) in enumerate(picked):
        r, c = divmod(idx, cols)
        x0 = 20 + c * TW
        y0 = 90 + r * TH
        dr.rectangle([x0, y0, x0 + TW - 10, y0 + TH - 10], fill=(255, 255, 255), outline=(215, 210, 200), width=1)
        g_raw = _load_raw_glyph(locator, cid, ch)
        tile = render_ink_canvas(g_raw, size=186, pad=10)
        tdr = ImageDraw.Draw(tile)
        sc = (186 - 20) / 1000.0
        # Draw ink bbox (blue), optical centroid (red cross), entry (green), exit (purple)
        bb = kp_g["structural_keypoints"]["ink_bbox"]
        tdr.rectangle([10 + bb[0] * sc, 10 + bb[1] * sc, 10 + bb[2] * sc, 10 + bb[3] * sc], outline=(40, 100, 210), width=1)
        oc = kp_g["structural_keypoints"]["optical_centroid"]
        cx, cy = 10 + oc[0] * sc, 10 + oc[1] * sc
        tdr.line([(cx - 5, cy), (cx + 5, cy)], fill=(220, 40, 40), width=2)
        tdr.line([(cx, cy - 5), (cx, cy + 5)], fill=(220, 40, 40), width=2)
        for st_k in kp_g.get("stroke_keypoints", []):
            ex, ey = st_k["entry_pt"]
            ox, oy = st_k["exit_pt"]
            tdr.ellipse([10 + ex * sc - 2, 10 + ey * sc - 2, 10 + ex * sc + 2, 10 + ey * sc + 2], fill=(22, 165, 65))
            tdr.rectangle([10 + ox * sc - 2, 10 + oy * sc - 2, 10 + ox * sc + 2, 10 + oy * sc + 2], fill=(150, 40, 185))
        sheet.paste(tile, (x0 + 7, y0 + 8))

        badge_col = (205, 45, 45) if ("NON-1" in tag or "TT=" in tag or "ZG=" in tag or "DEG" in tag) else (210, 125, 25)
        badge_w = 108 if "DEG" in tag else 89
        dr.rectangle([x0 + 7, y0 + 8, x0 + 7 + badge_w, y0 + 26], fill=badge_col)
        dr.text((x0 + 11, y0 + 10), tag, fill=(255, 255, 255), font=f_sm)

        dr.text((x0 + 8, y0 + 198), f"{cid[:16]} 「{ch}」", fill=(25, 25, 25), font=f_cn)
        sk = kp_g["style_keypoints"]
        tk = kp_g["structural_keypoints"]
        dr.text((x0 + 8, y0 + 219), f"KJ={sk['kangjian_deg']:+.1f}  ZG={tk['zhonggong_ratio']:.2f}  TT={sk['thick_thin_ratio']:.2f}", fill=(85, 85, 85), font=f_sm)
        sc_d = tk.get("stroke_count_delta")
        sc_ds = f"{sc_d:+d}" if sc_d is not None else "n/a"
        dr.text((x0 + 8, y0 + 236), f"strokes={len(kp_g['stroke_keypoints'])}  delta={sc_ds}", fill=(110, 110, 110), font=f_sm)

    # Bottom table: separate legit "no horizontal stroke" from true zero fallbacks.
    ty = 90 + rows * TH + 10
    dr.rectangle([20, ty, W - 20, H - 16], fill=(255, 255, 255), outline=(210, 205, 195), width=1)
    dr.text((34, ty + 8), "Kangjian Zero Audit (stroke_class=heng present? | zero angle = fallback):", fill=(30, 35, 45), font=f_sub)
    y_row = ty + 32
    items = list(report["files"].items())
    for i, (cid, st) in enumerate(items):
        col = i // 6
        row = i % 6
        rx = 34 + col * 620
        ry = y_row + row * 18
        warn = "  [DEG-ZERO]" if st["degenerate_zero_count"] > 0 else ""
        if st["non_single_char_count"] > 0:
            warn += f"  [NON-1CHAR={st['non_single_char_count']}]"
        txt = (
            f"{cid:28s} n={st['glyphs']:4d} | zero={st['kj_zero_count']:2d} "
            f"(noH={st['no_horizontal_count']:2d} deg={st['degenerate_zero_count']:2d}) "
            f"| agg={st['agg_kangjian_mean']:+5.1f} vs nz={st['nonzero_kangjian_mean']:+5.1f}{warn}"
        )
        dr.text((rx, ry), txt, fill=(185, 40, 40) if warn else (55, 55, 55), font=f_sm)

    out_p = VIS_DIR / "agent_s1_outliers_and_slots.jpg"
    sheet.save(out_p, quality=92)
    return report, out_p


def _load_stage2_native():
    """Run the production C++17 Stage 2 batch directly (no cache writes, no deepcopy)."""
    packed = acc.load_or_build_packed_corpora(CORPUS_DIR, s0, use_cache=False)
    pts_raw = packed["pts"]
    st_off = packed["stroke_offsets"]
    g_off = packed["glyph_st_offsets"]
    g_cat = packed["glyph_cat_id"]
    g_rsc = packed["glyph_ref_sc"]
    g_meta = packed["glyph_meta"]
    pts_opt, st_act, st_len, g_si, g_sd = acc.run_stage2_prior_native(
        pts_raw, st_off, g_off, g_cat, g_rsc
    )
    delta = np.linalg.norm(pts_opt[:, :2] - pts_raw[:, :2], axis=1)
    candidates = []
    for gi, m in enumerate(g_meta):
        s0_i, s1_i = int(g_off[gi]), int(g_off[gi + 1])
        chunks = []
        for s in range(s0_i, s1_i):
            if not st_act[s]:
                continue
            p0 = int(st_off[s])
            ln = int(st_len[s])
            if ln > 0:
                chunks.append(delta[p0 : p0 + ln])
        mean_disp = float(np.concatenate(chunks).mean()) if chunks else 0.0
        rev, hv, sub, frag, lig, hair = (int(v) for v in g_si[gi])
        wb, wa = float(g_sd[gi, 0]), float(g_sd[gi, 1])
        meta = {
            "rule_mode": "orthodox_hv_prior" if m["cat"] in ("kai", "clerical", "seal") else "running_cursive_adaptive",
            "reversed_strokes_fixed": rev,
            "hv_stabilized_strokes": hv,
            "corner_subseg_stabilized": sub,
            "micro_fragments_pruned": frag,
            "ligatures_preserved": lig,
            "hairpin_spikes_detangled": hair,
            "wobble_rms_before": round(wb, 2),
            "wobble_rms_after": round(wa, 2),
        }
        if rev > 0 or hv > 0 or sub > 0 or frag > 0 or hair > 0 or mean_disp > 1.0:
            score = mean_disp * 2.0 + rev * 1.5 + hv * 1.0 + hair * 0.5 + frag * 0.5 + sub * 0.5
            candidates.append({
                "score": score,
                "mean_disp": mean_disp,
                "cid": m["cid"],
                "cat": m["cat"],
                "char": m["char"],
                "meta": meta,
                "glyph_before": None,
                "glyph_after": None,
                "glyph_idx": gi,
            })
    ctx = {
        "engine": "cpp17_native",
        "packed": packed,
        "pts_raw": pts_raw,
        "pts_opt": pts_opt,
        "st_act": st_act,
        "st_len": st_len,
    }
    return candidates, ctx


def _load_stage2_python():
    """Fallback pure-Python Stage 2 audit (no deepcopy: apply_stage2_script_prior never mutates input)."""
    candidates = []
    for fname, w in s0.CORPUS_PROVENANCE_META.items():
        cid = w["calligrapher_id"]
        cat = w["script_category"]
        fp_c = CORPUS_DIR / fname
        if not fp_c.exists():
            continue
        with fp_c.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                g_raw = json.loads(line)
                ch = g_raw.get("char", "")
                if not ch or not g_raw.get("strokes"):
                    continue
                g_after, meta_raw = fp.apply_stage2_script_prior(g_raw, cat)
                disp = 0.0
                npts = 0
                for s_b, s_a in zip(g_raw.get("strokes", []), g_after.get("strokes", [])):
                    pb, pa = s_b.get("profile", []), s_a.get("profile", [])
                    for p1, p2 in zip(pb, pa):
                        disp += math.hypot(p2["x"] - p1["x"], p2["y"] - p1["y"])
                        npts += 1
                mean_disp = disp / max(1, npts)
                meta = {
                    "rule_mode": meta_raw.get("rule_mode", ""),
                    "reversed_strokes_fixed": int(meta_raw.get("reversed_strokes_fixed", 0)),
                    "hv_stabilized_strokes": int(meta_raw.get("hv_stabilized_strokes", 0)),
                    "corner_subseg_stabilized": int(meta_raw.get("corner_subseg_stabilized", 0)),
                    "micro_fragments_pruned": int(meta_raw.get("micro_fragments_pruned", 0)),
                    "ligatures_preserved": int(meta_raw.get("ligatures_preserved", 0)),
                    "hairpin_spikes_detangled": int(meta_raw.get("hairpin_spikes_detangled", 0)),
                    "wobble_rms_before": round(float(meta_raw.get("wobble_rms_before", 0.0)), 2),
                    "wobble_rms_after": round(float(meta_raw.get("wobble_rms_after", 0.0)), 2),
                }
                if (
                    meta["reversed_strokes_fixed"] > 0
                    or meta["hv_stabilized_strokes"] > 0
                    or meta["hairpin_spikes_detangled"] > 0
                    or meta["corner_subseg_stabilized"] > 0
                    or meta["micro_fragments_pruned"] > 0
                    or mean_disp > 1.0
                ):
                    score = (
                        mean_disp * 2.0
                        + meta["reversed_strokes_fixed"] * 1.5
                        + meta["hv_stabilized_strokes"] * 1.0
                        + meta["hairpin_spikes_detangled"] * 0.5
                        + meta["micro_fragments_pruned"] * 0.5
                        + meta["corner_subseg_stabilized"] * 0.5
                    )
                    candidates.append({
                        "score": score,
                        "mean_disp": mean_disp,
                        "cid": cid,
                        "cat": cat,
                        "char": ch,
                        "meta": meta,
                        "glyph_before": g_raw,
                        "glyph_after": g_after,
                        "glyph_idx": None,
                    })
    return candidates, {"engine": "python_fallback"}


def build_stage2_true_diff():
    """Run Stage 2 on the production path and render TRUE Before-Ink | After-Ink | Diff | Spine."""
    try:
        candidates, ctx = _load_stage2_native()
    except Exception as exc:  # noqa: BLE001 - audit must still run without native lib
        candidates, ctx = _load_stage2_python()
        ctx["native_error"] = f"{type(exc).__name__}: {exc}"
    engine = ctx["engine"]

    candidates.sort(key=lambda x: -x["score"])
    # Always include key previously-examined glyphs + top displacement glyphs across categories
    must_chars = {
        ("zhaomengfu_chibi", "卿"),
        ("caoquan_clerical", "世"),
        ("ouyangxun_jiuchenggong", "為"),
        ("seal_lezhilun", "良"),
        ("huizong_nongfang_scarce40", "霞"),
    }
    picked = []
    seen = set()
    for item in candidates:
        key = (item["cid"], item["char"])
        if key in must_chars and key not in seen:
            picked.append(item)
            seen.add(key)
    for item in candidates:
        key = (item["cid"], item["char"])
        if key not in seen:
            picked.append(item)
            seen.add(key)
        if len(picked) >= 8:
            break

    # Materialize before/after glyphs only for the picked tiles (8 instead of 1500 deepcopies).
    if ctx["engine"] == "cpp17_native":
        packed = ctx["packed"]
        for item in picked:
            gi = item["glyph_idx"]
            item["glyph_before"] = fp._reconstruct_glyph_from_packed(
                gi, ctx["pts_raw"], packed["stroke_offsets"], None, None,
                packed["glyph_st_offsets"], item["char"],
            )
            item["glyph_after"] = fp._reconstruct_glyph_from_packed(
                gi, ctx["pts_opt"], packed["stroke_offsets"], ctx["st_len"], ctx["st_act"],
                packed["glyph_st_offsets"], item["char"],
            )

    SZ = 210
    PAD = 12
    ROW_H = SZ + 34
    W = 240 + 4 * (SZ + 10) + 20
    H = 92 + len(picked) * ROW_H + 16
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)
    f_title = _font(FONT_UI_BOLD, 22)
    f_sub = _font(FONT_UI_PATH, 14)
    f_cn = _font(FONT_CN_PATH, 15)
    f_sm = _font(FONT_UI_PATH, 12)

    dr.rectangle([0, 0, W, 72], fill=(24, 30, 38))
    dr.text((20, 13), "Agent Stage 2 TRUE Ink Diff — Before Ink | After Ink | Pixel Diff | Spine Shift", fill=(245, 245, 245), font=f_title)
    dr.text((20, 45), f"Red=Removed Ink | Green=Added Ink | Orange=Before Spine | Blue=After Spine | Found {len(candidates)} modified glyphs | Engine={engine}", fill=(140, 225, 175), font=f_sub)

    headers = ["1. Raw Ink (Before)", "2. Stage 2 Ink (After)", "3. Pixel Diff (R-/G+)", "4. Spine (Org->Blue)"]
    for ci, htxt in enumerate(headers):
        dr.text((240 + ci * (SZ + 10) + 24, 74), htxt, fill=(45, 50, 60), font=f_sm)

    diff_stats = []
    for ri, item in enumerate(picked):
        y0 = 96 + ri * ROW_H
        cid, cat, ch = item["cid"], item["cat"], item["char"]
        meta = item["meta"]
        mean_disp = item["mean_disp"]
        g_b, g_a = item["glyph_before"], item["glyph_after"]
        dr.rectangle([14, y0, W - 14, y0 + ROW_H - 8], fill=(255, 255, 255), outline=(218, 212, 204), width=1)
        im_b = render_ink_canvas(g_b, size=SZ, pad=PAD)
        im_a = render_ink_canvas(g_a, size=SZ, pad=PAD)
        im_d = make_diff_heatmap(im_b, im_a)
        im_s = render_spine_overlay(im_a, g_b, g_a, size=SZ, pad=PAD)

        # Compute pixel IoU & changed pixel %
        ab = np.array(im_b.convert("L")) < 200
        aa = np.array(im_a.convert("L")) < 200
        inter = int((ab & aa).sum())
        union = int((ab | aa).sum())
        rem = int((ab & (~aa)).sum())
        add = int(((~ab) & aa).sum())
        iou = inter / max(1, union)

        dr.text((24, y0 + 28), f"{cid[:20]}", fill=(35, 35, 35), font=f_sm)
        dr.text((24, y0 + 48), f"「{ch}」  ({cat})", fill=(20, 20, 20), font=f_cn)
        dr.text((24, y0 + 76), f"mean_disp = {mean_disp:.2f} u", fill=(180, 60, 25), font=f_sm)
        dr.text((24, y0 + 96), f"IoU = {iou:.3f}", fill=(60, 80, 120), font=f_sm)
        dr.text((24, y0 + 116), f"rem={rem}px  add={add}px", fill=(90, 90, 90), font=f_sm)
        dr.text((24, y0 + 138), f"rev={meta['reversed_strokes_fixed']} hv={meta['hv_stabilized_strokes']} hair={meta['hairpin_spikes_detangled']}", fill=(70, 70, 70), font=f_sm)
        dr.text((24, y0 + 158), f"sub={meta['corner_subseg_stabilized']} prune={meta['micro_fragments_pruned']} lig={meta['ligatures_preserved']}", fill=(70, 70, 70), font=f_sm)
        dr.text((24, y0 + 178), f"wob: {meta['wobble_rms_before']:.1f}->{meta['wobble_rms_after']:.1f}", fill=(30, 120, 60), font=f_sm)

        for ci, tim in enumerate([im_b, im_a, im_d, im_s]):
            sheet.paste(tim, (240 + ci * (SZ + 10), y0 + 10))

        diff_stats.append({
            "calligrapher_id": cid,
            "category": cat,
            "char": ch,
            "mean_disp_u": round(mean_disp, 2),
            "pixel_iou": round(iou, 3),
            "removed_px": rem,
            "added_px": add,
            "rule_mode": meta.get("rule_mode", ""),
            "reversed_strokes_fixed": meta["reversed_strokes_fixed"],
            "hv_stabilized_strokes": meta["hv_stabilized_strokes"],
            "corner_subseg_stabilized": meta["corner_subseg_stabilized"],
            "micro_fragments_pruned": meta["micro_fragments_pruned"],
            "ligatures_preserved": meta["ligatures_preserved"],
            "hairpin_spikes_detangled": meta["hairpin_spikes_detangled"],
            "wobble_rms_before": meta["wobble_rms_before"],
            "wobble_rms_after": meta["wobble_rms_after"],
        })

    out_p = VIS_DIR / "agent_s2_true_ink_diff.jpg"
    sheet.save(out_p, quality=92)
    report = {
        "engine": engine,
        "modified_glyphs_found": len(candidates),
        "top_diff_rows": diff_stats,
    }
    if ctx.get("native_error"):
        report["native_error"] = ctx["native_error"]
    return report, out_p


def build_stage3_atom_deepcheck():
    """Zero-clipping 6x6 matrix of 5 categories + shoujin substyle with +/-1 sigma band & warning badges."""
    rows_spec = [
        ("Kai (楷书)", CAT_DIR / "kai.master_skeleton.json", (35, 105, 195)),
        ("Running (行书)", CAT_DIR / "running.master_skeleton.json", (35, 145, 95)),
        ("Cursive (草书)", CAT_DIR / "cursive.master_skeleton.json", (130, 70, 175)),
        ("Clerical (隶书)", CAT_DIR / "clerical.master_skeleton.json", (185, 105, 35)),
        ("Seal (篆书)", CAT_DIR / "seal.master_skeleton.json", (190, 50, 50)),
        ("Shoujin (瘦金)", CAT_DIR / "substyles" / "shoujin_under_kai.master_skeleton.json", (30, 125, 130)),
    ]
    stypes = ["heng", "shu", "pie", "na", "dian", "ti"]
    CW, CH = 190, 195
    LEFT = 180
    W = LEFT + 6 * CW + 20
    H = 88 + 6 * CH + 20
    sheet = Image.new("RGB", (W, H), (245, 242, 236))
    dr = ImageDraw.Draw(sheet)
    f_title = _font(FONT_UI_BOLD, 22)
    f_sub = _font(FONT_UI_PATH, 14)
    f_cn = _font(FONT_CN_PATH, 15)
    f_sm = _font(FONT_UI_PATH, 11)

    dr.rectangle([0, 0, W, 72], fill=(24, 30, 38))
    dr.text((20, 13), "Agent Stage 3 Atom Deep-Check — Zero-Clipping 6x6 Matrix with ±1σ Band & Warnings", fill=(245, 245, 245), font=f_title)
    dr.text((20, 45), "Blue/Gray band = ±1σ spread | Red = LOW-N (<15), LOW-CONF (<0.60), HIGH-BOW, missing/non-finite data or NO-RADICALS", fill=(140, 225, 175), font=f_sub)

    warnings = []
    for ri, (label, path, col) in enumerate(rows_spec):
        d = json.loads(path.read_text(encoding="utf-8"))
        y0 = 84 + ri * CH
        rad_count = len(d.get("radicals", {}))
        no_radicals = rad_count == 0
        if no_radicals:
            warnings.append({
                "category": label, "stroke_type": "ALL", "n": 0, "conf": 0.0,
                "ang_deg": 0.0, "max_abs_d_perp": 0.0,
                "flags": ["NO-RADICALS"],
            })
        dr.rectangle([12, y0 + 2, LEFT - 8, y0 + CH - 6], fill=(255, 255, 255), outline=(205, 45, 45) if no_radicals else (215, 210, 200), width=2 if no_radicals else 1)
        dr.rectangle([12, y0 + 2, 18, y0 + CH - 6], fill=col)
        dr.text((26, y0 + 30), label, fill=(25, 25, 25), font=f_cn)
        mm = d.get("macro_metrics", {})
        dr.text((26, y0 + 62), f"KJ={mm.get('kangjian_mean_deg', mm.get('kangjian_mean', 0)):+.1f}°", fill=(70, 70, 70), font=f_sm)
        dr.text((26, y0 + 80), f"ZG={mm.get('zhonggong_mean', 0):.2f}", fill=(70, 70, 70), font=f_sm)
        dr.text((26, y0 + 98), f"AR={mm.get('aspect_mean', 0):.2f}", fill=(70, 70, 70), font=f_sm)
        dr.text((26, y0 + 116), f"radicals={rad_count}" + (" (!)" if no_radicals else ""), fill=(185, 40, 40) if no_radicals else (95, 95, 95), font=f_sm)

        atoms = d.get("stroke_atoms", {})
        for ci, st in enumerate(stypes):
            x0 = LEFT + ci * CW
            at = atoms.get(st, {})
            n = int(at.get("sample_count", 0))
            conf = float(at.get("confidence", 0.0))
            ang = float(at.get("angle_mean_deg", 0.0))
            dp = list(at.get("d_perp_mean", at.get("d_perp", [])))
            dp_var = list(at.get("d_perp_var", [0.0] * len(dp)))
            rn = list(at.get("r_norm_mean", at.get("r_norm", [])))

            low_n = n < 15
            low_c = conf < 0.60
            max_abs_dp = max((abs(v) for v in dp), default=0.0)
            high_bow = max_abs_dp > 0.14 and st in ("heng", "shu", "ti")
            missing_data = not dp or not rn or not dp_var
            nonfinite = False
            if dp or dp_var or rn:
                vals = [float(v) for v in (dp + dp_var + rn + [ang, conf])]
                nonfinite = any(not math.isfinite(v) for v in vals)
            is_warn = low_n or low_c or high_bow or missing_data or nonfinite
            if is_warn:
                flags = [f for f, cond in [
                    ("LOW-N", low_n), ("LOW-CONF", low_c), ("HIGH-BOW", high_bow),
                    ("MISSING-DATA", missing_data), ("NON-FINITE", nonfinite),
                ] if cond]
                warnings.append({
                    "category": label, "stroke_type": st, "n": n, "conf": round(conf, 2),
                    "ang_deg": round(ang, 1), "max_abs_d_perp": round(max_abs_dp, 3),
                    "flags": flags,
                })

            border = (210, 50, 50) if is_warn else (218, 212, 204)
            dr.rectangle([x0 + 2, y0 + 2, x0 + CW - 6, y0 + CH - 6], fill=(255, 255, 255), outline=border, width=2 if is_warn else 1)

            # Safe inner canvas for atom plot: y in [y0+28, y0+CH-34]
            plot_l, plot_t, plot_r, plot_b = x0 + 16, y0 + 30, x0 + CW - 20, y0 + CH - 34
            pcx, pcy = 0.5 * (plot_l + plot_r), 0.5 * (plot_t + plot_b)
            plen = 104.0 if st != "dian" else 52.0
            rad_a = math.radians(ang)
            ux, uy = math.cos(rad_a), math.sin(rad_a)
            nx, ny = -uy, ux

            if dp:
                m = len(dp)
                mean_pts = []
                hi_pts, lo_pts = [], []
                for k in range(m):
                    t = (k / max(1, m - 1)) - 0.5
                    sig = math.sqrt(max(0.0, float(dp_var[k]) if k < len(dp_var) else 0.0))
                    off = float(dp[k])
                    mx = pcx + t * plen * ux + off * plen * nx
                    my = pcy + t * plen * uy + off * plen * ny
                    mean_pts.append((mx, my))
                    hi_pts.append((pcx + t * plen * ux + (off + sig) * plen * nx, pcy + t * plen * uy + (off + sig) * plen * ny))
                    lo_pts.append((pcx + t * plen * ux + (off - sig) * plen * nx, pcy + t * plen * uy + (off - sig) * plen * ny))

                # Auto-fit inside safe plot box so vertical/curved strokes NEVER clip labels
                all_x = [p[0] for p in mean_pts + hi_pts + lo_pts]
                all_y = [p[1] for p in mean_pts + hi_pts + lo_pts]
                bx0, bx1, by0, by1 = min(all_x), max(all_x), min(all_y), max(all_y)
                bw, bh = max(1.0, bx1 - bx0), max(1.0, by1 - by0)
                max_w, max_h = (plot_r - plot_l) - 18, (plot_b - plot_t) - 18
                fit = min(1.0, max_w / bw, max_h / bh)
                def _fit(pt):
                    return (pcx + (pt[0] - 0.5 * (bx0 + bx1)) * fit, pcy + (pt[1] - 0.5 * (by0 + by1)) * fit)

                hi_f = [_fit(p) for p in hi_pts]
                lo_f = [_fit(p) for p in lo_pts]
                mean_f = [_fit(p) for p in mean_pts]
                dr.polygon(hi_f + list(reversed(lo_f)), fill=(228, 234, 244))
                # Draw subtle ink width segments
                for k in range(m - 1):
                    rk = float(rn[k]) if k < len(rn) else 0.08
                    w_px = max(2, min(14, int(round(rk * 115.0 * fit))))
                    dr.line([mean_f[k], mean_f[k + 1]], fill=(30, 32, 36), width=w_px)
                dr.line(mean_f, fill=col, width=2)
                # Entry green dot, exit purple dot
                dr.ellipse([mean_f[0][0] - 3, mean_f[0][1] - 3, mean_f[0][0] + 3, mean_f[0][1] + 3], fill=(22, 165, 65))
                dr.ellipse([mean_f[-1][0] - 3, mean_f[-1][1] - 3, mean_f[-1][0] + 3, mean_f[-1][1] + 3], fill=(150, 40, 185))

            # Clean non-overlapping header & footer text
            dr.text((x0 + 8, y0 + 7), f"{st} (n={n})", fill=(25, 25, 25), font=f_sm)
            if is_warn:
                if low_n:
                    badge = "LOW-N"
                elif missing_data:
                    badge = "MISSING"
                elif nonfinite:
                    badge = "NON-FIN"
                elif high_bow:
                    badge = "HIGH-BOW"
                else:
                    badge = "LOW-C"
                dr.rectangle([x0 + CW - 66, y0 + 6, x0 + CW - 10, y0 + 21], fill=(205, 45, 45))
                dr.text((x0 + CW - 61, y0 + 7), badge, fill=(255, 255, 255), font=f_sm)
            dr.text((x0 + 8, y0 + CH - 24), f"ang={ang:+.0f}° c={conf:.2f} bow={max_abs_dp:.2f}", fill=(85, 85, 85), font=f_sm)

    out_p = VIS_DIR / "agent_s3_atoms_with_variance.jpg"
    sheet.save(out_p, quality=92)
    return {"atom_warnings": warnings}, out_p


def main():
    VIS_DIR.mkdir(parents=True, exist_ok=True)
    s1_rep, p1 = build_stage1_audit()
    s2_rep, p2 = build_stage2_true_diff()
    s3_rep, p3 = build_stage3_atom_deepcheck()

    full_rep = {
        "stage1": s1_rep,
        "stage2_true_diff": s2_rep,
        "stage3_atoms": s3_rep,
    }
    rep_p = VIS_DIR / "agent_s13_audit_report.json"
    rep_p.write_text(json.dumps(full_rep, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote {p1.name} ({p1.stat().st_size // 1024} KB)")
    print(f"Wrote {p2.name} ({p2.stat().st_size // 1024} KB)")
    print(f"Wrote {p3.name} ({p3.stat().st_size // 1024} KB)")
    print(f"Wrote {rep_p.name}")
    print(
        "Stage 1 zero-kangjian:", s1_rep["zero_kj_total"], "/", s1_rep["total_glyphs"],
        f"(no-horizontal={s1_rep['no_horizontal_total']}, degenerate={s1_rep['degenerate_zero_kj_total']})",
    )
    print("Stage 1 non-single-char:", len(s1_rep["non_single_char"]))
    print("Stage 2 modified glyphs found:", s2_rep["modified_glyphs_found"], "engine:", s2_rep.get("engine"))
    print("Stage 3 atom warnings:", len(s3_rep["atom_warnings"]))
    for w in s3_rep["atom_warnings"]:
        print(" ", w)


if __name__ == "__main__":
    main()
