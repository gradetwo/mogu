"""L1 5-category full-charset skeleton builder (observed + mixed + assembled) & degeneracy auditor."""

from __future__ import annotations

import gzip
import hashlib
import copy
import json
import math
import os
import pickle
import tempfile
import time
from array import array
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from mogu.parallel import resolve_workers
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import is_allowed_in_category_skeleton, provenance_weight
from mogu.ir import fast_json
from mogu.ir.canonical import atomic_write_json, canonical_script, sha256_json
from mogu.ir.geometry_quality import ir_geometry_metrics, is_low_geometry
from mogu.stats.alignment import (
    compute_pca_modes,
    match_strokes_hungarian,
    resample_centerline,
    stroke_geometry_tokens,
)
from mogu.stats.robust import robust_summary
from mogu.stats.cross_char_guard import compute_cross_char_duplicate_sources
from mogu.stats.advanced import (
    aggregate_advanced_features,
    extract_glyph_advanced_features,
    flatten_advanced_features,
    observation_policy_for_ir,
    ADVANCED_FEATURE_KEYS,
)
from mogu.stats.hierarchical import estimate_variance_components, shrink_covariance
from mogu.stats.skeleton_quality import is_degenerate_skeleton_strokes, is_placeholder_radical
from mogu.stats.component_templates import (
    adapt_component_cross_slot,
    extract_component_templates,
    extract_skeleton_record_template,
    extract_whole_char_template,
    load_chassis_map,
    map_template_to_box,
    normalize_ir_for_components,
    select_component_template,
)
from mogu.store.repository import Repository

# Canonical slot bounding boxes in 1000x1000 em square for each IDS operator
# Hand-curated thin skeletons for standalone GB2312 radicals whose L0 chassis
# stroke priors or IDS decomposition are wrong (e.g. 彐 was described as two
# vertical bars across one horizontal -> rendered like 廾, 巛 as two竖一横,
# 衤 with an oversized horizontal).  Used only when the character has zero
# observed glyphs (assembled branch), as the last-resort geometric scaffold.
_EXPLICIT_SKELETON_STROKES: dict[str, list[tuple[str, list[list[float]]]]] = {
    "彐": [
        ("heng", [[170.0, 190.0], [830.0, 190.0]]),   # 横折·上横
        ("shu", [[830.0, 190.0], [800.0, 810.0]]),    # 横折·右竖
        ("heng", [[170.0, 500.0], [800.0, 500.0]]),   # 中横
        ("heng", [[140.0, 810.0], [800.0, 810.0]]),   # 底横
    ],
    "巛": [
        ("pie", [[300.0, 140.0], [250.0, 500.0], [220.0, 860.0]]),
        ("pie", [[520.0, 140.0], [470.0, 500.0], [440.0, 860.0]]),
        ("pie", [[740.0, 140.0], [690.0, 500.0], [660.0, 860.0]]),
    ],
    "衤": [
        ("dian", [[430.0, 110.0], [485.0, 215.0]]),                   # 点
        ("heng", [[230.0, 325.0], [650.0, 300.0], [250.0, 465.0], [210.0, 545.0]]),  # 横撇
        ("shu", [[335.0, 430.0], [335.0, 860.0]]),                    # 竖
        ("pie", [[560.0, 455.0], [440.0, 860.0]]),                    # 撇
        ("dian", [[635.0, 515.0], [755.0, 645.0]]),                   # 点
    ],
    # Basic standalone radicals / simple characters that the statistical chassis
    # assembly frequently mangled (v14b audit: 十 became a single bar, 凵 became 山,
    # 丸 lost its dot, 忄/钅 collapsed to bars, 厶/冖/口/彳 lost strokes).  These
    # entries override only the assembled branch (zero observed glyphs), so real
    # calligraphy is never replaced; they provide a structurally valid fallback.
    "十": [
        ("heng", [[170.0, 430.0], [830.0, 440.0]]),
        ("shu", [[500.0, 110.0], [500.0, 890.0]]),
    ],
    "凵": [
        ("shu", [[250.0, 170.0], [250.0, 790.0], [760.0, 795.0]]),  # 竖折
        ("shu", [[760.0, 190.0], [760.0, 795.0]]),
    ],
    "丸": [
        ("pie", [[500.0, 110.0], [440.0, 450.0], [260.0, 820.0]]),
        ("heng", [[400.0, 470.0], [680.0, 455.0], [690.0, 690.0], [730.0, 790.0], [790.0, 740.0]]),  # 横折弯钩
        ("dian", [[470.0, 570.0], [580.0, 670.0]]),
    ],
    "忄": [
        ("dian", [[300.0, 300.0], [230.0, 430.0]]),
        ("shu", [[500.0, 110.0], [500.0, 890.0]]),
        ("dian", [[650.0, 300.0], [740.0, 420.0]]),
    ],
    "钅": [
        ("pie", [[460.0, 110.0], [300.0, 360.0]]),
        ("heng", [[330.0, 370.0], [660.0, 355.0]]),
        ("heng", [[290.0, 510.0], [640.0, 495.0]]),
        ("heng", [[270.0, 650.0], [640.0, 635.0]]),
        ("shu", [[500.0, 510.0], [500.0, 860.0], [680.0, 750.0]]),  # 竖提
    ],
    "厶": [
        ("pie", [[540.0, 180.0], [360.0, 500.0], [300.0, 760.0], [720.0, 780.0]]),  # 撇折
        ("dian", [[640.0, 380.0], [760.0, 540.0]]),
    ],
    "冖": [
        ("dian", [[290.0, 230.0], [235.0, 350.0]]),
        ("heng", [[290.0, 320.0], [760.0, 310.0], [780.0, 460.0]]),  # 横钩
    ],
    "口": [
        ("shu", [[250.0, 240.0], [265.0, 800.0]]),
        ("heng", [[250.0, 250.0], [760.0, 245.0], [770.0, 790.0]]),  # 横折
        ("heng", [[270.0, 760.0], [770.0, 750.0]]),
    ],
    "彳": [
        ("pie", [[540.0, 140.0], [310.0, 380.0]]),
        ("pie", [[520.0, 340.0], [270.0, 600.0]]),
        ("shu", [[490.0, 450.0], [500.0, 880.0]]),
    ],
    "平": [
        ("heng", [[230.0, 210.0], [770.0, 200.0]]),
        ("dian", [[320.0, 260.0], [285.0, 350.0]]),
        ("pie", [[690.0, 260.0], [730.0, 350.0]]),
        ("heng", [[260.0, 430.0], [740.0, 420.0]]),
        ("shu", [[500.0, 420.0], [500.0, 890.0]]),
    ],
}

# Semantic aliases for simplified/traditional radical variants so missing L1
# templates borrow a real calligraphic radical before ever falling back.
_RADICAL_TEMPLATE_ALIASES: dict[str, tuple[str, ...]] = {
    "钅": ("金",),
    "讠": ("言",),
    "氵": ("水",),
    "亻": ("人",),
    "扌": ("手",),
    "忄": ("心",),
    "艹": ("艸",),
    "辶": ("辵",),
    "车": ("車",),
    "马": ("馬",),
    "鸟": ("鳥",),
    "鱼": ("魚",),
    "贝": ("貝",),
    "见": ("見",),
    "页": ("頁",),
    "饣": ("食",),
    "纟": ("糸",),
    # Traditional / variant radicals seen in full-charset seal & clerical text:
    # the template bank is built from observed glyphs (mostly simplified labels),
    # so reverse-map traditional forms back to their simplified/variant templates.
    "訁": ("言", "讠"),
    "言": ("讠",),
    "釒": ("金", "钅"),
    "金": ("钅",),
    "飠": ("食", "饣"),
    "鳥": ("鸟",),
    "馬": ("马",),
    "門": ("门",),
    "龍": ("龙",),
    "韋": ("韦",),
    "齒": ("齿",),
    "見": ("见",),
    "貝": ("贝",),
    "頁": ("页",),
    "魚": ("鱼",),
    "車": ("车",),
    "長": ("长",),
    "風": ("风",),
    "麥": ("麦",),
    "黃": ("黄",),
    "齊": ("齐",),
    "華": ("华",),
    "萬": ("万",),
    "與": ("与",),
    "東": ("东",),
    "樂": ("乐",),
    "會": ("会",),
    "糸": ("纟",),
    "艸": ("艹",),
    "辵": ("辶",),
    "水": ("氵",),
    "人": ("亻",),
    "手": ("扌",),
    "心": ("忄",),
}

# Babelstone IDS table (Unicode 16) gives recursive decompositions for radicals that
# are absent from the 10k chassis (especially traditional and Extension-B components).
_IDS_OPS: dict[str, int] = {
    "⿰": 2, "⿱": 2, "⿲": 3, "⿳": 3,
    "⿴": 2, "⿵": 2, "⿶": 2, "⿷": 2,
    "⿸": 2, "⿹": 2, "⿺": 2, "⿻": 2,
}
_BABELSTONE_IDS: dict[str, list[str]] | None = None


def _is_cjk_id_char(ch: str) -> bool:
    if not ch:
        return False
    cp = ord(ch)
    return (
        0x2E80 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2FA1F
        or 0x30000 <= cp <= 0x323AF
    )


def _load_babelstone_ids() -> dict[str, list[str]]:
    global _BABELSTONE_IDS
    if _BABELSTONE_IDS is not None:
        return _BABELSTONE_IDS
    out: dict[str, list[str]] = {}
    try:
        path = Path(__file__).resolve().parents[3] / "registry" / "reference" / "babelstone_ids.txt"
        if path.exists():
            with path.open("r", encoding="utf-8-sig", errors="ignore") as fh:
                for line in fh:
                    if not line.startswith("U+"):
                        continue
                    cols = line.rstrip("\n").split("\t")
                    if len(cols) < 3:
                        continue
                    ch = cols[1]
                    alts: list[str] = []
                    for raw in cols[2:]:
                        raw = raw.strip()
                        if not raw.startswith("^"):
                            continue
                        body = raw[1:].split("$", 1)[0].strip()
                        if not body or any(x in body for x in "{}？〾≠*[]"):
                            continue
                        alts.append(body)
                    if alts:
                        out[ch] = alts
    except Exception:
        out = {}
    _BABELSTONE_IDS = out
    return out


def _parse_ids_span(s: str, i: int = 0) -> tuple[str, int] | None:
    if i >= len(s):
        return None
    ch = s[i]
    if ch in _IDS_OPS:
        n = _IDS_OPS[ch]
        kids: list[str] = []
        pos = i + 1
        for _ in range(n):
            r = _parse_ids_span(s, pos)
            if r is None:
                return None
            tok, pos = r
            kids.append(tok)
        return ch + "".join(kids), pos
    if _is_cjk_id_char(ch):
        return ch, i + 1
    return None


def _parse_ids_expr(expr: str) -> tuple[str, list[str]] | None:
    """Parse a prefix IDS expression into (top_op, direct_children_as_strings)."""
    if not expr:
        return None
    top = expr[0]
    if top not in _IDS_OPS:
        return None
    parsed = _parse_ids_span(expr, 0)
    if parsed is None or parsed[1] != len(expr):
        return None
    # Re-tokenize direct children to keep nested children as IDS strings.
    n = _IDS_OPS[top]
    kids: list[str] = []
    pos = 1
    for _ in range(n):
        r = _parse_ids_span(expr, pos)
        if r is None:
            return None
        tok, pos = r
        kids.append(tok)
    return top, kids


def _babelstone_specs(radical: str) -> list[tuple[str, list[str]]]:
    if not radical:
        return []
    alts = _load_babelstone_ids().get(radical) or []
    out: list[tuple[str, list[str]]] = []
    for alt in alts:
        parsed = _parse_ids_expr(alt)
        if parsed is None:
            continue
        out.append(parsed)
    return out


def _explicit_skeleton_strokes(ch: str, stroke_stats: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Build thin-skeleton stroke dicts for a curated radical, or ``[]`` if unknown."""
    spec = _EXPLICIT_SKELETON_STROKES.get(ch)
    if not spec:
        return []
    out: list[dict[str, Any]] = []
    for kind, pts in spec:
        w = 27.0
        try:
            st = (stroke_stats or {}).get(kind) or {}
            wm = st.get("width_mean_em") or {}
            if isinstance(wm, dict) and wm.get("median") is not None:
                w = float(wm["median"])
        except (TypeError, ValueError, AttributeError):
            pass
        w = max(9.0, min(34.0, w))
        out.append({
            "index": len(out) + 1,
            "kind": kind,
            "slot": 0,
            "n": 0,
            "centerline_mean_em": [[round(float(x), 2), round(float(y), 2)] for x, y in pts],
            "centerline_std_em": 0.0,
            "width_mean_em": round(w, 2),
            "fallback": True,
            "pca_modes": [],
        })
    return out


OP_SLOT_LAYOUTS: dict[str, list[list[float]]] = {
    "single": [[120.0, 110.0, 880.0, 890.0]],
    "⿰": [[95.0, 110.0, 465.0, 890.0], [495.0, 110.0, 905.0, 890.0]],
    "⿱": [[120.0, 95.0, 880.0, 465.0], [120.0, 495.0, 880.0, 905.0]],
    "⿲": [[80.0, 115.0, 340.0, 885.0], [365.0, 115.0, 635.0, 885.0], [660.0, 115.0, 920.0, 885.0]],
    "⿳": [[120.0, 85.0, 880.0, 340.0], [120.0, 365.0, 880.0, 635.0], [120.0, 660.0, 880.0, 915.0]],
    "⿴": [[100.0, 100.0, 900.0, 900.0], [260.0, 260.0, 740.0, 740.0]],
    "⿵": [[100.0, 100.0, 900.0, 900.0], [250.0, 290.0, 750.0, 860.0]],
    "⿶": [[100.0, 100.0, 900.0, 900.0], [250.0, 140.0, 750.0, 720.0]],
    "⿷": [[100.0, 100.0, 900.0, 900.0], [290.0, 240.0, 860.0, 760.0]],
    "⿸": [[100.0, 100.0, 900.0, 900.0], [310.0, 310.0, 870.0, 870.0]],
    "⿹": [[100.0, 100.0, 900.0, 900.0], [130.0, 310.0, 690.0, 870.0]],
    "⿺": [[100.0, 100.0, 900.0, 900.0], [320.0, 140.0, 870.0, 700.0]],
    "⿻": [[120.0, 120.0, 880.0, 880.0], [180.0, 180.0, 820.0, 820.0]],
}

_STYLE_FIELD_DOMAINS = {
    "entry_style": {"lufeng", "cangfeng", "cantou", "zhufeng", "qiefeng", "xuanzhen", "chuilu"},
    "exit_style": {"chufeng", "huifeng", "chuilu", "xuanzhen", "yanwei", "zhuan_round", "dunbi"},
    "corner_style": {"round", "square_chisel", "auto", "zhuan_uniform"},
    "edge_mode": {"smooth", "rough", "crisp", "dry", "feathered"},
}


def _filter_style_dist(field: str, dist: dict[str, Any]) -> dict[str, float]:
    """Drop cross-domain legacy labels (e.g. old Stage2 reversed 'huifeng' on entry)."""
    dom = _STYLE_FIELD_DOMAINS.get(field)
    out: dict[str, float] = {}
    for k, v in dist.items():
        lbl = str(k).strip().lower()
        if dom is not None and lbl not in dom:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(fv) and fv > 0:
            out[lbl] = out.get(lbl, 0.0) + fv
    return out


_STROKE_FIELDS = (
    "chord_angle_deg", "arc_chord_ratio", "thick_thin_ratio", "width_mean_em",
    "entry_width_ratio", "exit_width_ratio",
)
_ADV_WIDTH_KEYS = {
    "hierarchy_stroke_contrast_vh_log", "hierarchy_primary_dominance",
    "tip_entry_slope", "tip_exit_decay", "tip_corner_overshoot", "tip_max_turn_deg",
    "ns_bw_centroid_dx", "ns_bw_centroid_dy",
} | {f"kin_curv_legendre_{i}" for i in range(5)} | {f"kin_logw_legendre_{i}" for i in range(5)} | {f"kin_asym_legendre_{i}" for i in range(5)}

SCRIPT_ZHONGGONG_PRIOR = {
    "kai": 0.36,
    "running": 0.38,
    "clerical": 0.42,
    "seal": 0.34,
    "cursive": 0.35,
}


def _default_stroke_centerline(kind: str, box: list[float], idx: int, total: int) -> list[list[float]]:
    """Deterministic thin scaffold stroke with per-lane spread for fallback components.

    Earlier revisions put every repeated ``pie``/``na`` on the same diagonal and every
    ``shu`` on one of a few lanes; with global median widths (~76em) that turned the
    fallback component into solid bars.  Every stroke kind now gets a distinct lane
    and a modest inset, so fallback scaffolds remain open and never collapse.
    """
    x0, y0, x1, y1 = box
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    n = max(1, int(total))
    frac = (idx + 0.5) / float(n)
    spread = (idx / max(1, n - 1)) if n > 1 else 0.5
    if kind in ("heng", "ti"):
        y = y0 + bh * (0.14 + 0.72 * frac)
        dy = -0.06 * bh if kind == "heng" else -0.18 * bh
        inset = 0.08 + 0.10 * spread
        return [[round(x0 + inset * bw, 2), round(y - dy * 0.5, 2)], [round(x1 - inset * bw, 2), round(y + dy * 0.5, 2)]]
    if kind == "shu":
        x = x0 + bw * (0.14 + 0.72 * frac)
        return [[round(x, 2), round(y0 + 0.10 * bh, 2)], [round(x, 2), round(y1 - 0.10 * bh, 2)]]
    if kind == "pie":
        top_x = x0 + bw * (0.30 + 0.50 * frac)
        bot_x = x0 + bw * (0.10 + 0.35 * frac)
        return [[round(top_x, 2), round(y0 + 0.12 * bh, 2)], [round(bot_x, 2), round(y1 - 0.12 * bh, 2)]]
    if kind == "na":
        top_x = x0 + bw * (0.18 + 0.30 * frac)
        bot_x = x0 + bw * (0.55 + 0.32 * frac)
        return [[round(top_x, 2), round(y0 + 0.15 * bh, 2)], [round(bot_x, 2), round(y1 - 0.12 * bh, 2)]]
    cx = x0 + bw * (0.25 + 0.50 * frac)
    cy = y0 + bh * (0.20 + 0.55 * frac)
    return [[round(cx - 0.06 * bw, 2), round(cy - 0.08 * bh, 2)], [round(cx + 0.06 * bw, 2), round(cy + 0.10 * bh, 2)]]


def _load_l0_chassis(cfg: MoguConfig) -> list[dict[str, Any]]:
    chassis_path = cfg.paths.layer0_dir / "chassis_10k.jsonl"
    if not chassis_path.exists():
        raise FileNotFoundError(f"L0 chassis not found at {chassis_path}; run migrate_l0_chassis first.")
    rows: list[dict[str, Any]] = []
    with chassis_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _stroke_bbox(stroke: dict[str, Any]) -> list[float] | None:
    pts = stroke.get("centerline_em") or []
    if not pts:
        return None
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    return [min(xs), min(ys), max(xs), max(ys)]


def _median_bbox(items: list[dict[str, Any]]) -> list[float] | None:
    boxes = [x["bbox_em"] for x in items if x.get("bbox_em")]
    if not boxes:
        return None
    arr = np.asarray(boxes, dtype=np.float64)
    med = np.median(arr, axis=0)
    return [round(float(v), 2) for v in med]



_CAT_WORKER_CHASSIS: dict[str, Any] = {}
_CAT_WORKER_PROV_WEIGHTS: dict[str, float] = {}
_CAT_WORKER_WHOLE_NEEDED: set[str] = set()


def _collect_whole_char_needed(chassis_map: dict[str, Any]) -> set[str]:
    """Characters that chassis rows reference as a single-character component."""
    needed: set[str] = set()
    for row in chassis_map.values():
        for comp in (row or {}).get("components") or []:
            rad = str((comp or {}).get("radical") or "")
            if len(rad) == 1 and 0x3400 <= ord(rad) <= 0x9FFF:
                needed.add(rad)
    return needed


def _category_worker_init(
    chassis_map: dict[str, Any],
    prov_weights: dict[str, float],
) -> None:
    global _CAT_WORKER_CHASSIS, _CAT_WORKER_PROV_WEIGHTS, _CAT_WORKER_WHOLE_NEEDED
    _CAT_WORKER_CHASSIS = chassis_map
    _CAT_WORKER_PROV_WEIGHTS = prov_weights
    _CAT_WORKER_WHOLE_NEEDED = _collect_whole_char_needed(chassis_map)


def _category_extract_one(
    glyph_id: str,
    ir_path: str,
    prov_grade: str,
    ir: dict[str, Any],
    chassis_map: dict[str, Any],
    prov_weights: dict[str, float],
    whole_needed: set[str] | None = None,
) -> tuple[Any, ...]:
    w = provenance_weight(prov_grade, prov_weights)
    char = str(ir.get("char") or "")
    chassis_entry = chassis_map.get(char)
    ir = normalize_ir_for_components(ir, chassis_entry)
    ir["_weight"] = w
    prov = ir.get("provenance") if isinstance(ir.get("provenance"), dict) else {}
    src = ir.get("source") if isinstance(ir.get("source"), dict) else {}
    group_key = (
        f"{src.get('master_id') or prov.get('master_id', '')}:"
        f"{src.get('work_id') or prov.get('work_id', '')}"
    )
    policy = observation_policy_for_ir(ir)
    geom_scale = max(1.0, float(policy.get("geometry_scale", 1.0)))
    width_scale = max(1.0, float(policy.get("width_scale", 1.0)))
    adv_doc = extract_glyph_advanced_features(ir)

    # Compact per-stroke geometry tokens + component bboxes
    stroke_tok_rows: list[tuple[str, tuple[float | None, ...], dict[str, str]]] = []
    comp_pts: dict[tuple[str, str], list[list[float]]] = defaultdict(list)
    for st in ir["strokes"]:
        kind = st["kind"]
        tok = stroke_geometry_tokens(st)
        vals_t = tuple(
            float(tok[fn]) if (fn in tok and tok[fn] is not None) else None
            for fn in _STROKE_FIELDS
        )
        style_lbls: dict[str, str] = {}
        for _fld in ("entry_style", "exit_style", "corner_style", "edge_mode"):
            _lbl = str(st.get(_fld) or "").strip().lower()
            if _lbl:
                style_lbls[_fld] = _lbl
        stroke_tok_rows.append((kind, vals_t, style_lbls))
        cid = st.get("component_radical") or st.get("component_id")
        cslot = str(st.get("component_slot_name") or st.get("component_slot", "single"))
        if cid:
            comp_pts[(str(cid), cslot)].extend(st.get("centerline_em") or [])
    comp_boxes: list[tuple[str, str, tuple[float, float, float, float]]] = []
    for (cid, cslot), pts in comp_pts.items():
        if not pts:
            continue
        xs = [float(pt[0]) for pt in pts]
        ys = [float(pt[1]) for pt in pts]
        comp_boxes.append((cid, cslot, (min(xs), min(ys), max(xs), max(ys))))

    conf_g = float(ir.get("quality", {}).get("confidence", 0.75))
    templates = list(extract_component_templates(ir, chassis_entry, weight=w, confidence=conf_g))
    needed = _CAT_WORKER_WHOLE_NEEDED if whole_needed is None else whole_needed
    if char and char in needed:
        whole = extract_whole_char_template(ir, weight=w, confidence=conf_g)
        if whole is not None:
            templates.append(whole)
    return (
        glyph_id, ir_path, str(ir["char"]), float(w), group_key,
        geom_scale, width_scale, adv_doc, stroke_tok_rows, comp_boxes, templates,
    )


def _new_pass1_state(n_rows: int) -> dict[str, Any]:
    """Columnar accumulators for pass-1 extraction (plain containers: picklable)."""
    return {
        "n_rows": int(n_rows),
        "by_char_rows": {},
        "stroke_vals": {},
        "stroke_wts": {},
        "stroke_groups": {},
        "stroke_styles": {},
        "adv_scalar_vals": {k: array("d") for k in ADVANCED_FEATURE_KEYS},
        "adv_scalar_wts": {k: array("d") for k in ADVANCED_FEATURE_KEYS},
        "adv_kind_vals": {},
        "adv_kind_wts": {},
        "comp_flat": {},
        "comp_any_flat": {},
        "template_best": {},
        "adv_mat": np.full((int(n_rows), len(ADVANCED_FEATURE_KEYS)), np.nan, dtype=np.float64),
        "adv_wts": array("d"),
    }


def _accumulate_pass1_item(state: dict[str, Any], row_idx: int, item: tuple[Any, ...]) -> None:
    (
        glyph_id, ir_path, char_str, w, group_key,
        geom_scale, width_scale, adv_doc, stroke_tok_rows, comp_boxes, templates,
    ) = item
    adv_row = state["adv_mat"][row_idx]
    scalars = adv_doc.get("scalars") or {}
    adv_scalar_vals = state["adv_scalar_vals"]
    adv_scalar_wts = state["adv_scalar_wts"]
    for j, key in enumerate(ADVANCED_FEATURE_KEYS):
        v = scalars.get(key)
        if v is None:
            continue
        fv = float(v)
        if not math.isfinite(fv):
            continue
        adv_row[j] = fv
        adv_scalar_vals[key].append(fv)
        scale = width_scale if key in _ADV_WIDTH_KEYS else geom_scale
        adv_scalar_wts[key].append(max(1e-6, w / scale))
    for kind_key, entry in (adv_doc.get("by_stroke_kind") or {}).items():
        kind_vals = state["adv_kind_vals"].get(kind_key)
        kind_wts = state["adv_kind_wts"].get(kind_key)
        if kind_vals is None:
            kind_vals = {}
            kind_wts = {}
            state["adv_kind_vals"][kind_key] = kind_vals
            state["adv_kind_wts"][kind_key] = kind_wts
        for entry_key, arr in entry.items():
            if entry_key.endswith("_n") or not isinstance(arr, (list, tuple)):
                continue
            is_width_dim = entry_key.startswith("log_width") or entry_key.startswith("asymmetry")
            eff_w = max(1e-6, w / (width_scale if is_width_dim else geom_scale))
            val_slots = kind_vals.get(entry_key)
            wt_slots = kind_wts.get(entry_key)
            if val_slots is None:
                val_slots = [array("d") for _ in range(5)]
                wt_slots = [array("d") for _ in range(5)]
                kind_vals[entry_key] = val_slots
                kind_wts[entry_key] = wt_slots
            for ci, val in enumerate(arr[:5]):
                if val is None:
                    continue
                fv = float(val)
                if not math.isfinite(fv):
                    continue
                val_slots[ci].append(fv)
                wt_slots[ci].append(eff_w)
    state["adv_wts"].append(w)

    stroke_vals = state["stroke_vals"]
    for row in stroke_tok_rows:
        if len(row) == 3:
            kind, vals_t, style_lbls = row
        else:  # backward compatibility with old worker payloads
            kind, vals_t = row
            style_lbls = {}
        s_vals = stroke_vals.get(kind)
        if s_vals is None:
            s_vals = {f: array("d") for f in _STROKE_FIELDS}
            stroke_vals[kind] = s_vals
            state["stroke_wts"][kind] = array("d")
            state["stroke_groups"][kind] = {f: {} for f in _STROKE_FIELDS}
        state["stroke_wts"][kind].append(w)
        s_grps = state["stroke_groups"][kind]
        for field_name, fv in zip(_STROKE_FIELDS, vals_t):
            if fv is None:
                continue
            s_vals[field_name].append(fv)
            grp = s_grps[field_name].get(group_key)
            if grp is None:
                grp = array("d")
                s_grps[field_name][group_key] = grp
            grp.append(fv)
        if style_lbls:
            ks = state["stroke_styles"].setdefault(kind, {})
            for fld, lbl in style_lbls.items():
                dist = ks.setdefault(fld, {})
                dist[lbl] = float(dist.get(lbl, 0.0) or 0.0) + float(w)

    comp_flat = state["comp_flat"]
    comp_any_flat = state["comp_any_flat"]
    for cid, cslot, box in comp_boxes:
        key = (cid, cslot)
        flat = comp_flat.get(key)
        if flat is None:
            flat = array("d")
            comp_flat[key] = flat
        flat.extend(box)
        any_flat = comp_any_flat.get(cid)
        if any_flat is None:
            any_flat = array("d")
            comp_any_flat[cid] = any_flat
        any_flat.extend(box)

    template_best = state["template_best"]
    for tpl in templates:
        tkey = (
            str(tpl.get("radical") or ""),
            str(tpl.get("component_slot_name") or "single"),
            str(tpl.get("structure_op") or "single"),
        )
        tscore = (
            float(tpl.get("weight", 1.0)) * float(tpl.get("confidence", 0.8)),
            int(tpl.get("stroke_count", 0)),
        )
        prev_tpl = template_best.get(tkey)
        if prev_tpl is None or tscore > prev_tpl[0]:
            template_best[tkey] = (tscore, tpl)

    by_char_rows = state["by_char_rows"]
    rows = by_char_rows.get(char_str)
    if rows is None:
        rows = []
        by_char_rows[char_str] = rows
    rows.append((glyph_id, ir_path, w))


def _merge_pass1_state(dst: dict[str, Any], src: dict[str, Any], row_offset: int) -> None:
    """Merge a worker's partial pass-1 accumulator into the parent state in bulk."""
    for char, rows in src["by_char_rows"].items():
        dst["by_char_rows"].setdefault(char, []).extend(rows)
    for kind, fmap in src["stroke_vals"].items():
        dk = dst["stroke_vals"].get(kind)
        if dk is None:
            dk = {f: array("d") for f in _STROKE_FIELDS}
            dst["stroke_vals"][kind] = dk
        for f, arr in fmap.items():
            dk[f].extend(arr)
    for kind, arr in src["stroke_wts"].items():
        dst["stroke_wts"].setdefault(kind, array("d")).extend(arr)
    for kind, fmap in src["stroke_groups"].items():
        dg = dst["stroke_groups"].get(kind)
        if dg is None:
            dg = {f: {} for f in _STROKE_FIELDS}
            dst["stroke_groups"][kind] = dg
        for f, groups in fmap.items():
            df = dg.setdefault(f, {})
            for g, arr in groups.items():
                da = df.get(g)
                if da is None:
                    da = array("d")
                    df[g] = da
                da.extend(arr)
    for kind, fmap in (src.get("stroke_styles") or {}).items():
        dk = dst.setdefault("stroke_styles", {}).setdefault(kind, {})
        for fld, dist in fmap.items():
            dd = dk.setdefault(fld, {})
            for lbl, val in dist.items():
                dd[lbl] = float(dd.get(lbl, 0.0) or 0.0) + float(val)
    for key in ADVANCED_FEATURE_KEYS:
        dst["adv_scalar_vals"][key].extend(src["adv_scalar_vals"][key])
        dst["adv_scalar_wts"][key].extend(src["adv_scalar_wts"][key])
    for kind_key, fmap in src["adv_kind_vals"].items():
        dk = dst["adv_kind_vals"].get(kind_key)
        if dk is None:
            dk = {}
            dst["adv_kind_vals"][kind_key] = dk
        for entry_key, slots in fmap.items():
            ds = dk.get(entry_key)
            if ds is None:
                ds = [array("d") for _ in range(5)]
                dk[entry_key] = ds
            for i, arr in enumerate(slots):
                ds[i].extend(arr)
    for kind_key, fmap in src["adv_kind_wts"].items():
        dk = dst["adv_kind_wts"].get(kind_key)
        if dk is None:
            dk = {}
            dst["adv_kind_wts"][kind_key] = dk
        for entry_key, slots in fmap.items():
            ds = dk.get(entry_key)
            if ds is None:
                ds = [array("d") for _ in range(5)]
                dk[entry_key] = ds
            for i, arr in enumerate(slots):
                ds[i].extend(arr)
    for key, arr in src["comp_flat"].items():
        dst["comp_flat"].setdefault(key, array("d")).extend(arr)
    for key, arr in src["comp_any_flat"].items():
        dst["comp_any_flat"].setdefault(key, array("d")).extend(arr)
    for key, (score, tpl) in src["template_best"].items():
        prev = dst["template_best"].get(key)
        if prev is None or score > prev[0]:
            dst["template_best"][key] = (score, tpl)
    n = int(src.get("n_rows") or len(src["adv_wts"]))
    if n:
        dst["adv_mat"][row_offset:row_offset + n] = src["adv_mat"][:n]
    dst["adv_wts"].extend(src["adv_wts"])
    dst["n_rows"] = max(int(dst.get("n_rows") or 0), row_offset + n)


def _category_process_chunk(chunk: list[tuple[str, str, str]]) -> dict[str, Any]:
    cmap = _CAT_WORKER_CHASSIS
    pw = _CAT_WORKER_PROV_WEIGHTS
    state = _new_pass1_state(len(chunk))
    for i, (glyph_id, ir_path, prov_grade) in enumerate(chunk):
        ir = fast_json.loads_file(ir_path)
        item = _category_extract_one(glyph_id, ir_path, prov_grade, ir, cmap, pw, _CAT_WORKER_WHOLE_NEEDED)
        _accumulate_pass1_item(state, i, item)
    return state



_CAT_P2_STATE: dict[str, Any] = {}


def _category_pass2_worker_init(
    cat: str,
    version: str,
    chassis_map: dict[str, Any],
    learned_comp_box: dict[tuple[str, str], list[float]],
    learned_comp_any_box: dict[str, list[float]],
    template_bank: dict[str, list[dict[str, Any]]],
    stroke_stats: dict[str, Any],
) -> None:
    global _CAT_P2_STATE
    _CAT_P2_STATE = {
        "cat": cat,
        "version": version,
        "chassis_map": chassis_map,
        "learned_comp_box": learned_comp_box,
        "learned_comp_any_box": learned_comp_any_box,
        "template_bank": template_bank,
        "stroke_stats": stroke_stats,
    }



_SLOT_NAMES_BY_OP: dict[str, list[str]] = {
    "single": ["single"],
    "⿰": ["left", "right"],
    "⿱": ["top", "bottom"],
    "⿲": ["left", "middle", "right"],
    "⿳": ["top", "middle", "bottom"],
    "⿴": ["outer", "inner"],
    "⿵": ["outer", "inner"],
    "⿶": ["outer", "inner"],
    "⿷": ["outer_left", "inner"],
    "⿸": ["outer_tl", "inner"],
    "⿹": ["outer_tr", "inner"],
    "⿺": ["outer_bl", "inner"],
    "⿻": ["outer", "inner"],
}


def _component_specs_for_component(
    radical: str, chassis_map: dict[str, Any]
) -> tuple[str, list[dict[str, str]]] | None:
    """Find sub-components for an unobserved component radical (chassis or IDS)."""
    row = chassis_map.get(radical)
    if row and row.get("components"):
        sub_op = str(row.get("structure_op") or row.get("ids_operator") or "single")
        slots = _SLOT_NAMES_BY_OP.get(sub_op, [])
        out: list[dict[str, str]] = []
        for idx, comp in enumerate(row.get("components") or []):
            rr = str((comp or {}).get("radical") or (comp or {}).get("component") or "")
            if not rr:
                continue
            sl = str((comp or {}).get("slot") or (slots[idx] if idx < len(slots) else idx))
            out.append({"radical": rr, "slot": sl})
        if 2 <= len(out) <= 3:
            return sub_op, out
    def _from_expr(expr: str) -> tuple[str, list[dict[str, str]]] | None:
        parsed = _parse_ids_expr(expr)
        if parsed is None:
            return None
        sub_op, body = parsed
        if sub_op == "single" or sub_op not in _SLOT_NAMES_BY_OP:
            return None
        slots = _SLOT_NAMES_BY_OP[sub_op]
        if len(body) != len(slots) or not (2 <= len(body) <= 3):
            return None
        if not all(isinstance(c, str) and c for c in body):
            return None
        return sub_op, [{"radical": body[i], "slot": slots[i]} for i in range(len(body))]
    if isinstance(radical, str) and len(radical) >= 3 and radical[0] in _IDS_OPS:
        res = _from_expr(radical)
        if res is not None:
            return res
    for _op, _kids in _babelstone_specs(radical):
        # Re-lookup by char: _babelstone_specs returns parsed top op/children, so
        # convert children into component specs using the same slot layout.
        if _op in _SLOT_NAMES_BY_OP:
            slots = _SLOT_NAMES_BY_OP[_op]
            if len(_kids) == len(slots) and 2 <= len(_kids) <= 3:
                return _op, [
                    {"radical": _kids[i], "slot": slots[i]} for i in range(len(_kids))
                ]
    return None


_BASIC_STROKE_KIND: dict[str, str] = {
    "一": "heng", "丨": "shu", "丿": "pie", "丶": "dian",
    "乀": "na", "㇏": "na", "乙": "zhe", "乚": "wan", "乛": "zhe",
    "亅": "shu", "㇑": "shu", "㇒": "pie", "㇐": "heng", "㇔": "dian",
    "㇕": "zhe", "㇖": "zhe", "㇗": "zhe", "㇘": "zhe", "㇙": "zhe",
    "㇚": "shu", "㇛": "pie", "㇜": "zhe", "㇝": "na", "㇞": "shu",
    "㇟": "shu", "㇠": "zhe", "㇡": "zhe", "㇢": "pie",
}


def _synthesize_component_template(
    radical: str,
    slot_name: str,
    op: str,
    box: list[float],
    slot_index: int,
    chassis_map: dict[str, Any],
    template_bank: dict[str, list[dict[str, Any]]],
    *,
    depth: int = 0,
    visited: frozenset[str] = frozenset(),
    stroke_stats: dict[str, Any] | None = None,
    overall_width: float = 24.0,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Resolve a component from the template bank, falling back to recursive IDS assembly."""
    # Unencoded/placeholder component labels carry no reliable radical identity;
    # never borrow a real character's template under a placeholder key (this is how
    # running 飞 picked up 艮 strokes via '{24}').
    if is_placeholder_radical(radical):
        return None
    candidates = template_bank.get(radical) or []
    # Prefer candidates whose stroke count matches the chassis expectation for this
    # radical.  A partial observation cropped from another compound (e.g. 员 observed
    # only as the left half of 勋, 4 strokes) can win the slot/op match against the
    # complete radical template (员 as a whole char, 7 strokes) and silently drop
    # strokes.  Restrict to exact-count candidates when any exist, then fall back to
    # the previous ranking so missing/variant templates keep working.
    if candidates:
        expected_n = int((chassis_map.get(radical) or {}).get("stroke_count") or 0)
        if expected_n > 0:
            exact = [t for t in candidates if int(t.get("stroke_count") or 0) == expected_n]
            if exact:
                candidates = exact
    tpl = select_component_template(candidates, slot_name=slot_name, op=op) if candidates else None
    if tpl is not None:
        eff_tpl = tpl
        if str(tpl.get("component_slot_name") or "single").lower() != str(slot_name).lower():
            eff_tpl = adapt_component_cross_slot(tpl, target_slot_name=slot_name)
        mapped = map_template_to_box(eff_tpl, box, slot_index)
        if mapped:
            return mapped, [{
                "radical": radical,
                "slot": slot_name,
                "source_char": tpl.get("char"),
                "stroke_count": len(mapped),
                **({"source_script": tpl.get("_cross_script_source")} if tpl.get("_cross_script") else {}),
                **({"whole_char": True} if tpl.get("_whole_char") or str(tpl.get("component_slot_name") or "") == "single" and str(tpl.get("radical") or "") == str(tpl.get("char") or "") else {}),
            }]
    if depth >= 3 or radical in visited:
        return None
    # Traditional/simplified radical aliases apply recursively, not only at the
    # top-level caller (e.g. 訁 inside 警/證/護).
    for alias_rad in _RADICAL_TEMPLATE_ALIASES.get(radical, ()):
        if alias_rad in visited:
            continue
        alias_res = _synthesize_component_template(
            alias_rad, slot_name, op, box, slot_index, chassis_map, template_bank,
            depth=depth, visited=visited | {radical},
            stroke_stats=stroke_stats, overall_width=overall_width,
        )
        if alias_res is not None:
            return alias_res
    # Single basic stroke radical (leaves of recursive IDS trees): emit one thin
    # stroke in the requested box instead of dropping the stroke.
    if radical in _BASIC_STROKE_KIND:
        kind = _BASIC_STROKE_KIND[radical]
        strokes = _fallback_component_strokes(
            radical, slot_index, box, [kind], stroke_stats or {}, float(overall_width),
        )
        if strokes:
            return strokes, [{
                "radical": radical,
                "slot": slot_name,
                "source_char": None,
                "stroke_count": len(strokes),
                "synthetic_basic_stroke": True,
            }]
        return None
    parsed = _component_specs_for_component(radical, chassis_map)
    if parsed is None:
        return None
    sub_op, sub_comps = parsed
    layout = OP_SLOT_LAYOUTS.get(sub_op) or OP_SLOT_LAYOUTS.get("single") or []
    if len(sub_comps) > len(layout):
        return None
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    all_strokes: list[dict[str, Any]] = []
    all_hits: list[dict[str, Any]] = []
    for idx, (sub_c, rel_box) in enumerate(zip(sub_comps, layout)):
        sr = str(sub_c["radical"])
        ss = str(sub_c["slot"])
        rx0, ry0, rx1, ry1 = [max(0.0, min(1000.0, float(v))) for v in rel_box]
        sub_box = [
            x0 + bw * rx0 / 1000.0,
            y0 + bh * ry0 / 1000.0,
            x0 + bw * rx1 / 1000.0,
            y0 + bh * ry1 / 1000.0,
        ]
        res = _synthesize_component_template(
            sr, ss, sub_op, sub_box, slot_index, chassis_map, template_bank,
            depth=depth + 1, visited=visited | {radical},
            stroke_stats=stroke_stats, overall_width=overall_width,
        )
        if res is None:
            return None
        sub_strokes, sub_hits = res
        for st in sub_strokes:
            st["slot"] = int(slot_index)
        all_strokes.extend(sub_strokes)
        all_hits.extend(sub_hits)
    if not all_strokes:
        return None
    return all_strokes, all_hits


def _fallback_component_strokes(
    radical: str,
    slot_index: int,
    box: list[float],
    priors: list[str],
    stroke_stats: dict[str, Any],
    overall_width: float,
) -> list[dict[str, Any]]:
    """Thin, lane-distributed scaffold for components with no chassis/template information.

    Never uses the global median stroke width (which made 70-80em black bars); caps
    stroke count and thickness so unknown radicals stay open instead of becoming blobs.
    """
    expanded = [str(k) for k in (priors or [])]
    unique_kinds: list[str] = []
    for k in expanded:
        if k and k not in unique_kinds:
            unique_kinds.append(k)
    # A scaffold with many repeated parallel strokes reads as a barcode / wireframe.
    # Cap at four basic strokes and guarantee at least two distinct kinds; preserve the
    # host character's stroke priors when they are already diverse.
    draw_n = max(1, min(len(expanded) if expanded else 3, 4))
    mixed_kinds = ("heng", "shu", "pie", "na")
    is_placeholder = str(radical or "").startswith("{") and str(radical or "").endswith("}")
    if len(unique_kinds) >= 2 and not is_placeholder:
        kinds = unique_kinds[:draw_n]
    else:
        # Distinct unencoded/placeholder components (e.g. Babelstone {59} vs {16})
        # must not collapse to the same scaffold, otherwise different characters
        # sharing the same top component become near-duplicates.
        ph = str(radical or "").strip("{}").strip()
        try:
            seed = int(ph) if ph.isdigit() else sum((i + 1) * ord(c) for i, c in enumerate(str(radical or "")))
        except Exception:
            seed = 0
        kinds = [mixed_kinds[(j + seed) % len(mixed_kinds)] for j in range(draw_n)]
    x0, y0, x1, y1 = [float(v) for v in box]
    bw, bh = max(10.0, x1 - x0), max(10.0, y1 - y0)
    out: list[dict[str, Any]] = []
    for j, kind in enumerate(kinds):
        st_stat = stroke_stats.get(kind, {}) if isinstance(stroke_stats, dict) else {}
        km = overall_width
        try:
            wm = ((st_stat or {}).get("width_mean_em") or {})
            if isinstance(wm, dict) and wm.get("median") is not None:
                km = float(wm["median"])
        except (TypeError, ValueError, AttributeError):
            pass
        # Keep the scaffold in the same stroke-weight family as observed strokes of
        # this script instead of drawing a thin wireframe; cap by component box size so
        # narrow radicals never turn into solid ink blocks.
        w_mean = max(16.0, min(0.78 * km, 0.18 * min(bw, bh)))
        cl = _default_stroke_centerline(kind, box, j, len(kinds))
        out.append({
            "index": len(out) + 1,
            "kind": kind,
            "slot": int(slot_index),
            "n": 0,
            "centerline_mean_em": cl,
            "centerline_std_em": 0.0,
            "width_mean_em": round(float(w_mean), 2),
            "fallback": True,
            "pca_modes": [],
        })
    return out

def _kind_width_medians(stroke_stats: dict[str, Any] | None) -> tuple[dict[str, float], float]:
    """Return per-kind and overall median stroke widths from L1 stroke_stats."""
    out: dict[str, float] = {}
    for kind, st in (stroke_stats or {}).items():
        try:
            wm = ((st or {}).get("width_mean_em") or {})
            raw_m = wm.get("median") if isinstance(wm, dict) else None
            v = float(raw_m) if (raw_m is not None and not isinstance(raw_m, bool)) else None
            if v is not None and math.isfinite(v) and v > 0.0:
                out[str(kind)] = v
        except (TypeError, ValueError, AttributeError):
            continue
    overall = float(np.median(np.asarray(list(out.values()), dtype=np.float64))) if out else 70.0
    return out, overall


def _ir_width_ratios(ir: dict[str, Any], km: dict[str, float], overall: float) -> tuple[float, float]:
    """Return (median, max) stroke-width ratio of an IR against corpus kind medians."""
    ratios: list[float] = []
    for st in ir.get("strokes") or []:
        ws = [
            float(w) for w in (st.get("widths_em") or [])
            if not isinstance(w, bool) and isinstance(w, (int, float)) and math.isfinite(float(w)) and float(w) > 0.0
        ]
        raw_wm = st.get("width_mean_em")
        fallback_wm = (
            float(raw_wm)
            if (not isinstance(raw_wm, bool) and isinstance(raw_wm, (int, float)) and math.isfinite(float(raw_wm)) and float(raw_wm) > 0.0)
            else 24.0
        )
        wmean = float(np.mean(ws)) if ws else fallback_wm
        kind = str(st.get("kind") or "")
        ratios.append(wmean / max(8.0, km.get(kind, overall)))
    if not ratios:
        return 0.0, 0.0
    return float(np.median(ratios)), float(np.max(ratios))


def _filter_ambiguous_source_locators(
    locators: list[tuple[str, str, float]],
    ambiguous_source_ids: set[str],
) -> tuple[list[tuple[str, str, float]], list[str]]:
    """Drop every observed source flagged as a cross-character duplicate.

    Keeping an ambiguous source just because it is the only observation makes
    both characters reuse the same mislabeled IR and emit byte-identical
    skeletons (e.g. cursive 屙/疴, 怵/憷, 愣/楞).  With no clean observation
    left, callers fall back to assembled component templates instead.
    """
    if not ambiguous_source_ids or not locators:
        return locators, []
    removed = [str(loc[0]) for loc in locators if str(loc[0]) in ambiguous_source_ids]
    if not removed:
        return locators, []
    kept = [loc for loc in locators if str(loc[0]) not in ambiguous_source_ids]
    return kept, removed


def _ir_has_vertical_spike_tangle(
    ir: dict[str, Any], canvas: int = 64, *, script: str | None = None
) -> bool:
    """Rasterize an observation IR's centerlines and detect needle-comb corruption."""
    strokes = ir.get("strokes") or []
    if not strokes:
        return False
    from PIL import Image, ImageDraw
    from mogu.font.builder import has_vertical_spike_tangle

    im = Image.new("L", (canvas, canvas), 0)
    dr = ImageDraw.Draw(im)
    drawn = 0
    for st in strokes:
        pts = st.get("centerline_em") or []
        if len(pts) < 2:
            continue
        xy = [(max(0.0, min(float(canvas - 1), float(p[0]) / 1000.0 * (canvas - 1))),
               max(0.0, min(float(canvas - 1), float(p[1]) / 1000.0 * (canvas - 1)))) for p in pts]
        widths = st.get("widths_em") or []
        w_em = float(np.median(widths)) if widths else 22.0
        w_px = max(1, min(6, int(round(w_em / 1000.0 * canvas))))
        dr.line(xy, fill=255, width=w_px)
        drawn += 1
    if drawn == 0:
        return False
    return bool(has_vertical_spike_tangle(np.asarray(im) > 0, script=script))


def _category_build_char_record(
    row: dict[str, Any],
    obs_locators: list[tuple[str, str, float]],
    *,
    cat: str,
    version: str,
    chassis_map: dict[str, Any],
    learned_comp_box: dict[tuple[str, str], list[float]],
    learned_comp_any_box: dict[str, list[float]],
    template_bank: dict[str, list[dict[str, Any]]],
    stroke_stats: dict[str, Any],
    load_ir_fn: Any,
) -> tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]:
    ch = row["char"]
    op = row.get("structure_op") or row.get("ids_operator") or "single"
    comps = row.get("components") or [{"slot": "single", "radical": ch}]
    priors = list(row.get("stroke_order_priors") or ["heng"] * max(1, int(row.get("stroke_count", 1))))
    obs_irs: list[dict[str, Any]] = []
    chassis_entry = chassis_map.get(ch)
    strict_count = cat in ("kai", "clerical", "seal")
    expected_count = 0
    try:
        expected_count = int(row.get("stroke_count") or 0)
    except (TypeError, ValueError):
        expected_count = 0
    for _gid, _ir_path, _w in obs_locators:
        ir0 = normalize_ir_for_components(load_ir_fn(_ir_path), chassis_entry)
        gm0 = ir_geometry_metrics(ir0)
        if gm0:
            try:
                score0 = float(gm0.get("geometry_score"))
            except (TypeError, ValueError):
                score0 = None
            if is_low_geometry(ir0) or (score0 is not None and score0 < 0.58):
                continue
        prov0 = ir0.get("provenance") if isinstance(ir0.get("provenance"), dict) else {}
        conf0 = float(ir0.get("quality", {}).get("confidence", 0.75))
        obs_irs.append({
            "char": ch,
            "provenance": {"master_id": prov0.get("master_id", "")},
            "quality": {"confidence": conf0, "metrics": dict(gm0) if gm0 else {}},
            "_weight": float(_w),
            "strokes": [
                {
                    "kind": st.get("kind"),
                    "centerline_em": st.get("centerline_em") or [],
                    "widths_em": st.get("widths_em") or [],
                    "component_slot": st.get("component_slot", 0),
                }
                for st in (ir0.get("strokes") or [])
            ],
        })
    count_filter_info: dict[str, Any] = {}
    if strict_count and expected_count > 0 and obs_irs:
        # For kai/clerical/seal prefer observations whose stroke count matches the
        # chassis exactly.  If none match, do NOT discard every real observation:
        # a one-stroke split/merge is common in fitted calligraphy and dropping the
        # whole support forces a much worse template assembly (e.g. 瓦/丛/买).
        # Keep the closest group only when expected_count >= 3 and |delta| == 1;
        # tiny 2-stroke characters still enforce the hard topology gate.
        exact = [ir for ir in obs_irs if len(ir.get("strokes") or []) == expected_count]
        if exact:
            kept = exact
            mode = "exact"
            best_delta = 0
        else:
            deltas = [abs(len(ir.get("strokes") or []) - expected_count) for ir in obs_irs]
            best_delta = min(deltas)
            if expected_count >= 3 and best_delta == 1:
                kept = [ir for ir, d in zip(obs_irs, deltas) if d == best_delta]
                mode = "nearest_delta1"
            else:
                kept = []
                mode = "rejected_all"
        if len(kept) != len(obs_irs) or mode != "exact":
            count_filter_info = {
                "expected_strokes": expected_count,
                "input_count": len(obs_irs),
                "kept_count": len(kept),
                "best_delta": best_delta,
                "mode": mode,
            }
        obs_irs = kept
    if obs_irs:
        spike_kept = [ir for ir in obs_irs if not _ir_has_vertical_spike_tangle(ir, script=cat)]
        if len(spike_kept) < len(obs_irs):
            spike_info = {
                "mode": "vertical_spike_rejected",
                "input_count": len(obs_irs),
                "kept_count": len(spike_kept),
                "rejected_count": len(obs_irs) - len(spike_kept),
            }
            if count_filter_info:
                spike_info["prev_filter"] = dict(count_filter_info)
            count_filter_info = spike_info
            obs_irs = spike_kept
    n_obs = len(obs_irs)
    n_masters = len({ir["provenance"]["master_id"] for ir in obs_irs})

    # A single observation whose fitted widths are grossly inflated is corrupt
    # (e.g. kai 勋: 9 strokes at 106-216em with distorted centerlines).  The
    # multi-observation path already filters width-implausible samples; apply the
    # same gate to n_obs == 1 so it falls back to clean template assembly instead
    # of becoming a solid black blob.
    kind_width_med, overall_width = _kind_width_medians(stroke_stats)
    ratio_by_id: dict[int, tuple[float, float]] = {}
    width_filtered = 0
    if n_obs == 1:
        med1, max1 = _ir_width_ratios(obs_irs[0], kind_width_med, overall_width)
        ratio_by_id[id(obs_irs[0])] = (med1, max1)
        # Reject only when the glyph's overall median width is inflated (>1.55x
        # corpus median).  A single fat stroke in an otherwise normal glyph is
        # clamped below instead of discarding the whole observation.
        if med1 > 1.55:
            outlier_info = {
                "mode": "single_width_outlier_rejected",
                "median_width_ratio": round(med1, 3),
                "max_width_ratio": round(max1, 3),
                "stroke_count": len(obs_irs[0].get("strokes") or []),
            }
            if count_filter_info:
                outlier_info["count_filter_before_width_reject"] = dict(count_filter_info)
            count_filter_info = outlier_info
            obs_irs = []
            n_obs = 0
            n_masters = 0
    elif n_obs >= 2:
        plausible2 = []
        for ir in obs_irs:
            med_i, max_i = _ir_width_ratios(ir, kind_width_med, overall_width)
            ratio_by_id[id(ir)] = (med_i, max_i)
            if med_i <= 1.65 and max_i <= 2.35:
                plausible2.append(ir)
        width_filtered = len(obs_irs) - len(plausible2)
        if not plausible2:
            # Every supporting observation is width-corrupt: assembling from
            # clean component templates is safer than averaging black blobs.
            outlier_info = {
                "mode": "multi_width_outlier_rejected",
                "stroke_count": [len(ir.get("strokes") or []) for ir in obs_irs],
            }
            if count_filter_info:
                outlier_info["count_filter_before_width_reject"] = dict(count_filter_info)
            count_filter_info = outlier_info
            obs_irs = []
            n_obs = 0
            n_masters = 0
        elif len(plausible2) != len(obs_irs):
            obs_irs = plausible2
            n_obs = len(obs_irs)
            n_masters = len({ir["provenance"]["master_id"] for ir in obs_irs})

    slot_boxes = OP_SLOT_LAYOUTS.get(op, OP_SLOT_LAYOUTS["single"])
    comp_boxes = [slot_boxes[min(i, len(slot_boxes) - 1)] for i in range(len(comps))]

    _template_hits: list[dict[str, Any]] = []
    fallback_components: list[dict[str, Any]] = []
    npz_entry: tuple[str, np.ndarray, float, float] | None = None
    aggregation_info: dict[str, Any] = {}
    if n_obs >= 2:
        source = "observed"
        backoff_levels = [0] * len(comps)
        plausible = list(obs_irs)

        def _ref_rank(ir: dict[str, Any]) -> tuple[Any, ...]:
            gm = ((ir.get("quality") or {}).get("metrics") or {}) if isinstance(ir.get("quality"), dict) else {}
            try:
                gscore = float(gm.get("geometry_score")) if gm.get("geometry_score") is not None else 0.5
            except (TypeError, ValueError):
                gscore = 0.5
            geom_ok = 0 if str(gm.get("geometry_level") or "").lower() == "low" else 1
            count_match = 1 if (expected_count > 0 and len(ir.get("strokes") or []) == expected_count) else 0
            count_delta = abs(len(ir.get("strokes") or []) - expected_count) if expected_count > 0 else 0
            conf = float((ir.get("quality") or {}).get("confidence", 0.75))
            weight = float(ir.get("_weight", 1.0))
            wmed_ratio, wmax_ratio = ratio_by_id.get(id(ir), (1.0, 1.0))
            width_ok = 1 if (wmed_ratio <= 1.35 and wmax_ratio <= 1.85) else 0
            if strict_count:
                return (width_ok, count_match, geom_ok, round(gscore, 4), round(conf, 4), weight, -count_delta)
            return (width_ok, geom_ok, round(gscore, 4), count_match, round(conf, 4), weight, -count_delta)

        ref_ir = max(plausible, key=_ref_rank)
        others = [ir for ir in plausible if ir is not ref_ir]
        ref_strokes = ref_ir["strokes"]
        ref_resampled = [
            resample_centerline(st["centerline_em"], st["widths_em"], k=16) for st in ref_strokes
        ]
        ref_curves = [c for c, _ in ref_resampled]
        ref_kinds = [st["kind"] for st in ref_strokes]

        aligned_curves: list[list[np.ndarray]] = [[c] for c, _ in ref_resampled]
        aligned_widths: list[list[float]] = [[float(np.mean(w))] for _, w in ref_resampled]
        aligned_weights: list[list[float]] = [
            [float(ref_ir.get("_weight", 1.0))] for _ in ref_strokes
        ]
        max_match_cost = 150.0
        for ir in others:
            cand_strokes = ir["strokes"]
            if not cand_strokes:
                continue
            ir_w = max(0.05, float(ir.get("_weight", 1.0)))
            cand_resampled = [
                resample_centerline(st["centerline_em"], st["widths_em"], k=16) for st in cand_strokes
            ]
            cand_curves = [c for c, _ in cand_resampled]
            cand_kinds = [st["kind"] for st in cand_strokes]
            cand_widths = [float(np.mean(w)) for _, w in cand_resampled]
            # Allow reversed stroke direction inside the n x m matrix so rel_j
            # order weights stay exact and no physical stroke can double-match.
            matches = match_strokes_hungarian(
                ref_curves,
                cand_curves,
                ref_kinds=ref_kinds,
                cand_kinds=cand_kinds,
                allow_reverse=True,
            )
            for r_idx, c_idx, cost, is_rev in matches:
                if cost > max_match_cost:
                    continue
                curve_sel = cand_curves[c_idx][::-1].copy() if is_rev else cand_curves[c_idx]
                aligned_curves[r_idx].append(curve_sel)
                aligned_widths[r_idx].append(cand_widths[c_idx])
                aligned_weights[r_idx].append(ir_w)

        out_strokes = []
        char_mean_stack = []
        char_widths = []
        char_stds = []
        for s_idx, ref_st in enumerate(ref_strokes):
            curves = aligned_curves[s_idx]
            widths = aligned_widths[s_idx]
            swts = np.asarray(aligned_weights[s_idx], dtype=np.float64)
            swts_norm = swts / max(1e-9, float(np.sum(swts)))
            # Coordinate-wise median across compatible aligned curves: resistant to
            # the occasional outlier skeleton that still slips under the cost gate.
            # Center PCA on the same median centerline so basis and emitted mean match.
            curve_arr = np.stack(curves, axis=0)
            median_cl = np.median(curve_arr, axis=0)
            pca = compute_pca_modes(curves, max_modes=4, weights=swts, center=median_cl)
            cl_mean_out = [[round(float(x), 2), round(float(y), 2)] for x, y in median_cl]
            diff = curve_arr - median_cl[None, :, :]
            robust_std = float(np.sqrt(np.sum(swts_norm[:, None] * np.sum(diff * diff, axis=2)) / max(1, median_cl.shape[0]))) if len(curves) > 1 else 0.0
            kind = str(ref_st.get("kind") or "")
            km = kind_width_med.get(kind, overall_width)
            w_med = float(np.median(np.asarray(widths, dtype=np.float64))) if widths else 24.0
            # Tighter robust band: 2x corpus median still produced near-solid
            # multi-stroke glyphs (e.g. 勋/鹊); 1.6x keeps legitimate brush weight
            # variation while preventing overlapping black masses.
            w_mean = round(min(min(1.50 * km, 125.0), max(max(8.0, 0.45 * km), w_med)), 2)
            out_strokes.append({
                "index": s_idx + 1,
                "kind": ref_st["kind"],
                "slot": ref_st.get("component_slot", 0),
                "n": len(curves),
                "n_eff": round(float((np.sum(swts) ** 2) / max(1e-9, float(np.sum(swts ** 2)))), 3),
                "centerline_mean_em": cl_mean_out,
                "centerline_std_em": round(robust_std, 3),
                "width_mean_em": w_mean,
                "pca_modes": [
                    {
                        "mode": m["mode"],
                        "var": m["var"],
                        "basis": [round(float(v), 5) for v in m.get("basis", [])],
                    }
                    for m in pca["pca_modes"]
                ],
            })
            if cl_mean_out:
                char_mean_stack.append(np.asarray(cl_mean_out, dtype=np.float32))
                char_widths.append(w_mean)
                char_stds.append(robust_std)
        aggregation_info = {
            "method": "width_plausible_reversal_median",
            "n_inputs": n_obs,
            "n_width_filtered": width_filtered,
            "n_width_plausible": len(plausible),
            "matched_counts": [len(a) for a in aligned_curves],
            "max_match_cost_em": max_match_cost,
        }
        obs_wts = np.asarray([max(0.05, float(ir.get("_weight", 1.0))) for ir in obs_irs], dtype=np.float64)
        obs_confs = np.asarray([float(ir.get("quality", {}).get("confidence", 0.75)) for ir in obs_irs], dtype=np.float64)
        mean_conf = float(np.dot(obs_confs, obs_wts) / max(1e-9, float(np.sum(obs_wts))))
        confidence = round(min(0.98, 0.65 + 0.25 * (1.0 - math.exp(-n_obs / 4.0)) + 0.08 * mean_conf), 4)
        if char_mean_stack:
            npz_entry = (
                ch,
                np.mean(np.stack(char_mean_stack, axis=0), axis=0),
                float(np.mean(char_widths)),
                float(np.mean(char_stds)),
            )
    elif n_obs == 1:
        source = "mixed"
        backoff_levels = [1] * len(comps)
        ir0 = obs_irs[0]
        kind_width_med_1, overall_w_1 = kind_width_med, overall_width
        # Single-observation glyphs previously copied raw fitted widths verbatim:
        # ~10% carried 1.6-2.8x corpus-median widths (e.g. kai 勋 up to 216em),
        # which rendered as solid black blobs.  Clamp them to a tight per-kind band.
        out_strokes = []
        n_width_clamped = 0
        for s_idx, st in enumerate(ir0["strokes"]):
            c_k, w_k = resample_centerline(st["centerline_em"], st["widths_em"], k=16)
            kind = str(st.get("kind") or "")
            km = kind_width_med_1.get(kind, overall_w_1)
            raw_w = float(np.mean(w_k)) if len(w_k) else 24.0
            if not math.isfinite(raw_w):
                raw_w = 24.0
            lo_w = max(8.0, 0.42 * km)
            hi_w = min(120.0, 1.45 * km)
            w_clamped = round(min(hi_w, max(lo_w, raw_w)), 2)
            if abs(w_clamped - raw_w) > 1e-3:
                n_width_clamped += 1
            out_strokes.append({
                "index": s_idx + 1,
                "kind": st["kind"],
                "slot": st.get("component_slot", 0),
                "n": 1,
                "centerline_mean_em": c_k.round(2).tolist(),
                "centerline_std_em": 0.0,
                "width_mean_em": w_clamped,
                "pca_modes": [],
            })
        c0 = float(ir0.get("quality", {}).get("confidence", 0.70))
        confidence = round(min(0.85, 0.55 + 0.25 * c0), 4)
        aggregation_info = {
            "method": "single_obs_width_robust_clamp",
            "n_width_clamped": n_width_clamped,
            "n_strokes": len(out_strokes),
        }
    else:
        source = "assembled"
        backoff_levels = []
        comp_hits = 0
        assembled_boxes: list[list[float]] = []
        for idx_c, c_obj in enumerate(comps):
            rad = str(c_obj["radical"])
            sl = str(c_obj["slot"])
            fallback_box = comp_boxes[idx_c]
            if (rad, sl) in learned_comp_box:
                backoff_levels.append(0)
                comp_hits += 1
                assembled_boxes.append(learned_comp_box[(rad, sl)])
            elif rad in learned_comp_any_box:
                backoff_levels.append(2)
                comp_hits += 1
                lb = learned_comp_any_box[rad]
                assembled_boxes.append(
                    [
                        round(0.5 * lb[0] + 0.5 * fallback_box[0], 2),
                        round(0.5 * lb[1] + 0.5 * fallback_box[1], 2),
                        round(0.5 * lb[2] + 0.5 * fallback_box[2], 2),
                        round(0.5 * lb[3] + 0.5 * fallback_box[3], 2),
                    ]
                )
            else:
                backoff_levels.append(3)
                assembled_boxes.append(fallback_box)
        comp_boxes = [
            [max(0.0, min(1000.0, float(v))) for v in b] for b in assembled_boxes
        ]

        out_strokes = []
        total_st = max(1, len(priors))
        template_hits: list[dict[str, Any]] = []
        fallback_components: list[dict[str, Any]] = []
        covered_components = 0
        prior_cursor = 0
        width_meds: list[float] = []
        for kind_st in (stroke_stats or {}).values():
            try:
                wv = ((kind_st or {}).get("width_mean_em") or {}).get("median")
                if wv is not None and float(wv) > 0:
                    width_meds.append(float(wv))
            except (TypeError, ValueError, AttributeError):
                continue
        overall_width = float(np.median(width_meds)) if width_meds else 70.0
        remaining_left = len(comps)
        for idx_c, c_obj in enumerate(comps):
            rad = str(c_obj["radical"])
            sl = str(c_obj["slot"])
            res = _synthesize_component_template(
                rad, sl, op, comp_boxes[idx_c], idx_c,
                chassis_map, template_bank, depth=0, visited=frozenset(),
                stroke_stats=stroke_stats, overall_width=overall_width,
            )
            if res is not None:
                mapped, hits = res
                out_strokes.extend(mapped)
                covered_components += 1
                template_hits.extend(hits)
                remaining_left = max(1, remaining_left - 1)
                continue
            take_n = max(1, int(round((total_st - prior_cursor) / max(1, remaining_left))))
            take_n = min(take_n, max(1, total_st - prior_cursor))
            prior_slice = [
                str(priors[(prior_cursor + j) % len(priors)]) if priors else "heng"
                for j in range(take_n)
            ]
            # First try semantic radical aliases (e.g. 钅->金, 车->車) in template_bank
            # before giving up on a real calligraphic component.
            alias_res = None
            for alias_rad in _RADICAL_TEMPLATE_ALIASES.get(rad, ()):
                alias_res = _synthesize_component_template(
                    alias_rad, sl, op, comp_boxes[idx_c], idx_c,
                    chassis_map, template_bank, depth=0, visited=frozenset({rad}),
                    stroke_stats=stroke_stats, overall_width=overall_width,
                )
                if alias_res is not None:
                    break
            if alias_res is not None:
                mapped, hits = alias_res
                out_strokes.extend(mapped)
                covered_components += 1
                template_hits.extend(hits)
                remaining_left = max(1, remaining_left - 1)
                continue
            # Never leave a component blank in a multi-component character: a
            # glyph missing its right/bottom component (派/淫/潺 all became 氵-only,
            # 佾/侃/隹 all became 亻-only) is not merely low quality -- unrelated
            # characters collapse to byte-identical outlines and poison font QA.
            # Thin lane-distributed scaffold strokes keep the component structurally
            # present and visually distinct without the old barcode/black-bar blob.
            scaffold = _fallback_component_strokes(
                rad, idx_c, comp_boxes[idx_c], prior_slice, stroke_stats, overall_width
            )
            out_strokes.extend(scaffold)
            fb_drawn = len(scaffold)
            fb_reason = "thin_scaffold_no_template"
            fallback_components.append({
                "component": rad,
                "slot": sl,
                "slot_index": idx_c,
                "requested_strokes": take_n,
                "drawn_strokes": fb_drawn,
                "reason": fb_reason,
                "scaffold": fb_drawn > 0,
            })
            prior_cursor += take_n
            remaining_left = max(1, remaining_left - 1)
        # Curated override for standalone radicals whose chassis priors / IDS are
        # structurally wrong (彐/巛/衤): substitute a hand-checked thin skeleton.
        _explicit_strokes = _explicit_skeleton_strokes(ch, stroke_stats)
        if _explicit_strokes:
            out_strokes = _explicit_strokes
            template_hits = []
            fallback_components = [{
                "component": ch,
                "slot": "single",
                "slot_index": 0,
                "requested_strokes": len(out_strokes),
                "drawn_strokes": len(out_strokes),
                "reason": "explicit_curated_skeleton",
                "scaffold": True,
            }]
        for si_out, st_out in enumerate(out_strokes):
            st_out["index"] = si_out + 1

        mean_backoff = float(np.mean(backoff_levels)) if backoff_levels else 3.0
        hit_ratio = covered_components / max(1, len(comps))
        template_bonus = 0.12 * hit_ratio if covered_components > 0 else 0.0
        complexity_pen = min(0.12, 0.005 * max(0, len(out_strokes) - 4))
        unresolved_pen = 0.18 * len(fallback_components) / max(1, len(comps))
        op_bonus = 0.03 if op != "single" else 0.0
        confidence = round(
            max(
                0.18,
                min(
                    0.68,
                    0.50
                    - 0.08 * max(0.0, mean_backoff - 1.0)
                    + 0.14 * hit_ratio
                    + template_bonus
                    + op_bonus
                    - complexity_pen
                    - unresolved_pen,
                ),
            ),
            4,
        )
        _template_hits = template_hits

    # Canonical MakeMeAHanzi median prior (100% GB2312 coverage).  Observation-cropped
    # component templates were routinely poisoned by mis-segmented plates (Hough spines
    # collapsing radicals into dots or tangled curves), so assembled glyphs use the
    # structurally exact canonical scaffold unless a hand-curated skeleton exists.
    # Observed/mixed glyphs keep their calligraphy unless their shape topology diverges
    # from canonical (aspect-normalized Chamfer, robust to em-box scaling/proportion).
    # v18 audit found aggregated L1 medians producing wrong-character forms (kai
    # 九/丽/出, clerical 云/火/舟/秋...) while the old raw d64>5.2 & count-diff>2 gate
    # almost never fired; any clear normalized divergence now falls back to the
    # canonical scaffold while preserving category stroke widths/layout.
    canonical_note: dict[str, Any] | None = None
    try:
        from mogu.stats.canonical_medians import (
            canonical_chamfer_distance,
            canonical_component_bboxes,
            canonical_skeleton_strokes,
            decode_canonical,
        )
        from mogu.stats.script_topology import (
            apply_script_topology_grammar,
            script_topology_reference_strokes,
            topology_reference_chamfer,
        )

        _canon = decode_canonical(ch)
        if _canon is not None:
            _canon_n = len(_canon["strokes"])
            _explicit_ok = bool(_explicit_skeleton_strokes(ch, stroke_stats))
            _replace = False
            _d64: float | None = None
            _agg_cov = 0.0
            _mcov = aggregation_info.get("matched_counts") if isinstance(aggregation_info, dict) else None
            _nin = aggregation_info.get("n_inputs") if isinstance(aggregation_info, dict) else None
            _single_obs = bool(
                isinstance(aggregation_info, dict)
                and aggregation_info.get("method") == "single_obs_width_robust_clamp"
            )
            if _single_obs:
                # Single-observation L1 records have no cross-observation stroke
                # alignment step, so there is no coverage risk to gate here.
                _agg_cov = 1.0
            elif _mcov and _nin and out_strokes:
                try:
                    _agg_cov = float(sum(_mcov)) / float(int(_nin) * len(out_strokes))
                except (TypeError, ValueError, ZeroDivisionError):
                    _agg_cov = 0.0

            _script_ref_strokes: list[dict[str, Any]] | None = None
            _script_ref_topo: dict[str, Any] | None = None
            _script_ref_n = _canon_n
            if cat != "kai":
                # Non-Kai scripts must be validated against a script-topology
                # reference (canonical + script topology transform), never against
                # raw Kai straight-stroke medians.  This is the root fix for
                # legitimate Running/Cursive/Seal observed shapes being wiped to
                # MakeMeAHanzi Kai topology during L1 construction.
                _script_ref_strokes = script_topology_reference_strokes(
                    ch, cat, stroke_stats=stroke_stats
                )
                _script_ref_n = len(_script_ref_strokes) if _script_ref_strokes else _canon_n
                if source in ("observed", "mixed"):
                    _d64 = topology_reference_chamfer(
                        ch,
                        cat,
                        out_strokes,
                        stroke_stats=stroke_stats,
                        normalize=True,
                        preserve_aspect=False,
                    )
                elif source == "assembled":
                    _d64 = topology_reference_chamfer(
                        ch,
                        cat,
                        out_strokes,
                        stroke_stats=stroke_stats,
                        normalize=True,
                        preserve_aspect=False,
                    )
                _fallback_comps = bool(fallback_components) if source == "assembled" else False
                _tpl_cov = (
                    float(covered_components) / max(1, len(comps))
                    if source == "assembled"
                    else 1.0
                )
                _replace = should_replace_with_canonical_script(
                    cat,
                    source,
                    explicit_ok=_explicit_ok,
                    count_diff=abs(len(out_strokes) - _script_ref_n),
                    d64=_d64,
                    aggregation_coverage=_agg_cov,
                    single_obs=_single_obs,
                    template_coverage=_tpl_cov,
                    has_fallback_components=_fallback_comps,
                    degenerate_geometry=is_degenerate_skeleton_strokes(out_strokes),
                )
            else:
                if source in ("observed", "mixed"):
                    _d64 = canonical_chamfer_distance(
                        ch, out_strokes, normalize=True, preserve_aspect=False
                    )
                _replace = should_replace_with_canonical(
                    source,
                    explicit_ok=_explicit_ok,
                    count_diff=abs(len(out_strokes) - _canon_n),
                    d64=_d64,
                    aggregation_coverage=_agg_cov,
                )
            if _replace:
                if cat != "kai":
                    # Build the script-topology stylized canonical scaffold (not
                    # raw Kai).  Widths remain from this script's stroke_stats;
                    # the synthetic strokes carry provenance in canonical_note.
                    _base_canon = canonical_skeleton_strokes(
                        ch, stroke_stats, width_scale=0.9
                    )
                    _ref_rec: dict[str, Any] = {
                        "char": ch,
                        "script": cat,
                        "source": "assembled",
                        "strokes": copy.deepcopy(_base_canon),
                        "layout": {},
                        "evidence": {},
                    }
                    apply_script_topology_grammar(_ref_rec, force=True)
                    _canon_st = _ref_rec.get("strokes") or _base_canon
                    _script_ref_topo = dict((_ref_rec.get("evidence") or {}).get("script_topology") or {})
                else:
                    _canon_st = canonical_skeleton_strokes(ch, stroke_stats, width_scale=0.9)
                if _canon_st:
                    out_strokes = _canon_st
                    _canon_boxes = canonical_component_bboxes(ch)
                    if _canon_boxes:
                        comp_boxes = [_canon_boxes[k] for k in sorted(_canon_boxes)]
                    if source == "assembled":
                        template_hits = []
                        fallback_components = []
                        _template_hits = []
                        confidence = max(confidence, 0.72)
                    else:
                        confidence = min(confidence, 0.58)
                    if cat != "kai":
                        canonical_note = {
                            "reason": (
                                "assembled_script_topology_fallback"
                                if source == "assembled"
                                else "observed_script_structural_divergence"
                            ),
                            "d64": round(_d64, 3) if _d64 is not None else None,
                            "canonical_stroke_count": len(_canon_st),
                            "reference_stroke_count": _script_ref_n,
                            "topology_source": "script_topology_synthesis",
                            "script_topology": _script_ref_topo,
                        }
                    else:
                        canonical_note = {
                            "reason": "assembled_canonical" if source == "assembled" else "observed_structural_divergence",
                            "d64": round(_d64, 3) if _d64 is not None else None,
                            "canonical_stroke_count": _canon_n,
                        }
    except Exception:  # noqa: BLE001 - prior is additive, never break L1 build
        canonical_note = None
    for si_out, st_out in enumerate(out_strokes):
        st_out["index"] = si_out + 1

    rec = {
        "char": ch,
        "script": cat,
        "ids": row.get("ids", ch),
        "ids_operator": op,
        "components": comps,
        "stroke_order_priors": priors,
        "source": source,
        "n_observed_glyphs": n_obs,
        "n_observed_masters": n_masters,
        "confidence": confidence,
        "evidence": {
            "n_glyphs": n_obs,
            "n_masters": n_masters,
            "backoff_levels": backoff_levels,
            **({"count_filter": count_filter_info} if count_filter_info else {}),
            **({"aggregation": aggregation_info} if aggregation_info else {}),
            **({"template_hits": _template_hits} if source == "assembled" else {}),
            **({"fallback_components": fallback_components} if source == "assembled" and fallback_components else {}),
            **({"canonical_medians": canonical_note} if canonical_note else {}),
        },
        "strokes": out_strokes,
        "layout": {
            "component_boxes_em": comp_boxes,
            "zhonggong_ratio": SCRIPT_ZHONGGONG_PRIOR.get(cat, 0.36),
        },
        "builder_version": version,
    }
    try:
        from mogu.stats.script_grammar import apply_script_geometry_grammar

        rec = apply_script_geometry_grammar(rec)
    except Exception:
        pass
    # Script aspect grammar stretches narrow glyphs horizontally and multiplies
    # stroke widths by up to 1.21x, which could push a clamped mixed/observed
    # glyph back over the width ceiling (e.g. clerical 续 118 -> 143em).  Apply
    # the per-kind ceiling once more after grammar so final widths stay bounded.
    # Assembled glyphs also inherit individual sample widths through component
    # templates (e.g. kai 迶 got a 166em template stroke from a thick 有 sample;
    # clerical had 278 assembled rows >120em), so the same ceiling applies to all
    # three sources to keep template outliers from becoming brush blobs.
    if source in ("mixed", "observed", "assembled") and rec.get("strokes"):
        km_post, overall_post = _kind_width_medians(stroke_stats)
        n_post_clamped = 0
        for st_post in rec["strokes"]:
            kind_post = str(st_post.get("kind") or "")
            km_post_k = km_post.get(kind_post, overall_post)
            hi_post = min(120.0, 1.45 * km_post_k)
            lo_post = max(8.0, 0.42 * km_post_k)
            raw_w_post = st_post.get("width_mean_em")
            if raw_w_post is None or isinstance(raw_w_post, bool):
                continue
            try:
                w_post = float(raw_w_post)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(w_post) or w_post <= 0.0:
                continue
            w_new = min(hi_post, max(lo_post, w_post))
            if abs(w_new - w_post) > 0.05:
                st_post["width_mean_em"] = round(w_new, 2)
                n_post_clamped += 1
        if n_post_clamped:
            rec.setdefault("evidence", {})["post_grammar_width_clamp"] = {
                "source": source,
                "n_strokes_clamped": n_post_clamped,
                "ceiling_em": 120.0,
                "ratio_ceiling": 1.45,
            }
    return source, n_obs, json.dumps(rec, ensure_ascii=False), npz_entry


def _category_pass2_chunk(
    chunk: list[tuple[dict[str, Any], list[tuple[str, str, float]]]],
) -> list[tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]]:
    st = _CAT_P2_STATE
    return [
        _category_build_char_record(
            row,
            obs_locators,
            cat=st["cat"],
            version=st["version"],
            chassis_map=st["chassis_map"],
            learned_comp_box=st["learned_comp_box"],
            learned_comp_any_box=st["learned_comp_any_box"],
            template_bank=st["template_bank"],
            stroke_stats=st["stroke_stats"],
            load_ir_fn=fast_json.loads_file,
        )
        for row, obs_locators in chunk
    ]


_CROSS_SCRIPT_TEMPLATE_ORDER: dict[str, list[str]] = {
    "kai": ["clerical", "running", "cursive", "seal"],
    "running": ["kai", "cursive", "clerical", "seal"],
    "cursive": ["running", "kai", "clerical", "seal"],
    "clerical": ["kai", "running", "seal", "cursive"],
    "seal": ["kai", "clerical", "running", "cursive"],
}


def _augment_template_bank_from_other_scripts(
    template_bank: dict[str, list[dict[str, Any]]],
    cfg: MoguConfig,
    script: str,
    chassis_map: dict[str, Any],
    target_width_medians: dict[str, float] | None = None,
) -> dict[str, int]:
    """Fill missing single-character radical templates from other scripts' L1 skeletons.

    The template bank is built per script; rare radicals never observed in this script
    (e.g. clerical 鼠/段, seal 瓦/朵) previously left the component blank.  Borrow the
    normalized skeleton of the same standalone character from another script, with a
    lower weight so same-script templates remain preferred.  Only single CJK characters
    are borrowed; compound IDS component keys still require recursive decomposition.
    """
    needed: set[str] = set()
    for row in (chassis_map or {}).values():
        for comp in (row or {}).get("components") or []:
            rad = str((comp or {}).get("radical") or (comp or {}).get("component") or "")
            if len(rad) == 1 and 0x3400 <= ord(rad) <= 0x9FFF and rad not in template_bank:
                needed.add(rad)
    stats = {"needed": len(needed), "borrowed": 0, "source_scripts": 0}
    if not needed:
        return stats
    order = _CROSS_SCRIPT_TEMPLATE_ORDER.get(script, [s for s in ("kai", "clerical", "running", "cursive", "seal") if s != script])
    for src_script in order:
        if not needed:
            break
        sk_path = cfg.paths.layer1_dir / src_script / "skeleton.jsonl"
        if not sk_path.exists():
            continue
        borrowed_here = 0
        # Normalize borrowed stroke widths to the target script's per-kind medians;
        # otherwise a clerical/seal glyph borrowing from kai inherits kai's thick
        # brush and turns visibly bolder than its neighbours.
        width_scale: dict[str, float] = {}
        if target_width_medians:
            try:
                src_ss = json.loads((cfg.paths.layer1_dir / src_script / "stroke_stats.json").read_text(encoding="utf-8"))
                for k_src, ent in (src_ss or {}).items():
                    sm = ((ent or {}).get("width_mean_em") or {}).get("median")
                    tm = (target_width_medians or {}).get(k_src)
                    if sm and tm and float(sm) > 1e-6:
                        width_scale[k_src] = max(0.35, min(1.60, float(tm) / float(sm)))
            except Exception:
                width_scale = {}
        with sk_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not needed:
                    break
                if not line.strip():
                    continue
                try:
                    rec = fast_json.loads(line)
                except Exception:
                    continue
                ch = str(rec.get("char") or "")
                if ch not in needed:
                    continue
                # Only borrow clean observed/mixed skeletons; an assembled record from
                # the source script may itself contain missing components.
                if str(rec.get("source") or "") not in ("observed", "mixed"):
                    continue
                if (rec.get("evidence") or {}).get("fallback_components"):
                    continue
                tpl = extract_skeleton_record_template(
                    rec,
                    weight=0.45,
                    confidence=float(rec.get("confidence") or 0.6),
                    source_script=src_script,
                    width_scale_by_kind=width_scale,
                )
                if tpl is None:
                    continue
                template_bank[ch] = [tpl]
                needed.discard(ch)
                borrowed_here += 1
                stats["borrowed"] += 1
        if borrowed_here:
            stats["source_scripts"] += 1
    stats["unresolved_single_radicals"] = len(needed)
    return stats


_PASS1_CACHE_SCHEMA = "mogu-l1-pass1-cache/1"


def _pass1_cache_fingerprint(
    cat: str,
    cfg: MoguConfig,
    eligible_rows: list[dict[str, Any]],
    chassis_file: Path,
) -> str:
    """Fingerprint the exact inputs consumed by pass-1 extraction.

    Deliberately excludes full_charset/version and pass-2 logic so code-only
    changes to skeleton assembly or stats presentation can reuse pass-1 state.
    """
    fp = hashlib.sha256()
    fp.update(
        json.dumps(
            {
                "schema": _PASS1_CACHE_SCHEMA,
                "pass1_logic_rev": 2,
                "stroke_fields": list(_STROKE_FIELDS),
                "script": cat,
                "min_confidence": float(cfg.gates.skeleton_min_confidence),
                "provenance_weights": {
                    str(k): float(v) for k, v in sorted(dict(cfg.provenance_weights).items())
                },
                "advanced_feature_keys": list(ADVANCED_FEATURE_KEYS),
            },
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    )
    try:
        st = chassis_file.stat()
        fp.update(f"\nchassis:{st.st_mtime_ns}:{st.st_size}".encode("utf-8"))
    except OSError:
        fp.update(b"\nchassis:missing")
    for r in sorted(eligible_rows, key=lambda x: str(x["glyph_id"])):
        fp.update(
            f"{r['glyph_id']}\x1f{r.get('ir_sha256') or ''}\x1f"
            f"{r.get('provenance_grade') or ''}\x1f{r.get('script') or ''}\n".encode("utf-8")
        )
    return fp.hexdigest()


def _load_pass1_state_cache(path: Path, fingerprint: str, n_rows: int) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rb") as fh:
            payload = pickle.load(fh)
        if not isinstance(payload, dict):
            return None
        if payload.get("schema") != _PASS1_CACHE_SCHEMA:
            return None
        if payload.get("fingerprint") != fingerprint:
            return None
        state = payload.get("state")
        if not isinstance(state, dict) or int(state.get("n_rows") or -1) != int(n_rows):
            return None
        return state
    except Exception:  # noqa: BLE001 - corrupt cache must not break build
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def _save_pass1_state_cache(path: Path, fingerprint: str, state: dict[str, Any]) -> None:
    try:
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_pass1_", suffix=".pkl.gz")
        try:
            with os.fdopen(fd, "wb") as raw:
                with gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=1, mtime=0) as gz:
                    pickle.dump(
                        {
                            "schema": _PASS1_CACHE_SCHEMA,
                            "fingerprint": fingerprint,
                            "state": state,
                        },
                        gz,
                        protocol=pickle.HIGHEST_PROTOCOL,
                    )
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:  # noqa: BLE001 - cache write is best-effort
        pass


def _merge_partial_l1_outputs(
    out_dir: Path,
    target_chars: set[str],
    new_lines: dict[str, str],
    new_npz: dict[str, tuple[np.ndarray, float, float]],
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Merge selectively rebuilt L1 char records back into existing outputs."""
    skel_jsonl = out_dir / "skeleton.jsonl"
    npz_path = out_dir / "skeleton.npz"
    old_lines = [ln for ln in skel_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    merged: list[str] = []
    seen: set[str] = set()
    for ln in old_lines:
        try:
            ch = str(json.loads(ln).get("char") or "")
        except Exception:  # noqa: BLE001
            merged.append(ln)
            continue
        if ch in target_chars:
            if ch in new_lines:
                merged.append(new_lines[ch])
                seen.add(ch)
            # else: drop stale record for a target that failed to rebuild? keep old safer
            else:
                merged.append(ln)
        else:
            merged.append(ln)
    for ch in sorted(new_lines):
        if ch not in seen:
            merged.append(new_lines[ch])
    fd, tmp_name = tempfile.mkstemp(dir=str(out_dir), prefix=".skeleton.", suffix=".jsonl.tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(merged) + ("\n" if merged else ""))
    os.replace(tmp_name, skel_jsonl)
    try:
        from mogu.stats.script_topology import compute_topology_stats

        def _merged_iter():
            for _ln in merged:
                if not _ln.strip():
                    continue
                try:
                    yield json.loads(_ln)
                except Exception:  # noqa: BLE001
                    continue

        atomic_write_json(out_dir / "topology_stats.json", compute_topology_stats(_merged_iter()))
    except Exception:  # noqa: BLE001 - additive stats only
        pass

    # Merge compact observed-centerline npz archives by char id.
    try:
        old_npz = np.load(npz_path, allow_pickle=False)
        old_ids = [str(x) for x in old_npz["char_ids"].tolist()]
        old_means = np.asarray(old_npz["centerline_means"])
        old_widths = np.asarray(old_npz["width_means"])
        old_stds = np.asarray(old_npz["centerline_stds"])
    except Exception:  # noqa: BLE001
        old_ids = []
        old_means = np.zeros((0, 16, 2), dtype=np.float32)
        old_widths = np.zeros((0,), dtype=np.float32)
        old_stds = np.zeros((0,), dtype=np.float32)
    ids: list[str] = []
    means: list[np.ndarray] = []
    widths: list[float] = []
    stds: list[float] = []
    placed: set[str] = set()
    for idx, ch in enumerate(old_ids):
        if ch in target_chars:
            if ch in new_npz:
                arr, w, sd = new_npz[ch]
                ids.append(ch); means.append(np.asarray(arr, dtype=np.float32))
                widths.append(float(w)); stds.append(float(sd)); placed.add(ch)
            continue
        ids.append(ch)
        means.append(old_means[idx])
        widths.append(float(old_widths[idx]))
        stds.append(float(old_stds[idx]))
    for ch in sorted(new_npz):
        if ch in placed or ch in old_ids:
            continue
        arr, w, sd = new_npz[ch]
        ids.append(ch); means.append(np.asarray(arr, dtype=np.float32))
        widths.append(float(w)); stds.append(float(sd))
    fd, tmp_npz = tempfile.mkstemp(dir=str(out_dir), prefix=".skeleton.", suffix=".npz.tmp")
    os.close(fd)
    try:
        if ids:
            np.savez_compressed(
                tmp_npz,
                char_ids=np.asarray(ids),
                centerline_means=np.stack(means, axis=0).astype(np.float32),
                width_means=np.asarray(widths, dtype=np.float32),
                centerline_stds=np.asarray(stds, dtype=np.float32),
            )
        else:
            np.savez_compressed(
                tmp_npz,
                char_ids=np.asarray([]),
                centerline_means=np.zeros((0, 16, 2), dtype=np.float32),
                width_means=np.zeros((0,), dtype=np.float32),
                centerline_stds=np.zeros((0,), dtype=np.float32),
            )
        os.replace(tmp_npz, npz_path)
    except Exception:
        try:
            os.unlink(tmp_npz)
        except OSError:
            pass
        raise

    # Recompute meta counts/support from merged JSONL so selective runs stay coherent.
    counts = {"observed": 0, "mixed": 0, "assembled": 0}
    support_sum_n_obs = 0
    support_max_n_obs = 0
    support_chars = 0
    for ln in merged:
        try:
            row = json.loads(ln)
        except Exception:  # noqa: BLE001
            continue
        src = str(row.get("source") or "unknown")
        if src in counts:
            counts[src] += 1
        n_obs = int(row.get("n_observed_glyphs") or 0)
        support_sum_n_obs += n_obs
        support_max_n_obs = max(support_max_n_obs, n_obs)
        if n_obs > 0:
            support_chars += 1
    total_out = max(1, sum(counts.values()))
    support_stats = {
        "chars_with_observed_support": support_chars,
        "observed_exact_chars": int(counts["observed"]),
        "mixed_chars": int(counts["mixed"]),
        "assembled_chars": int(counts["assembled"]),
        "observed_exact_ratio": round(counts["observed"] / total_out, 4),
        "observed_support_ratio": round(support_chars / total_out, 4),
        "mean_observed_glyphs_per_char": round(support_sum_n_obs / total_out, 4),
        "max_observed_glyphs_per_char": int(support_max_n_obs),
    }
    support_warnings: list[str] = []
    if total_out >= 100 and support_stats["observed_exact_ratio"] < 0.35:
        support_warnings.append(f"low_observed_exact_ratio:{support_stats['observed_exact_ratio']:.3f}<0.35")
    if total_out >= 100 and support_stats["observed_support_ratio"] < 0.5:
        support_warnings.append(f"low_observed_support_ratio:{support_stats['observed_support_ratio']:.3f}<0.50")
    meta.update({
        "total_chars": sum(counts.values()),
        "counts": counts,
        "observed_ratio": support_stats["observed_exact_ratio"],
        "observed_support_ratio": support_stats["observed_support_ratio"],
        "support_stats": support_stats,
        "warnings": support_warnings,
        "partial_rebuild_chars": sorted(target_chars),
        "partial_rebuild_count": len(target_chars),
        "partial_rebuilt_ok": len(new_lines),
    })
    atomic_write_json(out_dir / "meta.json", meta)
    return meta


MIN_OBSERVED_AGGREGATION_COVERAGE = 0.6


def should_replace_with_canonical(
    source: str,
    *,
    explicit_ok: bool,
    count_diff: int,
    d64: float | None,
    aggregation_coverage: float = 0.0,
) -> bool:
    """Decide whether L1 should replace a skeleton with canonical Kai medians.

    Assembled scaffolds without explicit curated strokes are canonical by design.
    Observed/mixed multi-glyph medians are preserved only when cross-observation
    stroke alignment is reliable (coverage >= 0.6) AND the resulting shape stays
    close to the canonical topology (the conservative divergence gate).  Low
    coverage medians stitch strokes from different writings into wrong/garbled
    shapes (v20 real-data visual check: kai 丰/亏/云 passed coverage 0.6 but
    became unrelated characters), and relaxing the divergence gate to d64<=8
    let those six-stroke/kind-mismatched medians through.  Such records must
    fall back to the canonical scaffold instead; font compilation then applies
    real-trace Tier3/4 style transfer so output style is not collapsed to Kai.
    """
    if source == "assembled" and not explicit_ok:
        return True
    if source in ("observed", "mixed"):
        if aggregation_coverage < MIN_OBSERVED_AGGREGATION_COVERAGE:
            return True
        if d64 is None:
            return False
        return d64 > 2.0 or (count_diff >= 2 and d64 > 1.5)
    return False


def should_replace_with_canonical_script(
    script: str,
    source: str,
    *,
    explicit_ok: bool,
    count_diff: int,
    d64: float | None,
    aggregation_coverage: float = 0.0,
    single_obs: bool = False,
    template_coverage: float = 1.0,
    has_fallback_components: bool = False,
    degenerate_geometry: bool = False,
) -> bool:
    """Script-aware replacement gate for non-Kai L1 skeletons.

    The Kai gate above is kept unchanged because it protects the Kai pipeline's
    historical wrong-character fixes.  Non-Kai scripts have genuinely different
    topology (Running/Cursive ligatures, Seal round turns/symmetry, Clerical
    wave tails), so the distance ``d64`` is measured against a script-topology
    stylized canonical reference rather than raw Kai medians.  Coverage is only
    combined with shape divergence: a legitimate shape with a low alignment
    coverage is still kept when it matches the script reference, while a
    garbled median that is both low-coverage and divergent falls back to the
    script-topology canonical scaffold (never raw Kai).
    """
    sc = str(script or "kai").strip().lower()
    if sc == "kai":
        return should_replace_with_canonical(
            source,
            explicit_ok=explicit_ok,
            count_diff=count_diff,
            d64=d64,
            aggregation_coverage=aggregation_coverage,
        )
    if source == "assembled":
        # Placeholder/fallback templates and collapsed geometry invalidate an
        # assembly even when every component nominally had a template/chassis.
        if has_fallback_components or template_coverage < 1.0 or degenerate_geometry:
            return True
        if explicit_ok:
            return False
        return False
    if source in ("observed", "mixed"):
        if explicit_ok:
            return False
        if d64 is None:
            return aggregation_coverage < 0.15
        # The reference was historically a MakeMeAHanzi-derived script-topology
        # transform; using a tight gate here overwrote genuine Running/Cursive/
        # Clerical/Seal observations with Kai topology.  Only reject observations
        # whose divergence is catastrophic (e.g. wrong character / collapsed
        # glyph), never merely because native script structure differs from Kai.
        _catastrophic_d64 = {
            "running": 2.6,
            "clerical": 2.8,
            "cursive": 3.2,
            "seal": 4.8,
        }.get(sc, 3.2)
        if d64 > _catastrophic_d64:
            return True
        if count_diff >= 3 and d64 > min(3.4, _catastrophic_d64 - 0.3):
            return True
        if single_obs and aggregation_coverage < 0.25 and d64 > min(3.0, _catastrophic_d64 - 0.2):
            return True
        # Multi-master low-coverage chimeras: when <28% of input strokes align
        # across dozens of masters and the median diverges markedly from the
        # script-topology scaffold (e.g. mixed traditional/simplified forms),
        # fall back to the script-topology stylized scaffold instead of emitting
        # an unreadable Frankenstein median.
        if sc != "seal" and aggregation_coverage < 0.28 and d64 > 1.95:
            return True
        if aggregation_coverage < 0.18 and d64 > 3.0:
            return True
        return False
    return False


def build_category_skeleton(
    cfg: MoguConfig,
    repo: Repository,
    script: str,
    *,
    full_charset: bool = True,
    version: str = "2.0.0",
    workers: int | None = None,
    skip_fresh: bool = False,
    chars: list[str] | None = None,
) -> dict[str, Any]:
    """Build L1 category skeleton (.jsonl, .npz, stroke_stats.json, component_stats.json).

    Pass-1 extraction is cached to disk keyed by its input fingerprint so code-only
    changes reuse it.  When ``chars`` is supplied only those characters are rebuilt
    in pass-2 and merged into existing skeleton.jsonl/skeleton.npz while global
    stats assets remain untouched; this enables fast incremental updates.
    """
    cat = canonical_script(script)
    out_dir = cfg.paths.layer1_dir / cat
    out_dir.mkdir(parents=True, exist_ok=True)
    target_chars: set[str] | None = None
    if chars is not None:
        target_chars = {str(ch).strip() for ch in chars if str(ch).strip()}
        if not target_chars:
            target_chars = None
    partial_mode = target_chars is not None
    if partial_mode:
        for _req in (
            out_dir / "skeleton.jsonl",
            out_dir / "skeleton.npz",
            out_dir / "meta.json",
            out_dir / "stroke_stats.json",
            out_dir / "component_stats.json",
            out_dir / "advanced_stats.json",
        ):
            if not _req.exists():
                raise FileNotFoundError(
                    f"partial L1 rebuild requires existing output { _req }; run a full build first"
                )

    # 1. Gather accepted, high-confidence, provenance-eligible IRs for this script.
    # Push the script filter into SQLite (was loading all 100k+ rows five times and
    # filtering in Python), then load IR JSON files in bounded parallel chunks.
    all_rows = repo.query_glyphs(
        accepted=True,
        script=cat,
        min_confidence=cfg.gates.skeleton_min_confidence,
    )
    chassis_map = load_chassis_map(cfg)

    eligible_rows = [
        r for r in all_rows
        if canonical_script(r["script"]) == cat
        and is_allowed_in_category_skeleton(r["provenance_grade"])
        and provenance_weight(r["provenance_grade"], cfg.provenance_weights) > 0.0
    ]
    del all_rows
    n_eligible = len(eligible_rows)

    # Input fingerprint: deterministic over every glyph that feeds L1 (identity +
    # IR content hash + provenance) plus the config/chassis knobs that affect the
    # statistics.  Unchanged inputs let callers skip the expensive rebuild.
    fp = hashlib.sha256()
    fp.update(json.dumps({
        "version": version,
        "skeleton_logic_rev": 4,
        "full_charset": bool(full_charset),
        "min_confidence": float(cfg.gates.skeleton_min_confidence),
        "provenance_weights": {str(k): float(v) for k, v in sorted(dict(cfg.provenance_weights).items())},
        "advanced_feature_keys": list(ADVANCED_FEATURE_KEYS),
        "script": cat,
    }, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    chassis_file = Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl"
    try:
        st = chassis_file.stat()
        fp.update(f"\nchassis:{st.st_mtime_ns}:{st.st_size}".encode("utf-8"))
    except OSError:
        fp.update(b"\nchassis:missing")
    for r in sorted(eligible_rows, key=lambda x: str(x["glyph_id"])):
        fp.update(
            f"{r['glyph_id']}\x1f{r.get('ir_sha256') or ''}\x1f"
            f"{r.get('provenance_grade') or ''}\x1f{r.get('script') or ''}\n".encode("utf-8")
        )
    input_fingerprint = fp.hexdigest()

    meta_p = out_dir / "meta.json"
    required_files = (
        out_dir / "skeleton.jsonl",
        out_dir / "stroke_stats.json",
        out_dir / "component_stats.json",
        out_dir / "advanced_stats.json",
    )
    if (not partial_mode) and skip_fresh and meta_p.exists() and all(p.exists() for p in required_files):
        try:
            old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
        if old_meta.get("input_fingerprint") == input_fingerprint:
            old_meta["skipped_fresh"] = True
            return old_meta

    t_start = time.perf_counter()
    t_marks: dict[str, float] = {}
    pass1_cache_path = out_dir / "pass1_state.pkl.gz"
    pass1_fp = _pass1_cache_fingerprint(cat, cfg, eligible_rows, chassis_file)
    state = _load_pass1_state_cache(pass1_cache_path, pass1_fp, n_eligible)
    pass1_cache_hit = state is not None
    n_proc_workers = resolve_workers(workers)
    if state is not None:
        t_marks["pass1_sec"] = 0.0
        t_marks["pass1_cache_hit"] = 1.0
    else:
        state = _new_pass1_state(n_eligible)

        min_parallel = 64 if workers is None else 2
        can_use_proc = (
            n_proc_workers > 1
            and n_eligible >= min_parallel
            and type(repo).load_ir is Repository.load_ir
        )
        used_proc = False
        if can_use_proc:
            n_proc_workers = min(n_proc_workers, n_eligible)
            chunk_size = max(1, min(512, (n_eligible + n_proc_workers * 4 - 1) // (n_proc_workers * 4)))
            row_specs = [
                (str(r["glyph_id"]), str(r["ir_path"]), str(r["provenance_grade"]))
                for r in eligible_rows
            ]
            chunks = [row_specs[i:i + chunk_size] for i in range(0, n_eligible, chunk_size)]
            try:
                row_idx = 0
                with ProcessPoolExecutor(
                    max_workers=n_proc_workers,
                    initializer=_category_worker_init,
                    initargs=(chassis_map, dict(cfg.provenance_weights)),
                ) as pool:
                    for partial_state in pool.map(_category_process_chunk, chunks):
                        _merge_pass1_state(state, partial_state, row_idx)
                        row_idx += int(partial_state.get("n_rows") or len(partial_state["adv_wts"]))
                used_proc = True
            except Exception:
                state = _new_pass1_state(n_eligible)
                used_proc = False

        if not used_proc:
            prov_w = dict(cfg.provenance_weights)
            whole_needed = _collect_whole_char_needed(chassis_map)
            for row_idx, r in enumerate(eligible_rows):
                ir = repo.load_ir(r)
                item = _category_extract_one(
                    str(r["glyph_id"]), str(r["ir_path"]), str(r["provenance_grade"]),
                    ir, chassis_map, prov_w, whole_needed,
                )
                _accumulate_pass1_item(state, row_idx, item)
        t_marks["pass1_sec"] = round(time.perf_counter() - t_start, 3)
        t_marks["pass1_cache_hit"] = 0.0
        _save_pass1_state_cache(pass1_cache_path, pass1_fp, state)

    t_guard_start = time.perf_counter()
    cross_dup_report = compute_cross_char_duplicate_sources(
        state["by_char_rows"],
        cache_path=out_dir / "cross_char_duplicate_sources.json",
        fingerprint=pass1_fp,
        workers=n_proc_workers,
    )
    ambiguous_source_ids = {str(x) for x in (cross_dup_report.get("ambiguous_glyph_ids") or []) if x}
    t_marks["cross_char_guard_sec"] = round(time.perf_counter() - t_guard_start, 3)
    by_char_rows = state["by_char_rows"]
    stroke_vals = state["stroke_vals"]
    stroke_wts = state["stroke_wts"]
    stroke_groups = state["stroke_groups"]
    stroke_styles = state.get("stroke_styles") or {}
    adv_scalar_vals = state["adv_scalar_vals"]
    adv_scalar_wts = state["adv_scalar_wts"]
    adv_kind_vals = state["adv_kind_vals"]
    adv_kind_wts = state["adv_kind_wts"]
    comp_flat = state["comp_flat"]
    comp_any_flat = state["comp_any_flat"]
    template_best = state["template_best"]
    adv_mat = state["adv_mat"]
    adv_wts = state["adv_wts"]
    del state
    del eligible_rows

    # One best template per (radical, slot, structure_op) is sufficient: select_component_template()
    # is an argmax over those exact attributes, so pruning the bank is output-equivalent.
    template_bank: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (rad, _slot, _op), (_score, tpl) in template_best.items():
        template_bank[rad].append(tpl)
    del template_best
    t_before_stats = time.perf_counter()

    # 2. Aggregate stroke_stats.json & component_stats.json
    stroke_stats: dict[str, Any] = {}
    for kind in sorted(stroke_vals):
        vals_map = stroke_vals[kind]
        wts = stroke_wts.get(kind, array("d"))
        entry: dict[str, Any] = {"n": len(wts)}
        for field_name in _STROKE_FIELDS:
            arr = vals_map.get(field_name)
            if arr is None or len(arr) == 0:
                continue
            # Clip weights to the number of observed values for this field: a stroke
            # with a missing token still contributes to wts but not to vals_map[field].
            w_field = wts[: len(arr)] if len(arr) < len(wts) else wts
            entry[field_name] = robust_summary(arr, w_field)
        # One-way random-effects variance decomposition grouped by master:work -> ICC & adaptive tau.
        for field_name in _STROKE_FIELDS:
            if field_name not in entry:
                continue
            grouped = list(stroke_groups.get(kind, {}).get(field_name, {}).values())
            vc = estimate_variance_components(grouped)
            entry[field_name]["icc"] = vc["icc"]
            entry[field_name]["tau_star"] = vc["tau_star"]
            entry[field_name]["variance_components"] = {
                "n_groups": vc["n_groups"],
                "sigma2_between": vc["sigma2_between"],
                "sigma2_within": vc["sigma2_within"],
            }
        style_map = stroke_styles.get(kind, {})
        for fld, dist in style_map.items():
            clean = _filter_style_dist(fld, dist)
            tot = sum(clean.values())
            if tot > 0:
                entry[fld] = {str(k): round(float(v) / tot, 4) for k, v in sorted(clean.items())}
        stroke_stats[kind] = entry

    target_width_medians, _ = _kind_width_medians(stroke_stats)
    t_before_aug = time.perf_counter()
    cross_script_template_stats = _augment_template_bank_from_other_scripts(
        template_bank, cfg, cat, chassis_map, target_width_medians=target_width_medians
    )
    t_marks["template_augment_sec"] = round(time.perf_counter() - t_before_aug, 3)

    component_stats: dict[str, Any] = {}
    learned_comp_box: dict[tuple[str, str], list[float]] = {}
    learned_comp_any_box: dict[str, list[float]] = {}
    for (cid, slot), flat in sorted(comp_flat.items()):
        arr = np.frombuffer(flat, dtype=np.float64).reshape(-1, 4)
        if arr.shape[0] == 0:
            continue
        med = np.median(arr, axis=0)
        med_box = [round(float(v), 2) for v in med]
        learned_comp_box[(cid, slot)] = med_box
        component_stats[f"{cid}@{slot}"] = {
            "component_id": cid,
            "slot": slot,
            "n": int(arr.shape[0]),
            "median_bbox_em": med_box,
        }
    for cid, flat in comp_any_flat.items():
        arr = np.frombuffer(flat, dtype=np.float64).reshape(-1, 4)
        if arr.shape[0] == 0:
            continue
        med = np.median(arr, axis=0)
        learned_comp_any_box[cid] = [round(float(v), 2) for v in med]
    del comp_flat, comp_any_flat, stroke_groups, stroke_vals, stroke_wts
    t_marks["stats_sec"] = round(time.perf_counter() - t_before_stats, 3)

    # 3. Build per-char records over L0 chassis (or observed-only)
    t_p2_start = time.perf_counter()
    if full_charset:
        chassis_rows = list(chassis_map.values()) if chassis_map else _load_l0_chassis(cfg)
    else:
        chassis_rows = []
        for ch in sorted(by_char_rows):
            first = by_char_rows[ch][0]
            ir0 = normalize_ir_for_components(
                repo.load_ir({"ir_path": first[1]}), chassis_map.get(ch)
            )
            chassis_rows.append({
                "char": ch,
                "ids": ch,
                "structure_op": "single",
                "ids_operator": "single",
                "components": [{"slot": "single", "radical": ch}],
                "stroke_count": len(ir0.get("strokes") or []),
                "stroke_order_priors": [st.get("kind") for st in (ir0.get("strokes") or [])],
            })

    skel_jsonl = out_dir / "skeleton.jsonl"
    if partial_mode and target_chars is not None:
        found_chars = {str(row.get("char") or "") for row in chassis_rows}
        missing_targets = sorted(target_chars - found_chars)
        chassis_rows = [row for row in chassis_rows if str(row.get("char") or "") in target_chars]
    else:
        missing_targets = []
    _fd_j, _tmp_j = tempfile.mkstemp(dir=str(out_dir), prefix=".skeleton.", suffix=".jsonl.tmp")
    os.close(_fd_j)
    tmp_jsonl = Path(_tmp_j)
    npz_chars: list[str] = []
    npz_means: list[np.ndarray] = []
    npz_widths: list[float] = []
    npz_stds: list[float] = []

    counts = {"observed": 0, "mixed": 0, "assembled": 0}
    support_sum_n_obs = 0
    support_max_n_obs = 0
    support_chars = 0
    partial_new_lines: dict[str, str] = {}
    partial_new_npz: dict[str, tuple[np.ndarray, float, float]] = {}
    cross_dup_excluded_glyphs: list[str] = []
    cross_dup_excluded_count = 0

    def _filter_obs_locators(locators: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
        nonlocal cross_dup_excluded_count
        kept, removed = _filter_ambiguous_source_locators(locators, ambiguous_source_ids)
        if removed:
            cross_dup_excluded_count += len(removed)
            for gid in removed:
                if len(cross_dup_excluded_glyphs) < 200:
                    cross_dup_excluded_glyphs.append(gid)
        return kept

    p2_tasks = [(row, _filter_obs_locators(by_char_rows.pop(row["char"], []))) for row in chassis_rows]
    p2_min = 64 if workers is None else 2
    p2_use_proc = (
        n_proc_workers > 1
        and len(p2_tasks) >= p2_min
        and type(repo).load_ir is Repository.load_ir
    )
    with tmp_jsonl.open("w", encoding="utf-8") as fout:
        def _write_p2_result(res: tuple[str, int, str, tuple[str, np.ndarray, float, float] | None]) -> None:
            nonlocal support_sum_n_obs, support_max_n_obs, support_chars
            source, n_obs, line_str, npz_entry = res
            counts[source] += 1
            support_sum_n_obs += n_obs
            support_max_n_obs = max(support_max_n_obs, n_obs)
            if n_obs > 0:
                support_chars += 1
            if partial_mode:
                try:
                    _ch_key = str(json.loads(line_str).get("char") or "")
                except Exception:  # noqa: BLE001
                    _ch_key = ""
                if _ch_key:
                    partial_new_lines[_ch_key] = line_str
            if npz_entry is not None:
                ch_n, mean_arr, w_m, s_m = npz_entry
                npz_chars.append(ch_n)
                npz_means.append(mean_arr)
                npz_widths.append(w_m)
                npz_stds.append(s_m)
                if partial_mode:
                    partial_new_npz[ch_n] = (mean_arr, w_m, s_m)
            if not partial_mode:
                fout.write(line_str + "\n")

        p2_done = False
        if p2_use_proc:
            p2_workers = min(n_proc_workers, len(p2_tasks))
            p2_chunk_sz = max(1, min(128, (len(p2_tasks) + p2_workers * 4 - 1) // (p2_workers * 4)))
            p2_chunks = [p2_tasks[i:i + p2_chunk_sz] for i in range(0, len(p2_tasks), p2_chunk_sz)]
            try:
                with ProcessPoolExecutor(
                    max_workers=p2_workers,
                    initializer=_category_pass2_worker_init,
                    initargs=(
                        cat, version, chassis_map,
                        learned_comp_box, learned_comp_any_box,
                        dict(template_bank), stroke_stats,
                    ),
                ) as pool:
                    for res_chunk in pool.map(_category_pass2_chunk, p2_chunks):
                        for res in res_chunk:
                            _write_p2_result(res)
                p2_done = True
            except Exception as exc:
                import sys as _sys
                print(f"[mogu.category] WARN pass2 worker pool failed ({type(exc).__name__}: {exc}); falling back to serial", file=_sys.stderr)
                fout.seek(0)
                fout.truncate(0)
                counts = {"observed": 0, "mixed": 0, "assembled": 0}
                chars_with_observed_support = 0
                support_sum_n_obs = 0
                support_max_n_obs = 0
                npz_chars.clear()
                npz_means.clear()
                npz_widths.clear()
                npz_stds.clear()
                partial_new_lines.clear()
                partial_new_npz.clear()
                p2_done = False

        if not p2_done:
            _repo_load = lambda ir_p: repo.load_ir({"ir_path": ir_p})
            for row, obs_locators in p2_tasks:
                res = _category_build_char_record(
                    row,
                    obs_locators,
                    cat=cat,
                    version=version,
                    chassis_map=chassis_map,
                    learned_comp_box=learned_comp_box,
                    learned_comp_any_box=learned_comp_any_box,
                    template_bank=template_bank,
                    stroke_stats=stroke_stats,
                    load_ir_fn=_repo_load,
                )
                _write_p2_result(res)

    if partial_mode:
        try:
            tmp_jsonl.unlink(missing_ok=True)
        except OSError:
            pass
    else:
        tmp_jsonl.replace(skel_jsonl)
    t_marks["pass2_sec"] = round(time.perf_counter() - t_p2_start, 3)

    if partial_mode:
        try:
            old_meta = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            old_meta = {}
        t_marks["wall_sec"] = round(time.perf_counter() - t_start, 3)
        merged_meta = dict(old_meta)
        merged_meta.update({
            "script": cat,
            "version": version,
            "input_fingerprint": input_fingerprint,
            "n_eligible_inputs": n_eligible,
            "skipped_fresh": False,
            "pass1_cache_hit": bool(pass1_cache_hit),
            "missing_target_chars": missing_targets,
            "cross_char_duplicate_pairs_count": int(cross_dup_report.get("pair_count") or 0),
            "cross_char_duplicate_ambiguous_count": len(ambiguous_source_ids),
            "cross_char_duplicate_excluded_source_count": int(cross_dup_excluded_count),
            "cross_char_duplicate_excluded_glyphs": cross_dup_excluded_glyphs,
            "timings_sec": {**dict(old_meta.get("timings_sec") or {}), **t_marks},
        })
        return _merge_partial_l1_outputs(
            out_dir, target_chars or set(), partial_new_lines, partial_new_npz, merged_meta
        )

    # Save compact .npz for observed mean curves + width & PCA std summaries
    npz_path = out_dir / "skeleton.npz"
    if npz_chars:
        np.savez_compressed(
            npz_path,
            char_ids=np.asarray(npz_chars),
            centerline_means=np.stack(npz_means, axis=0),
            width_means=np.asarray(npz_widths, dtype=np.float32),
            centerline_stds=np.asarray(npz_stds, dtype=np.float32),
        )
    else:
        np.savez_compressed(
            npz_path,
            char_ids=np.asarray([]),
            centerline_means=np.zeros((0, 16, 2), dtype=np.float32),
            width_means=np.zeros((0,), dtype=np.float32),
            centerline_stds=np.zeros((0,), dtype=np.float32),
        )

    atomic_write_json(out_dir / "stroke_stats.json", stroke_stats)
    atomic_write_json(out_dir / "component_stats.json", component_stats)

    # L1 advanced-feature prior (44-D explicit representation): robust summaries + shrunk covariance.
    advanced_stats: dict[str, Any] = {
        "feature_keys": list(ADVANCED_FEATURE_KEYS),
        "scalars": {},
        "by_stroke_kind": {},
        "n": n_eligible,
    }
    for key in ADVANCED_FEATURE_KEYS:
        vals = adv_scalar_vals[key]
        if vals:
            summary = robust_summary(vals, adv_scalar_wts[key])
            summary["missing_ratio"] = round(1.0 - len(vals) / max(1, n_eligible), 4)
            advanced_stats["scalars"][key] = summary
    for kind_key in sorted(adv_kind_vals):
        kind_doc: dict[str, Any] = {}
        for entry_key in sorted(adv_kind_vals[kind_key]):
            kind_doc[entry_key] = [
                robust_summary(adv_kind_vals[kind_key][entry_key][i], adv_kind_wts[kind_key][entry_key][i])
                if len(adv_kind_vals[kind_key][entry_key][i])
                else {}
                for i in range(5)
            ]
        advanced_stats["by_stroke_kind"][kind_key] = kind_doc
    if n_eligible:
        cov_info = shrink_covariance(adv_mat, adv_wts)
        advanced_stats["multivariate"] = {
            "feature_keys": list(ADVANCED_FEATURE_KEYS),
            "mean": [round(float(x), 6) if math.isfinite(float(x)) else None for x in cov_info["mean"]],
            "cov": [[round(float(v), 8) for v in row] for row in cov_info["cov"]],
            "shrinkage_alpha": cov_info["shrinkage_alpha"],
            "n": cov_info["n"],
            "p": cov_info["p"],
            "n_eff": cov_info["n_eff"],
        }
    del adv_mat
    atomic_write_json(out_dir / "advanced_stats.json", advanced_stats)
    # Measure the topology priors actually present in this script's preserved real
    # skeletons so runtime fallback calibration follows the corpus (not constants).
    try:
        from mogu.stats.script_topology import compute_topology_stats

        def _skel_iter():
            with skel_jsonl.open("r", encoding="utf-8") as _fh:
                for _ln in _fh:
                    if not _ln.strip():
                        continue
                    try:
                        yield json.loads(_ln)
                    except Exception:  # noqa: BLE001
                        continue

        _topo_stats = compute_topology_stats(_skel_iter())
        atomic_write_json(out_dir / "topology_stats.json", _topo_stats)
    except Exception:  # noqa: BLE001 - additive stats only
        pass
    atomic_write_json(out_dir / "observation_policy.json", {
        "version": "1.0",
        "policy": {
            "authentic_ink": {"geometry_scale": 1.0, "width_scale": 1.0, "ink_missing": False},
            "rubbing": {"geometry_scale": 1.15, "width_scale": 1.8, "ink_missing": True},
            "tracing_copy": {"geometry_scale": 1.15, "width_scale": 1.35, "ink_missing": False},
            "later_copy": {"geometry_scale": 1.35, "width_scale": 1.8, "ink_missing": True},
        },
    })

    total_out = max(1, sum(counts.values()))
    support_stats = {
        "chars_with_observed_support": support_chars,
        "observed_exact_chars": int(counts["observed"]),
        "mixed_chars": int(counts["mixed"]),
        "assembled_chars": int(counts["assembled"]),
        "observed_exact_ratio": round(counts["observed"] / total_out, 4),
        "observed_support_ratio": round(support_chars / total_out, 4),
        "mean_observed_glyphs_per_char": round(support_sum_n_obs / total_out, 4),
        "max_observed_glyphs_per_char": int(support_max_n_obs),
    }
    support_warnings: list[str] = []
    if total_out >= 100 and support_stats["observed_exact_ratio"] < 0.35:
        support_warnings.append(f"low_observed_exact_ratio:{support_stats['observed_exact_ratio']:.3f}<0.35")
    if total_out >= 100 and support_stats["observed_support_ratio"] < 0.5:
        support_warnings.append(f"low_observed_support_ratio:{support_stats['observed_support_ratio']:.3f}<0.50")
    meta = {
        "script": cat,
        "version": version,
        "total_chars": sum(counts.values()),
        "counts": counts,
        "observed_ratio": support_stats["observed_exact_ratio"],
        "observed_support_ratio": support_stats["observed_support_ratio"],
        "support_stats": support_stats,
        "warnings": support_warnings,
        "content_hash": sha256_json({"counts": counts, "stroke_kinds": sorted(stroke_stats.keys()), "version": version}),
        "input_fingerprint": input_fingerprint,
        "n_eligible_inputs": n_eligible,
        "cross_script_templates": cross_script_template_stats,
        "skipped_fresh": False,
        "pass1_cache_hit": bool(pass1_cache_hit),
        "cross_char_duplicate_pairs_count": int(cross_dup_report.get("pair_count") or 0),
        "cross_char_duplicate_ambiguous_count": len(ambiguous_source_ids),
        "cross_char_duplicate_excluded_source_count": int(cross_dup_excluded_count),
        "cross_char_duplicate_excluded_glyphs": cross_dup_excluded_glyphs,
        "timings_sec": {
            **t_marks,
            "wall_sec": round(time.perf_counter() - t_start, 3),
        },
    }
    atomic_write_json(out_dir / "meta.json", meta)
    return meta


def audit_category_skeleton(skeleton_jsonl: Path) -> dict[str, Any]:
    """Self-audit a category skeleton JSONL to prevent v1-style field degeneracy."""
    total = 0
    null_ops = 0
    stringified_comps = 0
    empty_priors = 0
    ops_distinct: set[str] = set()
    confs_distinct: set[float] = set()
    sources: dict[str, int] = defaultdict(int)
    chars_with_observed_support = 0
    sum_n_obs = 0
    max_n_obs = 0
    max_width_em_gt_125 = 0
    assembled_with_fallback_components = 0
    width_outlier_rejected = 0

    with skeleton_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            total += 1
            op = row.get("ids_operator")
            if not op:
                null_ops += 1
            else:
                ops_distinct.add(str(op))
            comps = row.get("components", [])
            if not comps or any(not isinstance(c, dict) or "radical" not in c for c in comps):
                stringified_comps += 1
            if not row.get("stroke_order_priors"):
                empty_priors += 1
            confs_distinct.add(round(float(row.get("confidence", 0.0)), 4))
            sources[str(row.get("source", "unknown"))] += 1
            n_obs = int(row.get("n_observed_glyphs") or 0)
            sum_n_obs += n_obs
            max_n_obs = max(max_n_obs, n_obs)
            if n_obs > 0:
                chars_with_observed_support += 1
            ev = row.get("evidence") or {}
            if isinstance(ev, dict):
                cf = ev.get("count_filter") or {}
                if isinstance(cf, dict) and str(cf.get("mode") or "").endswith("width_outlier_rejected"):
                    width_outlier_rejected += 1
                if str(row.get("source") or "") == "assembled" and ev.get("fallback_components"):
                    assembled_with_fallback_components += 1
            for st_a in row.get("strokes") or []:
                w_a = st_a.get("width_mean_em")
                if not isinstance(w_a, bool) and isinstance(w_a, (int, float)) and math.isfinite(float(w_a)) and float(w_a) > 125.0:
                    max_width_em_gt_125 += 1
                    break

    issues: list[str] = []
    if total == 0:
        issues.append("empty_skeleton")
    if null_ops > 0:
        issues.append(f"null_ids_operator:{null_ops}")
    if stringified_comps > 0:
        issues.append(f"non_structured_components:{stringified_comps}")
    if empty_priors > 0:
        issues.append(f"empty_stroke_order_priors:{empty_priors}")
    if total >= 20 and len(confs_distinct) <= 2:
        issues.append(f"degenerate_confidence_distinct:{len(confs_distinct)}")
    if total >= 20 and len(ops_distinct) <= 1:
        issues.append(f"degenerate_ids_operator_distinct:{len(ops_distinct)}")

    observed_ratio = round(chars_with_observed_support / total, 4) if total else 0.0
    observed_exact_ratio = round(sources.get("observed", 0) / total, 4) if total else 0.0
    warnings: list[str] = []
    if total >= 100 and observed_exact_ratio < 0.35:
        warnings.append(f"low_observed_exact_ratio:{observed_exact_ratio:.3f}<0.35")
    if total >= 100 and observed_ratio < 0.5:
        warnings.append(f"low_observed_support_ratio:{observed_ratio:.3f}<0.50")

    return {
        "path": str(skeleton_jsonl),
        "total_chars": total,
        "null_ids_operator": null_ops,
        "non_structured_components": stringified_comps,
        "empty_stroke_order_priors": empty_priors,
        "distinct_ids_operators": len(ops_distinct),
        "distinct_confidences": len(confs_distinct),
        "sources": dict(sources),
        "observed_ratio": observed_ratio,
        "observed_exact_ratio": observed_exact_ratio,
        "chars_with_observed_support": chars_with_observed_support,
        "mean_observed_glyphs": round(sum_n_obs / total, 4) if total else 0.0,
        "max_observed_glyphs": max_n_obs,
        "max_width_em_gt_125": max_width_em_gt_125,
        "assembled_with_fallback_components": assembled_with_fallback_components,
        "width_outlier_rejected": width_outlier_rejected,
        "warnings": warnings,
        "passed": len(issues) == 0,
        "issues": issues,
    }


def build_category_skeleton_job(payload: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable job for parallel ``--all-scripts`` L1 builds."""
    from mogu.store.repository import Repository

    cfg, script, kwargs = payload
    repo = None
    try:
        repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
        res = build_category_skeleton(cfg, repo, script=str(script), **dict(kwargs))
        return {"ok": True, "script": str(script), "result": res}
    except Exception as exc:  # noqa: BLE001 - batch isolates per-script failures
        return {"ok": False, "script": str(script), "error": f"{type(exc).__name__}: {exc}"[:500]}
    finally:
        if repo is not None:
            repo.close()
