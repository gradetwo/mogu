"""Build yanshi-fit style_fit_request.json from L1 skeleton, L2 style pack, and retrieval."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from mogu.config import MoguConfig
from mogu.ir.canonical import canonical_sha256
from mogu.retrieve.index import retrieve_for_char
from mogu.ir.canonical import canonical_script
from mogu.compose.constraints import normalize_nib_ar
from mogu.compose.morphology_prior import build_morphology_prior, load_char_row


def load_skeleton_index(cfg: MoguConfig, script: str) -> tuple[dict[str, dict[str, Any]], str]:
    """Load the full L1 skeleton.jsonl into a char->row dict once for batch reuse."""
    cat = canonical_script(script)
    jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
    if not jsonl.exists():
        return {}, "missing"
    index: dict[str, dict[str, Any]] = {}
    version = "2.0.0"
    with jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ch = row.get("char")
            if ch:
                index[str(ch)] = row
                if row.get("version"):
                    version = str(row["version"])
    return index, version


_SKELETON_INDEX_CACHE: dict[Path, tuple[int, int, dict[str, dict[str, Any]], str]] = {}


def _find_skeleton_entry(cfg: MoguConfig, script: str, char: str) -> tuple[dict[str, Any] | None, str]:
    cat = canonical_script(script)
    jsonl = cfg.paths.layer1_dir / cat / "skeleton.jsonl"
    if not jsonl.exists():
        return None, "missing"
    st = jsonl.stat()
    cached = _SKELETON_INDEX_CACHE.get(jsonl)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        idx, ver = cached[2], cached[3]
    else:
        idx, ver = load_skeleton_index(cfg, script)
        _SKELETON_INDEX_CACHE[jsonl] = (st.st_mtime_ns, st.st_size, idx, ver)
    row = idx.get(char)
    if row is not None:
        return row, str(row.get("version", ver))
    return None, ver


_STYLE_PACK_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _load_json_cached(cache: dict[Path, tuple[int, int, dict[str, Any]]], path: Path, max_entries: int = 128) -> dict[str, Any] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    cached = cache.get(path)
    if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
        return cached[2]
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(doc, dict):
        return None
    if len(cache) >= max_entries:
        cache.clear()
    cache[path] = (st.st_mtime_ns, st.st_size, doc)
    return doc


def _load_style_pack(cfg: MoguConfig, master_id: str) -> dict[str, Any] | None:
    sp_path = cfg.paths.layer2_dir / master_id / "style_pack.json"
    return _load_json_cached(_STYLE_PACK_CACHE, sp_path)


_PHYSICS_PRIOR_CACHE: dict[Path, tuple[int, int, dict[str, Any]]] = {}


def _load_physics_prior(cfg: MoguConfig, master_id: str) -> dict[str, Any] | None:
    """Load the master physics prior artifact emitted by the physics-prior stage.

    Older style packs did not embed ``physics_prior``; the real corpus stores it as a
    sibling artifact under ``layer2_masters/<master>/physics_prior_runs/physics_prior.json``.
    Without this loader material/nib/pressure priors stayed inert in every style-fit request.
    """
    base = cfg.paths.layer2_dir / master_id
    for rel in (
        Path("physics_prior_runs") / "physics_prior.json",
        Path("physics_prior.json"),
    ):
        doc = _load_json_cached(_PHYSICS_PRIOR_CACHE, base / rel, max_entries=64)
        if doc is not None:
            return doc
    return None


def _valid_frame_stat(raw: Any, *, require_positive: bool = False) -> bool:
    """Whether a token prior field carries real observations (not zero-filled placeholders)."""
    if not isinstance(raw, dict):
        return False
    n = raw.get("sample_count", raw.get("n", 0))
    try:
        n_val = int(n or 0)
    except (TypeError, ValueError):
        n_val = 0
    if n_val <= 0:
        return False
    id_rate = raw.get("identified_rate", 1.0)
    try:
        if float(id_rate or 0.0) <= 0.0:
            return False
    except (TypeError, ValueError):
        pass
    med = raw.get("median")
    if not isinstance(med, (int, float)) or isinstance(med, bool) or med != med:
        return False
    if require_positive and float(med) <= 0.0:
        return False
    return True


def _physics_frame_stat(raw: Any) -> dict[str, Any] | None:
    """Convert a physics-prior robust stat to a yanshi token-prior robust stat."""
    if not isinstance(raw, dict):
        return None
    med = raw.get("median")
    if not isinstance(med, (int, float)) or isinstance(med, bool) or med != med:
        return None
    n = raw.get("n", raw.get("sample_count", 0))
    try:
        n_val = int(n or 0)
    except (TypeError, ValueError):
        n_val = 0
    if n_val <= 0:
        return None
    out = _robust_stat(raw, fallback_n=n_val)
    out["identified_rate"] = 1.0
    out["source"] = "physics_prior_master"
    # Master physics prior is the only observed nib source when style-pack nib stats are
    # zero-filled; give it a meaningful pull (0.75) rather than a 0.3 toe-drag.
    out["nib_weight"] = 0.75
    return out




_YANSHI_SCRIPT_NAMES = {
    "kai": "kaishu",
    "kaishu": "kaishu",
    "xing": "xingshu",
    "xingshu": "xingshu",
    "running": "xingshu",
    "cao": "caoshu",
    "caoshu": "caoshu",
    "cursive": "caoshu",
    "li": "lishu",
    "lishu": "lishu",
    "clerical": "lishu",
    "zhuan": "zhuanshu",
    "zhuanshu": "zhuanshu",
    "seal": "zhuanshu",
}


def yanshi_script_name(script: str) -> str:
    """Map mogu canonical short script code to yanshi's full script name."""
    low = str(script or "kai").strip().lower()
    return _YANSHI_SCRIPT_NAMES.get(low, "kaishu")


def _robust_stat(raw: Any, *, fallback_n: int = 0) -> dict[str, Any]:
    """Convert a mogu robust_summary dict into yanshi RobustStat serde layout."""
    if not isinstance(raw, dict):
        return {
            "median": 0.0,
            "mad": 0.0,
            "q10": 0.0,
            "q90": 0.0,
            "sample_count": int(fallback_n),
            "rejected_outliers": 0,
            "n_eff": float(fallback_n),
        }
    median = raw.get("median", 0.0)
    mad = raw.get("mad", 0.0)
    q10 = raw.get("q10", median)
    q90 = raw.get("q90", median)
    sample_count = raw.get("sample_count", raw.get("n", fallback_n))
    n_eff = raw.get("n_eff", sample_count)
    try:
        sample_count = int(sample_count or 0)
    except (TypeError, ValueError):
        sample_count = 0
    return {
        "median": float(median or 0.0),
        "mad": float(mad or 0.0),
        "q10": float(q10 or 0.0),
        "q90": float(q90 or 0.0),
        "sample_count": sample_count,
        "rejected_outliers": int(raw.get("rejected_outliers", 0) or 0),
        "n_eff": float(n_eff or 0.0),
    }


def _dominant_label(raw: Any, default: str = "round") -> str:
    if isinstance(raw, dict) and raw:
        return str(max(raw.items(), key=lambda kv: float(kv[1] or 0.0))[0])
    if isinstance(raw, str) and raw:
        return raw
    return default


# mogu Stage-2B width-ratio labels -> yanshi renderer vocabulary.
# Previously labels such as "balanced"/"heavy_press"/"tapered_light" were forwarded
# verbatim and silently fell back to EntryStyle::Default in yanshi, so every observed
# entry/exit style token was inert.
_ENTRY_STYLE_MAP = {
    "balanced": "default",
    "heavy_press": "cangfeng",
    "tapered_light": "lufeng",
    "cangfeng": "cangfeng",
    "lufeng": "lufeng",
    "qiefeng": "qiefeng",
    "cantou": "cantou",
}
_EXIT_STYLE_MAP = {
    "balanced": "default",
    "heavy_press": "huifeng",
    "sharp_taper": "chufeng",
    "huifeng": "huifeng",
    "chufeng": "chufeng",
    "xuanzhen": "xuanzhen",
    "chuilu": "chuilu",
    "yanwei": "yanwei",
    "zhuan_round": "zhuan_round",
}
_CORNER_STYLE_MAP = {
    "round": "round",
    "square_chisel": "square_chisel",
    "auto": "auto",
    "zhuan_uniform": "zhuan_uniform",
}


def _map_style_label(raw: Any, mapping: dict[str, str], default: str) -> str:
    label = _dominant_label(raw, default)
    return mapping.get(label.lower(), label if label else default)


_ENTRY_STYLE_VALID = {"balanced", "heavy_press", "tapered_light", "cangfeng", "lufeng", "qiefeng", "cantou", "zhufeng"}
_EXIT_STYLE_VALID = {
    "balanced", "heavy_press", "sharp_taper", "huifeng", "chufeng",
    "xuanzhen", "chuilu", "yanwei", "zhuan_round", "dunbi",
}


def _preferred_style_dist(raw: dict[str, Any], field: str) -> Any:
    """Use the L2 hierarchical Dirichlet posterior mean for entry/exit style when present."""
    post = raw.get(f"{field}_posterior")
    if isinstance(post, dict):
        mean = post.get("mean")
        if isinstance(mean, dict) and mean:
            return mean
    return raw.get(field)


def _domain_dominant_style(
    raw: Any,
    mapping: dict[str, str],
    valid: set[str],
    default: str,
    *,
    fallback: Any = None,
) -> str:
    """Pick the dominant style only from labels valid for that endpoint domain.

    Reversed Stage 2 strokes used to leak exit labels (e.g. huifeng) into entry
    distributions; without filtering, the argmax could be a cross-domain label
    that yanshi silently maps to Default.  Filter both the primary and partial
    fallback distributions to valid endpoint labels before mapping.
    """
    for cand in (raw, fallback):
        if not isinstance(cand, (dict, str)):
            continue
        if isinstance(cand, dict):
            filtered = {
                str(k).lower(): float(v)
                for k, v in cand.items()
                if str(k).lower() in valid and isinstance(v, (int, float)) and float(v) > 0
            }
            if filtered:
                label = max(filtered.items(), key=lambda kv: kv[1])[0]
                return mapping.get(label, label)
        else:
            label = str(cand).strip().lower()
            if label in valid:
                return mapping.get(label, label)
    return default


def _physics_style_dominant(raw: Any, *, min_ratio: float = 0.55, min_count: int = 3) -> str | None:
    """Return a physics-prior style label when its dominant share is trustworthy."""
    if not isinstance(raw, dict) or not raw:
        return None
    best_label = None
    best_ratio = 0.0
    best_count = 0
    for label, val in raw.items():
        if isinstance(val, dict):
            ratio = float(val.get("ratio", 0.0) or 0.0)
            count = int(val.get("count", 0) or 0)
        else:
            try:
                ratio = float(val)
            except (TypeError, ValueError):
                ratio = 0.0
            count = 0
        if ratio > best_ratio:
            best_ratio, best_label, best_count = ratio, str(label), count
    if best_label and best_ratio >= min_ratio and best_count >= min_count:
        return best_label
    return None


def _centroid_stat(raw: Any, idx: int, fallback_n: float = 0.0) -> dict[str, Any] | None:
    """Convert physics/style-pack 2D optical_centroid {median:[x,y],mad:[x,y]} to RobustStat."""
    if not isinstance(raw, dict):
        return None
    med = raw.get("median")
    mad = raw.get("mad")
    if not isinstance(med, (list, tuple)) or len(med) <= idx:
        return None
    try:
        m = float(med[idx])
        md = float(mad[idx]) if isinstance(mad, (list, tuple)) and len(mad) > idx else 0.0
    except (TypeError, ValueError):
        return None
    n = raw.get("sample_count", raw.get("n", raw.get("n_eff", 0)))
    try:
        n_val = int(n or 0)
    except (TypeError, ValueError):
        n_val = 0
    if n_val <= 0:
        n_val = max(1, int(round(float(fallback_n or 0.0))))
    return {
        "median": m,
        "mad": abs(md),
        "q10": m - 1.2816 * abs(md),
        "q90": m + 1.2816 * abs(md),
        "sample_count": n_val,
        "rejected_outliers": 0,
        "n_eff": float(raw.get("n_eff", n_val) or 0.0),
    }


def _aggregate_slot_stats(raw_slots: dict[str, Any]) -> dict[int, dict[str, Any]]:
    """Aggregate per-component style-token buckets into slot-level distributions.

    by_component_slot keys are ``{component_id}@slot``. The previous implementation keyed the
    output only by integer slot, so 1,800+ component buckets silently overwrote each other and
    only the last component per slot survived. Aggregate with sample-count weighting instead.
    """
    buckets: dict[int, list[tuple[dict[str, Any], float]]] = {}
    for idx, (key, raw) in enumerate(sorted(raw_slots.items())):
        if not isinstance(raw, dict):
            continue
        slot = _slot_id_from_key(key, raw, fallback=idx)
        n = raw.get("n", raw.get("sample_count", raw.get("n_eff", 0)))
        try:
            w = float(n or 0.0)
        except (TypeError, ValueError):
            w = 0.0
        if w <= 0.0:
            w = 1.0
        buckets.setdefault(slot, []).append((raw, w))
    out: dict[int, dict[str, Any]] = {}
    for slot, items in buckets.items():
        total_w = sum(w for _, w in items)
        agg: dict[str, Any] = {
            "slot": slot,
            "n": int(round(total_w)),
            "n_eff": sum(float(r.get("n_eff", w) or 0.0) for r, w in items),
        }
        for field in ("stroke_count", "width_ratio", "height_ratio", "center_x_em", "center_y_em"):
            vals: list[tuple[float, float, float]] = []
            for raw, w in items:
                stat = raw.get(field)
                if not isinstance(stat, dict):
                    continue
                med = stat.get("median")
                if isinstance(med, (int, float)) and not isinstance(med, bool):
                    mad = stat.get("mad", 0.0)
                    try:
                        mad_f = abs(float(mad or 0.0))
                    except (TypeError, ValueError):
                        mad_f = 0.0
                    vals.append((float(med), mad_f, w))
            if not vals:
                continue
            wt = sum(w for _, _, w in vals)
            mean = sum(med * w for med, _, w in vals) / wt
            # Law of total variance: within-bucket MAD + spread between bucket medians.
            var = sum(w * ((mad_f * 1.4826) ** 2 + (med - mean) ** 2) for med, mad_f, w in vals) / wt
            mad_agg = math.sqrt(max(0.0, var)) / 1.4826
            agg[field] = {
                "median": round(mean, 6),
                "mad": round(mad_agg, 6),
                "q10": round(mean - 1.2816 * mad_agg, 6),
                "q90": round(mean + 1.2816 * mad_agg, 6),
                "n": int(round(wt)),
                "n_eff": round(wt, 2),
            }
        out[slot] = agg
    return out


def _slot_id_from_key(key: Any, value: Any = None, fallback: int = 0) -> int:
    if isinstance(value, dict):
        for k in ("slot", "component_slot"):
            if k in value:
                try:
                    return int(value[k])
                except (TypeError, ValueError):
                    pass
    text = str(key)
    if "@" in text:
        suffix = text.rsplit("@", 1)[1]
        try:
            return int(suffix)
        except (TypeError, ValueError):
            text = suffix
    if text.isdigit():
        return int(text)
    low = text.lower()
    if low in ("left", "top", "outer", "single", "left_top", "左上"):
        return 0
    if low in ("right", "bottom", "inner", "right_bottom", "右下"):
        return 1
    if low in ("third", "middle", "center", "中"):
        return 2
    return int(fallback)


def convert_mogu_style_pack_to_yanshi_ir(
    style_pack: dict[str, Any] | None,
    *,
    master_id: str,
    script: str,
    physics_prior: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Convert mogu L2 style_pack.json into a complete yanshi StylePackIr, or None if absent.

    The output matches yanshi's ``callig-style-pack/2.0`` (StylePackIr) serde schema exactly so
    ``yanshi-fit style-fit --request`` can deserialize it without lossy/unknown fields.
    """
    if not style_pack:
        return None
    sp = style_pack
    partial_ev = sp.get("partial_evidence") if isinstance(sp.get("partial_evidence"), dict) else None
    pe_metrics = partial_ev.get("metrics") if isinstance(partial_ev, dict) and isinstance(partial_ev.get("metrics"), dict) else {}

    def _pe_mean(key: str) -> float | None:
        raw = pe_metrics.get(key)
        if isinstance(raw, dict) and raw.get("mean") is not None:
            try:
                return float(raw["mean"])
            except (TypeError, ValueError):
                return None
        return None

    def _pe_ratio(counts_key: str, key: str) -> float | None:
        counts = partial_ev.get(counts_key) if isinstance(partial_ev, dict) and isinstance(partial_ev.get(counts_key), dict) else {}
        total = sum(float(v) for v in counts.values() if isinstance(v, (int, float)) and float(v) > 0)
        if total <= 0:
            return None
        return max(0.0, min(1.0, float(counts.get(key, 0) or 0) / total))

    created = sp.get("created_from") or {}
    total_glyphs = int(created.get("total_glyphs", created.get("glyph_count", 0)) or 0)
    accepted_glyphs = int(created.get("accepted_glyphs", created.get("glyph_count", total_glyphs)) or 0)
    mat_section = sp.get("material") if isinstance(sp.get("material"), dict) else {}
    mat_med = mat_section.get("median") if isinstance(mat_section.get("median"), dict) else {}
    mat_dist = mat_section.get("distribution") if isinstance(mat_section.get("distribution"), dict) else {}
    mat_n_eff = float(mat_section.get("n_eff", 0.0) or 0.0)
    phys_mat = physics_prior.get("material") if isinstance(physics_prior, dict) and isinstance(physics_prior.get("material"), dict) else {}

    def _stat_value(raw: Any) -> tuple[float | None, float]:
        """Return (median, n_eff) from a robust summary dict or scalar."""
        if isinstance(raw, dict):
            val = raw.get("median")
            try:
                n_val = float(raw.get("n_eff", raw.get("n", 0.0)) or 0.0)
            except (TypeError, ValueError):
                n_val = 0.0
            try:
                fval = float(val) if val is not None else None
            except (TypeError, ValueError):
                fval = None
            return (fval if fval is not None and math.isfinite(fval) else None), n_val
        try:
            fval = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            fval = None
        return (fval if fval is not None and math.isfinite(fval) else None), 0.0

    # Style-pack material.median is frequently empty (0/33 real L2 packs in our
    # corpus) even when the physics prior measured real material constants on the
    # same master's strokes.  Use the measured physics material as fallback rather
    # than silently shipping hardcoded defaults to yanshi.
    phys_material_n = 0.0
    for _pm_val in phys_mat.values():
        _pm_m, _pm_n = _stat_value(_pm_val)
        if _pm_m is not None:
            phys_material_n = max(phys_material_n, _pm_n)
    if mat_n_eff <= 0.0 and phys_material_n > 0.0:
        mat_n_eff = phys_material_n

    def _mf(key: str, default: float) -> float:
        for _src in (mat_med, phys_mat):
            if not isinstance(_src, dict) or key not in _src:
                continue
            fval, _n = _stat_value(_src.get(key))
            if fval is not None:
                return fval
        try:
            return float(default)
        except (TypeError, ValueError):
            return float(default)

    _kind_tokens_for_nib = (sp.get("style_tokens") or {}).get("by_stroke_kind") if isinstance(sp.get("style_tokens"), dict) else None

    def _weighted_kind_nib(src_key: str, valid_range: tuple[float, float]) -> float | None:
        num = den = 0.0
        if not isinstance(_kind_tokens_for_nib, dict):
            return None
        for _raw_k in _kind_tokens_for_nib.values():
            if not isinstance(_raw_k, dict):
                continue
            raw_stat = _raw_k.get(src_key)
            if isinstance(raw_stat, dict):
                try:
                    if float(raw_stat.get("identified_rate", 1.0) or 0.0) <= 0.0:
                        continue
                except (TypeError, ValueError):
                    continue
            fval, _n = _stat_value(raw_stat)
            if fval is None or not (valid_range[0] <= fval <= valid_range[1]):
                continue
            try:
                wk = float(_raw_k.get("n_eff") or _raw_k.get("n") or 1.0)
            except (TypeError, ValueError):
                wk = 1.0
            wk = max(1.0, wk)
            num += fval * wk
            den += wk
        return (num / den) if den > 0.0 else None
    phys_brush_dist = phys_mat.get("brush_names") if isinstance(phys_mat.get("brush_names"), dict) else {}
    brush_src = mat_dist.get("brush_name") or phys_brush_dist
    if isinstance(brush_src, dict) and brush_src and any(isinstance(v, dict) for v in brush_src.values()):
        brush_name = str(
            max(
                brush_src.items(),
                key=lambda kv: float(kv[1].get("ratio", kv[1].get("count", 0.0)) or 0.0)
                if isinstance(kv[1], dict) else 0.0,
            )[0]
        )
    else:
        brush_name = _dominant_label(brush_src, "maobi-jianhao")
    paper_kind = str(mat_med.get("paper_kind") or "xuan_half")
    # Partial-source evidence only raises conservative material priors when real
    # partial glyphs show stronger side-brush / dry-edge behavior than the small
    # complete glyph set could estimate. Never lowers priors and never touches
    # topology or morphology fields.
    side_brush_prior = min(1.0, max(0.0, _mf("side_brush_ratio", 0.0)))
    # Complete-glyph per-kind face_state distribution (Stage 1 ink-based 侧锋 measure
    # preserved through Bridge -> L2). Weighted by n_eff across stroke kinds.
    _l2_by_kind = (sp.get("style_tokens") or {}).get("by_stroke_kind") if isinstance(sp.get("style_tokens"), dict) else None
    _l2_dry_num = 0.0
    _l2_dry_den = 0.0
    if isinstance(_l2_by_kind, dict):
        _l2_side_num = 0.0
        _l2_side_den = 0.0
        _l2_kind_aliases = {
            "wan": "zhe", "gou": "zhe", "heng_zhe": "zhe", "zhe_gou": "zhe",
            "heng_zhe_gou": "zhe", "shu_wan_gou": "zhe", "shu_gou": "zhe",
            "heng_gou": "zhe", "lian": "heng",
        }
        _seen_l2_kinds: set[str] = set()
        for _raw_key, _raw_k in _l2_by_kind.items():
            if not isinstance(_raw_k, dict):
                continue
            _canon_k = _l2_kind_aliases.get(str(_raw_key).strip().lower(), str(_raw_key).strip().lower())
            if _canon_k in _seen_l2_kinds:
                continue
            _seen_l2_kinds.add(_canon_k)
            _fs = _raw_k.get("face_state")
            try:
                _wk = float(_raw_k.get("n_eff") or _raw_k.get("n") or 0.0)
            except (TypeError, ValueError):
                _wk = 0.0
            if isinstance(_fs, dict) and _fs and _wk > 0.0:
                _cs = float(_fs.get("cefeng", 0.0) or 0.0)
                _l2_side_num += max(0.0, min(1.0, _cs)) * _wk
                _l2_side_den += _wk
            _dry_raw = _raw_k.get("dryness_mean")
            _dry_val = _dry_raw.get("median") if isinstance(_dry_raw, dict) else _dry_raw
            try:
                _dry_f = float(_dry_val) if _dry_val is not None else None
            except (TypeError, ValueError):
                _dry_f = None
            if _dry_f is not None and math.isfinite(_dry_f) and _wk > 0.0:
                _l2_dry_num += max(0.0, min(1.0, _dry_f)) * _wk
                _l2_dry_den += _wk
        if _l2_side_den > 0.0:
            side_brush_prior = max(side_brush_prior, min(1.0, _l2_side_num / _l2_side_den))
    side_ratio_pe = partial_ev.get("face_state_counts") if isinstance(partial_ev, dict) else None
    if isinstance(side_ratio_pe, dict):
        _pe_tot = sum(float(v) for v in side_ratio_pe.values() if isinstance(v, (int, float)) and float(v) > 0)
        if _pe_tot > 0:
            side_brush_prior = max(side_brush_prior, min(1.0, float(side_ratio_pe.get("cefeng", 0) or 0) / _pe_tot))
    dry_crisp_prior = min(1.0, max(0.0, _mf("dry_edge_crispness", 0.35)))
    if _l2_dry_den > 0.0:
        dry_crisp_prior = max(dry_crisp_prior, min(1.0, _l2_dry_num / _l2_dry_den))
    dry_pe = _pe_mean("partial_dryness_mean")
    if dry_pe is not None:
        dry_crisp_prior = max(dry_crisp_prior, min(1.0, max(0.0, dry_pe)))
    _fitted_nib_angle = _mf("fitted_nib_angle_deg", float("nan"))
    if not math.isfinite(_fitted_nib_angle):
        _fitted_nib_angle = _mf("nib_angle_deg", float("nan"))
    if not math.isfinite(_fitted_nib_angle):
        _fallback_nib_angle = _weighted_kind_nib("nib_angle_deg", (0.0, 180.0))
        _fitted_nib_angle = _fallback_nib_angle if _fallback_nib_angle is not None else float("nan")
    _fitted_nib_ar = _mf("fitted_nib_ar", float("nan"))
    if not math.isfinite(_fitted_nib_ar):
        _fitted_nib_ar = _mf("nib_ar", float("nan"))
    if not math.isfinite(_fitted_nib_ar) or not (0.25 <= _fitted_nib_ar <= 1.0):
        _fallback_nib_ar = _weighted_kind_nib("nib_ar", (0.25, 1.0))
        _fitted_nib_ar = _fallback_nib_ar if _fallback_nib_ar is not None else float("nan")
    material: dict[str, Any] = {
        "fitted_material": {
            "brush_name": brush_name,
            "paper_kind": paper_kind,
            "water_load": min(0.90, max(0.15, _mf("water_load", 0.45))),
            "dry_edge_crispness": dry_crisp_prior,
            "ink_floor_luma": min(1.0, max(0.0, _mf("ink_floor_luma", 0.0))),
            "tip_ink": min(1.0, max(0.25, _mf("tip_ink", 0.88))),
            "belly_ink": min(0.95, max(0.20, _mf("belly_ink", 0.72))),
            "size_scale": min(2.2, max(0.5, _mf("size_scale", 1.0))),
        },
        "fitted_nib_angle_deg": round(float(_fitted_nib_angle), 4) if math.isfinite(_fitted_nib_angle) else None,
        "fitted_nib_ar": normalize_nib_ar(float(_fitted_nib_ar))[0]
        if math.isfinite(_fitted_nib_ar) and 0.25 <= _fitted_nib_ar <= 1.0
        else None,
        "side_brush_ratio": side_brush_prior,
        "confidence": min(1.0, max(0.0, mat_n_eff / (mat_n_eff + 3.0))) if mat_n_eff > 0 else 0.0,
    }

    tokens = sp.get("style_tokens") if isinstance(sp.get("style_tokens"), dict) else {}
    global_tokens = tokens.get("global") if isinstance(tokens.get("global"), dict) else {}
    by_kind = tokens.get("by_stroke_kind") if isinstance(tokens.get("by_stroke_kind"), dict) else {}
    phys_styles = physics_prior.get("styles") if isinstance(physics_prior, dict) and isinstance(physics_prior.get("styles"), dict) else {}
    phys_entry = _physics_style_dominant(phys_styles.get("entry"))
    phys_exit = _physics_style_dominant(phys_styles.get("exit"))
    phys_corner = _physics_style_dominant(phys_styles.get("corner"))
    phys_connection = _physics_style_dominant(phys_styles.get("connection"))
    stroke_kind_distributions: dict[str, Any] = {}
    for kind, raw in by_kind.items():
        if not isinstance(raw, dict):
            continue
        width_em = _robust_stat(raw.get("width_mean_em"))
        nib_angle = _robust_stat(raw.get("nib_angle_deg"))
        nib_ar = _robust_stat(raw.get("nib_ar"))
        stroke_kind_distributions[str(kind)] = {
            "kind": str(kind),
            "width_em": width_em,
            "length_em": _robust_stat(raw.get("length_em")),
            "nib_angle_deg": nib_angle,
            "nib_ar": nib_ar,
            # Per-kind measured L2 style wins; physics/partial/global priors only
            # fill gaps.  Previously a trustworthy global physics style overwrote
            # every kind's own entry/exit/corner distribution.
            "dominant_entry_style": (
                _domain_dominant_style(
                    _preferred_style_dist(raw, "entry_style"), _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, "",
                )
                or (_ENTRY_STYLE_MAP.get(str(phys_entry), str(phys_entry)) if phys_entry else None)
                or _domain_dominant_style(
                    None, _ENTRY_STYLE_MAP, _ENTRY_STYLE_VALID, "default",
                    fallback=partial_ev.get("entry_style_counts") if isinstance(partial_ev, dict) else None,
                )
            ),
            "dominant_exit_style": (
                _domain_dominant_style(
                    _preferred_style_dist(raw, "exit_style"), _EXIT_STYLE_MAP, _EXIT_STYLE_VALID, "",
                )
                or (_EXIT_STYLE_MAP.get(str(phys_exit), str(phys_exit)) if phys_exit else None)
                or _domain_dominant_style(
                    None, _EXIT_STYLE_MAP, _EXIT_STYLE_VALID, "default",
                    fallback=partial_ev.get("exit_style_counts") if isinstance(partial_ev, dict) else None,
                )
            ),
            "dominant_corner_style": (
                _map_style_label(raw.get("corner_style"), _CORNER_STYLE_MAP, "")
                or phys_corner
                or "round"
            ),
            "dominant_edge_mode": _dominant_label(raw.get("edge_mode"), "smooth"),
            "chord_angle_deg": _robust_stat(raw.get("chord_angle_deg")),
            "arc_chord_ratio": _robust_stat(raw.get("arc_chord_ratio")),
            "thick_thin_ratio": _robust_stat(raw.get("thick_thin_ratio")),
            "entry_width_ratio": _robust_stat(raw.get("entry_width_ratio")),
            "exit_width_ratio": _robust_stat(raw.get("exit_width_ratio")),
        }

    by_slot = tokens.get("by_component_slot") if isinstance(tokens.get("by_component_slot"), dict) else {}
    slot_distributions: dict[str, Any] = {}
    for slot, agg in _aggregate_slot_stats(by_slot).items():
        slot_distributions[str(slot)] = {
            "slot": slot,
            "stroke_count": _robust_stat(agg.get("stroke_count")),
            "width_ratio": _robust_stat(agg.get("width_ratio")),
            "height_ratio": _robust_stat(agg.get("height_ratio")),
            "center_x_em": _robust_stat(agg.get("center_x_em")),
            "center_y_em": _robust_stat(agg.get("center_y_em")),
        }

    radical_prototypes: list[dict[str, Any]] = []
    for idx, raw in enumerate(sp.get("radical_prototypes") or []):
        if not isinstance(raw, dict):
            continue
        centerlines = raw.get("canonical_centerlines_em")
        if not isinstance(centerlines, list) or not centerlines:
            continue
        widths = raw.get("canonical_widths_em")
        if not isinstance(widths, list):
            widths = []
        radical_prototypes.append(
            {
                "radical_key": str(raw.get("radical_key") or raw.get("radical") or raw.get("component_id") or f"rad_{idx}"),
                "component_slot": _slot_id_from_key(raw.get("component_slot", raw.get("slot", 0)), raw, fallback=idx),
                "sample_count": int(raw.get("sample_count", raw.get("n", 0)) or 0),
                "n_eff": float(raw.get("n_eff", 0.0) or 0.0),
                "mean_iou": float(raw.get("mean_iou", raw.get("mean_soft_iou", 0.0)) or 0.0),
                "stroke_kinds": [str(x) for x in (raw.get("stroke_kinds") or [])],
                "canonical_centerlines_em": [
                    [[float(p[0]), float(p[1])] for p in cl if isinstance(p, (list, tuple)) and len(p) >= 2]
                    for cl in centerlines
                    if isinstance(cl, list)
                ],
                "canonical_widths_em": [float(w) for w in widths],
            }
        )

    stroke_role_distributions: dict[str, Any] = {}
    raw_role_dists = sp.get("stroke_role_distributions")
    if isinstance(raw_role_dists, dict):
        for rkey, raw in raw_role_dists.items():
            if not isinstance(raw, dict):
                continue
            stroke_role_distributions[str(rkey)] = {
                "kind": str(raw.get("kind") or str(rkey).split(":", 1)[0]),
                "role": str(raw.get("role") or (str(rkey).split(":", 1)[1] if ":" in str(rkey) else "secondary")),
                "width_em": _robust_stat(raw.get("width_em")),
                "width_ratio": _robust_stat(raw.get("width_ratio")),
                "overhang_ratio": _robust_stat(raw.get("overhang_ratio")),
                "chord_angle_deg": _robust_stat(raw.get("chord_angle_deg")),
                "length_em": _robust_stat(raw.get("length_em")),
            }

    organ_prototypes: list[dict[str, Any]] = []
    for raw in sp.get("organ_bank") or sp.get("organ_prototypes") or []:
        if not isinstance(raw, dict):
            continue
        duv = raw.get("delta_uv") or []
        if not isinstance(duv, list) or not duv:
            continue
        organ_prototypes.append(
            {
                "organ_class": str(raw.get("organ_class") or "entry"),
                "stroke_kind": str(raw.get("stroke_kind") or "heng"),
                "style_label": str(raw.get("style_label") or "round"),
                "delta_uv": [[float(p[0]), float(p[1])] for p in duv if isinstance(p, (list, tuple)) and len(p) >= 2],
                "width_left_ratio": [float(x) for x in (raw.get("width_left_ratio") or [])],
                "width_right_ratio": [float(x) for x in (raw.get("width_right_ratio") or [])],
                "nib_angle_deg": float(raw.get("nib_angle_deg") or 45.0),
                "sample_count": int(raw.get("sample_count") or 1),
            }
        )

    arch_bowing_raw = sp.get("arch_bowing_coeff")
    arch_bowing_coeff = _robust_stat(arch_bowing_raw) if isinstance(arch_bowing_raw, dict) else None

    posture_cage_raw = sp.get("posture_cage")
    posture_cage = None
    if isinstance(posture_cage_raw, dict) and all(k in posture_cage_raw for k in ("tl", "tr", "br", "bl")):
        posture_cage = {
            "tl": [float(posture_cage_raw["tl"][0]), float(posture_cage_raw["tl"][1])],
            "tr": [float(posture_cage_raw["tr"][0]), float(posture_cage_raw["tr"][1])],
            "br": [float(posture_cage_raw["br"][0]), float(posture_cage_raw["br"][1])],
            "bl": [float(posture_cage_raw["bl"][0]), float(posture_cage_raw["bl"][1])],
            "top_bottom_ratio": float(posture_cage_raw.get("top_bottom_ratio", 1.0)),
            "left_right_taper": float(posture_cage_raw.get("left_right_taper", 1.0)),
            "global_tilt_deg": float(posture_cage_raw.get("global_tilt_deg", 0.0)),
            "sample_count": int(posture_cage_raw.get("sample_count", 0)),
        }

    n_eff = float(mat_n_eff or 0.0)
    return {
        "schema_version": "callig-style-pack/2.0",
        "style_id": f"{master_id}:{yanshi_script_name(script)}",
        "script": yanshi_script_name(script),
        "master": master_id,
        "source_plate_ids": [str(x) for x in (sp.get("source_plate_ids") or []) if x],
        "total_glyphs": total_glyphs,
        "accepted_glyphs": accepted_glyphs,
        "n_eff": n_eff,
        "zhonggong_ratio": _robust_stat(global_tokens.get("zhonggong_ratio")),
        "aspect_ratio": _robust_stat(global_tokens.get("aspect_ratio")),
        "ink_fill_ratio": _robust_stat(global_tokens.get("ink_fill_ratio")),
        "bbox_area_ratio": _robust_stat(global_tokens.get("bbox_area_ratio")),
        "optical_centroid_x": _centroid_stat(
            global_tokens.get("optical_centroid"),
            0,
            fallback_n=float(sp.get("effective_sample_size", 0.0) or 0.0),
        )
        or _robust_stat(None),
        "optical_centroid_y": _centroid_stat(
            global_tokens.get("optical_centroid"),
            1,
            fallback_n=float(sp.get("effective_sample_size", 0.0) or 0.0),
        )
        or _robust_stat(None),
        "shrinkage_weights": {
            str(k): round(float(v.get("master_weight", 1.0)), 4)
            for k, v in (sp.get("shrinkage_to_category") or {}).items()
            if isinstance(v, dict) and isinstance(v.get("master_weight"), (int, float))
        },
        "connection_style": phys_connection or "independent",
        "low_sample": bool(sp.get("low_sample", False)),
        "sample_size_tier": str(sp.get("sample_size_tier") or ""),
        "effective_sample_size": float(sp.get("effective_sample_size", 0.0) or 0.0),
        "quality_mean_confidence": float(
            ((sp.get("quality_summary") or {}).get("mean_confidence", 0.0) or 0.0)
            if isinstance(sp.get("quality_summary"), dict) else 0.0
        ),
        "material": material,
        "stroke_kind_distributions": stroke_kind_distributions,
        "slot_distributions": slot_distributions,
        "radical_prototypes": radical_prototypes,
        "stroke_role_distributions": stroke_role_distributions,
        "organ_prototypes": organ_prototypes,
        "arch_bowing_coeff": arch_bowing_coeff,
        "posture_cage": posture_cage,
        "warnings": [str(w) for w in (sp.get("warnings") or [])],
        "created_at": sp.get("created_at"),
        "input_files": [str(f) for f in (sp.get("input_files") or []) if f],
    }


def build_style_fit_request(
    cfg: MoguConfig,
    master_id: str,
    char: str,
    script: str,
    *,
    variant: str = "traditional",
    num_candidates: int = 3,
    allow_imitation: bool = False,
    skeleton_index: dict[str, dict[str, Any]] | None = None,
    skeleton_version_override: str | None = None,
    style_pack_doc: dict[str, Any] | None = None,
    seed: int | None = None,
    style_strength: float | None = 0.5,
    base_skeleton_ir: dict[str, Any] | None = None,
    generation_tier: str | None = None,
) -> dict[str, Any]:
    """Construct a deterministic style_fit_request.json payload."""
    tier_default_strength = {
        "tier2_borrowed_stylefit": 0.70,
        "tier3_l1_stylefit": 0.82,
        "tier4_canonical_stylefit": 0.90,
    }
    if generation_tier in tier_default_strength and style_strength is None:
        style_strength = tier_default_strength[generation_tier]
    if base_skeleton_ir is not None:
        ir_strokes = []
        for idx_s, st in enumerate(base_skeleton_ir.get("strokes") or []):
            pts = st.get("centerline_mean_em") or st.get("centerline_em") or st.get("pts") or []
            if len(pts) < 2:
                continue
            widths = st.get("widths_em") or []
            w_val = float(st.get("width_mean_em", st.get("width_em", (sum(widths) / len(widths) if widths else 26.0))))
            ir_strokes.append({
                "index": idx_s,
                "kind": str(st.get("kind") or "heng"),
                "slot": str(st.get("component_slot") or st.get("slot") or "body"),
                "n": 1,
                "centerline_mean_em": pts,
                "width_mean_em": w_val,
                "fallback": False,
            })
        skeleton_entry = {
            "char": char,
            "script": script,
            "strokes": ir_strokes,
            "version": str(skeleton_version_override or generation_tier or "base_ir/1.0"),
        }
        skeleton_version = str(skeleton_entry["version"])
    elif skeleton_index is not None:
        skeleton_entry = skeleton_index.get(char)
        skeleton_version = str(
            (skeleton_entry or {}).get("version") or skeleton_version_override or "2.0.0"
        )
    else:
        skeleton_entry, skeleton_version = _find_skeleton_entry(cfg, script, char)
    style_pack = style_pack_doc if style_pack_doc is not None else _load_style_pack(cfg, master_id)
    physics_prior = style_pack.get("physics_prior") if isinstance(style_pack, dict) else None
    if not isinstance(physics_prior, dict):
        physics_prior = _load_physics_prior(cfg, master_id)

    morphology_prior = build_morphology_prior(
        cfg, script=script, char=char, master_id=master_id
    )
    if skeleton_entry is None:
        # Fallback to Stage 3 corpus row (components/priors/morphology) when legacy L1
        # skeleton.jsonl has not been generated yet.
        stage3_row = load_char_row(cfg, script, char)
        if stage3_row:
            skeleton_entry = {
                k: v
                for k, v in stage3_row.items()
                if k in (
                    "char", "ids", "ids_operator", "components", "component_slots",
                    "stroke_count_prior", "stroke_order_priors", "proportion_stats",
                    "stroke_stats", "morphology_stats", "script_category", "source",
                    "exemplar_strokes",
                )
            }
            if skeleton_entry.get("exemplar_strokes"):
                # Yanshi's base skeleton contract uses ``strokes``; Stage 3 stores the
                # best exemplar's compact vector strokes under ``exemplar_strokes``.
                skeleton_entry["strokes"] = list(skeleton_entry["exemplar_strokes"])
            skeleton_entry["version"] = str(stage3_row.get("schema_version") or "corpus-stage3/1.0")
    elif morphology_prior:
        skeleton_entry = dict(skeleton_entry)
        skeleton_entry["morphology_stats"] = morphology_prior["metrics"]
        skeleton_entry["morphology_source"] = morphology_prior["sources"]

    chassis_rec = skeleton_entry or {
        "char": char,
        "ids_operator": "single",
        "components": [{"slot": "single", "radical": char}],
        "stroke_order_priors": [],
    }
    retrieval = retrieve_for_char(
        cfg,
        master_id=master_id,
        chassis_rec=chassis_rec,
        top_k=5,
        allow_imitation=allow_imitation,
        morphology_prior=morphology_prior,
        script=script,
        style_pack=style_pack,
    )

    sample_count = 0
    style_pack_version = "none"
    if style_pack:
        sample_count = int(style_pack.get("created_from", {}).get("glyph_count", 0))
        style_pack_version = str(style_pack.get("version", "unknown"))

    has_direct_radical = bool(retrieval.get("radical_available", False))
    small_sample = sample_count < cfg.gates.shrinkage_prior_strength

    # Explicit full yanshi six-term energy contract + material-prior share. Previously
    # layout/smooth were omitted and silently fell back to yanshi defaults (0.25/0.10),
    # while material was not parsed at all; now every weight is declared and normalized.
    weights = {
        "radical": 0.42 if has_direct_radical else 0.20,
        "stroke": 0.34 if small_sample else 0.26,
        "struct": 0.16 if small_sample else 0.24,
        "layout": 0.12,
        "smooth": 0.06,
        "material": 0.12,
        "morphology": 0.16 if morphology_prior else 0.0,
    }
    total_w = sum(weights.values())
    weights = {k: round(v / total_w, 4) for k, v in weights.items()}

    # Downweight tokens with low identified_rate
    token_priors: dict[str, Any] = {}
    if style_pack:
        for k, v in style_pack.get("style_tokens", {}).items():
            if isinstance(v, dict):
                id_rate = float(v.get("identified_rate", 1.0))
                effective_weight = round(max(0.1, min(1.0, id_rate)), 4)
                token_priors[k] = {**v, "constraint_weight": effective_weight}

    # The L2 style-pack nib fields are often zero-filled placeholders (sample_count=0,
    # identified_rate=0). Forwarding them makes yanshi pull every stroke's nib angle/AR
    # toward 0. Fill missing per-kind nib priors from the master physics prior instead.
    phys_material = physics_prior.get("material") if isinstance(physics_prior, dict) else None
    phys_angle = _physics_frame_stat((phys_material or {}).get("nib_angle_deg")) if isinstance(phys_material, dict) else None
    phys_ar = _physics_frame_stat((phys_material or {}).get("nib_ar")) if isinstance(phys_material, dict) else None
    token_by_kind = token_priors.get("by_stroke_kind") if isinstance(token_priors.get("by_stroke_kind"), dict) else None
    if token_by_kind:
        for kind_stat in token_by_kind.values():
            if not isinstance(kind_stat, dict):
                continue
            if phys_angle is not None and not _valid_frame_stat(kind_stat.get("nib_angle_deg")):
                kind_stat["nib_angle_deg"] = dict(phys_angle)
            if phys_ar is not None and not _valid_frame_stat(kind_stat.get("nib_ar"), require_positive=True):
                kind_stat["nib_ar"] = dict(phys_ar)
    elif (phys_angle is not None or phys_ar is not None) and token_priors:
        # Keep master-level fallback tokens available even if by_stroke_kind is absent.
        token_priors["master_physics"] = {
            "nib_angle_deg": dict(phys_angle) if phys_angle is not None else {},
            "nib_ar": dict(phys_ar) if phys_ar is not None else {},
            "constraint_weight": 0.6,
        }

    # Material bounds (median ± 2 * MAD, never locked)
    material_bounds: dict[str, Any] = {}
    if style_pack and isinstance(style_pack.get("material"), dict):
        mat_raw = style_pack["material"]
        for k, v in mat_raw.items():
            if isinstance(v, dict) and "median" in v and isinstance(v["median"], (int, float)) and not isinstance(v["median"], bool):
                med = float(v["median"])
                raw_mad = v.get("mad", 0.1)
                mad = max(0.05, float(raw_mad) if isinstance(raw_mad, (int, float)) and not isinstance(raw_mad, bool) else 0.1)
                material_bounds[k] = {
                    "median": med,
                    "min": round(max(0.0, med - 2.0 * mad), 4),
                    "max": round(med + 2.0 * mad, 4),
                }
        nested_med = mat_raw.get("median")
        nested_mad = mat_raw.get("mad") if isinstance(mat_raw.get("mad"), dict) else {}
        if isinstance(nested_med, dict):
            for k, v in nested_med.items():
                if k in material_bounds or isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                med = float(v)
                raw_mad = nested_mad.get(k, 0.1)
                mad = max(0.05, float(raw_mad) if isinstance(raw_mad, (int, float)) and not isinstance(raw_mad, bool) else 0.1)
                material_bounds[k] = {
                    "median": med,
                    "min": round(max(0.0, med - 2.0 * mad), 4),
                    "max": round(med + 2.0 * mad, 4),
                }

    # Explicit normalized multi-source prior blending (style_pack=0.45, morphology=0.25, physics=0.30).
    morph_hints = (morphology_prior.get("material_hints") or {}) if isinstance(morphology_prior, dict) else {}
    phys_hints = (physics_prior.get("material_hints") or {}) if isinstance(physics_prior, dict) else {}
    all_mat_keys = list(dict.fromkeys([*material_bounds.keys(), *morph_hints.keys(), *phys_hints.keys()]))
    for k in all_mat_keys:
        hi_cap = 2.5 if k == "size_scale" else 1.0
        entries: list[tuple[str, float, float, float, float]] = []
        if k in material_bounds:
            b = material_bounds[k]
            pm = float(b.get("median", 0.0))
            entries.append(("style_pack", 0.45, pm, float(b.get("min", pm)), float(b.get("max", pm))))
        if k in morph_hints:
            fv = float(morph_hints[k])
            span = max(0.05, abs(fv) * 0.25)
            entries.append(("morphology_prior", 0.25, fv, max(0.0, fv - span), min(hi_cap, fv + span)))
        if k in phys_hints:
            fv = float(phys_hints[k])
            span = max(0.05, abs(fv) * 0.20)
            entries.append(("physics_prior", 0.30, fv, max(0.0, fv - span), min(hi_cap, fv + span)))
        if not entries:
            continue
        w_sum = sum(w for _, w, _, _, _ in entries)
        blended_med = sum(w * med for _, w, med, _, _ in entries) / w_sum
        blended_min = sum(w * lo for _, w, _, lo, _ in entries) / w_sum
        blended_max = sum(w * hi for _, w, _, _, hi in entries) / w_sum
        merged: dict[str, Any] = {
            "median": round(blended_med, 4),
            "min": round(min(blended_med, blended_min), 4),
            "max": round(max(blended_med, blended_max), 4),
            "source": entries[0][0] if len(entries) == 1 else ("blended_physics_prior" if any(s == "physics_prior" for s, _, _, _, _ in entries) else "blended_" + "+".join(s for s, _, _, _, _ in entries)),
        }
        for src_name, _, med, _, _ in entries:
            if src_name == "style_pack" and len(entries) > 1:
                merged["plate_median"] = round(med, 4)
            elif src_name == "morphology_prior" and len(entries) > 1:
                merged["morphology_median"] = round(med, 4)
            elif src_name == "physics_prior" and len(entries) > 1:
                merged["physics_median"] = round(med, 4)
        material_bounds[k] = merged

    yanshi_style_pack = convert_mogu_style_pack_to_yanshi_ir(
        style_pack, master_id=master_id, script=script, physics_prior=physics_prior
    )
    payload: dict[str, Any] = {
        "schema_version": "style-fit-request/1.0",
        "text": char,
        "master": master_id,
        "script": yanshi_script_name(script),
        "style_pack": yanshi_style_pack,
        "variant": variant,
        "num_candidates": num_candidates,
        "allow_imitation": allow_imitation,
        "provenance_versions": {
            "skeleton_version": skeleton_version,
            "skeleton_sha256": canonical_sha256(skeleton_entry or {}),
            "style_pack_version": style_pack_version,
            "style_pack_sha256": canonical_sha256(style_pack or {}),
            "yanshi_version": cfg.yanshi.version,
        },
        "weights": weights,
        "skeleton_prior": skeleton_entry or {},
        "token_priors": token_priors,
        "material_bounds": material_bounds,
        "retrieval": retrieval,
    }
    if isinstance(physics_prior, dict):
        phys_summary = {
            "schema_version": physics_prior.get("schema_version"),
            "source": (physics_prior.get("sources") or {}).get("method"),
            "sample_count": (physics_prior.get("sources") or {}).get("sample_count"),
            "material_hints": physics_prior.get("material_hints") or {},
            "material": physics_prior.get("material") or {},
            "kinematics": physics_prior.get("kinematics") or {},
            "styles": physics_prior.get("styles") or {},
            "bristle_physics": physics_prior.get("bristle_physics") or {},
            "tip_micro": physics_prior.get("tip_micro") or {},
            "reservoir": physics_prior.get("reservoir") or {},
            "quality": physics_prior.get("quality") or {},
            "carrier_summary": physics_prior.get("carrier_summary") or {},
            "nib_angle_deg": ((physics_prior.get("material") or {}).get("nib_angle_deg") or {}),
            "nib_ar": ((physics_prior.get("material") or {}).get("nib_ar") or {}),
            "pressure": ((physics_prior.get("kinematics") or {}).get("pressure") or {}),
            "speed_em_s": ((physics_prior.get("kinematics") or {}).get("speed_em_s") or {}),
        }
        if isinstance(payload.get("retrieval"), dict):
            payload["retrieval"]["physics_prior"] = phys_summary
    if morphology_prior:
        payload["morphology_prior"] = morphology_prior
    if seed is not None:
        payload["seed"] = int(seed)
    if style_strength is not None:
        payload["style_strength"] = round(float(style_strength), 3)
    if generation_tier is not None:
        # Store inside provenance_versions because yanshi-fit rejects unknown top-level fields.
        payload.setdefault("provenance_versions", {})["generation_tier"] = str(generation_tier)
    payload["request_sha256"] = canonical_sha256(payload)
    return payload
