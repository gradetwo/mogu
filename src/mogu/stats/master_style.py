"""L2 Master StylePack builder with anti-pollution enforcement, outlier isolation, and shrinkage."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from mogu.config import MoguConfig
from mogu.ingest.provenance import ProvenanceGrade, is_allowed_in_style_pack, provenance_weight
from mogu.ir.canonical import atomic_write_json, canonical_script
from mogu.ir.validate import validate_style_pack
from mogu.stats.alignment import stroke_geometry_tokens
from mogu.stats.organs import (
    compute_arch_bowing_coeff,
    compute_posture_cage,
    extract_organ_bank,
    extract_role_conditioned_distributions,
)
from mogu.stats.robust import effective_sample_size, empirical_bayes_shrink, robust_summary, robust_z_scores
from mogu.stats.component_templates import (
    extract_component_templates,
    load_chassis_map,
    normalize_ir_for_components,
)
from mogu.stats.advanced import (
    ADVANCED_FEATURE_KEYS,
    aggregate_advanced_features,
    extract_glyph_advanced_features,
    flatten_advanced_features,
    observation_policy_for_ir,
)
from mogu.stats.hierarchical import (
    dirichlet_multinomial_posterior,
    gaussian_posterior_with_missing,
    shrink_covariance,
)
from mogu.store.repository import Repository


_ENTRY_VOCAB = {"lufeng", "cangfeng", "cantou", "zhufeng", "qiefeng", "xuanzhen", "chuilu"}
_EXIT_VOCAB = {"chufeng", "huifeng", "chuilu", "xuanzhen", "yanwei", "zhuan_round", "dunbi"}
_LEGACY_EXIT_ON_ENTRY = {"chufeng": "lufeng", "huifeng": "cangfeng", "yanwei": "lufeng", "zhuan_round": "cangfeng", "dunbi": "cangfeng"}
_LEGACY_ENTRY_ON_EXIT = {
    "lufeng": "chufeng", "cangfeng": "huifeng", "cantou": "huifeng", "zhufeng": "huifeng",
    "qiefeng": "chufeng", "tapered_light": "chufeng", "sharp_taper": "chufeng",
}
_SHARED_TERMINAL = {"chuilu", "xuanzhen"}


def _normalize_terminal_labels(entry: Any, exit_s: Any) -> tuple[str | None, str | None]:
    """Repair legacy cross-domain labels from old reversed strokes without touching custom labels."""
    en = str(entry).strip() if isinstance(entry, str) and entry.strip() else None
    ex = str(exit_s).strip() if isinstance(exit_s, str) and exit_s.strip() else None
    if en is not None and en.lower() not in _ENTRY_VOCAB and en.lower() not in _SHARED_TERMINAL:
        mapped = _LEGACY_EXIT_ON_ENTRY.get(en.lower())
        if mapped:
            en = mapped
    if ex is not None and ex.lower() not in _EXIT_VOCAB and ex.lower() not in _SHARED_TERMINAL:
        mapped = _LEGACY_ENTRY_ON_EXIT.get(ex.lower())
        if mapped:
            ex = mapped
    return en, ex


def _infer_entry_exit_styles(st: dict[str, Any], tok: dict[str, Any]) -> tuple[str | None, str | None, bool, bool]:
    """Return (entry_style, exit_style, entry_inferred, exit_inferred).

    Preserves explicit labels whenever provided. When corpus IR omits discrete
    tags, checks ``tips`` metadata and otherwise derives conservative
    geometry-backed categories from measured width ratios so StylePack stroke
    tokens are never silently empty.
    """
    tips = st.get("tips") if isinstance(st.get("tips"), dict) else {}
    def _tip_style(key: str) -> str | None:
        sub = tips.get(key)
        if isinstance(sub, dict):
            val = sub.get("style")
            if isinstance(val, str) and val.strip():
                return val.strip()
        val = tips.get(f"{key}_style")
        return val.strip() if isinstance(val, str) and val.strip() else None
    # Stage 1 emits tips={"entry": {"style": ...}, "exit": {"style": ...}};
    # reading only flat tips["entry_style"] silently dropped those labels.
    entry = st.get("entry_style") or _tip_style("entry")
    exit_s = st.get("exit_style") or _tip_style("exit")
    entry, exit_s = _normalize_terminal_labels(entry, exit_s)
    en_inf = False
    ex_inf = False
    widths = st.get("widths_em") or []
    has_profile = isinstance(widths, list) and len(widths) >= 2
    if not entry and has_profile:
        en_r = float(tok.get("entry_width_ratio", 1.0))
        if en_r >= 1.15:
            entry = "heavy_press"
        elif en_r <= 0.65:
            entry = "tapered_light"
        else:
            entry = "balanced"
        en_inf = True
    if not exit_s and has_profile:
        ex_r = float(tok.get("exit_width_ratio", 1.0))
        if ex_r >= 1.15:
            exit_s = "heavy_press"
        elif ex_r <= 0.65:
            exit_s = "sharp_taper"
        else:
            exit_s = "balanced"
        ex_inf = True
    return (str(entry) if entry else None, str(exit_s) if exit_s else None, en_inf, ex_inf)


def _glyph_global_metrics(ir: dict[str, Any]) -> dict[str, float]:
    xs, ys = [], []
    core = 0
    tot = 0
    for st in ir["strokes"]:
        for pt in st["centerline_em"]:
            x, y = float(pt[0]), float(pt[1])
            xs.append(x)
            ys.append(y)
            tot += 1
            if 250.0 <= x <= 750.0 and 250.0 <= y <= 750.0:
                core += 1
    if not xs:
        return {"aspect_ratio": 1.0, "zhonggong_ratio": 0.0, "cx": 500.0, "cy": 500.0}
    bw = max(1.0, max(xs) - min(xs))
    bh = max(1.0, max(ys) - min(ys))
    return {
        "aspect_ratio": bw / bh,
        "zhonggong_ratio": core / max(1, tot),
        "cx": float(np.mean(xs)),
        "cy": float(np.mean(ys)),
    }


def _load_category_layout_prior(skeleton_jsonl: Path, max_rows: int | None = None) -> dict[str, dict[str, float]]:
    """Aggregate script-level relative-proportion priors from L1 skeleton centerlines.

    Stores distribution shape (median/MAD/q10/q90) rather than a single mean so master-level
    estimates can be shrunk as a probabilistic prior, not a hard rule.
    """
    if not skeleton_jsonl.exists():
        return {}
    buckets: dict[str, list[float]] = defaultdict(list)
    weights: dict[str, list[float]] = defaultdict(list)
    try:
        with skeleton_jsonl.open("r", encoding="utf-8") as fh:
            for i, line in enumerate(fh):
                if max_rows is not None and i >= max_rows:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                pts = [
                    pt
                    for st in (row.get("strokes") or [])
                    for pt in (st.get("centerline_mean_em") or st.get("centerline_em") or [])
                    if isinstance(pt, (list, tuple)) and len(pt) >= 2
                ]
                if not pts:
                    continue
                xs = [float(pt[0]) for pt in pts]
                ys = [float(pt[1]) for pt in pts]
                bw = max(1.0, max(xs) - min(xs))
                bh = max(1.0, max(ys) - min(ys))
                core = sum(1 for x, y in zip(xs, ys) if 250.0 <= x <= 750.0 and 250.0 <= y <= 750.0)
                conf = float(row.get("confidence", 0.5) or 0.5)
                src = str(row.get("source", "observed"))
                w = max(0.05, conf * (0.35 if src == "assembled" else 1.0))
                vals = {
                    "aspect_ratio": bw / bh,
                    "zhonggong_ratio": core / max(1, len(pts)),
                    "cx": float(np.mean(xs)),
                    "cy": float(np.mean(ys)),
                }
                for k, v in vals.items():
                    buck = "optical_centroid" if k in ("cx", "cy") else k
                    buckets[f"{buck}.{k}" if buck == "optical_centroid" else k].append(v)
                    weights[f"{buck}.{k}" if buck == "optical_centroid" else k].append(w)
    except Exception:
        return {}
    return {k: robust_summary(buckets[k], weights[k]) for k in buckets if buckets[k]}


def _load_category_advanced_prior(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    mv = doc.get("multivariate") if isinstance(doc, dict) else None
    if not isinstance(mv, dict):
        return None
    keys = mv.get("feature_keys")
    mean = mv.get("mean")
    cov = mv.get("cov")
    if not (isinstance(keys, list) and isinstance(mean, list) and isinstance(cov, list)):
        return None
    if len(keys) != len(ADVANCED_FEATURE_KEYS) or len(mean) != len(ADVANCED_FEATURE_KEYS):
        return None
    try:
        mu = np.asarray([float(x) if x is not None else float("nan") for x in mean], dtype=np.float64)
        if not np.all(np.isfinite(mu)) or len(cov) != len(keys):
            return None
        C = np.asarray(cov, dtype=np.float64)
        if C.shape != (len(keys), len(keys)) or not np.all(np.isfinite(C)):
            return None
        return {
            "mean": mu, "cov": C, "keys": keys, "n": mv.get("n", 0),
            "source": "L1_category",
            "by_stroke_kind": doc.get("by_stroke_kind") if isinstance(doc.get("by_stroke_kind"), dict) else {},
        }
    except Exception:
        return None




def _shrink_advanced_by_kind(
    advanced_tokens: dict[str, Any],
    cat_by_kind: dict[str, Any] | None,
    *,
    prior_strength: float = 12.0,
) -> list[str]:
    """Empirical-Bayes shrink per-kind L2 Legendre medians toward the L1 category prior.

    Small masters (a few glyphs) otherwise replaced rich L1 category profiles with
    noisy per-kind medians (e.g. ``ti`` with n_eff=2).  Uses the per-coefficient
    ``n_eff`` recorded by ``aggregate_advanced_features``.
    """
    if not isinstance(cat_by_kind, dict) or not cat_by_kind:
        return []
    by_kind = advanced_tokens.get("by_stroke_kind") if isinstance(advanced_tokens, dict) else None
    if not isinstance(by_kind, dict):
        return []
    shrunk: list[str] = []
    for kind, kdoc in by_kind.items():
        if not isinstance(kdoc, dict):
            continue
        prior_k = cat_by_kind.get(kind) if isinstance(cat_by_kind.get(kind), dict) else None
        if prior_k is None:
            # tolerate alias spelling differences between L2 and L1 category tokens
            for alias, target in (("zhe_gou", "zhe"), ("heng_zhe_gou", "zhe"), ("shu_wan_gou", "zhe")):
                if kind == alias and isinstance(cat_by_kind.get(target), dict):
                    prior_k = cat_by_kind[target]
                    break
                if kind == target and isinstance(cat_by_kind.get(alias), dict):
                    prior_k = cat_by_kind[alias]
                    break
        if prior_k is None:
            continue
        for entry_key, coeffs in list(kdoc.items()):
            if not entry_key.endswith("_legendre") or not isinstance(coeffs, list):
                continue
            prior_coeffs = prior_k.get(entry_key)
            if not isinstance(prior_coeffs, list):
                continue
            for i in range(min(5, len(coeffs), len(prior_coeffs))):
                cur = coeffs[i] if isinstance(coeffs[i], dict) else None
                prior = prior_coeffs[i] if isinstance(prior_coeffs[i], dict) else None
                if not isinstance(cur, dict) or not isinstance(prior, dict):
                    continue
                obs = cur.get("median")
                pv = prior.get("median")
                if obs is None or pv is None:
                    continue
                try:
                    obs_f, pv_f = float(obs), float(pv)
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(obs_f) and math.isfinite(pv_f)):
                    continue
                # Guard tiny masters with an extreme raw median (n=2 curvature can be
                # -50 vs prior 0): clamp the observation deviation using the L1 MAD
                # with a physical floor before shrinking, so 14% weight cannot leak
                # an impossible profile into the style pack.
                floor = 3.0 if entry_key.startswith("curvature") else 0.40
                mad = prior.get("mad")
                if isinstance(mad, (int, float)) and math.isfinite(float(mad)):
                    cap = max(floor, min(2.0 * floor, 3.0 * 1.4826 * float(mad)))
                else:
                    cap = floor
                obs_f = max(pv_f - cap, min(pv_f + cap, obs_f))
                cur["raw_median"] = float(obs)
                neff_raw = cur.get("n_eff", cur.get("n", 0.0))
                try:
                    neff = max(0.0, float(neff_raw or 0.0))
                except (TypeError, ValueError):
                    neff = 0.0
                val, w = empirical_bayes_shrink(obs_f, pv_f, neff, prior_strength)
                cur["median"] = val
                cur["eb_weight"] = w
                cur["eb_prior_strength"] = prior_strength
                if kind not in shrunk:
                    shrunk.append(kind)
    return shrunk


def _master_adv_chunk(
    irs: list[dict[str, Any]],
) -> list[tuple[dict[str, Any], float, float]]:
    out: list[tuple[dict[str, Any], float, float]] = []
    for ir_k in irs:
        adv_d = extract_glyph_advanced_features(ir_k)
        pol = observation_policy_for_ir(ir_k)
        out.append((adv_d, float(pol.get("geometry_scale", 1.0)), float(pol.get("width_scale", 1.0))))
    return out


def build_master_style_pack(
    cfg: MoguConfig,
    repo: Repository,
    master_id: str,
    *,
    display_name: str | None = None,
    include_tracing_copy: bool = True,
    version: str = "2.0.0",
    _cache: dict[str, Any] | None = None,
    workers: int | None = None,
    skip_fresh: bool = False,
) -> dict[str, Any]:
    """Build schema-validated L2 style_pack.json + outliers.jsonl + exemplars.jsonl for a master."""
    out_dir = cfg.paths.layer2_dir / master_id
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = repo.query_glyphs(master_id=master_id, accepted=True)
    filtered_rows: list[tuple[dict[str, Any], float]] = []
    for r in rows:
        grade = r["provenance_grade"]
        if not is_allowed_in_style_pack(grade, include_tracing_copy=include_tracing_copy):
            continue
        w = provenance_weight(grade, cfg.provenance_weights)
        if w <= 0.0:
            continue
        # Down-weight lower-confidence / lower-resolution glyphs even when accepted:
        # effective_confidence already combines curvature fit, stroke fit and
        # resolution detail, so style tokens and organ templates should trust the
        # cleanest observations more than borderline ones.
        try:
            conf = float(r.get("confidence"))
        except (TypeError, ValueError):
            conf = 0.75
        conf = max(0.0, min(1.0, conf if conf == conf else 0.75))
        w *= 0.50 + 0.50 * conf
        filtered_rows.append((r, w))
    lake_dir_cand = cfg.paths.db_path.parent / "lake"

    # Input fingerprint over eligible glyph identities + IR hashes + L1 priors
    # consumed below.  ``skip_fresh`` reuses an existing validated style_pack
    # when nothing that feeds the build changed.
    fp = hashlib.sha256()
    fp.update(json.dumps({
        "master_id": master_id,
        "version": version,
        "include_tracing_copy": bool(include_tracing_copy),
        "scripts": sorted({canonical_script(r["script"]) for r, _ in filtered_rows}),
        "cfg_gates": {
            "outlier_robust_z": float(cfg.gates.outlier_robust_z),
            "shrinkage_prior_strength": float(cfg.gates.shrinkage_prior_strength),
        },
        "provenance_weights": {str(k): float(v) for k, v in sorted(dict(cfg.provenance_weights).items())},
    }, sort_keys=True, ensure_ascii=False).encode("utf-8"))
    for r, w in sorted(filtered_rows, key=lambda x: str(x[0]["glyph_id"])):
        fp.update(
            f"{r['glyph_id']}\x1f{r.get('ir_sha256') or ''}\x1f{r.get('provenance_grade') or ''}\x1f{float(w):.6f}\n".encode("utf-8")
        )
    _l1_deps = [Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl"]
    for _sc in ("kai", "running", "cursive", "clerical", "seal"):
        for _fn in ("meta.json", "stroke_stats.json", "component_stats.json", "skeleton.jsonl", "advanced_stats.json"):
            _l1_deps.append(cfg.paths.layer1_dir / _sc / _fn)
        _l1_deps.append(cfg.paths.layer1_dir / "corpus_stage3" / _sc / "master_skeleton.json")
    for dep in _l1_deps:
        try:
            st = dep.stat()
            fp.update(f"\ndep:{dep}:{st.st_mtime_ns}:{st.st_size}".encode("utf-8"))
        except OSError:
            pass
    input_fingerprint = fp.hexdigest()
    pack_p = out_dir / "style_pack.json"
    if skip_fresh and pack_p.exists() and (out_dir / "outliers.jsonl").exists() and (out_dir / "exemplars.jsonl").exists():
        try:
            old_pack = json.loads(pack_p.read_text(encoding="utf-8"))
            if old_pack.get("input_fingerprint") == input_fingerprint:
                validate_style_pack(old_pack)
                old_pack["skipped_fresh"] = True
                return old_pack
        except Exception:
            pass
    loaded_irs = repo.load_irs_bulk(
        [r for r, _ in filtered_rows],
        workers=4,
        lake_dir=lake_dir_cand if lake_dir_cand.exists() else None,
    )
    eligible: list[tuple[dict[str, Any], dict[str, Any], float]] = [
        (r, ir_doc, w) for (r, w), ir_doc in zip(filtered_rows, loaded_irs)
    ]

    if not eligible:
        raise ValueError(f"No accepted authentic/tracing_copy glyphs found for master '{master_id}'")

    # Outlier detection on global aspect ratio & zhonggong (robust z > threshold)
    g_metrics = [_glyph_global_metrics(ir) for _, ir, _ in eligible]
    wts_all = [w for _, _, w in eligible]
    z_asp = robust_z_scores([m["aspect_ratio"] for m in g_metrics], wts_all)
    z_zg = robust_z_scores([m["zhonggong_ratio"] for m in g_metrics], wts_all)

    kept: list[tuple[dict[str, Any], dict[str, Any], float, dict[str, float]]] = []
    outliers: list[dict[str, Any]] = []
    z_thr = cfg.gates.outlier_robust_z
    for (r, ir, w), gm, za, zz in zip(eligible, g_metrics, z_asp, z_zg):
        z_max = max(za, zz)
        if len(eligible) >= 5 and z_max > z_thr:
            outliers.append({
                "glyph_id": ir["glyph_id"],
                "reason": "aspect_ratio_outlier" if za >= zz else "zhonggong_outlier",
                "z": round(float(z_max), 3),
            })
        else:
            kept.append((r, ir, w, gm))
    if not kept:
        kept = [(r, ir, w, gm) for (r, ir, w), gm in zip(eligible, g_metrics)]
        outliers = []

    # Normalize IRs with L0 chassis: repair degenerate fallback stroke kinds and map every
    # stroke to its real component radical + numeric slot before token/model aggregation.
    # Optional process-local cache avoids re-parsing 10k chassis / 5k skeleton JSON rows for
    # every one of the 606 master assets in batch builds.
    cache = _cache if _cache is not None else {}

    def _file_key(path: Path) -> tuple[str, int, int] | None:
        try:
            st = path.stat()
            return (str(path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return None

    def _cached_json(path: Path, loader, default):
        key = _file_key(path)
        if key is not None and key in cache:
            return cache[key]
        vals = loader() if path.exists() else default
        if key is not None:
            cache[key] = vals
        return vals

    def _chassis_loader() -> dict[str, Any]:
        return load_chassis_map(cfg)

    chassis_map = _cached_json(
        Path(cfg.paths.layer0_dir) / "chassis_10k.jsonl", _chassis_loader, {}
    )
    kept = [
        (
            r,
            normalize_ir_for_components(ir, chassis_map.get(str(ir.get("char") or ""))),
            w,
            gm,
        )
        for r, ir, w, gm in kept
    ]

    scripts = sorted({canonical_script(r["script"]) for r, _, _, _ in kept})
    primary_script = scripts[0]

    # Load optional L1 category stroke_stats for empirical-Bayes shrinkage on small samples
    cat_stats_p = cfg.paths.layer1_dir / primary_script / "stroke_stats.json"
    cat_stroke_stats: dict[str, Any] = _cached_json(
        cat_stats_p,
        lambda: json.loads(cat_stats_p.read_text(encoding="utf-8")),
        {},
    )
    cat_comp_p = cfg.paths.layer1_dir / primary_script / "component_stats.json"

    def _load_component_stats() -> dict[str, Any]:
        try:
            return json.loads(cat_comp_p.read_text(encoding="utf-8"))
        except Exception:
            return {}

    cat_component_stats: dict[str, Any] = _cached_json(cat_comp_p, _load_component_stats, {})
    skel_p = cfg.paths.layer1_dir / primary_script / "skeleton.jsonl"
    adv_p = cfg.paths.layer1_dir / primary_script / "advanced_stats.json"
    cat_layout_prior = _cached_json(skel_p, lambda: _load_category_layout_prior(skel_p), {})
    cat_advanced_prior = _cached_json(
        adv_p, lambda: _load_category_advanced_prior(adv_p), None
    )
    # Partial-source visual-grade evidence (Stage 3 ``partial_evidence``) is
    # style-only evidence: it never contributes topology/morphology/exemplars,
    # but its measured width/ink/dryness/entry/exit/face distributions should
    # still reach L2 style packs and downstream request material priors.
    cat_payload_p = cfg.paths.layer1_dir / "corpus_stage3" / primary_script / "master_skeleton.json"
    cat_payload = _cached_json(
        cat_payload_p,
        lambda: json.loads(cat_payload_p.read_text(encoding="utf-8")),
        {},
    )
    raw_partial_ev = cat_payload.get("partial_evidence") if isinstance(cat_payload, dict) else None
    partial_evidence = (
        raw_partial_ev
        if isinstance(raw_partial_ev, dict)
        and raw_partial_ev.get("consumption_mode") == "style_evidence_only_excluded_from_topology"
        else None
    )
    kept_adv_docs: list[dict[str, Any]] = []
    kept_adv_weights: list[float] = [w_k for _r, _ir_k, w_k, _gm_k in kept]
    kept_adv_scales: list[tuple[float, float]] = []
    n_adv_workers = max(1, min(8, os.cpu_count() or 1)) if workers is None else max(1, int(workers))
    min_adv_par = 64 if workers is None else 2
    adv_done = False
    if n_adv_workers > 1 and len(kept) >= min_adv_par:
        n_adv_workers = min(n_adv_workers, len(kept))
        kept_irs_only = [ir_k for _r, ir_k, _w_k, _gm_k in kept]
        chunk_sz = max(1, min(128, (len(kept_irs_only) + n_adv_workers * 4 - 1) // (n_adv_workers * 4)))
        chunks = [kept_irs_only[i:i + chunk_sz] for i in range(0, len(kept_irs_only), chunk_sz)]
        try:
            with ProcessPoolExecutor(max_workers=n_adv_workers) as pool:
                for res_chunk in pool.map(_master_adv_chunk, chunks):
                    for adv_d, g_sc, w_sc in res_chunk:
                        kept_adv_docs.append(adv_d)
                        kept_adv_scales.append((g_sc, w_sc))
            adv_done = True
        except Exception:
            kept_adv_docs.clear()
            kept_adv_scales.clear()
            adv_done = False
    if not adv_done:
        for _r, ir_k, _w_k, _gm_k in kept:
            kept_adv_docs.append(extract_glyph_advanced_features(ir_k))
            pol = observation_policy_for_ir(ir_k)
            kept_adv_scales.append((float(pol.get("geometry_scale", 1.0)), float(pol.get("width_scale", 1.0))))

    # Material distribution
    brush_weights: dict[str, float] = defaultdict(float)
    mat_vals: dict[str, list[float]] = defaultdict(list)
    mat_wts: dict[str, list[float]] = defaultdict(list)
    for _, ir, w, _ in kept:
        mat = ir.get("material", {})
        if mat.get("brush_name"):
            brush_weights[str(mat["brush_name"])] += w
        for k in ("water_load", "dry_edge_crispness", "tip_ink", "size_scale", "fitted_nib_angle_deg", "fitted_nib_ar"):
            if k in mat and mat[k] is not None:
                mat_vals[k].append(float(mat[k]))
                mat_wts[k].append(w)

    tot_bw = sum(brush_weights.values()) or 1.0
    mat_dist = {"brush_name": {k: round(v / tot_bw, 4) for k, v in sorted(brush_weights.items())}}
    _mat_sum = {k: robust_summary(v, mat_wts[k]) for k, v in mat_vals.items()}
    mat_med = {k: s["median"] for k, s in _mat_sum.items()}
    mat_mad = {k: s["mad"] for k, s in _mat_sum.items()}
    n_eff_global = effective_sample_size([w for _, _, w, _ in kept])

    # Stroke tokens by kind + component-slot tokens
    by_kind_raw: dict[str, list[tuple[dict[str, Any], dict[str, float], float]]] = defaultdict(list)
    by_comp_raw: dict[str, list[dict[str, float]]] = defaultdict(list)

    for _, ir, w, _ in kept:
        comp_pts: dict[str, list[list[float]]] = defaultdict(list)
        comp_stroke_counts: dict[str, int] = defaultdict(int)
        for st in ir["strokes"]:
            by_kind_raw[st["kind"]].append((st, stroke_geometry_tokens(st), w))
            cid = st.get("component_id")
            if cid:
                cslot = str(st.get("component_slot", "single"))
                ckey = f"{cid}@{cslot}"
                comp_pts[ckey].extend(st.get("centerline_em") or [])
                comp_stroke_counts[ckey] += 1
        for ckey, pts in comp_pts.items():
            if not pts:
                continue
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            bw = max(1.0, max(xs) - min(xs))
            bh = max(1.0, max(ys) - min(ys))
            by_comp_raw[ckey].append(
                {
                    "width_ratio": bw / 1000.0,
                    "height_ratio": bh / 1000.0,
                    "aspect_ratio": bw / bh,
                    "stroke_count": float(comp_stroke_counts[ckey]),
                    "weight": w,
                }
            )

    by_stroke_kind: dict[str, Any] = {}
    raw_entry_counts_by_kind: dict[str, dict[str, float]] = {}
    raw_exit_counts_by_kind: dict[str, dict[str, float]] = {}
    shrinkage_report: dict[str, Any] = {}
    for kind, items in sorted(by_kind_raw.items()):
        wts = [w for _, _, w in items]
        n_eff_k = effective_sample_size(wts)
        entry_counts: dict[str, float] = defaultdict(float)
        exit_counts: dict[str, float] = defaultdict(float)
        corner_counts: dict[str, float] = defaultdict(float)
        edge_counts: dict[str, float] = defaultdict(float)
        entry_sources: set[str] = set()
        exit_sources: set[str] = set()
        nib_angles: list[float] = []
        nib_angle_wts: list[float] = []
        nib_ars: list[float] = []
        nib_ar_wts: list[float] = []
        nib_a_id: list[float] = []
        nib_ar_id: list[float] = []
        tilt_id: list[float] = []
        dry_vals: list[float] = []
        dry_wts: list[float] = []
        silk_vals: list[float] = []
        silk_wts: list[float] = []
        face_counts: dict[str, float] = defaultdict(float)
        face_abs_vals: list[float] = []
        face_abs_wts: list[float] = []

        for st, tok, w in items:
            en_lbl, ex_lbl, en_inf, ex_inf = _infer_entry_exit_styles(st, tok)
            if en_lbl:
                entry_counts[en_lbl] += w
                entry_sources.add("inferred" if en_inf else "explicit")
            if ex_lbl:
                exit_counts[ex_lbl] += w
                exit_sources.add("inferred" if ex_inf else "explicit")
            corner_lbl = str(st.get("corner_style") or "").strip().lower()
            if corner_lbl:
                corner_counts[corner_lbl] += w
            edge_lbl = str(st.get("edge_mode") or "").strip().lower()
            if edge_lbl:
                edge_counts[edge_lbl] += w
            # Per-kind ink dryness / flying-silk / side-brush priors measured from
            # real bridged GlyphIR strokes (profiles or scalar aggregates).
            dprof = st.get("dryness_profile")
            if isinstance(dprof, list) and dprof:
                dvals = []
                for x in dprof:
                    try:
                        fx = float(x)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fx):
                        dvals.append(max(0.0, min(1.0, fx)))
                if dvals:
                    dry_vals.append(sum(dvals) / len(dvals))
                    dry_wts.append(w)
            elif isinstance(st.get("dryness_mean"), (int, float)) and not isinstance(st.get("dryness_mean"), bool):
                fx = float(st["dryness_mean"])
                if math.isfinite(fx):
                    dry_vals.append(max(0.0, min(1.0, fx)))
                    dry_wts.append(w)
            if isinstance(st.get("flying_silk_strength"), (int, float)) and not isinstance(st.get("flying_silk_strength"), bool):
                fx = float(st["flying_silk_strength"])
                if math.isfinite(fx):
                    silk_vals.append(max(0.0, min(1.0, fx)))
                    silk_wts.append(w)
            fprof = st.get("brush_face_profile")
            real_face_asym = st.get("face_asymmetry")
            if isinstance(real_face_asym, (int, float)) and not isinstance(real_face_asym, bool) and math.isfinite(float(real_face_asym)):
                fa = abs(float(real_face_asym))
            elif isinstance(fprof, list) and fprof:
                fvals = []
                for x in fprof:
                    try:
                        fx = float(x)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(fx):
                        fvals.append(abs(max(-1.0, min(1.0, fx))))
                if fvals:
                    fa = sum(fvals) / len(fvals)
                else:
                    fa = 0.0
            elif isinstance(st.get("face_abs_asymmetry"), (int, float)) and not isinstance(st.get("face_abs_asymmetry"), bool):
                fa = abs(float(st["face_abs_asymmetry"]))
            else:
                fa = 0.0
            face_abs_vals.append(max(0.0, min(1.0, fa if math.isfinite(fa) else 0.0)))
            face_abs_wts.append(w)
            # Only consume real Stage 1 ink-based face_state (preserved by Bridge).
            # Do not infer 侧锋 from width-profile noise when the field is absent.
            fstate = str(st.get("face_state") or "").strip().lower()
            if fstate in ("zhongfeng", "cefeng"):
                face_counts[fstate] += w
            ident = st.get("identified") or {}
            if "nib_angle_deg" in st and st["nib_angle_deg"] is not None:
                nib_angles.append(float(st["nib_angle_deg"]))
                nib_angle_wts.append(w)
                nib_a_id.append(1.0 if ident.get("nib_angle_deg", True) else 0.0)
            if "nib_ar" in st and st["nib_ar"] is not None:
                nib_ars.append(float(st["nib_ar"]))
                nib_ar_wts.append(w)
                nib_ar_id.append(1.0 if ident.get("nib_ar", True) else 0.0)
            if "tilt_roll" in st or "tilt_angle_deg" in st or "roll_deg" in st:
                tilt_id.append(1.0 if ident.get("tilt_roll", True) else 0.0)

        tot_en = sum(entry_counts.values()) or 1.0
        tot_ex = sum(exit_counts.values()) or 1.0
        tot_corner = sum(corner_counts.values()) or 1.0
        tot_edge = sum(edge_counts.values()) or 1.0
        chord_sum = robust_summary([t["chord_angle_deg"] for _, t, _ in items], wts)
        arc_sum = robust_summary([t["arc_chord_ratio"] for _, t, _ in items], wts)
        tt_sum = robust_summary([t["thick_thin_ratio"] for _, t, _ in items], wts)
        en_w = robust_summary([t["entry_width_ratio"] for _, t, _ in items], wts)
        ex_w = robust_summary([t["exit_width_ratio"] for _, t, _ in items], wts)
        width_sum = robust_summary([t["width_mean_em"] for _, t, _ in items], wts)

        # Empirical-Bayes shrinkage to L1 across all major stroke tokens when n_eff < 30
        if n_eff_k < 30.0 and kind in cat_stroke_stats:
            cat_k = cat_stroke_stats[kind]
            shrunk_fields: list[str] = []
            sw_val = 1.0
            for field_name, target_sum in (
                ("chord_angle_deg", chord_sum),
                ("arc_chord_ratio", arc_sum),
                ("thick_thin_ratio", tt_sum),
                ("width_mean_em", width_sum),
                ("entry_width_ratio", en_w),
                ("exit_width_ratio", ex_w),
            ):
                if field_name in cat_k and "median" in cat_k[field_name]:
                    prior_val = float(cat_k[field_name]["median"])
                    # Adaptive prior strength from L1 one-way random-effects ICC (tau*=(1-ICC)/ICC)
                    # when available; falls back to configured scalar strength otherwise.
                    tau_adaptive = float(cat_k[field_name].get("tau_star", cfg.gates.shrinkage_prior_strength) or cfg.gates.shrinkage_prior_strength)
                    tau_adaptive = max(2.0, min(100.0, tau_adaptive))
                    shrunk_v, sw_val = empirical_bayes_shrink(
                        target_sum["median"], prior_val, n_eff_k, tau_adaptive
                    )
                    target_sum["median"] = shrunk_v
                    target_sum["adaptive_tau"] = round(tau_adaptive, 4)
                    shrunk_fields.append(field_name)
            shrinkage_report[kind] = {
                "n_eff": round(n_eff_k, 3),
                "master_weight": sw_val,
                "prior_script": primary_script,
                "shrunk_fields": shrunk_fields,
                "adaptive_tau_used": True,
            }

        nib_a_rate = round(float(np.mean(nib_a_id)), 3) if nib_a_id else 0.0
        nib_ar_rate = round(float(np.mean(nib_ar_id)), 3) if nib_ar_id else 0.0
        tilt_rate = round(float(np.mean(tilt_id)), 3) if tilt_id else 0.0

        raw_entry_counts_by_kind[kind] = dict(entry_counts)
        raw_exit_counts_by_kind[kind] = dict(exit_counts)
        by_stroke_kind[kind] = {
            "n": len(items),
            "n_eff": round(n_eff_k, 3),
            "entry_style": {k: round(v / tot_en, 4) for k, v in sorted(entry_counts.items())},
            "entry_style_source": ("mixed" if len(entry_sources) > 1 else (next(iter(entry_sources)) if entry_sources else "none")),
            "exit_style": {k: round(v / tot_ex, 4) for k, v in sorted(exit_counts.items())},
            "exit_style_source": ("mixed" if len(exit_sources) > 1 else (next(iter(exit_sources)) if exit_sources else "none")),
            "corner_style": {k: round(v / tot_corner, 4) for k, v in sorted(corner_counts.items())},
            "edge_mode": {k: round(v / tot_edge, 4) for k, v in sorted(edge_counts.items())},
            "chord_angle_deg": chord_sum,
            "arc_chord_ratio": arc_sum,
            "thick_thin_ratio": tt_sum,
            "entry_width_ratio": en_w,
            "exit_width_ratio": ex_w,
            "width_mean_em": width_sum,
            "nib_angle_deg": {
                **robust_summary(nib_angles, nib_angle_wts),
                "identified_rate": nib_a_rate,
            },
            "nib_ar": {
                **robust_summary(nib_ars, nib_ar_wts),
                "identified_rate": nib_ar_rate,
            },
            "tilt_roll": {
                "identified_rate": tilt_rate,
                "weight_in_style_fit": round(min(1.0, tilt_rate * 0.5), 3),
            },
            "dryness_mean": {
                **(robust_summary(dry_vals, dry_wts) if dry_vals else {}),
                "identified_rate": round(len(dry_vals) / max(1, len(items)), 3),
            },
            "flying_silk_strength": {
                **(robust_summary(silk_vals, silk_wts) if silk_vals else {}),
                "identified_rate": round(len(silk_vals) / max(1, len(items)), 3),
            },
            "face_asymmetry_abs": robust_summary(face_abs_vals, face_abs_wts) if face_abs_vals else {},
            "face_state": {
                k: round(v / max(1e-9, sum(face_counts.values())), 4)
                for k, v in sorted(face_counts.items())
            },
        }

    # Hierarchical Dirichlet-Multinomial posterior for discrete entry/exit/corner styles.
    # Keeps the empirical probabilities for backward compatibility and adds posterior mean/variance.
    for kind in list(by_stroke_kind.keys()):
        raw_entry = raw_entry_counts_by_kind.get(kind) or {}
        raw_exit = raw_exit_counts_by_kind.get(kind) or {}
        cat_kind = cat_stroke_stats.get(kind) if isinstance(cat_stroke_stats.get(kind), dict) else {}
        prior_entry = cat_kind.get("entry_style") if isinstance(cat_kind.get("entry_style"), dict) else None
        prior_exit = cat_kind.get("exit_style") if isinstance(cat_kind.get("exit_style"), dict) else None
        alpha_entry = max(2.0, min(30.0, float(cat_kind.get("n", 4) or 4)))
        by_stroke_kind[kind]["entry_style_posterior"] = dirichlet_multinomial_posterior(raw_entry, prior_entry, alpha=alpha_entry)
        by_stroke_kind[kind]["exit_style_posterior"] = dirichlet_multinomial_posterior(raw_exit, prior_exit, alpha=alpha_entry)

    by_component_slot: dict[str, Any] = {}
    for ckey, citems in sorted(by_comp_raw.items()):
        cwts = [x["weight"] for x in citems]
        n_eff_c = effective_sample_size(cwts)
        c_summary = {
            "n": len(citems),
            "n_eff": round(n_eff_c, 3),
            "width_ratio": robust_summary([x["width_ratio"] for x in citems], cwts),
            "height_ratio": robust_summary([x["height_ratio"] for x in citems], cwts),
            "aspect_ratio": robust_summary([x["aspect_ratio"] for x in citems], cwts),
            "stroke_count": robust_summary([x["stroke_count"] for x in citems], cwts),
        }
        # 部件相对比例是跨时期更稳定的高层先验：小样本名家估计向 L1 脚本先验收缩。
        if n_eff_c < 30.0 and ckey in cat_component_stats:
            comp = cat_component_stats.get(ckey) or {}
            bbox = comp.get("median_bbox_em")
            if isinstance(bbox, (list, tuple)) and len(bbox) == 4:
                bw = max(1.0, float(bbox[2]) - float(bbox[0]))
                bh = max(1.0, float(bbox[3]) - float(bbox[1]))
                priors = {
                    "width_ratio": bw / 1000.0,
                    "height_ratio": bh / 1000.0,
                    "aspect_ratio": bw / bh,
                }
                shrunk_c: list[str] = []
                sw_c = 1.0
                for field_name, prior_val in priors.items():
                    shrunk_v, sw_c = empirical_bayes_shrink(
                        c_summary[field_name]["median"],
                        prior_val,
                        n_eff_c,
                        cfg.gates.shrinkage_prior_strength,
                    )
                    c_summary[field_name]["median"] = shrunk_v
                    shrunk_c.append(field_name)
                shrinkage_report[f"component:{ckey}"] = {
                    "n_eff": round(n_eff_c, 3),
                    "master_weight": sw_c,
                    "prior_script": primary_script,
                    "shrunk_fields": shrunk_c,
                }
        by_component_slot[ckey] = c_summary

    # Global layout tokens (relative proportions + optical centroid, not absolute size/ink)
    wts_k = [w for _, _, w, _ in kept]
    cx_sum = robust_summary([gm["cx"] for _, _, _, gm in kept], wts_k)
    cy_sum = robust_summary([gm["cy"] for _, _, _, gm in kept], wts_k)
    global_tokens = {
        "aspect_ratio": robust_summary([gm["aspect_ratio"] for _, _, _, gm in kept], wts_k),
        "zhonggong_ratio": robust_summary([gm["zhonggong_ratio"] for _, _, _, gm in kept], wts_k),
        "optical_centroid": {
            "median": [cx_sum["median"], cy_sum["median"]],
            "mad": [cx_sum["mad"], cy_sum["mad"]],
        },
    }
    if cat_layout_prior and n_eff_global < 30.0:
        shrunk_g: list[str] = []
        sw_g = 1.0
        for field_name in ("aspect_ratio", "zhonggong_ratio"):
            prior = cat_layout_prior.get(field_name)
            if prior and "median" in prior:
                shrunk_v, sw_g = empirical_bayes_shrink(
                    global_tokens[field_name]["median"],
                    float(prior["median"]),
                    n_eff_global,
                    cfg.gates.shrinkage_prior_strength,
                )
                global_tokens[field_name]["median"] = shrunk_v
                shrunk_g.append(field_name)
        centroid_shrunk = False
        for axis, key in enumerate(("cx", "cy")):
            prior = cat_layout_prior.get(f"optical_centroid.{key}")
            if prior and "median" in prior:
                shrunk_v, sw_g = empirical_bayes_shrink(
                    global_tokens["optical_centroid"]["median"][axis],
                    float(prior["median"]),
                    n_eff_global,
                    cfg.gates.shrinkage_prior_strength,
                )
                global_tokens["optical_centroid"]["median"][axis] = shrunk_v
                centroid_shrunk = True
        if centroid_shrunk:
            shrunk_g.append("optical_centroid")
        if shrunk_g:
            global_tokens["optical_centroid"]["median"] = [
                round(float(x), 4) for x in global_tokens["optical_centroid"]["median"]
            ]
            shrinkage_report["global_layout"] = {
                "n_eff": round(n_eff_global, 3),
                "master_weight": sw_g,
                "prior_script": primary_script,
                "shrunk_fields": shrunk_g,
            }

    # ---- Eight-dimensional explicit features + multivariate Gaussian style posterior ----
    advanced_tokens = aggregate_advanced_features(
        kept_adv_docs, kept_adv_weights, observation_scales=kept_adv_scales
    )
    if cat_advanced_prior is not None:
        shrunk_kinds = _shrink_advanced_by_kind(
            advanced_tokens,
            cat_advanced_prior.get("by_stroke_kind"),
            prior_strength=12.0,
        )
        if shrunk_kinds:
            advanced_tokens["by_stroke_kind_shrunk"] = shrunk_kinds
    if kept_adv_docs:
        feature_mat = np.stack([flatten_advanced_features(d) for d in kept_adv_docs], axis=0)
        empirical_cov = shrink_covariance(feature_mat, kept_adv_weights)
        if cat_advanced_prior is not None:
            # Hierarchical posterior: L1 category Gaussian prior + per-glyph partial observations.
            prior_cov = cat_advanced_prior["cov"]
            # Observation noise is at least 10% of prior variance (provenance-weighted likelihood).
            noise_var = np.maximum(1e-3, 0.10 * np.maximum(1e-8, np.diag(prior_cov)))
            post = gaussian_posterior_with_missing(
                feature_mat,
                prior_mean=cat_advanced_prior["mean"],
                prior_cov=prior_cov,
                noise_var=noise_var,
            )
            mv_mean = post["mean"]
            mv_cov = post["cov"]
            mv_source = "L1_prior_gaussian_posterior_with_missing"
            mv_extra = {"posterior_sd": [round(float(x), 6) for x in post["sd"]],
                        "observed_dims": post["observed_dims"], "missing_dims": post["missing_dims"]}
        else:
            mv_mean = empirical_cov["mean"]
            mv_cov = empirical_cov["cov"]
            mv_source = "style_pack_empirical_shrunk_covariance"
            mv_extra = {"shrinkage_alpha": empirical_cov["shrinkage_alpha"]}
        advanced_tokens["multivariate"] = {
            "feature_keys": list(ADVANCED_FEATURE_KEYS),
            "mean": [round(float(x), 6) if math.isfinite(float(x)) else None for x in mv_mean],
            "cov": [[round(float(v), 8) for v in row] for row in mv_cov],
            "n": empirical_cov["n"],
            "p": empirical_cov["p"],
            "n_eff": empirical_cov["n_eff"],
            "source": mv_source,
            **mv_extra,
        }

    grade_counts = Counter(r["provenance_grade"] for r, _, _, _ in kept)
    work_ids = {r["work_id"] for r, _, _, _ in kept}
    yanshi_vers = sorted({str((ir.get("provenance") or {}).get("yanshi_version") or (ir.get("source") or {}).get("yanshi_version") or "unknown") for _, ir, _, _ in kept})
    soft_ious = [float(ir.get("metrics", {}).get("soft_iou", 0.0)) for _, ir, _, _ in kept if "soft_iou" in ir.get("metrics", {})]
    confs = [float(r["confidence"]) for r, _, _, _ in kept]
    agent_scores = []
    for _, ir, _, _ in kept:
        ar = (ir.get("quality") or {}).get("agent_review")
        if isinstance(ar, dict):
            sc = (ar.get("scores") or {}).get("overall")
            if sc is None:
                sc = ar.get("overall_score")
            if isinstance(sc, (int, float)):
                agent_scores.append(float(sc))

    # Harvest per-glyph component stroke templates from normalized IRs.
    # NEVER concatenate strokes from different glyphs into one fake prototype (the previous
    # implementation pooled every slot_255 stroke into a 46-stroke blob that could never match).
    # Each prototype represents one real observed component geometry of one glyph, keyed by its
    # actual L0 radical and numeric slot, with aspect-preserving canonical coordinates.
    radical_prototypes: list[dict[str, Any]] = []
    for row_k, ir_k, w_k, _gm_k in kept:
        char_k = str(ir_k.get("char") or "")
        cr = chassis_map.get(char_k)
        conf_k = float((row_k or {}).get("confidence", 0.8))
        tpls = extract_component_templates(ir_k, cr, weight=w_k, confidence=conf_k)
        for tpl in tpls:
            bx = tpl.get("bbox_em") or [0.0, 0.0, 1.0, 1.0]
            bw_k = max(1.0, float(bx[2]) - float(bx[0]))
            bh_k = max(1.0, float(bx[3]) - float(bx[1]))
            span_k = max(bw_k, bh_k)
            wr_k, hr_k = bw_k / span_k, bh_k / span_k
            canonical_cls: list[list[list[float]]] = []
            for cl in tpl.get("centerlines_norm") or []:
                c_cl = [
                    [round(float(p[0]) * wr_k * 1000.0, 3), round(float(p[1]) * hr_k * 1000.0, 3)]
                    for p in cl
                ]
                if len(c_cl) >= 2:
                    canonical_cls.append(c_cl)
            if not canonical_cls:
                continue
            raw_slot = tpl["component_slot"]
            try:
                proto_slot: Any = int(raw_slot)
            except (TypeError, ValueError):
                proto_slot = str(raw_slot)
            radical_prototypes.append({
                "radical_key": str(tpl["radical"]),
                "component_id": str(tpl["radical"]),
                "component_slot": proto_slot,
                "component_slot_name": str(tpl.get("component_slot_name", "")),
                "structure_op": str(tpl.get("structure_op", "single")),
                "source_char": char_k,
                "sample_count": 1,
                "n_eff": round(float(w_k), 3),
                "mean_iou": round(conf_k, 4),
                "stroke_kinds": list(tpl.get("stroke_kinds") or []),
                "canonical_centerlines_em": canonical_cls,
                "canonical_widths_em": list(tpl.get("widths_em") or []),
                "aspect_ratio": round(bw_k / bh_k, 4),
                "width_ratio": round(bw_k / 1000.0, 4),
                "height_ratio": round(bh_k / 1000.0, 4),
            })
    # Keep payload bounded: rank by support, effective weight, and IoU quality before capping.
    radical_prototypes.sort(
        key=lambda p: (
            -int(p.get("sample_count", 0)),
            -float(p.get("n_eff", 0.0)),
            -float(p.get("mean_iou", 0.0)),
            str(p.get("radical_key", "")),
            str(p.get("source_char", "")),
        )
    )
    radical_prototypes = radical_prototypes[:128]

    kept_irs = [ir_k for _, ir_k, _, _ in kept]
    kept_wts = [w_k for _, _, w_k, _ in kept]
    sample_glyphs = len(kept)
    sample_n_eff = round(float(n_eff_global), 3)
    if sample_glyphs < 30 or sample_n_eff < 15:
        sample_tier = "very_small"
    elif sample_glyphs < 100 or sample_n_eff < 50:
        sample_tier = "small"
    elif sample_glyphs < 300 or sample_n_eff < 150:
        sample_tier = "medium"
    else:
        sample_tier = "large"
    low_sample = bool(sample_glyphs < 100 or sample_n_eff < 50)
    sample_warnings: list[str] = []
    if sample_glyphs < 30:
        sample_warnings.append("very_few_glyphs:<30; rely on empirical-Bayes shrinkage, avoid direct style claims")
    elif sample_glyphs < 100:
        sample_warnings.append("small_glyph_count:<100; style statistics have wide uncertainty")
    if sample_n_eff < 50:
        sample_warnings.append("low_effective_sample_size:<50; duplicate pages may dominate distributions")
    organ_bank = extract_organ_bank(kept_irs, kept_wts)
    stroke_role_distributions = extract_role_conditioned_distributions(
        kept_irs, kept_wts, chassis_map=chassis_map
    )
    arch_bowing_coeff = compute_arch_bowing_coeff(kept_irs, kept_wts)
    posture_cage = compute_posture_cage(kept_irs, kept_wts)

    style_pack = {
        "schema_version": "1.0",
        "input_fingerprint": input_fingerprint,
        "skipped_fresh": False,
        "master_id": master_id,
        "display_name": display_name or master_id,
        "scripts": scripts,
        "version": version,
        "sample_size_tier": sample_tier,
        "low_sample": low_sample,
        "effective_sample_size": sample_n_eff,
        "sample_size": {
            "glyph_count": sample_glyphs,
            "effective_sample_size": sample_n_eff,
            "tier": sample_tier,
            "low_sample": low_sample,
            "min_recommended_glyphs": 100,
            "min_recommended_n_eff": 50,
            "warnings": sample_warnings,
        },
        "created_from": {
            "glyph_count": len(kept),
            "work_count": len(work_ids),
            "authentic_glyphs": int(grade_counts.get(ProvenanceGrade.AUTHENTIC.value, 0)),
            "tracing_copy_glyphs": int(grade_counts.get(ProvenanceGrade.TRACING_COPY.value, 0)),
            "later_copy_glyphs": 0,
            "fit_ir_version": "2.0",
            "yanshi_versions": yanshi_vers,
        },
        "material": {
            "distribution": mat_dist,
            "median": mat_med,
            "mad": mat_mad,
            "n_eff": round(n_eff_global, 3),
        },
        "style_tokens": {
            "by_stroke_kind": by_stroke_kind,
            "by_component_slot": by_component_slot,
            "global": global_tokens,
            "advanced": advanced_tokens,
        },
        "shrinkage_to_category": shrinkage_report,
        "radical_prototypes": radical_prototypes,
        "organ_bank": organ_bank,
        "stroke_role_distributions": stroke_role_distributions,
        "arch_bowing_coeff": arch_bowing_coeff,
        "posture_cage": posture_cage,
        "radical_bank_ref": "radical_bank.jsonl" if (cfg.paths.layer2_dir / master_id / "radical_bank.jsonl").exists() else "",
        "retrieval_weights": {
            "kind_sequence": 1.0,
            "component_id": 1.0,
            "structure": 0.6,
            "aspect": 0.4,
            "width_ratio": 0.4,
            "token_distance": 0.8,
        },
        "outliers": outliers,
        "partial_evidence": partial_evidence,
        "quality_summary": {
            "mean_agent_overall": round(float(np.mean(agent_scores)), 2) if agent_scores else 0.0,
            "mean_soft_iou": round(float(np.mean(soft_ious)), 4) if soft_ious else 0.0,
            "mean_confidence": round(float(np.mean(confs)), 4) if confs else 0.0,
        },
    }

    validate_style_pack(style_pack)
    atomic_write_json(out_dir / "style_pack.json", style_pack)

    # Write outliers.jsonl and exemplars.jsonl
    (out_dir / "outliers.jsonl").write_text(
        "\n".join(json.dumps(o, ensure_ascii=False) for o in outliers) + ("\n" if outliers else ""),
        encoding="utf-8",
    )
    ranked_ex = sorted(kept, key=lambda x: (-float(x[0]["confidence"]), str(x[0]["glyph_id"])))[:12]
    (out_dir / "exemplars.jsonl").write_text(
        "\n".join(
            json.dumps({"glyph_id": r["glyph_id"], "char": r["char"], "confidence": r["confidence"]}, ensure_ascii=False)
            for r, _, _, _ in ranked_ex
        ) + "\n",
        encoding="utf-8",
    )
    return style_pack


# Process-local cache reused across jobs in one worker process (chassis / L1 priors).
_WORKER_STYLE_CACHE: dict[str, Any] = {}


def build_master_style_pack_job(payload: tuple[Any, ...]) -> dict[str, Any]:
    """Top-level picklable job for ``stats build-style --all-corpus --workers N``.

    payload = (cfg, master_id, calligrapher, script, version, include_tracing_copy, source_glyph_count[, skip_fresh])
    Each worker owns a read-only-ish Repository connection and reuses chassis/L1 caches.
    """
    from mogu.store.repository import Repository

    if len(payload) >= 8:
        cfg, mid, callig, script, version, include_tracing, source_count, skip_fresh = payload[:8]
    else:
        cfg, mid, callig, script, version, include_tracing, source_count = payload[:7]
        skip_fresh = False
    repo = None
    try:
        repo = Repository(cfg.paths.db_path, cfg.paths.os_v2)
        pack = build_master_style_pack(
            cfg,
            repo,
            master_id=str(mid),
            display_name=str(callig or mid),
            include_tracing_copy=bool(include_tracing),
            version=str(version),
            _cache=_WORKER_STYLE_CACHE,
            skip_fresh=bool(skip_fresh),
            workers=1,  # outer --all-corpus pool already parallelizes across masters
        )
        return {
            "ok": True,
            "skipped_fresh": bool(pack.get("skipped_fresh")),
            "master_id": str(mid),
            "calligrapher": str(callig or ""),
            "script": str(script or ""),
            "source_glyph_count": int(source_count or 0),
            "glyph_count": int(pack["created_from"]["glyph_count"]),
            "outliers": len(pack.get("outliers") or []),
            "sample_size_tier": pack.get("sample_size_tier"),
            "low_sample": bool(pack.get("low_sample", False)),
            "effective_sample_size": pack.get("effective_sample_size"),
            "style_pack": str(cfg.paths.layer2_dir / str(mid) / "style_pack.json"),
        }
    except Exception as exc:  # noqa: BLE001 - batch reports per-master failures
        return {
            "ok": False,
            "master_id": str(mid),
            "calligrapher": str(callig or ""),
            "script": str(script or ""),
            "error": f"{type(exc).__name__}: {exc}",
        }
    finally:
        if repo is not None:
            try:
                repo.close()
            except Exception:
                pass
