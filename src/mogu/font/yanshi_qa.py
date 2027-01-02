"""Post-build font QA with yanshi-fit structure/energy scoring.

For a deterministic sample of compiled TTF glyphs this module:
1. rasterises each glyph from the final TTF at a fixed size;
2. runs ``yanshi-fit fit-single`` on that raster;
3. consumes yanshi's fit quality metrics (total loss, soft IoU, confidence, topology,
   width error) as a structural/energy veto;
4. writes ``yanshi_qa.json`` with per-glyph scores, flags and repair hints, optionally
   attaching the report to the font build manifest and human-review queue.

This catches broken outlines / bad topology in the *compiled* font that may differ from
the source GlyphIR (bad boolean union, missing contour, wrong metrics, etc.).
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import threading
import json
import os
from mogu.ir.canonical import atomic_write_json
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont

from mogu.orchestrator.yanshi_cli import YanshiFitError, run_fit_single

DEFAULT_MAX_LOSS = 0.38
DEFAULT_MIN_IOU = 0.78
DEFAULT_MIN_CONFIDENCE = 0.62
DEFAULT_MAX_WIDTH_ERR = 0.45


_log = logging.getLogger(__name__)
_THREAD_FONT_CACHE = threading.local()


def _load_truetype_font(ttf_path_str: str, size: int, mtime_ns: int) -> ImageFont.FreeTypeFont:
    """Thread-local FreeTypeFont cache so ThreadPoolExecutor workers never share FT_Face handles."""
    cache: OrderedDict[tuple[str, int, int], ImageFont.FreeTypeFont] | None = getattr(_THREAD_FONT_CACHE, "fonts", None)
    if cache is None:
        cache = OrderedDict()
        _THREAD_FONT_CACHE.fonts = cache
    key = (ttf_path_str, size, mtime_ns)
    hit = cache.get(key)
    if hit is not None:
        cache.move_to_end(key)
        return hit
    fnt = ImageFont.truetype(ttf_path_str, size=size)
    cache[key] = fnt
    if len(cache) > 32:
        cache.popitem(last=False)
    return fnt


def render_ttf_glyph_image(ttf_path: str | Path, char: str, out_path: str | Path, *, size: int = 192, pad: int = 24) -> Path:
    """Render one glyph from the compiled TTF as black ink on white background."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ttf_p = Path(ttf_path)
    try:
        mtime_ns = ttf_p.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    font = _load_truetype_font(str(ttf_p), int(size), mtime_ns)
    canvas = Image.new("L", (int(size) + 2 * int(pad), int(size) + 2 * int(pad)), 255)
    draw = ImageDraw.Draw(canvas)
    try:
        bbox = draw.textbbox((0, 0), char, font=font)
    except Exception:
        bbox = (0, 0, int(size), int(size))
    w, h = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    # Scale down only if the glyph exceeds the canvas; otherwise preserve bearing for fidelity.
    target = int(size)
    if w > target or h > target:
        scale = min(target / w, target / h)
        font = _load_truetype_font(str(ttf_p), max(8, int(size * scale)), mtime_ns)
        bbox = draw.textbbox((0, 0), char, font=font)
        w, h = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    x = (canvas.width - w) // 2 - bbox[0]
    y = (canvas.height - h) // 2 - bbox[1]
    draw.text((x, y), char, font=font, fill=0)
    canvas.convert("RGB").save(out_path)
    return out_path


def _is_cjk_ideograph_cp(cp: int) -> bool:
    return (
        0x3400 <= cp <= 0x4DBF
        or 0x4E00 <= cp <= 0x9FFF
        or 0xF900 <= cp <= 0xFAFF
        or 0x20000 <= cp <= 0x2EBEF
        or 0x30000 <= cp <= 0x323AF
    )


def _select_chars(ttf_path: Path, chars: Iterable[str] | None, limit: int) -> list[str]:
    if chars:
        return [str(c) for c in chars if c is not None and len(str(c)) == 1][: max(1, int(limit))]
    tt = TTFont(str(ttf_path))
    try:
        cmap = tt.getBestCmap() or {}
    finally:
        tt.close()
    # Automatic QA sampling must cover real ideographs only: the injected ASCII
    # '!' and '･' base glyphs otherwise sit at the sorted cmap ends and are sampled
    # on every font, systematically flagging healthy masters.
    all_chars = [chr(cp) for cp in sorted(cmap) if cp > 0x20 and _is_cjk_ideograph_cp(cp)]
    if not all_chars:
        # Never fabricate a sample for an empty font: fitting a missing glyph would
        # produce a bogus score/topology verdict unrelated to the compiled charset.
        return []
    n = max(1, int(limit))
    if len(all_chars) <= n:
        return all_chars
    # Even deterministic coverage across the compiled charset.
    idxs = sorted({int(round(i * (len(all_chars) - 1) / max(1, n - 1))) for i in range(n)})
    return [all_chars[i] for i in idxs]


def _safe_int(raw: Any, default: int = 0) -> int:
    if raw is None or isinstance(raw, bool):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def _evaluate_quality(
    quality: dict[str, Any],
    *,
    max_loss: float,
    min_iou: float,
    min_confidence: float,
    max_width_err: float,
    script: str = "kai",
) -> dict[str, Any]:
    metrics = quality.get("metrics") if isinstance(quality.get("metrics"), dict) else {}
    flags: list[str] = []
    advisory_flags: list[str] = []

    def _req_float(src: dict[str, Any], key: str, fail_default: float) -> float:
        raw = src.get(key)
        if raw is None:
            flags.append(f"missing_metric:{key}")
            return fail_default
        if isinstance(raw, bool):
            flags.append(f"invalid_metric:{key}")
            return fail_default
        try:
            v = float(raw)
        except (TypeError, ValueError):
            flags.append(f"invalid_metric:{key}")
            return fail_default
        if not math.isfinite(v):
            flags.append(f"non_finite_metric:{key}")
            return fail_default
        return v

    def _req_bool(src: dict[str, Any], key: str) -> bool:
        raw = src.get(key)
        if raw is None:
            flags.append(f"missing_metric:{key}")
            return False
        if not isinstance(raw, bool):
            flags.append(f"invalid_metric:{key}")
            return False
        return raw

    loss = _req_float(metrics, "total_loss", 1.5)
    iou = _req_float(metrics, "soft_iou", 0.0)
    conf = _req_float(quality, "confidence", 0.0)
    width_err = _req_float(metrics, "width_rel_err", 1.0)
    topo_ok = _req_bool(metrics, "topology_ok")
    count_ok = _req_bool(metrics, "topology_count_ok")
    raw_topo_ok, raw_count_ok = topo_ok, count_ok
    # Running/cursive yanshi priors may legitimately collapse a character to very few
    # planned strokes (e.g. cursive 冬/龙 planned as 1 continuous stroke).  When the
    # visual fit itself is strong, an expected-vs-actual count mismatch is advisory, not
    # a structural veto; strict scripts (kai/clerical/seal) still enforce exact counts.
    sc = str(script or "").strip().lower()
    strict_count = sc in ("kai", "kaishu", "clerical", "lishu", "seal", "zhuanshu", "weibei")
    count_prior_relaxed = False
    if (
        (not strict_count)
        and sc in ("running", "xingshu", "cursive", "caoshu", "cao")
        and (not raw_count_ok)
        and (metrics.get("geometry_ok") is not False)
        and iou >= min_iou
        and loss <= max_loss
        and conf >= min_confidence
    ):
        count_prior_relaxed = True
        count_ok = True
        # yanshi's topology_ok is geometry_ok && count_ok; with strong IoU/loss evidence
        # we accept the geometry rather than fail solely on the collapsed cursive prior.
        topo_ok = True
        advisory_flags.append(
            f"script_count_prior_relaxed:{sc}:expected={metrics.get('expected_strokes')}:actual={metrics.get('actual_strokes')}"
        )
    if not topo_ok:
        flags.append("topology_not_ok")
    if not count_ok:
        flags.append("topology_count_mismatch")
    if loss > max_loss:
        flags.append(f"high_total_loss:{loss:.3f}")
    if iou < min_iou:
        flags.append(f"low_soft_iou:{iou:.3f}")
    if conf < min_confidence:
        flags.append(f"low_confidence:{conf:.3f}")
    if width_err > max_width_err:
        flags.append(f"high_width_error:{width_err:.3f}")
    # Composite structural/energy score: higher is better, bounded [0, 1].
    energy_term = max(0.0, 1.0 - min(1.5, loss) / 1.5)
    struct_term = 1.0 if topo_ok and count_ok else 0.5
    score = max(0.0, min(1.0, 0.45 * iou + 0.25 * energy_term + 0.20 * conf + 0.10 * struct_term))
    hints: list[str] = []
    exp_s = _safe_int(metrics.get("expected_strokes"), 0)
    act_s = _safe_int(metrics.get("actual_strokes"), 0)
    if not count_ok and exp_s and act_s:
        hints.append("stroke_count_mismatch: rebuild glyph from source IR or constrain stroke count")
    if not topo_ok:
        hints.append("topology_or_union_issue: inspect outline self-intersection / disconnected contour")
    if width_err > max_width_err:
        hints.append("width_profile_drift: re-check outline widths vs fitted stroke widths")
    if loss > max_loss or iou < min_iou:
        hints.append("render_fit_energy_high: re-generate glyph via style-fit / refine with constraints")
    return {
        "score": round(float(score), 4),
        "flagged": bool(flags),
        "flags": flags,
        "advisory_flags": advisory_flags,
        "repair_hints": hints,
        "metrics": {
            "total_loss": round(loss, 6),
            "soft_iou": round(iou, 6),
            "confidence": round(conf, 6),
            "width_rel_err": round(width_err, 6),
            "expected_strokes": exp_s,
            "actual_strokes": act_s,
            "topology_ok": topo_ok,
            "topology_count_ok": count_ok,
            "raw_topology_ok": raw_topo_ok,
            "raw_topology_count_ok": raw_count_ok,
            "count_prior_relaxed": count_prior_relaxed,
        },
    }


def run_yanshi_font_qa(
    ttf_path: str | Path,
    *,
    out_dir: str | Path,
    script: str = "kai",
    chars: Iterable[str] | None = None,
    limit: int = 8,
    fit_bin: str | None = "yanshi-fit",
    work_size: int = 160,
    passes: int | None = 4,
    max_loss: float = DEFAULT_MAX_LOSS,
    min_iou: float = DEFAULT_MIN_IOU,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
    max_width_err: float = DEFAULT_MAX_WIDTH_ERR,
    progress: bool = True,
    workers: int | None = None,
) -> dict[str, Any]:
    """Score sampled compiled TTF glyphs with yanshi-fit and return a QA report."""
    fit_bin = fit_bin or "yanshi-fit"
    ttf = Path(ttf_path)
    if not ttf.exists():
        raise FileNotFoundError(f"TTF not found: {ttf}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selected = _select_chars(ttf, chars, limit)

    def _eval_one(ch: str) -> dict[str, Any]:
        rec: dict[str, Any] = {"char": ch, "status": "skipped"}
        cp = ord(ch)
        rdir = out / f"yanshi_fit_{cp:04X}"
        img = out / f"glyph_{cp:04X}.png"
        try:
            render_ttf_glyph_image(ttf, ch, img)
            if progress:
                print(f"[font-yanshi-qa] {ch} U+{cp:04X}", flush=True)
            ir_doc = run_fit_single(
                img,
                ch,
                script,
                rdir,
                fit_bin=fit_bin,
                work_size=work_size,
                passes=passes,
            )
            glyphs = ir_doc.get("glyphs") if isinstance(ir_doc, dict) else None
            g = glyphs[0] if isinstance(glyphs, list) and glyphs else {}
            quality = g.get("quality") or {}
            ev = _evaluate_quality(
                quality,
                max_loss=max_loss,
                min_iou=min_iou,
                min_confidence=min_confidence,
                max_width_err=max_width_err,
                script=script,
            )
            rec.update({
                "status": "scored",
                "codepoint": f"U+{cp:04X}",
                "render_path": str(img),
                "ir_path": str(rdir / "ir.json"),
                "quality": quality,
                **ev,
            })
        except (YanshiFitError, Exception) as exc:
            rec.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"[:300]})
        return rec

    n_workers = max(1, int(workers)) if workers is not None else min(4, os.cpu_count() or 1)
    if n_workers > 1 and len(selected) > 1:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(selected))) as pool:
            results = list(pool.map(_eval_one, selected))
    else:
        results = [_eval_one(ch) for ch in selected]

    flagged = [r for r in results if r.get("flagged")]
    scored = [r for r in results if r.get("status") == "scored"]
    error_count = sum(1 for r in results if r.get("status") == "error")
    passed = len(selected) > 0 and error_count == 0 and len(flagged) == 0 and len(scored) == len(selected)
    if not selected:
        failure_reason = "no_mapped_glyphs_in_ttf"
        status = "no_mapped_glyphs"
    elif error_count > 0:
        failure_reason = f"yanshi_fit_errors:{error_count}"
        status = "error"
    elif flagged:
        failure_reason = f"flagged_glyphs:{len(flagged)}"
        status = "flagged"
    else:
        failure_reason = None
        status = "passed"
    report_file = out / "yanshi_qa.json"
    report = {
        "schema_version": "font-yanshi-qa/1.0",
        "ttf_path": str(ttf),
        "script": script,
        "status": status,
        "failure_reason": failure_reason,
        "report_path": str(report_file),
        "thresholds": {
            "max_total_loss": max_loss,
            "min_soft_iou": min_iou,
            "min_confidence": min_confidence,
            "max_width_rel_err": max_width_err,
        },
        "sampled_count": len(selected),
        "scored_count": len(scored),
        "error_count": error_count,
        "flagged_count": len(flagged),
        "passed": passed,
        "mean_score": round(sum(float(r.get("score", 0.0)) for r in scored) / max(1, len(scored)), 4),
        "results": results,
    }
    atomic_write_json(report_file, report)
    return report


def attach_yanshi_qa_to_manifest(
    build_dir: str | Path,
    report: dict[str, Any],
    *,
    report_path: str | Path | None = None,
    repo: Any = None,
    font_id: str | None = None,
) -> dict[str, Any]:
    """Persist the yanshi QA summary into ``manifest.json`` (and optionally SQLite fonts table)."""
    bd = Path(build_dir)
    mp = bd / "manifest.json"
    if not mp.exists():
        raise FileNotFoundError(f"manifest not found: {mp}")
    manifest = json.loads(mp.read_text(encoding="utf-8"))
    resolved_report_path = str(report_path or report.get("report_path") or (bd / "yanshi_qa" / "yanshi_qa.json"))
    qa_status = str(report.get("status") or ("passed" if report.get("passed") else ("error" if int(report.get("error_count") or 0) > 0 else "flagged")))
    manifest["yanshi_qa"] = {
        "schema_version": report.get("schema_version"),
        "status": qa_status,
        "passed": bool(report.get("passed")),
        "failure_reason": report.get("failure_reason"),
        "sampled_count": report.get("sampled_count"),
        "scored_count": report.get("scored_count"),
        "error_count": report.get("error_count", 0),
        "flagged_count": report.get("flagged_count"),
        "mean_score": report.get("mean_score"),
        "flagged_chars": [r.get("char") for r in (report.get("results") or []) if r.get("flagged")],
        "report_path": resolved_report_path,
        "thresholds": report.get("thresholds"),
    }
    manifest["yanshi_qa_status"] = qa_status
    manifest["overall_qa_status"] = qa_status
    if qa_status in ("passed", "passed_structural", "flagged", "error", "no_mapped_glyphs"):
        manifest["qa_status"] = qa_status
        manifest["qa_updated_at"] = datetime.now(timezone.utc).isoformat()
    atomic_write_json(mp, manifest)
    fid = font_id or manifest.get("build_id") or manifest.get("font_id")
    if repo is not None and fid and hasattr(repo, "conn"):
        try:
            repo.conn.execute("UPDATE fonts SET qa_status = ? WHERE build_id = ?", (qa_status, str(fid)))
            repo.conn.commit()
        except Exception as exc:  # noqa: BLE001
            _log.warning("Failed to update fonts.qa_status for build_id=%s: %s", fid, exc)
    return manifest