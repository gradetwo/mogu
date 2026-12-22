"""Harvest public open-licensed Chinese calligraphy corpora into provenance-complete records.

Key rules
- Images are NEVER written into the repository or SQLite blobs.  Only stable source URLs,
  dataset/file paths, row locators and image filenames are registered.
- Character content, bbox coordinates, full page/context text and available author / dynasty /
  script / layout metadata are extracted into normalized JSONL records.
- Network sources are cached on disk (``cache_dir``) so a run is reproducible and offline-safe.
"""

from __future__ import annotations

import concurrent.futures
import gzip
import json
import math
import random
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from mogu.corpus.records import (
    CURATED_AUTHOR_DYNASTY,
    author_dynasty_lookup,
    build_source_and_char_records,
    detect_signature_author,
    is_single_cjk,
    normalize_author,
    normalize_dynasty,
    normalize_script_label,
    parse_choice_answer,
    summarize_records,
    utc_now,
)

UA = "Mozilla/5.0 (compatible; MoguCorpusHarvester/1.0; +https://github.com/gradetwo/mogu)"
DATASETS_SERVER = "https://datasets-server.huggingface.co/rows"

CALLITRAIN_DATASET = "gtang666/CalliTrain"
CALLITRAIN_DATASET_URL = "https://huggingface.co/datasets/gtang666/CalliTrain"
CALLITRAIN_PARQUET_URL = "https://huggingface.co/datasets/gtang666/CalliTrain/resolve/main/data/train.parquet"
CALLITRAIN_LICENSE = "Apache-2.0"
CALLITRAIN_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"

CALLIBENCH_DATASET = "gtang666/CalliBench"
CALLIBENCH_DATASET_URL = "https://huggingface.co/datasets/gtang666/CalliBench"

HCSU_DATASET = "Tongji209/HCSU"
HCSU_DATASET_URL = "https://huggingface.co/datasets/Tongji209/HCSU"
HCSU_LICENSE = "CC-BY-NC-4.0"
HCSU_LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"


def _fetch_json(url: str, timeout: int = 90, retries: int = 5) -> Any:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _fetch_bytes(url: str, timeout: int = 120, retries: int = 5) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _read_json(path: Path) -> Any:
    with path.open("rb") as f:
        raw = f.read()
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return json.loads(raw.decode("utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def fetch_callibench_meta(cache_dir: Path, *, offline: bool = False, workers: int = 8) -> dict[str, dict[str, Any]]:
    """Fetch per-page author/style/layout labels from CalliBench choice subsets."""
    cache = cache_dir / "callibench_meta.json"
    if cache.exists():
        return _read_json(cache)
    if offline:
        return {}
    specs = [("Author", 1194), ("Style", 750), ("Layout", 806)]
    meta: dict[str, dict[str, Any]] = {}
    for cfg, count in specs:
        offsets = list(range(0, count, 100))

        def fetch_one(off: int) -> list[dict[str, Any]]:
            url = f"{DATASETS_SERVER}?dataset={urllib.parse.quote(CALLIBENCH_DATASET)}&config={cfg}&split=test&offset={off}&length=100"
            return _fetch_json(url)["rows"]

        rows: list[dict[str, Any]] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for part in ex.map(fetch_one, offsets):
                rows.extend(part)
        for rr in rows:
            row = rr["row"]
            img = str(row.get("id") or "")
            val = parse_choice_answer(str(row.get("question") or ""), str(row.get("answer") or ""))
            if not img or not val:
                continue
            key = cfg.lower()
            meta.setdefault(img, {})[key] = val.strip()
    _write_json(cache, meta)
    return meta


def fetch_callibench_ocr_flags(cache_dir: Path, *, offline: bool = False, workers: int = 8) -> dict[str, dict[str, str]]:
    """Fetch author/style/layout flags from CalliBench Full_page_ocr annotations.

    The free-form annotation JSON carries ``flags`` for a substantial subset of pages
    (e.g. 34% of the first 100 sampled pages), giving extra explicit script/author metadata.
    """
    cache = cache_dir / "callibench_ocr_flags.json"
    if cache.exists():
        return _read_json(cache)
    if offline:
        return {}
    count = 3192
    offsets = list(range(0, count, 100))

    def fetch_one(off: int) -> list[dict[str, Any]]:
        url = f"{DATASETS_SERVER}?dataset={urllib.parse.quote(CALLIBENCH_DATASET)}&config=Full_page_ocr&split=test&offset={off}&length=100"
        return _fetch_json(url, timeout=120)["rows"]

    flags: dict[str, dict[str, str]] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(fetch_one, offsets):
            for rr in part:
                row = rr["row"]
                img = str(row.get("id") or "")
                if not img:
                    continue
                try:
                    ann = json.loads(row.get("annotation") or "{}")
                except json.JSONDecodeError:
                    continue
                f = ann.get("flags") or {}
                item: dict[str, str] = {}
                if str(f.get("作者") or "").strip():
                    item["author"] = str(f["作者"]).strip()
                if str(f.get("字体") or "").strip():
                    item["style"] = str(f["字体"]).strip()
                if str(f.get("布局") or "").strip():
                    item["layout"] = str(f["布局"]).strip()
                if item:
                    item["source"] = "callibench_ocr_flags"
                    flags[img] = item
    _write_json(cache, flags)
    return flags


def fetch_hcsu_annotations(cache_dir: Path, *, offline: bool = False) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for subset in ("bei", "tie"):
        cache = cache_dir / f"hcsu_{subset}_annotations.json"
        if cache.exists():
            out[subset] = _read_json(cache)
            continue
        if offline:
            out[subset] = []
            continue
        url = f"https://huggingface.co/datasets/{HCSU_DATASET}/resolve/main/{subset}_annotations.json"
        data = json.loads(_fetch_bytes(url).decode("utf-8"))
        _write_json(cache, data)
        out[subset] = data
    return out


def fetch_callitrain_pages(cache_dir: Path, *, offline: bool = False, workers: int = 8) -> list[dict[str, Any]]:
    cache = cache_dir / "callitrain_rows.jsonl"
    if cache.exists():
        pages: list[dict[str, Any]] = []
        with cache.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    pages.append(json.loads(line))
        return pages
    if offline:
        return []
    info = _fetch_json(f"https://datasets-server.huggingface.co/info?dataset={urllib.parse.quote(CALLITRAIN_DATASET)}")
    total = int(info["dataset_info"]["default"]["splits"]["train"]["num_examples"])
    offsets = list(range(0, total, 100))

    def fetch_one(off: int) -> list[dict[str, Any]]:
        url = f"{DATASETS_SERVER}?dataset={urllib.parse.quote(CALLITRAIN_DATASET)}&config=default&split=train&offset={off}&length=100"
        return _fetch_json(url, timeout=120)["rows"]

    raw_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for part in ex.map(fetch_one, offsets):
            raw_rows.extend(part)
    pages = []
    for rr in raw_rows:
        row = rr["row"]
        try:
            lb = json.loads(row.get("label") or "{}")
        except json.JSONDecodeError:
            lb = {}
        pages.append(
            {
                "row": int(rr["row_idx"]),
                "fn": row.get("image_filename"),
                "imagePath": lb.get("imagePath"),
                "ref": lb.get("reference"),
                "raw": lb.get("raw"),
                "rev": lb.get("revised"),
                "shapes": lb.get("shapes") or [],
                "w": lb.get("imageWidth"),
                "h": lb.get("imageHeight"),
            }
        )
    pages.sort(key=lambda p: p["row"])
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w", encoding="utf-8") as f:
        for p in pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return pages


def _hcsu_author_pairs(annotations: dict[str, list[dict[str, Any]]]) -> dict[str, str]:
    pairs: dict[str, str] = {}
    for rows in annotations.values():
        for r in rows:
            ca = normalize_author(r.get("calligrapher"))
            dy = normalize_dynasty(r.get("dynasty"))
            if ca and dy:
                pairs[ca] = dy
    return pairs


def build_hcsu_records(
    annotations: dict[str, list[dict[str, Any]]],
    *,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert HCSU isolated-character annotations into source + character records."""
    records: list[dict[str, Any]] = []
    per_subset = Counter()
    annotations_total = 0
    skipped_invalid: Counter[str] = Counter()
    char_count = 0
    for subset in ("bei", "tie"):
        rows = annotations.get(subset) or []
        annotations_total += len(rows)
        for idx, row in enumerate(rows):
            if limit is not None and char_count >= limit:
                break
            ch = str(row.get("char") or "").strip()
            if not is_single_cjk(ch):
                skipped_invalid[f"{subset}:{ch or '<empty>'}"] += 1
                continue
            calligrapher = normalize_author(row.get("calligrapher"))
            dynasty = normalize_dynasty(row.get("dynasty"))
            script_label = str(row.get("script_type") or "").strip() or None
            script = normalize_script_label(script_label)
            filename = str(row.get("filename") or "").strip()
            folder = f"{str(row.get('calligrapher') or calligrapher)}-{script_label or ''}"
            source_id = f"hcsu:{subset}:{idx:05d}"
            source_path = f"{subset}.zip::{folder}/{filename}"
            zip_url = f"https://huggingface.co/datasets/{HCSU_DATASET}/resolve/main/{subset}.zip"
            extra = {
                "quality": row.get("quality"),
                "ink_style": row.get("ink_style"),
                "stroke_style": row.get("stroke_style"),
                "character_structure": row.get("character_structure"),
                "description": row.get("description"),
                "source_type": row.get("source_type"),
                "birth_year": row.get("birth_year"),
                "death_year": row.get("death_year"),
                "annotation_index": idx,
            }
            src, chars = build_source_and_char_records(
                dataset_id=HCSU_DATASET,
                dataset_url=HCSU_DATASET_URL,
                source_id=source_id,
                source_kind="isolated_character_dataset",
                license_name=HCSU_LICENSE,
                license_url=HCSU_LICENSE_URL,
                commercial_use_allowed=False,
                image_url=zip_url,
                source_file_url=zip_url,
                source_path=source_path,
                image_filename=filename,
                image_width=None,
                image_height=None,
                work_title=None,
                calligrapher=calligrapher,
                dynasty=dynasty,
                script=script,
                script_label=script_label,
                medium="stone_rubbing" if subset == "bei" else "ink_manuscript",
                source_row_index=idx,
                source_order=idx,
                ground_truth_text=ch,
                char_records_in=[{"char": ch, "char_index": 0, "line_index": 0, "line_text": ch, "ground_truth_text": ch}],
                extra_char_meta=extra,
            )
            src["metadata_json"] = {
                "subset": subset,
                "source_type": row.get("source_type"),
                "quality": row.get("quality"),
                "description": row.get("description"),
                "annotation_index": idx,
            }
            records.append(src)
            records.extend(chars)
            per_subset[subset] += len(chars)
            char_count += len(chars)
        if limit is not None and char_count >= limit:
            break
    return records, {
        "per_subset": dict(per_subset),
        "annotations_total": annotations_total,
        "valid_chars": char_count,
        "skipped_invalid": dict(skipped_invalid),
        "skipped_invalid_count": sum(skipped_invalid.values()),
    }


def _valid_shape_count(page: dict[str, Any]) -> int:
    count = 0
    for sh in page.get("shapes") or []:
        if not isinstance(sh, dict):
            continue
        if not is_single_cjk(str(sh.get("label") or "").strip()):
            continue
        pts = sh.get("points") or []
        if not isinstance(pts, list) or len(pts) < 2:
            continue
        try:
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
        except (TypeError, ValueError, IndexError):
            continue
        if max(xs) > min(xs) and max(ys) > min(ys):
            count += 1
    return count


def build_callitrain_records(
    pages: list[dict[str, Any]],
    bench_meta: dict[str, dict[str, Any]],
    hcsu_pairs: dict[str, str],
    *,
    limit: int | None,
    seed: int = 2026,
    page_priority_stats: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select deterministic metadata-prioritized CalliTrain pages and emit char records."""
    known_authors = sorted(
        {normalize_author(v.get("author")) for v in bench_meta.values() if normalize_author(v.get("author"))}
        | set(hcsu_pairs.keys())
        | set(CURATED_AUTHOR_DYNASTY.keys()),
        key=len,
        reverse=True,
    )
    page_infos: list[dict[str, Any]] = []
    for p in pages:
        n = _valid_shape_count(p)
        if n <= 0:
            continue
        meta = bench_meta.get(str(p.get("fn") or "")) or bench_meta.get(str(p.get("imagePath") or "")) or {}
        explicit_author = normalize_author(meta.get("author"))
        sig_author, sig_conf = (None, 0.0)
        author_source = None
        author_conf = None
        field_sources = meta.get("field_sources") if isinstance(meta.get("field_sources"), dict) else {}
        if explicit_author:
            author = explicit_author
            author_source = (
                "callibench_ocr_flags" if field_sources.get("author") == "callibench_ocr_flags" else "callibench_annotation"
            )
            author_conf = 0.95
        else:
            sig_author, sig_conf = detect_signature_author(p.get("ref"), known_authors)
            author = sig_author
            if author:
                author_source = "signature_text_heuristic"
                author_conf = sig_conf
        style_label = str(meta.get("style") or "").strip() or None
        script = normalize_script_label(style_label)
        script_source = (
            ("callibench_ocr_flags" if field_sources.get("style") == "callibench_ocr_flags" else "callibench_annotation")
            if script
            else None
        )
        layout = str(meta.get("layout") or "").strip() or None
        dynasty, dynasty_source = author_dynasty_lookup(author, hcsu_pairs)
        priority = 0 if (explicit_author or style_label or layout) else (1 if author else 2)
        page_infos.append(
            {
                "page": p,
                "n": n,
                "author": author,
                "author_source": author_source,
                "author_conf": author_conf,
                "dynasty": dynasty,
                "dynasty_source": dynasty_source,
                "script": script,
                "script_label": style_label,
                "script_source": script_source,
                "layout": layout,
                "priority": priority,
            }
        )
    rng = random.Random(seed)
    # Ordered by metadata priority, deterministic shuffle within each bucket.
    ordered: list[dict[str, Any]] = []
    for pr in (0, 1, 2):
        bucket = [x for x in page_infos if x["priority"] == pr]
        rng.shuffle(bucket)
        ordered.extend(bucket)
    records: list[dict[str, Any]] = []
    got = 0
    pages_used = 0
    used_priority: Counter[str] = Counter()
    for info in ordered:
        if limit is not None and got >= limit:
            break
        p = info["page"]
        row_idx = int(p["row"])
        fn = str(p.get("fn") or "")
        image_path = p.get("imagePath")
        source_id = f"callitrain:row:{row_idx}"
        viewer_url = f"https://huggingface.co/datasets/{CALLITRAIN_DATASET}/viewer/default/train?row={row_idx}"
        source_path = f"hf://datasets/{CALLITRAIN_DATASET}/data/train.parquet#row={row_idx}&column=image"
        src, chars = build_source_and_char_records(
            dataset_id=CALLITRAIN_DATASET,
            dataset_url=CALLITRAIN_DATASET_URL,
            source_id=source_id,
            source_kind="page_level_dataset",
            license_name=CALLITRAIN_LICENSE,
            license_url=CALLITRAIN_LICENSE_URL,
            commercial_use_allowed=True,
            image_url=viewer_url,
            source_file_url=CALLITRAIN_PARQUET_URL,
            source_path=source_path,
            image_filename=fn,
            image_width=int(p.get("w") or 0) or None,
            image_height=int(p.get("h") or 0) or None,
            work_title=None,
            calligrapher=info["author"],
            dynasty=info["dynasty"],
            script=info["script"],
            script_label=info["script_label"],
            medium=None,
            layout=info["layout"],
            source_row_index=row_idx,
            source_order=row_idx,
            ground_truth_text=p.get("ref"),
            raw_lines=list(p.get("raw") or []),
            shapes=list(p.get("shapes") or []),
        )
        page_conf = 0.5
        if info["author_source"] in ("callibench_annotation", "callibench_ocr_flags"):
            page_conf = max(page_conf, 0.95)
        elif info["author_source"] == "signature_text_heuristic":
            page_conf = max(page_conf, float(info["author_conf"] or 0.65))
        if info["script_source"] in ("callibench_annotation", "callibench_ocr_flags"):
            page_conf = max(page_conf, 0.9)
        for c in chars:
            c["calligrapher_source"] = info["author_source"]
            c["dynasty_source"] = info["dynasty_source"]
            c["script_source"] = info["script_source"]
            c["metadata_confidence"] = page_conf
            c["label_image_path"] = image_path
            if info["layout"]:
                c.setdefault("extra", {})["layout"] = info["layout"]
        if limit is not None:
            remaining = limit - got
            if len(chars) > remaining:
                chars = chars[:remaining]
        src["char_count_actual"] = len(chars)
        src["metadata_json"] = {
            "bench_meta": bench_meta.get(fn) or bench_meta.get(str(image_path or "")) or {},
            "author_source": info["author_source"],
            "script_source": info["script_source"],
            "dynasty_source": info["dynasty_source"],
            "priority": info["priority"],
            "label_image_path": image_path,
            "raw_line_count": len(p.get("raw") or []),
        }
        records.append(src)
        records.extend(chars)
        got += len(chars)
        pages_used += 1
        used_priority[str(info["priority"])] += len(chars)
    stats = {
        "pages_used": pages_used,
        "metadata_prioritized_chars": dict(used_priority),
        "pages_available": len(ordered),
        "valid_shapes_available": sum(x["n"] for x in ordered),
    }
    if page_priority_stats is not None:
        page_priority_stats.update(stats)
    return records, stats


def harvest_corpus(
    out_path: Path,
    summary_path: Path | None = None,
    *,
    limit: int | None = 100000,
    cache_dir: Path | None = None,
    seed: int = 2026,
    workers: int = 8,
    offline: bool = False,
) -> dict[str, Any]:
    """Harvest ``limit`` character records (``None`` = all valid records) and write gzipped JSONL + summary."""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive or None (all)")
    cache_dir = cache_dir or (out_path.parent / ".harvest_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    bench_meta = fetch_callibench_meta(cache_dir, offline=offline, workers=workers)
    ocr_flags = fetch_callibench_ocr_flags(cache_dir, offline=offline, workers=workers)
    for img, flags in ocr_flags.items():
        entry = bench_meta.setdefault(img, {})
        fs = entry.setdefault("field_sources", {})
        for k in ("author", "style", "layout"):
            if flags.get(k) and not entry.get(k):
                entry[k] = flags[k]
                fs[k] = "callibench_ocr_flags"
    hcsu = fetch_hcsu_annotations(cache_dir, offline=offline)
    pages = fetch_callitrain_pages(cache_dir, offline=offline, workers=workers)
    hcsu_pairs = _hcsu_author_pairs(hcsu)

    hcsu_records, hcsu_meta = build_hcsu_records(hcsu, limit=limit)
    hcsu_chars = sum(1 for r in hcsu_records if r.get("record_type") == "character")
    remaining = None if limit is None else max(0, limit - hcsu_chars)
    ct_stats: dict[str, Any] = {}
    if remaining is None or remaining > 0:
        ct_records, ct_stats = build_callitrain_records(
            pages, bench_meta, hcsu_pairs, limit=remaining, seed=seed, page_priority_stats=ct_stats
        )
    else:
        ct_records = []
    records = hcsu_records + ct_records
    # Enforce global uniqueness and exact cap.
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    char_count = 0
    for r in records:
        if r.get("record_type") == "source":
            key = "s:" + str(r.get("source_id"))
        else:
            key = "c:" + str(r.get("record_id"))
        if key in seen:
            continue
        if r.get("record_type") == "character":
            if limit is not None and char_count >= limit:
                continue
            char_count += 1
        seen.add(key)
        deduped.append(r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp.open("wb") as fb:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fb, compresslevel=6, mtime=0) as gz:
            for r in deduped:
                gz.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    tmp.replace(out_path)
    summary = {
        "schema_version": "mogu-corpus-harvest-summary/1.0",
        "generated_at": utc_now(),
        "limit": limit,
        "mode": "all" if limit is None else "limited",
        "characters": char_count,
        "output": str(out_path),
        "seed": seed,
        "datasets": {
            "HCSU": {
                "dataset": HCSU_DATASET,
                "license": HCSU_LICENSE,
                "commercial_use_allowed": False,
                "records": hcsu_chars,
                **hcsu_meta,
            },
            "CalliBench_OCR_flags": {
                "dataset": CALLIBENCH_DATASET,
                "config": "Full_page_ocr",
                "pages_with_flags": len(ocr_flags),
                "fields": ["author", "style", "layout"],
            },
            "CalliTrain": {
                "dataset": CALLITRAIN_DATASET,
                "license": CALLITRAIN_LICENSE,
                "commercial_use_allowed": True,
                "records": sum(1 for r in ct_records if r.get("record_type") == "character"),
                **ct_stats,
            },
        },
        "selection_policy": (
            "All HCSU Bei/Tie explicit multi-attribute isolated characters; then CalliTrain "
            "page-level character boxes prioritized (0) pages with CalliBench author/style/layout, "
            "(1) pages with signature-text author heuristic, (2) remaining pages; deterministic seed."
            if limit is not None
            else "FULL mode: include all valid single CJK characters (including supplementary-plane "
            "extensions) from HCSU Bei/Tie annotations and every CalliTrain page; deterministic metadata-priority ordering."
        ),
        "coverage": summarize_records(deduped),
        "image_policy": "Images are NOT stored in repo or DB; only URLs/source paths/row locators are registered.",
    }
    if summary_path is not None:
        _write_json(summary_path, summary)
    return summary
