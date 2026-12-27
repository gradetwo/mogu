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
import os
import tempfile
import math
import random
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from mogu.corpus.records import (
    CURATED_AUTHOR_DYNASTY,
    author_dynasty_lookup,
    build_annotation_record,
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
CALLIBENCH_LICENSE = "Apache-2.0"
CALLIBENCH_LICENSE_URL = "https://www.apache.org/licenses/LICENSE-2.0"
CALLIBENCH_CHUNK = 100
CALLIBENCH_CONFIG_COUNTS = {
    "Full_page_ocr": 3192,
    "Author": 1194,
    "Style": 750,
    "Layout": 806,
    "Bilingual": 2310,
    "Intent": 191,
    "Region": 726,
}
CALLIBENCH_CONFIG_FILES = {
    "Full_page_ocr": "full_page_ocr/{easy,medium,hard}/*.parquet",
    "Author": "choice/author/author.parquet",
    "Style": "choice/style/style.parquet",
    "Layout": "choice/layout/layout.parquet",
    "Bilingual": "reasoning/bilingual/{medium,hard}/*.parquet",
    "Intent": "reasoning/intent/intent.parquet",
    "Region": "region-wise/region.parquet",
}

HCSU_DATASET = "Tongji209/HCSU"
HCSU_DATASET_URL = "https://huggingface.co/datasets/Tongji209/HCSU"
HCSU_LICENSE = "CC-BY-NC-4.0"
HCSU_LICENSE_URL = "https://creativecommons.org/licenses/by-nc/4.0/"


def _fetch_json(url: str, timeout: int = 90, retries: int = 10) -> Any:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last = exc
            retry_after = 0.0
            try:
                retry_after = float(exc.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                retry_after = 0.0
            if exc.code in (400, 401, 403, 404, 410):
                raise RuntimeError(f"failed to fetch {url} (HTTP {exc.code}): {exc}") from exc
            if exc.code == 429:
                time.sleep(max(retry_after, min(60.0, 4.0 * (attempt + 1))))
            else:
                time.sleep(max(retry_after, min(20.0, 2.0 * (attempt + 1))))
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(20.0, 2.0 * (attempt + 1)))
    raise RuntimeError(f"failed to fetch {url}: {last}")


def _fetch_bytes(url: str, timeout: int = 120, retries: int = 5) -> bytes:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (400, 401, 403, 404, 410):
                raise RuntimeError(f"failed to fetch {url} (HTTP {exc.code}): {exc}") from exc
            retry_after = 0.0
            try:
                retry_after = float(exc.headers.get("Retry-After") or 0)
            except (TypeError, ValueError):
                retry_after = 0.0
            time.sleep(max(retry_after, 1.5 * (attempt + 1)))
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
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(value, ensure_ascii=False, indent=1))
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _parse_json_maybe(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return value
    if not value:
        return {}
    try:
        return json.loads(str(value))
    except (TypeError, ValueError, json.JSONDecodeError):
        return {}


def _flag_text(flags: dict[str, Any] | None, key: str) -> str:
    """Return a non-empty string flag, ignoring malformed booleans/numbers in annotations."""
    if not isinstance(flags, dict):
        return ""
    value = flags.get(key)
    return value.strip() if isinstance(value, str) else ""


def fetch_callibench_config_rows(
    cache_dir: Path,
    config: str,
    *,
    offline: bool = False,
    workers: int = 2,
) -> list[dict[str, Any]]:
    """Fetch every row of one CalliBench config via the HF datasets-server rows API.

    Responses are cached per 100-row chunk so an interrupted full harvest can resume without
    re-downloading earlier chunks. Only row metadata/annotations are stored; image cells expose
    stable viewer/provenance URLs and are never written as image bytes.
    """
    if config not in CALLIBENCH_CONFIG_COUNTS:
        raise ValueError(f"unknown CalliBench config: {config}")
    count = CALLIBENCH_CONFIG_COUNTS[config]
    chunk_dir = cache_dir / "callibench" / config
    chunk_dir.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, count, CALLIBENCH_CHUNK))

    def load_or_fetch(off: int) -> list[dict[str, Any]]:
        path = chunk_dir / f"offset_{off:05d}.json"
        if path.exists():
            try:
                cached = _read_json(path)
                if isinstance(cached, list):
                    return cached
            except Exception:  # noqa: BLE001 - corrupt cache is refetched when online
                if offline:
                    return []
        if offline:
            return []
        url = (
            f"{DATASETS_SERVER}?dataset={urllib.parse.quote(CALLIBENCH_DATASET)}"
            f"&config={urllib.parse.quote(config)}&split=test&offset={off}&length={CALLIBENCH_CHUNK}"
        )
        # Small pause between uncached chunk requests keeps datasets-server below its rate limit.
        if not offline:
            time.sleep(1.0)
        data = _fetch_json(url, timeout=180, retries=10)
        rows = [dict(rr["row"]) for rr in data.get("rows", [])]
        if rows:
            _write_json(path, rows)
        return rows

    parts: list[list[dict[str, Any]]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for part in ex.map(load_or_fetch, offsets):
            parts.append(part)
    out: list[dict[str, Any]] = []
    for off, part in zip(offsets, parts):
        for i, row in enumerate(part):
            item = dict(row)
            item["_row_index"] = off + i
            out.append(item)
    return out


def fetch_callibench_tasks(
    cache_dir: Path, *, offline: bool = False, workers: int = 2
) -> dict[str, list[dict[str, Any]]]:
    """Fetch/cache all CalliBench configs (OCR + five VQA/reasoning tasks + region-wise)."""
    tasks: dict[str, list[dict[str, Any]]] = {}
    for cfg in CALLIBENCH_CONFIG_COUNTS:
        tasks[cfg] = fetch_callibench_config_rows(cache_dir, cfg, offline=offline, workers=workers)
    return tasks


def build_callibench_meta_from_tasks(tasks: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Derive the legacy page -> author/style/layout map from full CalliBench tasks."""
    meta: dict[str, dict[str, Any]] = {}
    for cfg, key in (("Author", "author"), ("Style", "style"), ("Layout", "layout")):
        for row in tasks.get(cfg) or []:
            img = str(row.get("id") or "").strip()
            val = parse_choice_answer(str(row.get("question") or ""), str(row.get("answer") or "")).strip()
            if not img or not val:
                continue
            entry = meta.setdefault(img, {})
            entry[key] = val
            entry.setdefault("field_sources", {})[key] = "callibench_annotation"
    for row in tasks.get("Full_page_ocr") or []:
        img = str(row.get("id") or "").strip()
        if not img:
            continue
        ann = _parse_json_maybe(row.get("annotation"))
        flags = ann.get("flags") if isinstance(ann, dict) else None
        if not isinstance(flags, dict):
            continue
        entry = meta.setdefault(img, {})
        fs = entry.setdefault("field_sources", {})
        for zh_key, key in (("作者", "author"), ("字体", "style"), ("布局", "layout")):
            val = _flag_text(flags, zh_key)
            if val and not entry.get(key):
                entry[key] = val
                fs[key] = "callibench_ocr_flags"
    return meta


def build_callibench_flags_from_tasks(tasks: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    flags_out: dict[str, dict[str, Any]] = {}
    for row in tasks.get("Full_page_ocr") or []:
        img = str(row.get("id") or "").strip()
        if not img:
            continue
        ann = _parse_json_maybe(row.get("annotation"))
        flags = ann.get("flags") if isinstance(ann, dict) else None
        if not isinstance(flags, dict):
            continue
        item: dict[str, Any] = {}
        if _flag_text(flags, "作者"):
            item["author"] = _flag_text(flags, "作者")
        if _flag_text(flags, "字体"):
            item["style"] = _flag_text(flags, "字体")
        if _flag_text(flags, "布局"):
            item["layout"] = _flag_text(flags, "布局")
        if item:
            item["source"] = "callibench_ocr_flags"
            flags_out[img] = item
    return flags_out


def fetch_callibench_meta(cache_dir: Path, *, offline: bool = False, workers: int = 8) -> dict[str, dict[str, Any]]:
    """Fetch per-page author/style/layout labels from CalliBench choice subsets."""
    cache = cache_dir / "callibench_meta.json"
    if cache.exists():
        return _read_json(cache)
    if offline:
        return {}
    tasks = {
        cfg: fetch_callibench_config_rows(cache_dir, cfg, offline=offline, workers=min(4, workers))
        for cfg in ("Author", "Style", "Layout", "Full_page_ocr")
    }
    meta = build_callibench_meta_from_tasks(tasks)
    if meta:
        _write_json(cache, meta)
    return meta


def fetch_callibench_ocr_flags(cache_dir: Path, *, offline: bool = False, workers: int = 8) -> dict[str, dict[str, str]]:
    """Fetch author/style/layout flags from CalliBench Full_page_ocr annotations."""
    cache = cache_dir / "callibench_ocr_flags.json"
    if cache.exists():
        return _read_json(cache)
    if offline:
        return {}
    tasks = {
        "Full_page_ocr": fetch_callibench_config_rows(
            cache_dir, "Full_page_ocr", offline=offline, workers=min(4, workers)
        )
    }
    flags = build_callibench_flags_from_tasks(tasks)
    if flags:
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
    chunk_dir = cache_dir / "callitrain" / "default"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    offsets = list(range(0, total, 100))

    def load_or_fetch(off: int) -> list[dict[str, Any]]:
        path = chunk_dir / f"offset_{off:05d}.json"
        if path.exists():
            try:
                cached = _read_json(path)
                if isinstance(cached, list):
                    return cached
            except Exception:  # noqa: BLE001
                pass
        time.sleep(1.0)
        url = f"{DATASETS_SERVER}?dataset={urllib.parse.quote(CALLITRAIN_DATASET)}&config=default&split=train&offset={off}&length=100"
        data = _fetch_json(url, timeout=180, retries=10)
        rows = []
        for i, rr in enumerate(data.get("rows", [])):
            item = dict(rr["row"])
            item["_row_idx"] = int(rr.get("row_idx", off + i))
            rows.append(item)
        if rows:
            _write_json(path, rows)
        return rows

    raw_rows: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(2, max(1, workers))) as ex:
        for off, part in zip(offsets, ex.map(load_or_fetch, offsets)):
            for i, row in enumerate(part):
                item = dict(row)
                item.setdefault("_row_idx", off + i)
                raw_rows.append(item)
    pages = []
    for idx, row in enumerate(raw_rows):
        try:
            lb = json.loads(row.get("label") or "{}")
        except json.JSONDecodeError:
            lb = {}
        pages.append(
            {
                "row": int(row.get("_row_idx", idx)),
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
    fd, tmp_name = tempfile.mkstemp(prefix=f".{cache.name}.", suffix=".tmp", dir=str(cache.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for p in pages:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        os.replace(tmp_name, cache)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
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
            xs = [max(0.0, min(1.0, float(p[0]))) for p in pts]
            ys = [max(0.0, min(1.0, float(p[1]))) for p in pts]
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


CALLIBENCH_ANNOTATION_CONFIGS = ("Author", "Style", "Layout", "Bilingual", "Intent", "Region")


def _normalize_callibench_shapes(
    ann: dict[str, Any], width: int | None, height: int | None
) -> list[dict[str, Any]]:
    """Normalize CalliBench LabelMe-like shapes from pixel coordinates to [0, 1].

    CalliTrain stores normalized coordinates while CalliBench Full_page_ocr annotations use
    image pixel coordinates.  Detect the scale from the points themselves and convert only
    when pixel coordinates are present, keeping builder behavior consistent across datasets.
    """
    raw_shapes = ann.get("shapes") if isinstance(ann, dict) else None
    if not isinstance(raw_shapes, list):
        return []
    is_pixel = False
    for sh in raw_shapes:
        if not isinstance(sh, dict):
            continue
        for pt in sh.get("points") or []:
            if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                continue
            try:
                x, y = float(pt[0]), float(pt[1])
            except (TypeError, ValueError):
                continue
            if abs(x) > 1.5 or abs(y) > 1.5:
                is_pixel = True
                break
        if is_pixel:
            break
    out: list[dict[str, Any]] = []
    for sh in raw_shapes:
        if not isinstance(sh, dict):
            continue
        item = dict(sh)
        pts = sh.get("points")
        if not isinstance(pts, list):
            continue
        if is_pixel:
            if not (width and height):
                continue
            conv: list[list[float]] = []
            ok = True
            for pt in pts:
                if not isinstance(pt, (list, tuple)) or len(pt) < 2:
                    ok = False
                    break
                try:
                    conv.append([float(pt[0]) / float(width), float(pt[1]) / float(height)])
                except (TypeError, ValueError):
                    ok = False
                    break
            if not ok:
                continue
            item["points"] = conv
        out.append(item)
    return out


def _callibench_source_urls(config: str, row_index: int) -> tuple[str, str, str]:
    viewer = (
        f"https://huggingface.co/datasets/{CALLIBENCH_DATASET}/viewer/"
        f"{urllib.parse.quote(config)}/test?row={row_index}"
    )
    file_path = CALLIBENCH_CONFIG_FILES.get(config, "")
    if file_path and "{" not in file_path and "*" not in file_path:
        file_url = f"https://huggingface.co/datasets/{CALLIBENCH_DATASET}/resolve/main/{file_path}"
    else:
        top = file_path.split("/")[0] if file_path else ""
        file_url = (
            f"https://huggingface.co/datasets/{CALLIBENCH_DATASET}/tree/main/{top}"
            if top
            else CALLIBENCH_DATASET_URL
        )
    source_path = (
        f"hf://datasets/{CALLIBENCH_DATASET}#config={config}&split=test"
        f"&row={row_index}&column=image"
    )
    return viewer, file_url, source_path


def build_callibench_records(
    tasks: dict[str, list[dict[str, Any]]],
    bench_meta: dict[str, dict[str, Any]] | None = None,
    hcsu_pairs: dict[str, str] | None = None,
    *,
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert all CalliBench configs into provenance-complete source/char/annotation records.

    - Full_page_ocr rows emit one source record per page + all valid single-CJK character boxes
      (pixel points normalized to [0, 1]) with page-level ground truth text and flags metadata.
    - Author/Style/Layout/Bilingual/Intent/Region rows emit annotation records carrying the
      original question/answer, parsed target, and raw annotation object; they attach to the
      same page source_id when the page also appears in Full_page_ocr.
    """
    records: list[dict[str, Any]] = []
    meta = bench_meta if bench_meta is not None else build_callibench_meta_from_tasks(tasks)
    page_to_source: dict[str, str] = {}
    stub_sources: set[str] = set()
    per_config_annotations: Counter[str] = Counter()
    ocr_chars = 0
    ocr_pages = 0
    ocr_pages_with_chars = 0
    skipped_shapes = 0
    ocr_rows = tasks.get("Full_page_ocr") or []
    for idx, row in enumerate(ocr_rows):
        row_idx = int(row.get("_row_index", idx))
        ann = _parse_json_maybe(row.get("annotation"))
        if not isinstance(ann, dict):
            ann = {}
        page_id = str(row.get("id") or ann.get("imagePath") or "").strip()
        if not page_id:
            continue
        flags = ann.get("flags") if isinstance(ann.get("flags"), dict) else {}
        pm = meta.get(page_id) or {}
        flag_author = _flag_text(flags, "作者")
        flag_style = _flag_text(flags, "字体")
        flag_layout = _flag_text(flags, "布局")
        raw_author = flag_author or str(pm.get("author") or "").strip()
        author = normalize_author(raw_author)
        if author and flag_author:
            author_source = "callibench_ocr_flags"
        elif author and str(pm.get("author") or "").strip():
            author_source = "callibench_annotation"
        else:
            author_source = None
        script_label = flag_style or str(pm.get("style") or "").strip() or None
        script = normalize_script_label(script_label)
        if script and flag_style:
            script_source = "callibench_ocr_flags"
        elif script and str(pm.get("style") or "").strip():
            script_source = "callibench_annotation"
        else:
            script_source = None
        layout = flag_layout or str(pm.get("layout") or "").strip() or None
        if layout and flag_layout:
            layout_source = "callibench_ocr_flags"
        elif layout and str(pm.get("layout") or "").strip():
            layout_source = "callibench_annotation"
        else:
            layout_source = None
        dynasty, dynasty_source = author_dynasty_lookup(author, hcsu_pairs)
        image_cell = row.get("image") if isinstance(row.get("image"), dict) else {}
        width = int(ann.get("imageWidth") or image_cell.get("width") or 0) or None
        height = int(ann.get("imageHeight") or image_cell.get("height") or 0) or None
        source_id = f"callibench:ocr:row:{row_idx}"
        page_to_source[page_id] = source_id
        raw_shapes = ann.get("shapes") if isinstance(ann.get("shapes"), list) else []
        if limit is not None and ocr_chars >= limit:
            norm_shapes: list[dict[str, Any]] = []
        else:
            norm_shapes = _normalize_callibench_shapes(ann, width, height)
        reference = str(ann.get("reference") or row.get("answer") or "")
        viewer, file_url, source_path = _callibench_source_urls("Full_page_ocr", row_idx)
        src, chars = build_source_and_char_records(
            dataset_id=CALLIBENCH_DATASET,
            dataset_url=CALLIBENCH_DATASET_URL,
            source_id=source_id,
            source_kind="page_level_benchmark",
            license_name=CALLIBENCH_LICENSE,
            license_url=CALLIBENCH_LICENSE_URL,
            commercial_use_allowed=True,
            image_url=viewer,
            source_file_url=file_url,
            source_path=source_path,
            image_filename=page_id,
            image_width=width,
            image_height=height,
            work_title=None,
            calligrapher=author,
            dynasty=dynasty,
            script=script,
            script_label=script_label,
            medium=None,
            layout=layout,
            source_row_index=row_idx,
            source_order=row_idx,
            ground_truth_text=reference,
            raw_lines=[],
            shapes=norm_shapes,
        )
        if limit is not None:
            remaining = max(0, limit - ocr_chars)
            if len(chars) > remaining:
                chars = chars[:remaining]
        page_conf = 0.95 if (author_source or script_source) else 0.75
        for c in chars:
            c["calligrapher_source"] = author_source
            c["dynasty_source"] = dynasty_source
            c["script_source"] = script_source
            c["metadata_confidence"] = page_conf
            c["label_image_path"] = ann.get("imagePath")
            if layout:
                c.setdefault("extra", {})["layout"] = layout
            c.setdefault("extra", {})["callibench_config"] = "Full_page_ocr"
            c["extra"]["callibench_page_id"] = page_id
        src["char_count_actual"] = len(chars)
        src["metadata_json"] = {
            "config": "Full_page_ocr",
            "page_id": page_id,
            "flags": flags,
            "reference": reference,
            "imagePath": ann.get("imagePath"),
            "row_index": row_idx,
            "bench_meta": pm,
            "author_source": author_source,
            "script_source": script_source,
            "layout_source": layout_source,
            "dynasty_source": dynasty_source,
            "raw_shape_count": len(raw_shapes),
            "normalized_shape_count": len(norm_shapes),
            "label_image_path": ann.get("imagePath"),
        }
        records.append(src)
        records.extend(chars)
        ocr_pages += 1
        if chars:
            ocr_pages_with_chars += 1
        ocr_chars += len(chars)
        if limit is None:
            skipped_shapes += max(0, len(norm_shapes) - len(chars))

    for cfg in CALLIBENCH_ANNOTATION_CONFIGS:
        rows = tasks.get(cfg) or []
        for idx, row in enumerate(rows):
            row_idx = int(row.get("_row_index", idx))
            ann = _parse_json_maybe(row.get("annotation"))
            if not isinstance(ann, dict):
                ann = {}
            page_id = str(row.get("id") or ann.get("image") or "").strip()
            if not page_id and str(ann.get("imagePath") or "").strip():
                page_id = Path(str(ann["imagePath"])).name
            if not page_id:
                continue
            question = str(row.get("question") or "").strip()
            if not question and isinstance(ann.get("conversations"), list):
                for turn in ann["conversations"]:
                    if isinstance(turn, dict) and turn.get("from") == "human":
                        question = str(turn.get("value") or "").strip()
                        break
            answer_raw = str(row.get("answer") or "")
            if cfg in ("Author", "Style", "Layout"):
                target = parse_choice_answer(question, answer_raw).strip()
            elif cfg == "Region":
                target = str(ann.get("answer") or answer_raw).strip()
            else:
                target = answer_raw.strip()
            viewer, file_url, source_path = _callibench_source_urls(cfg, row_idx)
            source_id = page_to_source.get(page_id)
            if not source_id:
                source_id = f"callibench:page:{page_id}"
                if source_id not in stub_sources:
                    image_cell = row.get("image") if isinstance(row.get("image"), dict) else {}
                    pm = meta.get(page_id) or {}
                    stub_author = normalize_author(str(pm.get("author") or "").strip())
                    stub_script_label = str(pm.get("style") or "").strip() or None
                    stub_layout = str(pm.get("layout") or "").strip() or None
                    stub_dynasty, _ = author_dynasty_lookup(stub_author, hcsu_pairs)
                    stub, _ = build_source_and_char_records(
                        dataset_id=CALLIBENCH_DATASET,
                        dataset_url=CALLIBENCH_DATASET_URL,
                        source_id=source_id,
                        source_kind="page_level_benchmark",
                        license_name=CALLIBENCH_LICENSE,
                        license_url=CALLIBENCH_LICENSE_URL,
                        commercial_use_allowed=True,
                        image_url=viewer,
                        source_file_url=file_url,
                        source_path=source_path,
                        image_filename=page_id,
                        image_width=int(ann.get("imageWidth") or image_cell.get("width") or 0) or None,
                        image_height=int(ann.get("imageHeight") or image_cell.get("height") or 0) or None,
                        work_title=None,
                        calligrapher=stub_author,
                        dynasty=stub_dynasty,
                        script=normalize_script_label(stub_script_label),
                        script_label=stub_script_label,
                        layout=stub_layout,
                        source_row_index=row_idx,
                        source_order=row_idx,
                        shapes=[],
                    )
                    stub["metadata_json"] = {
                        "config": cfg,
                        "page_id": page_id,
                        "stub_from_annotation": True,
                        "bench_meta": pm,
                    }
                    records.append(stub)
                    stub_sources.add(source_id)
            records.append(
                build_annotation_record(
                    dataset_id=CALLIBENCH_DATASET,
                    dataset_url=CALLIBENCH_DATASET_URL,
                    config=cfg,
                    page_id=page_id,
                    source_id=source_id,
                    question=question or None,
                    answer=target or answer_raw,
                    answer_raw=answer_raw,
                    target_label=target,
                    annotation_obj=ann,
                    image_url=viewer,
                    source_file_url=file_url,
                    source_path=source_path,
                    image_filename=page_id,
                    license_name=CALLIBENCH_LICENSE,
                    license_url=CALLIBENCH_LICENSE_URL,
                    commercial_use_allowed=True,
                    row_index=row_idx,
                )
            )
            per_config_annotations[cfg] += 1
    stats = {
        "ocr_pages_registered": ocr_pages,
        "ocr_pages_with_chars": ocr_pages_with_chars,
        "ocr_chars": ocr_chars,
        "skipped_or_filtered_shapes": skipped_shapes,
        "annotation_records": sum(per_config_annotations.values()),
        "annotation_configs": dict(per_config_annotations),
        "pages_with_any_config": len({*page_to_source.keys(), *stub_sources}),
    }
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
    include_callibench: bool = True,
) -> dict[str, Any]:
    """Harvest ``limit`` character records (``None`` = all valid records) and write gzipped JSONL + summary.

    In full mode (``limit=None``) this includes all HCSU, CalliTrain, and CalliBench Full_page_ocr
    character boxes plus every CalliBench VQA/region annotation record. Images are never stored;
    only stable URLs, source paths, row locators and filenames are registered.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive or None (all)")
    cache_dir = cache_dir or (out_path.parent / ".harvest_cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    cb_tasks: dict[str, list[dict[str, Any]]] = {}
    if include_callibench:
        cb_tasks = fetch_callibench_tasks(cache_dir, offline=offline, workers=min(2, max(1, workers)))
        bench_meta = build_callibench_meta_from_tasks(cb_tasks)
        ocr_flags = build_callibench_flags_from_tasks(cb_tasks)
        if bench_meta:
            _write_json(cache_dir / "callibench_meta.json", bench_meta)
        if ocr_flags:
            _write_json(cache_dir / "callibench_ocr_flags.json", ocr_flags)
    else:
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
    ct_chars = sum(1 for r in ct_records if r.get("record_type") == "character")
    remaining_after_ct = None if limit is None else max(0, limit - hcsu_chars - ct_chars)
    cb_stats: dict[str, Any] = {}
    cb_records: list[dict[str, Any]] = []
    if include_callibench:
        cb_records, cb_stats = build_callibench_records(
            cb_tasks, bench_meta, hcsu_pairs, limit=remaining_after_ct
        )
    records = hcsu_records + ct_records + cb_records
    # Enforce global uniqueness and exact cap.
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    char_count = 0
    annotation_count = 0
    for r in records:
        rtype = r.get("record_type")
        if rtype == "source":
            key = "s:" + str(r.get("source_id"))
        elif rtype == "annotation":
            key = "a:" + str(r.get("annotation_id"))
        else:
            key = "c:" + str(r.get("record_id"))
        if key in seen:
            continue
        if rtype == "character":
            if limit is not None and char_count >= limit:
                continue
            char_count += 1
        elif rtype == "annotation":
            annotation_count += 1
        seen.add(key)
        deduped.append(r)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(out_path.parent), prefix=f".{out_path.name}.", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "wb") as fb:
            with gzip.GzipFile(filename="", mode="wb", fileobj=fb, compresslevel=6, mtime=0) as gz:
                for r in deduped:
                    gz.write((json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
        os.replace(tmp_name, out_path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    cb_char_count = sum(1 for r in cb_records if r.get("record_type") == "character")
    summary = {
        "schema_version": "mogu-corpus-harvest-summary/1.0",
        "generated_at": utc_now(),
        "limit": limit,
        "mode": "all" if limit is None else "limited",
        "characters": char_count,
        "annotations": annotation_count,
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
            "CalliTrain": {
                "dataset": CALLITRAIN_DATASET,
                "license": CALLITRAIN_LICENSE,
                "commercial_use_allowed": True,
                "records": ct_chars,
                **ct_stats,
            },
            "CalliBench_OCR_flags": {
                "dataset": CALLIBENCH_DATASET,
                "config": "Full_page_ocr",
                "pages_with_flags": len(ocr_flags),
                "fields": ["author", "style", "layout"],
            },
            "CalliBench": {
                "dataset": CALLIBENCH_DATASET,
                "dataset_url": CALLIBENCH_DATASET_URL,
                "license": CALLIBENCH_LICENSE,
                "license_url": CALLIBENCH_LICENSE_URL,
                "commercial_use_allowed": True,
                "included": bool(include_callibench),
                "records": cb_char_count,
                "configs": {
                    cfg: {
                        "rows": len(rows),
                        "annotations": int(cb_stats.get("annotation_configs", {}).get(cfg, 0)),
                        "source_file": CALLIBENCH_CONFIG_FILES.get(cfg),
                    }
                    for cfg, rows in cb_tasks.items()
                },
                **{k: v for k, v in cb_stats.items() if k != "annotation_configs"},
            },
        },
        "selection_policy": (
            "All HCSU Bei/Tie explicit multi-attribute isolated characters; then CalliTrain "
            "page-level character boxes prioritized (0) pages with CalliBench author/style/layout, "
            "(1) pages with signature-text author heuristic, (2) remaining pages; then CalliBench "
            "Full_page_ocr character boxes and every VQA/region annotation; deterministic seed."
            if limit is not None
            else "FULL mode: include all valid single CJK characters (including supplementary-plane "
            "extensions) from HCSU Bei/Tie annotations, every CalliTrain page, and every CalliBench "
            "Full_page_ocr page; also register all CalliBench Author/Style/Layout/Bilingual/Intent/"
            "Region task annotations with original questions, answers and raw annotation JSON."
        ),
        "coverage": summarize_records(deduped),
        "image_policy": "Images are NOT stored in repo or DB; only URLs/source paths/row locators are registered.",
    }
    if summary_path is not None:
        _write_json(summary_path, summary)
    return summary
