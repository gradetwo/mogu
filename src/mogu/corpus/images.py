"""Fetch and cache original corpus images outside the repository.

Only URLs, source locators, sizes and content hashes are persisted (in ``corpus_images``);
image binaries live exclusively under the user-provided cache directory.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import os
import json
import re
import sqlite3
import stat
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import httpx
from PIL import Image

from mogu.store.db import connect, init_db

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
HF_DATASETS: dict[str, dict[str, str]] = {
    "callitrain": {
        "dataset": "gtang666/CalliTrain",
        "config": "default",
        "split": "train",
        "prefix": "callitrain:row:",
    },
    "callibench": {
        "dataset": "gtang666/CalliBench",
        "config": "Full_page_ocr",
        "split": "test",
        "prefix": "callibench:ocr:row:",
    },
}
HCSU_ZIPS = {
    "bei": "https://huggingface.co/datasets/Tongji209/HCSU/resolve/main/bei.zip",
    "tie": "https://huggingface.co/datasets/Tongji209/HCSU/resolve/main/tie.zip",
}
# Public archive password documented in the HCSU dataset README (2026-12-22).
HCSU_ZIP_PASSWORD = "eWZNA9hzJoyMHtQwVh7QnBtN7"
USER_AGENT = "mogu-corpus-stage01/1.0"
_ROW_RE = re.compile(r":row:(\d+)$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _retryable_status(code: int) -> bool:
    return code == 429 or 500 <= code < 600


def _request_json(
    client: httpx.Client,
    url: str,
    params: dict[str, Any] | None = None,
    *,
    retries: int = 6,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, params=params, headers={"User-Agent": USER_AGENT})
            if _retryable_status(resp.status_code):
                wait = float(resp.headers.get("Retry-After") or 0) or min(30.0, 1.5 ** attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(min(20.0, 1.4 ** attempt))
    raise RuntimeError(f"request failed after {retries} tries: {url} params={params}: {last_exc}")


def _fetch_rows_chunk(
    client: httpx.Client,
    dataset_key: str,
    offset: int,
    length: int,
) -> list[dict[str, Any]]:
    spec = HF_DATASETS[dataset_key]
    data = _request_json(
        client,
        HF_ROWS_URL,
        params={
            "dataset": spec["dataset"],
            "config": spec["config"],
            "split": spec["split"],
            "offset": offset,
            "length": length,
        },
    )
    rows = data.get("rows") or []
    out: list[dict[str, Any]] = []
    for i, item in enumerate(rows):
        row_idx = int(item.get("row_idx", offset + i))
        row = item.get("row") or {}
        image = row.get("image") if isinstance(row.get("image"), dict) else {}
        out.append(
            {
                "row_idx": row_idx,
                "src": image.get("src"),
                "width": image.get("width"),
                "height": image.get("height"),
                "filename": row.get("image_filename") or row.get("id"),
            }
        )
    return out


def _fetch_rows_chunk_robust(
    client: httpx.Client,
    dataset_key: str,
    offset: int,
    length: int,
    *,
    min_chunk: int = 25,
) -> list[dict[str, Any]]:
    """Fetch rows in a chunk, splitting into smaller windows if the server times out."""
    try:
        return _fetch_rows_chunk(client, dataset_key, offset, length)
    except Exception:
        if length <= min_chunk:
            raise
        half = max(min_chunk, length // 2)
        out: list[dict[str, Any]] = []
        for sub in range(offset, offset + length, half):
            sub_len = min(half, offset + length - sub)
            out.extend(_fetch_rows_chunk_robust(client, dataset_key, sub, sub_len, min_chunk=min_chunk))
        return out


def _download_bytes(client: httpx.Client, url: str, *, retries: int = 5, timeout: float = 90.0) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = client.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
            if _retryable_status(resp.status_code):
                wait = float(resp.headers.get("Retry-After") or 0) or min(20.0, 1.5 ** attempt)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.content
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < retries:
                time.sleep(min(12.0, 1.2 ** attempt))
    raise RuntimeError(f"image download failed: {url[:120]}: {last_exc}")


def _download_file(client: httpx.Client, url: str, dest: Path, *, retries: int = 5) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with client.stream("GET", url, headers={"User-Agent": USER_AGENT}, timeout=180.0) as resp:
                if _retryable_status(resp.status_code):
                    wait = float(resp.headers.get("Retry-After") or 0) or min(30.0, 1.5 ** attempt)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                total = 0
                with part.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 20):
                        if chunk:
                            fh.write(chunk)
                            total += len(chunk)
            if total <= 0:
                raise RuntimeError("empty download")
            part.replace(dest)
            return total
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            part.unlink(missing_ok=True)
            if attempt + 1 < retries:
                time.sleep(min(20.0, 1.5 ** attempt))
    raise RuntimeError(f"file download failed: {url}: {last_exc}")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _image_size(data: bytes) -> tuple[int, int]:
    with Image.open(io.BytesIO(data)) as im:
        return int(im.width), int(im.height)


def _row_sources(conn: sqlite3.Connection, dataset_key: str) -> dict[int, dict[str, Any]]:
    """Return row_idx -> source row for one HF dataset."""
    spec = HF_DATASETS[dataset_key]
    rows = conn.execute(
        "SELECT source_id, source_row_index, image_filename, source_path FROM corpus_sources WHERE dataset_id = ?",
        (spec["dataset"],),
    ).fetchall()
    out: dict[int, dict[str, Any]] = {}
    for r in rows:
        sid = str(r["source_id"])
        if dataset_key == "callibench" and not sid.startswith("callibench:ocr:row:"):
            # 144 VQA/Region-only pages have no OCR row and no character crops.
            continue
        if not sid.startswith(spec["prefix"]):
            continue
        row_idx = r["source_row_index"]
        if row_idx is None:
            m = _ROW_RE.search(sid)
            row_idx = int(m.group(1)) if m else None
        if row_idx is None:
            continue
        out[int(row_idx)] = {
            "source_id": sid,
            "image_filename": r["image_filename"],
            "source_path": r["source_path"],
        }
    return out


def _atomic_write_bytes(dest: Path, data: bytes) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _existing_ok(conn: sqlite3.Connection, cache_dir: Path) -> dict[str, dict[str, Any]]:
    rows = conn.execute("SELECT * FROM corpus_images WHERE status = 'ok'").fetchall()
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        p = cache_dir / str(r["local_relpath"])
        try:
            st = p.stat()
            if stat.S_ISREG(st.st_mode) and st.st_size > 0:
                out[str(r["source_id"])] = dict(r)
        except OSError:
            continue
    return out


def _upsert_image_row(conn: sqlite3.Connection, row: dict[str, Any]) -> None:
    conn.execute(
        """
        INSERT INTO corpus_images (
          source_id, dataset_id, row_index, image_filename, local_relpath,
          image_width, image_height, file_bytes, sha256, status, fetched_at
        ) VALUES (
          :source_id, :dataset_id, :row_index, :image_filename, :local_relpath,
          :image_width, :image_height, :file_bytes, :sha256, :status, :fetched_at
        )
        ON CONFLICT(source_id) DO UPDATE SET
          dataset_id=excluded.dataset_id, row_index=excluded.row_index,
          image_filename=excluded.image_filename, local_relpath=excluded.local_relpath,
          image_width=excluded.image_width, image_height=excluded.image_height,
          file_bytes=excluded.file_bytes, sha256=excluded.sha256,
          status=excluded.status, fetched_at=excluded.fetched_at
        """,
        row,
    )


def _fetch_hf_dataset(
    conn: sqlite3.Connection,
    cache_dir: Path,
    dataset_key: str,
    *,
    workers: int = 16,
    limit: int | None = None,
    chunk_size: int = 100,
) -> dict[str, Any]:
    spec = HF_DATASETS[dataset_key]
    needed = _row_sources(conn, dataset_key)
    if limit is not None:
        needed = dict(list(sorted(needed.items()))[: int(limit)])
    existing = _existing_ok(conn, cache_dir)
    missing_rows = [idx for idx in sorted(needed) if needed[idx]["source_id"] not in existing]
    stats = {
        "dataset_id": spec["dataset"],
        "needed_sources": len(needed),
        "already_cached": len(needed) - len(missing_rows),
        "downloaded": 0,
        "failed": 0,
        "failures": [],
    }
    if not missing_rows:
        return stats

    img_dir = cache_dir / "images" / dataset_key
    img_dir.mkdir(parents=True, exist_ok=True)
    missing_set = set(missing_rows)
    min_row = min(missing_rows)
    max_row = max(missing_rows)

    limits = httpx.Limits(max_connections=max(8, workers + 4), max_keepalive_connections=workers)
    with httpx.Client(timeout=90.0, follow_redirects=True, limits=limits) as client:
        for start in range(min_row, max_row + 1, chunk_size):
            end = min(start + chunk_size, max_row + 1)
            wanted = sorted(i for i in range(start, end) if i in missing_set)
            if not wanted:
                continue
            try:
                chunk = _fetch_rows_chunk_robust(client, dataset_key, start, end - start)
            except Exception as exc:  # noqa: BLE001
                stats["failed"] += len(wanted)
                stats["failures"].append({"rows": [start, end - 1], "error": str(exc)[:240]})
                continue
            by_row = {int(item["row_idx"]): item for item in chunk}

            def _one(row_idx: int) -> tuple[int, str, dict[str, Any] | None, str | None]:
                source = needed[row_idx]
                sid = source["source_id"]
                item = by_row.get(row_idx)
                src = item.get("src") if item else None
                if not src:
                    return row_idx, sid, None, "missing image src in datasets-server row"
                rel = f"images/{dataset_key}/row_{row_idx:05d}.jpg"
                dest = cache_dir / rel
                try:
                    data = _download_bytes(client, src)
                    try:
                        width, height = _image_size(data)
                    except Exception:
                        # Signed URL occasionally expires while chunk downloads; refresh once.
                        fresh = _fetch_rows_chunk(client, dataset_key, row_idx, 1)
                        fresh_src = fresh[0].get("src") if fresh else None
                        if not fresh_src:
                            raise
                        data = _download_bytes(client, fresh_src)
                        width, height = _image_size(data)
                    _atomic_write_bytes(dest, data)
                    rec = {
                        "source_id": sid,
                        "dataset_id": spec["dataset"],
                        "row_index": row_idx,
                        "image_filename": source.get("image_filename") or (item or {}).get("filename"),
                        "local_relpath": rel,
                        "image_width": width,
                        "image_height": height,
                        "file_bytes": len(data),
                        "sha256": _sha256_bytes(data),
                        "status": "ok",
                        "fetched_at": _utc_now(),
                    }
                    return row_idx, sid, rec, None
                except Exception as exc:  # noqa: BLE001
                    return row_idx, sid, None, f"{type(exc).__name__}: {exc}"[:240]

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                results = list(pool.map(_one, wanted))
            for row_idx, sid, rec, err in results:
                if rec is not None:
                    _upsert_image_row(conn, rec)
                    stats["downloaded"] += 1
                else:
                    stats["failed"] += 1
                    if len(stats["failures"]) < 30:
                        stats["failures"].append({"source_id": sid, "row_index": row_idx, "error": err})
            conn.commit()
    return stats


def _decode_zip_member_name(info: zipfile.ZipInfo) -> str:
    name = info.filename
    if info.flag_bits & 0x800:
        return name
    try:
        raw = name.encode("cp437")
    except Exception:
        return name
    for enc in ("utf-8", "gbk", "gb18030"):
        try:
            return raw.decode(enc)
        except Exception:
            continue
    return name


def _fetch_hcsu(
    conn: sqlite3.Connection,
    cache_dir: Path,
    *,
    limit: int | None = None,
) -> dict[str, Any]:
    rows = conn.execute(
        "SELECT source_id, source_path, image_filename, calligrapher, script_label FROM corpus_sources WHERE dataset_id = 'Tongji209/HCSU' ORDER BY source_id"
    ).fetchall()
    if limit is not None:
        rows = rows[: int(limit)]
    existing = _existing_ok(conn, cache_dir)
    missing = [r for r in rows if str(r["source_id"]) not in existing]
    stats = {
        "dataset_id": "Tongji209/HCSU",
        "needed_sources": len(rows),
        "already_cached": len(rows) - len(missing),
        "downloaded": 0,
        "failed": 0,
        "failures": [],
    }
    if not missing:
        return stats

    zip_dir = cache_dir / "zips"
    zip_dir.mkdir(parents=True, exist_ok=True)
    out_dir = cache_dir / "images" / "hcsu"
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets_needed = {
        str(r["source_id"]).split(":")[1]
        for r in missing
        if str(r["source_id"]).startswith("hcsu:")
    }
    limits = httpx.Limits(max_connections=4, max_keepalive_connections=2)
    with httpx.Client(timeout=120.0, follow_redirects=True, limits=limits) as client:
        for subset in sorted(subsets_needed):
            url = HCSU_ZIPS.get(subset)
            if not url:
                stats["failed"] += sum(1 for r in missing if str(r["source_id"]).startswith(f"hcsu:{subset}:"))
                continue
            zpath = zip_dir / f"{subset}.zip"
            if not zpath.exists() or not zipfile.is_zipfile(zpath):
                try:
                    _download_file(client, url, zpath)
                except Exception as exc:  # noqa: BLE001
                    cnt = sum(1 for r in missing if str(r["source_id"]).startswith(f"hcsu:{subset}:"))
                    stats["failed"] += cnt
                    stats["failures"].append({"subset": subset, "error": str(exc)[:240]})
                    continue
            try:
                with zipfile.ZipFile(zpath) as probe:
                    infos_probe = [i for i in probe.infolist() if not i.is_dir()]
                    needs_password = any((i.flag_bits & 0x1) or i.compress_type == 99 for i in infos_probe)
                if needs_password:
                    import pyzipper  # optional dependency for AES-encrypted dataset archives

                    pw = os.environ.get("MOGU_HCSU_ZIP_PASSWORD") or HCSU_ZIP_PASSWORD
                    pwd = pw.encode("utf-8") if pw else None
                    if pwd is None:
                        raise RuntimeError("HCSU zip is encrypted but no archive password is configured")
                    zf = pyzipper.AESZipFile(zpath)
                    zf.setpassword(pwd)
                else:
                    zf = zipfile.ZipFile(zpath)
            except Exception as exc:  # noqa: BLE001
                cnt = sum(1 for r in missing if str(r["source_id"]).startswith(f"hcsu:{subset}:"))
                stats["failed"] += cnt
                stats["failures"].append({"subset": subset, "error": f"zip open failed: {exc}"[:240]})
                continue
            with zf:
                by_name: dict[str, zipfile.ZipInfo] = {}
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    name = _decode_zip_member_name(info).replace("\\", "/")
                    by_name[name] = info
                short_style = {"楷书": "楷", "行书": "行", "草书": "草", "隶书": "隶", "篆书": "篆"}
                by_filename: dict[str, list[str]] = {}
                for _zname in by_name:
                    by_filename.setdefault(_zname.rsplit("/", 1)[-1], []).append(_zname)
                subset_rows = [r for r in missing if str(r["source_id"]).startswith(f"hcsu:{subset}:")]
                for r in subset_rows:
                    sid = str(r["source_id"])
                    spath = str(r["source_path"] or "")
                    member = spath.split("::", 1)[1] if "::" in spath else spath
                    member = member.replace("\\", "/").lstrip("/")
                    info = by_name.get(member)
                    author = str(r["calligrapher"] or "").strip()
                    filename = str(r["image_filename"] or member.rsplit("/", 1)[-1])
                    script_label = str(r["script_label"] or "").strip()
                    candidates = [member]
                    if author and filename:
                        short = short_style.get(script_label, script_label[:1] if script_label else "")
                        if short:
                            candidates.append(f"{author}-{short}/{filename}")
                        if script_label:
                            candidates.append(f"{author}-{script_label}/{filename}")
                    # Last-resort: the archive may use a short style folder or variant author glyphs
                    # (e.g. annotation 文徵明 vs archive folder 文征明).
                    if info is None:
                        fn_pool = by_filename.get(filename, ()) if filename else ()
                        if author and fn_pool:
                            norm_author = author.replace("徵", "征").replace("範", "范")
                            matches = [name for name in fn_pool if name.startswith(norm_author + "-")]
                            if len(matches) == 1:
                                candidates.append(matches[0])
                        if fn_pool:
                            short = short_style.get(script_label, script_label[:1] if script_label else "")
                            if short:
                                matches = [name for name in fn_pool if name.split("/", 1)[0].endswith("-" + short)]
                                if len(matches) == 1:
                                    candidates.append(matches[0])
                        for cand in candidates:
                            if cand in by_name:
                                info = by_name[cand]
                                break
                    if info is None:
                        stats["failed"] += 1
                        if len(stats["failures"]) < 30:
                            stats["failures"].append({"source_id": sid, "error": f"zip member not found: {member}"})
                        continue
                    rel = f"images/hcsu/{subset}/{sid.split(':')[-1]}.png"
                    dest = cache_dir / rel
                    try:
                        data = zf.read(info)
                        width, height = _image_size(data)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        _atomic_write_bytes(dest, data)
                        rec = {
                            "source_id": sid,
                            "dataset_id": "Tongji209/HCSU",
                            "row_index": int(sid.split(":")[-1]),
                            "image_filename": r["image_filename"],
                            "local_relpath": rel,
                            "image_width": width,
                            "image_height": height,
                            "file_bytes": len(data),
                            "sha256": _sha256_bytes(data),
                            "status": "ok",
                            "fetched_at": _utc_now(),
                        }
                        _upsert_image_row(conn, rec)
                        stats["downloaded"] += 1
                    except Exception as exc:  # noqa: BLE001
                        stats["failed"] += 1
                        if len(stats["failures"]) < 30:
                            stats["failures"].append({"source_id": sid, "error": f"{type(exc).__name__}: {exc}"[:240]})
                conn.commit()
    return stats


def fetch_corpus_images(
    db_path: str | Path,
    cache_dir: str | Path,
    *,
    datasets: Iterable[str] | None = None,
    workers: int = 16,
    limit: int | None = None,
) -> dict[str, Any]:
    """Fetch all original images needed by the harvested corpus into ``cache_dir``.

    Images are never stored in the repository; only the relative cache path and hash are
    recorded in SQLite ``corpus_images``.
    """
    db = Path(db_path)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    init_db(db).close()
    conn = connect(db)
    try:
        selected = list(datasets) if datasets is not None else ["callitrain", "callibench", "hcsu"]
        summary: dict[str, Any] = {
            "schema_version": "mogu-corpus-images/1.0",
            "generated_at": _utc_now(),
            "db_path": str(db),
            "cache_dir": str(cache),
            "datasets": {},
            "downloaded": 0,
            "failed": 0,
        }
        for ds in selected:
            if ds in HF_DATASETS:
                stats = _fetch_hf_dataset(conn, cache, ds, workers=workers, limit=limit)
            elif ds == "hcsu":
                stats = _fetch_hcsu(conn, cache, limit=limit)
            else:
                raise ValueError(f"unknown dataset selector: {ds}")
            summary["datasets"][ds] = stats
            summary["downloaded"] += int(stats["downloaded"])
            summary["failed"] += int(stats["failed"])
        return summary
    finally:
        conn.close()
