"""Per-script canonical skeleton fallback hierarchy.

Priority for non-Kai scripts (and any script when a corpus record exists):

1. ``corpus_canonical`` – L1 category skeleton rows built from real corpus
   observations / corpus-derived component templates, **excluding** rows whose
   strokes were replaced by the legacy MakeMeAHanzi-derived canonical scaffold
   (``evidence.canonical_medians`` present).
2. ``external_font`` – last-resort script-native font skeletons extracted from
   fonts placed under ``registry/reference/script_fonts/<script>/`` (or
   ``$MOGU_SCRIPT_FONTS_DIR/<script>``).  These fill characters absent from the
   corpus and act as structural priors; they are never preferred over a clean
   corpus skeleton.
3. The legacy MakeMeAHanzi-derived canonical fallback in ``font.builder`` is
   only used when neither source above yields a usable glyph.
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import threading
from pathlib import Path
from typing import Any

from mogu.stats.skeleton_quality import skeleton_row_quality_issue

_INDEX_CACHE: dict[str, tuple[float, dict[str, tuple[int, int, int]]]] = {}
_FONT_CACHE: dict[str, Any] = {}

_CACHE_VERSION = "v2"
_DB_CONN_LOCAL = threading.local()


def _disk_cache_dir(os_v2_dir: Path | None) -> Path | None:
    """Persistent cache directory for expensive canonical-row derivations."""
    if os.environ.get("MOGU_CANONICAL_CACHE_DISABLE"):
        return None
    raw = os.environ.get("MOGU_CANONICAL_CACHE_DIR")
    if raw:
        d = Path(raw)
    elif os_v2_dir is not None:
        d = Path(os_v2_dir) / ".cache" / "mogu_canonical_v1"
    else:
        return None
    try:
        d.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return d


def _cache_read(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:  # noqa: BLE001
        return None


def _cache_write(path: Path, payload: Any) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".json")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, ensure_ascii=False, separators=(",", ":"))
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception:  # noqa: BLE001 - cache is best-effort
        pass


def _ro_connection(dbp: Path) -> sqlite3.Connection:
    """Reuse one read-only SQLite connection per (process, db) instead of reconnecting per char."""
    key = (str(dbp), os.getpid())
    cache = getattr(_DB_CONN_LOCAL, "conns", None)
    if cache is None:
        cache = {}
        _DB_CONN_LOCAL.conns = cache
    con = cache.get(key)
    if con is not None:
        return con
    con = sqlite3.connect(f"file:{dbp}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")
        con.execute("PRAGMA cache_size = -65536")
        con.execute("PRAGMA mmap_size = 268435456")
    except Exception:  # noqa: BLE001
        pass
    cache[key] = con
    return con


def _layer1_skeleton_path(layer1_dir: Path, script: str) -> Path:
    return Path(layer1_dir) / str(script).strip().lower() / "skeleton.jsonl"


def _row_priority(row: dict[str, Any]) -> int:
    src = str(row.get("source") or "").strip().lower()
    return {"observed": 3, "mixed": 2, "assembled": 1}.get(src, 0)


def _iter_clean_offsets(path: Path) -> dict[str, tuple[int, int, int]]:
    """Scan skeleton.jsonl once and offset-index rows not overwritten by MMAH."""
    out: dict[str, tuple[int, int, int]] = {}
    with path.open("rb") as fh:
        while True:
            off = fh.tell()
            line = fh.readline()
            if not line:
                break
            try:
                row = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            ch = str(row.get("char") or "")
            if len(ch) != 1:
                continue
            ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
            if isinstance(ev.get("canonical_medians"), dict):
                # Legacy MakeMeAHanzi-derived replacement: not corpus canonical.
                continue
            if not isinstance(row.get("strokes"), list) or not row.get("strokes"):
                continue
            if skeleton_row_quality_issue(row):
                continue
            out[ch] = (off, len(line), _row_priority(row))
    return out


def _clean_index(layer1_dir: Path, script: str) -> dict[str, tuple[int, int, int]]:
    p = _layer1_skeleton_path(layer1_dir, script)
    try:
        st = p.stat()
    except OSError:
        return {}
    mt = st.st_mtime
    key = str(p)
    cached = _INDEX_CACHE.get(key)
    if cached is not None and cached[0] == mt:
        return cached[1]
    sig = f"{int(st.st_mtime_ns)}|{int(st.st_size)}"
    cdir = _disk_cache_dir(Path(layer1_dir))
    cpath = None
    if cdir is not None:
        cpath = cdir / f"clean_idx_{hashlib.md5(key.encode('utf-8')).hexdigest()[:12]}.json"
        doc = _cache_read(cpath)
        if isinstance(doc, dict) and doc.get("sig") == sig and isinstance(doc.get("idx"), dict):
            idx = {str(k): (int(v[0]), int(v[1]), int(v[2])) for k, v in doc["idx"].items()}
            _INDEX_CACHE[key] = (mt, idx)
            return idx
    idx = _iter_clean_offsets(p)
    _INDEX_CACHE[key] = (mt, idx)
    if cpath is not None:
        _cache_write(cpath, {"sig": sig, "idx": {k: [v[0], v[1], v[2]] for k, v in idx.items()}})
    return idx


_CLEAN_CACHE: dict[tuple[str, str, int, int], bool] = {}


def _strokes_simplified_safe(ch: str, script: str, strokes: Any) -> bool:
    """False when a Simplified codepoint carries a Traditional-like skeleton.

    Corpus-majority L1 medians (running/clerical 國/愛/詩) and Traditional-only
    external fonts can be Traditional under a Simplified codepoint.  Seal keeps
    Traditional/pre-Qin forms intentionally.  Require the Simplified canonical
    median to be clearly closer; near-ties are rejected and callers fall through
    to the clean Simplified scaffold.
    """
    sc = str(script or "kai").strip().lower()
    if sc == "seal" or not isinstance(strokes, list) or not strokes:
        return True
    try:
        from mogu.stats.canonical_medians import (
            canonical_simplified_traditional_distances,
            canonical_skeleton_strokes,
            canonical_traditional_variants,
        )
        variants = canonical_traditional_variants(ch)
        if not variants:
            return True
        # Too few segments to judge stroke-count/shape fidelity (and typical of
        # placeholder rows); structural guards handle collapsed glyphs later.
        n = len(strokes)
        if n < 3:
            return True
        # Cheap stroke-count prefilter: Traditional forms of these codepoints
        # almost always add >=2 strokes (國 11 vs 国 8, 詩 13 vs 诗 8, 華 10 vs
        # 华 6, 愛 13 vs 爱 10, 軍 9 vs 军 6).  Only rasterize near counts.
        ns = len(canonical_skeleton_strokes(ch))
        if abs(n - ns) >= 2:
            return False
        d_simp, d_trad = canonical_simplified_traditional_distances(
            ch, strokes, normalize=True, preserve_aspect=False
        )
    except Exception:  # noqa: BLE001
        return True
    if d_simp is None or d_trad is None:
        return True
    return bool(d_trad > d_simp + 0.15)


def corpus_canonical_row(
    ch: str, script: str, layer1_dir: Path | None
) -> dict[str, Any] | None:
    """Return the clean corpus-derived L1 skeleton row for ``ch`` if available."""
    if not ch or len(ch) != 1 or layer1_dir is None:
        return None
    sc = str(script or "kai").strip().lower()
    p = _layer1_skeleton_path(layer1_dir, sc)
    idx = _clean_index(Path(layer1_dir), sc)
    loc = idx.get(ch)
    if not loc:
        return None
    off, length, _prio = loc
    try:
        with p.open("rb") as fh:
            fh.seek(off)
            row = json.loads(fh.read(length))
    except Exception:  # noqa: BLE001
        return None
    ev = row.get("evidence") if isinstance(row.get("evidence"), dict) else {}
    if isinstance(ev.get("canonical_medians"), dict):
        return None
    if skeleton_row_quality_issue(row):
        return None
    # Cache shape validation per (skeleton file, char) so repeated font builds do
    # not re-rasterize the same medians; mtime/size invalidate after a rebuild.
    try:
        st = p.stat()
        ck = (str(p), ch, int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        ck = ("", ch, 0, 0)
    ok = _CLEAN_CACHE.get(ck)
    if ok is None:
        ok = _strokes_simplified_safe(ch, sc, row.get("strokes"))
        if len(_CLEAN_CACHE) > 50000:
            _CLEAN_CACHE.clear()
        _CLEAN_CACHE[ck] = bool(ok)
    if not ok:
        return None
    return row



def _resolve_ir_path(raw: str, os_v2_dir: Path | None) -> Path | None:
    if not raw:
        return None
    p = Path(raw)
    if p.exists():
        return p
    if os_v2_dir is not None:
        # Index dumps made on another machine keep the old absolute prefix;
        # rebase onto the local os_v2 directory using the stable path suffix.
        rp = str(raw).replace("\\", "/")
        for marker in ("/os_v2/", "/corpus/os_v2/"):
            i = rp.find(marker)
            if i >= 0:
                cand = Path(os_v2_dir) / rp[i + len(marker):]
                if cand.exists():
                    return cand
        # Older dumps may store paths relative to glyphs/corpus.
        for marker in ("/glyphs/corpus/",):
            i = rp.find(marker)
            if i >= 0:
                cand = Path(os_v2_dir) / "glyphs" / "corpus" / rp[i + len(marker):]
                if cand.exists():
                    return cand
    return None


def _ir_to_observed_row(ir: dict[str, Any], *, ch: str, script: str, meta: dict[str, Any]) -> dict[str, Any] | None:
    raw_strokes = ir.get("strokes")
    if not isinstance(raw_strokes, list) or not raw_strokes:
        return None
    strokes: list[dict[str, Any]] = []
    for st in raw_strokes:
        if not isinstance(st, dict):
            continue
        pts = st.get("centerline_em") or st.get("centerline_mean_em") or []
        clean: list[list[float]] = []
        for q in pts:
            try:
                clean.append([float(q[0]), float(q[1])])
            except Exception:  # noqa: BLE001
                continue
        if len(clean) < 2:
            continue
        widths = [float(x) for x in (st.get("widths_em") or []) if isinstance(x, (int, float))]
        wm = float(sum(widths) / len(widths)) if widths else float(st.get("width_mean_em") or 60.0)
        strokes.append({
            "index": len(strokes) + 1,
            "kind": str(st.get("kind") or "unknown"),
            "slot": int(st.get("slot") or 0),
            "centerline_mean_em": [[round(x, 2), round(y, 2)] for x, y in clean],
            "width_mean_em": round(max(12.0, min(140.0, wm)), 2),
            "fallback": False,
            "canonical_median": False,
        })
    if not strokes:
        return None
    score = float(meta.get("confidence") or ir.get("quality", {}).get("confidence") or 0.0)
    return {
        "char": ch,
        "script": script,
        "ids": ch,
        "structure_op": "single",
        "components": [{"slot": "single", "radical": ch}],
        "source": "observed_direct",
        "n_observed_glyphs": 1,
        "n_observed_masters": 1,
        "confidence": max(0.5, min(1.0, score)),
        "strokes": strokes,
        "layout": (ir.get("metrics") or {}).get("layout") if isinstance(ir.get("metrics"), dict) else {},
        "evidence": {
            "script_canonical": {
                "origin": "corpus_observed_direct",
                "glyph_id": meta.get("glyph_id"),
                "master_id": meta.get("master_id"),
                "provenance_grade": meta.get("provenance_grade"),
            }
        },
        "builder_version": "script_canonical_observed_direct_v1",
    }


def direct_observed_canonical_row(
    ch: str,
    script: str,
    db_path: Path | None,
    os_v2_dir: Path | None,
) -> dict[str, Any] | None:
    """Recover a corpus canonical skeleton from accepted raw observations.

    Used when the L1 row was overwritten by the legacy MakeMeAHanzi scaffold or
    rejected as Traditional-polluted.  Candidates are filtered for Simplified
    shape safety, then ranked by modal stroke count and Chamfer proximity to the
    Simplified canonical median instead of taking whichever observation happens
    to appear last in the confidence-sorted pool (which could select a broken
    single-master plate such as running 国 with an open outer box).
    """
    if not ch or len(ch) != 1 or db_path is None:
        return None
    sc = str(script or "kai").strip().lower()
    dbp = Path(db_path)
    if not dbp.exists():
        return None
    try:
        st = dbp.stat()
        dsig = f"{int(st.st_mtime_ns)}|{int(st.st_size)}"
    except OSError:
        dsig = "0|0"
    cdir = _disk_cache_dir(os_v2_dir)
    cpath = None
    if cdir is not None:
        cpath = cdir / f"direct_{sc}_{ord(ch):04x}.json"
        doc = _cache_read(cpath)
        if (
            isinstance(doc, dict)
            and doc.get("version") == _CACHE_VERSION
            and doc.get("sig") == dsig
        ):
            return doc.get("row")
    row = _direct_observed_canonical_row_compute(ch, script, db_path, os_v2_dir)
    if cpath is not None:
        _cache_write(cpath, {"version": _CACHE_VERSION, "sig": dsig, "row": row})
    return row


def _direct_observed_canonical_row_compute(
    ch: str,
    script: str,
    db_path: Path | None,
    os_v2_dir: Path | None,
) -> dict[str, Any] | None:
    if not ch or len(ch) != 1 or db_path is None:
        return None
    sc = str(script or "kai").strip().lower()
    dbp = Path(db_path)
    if not dbp.exists():
        return None
    try:
        con = _ro_connection(dbp)
        rows = con.execute(
            "SELECT glyph_id, master_id, provenance_grade, ir_path, confidence "
            "FROM glyphs WHERE char=? AND script=? AND accepted=1 "
            "ORDER BY confidence DESC, master_id ASC LIMIT 40",
            (ch, sc),
        ).fetchall()
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    try:
        from mogu.stats.canonical_medians import (
            canonical_simplified_traditional_distances,
            canonical_skeleton_strokes,
            canonical_traditional_variants,
        )
        variants = canonical_traditional_variants(ch)
        ns = len(canonical_skeleton_strokes(ch))
    except Exception:  # noqa: BLE001
        variants = ()
        ns = 0
    # Max normalized Chamfer distance for a usable single-observation scaffold.
    # A single corpus plate must be *close* to the Simplified canonical shape:
    # loose thresholds admit distorted plates (running 爱 clean candidate 2.46
    # rendered as a 重-like blob) which are worse than the clean script-topology
    # fallback.  Seal is exempt (Traditional/pre-Qin shapes are expected).
    max_ds = {"kai": 1.8, "running": 1.8, "cursive": 1.9, "clerical": 1.8, "seal": 4.0}.get(sc, 1.8)
    candidates: list[tuple[float, int, float, dict[str, Any]]] = []
    counts: dict[int, int] = {}
    for gid, mid, pgrade, ir_path, conf in rows[:40]:
        if str(pgrade or "") in ("synthetic",):
            continue
        p = _resolve_ir_path(str(ir_path or ""), os_v2_dir)
        if p is None:
            continue
        try:
            ir = json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        n = len(ir.get("strokes") or [])
        if n < 2 or n > 32:
            continue
        # Cheap rejection of Traditional-stroke-count plates under Simplified
        # codepoints; exact shape safety is checked below by Chamfer.
        if sc != "seal" and variants and ns and abs(n - ns) >= 2:
            continue
        row = _ir_to_observed_row(
            ir, ch=ch, script=sc,
            meta={
                "glyph_id": gid, "master_id": mid, "provenance_grade": pgrade,
                "confidence": conf,
            },
        )
        if row is None:
            continue
        if sc != "seal":
            try:
                d_simp, d_trad = canonical_simplified_traditional_distances(
                    ch, row.get("strokes"), normalize=True, preserve_aspect=False
                )
            except Exception:  # noqa: BLE001
                continue
            if variants and d_simp is not None and d_trad is not None:
                if d_trad <= d_simp + 0.15:
                    continue
            if d_simp is None or d_simp > max_ds:
                continue
        else:
            # Seal uses pre-Qin / Traditional forms whose distance to the modern
            # Simplified canonical scaffold is meaningless; rank only by
            # consensus stroke count and confidence.
            d_simp = 0.0
        candidates.append((float(d_simp), n, float(conf or 0.0), row))
        counts[n] = counts.get(n, 0) + 1
    if not candidates:
        return None
    # Prefer the consensus stroke count among clean observations, then the
    # observation closest to the Simplified canonical scaffold (confidence is a
    # final tie-breaker), rather than the highest raw confidence plate.
    mode_n = max(counts, key=lambda k: (counts[k], -abs(k - ns) if ns else 0))
    pool = [c for c in candidates if c[1] == mode_n] or candidates
    pool.sort(key=lambda c: (round(c[0], 3), -c[2]))
    return pool[0][3]


def script_font_dirs(script: str, os_v2_dir: Path | None = None) -> list[Path]:
    sc = str(script or "kai").strip().lower()
    repo_root = Path(__file__).resolve().parents[3]
    env = os.environ.get("MOGU_SCRIPT_FONTS_DIR")
    # An explicit environment directory is an override (useful for server-side
    # custom fonts and for isolating tests from the bundled registry fonts).
    if env:
        return [Path(env) / sc]
    dirs: list[Path] = []
    if os_v2_dir is not None:
        dirs.append(Path(os_v2_dir) / "reference" / "script_fonts" / sc)
    dirs.append(repo_root / "registry" / "reference" / "script_fonts" / sc)
    dedup: list[Path] = []
    for d in dirs:
        if d not in dedup:
            dedup.append(d)
    return dedup


def _iter_font_files(script: str, os_v2_dir: Path | None) -> list[Path]:
    files: list[Path] = []
    for d in script_font_dirs(script, os_v2_dir):
        if not d.is_dir():
            continue
        for pat in ("*.ttf", "*.otf", "*.ttc", "*.TTF", "*.OTF", "*.TTC"):
            files.extend(sorted(d.glob(pat)))
    # Preserve discovery/directory priority but dedupe.
    out: list[Path] = []
    seen: set[str] = set()
    for f in files:
        k = str(f.resolve()) if f.exists() else str(f)
        if k not in seen:
            seen.add(k)
            out.append(f)
    return out


def _font_covers(font_path: Path, ch: str) -> int | None:
    """Return fontNumber (0 for single fonts) covering ``ch`` else None."""
    try:
        st = font_path.stat()
        return _font_covers_cached(str(font_path), int(st.st_mtime_ns), int(st.st_size), ch)
    except OSError:
        return _font_covers_cached(str(font_path), 0, 0, ch)


@functools.lru_cache(maxsize=8192)
def _font_covers_cached(path_s: str, mtime_ns: int, size: int, ch: str) -> int | None:
    font_path = Path(path_s)
    try:
        from fontTools.ttLib import TTFont, TTCollection
    except Exception:  # noqa: BLE001
        return None
    try:
        if font_path.suffix.lower() == ".ttc":
            coll = TTCollection(str(font_path), lazy=True)
            for i, font in enumerate(coll.fonts):
                cmap = font.getBestCmap() or {}
                if ord(ch) in cmap:
                    return i
            return None
        font = TTFont(str(font_path), lazy=True, fontNumber=0)
        cmap = font.getBestCmap() or {}
        return 0 if ord(ch) in cmap else None
    except Exception:  # noqa: BLE001
        return None


def _rdp(points: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(points) <= 2:
        return points
    (x1, y1), (x2, y2) = points[0], points[-1]
    dx, dy = x2 - x1, y2 - y1
    den = math.hypot(dx, dy)
    best_i, best_d = 0, -1.0
    for i in range(1, len(points) - 1):
        px, py = points[i]
        d = abs(dy * px - dx * py + x2 * y1 - y2 * x1) / den if den > 1e-9 else math.hypot(px - x1, py - y1)
        if d > best_d:
            best_d, best_i = d, i
    if best_d <= eps:
        return [points[0], points[-1]]
    left = _rdp(points[: best_i + 1], eps)
    right = _rdp(points[best_i:], eps)
    return left[:-1] + right


def _skeleton_paths(mask: Any) -> list[list[tuple[float, float]]]:
    """Trace a binary skeleton into long polylines with straightest continuation.

    Junction-to-junction edge enumeration fragments a 10-stroke glyph into 20+
    pieces; instead, walk from endpoints and continue through junctions along
    the straightest unvisited branch (keeping one stroke per real brush path).
    """
    import numpy as np
    from skimage.morphology import skeletonize

    sk = skeletonize(np.asarray(mask, dtype=bool))
    ys, xs = np.nonzero(sk)
    pts = set(zip(xs.tolist(), ys.tolist()))
    if not pts:
        return []

    def nbrs(p: tuple[int, int]) -> list[tuple[int, int]]:
        x, y = p
        out = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                q = (x + dx, y + dy)
                if q in pts:
                    out.append(q)
        return out

    # Prune short terminal spurs (< 18 px) twice; thick brush strokes produce
    # many 5-15 px skeleton hairs that otherwise inflate the stroke count.
    for _ in range(2):
        deg = {p: len(nbrs(p)) for p in pts}
        remove: set[tuple[int, int]] = set()
        for ep, d in deg.items():
            if d != 1:
                continue
            chain = [ep]
            prev, cur = ep, nbrs(ep)[0]
            while True:
                chain.append(cur)
                if deg.get(cur, 0) != 2:
                    break
                nxt = [q for q in nbrs(cur) if q != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            if len(chain) < 18 and deg.get(chain[-1], 0) >= 3:
                remove.update(chain[:-1])
        if not remove:
            break
        pts -= remove
        if not pts:
            return []

    deg = {p: len(nbrs(p)) for p in pts}
    endpoints = sorted([p for p, d in deg.items() if d == 1])
    junctions = {p for p, d in deg.items() if d >= 3}
    visited_edges: set[frozenset[tuple[int, int]]] = set()
    visited_junction_edges: set[frozenset[tuple[int, int]]] = set()
    paths: list[list[tuple[int, int]]] = []

    def free_nbrs(cur: tuple[int, int], prev: tuple[int, int] | None) -> list[tuple[int, int]]:
        return [
            q for q in nbrs(cur)
            if q != prev and frozenset((cur, q)) not in visited_edges
        ]

    def walk_from(start: tuple[int, int], first: tuple[int, int] | None = None) -> list[tuple[int, int]]:
        chain = [start]
        prev = None
        cur = start
        while True:
            cand = free_nbrs(cur, prev)
            if first is not None and len(chain) == 1 and first in cand:
                cand = [first]
            if not cand:
                break
            if len(cand) > 1 and prev is not None:
                # Straightest continuation through junctions.
                vx, vy = cur[0] - prev[0], cur[1] - prev[1]
                norm = math.hypot(vx, vy) or 1.0
                def score(q: tuple[int, int]) -> float:
                    wx, wy = q[0] - cur[0], q[1] - cur[1]
                    wn = math.hypot(wx, wy) or 1.0
                    return (vx * wx + vy * wy) / (norm * wn)
                cand.sort(key=score, reverse=True)
            nxt = cand[0]
            visited_edges.add(frozenset((cur, nxt)))
            chain.append(nxt)
            prev, cur = cur, nxt
            if deg.get(cur, 0) == 1:
                break
            if len(chain) > 20000:
                break
        return chain

    # First cover paths from endpoints.
    for ep in endpoints:
        while True:
            un = free_nbrs(ep, None)
            if not un:
                break
            chain = walk_from(ep, un[0])
            if len(chain) >= 3:
                paths.append(chain)
    # Then any remaining loops / junction-only cycles.
    for p in sorted(pts):
        while True:
            un = free_nbrs(p, None)
            if not un:
                break
            chain = walk_from(p, un[0])
            if len(chain) >= 4:
                paths.append(chain)
    # Polylines crossing the same junction can share the junction pixel; merge
    # near-duplicate tiny leftovers and keep meaningful paths.
    out: list[list[tuple[float, float]]] = []
    seen_sig: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    for chain in paths:
        sig = (chain[0], chain[-1]) if chain[0] <= chain[-1] else (chain[-1], chain[0])
        if sig in seen_sig and len(chain) < 8:
            continue
        seen_sig.add(sig)
        out.append([(float(x), float(y)) for x, y in chain])
    return out


@functools.lru_cache(maxsize=512)
def _extract_font_strokes(
    font_path_s: str, font_index: int, ch: str, upm: int = 1000
) -> tuple[dict[str, Any], ...] | None:
    """Rasterize one glyph, skeletonize it, and return centerline stroke dicts."""
    try:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont
        from scipy.ndimage import distance_transform_edt
        from mogu.stats.component_templates import infer_stroke_kind
    except Exception:  # noqa: BLE001
        return None
    try:
        size = 1024
        font = ImageFont.truetype(str(font_path_s), size, index=int(font_index))
        box = font.getbbox(ch)
        if not box:
            return None
        pad = 24
        w = max(1, int(box[2] - box[0]) + pad * 2)
        h = max(1, int(box[3] - box[1]) + pad * 2)
        im = Image.new("L", (w, h), 0)
        ImageDraw.Draw(im).text((pad - box[0], pad - box[1]), ch, font=font, fill=255)
        arr = np.asarray(im) > 128
        if arr.sum() < 12:
            return None
        paths = _skeleton_paths(arr)
        if not paths:
            return None
        dt = distance_transform_edt(arr)
        ys, xs = np.nonzero(arr)
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        span = max(x1 - x0, y1 - y0, 1.0)
        scale = 840.0 / span
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        min_len = max(5.0, 0.025 * size)
        out: list[dict[str, Any]] = []
        for path in paths:
            # Remove tiny spurs produced by skeletonization.
            dist = sum(math.hypot(path[i + 1][0] - path[i][0], path[i + 1][1] - path[i][1]) for i in range(len(path) - 1))
            if dist < min_len:
                continue
            simp = _rdp(path, max(1.2, dist * 0.012))
            if len(simp) < 2:
                continue
            pts = [[round(500.0 + (x - cx) * scale, 2), round(500.0 + (y - cy) * scale, 2)] for x, y in simp]
            widths = []
            for x, y in simp:
                xi = max(0, min(w - 1, int(round(x))))
                yi = max(0, min(h - 1, int(round(y))))
                widths.append(float(dt[yi, xi]) * 2.0 * scale)
            wm = max(34.0, min(100.0, float(np.median(widths)) if widths else 64.0))
            out.append({
                "index": len(out) + 1,
                "kind": infer_stroke_kind(pts),
                "slot": 0,
                "centerline_mean_em": pts,
                "width_mean_em": round(wm, 2),
                "fallback": True,
                "canonical_median": False,
                "external_font_skeleton": True,
            })
        return tuple(out) if out else None
    except Exception:  # noqa: BLE001
        return None


def external_font_canonical_row(
    ch: str, script: str, os_v2_dir: Path | None = None
) -> dict[str, Any] | None:
    """Extract a last-resort skeleton from configured script-native fonts."""
    if not ch or len(ch) != 1:
        return None
    sc = str(script or "kai").strip().lower()
    cdir = _disk_cache_dir(os_v2_dir)
    for fp in _iter_font_files(sc, os_v2_dir):
        idx = _font_covers(fp, ch)
        if idx is None:
            continue
        try:
            st = fp.stat()
            sig = (
                f"{fp.resolve()}|{int(st.st_mtime_ns)}|{int(st.st_size)}|{int(idx)}"
                f"|{sc}|{ch}|{_CACHE_VERSION}"
            )
        except OSError:
            sig = f"{fp}|0|0|{int(idx)}|{sc}|{ch}|{_CACHE_VERSION}"
        cpath = None
        if cdir is not None:
            cpath = cdir / f"ext_{sc}_{ord(ch):04x}.json"
            doc = _cache_read(cpath)
            if (
                isinstance(doc, dict)
                and doc.get("version") == _CACHE_VERSION
                and doc.get("sig") == sig
                and isinstance(doc.get("row"), dict)
            ):
                return doc["row"]
        strokes = _extract_font_strokes(str(fp), int(idx), ch)
        if not strokes:
            continue
        row = {
            "char": ch,
            "script": sc,
            "ids": ch,
            "structure_op": "single",
            "components": [{"slot": "single", "radical": ch}],
            "source": "external_font",
            "n_observed_glyphs": 0,
            "n_observed_masters": 0,
            "confidence": 0.42,
            "strokes": [dict(s) for s in strokes],
            "layout": {},
            "evidence": {
                "script_canonical": {
                    "origin": "external_font",
                    "font": fp.name,
                    "font_index": int(idx),
                    "method": "raster_skeleton_medial_axis",
                }
            },
            "builder_version": "script_canonical_external_font_v1",
        }
        if cpath is not None:
            _cache_write(cpath, {"version": _CACHE_VERSION, "sig": sig, "row": row})
        return row
    return None
