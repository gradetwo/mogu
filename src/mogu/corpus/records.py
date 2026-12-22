"""Normalization helpers and stable record construction for harvested calligraphy corpora."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any

# Full CJK ideograph coverage: Unified, Extension A, Compatibility, and supplementary-plane
# extensions B–I / Compatibility Supplement (e.g. rare epigraphic characters U+20000+).
CJK_RE = re.compile(
    r"^["
    r"\u3400-\u4dbf"
    r"\u4e00-\u9fff"
    r"\uf900-\ufaff"
    r"\U00020000-\U0002ee5f"
    r"\U0002f800-\U0002fa1f"
    r"\U00030000-\U000323af"
    r"]$"
)

SCRIPT_STYLE_MAP = {
    "楷书": "kai",
    "楷書": "kai",
    "行书": "running",
    "行書": "running",
    "草书": "cursive",
    "草書": "cursive",
    "隶书": "clerical",
    "隸書": "clerical",
    "篆书": "seal",
    "篆書": "seal",
    "瘦金体": "shoujin",
    "瘦金": "shoujin",
    "甲骨文": "oracle",
    "金文": "bronze",
    "行草": "running",
    "行楷": "kai",
    "魏碑": "kai",
    "楷隶": "clerical",
}

DYNASTY_NORMALIZE = {
    "唐代": "唐",
    "宋代": "宋",
    "元代": "元",
    "明代": "明",
    "清代": "清",
    "晋代": "晋",
    "隋代": "隋",
    "汉代": "汉",
    "秦代": "秦",
    "民国": "民国",
    "近代": "近代",
    "现代": "现代",
    "当代": "当代",
    "三国": "三国",
    "南北朝": "南北朝",
}

AUTHOR_ALIAS_MAP = {
    "孝胥": "郑孝胥",
    "曲园俞樾": "俞樾",
    "王福厂": "王福庵",
    "文征明": "文徵明",
    "鼎芬": "梁鼎芬",
    "遐翁": "叶恭绰",
}

# Dynasty references for well-known authors appearing in CalliTrain/CalliBench but not in HCSU.
# These are lookup hints (source marked as author_reference_lookup), never presented as source annotation.
CURATED_AUTHOR_DYNASTY = {
    # Qing
    "张廷玉": "清", "李鸿章": "清", "曾国藩": "清", "翁同龢": "清", "翁方纲": "清",
    "查士标": "清", "桂馥": "清", "梁同书": "清", "王文治": "清", "刘墉": "清",
    "张照": "清", "王同愈": "清末民国", "王寿彭": "清末民国", "李文田": "清",
    "陆润庠": "清", "陈宝琛": "清末民国", "樊增祥": "清末民国", "王仁堪": "清",
    "江国栋": "清", "潘龄皋": "清末民国", "张之万": "清", "张謇": "清末民国",
    "朱汝珍": "清末民国", "朱益藩": "清末民国", "左宗棠": "清", "胡林翼": "清",
    "沈宝熙": "清", "许乃普": "清", "张伯英": "清末民国", "赵之谦": "清",
    "伊秉绶": "清", "何绍基": "清", "郑板桥": "清", "金农": "清", "邓石如": "清",
    "王铎": "明", "张瑞图": "明", "陈道复": "明", "沈周": "明", "唐寅": "明",
    # Republic / late Qing-early Republic
    "于右任": "民国", "谭延闿": "民国", "谭泽闿": "民国", "胡汉民": "民国",
    "孙文": "民国", "孙科": "民国", "黄兴": "民国", "蔡元培": "民国",
    "胡适": "民国", "康有为": "清末民国", "梁启超": "清末民国", "沈尹默": "民国",
    "白蕉": "民国", "溥儒": "清末民国", "溥伒": "清末民国", "溥侗": "清末民国",
    "袁克文": "民国", "郑孝胥": "清末民国", "徐世昌": "清末民国", "曹锟": "民国",
    "段祺瑞": "民国", "吴佩孚": "民国", "张作霖": "民国", "冯玉祥": "民国",
    "阎锡山": "民国", "黎元洪": "民国", "叶公超": "民国", "叶恭绰": "民国",
    "吴昌硕": "民国", "吴湖帆": "民国", "张大千": "民国", "谢无量": "民国",
    "启功": "现代", "林散之": "现代", "沙孟海": "现代", "赵朴初": "现代",
    "郭沫若": "现代", "舒同": "现代", "欧阳中石": "现代", "沈鹏": "现代",
    "范曾": "当代", "莫言": "当代", "贾平凹": "当代", "金庸": "当代",
    "星云": "当代", "周慧珺": "当代", "孙晓云": "当代", "管峻": "当代",
    "王世襄": "现代", "谢稚柳": "现代", "徐邦达": "现代", "沙孟海": "现代",
    "赖少其": "现代", "刘大为": "当代", "杨之光": "现代", "方召麟": "现代",
    "程十发": "现代", "白雪石": "当代", "黄建南": "当代", "陈永锵": "当代",
    # Additional authors observed in CalliBench Full_page_ocr flags / CalliTrain signatures.
    "陆俨少": "现代", "武中奇": "现代", "梁漱溟": "现代", "刘炳森": "当代",
    "李铎": "当代", "刘海粟": "现代", "陈佩秋": "现代", "郑燮": "清",
    "李可染": "现代", "尉天池": "当代", "梁鼎芬": "清末民国", "董寿平": "现代",
    "钱君匋": "现代", "唐云": "现代", "吴灏": "当代", "韩天衡": "当代",
    "俞樾": "清", "陈立夫": "民国", "弘一": "民国", "王震": "民国",
    "王蘧常": "现代", "夏伊乔": "当代", "石涛": "清", "张伯驹": "现代",
    "杨善深": "当代", "王镛": "当代", "萧娴": "现代", "华世奎": "清末民国",
    "刘春霖": "清末民国", "黎雄才": "现代", "石开": "当代", "高二适": "现代",
    "王冬龄": "当代", "齐白石": "民国", "傅申": "当代", "黄侃": "民国",
    "陈荆鸿": "现代", "赵熙": "清末民国", "康熙": "清", "孙星阁": "当代",
    "费心我": "现代", "贾景德": "民国", "黄永玉": "当代", "阮元": "清",
    "蒲华": "清末民国", "台静农": "现代", "叶恭绰": "民国", "张廷济": "清",
    "冯敏昌": "清", "冯其庸": "当代", "张海": "当代", "王遐举": "现代",
    "黄绮": "现代", "董诰": "清", "郭尚先": "清", "赵少昂": "当代",
    "陆抑非": "现代", "孔德成": "民国", "刘旦宅": "现代",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_author(author: str | None) -> str | None:
    if not author:
        return None
    text = str(author).replace("\u200c", "").replace("\u200d", "").strip()
    if not text:
        return None
    return AUTHOR_ALIAS_MAP.get(text, text)


def normalize_script_label(label: str | None) -> str | None:
    if not label:
        return None
    text = str(label).strip()
    return SCRIPT_STYLE_MAP.get(text, text)


def normalize_dynasty(label: str | None) -> str | None:
    if not label:
        return None
    text = str(label).strip()
    return DYNASTY_NORMALIZE.get(text, text)


def is_single_cjk(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 1 and bool(CJK_RE.match(value))


def sha1_short(*parts: Any, length: int = 24) -> str:
    h = hashlib.sha1()
    for part in parts:
        h.update(str(part).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:length]


def make_record_id(dataset_id: str, source_id: str, shape_index: int, char: str, bbox_norm: list[float]) -> str:
    coords = ",".join(f"{v:.4f}" for v in bbox_norm)
    return sha1_short(dataset_id, source_id, shape_index, char, coords)


def parse_choice_answer(question: str, answer: str) -> str:
    """Resolve an A/B/C/D answer against a question containing ``A: option`` lines."""
    ans = str(answer or "").strip()
    opts: dict[str, str] = {}
    for m in re.finditer(r"([A-D])\s*[:：]\s*([^\n]+)", str(question or ""), re.S):
        val = m.group(2).strip().strip(".。 ")
        if val:
            opts[m.group(1)] = val
    if ans in opts:
        return opts[ans]
    # Some rows already carry the literal option text instead of a letter.
    for val in opts.values():
        if ans and (ans == val or ans in val or val in ans):
            return val
    return ans


def bbox_from_points(points: list[Any], width: int | None = None, height: int | None = None) -> tuple[list[float], list[float], list[list[float]]] | None:
    """Normalize a LabelMe-style bbox/polygon into norm/pixel bbox and norm polygon."""
    if not isinstance(points, list) or len(points) < 2:
        return None
    pts: list[list[float]] = []
    for p in points:
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            return None
        try:
            pts.append([float(p[0]), float(p[1])])
        except (TypeError, ValueError):
            return None
    xs = [min(max(p[0], 0.0), 1.0) for p in pts]
    ys = [min(max(p[1], 0.0), 1.0) for p in pts]
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    if x1 <= x0 or y1 <= y0:
        return None
    bbox_norm = [round(x0, 6), round(y0, 6), round(x1, 6), round(y1, 6)]
    polygon_norm = [[round(x, 6), round(y, 6)] for x, y in zip(xs, ys)]
    bbox_px: list[float] = []
    if width and height:
        bbox_px = [round(x0 * width, 2), round(y0 * height, 2), round(x1 * width, 2), round(y1 * height, 2)]
    return bbox_norm, bbox_px, polygon_norm


def align_labels_to_lines(labels: list[str], raw_lines: list[str]) -> tuple[list[int | None], list[str | None]]:
    """Align ordered single-character labels with raw text lines (CJK-only sequence match)."""
    line_chars: list[list[str]] = [[ch for ch in str(line) if is_single_cjk(ch)] for line in raw_lines or []]
    flat: list[tuple[int, str]] = []
    for li, chars in enumerate(line_chars):
        for ch in chars:
            flat.append((li, ch))
    labels_s = "".join(labels)
    flat_s = "".join(ch for _, ch in flat)
    if labels_s and flat_s:
        pos = flat_s.find(labels_s)
        if pos >= 0:
            chosen = flat[pos:pos + len(labels_s)]
            return [li for li, _ in chosen], ["".join(line_chars[li]) for li, _ in chosen]
        # Tolerant greedy alignment when punctuation / OCR variants break exact equality.
        out_idx: list[int | None] = []
        out_txt: list[str | None] = []
        p = 0
        for ch in labels:
            hit = None
            for q in range(p, len(flat)):
                if flat[q][1] == ch:
                    hit = q
                    break
            if hit is None:
                out_idx.append(None)
                out_txt.append(None)
            else:
                out_idx.append(flat[hit][0])
                out_txt.append("".join(line_chars[flat[hit][0]]))
                p = hit + 1
        return out_idx, out_txt
    return [None] * len(labels), [None] * len(labels)


def author_dynasty_lookup(author: str | None, hcsu_pairs: dict[str, str] | None = None) -> tuple[str | None, str | None]:
    author = normalize_author(author)
    if not author:
        return None, None
    if hcsu_pairs and author in hcsu_pairs:
        return normalize_dynasty(hcsu_pairs[author]), "hcsu_annotation"
    if author in CURATED_AUTHOR_DYNASTY:
        return CURATED_AUTHOR_DYNASTY[author], "author_reference_lookup"
    return None, None


def detect_signature_author(text: str | None, known_authors: list[str]) -> tuple[str | None, float]:
    """Best-effort author detection from signature text; always marked heuristic downstream."""
    if not text:
        return None, 0.0
    text = str(text)
    hits = [a for a in known_authors if a and a in text]
    if not hits:
        return None, 0.0
    # Prefer the longest name; drop shorter matches contained in it.
    hits.sort(key=len, reverse=True)
    longest = hits[0]
    others = [h for h in hits[1:] if h not in longest]
    if others:
        # Ambiguous multi-signature text: still record the longest match but lower confidence.
        return normalize_author(longest), 0.55
    return normalize_author(longest), 0.65


def build_source_and_char_records(
    *,
    dataset_id: str,
    dataset_url: str,
    source_id: str,
    source_kind: str,
    license_name: str,
    license_url: str,
    commercial_use_allowed: bool,
    image_url: str | None,
    source_file_url: str | None,
    source_path: str | None,
    image_filename: str | None,
    image_width: int | None,
    image_height: int | None,
    work_title: str | None,
    calligrapher: str | None,
    dynasty: str | None,
    script: str | None,
    script_label: str | None,
    medium: str | None = None,
    layout: str | None = None,
    source_row_index: int | None = None,
    source_order: int | None = None,
    ground_truth_text: str | None = None,
    raw_lines: list[str] | None = None,
    shapes: list[dict[str, Any]] | None = None,
    extra_char_meta: dict[str, Any] | None = None,
    char_records_in: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Create one source registry record and zero+ character records.

    Supports either LabelMe-style ``shapes`` (page-level dataset) or prebuilt ``char_records_in``
    (isolated-character datasets such as HCSU).
    """
    now = utc_now()
    source: dict[str, Any] = {
        "record_type": "source",
        "schema_version": "mogu-corpus-source/1.0",
        "source_id": source_id,
        "dataset_id": dataset_id,
        "dataset_url": dataset_url,
        "source_kind": source_kind,
        "work_title": work_title,
        "calligrapher": calligrapher,
        "dynasty": dynasty,
        "script": script,
        "script_label": script_label,
        "medium": medium,
        "layout": layout,
        "license": license_name,
        "license_url": license_url,
        "commercial_use_allowed": bool(commercial_use_allowed),
        "image_url": image_url,
        "source_file_url": source_file_url,
        "source_path": source_path,
        "image_filename": image_filename,
        "source_row_index": source_row_index,
        "source_order": source_order,
        "image_width": image_width,
        "image_height": image_height,
        "created_at": now,
    }
    chars: list[dict[str, Any]] = []
    if char_records_in is not None:
        for i, cr in enumerate(char_records_in):
            ch = str(cr.get("char") or "")
            if not is_single_cjk(ch):
                continue
            rec = dict(cr)
            rec.update(
                {
                    "record_type": "character",
                    "schema_version": "mogu-corpus-char/1.0",
                    "record_id": str(cr.get("record_id") or sha1_short(dataset_id, source_id, i, ch)),
                    "source_id": source_id,
                    "dataset_id": dataset_id,
                    "char": ch,
                    "codepoint": f"U+{ord(ch):04X}",
                    "char_index": int(cr.get("char_index", i)),
                    "script": cr.get("script", script),
                    "script_label": cr.get("script_label", script_label),
                    "calligrapher": cr.get("calligrapher", calligrapher),
                    "dynasty": cr.get("dynasty", dynasty),
                    "work_title": cr.get("work_title", work_title),
                    "license": license_name,
                    "commercial_use_allowed": bool(commercial_use_allowed),
                    "image_url": image_url,
                    "source_file_url": source_file_url,
                    "source_path": source_path,
                    "image_filename": image_filename,
                    "image_width": image_width,
                    "image_height": image_height,
                    "created_at": now,
                }
            )
            rec.setdefault("metadata_confidence", 0.9)
            rec.setdefault("extraction_method", "dataset_annotation")
            rec.setdefault("calligrapher_source", "dataset_annotation" if calligrapher else None)
            rec.setdefault("dynasty_source", "dataset_annotation" if dynasty else None)
            rec.setdefault("script_source", "dataset_annotation" if script else None)
            if extra_char_meta:
                rec["extra"] = extra_char_meta
            chars.append(rec)
        source["char_count_actual"] = len(chars)
        return source, chars

    raw_shapes = list(shapes or [])
    prepared: list[tuple[int, dict[str, Any], str, list[float], list[float], list[list[float]]]] = []
    for shape_idx, sh in enumerate(raw_shapes):
        if not isinstance(sh, dict):
            continue
        ch = str(sh.get("label") or "").strip()
        if not is_single_cjk(ch):
            continue
        bbox = bbox_from_points(sh.get("points") or [], image_width, image_height)
        if bbox is None:
            continue
        prepared.append((shape_idx, sh, ch, bbox[0], bbox[1], bbox[2]))
    labels = [p[2] for p in prepared]
    line_indices, line_texts = align_labels_to_lines(labels, raw_lines or [])
    for seq_idx, (shape_idx, sh, ch, bbox_norm, bbox_px, polygon_norm) in enumerate(prepared):
        rec_id = make_record_id(dataset_id, source_id, shape_idx, ch, bbox_norm)
        rec: dict[str, Any] = {
            "record_type": "character",
            "schema_version": "mogu-corpus-char/1.0",
            "record_id": rec_id,
            "source_id": source_id,
            "dataset_id": dataset_id,
            "char": ch,
            "codepoint": f"U+{ord(ch):04X}",
            "char_index": seq_idx,
            "line_index": line_indices[seq_idx],
            "line_text": line_texts[seq_idx],
            "ground_truth_text": ground_truth_text,
            "bbox_norm": bbox_norm,
            "bbox_px": bbox_px,
            "polygon_norm": polygon_norm,
            "col": sh.get("col"),
            "turn": sh.get("turn"),
            "calligrapher": calligrapher,
            "dynasty": dynasty,
            "script": script,
            "script_label": script_label,
            "work_title": work_title,
            "license": license_name,
            "commercial_use_allowed": bool(commercial_use_allowed),
            "image_url": image_url,
            "source_file_url": source_file_url,
            "source_path": source_path,
            "image_filename": image_filename,
            "image_width": image_width,
            "image_height": image_height,
            "metadata_confidence": 0.95 if calligrapher else 0.75,
            "calligrapher_source": "source_annotation" if calligrapher else None,
            "dynasty_source": "author_dynasty_lookup" if dynasty else None,
            "script_source": "source_annotation" if script else None,
            "extraction_method": "labelme_bbox_shapes",
            "raw_shape_json": {"shape_index": shape_idx, "label": ch, "points": sh.get("points")},
            "created_at": now,
        }
        if extra_char_meta:
            rec["extra"] = extra_char_meta
        chars.append(rec)
    source["char_count_actual"] = len(chars)
    return source, chars


def build_annotation_record(
    *,
    dataset_id: str,
    dataset_url: str,
    config: str,
    page_id: str,
    source_id: str | None,
    question: str | None,
    answer: str | None,
    answer_raw: str | None,
    target_label: str | None,
    annotation_obj: Any,
    image_url: str | None,
    source_file_url: str | None,
    source_path: str | None,
    image_filename: str | None,
    license_name: str,
    license_url: str,
    commercial_use_allowed: bool,
    row_index: int | None = None,
) -> dict[str, Any]:
    """Create a non-character benchmark task record (VQA / region / reasoning).

    These records preserve question, raw answer, normalized target and the full original
    annotation object while pointing at the same metadata-only image provenance as the
    corresponding page source record.
    """
    return {
        "record_type": "annotation",
        "schema_version": "mogu-corpus-annotation/1.0",
        "annotation_id": sha1_short("annotation", dataset_id, config, row_index, page_id, question, answer_raw),
        "source_id": source_id,
        "dataset_id": dataset_id,
        "dataset_url": dataset_url,
        "config": config,
        "page_id": page_id,
        "question": question or None,
        "answer": answer or None,
        "answer_raw": answer_raw or None,
        "target_label": target_label or None,
        "annotation_json": annotation_obj,
        "image_url": image_url,
        "source_file_url": source_file_url,
        "source_path": source_path,
        "image_filename": image_filename,
        "license": license_name,
        "license_url": license_url,
        "commercial_use_allowed": bool(commercial_use_allowed),
        "source_row_index": row_index,
        "created_at": utc_now(),
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    from collections import Counter

    chars = [
        r for r in records
        if r.get("record_type") == "character" or (r.get("record_type") is None and "char" in r)
    ]
    annots = [r for r in records if r.get("record_type") == "annotation"]
    sources = {r.get("source_id") for r in records if r.get("source_id")}
    return {
        "character_records": len(chars),
        "source_records": len(sources),
        "annotation_records": len(annots),
        "annotation_configs": dict(Counter(str(r.get("config")) for r in annots)),
        "unique_chars": len({r.get("char") for r in chars}),
        "datasets": dict(Counter(str(r.get("dataset_id")) for r in chars)),
        "licenses": dict(Counter(str(r.get("license")) for r in chars)),
        "commercial_use_allowed": dict(Counter(bool(r.get("commercial_use_allowed")) for r in chars)),
        "scripts": dict(Counter(str(r.get("script") or "unknown") for r in chars)),
        "dynasties": dict(Counter(str(r.get("dynasty") or "unknown") for r in chars)),
        "top_calligraphers": [[str(k), int(v)] for k, v in Counter(str(r.get("calligrapher") or "unknown") for r in chars).most_common(30)],
        "calligrapher_coverage": round(sum(1 for r in chars if r.get("calligrapher")) / max(1, len(chars)), 4),
        "dynasty_coverage": round(sum(1 for r in chars if r.get("dynasty")) / max(1, len(chars)), 4),
        "script_coverage": round(sum(1 for r in chars if r.get("script")) / max(1, len(chars)), 4),
        "bbox_coverage": round(sum(1 for r in chars if r.get("bbox_norm")) / max(1, len(chars)), 4),
        "image_reference_coverage": round(sum(1 for r in chars if r.get("source_file_url") or r.get("image_url")) / max(1, len(chars)), 4),
        "bytes_jsonl_uncompressed_est": sum(len(json.dumps(r, ensure_ascii=False)) + 1 for r in records),
    }
