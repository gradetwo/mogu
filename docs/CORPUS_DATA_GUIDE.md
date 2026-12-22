# Mogu 外部语料采集与入库指南（metadata-only）

本模块把公开授权的书法/字帖数据集中的**字符文本、字符框、上下文真值文本、作者、朝代、书体（字体风格）、布局与来源许可**抽取为统一 JSONL，并登记到 SQLite；**任何图片二进制都不入库、不进仓库**，只登记可回溯的原始文件 URL / 数据集路径 / 行号 / 图片文件名。

## 1. 当前全量快照（CalliTrain + HCSU 全部有效字符）

- 输出：`corpus/harvested/mogu_corpus_full.jsonl.gz`（gzip JSONL，27.5MB）
- 摘要：`corpus/harvested/mogu_corpus_full_summary.json`
- 字符记录：**268,753**（CalliTrain 261,734 + HCSU 7,019）；唯一汉字：**5,310**；来源页面/单字：14,376
- HCSU 原始标注 7,020 条，其中 `□` 占位符 1 条按无效字符跳过；CJK 扩展 B 等增补平面生僻字已完整保留（`U+20000+`）。
- CalliTrain 全部 7,357 个页面、全部 261,734 个有效单字框均已纳入。
- 覆盖：ground truth 文本 100%；原始图片路径/URL 100%；bbox 97.39%（HCSU 单字图无框）；作者 44.54%；朝代 40.11%；书体/字体风格 9.43%（来源只对部分页面提供显式标注，缺失保持 `null`，不伪造）；可商用许可 97.39%（CalliTrain Apache-2.0），HCSU 7,019 条 CC-BY-NC-4.0 非商用。
- 元数据来源分布：页面显式标注（CalliBench Author/Style/Layout + Full_page_ocr flags）、HCSU 显式作者/朝代/书体、以及 reference 文本签名启发式（带 `calligrapher_source` 低置信度标记）。

命令：

```bash
PYTHONPATH=src python -m mogu.cli corpus harvest --all --import-db \
  --out corpus/harvested/mogu_corpus_full.jsonl.gz \
  --summary corpus/harvested/mogu_corpus_full_summary.json
```

## 1b. 早期 100k 快照

- 输出：`corpus/harvested/mogu_corpus_100k.jsonl.gz`（gzip JSONL，每行一条 source 或 character 记录）
- 摘要：`corpus/harvested/mogu_corpus_100k_summary.json`
- SQLite 表：`corpus_sources`、`corpus_characters`（配置中的 `os/v2/index.sqlite`，数据库文件不入库）
- 字符记录数：**100,000**
- 唯一汉字：**4,504**
- 来源页面/单字：9,724 sources
- 覆盖：
  - ground truth 文本：100%
  - 原始图片获取路径/URL：100%（不存图片）
  - bbox：92.99%（CalliTrain 页面字符框；HCSU 为单字图无框）
  - 作者：98.66%
  - 朝代：88.07%
  - 书体（字体风格）：25.33%（其余来源未提供 page-level 字体标签，保持 `null`，不伪造）
  - 可商用许可记录：92,993 条（CalliTrain, Apache-2.0）；非商用许可：7,007 条（HCSU, CC-BY-NC-4.0）

## 2. 数据来源与许可

| source_id 前缀 | 数据集 | 许可 | 可商用 | 抽取内容 |
|---|---|---|---|---|
| `callitrain:row:<n>` | `gtang666/CalliTrain`（HuggingFace，CalliBench/CalliTrain 项目） | Apache-2.0 | 是 | 页面图片引用、LabelMe 单字框/多边形、整页 OCR reference 真值、行级文本对齐；页面作者/书体/布局来自 CalliBench `Author`/`Style`/`Layout` 子集与 `Full_page_ocr` 的 `flags`；缺作者时用签名文本启发式（记录 `calligrapher_source=signature_text_heuristic` 且降低置信度） |
| `hcsu:bei:<n>` / `hcsu:tie:<n>` | `Tongji209/HCSU`（HuggingFace） | CC-BY-NC-4.0 | 否 | 单字图字符与显式 `calligrapher`/`dynasty`/`script_type`/质量/书体描述；原始文件位于 `bei.zip`/`tie.zip` 内部 `作者-书体/字.png` |

CalliTrain 原始 parquet：`https://huggingface.co/datasets/gtang666/CalliTrain/resolve/main/data/train.parquet`，并通过
`source_path = hf://datasets/gtang666/CalliTrain/data/train.parquet#row=<n>&column=image` 定位；同时登记 HF viewer URL。
HCSU 原始 zip：`https://huggingface.co/datasets/Tongji209/HCSU/resolve/main/{bei,tie}.zip`，通过 `source_path = "<subset>.zip::<作者>-<书体>/<filename>"` 定位。

> 采集脚本仅调用 HuggingFace datasets-server / 原始文件索引，不下载或落盘任何图片。需要本地图片时按 `source_file_url + source_path` 自行拉取并校验许可。

## 3. JSONL 记录结构

### source 记录（`record_type = "source"`）
`schema_version=mogu-corpus-source/1.0`，包含：
`source_id`, `dataset_id`, `dataset_url`, `source_kind`, `work_title`, `calligrapher`, `dynasty`,
`script`, `script_label`, `medium`, `layout`, `license`, `license_url`, `commercial_use_allowed`,
`image_url`, `source_file_url`, `source_path`, `image_filename`, `source_row_index`, `source_order`,
`image_width`, `image_height`, `char_count_actual`, `metadata_json`, `created_at`。

### character 记录（`record_type = "character"`）
`schema_version=mogu-corpus-char/1.0`，核心字段：
- `record_id`：`sha1(dataset|source|shape_idx|char|bbox)[:24]`，幂等去重键
- `source_id`, `dataset_id`, `char`, `codepoint`（如 `U+6C38`）, `char_index`
- `line_index`, `line_text`, `ground_truth_text`（整页/上下文真值，可直接用于 OCR/字形评测）
- `bbox_norm`（[x0,y0,x1,y1]，0..1）, `bbox_px`, `polygon_norm`
- `col`, `turn`（标注中的栏/转序位）
- `script`（canonical：kai/running/cursive/clerical/seal 等）, `script_label`（原始字体/书体标签，如“楷书/行书/魏碑”）
- `calligrapher`, `dynasty`, `work_title`
- `license`, `commercial_use_allowed`, `image_url`, `source_file_url`, `source_path`, `image_filename`, `image_width`, `image_height`
- `metadata_confidence`, `calligrapher_source`, `dynasty_source`, `script_source`, `extraction_method`
- `raw_shape_json`（原始 shape）、`extra`（HCSU 质量/书体描述等）

`calligrapher_source` 可能取值：`callibench_annotation` / `callibench_ocr_flags` /`signature_text_heuristic` / `source_annotation` / `null`；
`dynasty_source` 可能取值：`hcsu_annotation` / `author_reference_lookup`；没有可靠依据时保持 `null`，不伪造。

## 4. 选择策略

1. 先纳入 HCSU Bei/Tie 的 7,007 个带显式作者/朝代/书体/质量标注的孤立字符样本。
2. 从 CalliTrain 7,357 个页面中按元数据优先级选择补齐至 100,000：
   - priority 0：页面有 CalliBench `Author`/`Style`/`Layout` 或 `Full_page_ocr flags` 显式标注；
   - priority 1：reference 文本匹配到已知作者签名（启发式，带低置信度与来源标记）；
   - priority 2：其余页面。
3. 每个 priority 桶内用固定 `seed=2026` 做确定性打乱；每条页面记录包含该页所有有效单字框（超过上限时截断），最终精确截断到 100,000 字并全局去重。

## 5. SQLite 入库与查询

```bash
# 采集 + 入库（替换 corpus 表，防止旧快照残留）
PYTHONPATH=src python -m mogu.cli corpus harvest \
  --out corpus/harvested/mogu_corpus_100k.jsonl.gz --limit 100000 --import-db

# 仅导入已有 JSONL(.gz)
PYTHONPATH=src python -m mogu.cli corpus import \
  --path corpus/harvested/mogu_corpus_100k.jsonl.gz --replace

PYTHONPATH=src python -m mogu.cli corpus stats
PYTHONPATH=src python -m mogu.cli corpus query --char 永 --commercial-only --limit 5
```

`corpus_sources` 存来源页面/单字文件级登记；`corpus_characters` 存 100k 字符级记录。所有查询都返回 `image_url/source_path`，不包含图片字节。`--replace` 用于完整快照替换；不带该参数时按 `record_id` 幂等 upsert。

## 6. 测试与复现

- 单测：`tests/test_corpus_harvest.py`（解析、行对齐、元数据优先级、签名启发式、SQLite 幂等/替换、CLI）。
- 离线复现：`--cache-dir /tmp/mogu_corpus_cache --offline`；缓存文件包括 `callitrain_rows.jsonl`、`callibench_meta.json`、`callibench_ocr_flags.json`、`hcsu_bei_annotations.json`、`hcsu_tie_annotations.json`。
