# Mogu 外部语料采集与入库指南（metadata-only）

本模块把公开授权的书法/字帖数据集中的**字符文本、字符框、上下文真值文本、作者、朝代、书体（字体风格）、布局与来源许可**抽取为统一 JSONL，并登记到 SQLite；**任何图片二进制都不入库、不进仓库**，只登记可回溯的原始文件 URL / 数据集路径 / 行号 / 图片文件名。

## 1. 当前全量快照（HCSU + CalliTrain + CalliBench 全部有效字符与标注）

- 输出：`corpus/harvested/mogu_corpus_full.jsonl.gz`（gzip JSONL，41MB）
- 摘要：`corpus/harvested/mogu_corpus_full_summary.json`
- 字符记录：**390,347**（CalliTrain 261,734 + CalliBench Full_page_ocr 121,594 + HCSU 7,019）；唯一汉字：**6,451**；来源页面/单字：**17,712**；另有 **5,977** 条 CalliBench VQA/区域标注记录
- HCSU 原始标注 7,020 条，其中 `□` 占位符 1 条按无效字符跳过；CJK 扩展 B 等增补平面生僻字已完整保留（`U+20000+`）。
- CalliTrain 全部 7,357 个页面、全部 261,734 个有效单字框均已纳入。
- CalliBench 全量 7 个 config 均已采集：`Full_page_ocr` 3,192 页（全部 3,192 页均有字符框，共 121,594 个有效单字，21 个非单字/占位 shape 被过滤），以及 `Author` 1,194、`Style` 750、`Layout` 806、`Bilingual` 2,310、`Intent` 191、`Region` 726 条任务标注（合计 5,977 条；对应 3,336 个唯一页面，其中 144 页仅出现在 VQA/Region config 中，保留为无字符框的页面来源登记）。
- CalliBench Full_page_ocr 标注坐标为图像像素坐标，入库时按 `imageWidth/imageHeight` 归一化为 0..1 的 `bbox_norm`，同时保留原始像素 `bbox_px` 与 `polygon_norm`；`ground_truth_text` 取 `annotation.reference`（缺失时回退 `answer`），100% 覆盖。
- 覆盖（全量字符）：bbox 98.20% 仍主要受无框 HCSU 单字影响（CalliTrain 与 CalliBench 有框字符 100% 覆盖）；ground truth 文本 100%；原始图片路径/URL 100%；作者 46.85%；朝代 39.72%；书体/字体风格 17.58%（来源只对部分页面提供显式标注，缺失保持 `null`，不伪造）；可商用许可 98.20%（CalliTrain + CalliBench Apache-2.0），HCSU 7,019 条 CC-BY-NC-4.0 非商用。
- 元数据来源分布：页面显式标注（CalliBench Author/Style/Layout + Full_page_ocr flags）、HCSU 显式作者/朝代/书体、以及 reference 文本签名启发式（带 `calligrapher_source` 低置信度标记）。CalliBench 的异常布尔 flags（某页 `flags` 字段为 `true`）已忽略，不转成字符串 "True"。

命令：

```bash
PYTHONPATH=src python -m mogu.cli corpus harvest --all --import-db \
  --out corpus/harvested/mogu_corpus_full.jsonl.gz \
  --summary corpus/harvested/mogu_corpus_full_summary.json

# 仅重跑已有 CalliTrain + HCSU（跳过 CalliBench）
PYTHONPATH=src python -m mogu.cli corpus harvest --all --skip-callibench --import-db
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
| `callibench:ocr:row:<n>` | `gtang666/CalliBench` — `Full_page_ocr` test（HuggingFace） | Apache-2.0 | 是 | 3,192 页整页字符框（像素坐标归一化）、整页 `reference` 真值与 `flags`（作者/字体/布局）；图片仅登记查看器 URL 与 `full_page_ocr` 原始 parquet 目录路径，不存图片字节 |
| `callibench:page:<filename>`（仅 144 个非 OCR 页面） | `gtang666/CalliBench` — `Author`/`Style`/`Layout`/`Bilingual`/`Intent`/`Region` | Apache-2.0 | 是 | 仅出现在 VQA/Region config、未出现在 Full_page_ocr 的页面来源登记；后续若需要字符框可在页面查看器中按原数据集获取 |
| `hcsu:bei:<n>` / `hcsu:tie:<n>` | `Tongji209/HCSU`（HuggingFace） | CC-BY-NC-4.0 | 否 | 单字图字符与显式 `calligrapher`/`dynasty`/`script_type`/质量/书体描述；原始文件位于 `bei.zip`/`tie.zip` 内部 `作者-书体/字.png` |

CalliTrain 原始 parquet：`https://huggingface.co/datasets/gtang666/CalliTrain/resolve/main/data/train.parquet`，并通过
`source_path = hf://datasets/gtang666/CalliTrain/data/train.parquet#row=<n>&column=image` 定位；同时登记 HF viewer URL。
HCSU 原始 zip：`https://huggingface.co/datasets/Tongji209/HCSU/resolve/main/{bei,tie}.zip`，通过 `source_path = "<subset>.zip::<作者>-<书体>/<filename>"` 定位。
CalliBench 原始文件索引：`full_page_ocr/{easy,medium,hard}/*.parquet`、`choice/{author,style,layout}/*.parquet`、`reasoning/{bilingual/{medium,hard},intent}/*.parquet`、`region-wise/region.parquet`；`source_path = hf://datasets/gtang666/CalliBench#config=<config>&split=test&row=<n>&column=image`，并登记对应 config 的 HF viewer URL。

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

### annotation 记录（`record_type = "annotation"`）
`schema_version=mogu-corpus-annotation/1.0`，保存 CalliBench 的非字符任务标注：
`annotation_id`（sha1 幂等键）, `source_id`, `dataset_id`, `dataset_url`, `config`（`Author`/`Style`/`Layout`/`Bilingual`/`Intent`/`Region`）, `page_id`,
`question`（原始问题或对话 human prompt；Region 无自然语言问题则为空）, `answer`（归一化答案：选择题解析为选项文本，其余为题面答案）, `answer_raw`（原始答案字母/文本）, `target_label`,
`image_url`, `source_file_url`, `source_path`, `image_filename`, `license`, `license_url`, `commercial_use_allowed`, `annotation_json`（完整原始 annotation 对象，含 Region 坐标、Bilingual/Intent 的 `content` 与 conversations）, `source_row_index`, `created_at`。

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

`corpus_sources` 存来源页面/单字文件级登记；`corpus_characters` 存字符级记录；`corpus_annotations` 存 CalliBench 的 VQA/区域/推理任务标注（按 `annotation_id` 幂等 upsert，随 `--replace` 一起清空重建）。所有查询都返回 `image_url/source_path`，不包含图片字节。`--replace` 用于完整快照替换；不带该参数时按主键幂等 upsert。

```bash
# 查看标注数量与 config 分布
PYTHONPATH=src python -m mogu.cli corpus stats

# 查询某 config 的标注记录
PYTHONPATH=src python -m mogu.cli corpus annotations --config Author --limit 5
PYTHONPATH=src python -m mogu.cli corpus annotations --page-id 36462.jpg --limit 10
```

## 6. 测试与复现

- 单测：`tests/test_corpus_harvest.py`（解析、行对齐、元数据优先级、签名启发式、SQLite 幂等/替换、CLI）。
- 离线复现：`--cache-dir /tmp/mogu_corpus_cache --offline`；缓存文件包括 `callibench/<config>/offset_*.json`（7 个 config 的分块原始行）、`callitrain/default/offset_*.json` 与合并的 `callitrain_rows.jsonl`、`callibench_meta.json`、`callibench_ocr_flags.json`、`hcsu_bei_annotations.json`、`hcsu_tie_annotations.json`。
- 采集限流：datasets-server 对 CalliBench 全量请求会触发 HTTP 429，采集器采用分块断点缓存、低并发（默认 2）与带 `Retry-After` 的指数退避，可在中断后直接从缺失分块续跑。
