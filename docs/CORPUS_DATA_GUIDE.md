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

## 7. Stage 0 视觉门禁与 Stage 1 图像特征点（采集语料）

采集层的 390,347 条字符记录只有 bbox/GT/元数据，没有 legacy `strokes/profile` 矢量数据。
为此新增了一条**基于原始图像**的 Stage 0/1 管线（`src/mogu/corpus/stage01.py`），图片本身只放
外部缓存，不进入 git；SQLite 只保存指标、特征 JSON、压缩骨架多段线与来源登记。

```bash
# 1) 拉取原始图片到外部缓存（不入库），并把相对路径/宽高/sha256 登记到 corpus_images
PYTHONPATH=src python -m mogu.cli corpus fetch-images \
  --cache-dir ~/.cache/mogu_corpus_images --workers 32
# 说明：HCSU 的 bei.zip/tie.zip 为 AES 加密包，密码公开写在 HCSU README 中，
# 默认已内置（也可用环境变量 MOGU_HCSU_ZIP_PASSWORD 覆盖）；需安装 .[vision] 中的 pyzipper。
# 压缩包实际目录用短书体名（如“蔡襄-楷/”），注解里可能是“蔡襄-楷书/”；
# fetch-images 会自动按短书体名/异体作者名（如 文徵明/文征明）回退匹配。

# 2) 全量 Stage 0 + Stage 1（按来源页解码一次，处理该页全部单字裁剪）
PYTHONPATH=src python -m mogu.cli corpus stage01 \
  --cache-dir ~/.cache/mogu_corpus_images --workers 2 \
  --out corpus/harvested/stage01_summary.json

# 也可分开运行 / 断点续跑 / 查看统计
PYTHONPATH=src python -m mogu.cli corpus stage0 --cache-dir ~/.cache/mogu_corpus_images --resume
PYTHONPATH=src python -m mogu.cli corpus stage1 --cache-dir ~/.cache/mogu_corpus_images --resume
PYTHONPATH=src python -m mogu.cli corpus stage-summary
```

### Stage 0（`corpus_stage0`）

对每条字符裁剪计算：Otsu + 边界墨迹比例自动判定极性（黑字白纸/白字黑底/黑底朱墨），
墨迹占比、边缘墨迹占比、Laplacian 方差清晰度、对比度、连通域数量/最大连通域占比、
bbox 出界裁切比例；并结合来源元数据（如 HCSU `quality: blurry/clear/missing`）。

- 分级：`A` = PASS（无致命缺陷且无告警，生产准入）；`B` = REVIEW（可作参考，`reference_only=1`）；
  `C` = FAIL（空图/解码失败/严重糊/bbox 越界/墨迹饱和，隔离，不参与生产）。
- 准入：`production_eligible = (grade == "A" and provenance_class in ("authentic","copy_A"))`。
- 来源分类：CalliTrain/CalliBench 页面图 → `authentic`；HCSU `bei` 碑拓 → `authentic`；
  HCSU `tie` 法帖 → `copy_A`（高保真摹刻本）。如后续发现临摹/复制关系，可在
  `corpus_sources.metadata_json` 写 `provenance_class` 覆盖。
- 阈值集中在 `src/mogu/corpus/stage01.py` 的 `THRESHOLDS`，当前基于 320 张 CalliTrain 抽样
  与 HCSU 60 张抽样校准（写作 `stage0-v1`）；每条记录的 `metrics_json` 保留原始指标以便重标定。

### Stage 1（`corpus_stage1`）

对每个可解码裁剪：

1. 将墨迹 tight bbox 等比缩放到 128×128 归一画布中的 `108×108` 内框（短边居中），
   避免形变；对 192px 以上图像先用 INTER_AREA 降采样。
2. OpenCV distanceTransform 得到笔宽场；scikit-image `skeletonize`（缺失时回退 OpenCV
   形态学细化）得到骨架；统计端点/分叉点。
3. 在骨架上用 `cv2.HoughLinesP` 提取并合并共线线段，作为显式 stroke spine（最多 16 条），
   输出 legacy `1.1.0` 字段：`entry_pt / body_samples / turn_pts / exit_pt /
   pressure_envelope / r_left_mean / r_right_mean / chord_angle_deg / arc_chord_ratio`；
   骨架上采样距离场得到压力包络；骨架相对弦的垂距得到 `arch_ratio` / `wobble_rms_px`。
4. 结构层：`ink_bbox`、`optical_centroid`（distance 加权）、`zhonggong_ratio`、
   `aspect_ratio`、`lr_ratio`、`tb_ratio`、`ids_operator`、`component_slots`、
   `benchmark_stroke_count`（读 `os/v2/layer0_structural/chassis_10k.jsonl`）、
   `stroke_count_delta`。
5. 风格层：`kangjian_deg`（主横画中位角，短横回退）、`thick_thin_ratio`（骨架半径 P85/P25）、
   `ligature_rate`（骨架交叉点簇数 / stroke_count）、`corner_pause_index`（分叉处半径/中位半径）、
   `ink_density`、`wavy_strokes_count`、`has_horizontal_stroke`。

输出写入 `corpus_stage1.structural_json`、`style_json`、`stroke_keypoints_z`（zlib 压缩 JSON），
`status` 区分 `ok / no_ink / no_image / image_decode_failed / extract_error`。Stage 1 覆盖全部
可解码记录（含 B/C），`quality_grade` 沿用 Stage 0，便于下游按质量过滤；无图片记录也保留
stub 行，从而 Stage 0/1 与 `corpus_characters` 一一对齐（390,347 行）。

**已知限制（务必向下游标注）**：
- 图像骨架/Hough 得到的是**无书写方向、无笔顺**的几何 spine；`reversed_strokes_count=0`、
  `turn_pts=[]`（直段拟合），`stroke_count` 是图像折线段数而非规范笔顺笔画数，
  `stroke_count_delta` 只能作为相对基准，不应直接当成错笔。
- 行草牵丝与楷书折笔在二值骨架中会粘连，`ligature_rate` 是交叉点簇数 / 骨架折线段数的代理；
  复杂的篆书/草书需要更细的笔画分离模型。
- 现有 Stage 0/1 只是给后续专家/模型提供可复现基线（可重算、可重标定阈值），
  不替代人工审核与后续多模态模型。
