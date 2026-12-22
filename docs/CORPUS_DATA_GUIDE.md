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

## 8. Stage 2 书体先验优化与 Stage 3 五大书体骨架 / 名家资产（采集语料）

Stage 2/3 继续沿用「原图在外部缓存，特征/统计/资产信息入库」的策略：SQLite 存特征与统计记录，
大体积 JSONL/JSON 导出到已 gitignore 的 `os/v2/layer1_categories/corpus_stage3/` 与
`os/v2/layer2_masters/corpus_stage3/`，不进入 git 补丁。

```bash
# Stage 2：对全部 corpus_stage1 行做书体分流与骨架先验优化（纯 CPU，无需原图）
PYTHONPATH=src python -m mogu.cli corpus stage2 --workers 2 \
  --out corpus/harvested/stage2_summary.json

# Stage 3：读 corpus_stage2 + Stage 0 准入 + Layer-0 chassis，生成 5×10,200 统计骨架库与名家资产
PYTHONPATH=src python -m mogu.cli corpus stage3 \
  --out corpus/harvested/stage3_summary.json

# 一起运行 / 查询统计
PYTHONPATH=src python -m mogu.cli corpus stage23 --workers 2 --quiet
PYTHONPATH=src python -m mogu.cli corpus stage2-summary
PYTHONPATH=src python -m mogu.cli corpus stage3-summary
```

### Stage 2（`corpus_stage2`，`src/mogu/corpus/stage2.py`）

对每条 Stage 1 `ok` 记录（`stroke_keypoints_z` 解压得到最多 16 条骨架 spine）：

1. **书写方向规范化（所有书体）**：按 `stroke_class` 将线段定向到习惯方向——横左→右、竖上→下、
   撇右上→左下、捺左上→右下、提左下→右上、点优先向下；端点反向时同步反转 `body_samples` 与
   `pressure_envelope`，并交换 `r_left_mean/r_right_mean`。Stage 1 已经用 `_normalize_stroke_segment`
   统一过 Hough 线段方向，因此这一步实际翻转计数通常为 0，但仍作为 Stage 2 的显式不变量校验并记录。
2. **楷/隶/篆横竖轴稳定（`orthodox_hv_prior`）**：只对 `heng/shu`、弦长 ≥70（归一化 0..1000 坐标）、
   `arc_chord_ratio <= 1.15` 的候选笔画，按字内同类轴线中位角做**有界阻尼**（多候选因偏差 22%–35%、
   单候选 10%，最大修正 6°/2°）；保留扛肩倾角与篆书弧线，不硬拉平到 0°/90°。
3. **行/草自适应（`running_cursive_adaptive`）**与**未知书体（`unknown_adaptive`）**：只做方向规范化，
   不施加横平竖直先验，保留连笔、弧线与原始几何（未知书体不伪造书体标签）。
4. 输出 `corpus_stage2.strokes_z`（压缩优化后 stroke keypoints）、`structural_json`、`style_json`
   （含 `stage2` 日志）、`prior_log_json`；`status` 透传上游非 ok 状态（如 `stage1_no_ink`）。
   每条记录保留 `direction_fixes / axis_adjusted / axis_jitter_before_deg / axis_jitter_after_deg /
   wobble_before / wobble_after`，便于审计。

### Stage 3（`corpus_stage3` + `corpus_stage3_category_masters` + `corpus_stage3_master_assets`）

输入过滤：默认只使用 `corpus_stage2.status='ok'` 且 `corpus_stage0.production_eligible=1`
（Stage 0 A 级 + authentic/copy_A；`--include-reference` 可放宽到 provenance 合格的全部 A/B row）。
显式书体属于五大类 `kai / running / cursive / clerical / seal` 的行才进入分类统计（SQL 层直接过滤，
避免把数十万条未标注书体的大字段载入内存）；其余准入行用单独 SQL 计数为 `unlabeled_skipped`，不强行归类。
页面均衡权重仅按进入分类统计的行计数。

1. **页面均衡加权**：每个来源页的总权重为 1（`1 / 该页准入字符数`），用加权在线均值/方差聚合
   `aspect_ratio / zhonggong_ratio / kangjian_deg / stroke_count / thick_thin_ratio / ink_density /
   arch_ratio / ligature_rate / wobble_rms_px / stroke_radius / stroke_len`，避免大幅面多字页压过单字页。
2. **书体统计骨架库（`corpus_stage3`，5×10,200 = 51,000 行）**：
   - 对 Layer-0 `chassis_10k.jsonl` 的每个字，按 `script_category` 输出符合
     `schemas/category_statistical_skeleton.schema.json` 的记录（存 `record_json` 并拆出常用列）；
   - 有观测样本的字：`source=observed`（支持数 ≥3 且 ≥2 页）或 `mixed`，按
     `alpha=n/(n+6)` 向书体先验做经验贝叶斯收缩；`component_slots` 用 IDS 槽位先验并随支持度缩小方差；
   - 无观测样本的字：`source=chassis_prior`，使用 chassis 笔画数 × 书体缩放规则与书体宏统计先验，
     `confidence=0.30×书体置信度`，不伪装成观测数据；
   - 导出 `os/v2/layer1_categories/corpus_stage3/<cat>/full_charset.jsonl` 与 `master_skeleton.json`。
3. **书体 master skeleton（`corpus_stage3_category_masters`，5 行）**：每类输出 `macro_metrics`
   （页面均衡均值/方差/工作数/名家数/置信度）、6 类笔画原子统计（`heng/shu/pie/na/dian/ti`：
   角度均值/方差、弦弧比、弦长、半径、12 点压力包络均值/方差）、由 chassis 部件聚合的
   `radical_bank`（前 50）与 `exemplars`（前 32 字）。
4. **名家资产（`corpus_stage3_master_assets`）**：按 `(calligrapher, script_category)` 聚合，
   以 `prior_strength=25` 向书体先验收缩；输出收缩前后宏统计、6 类笔画原子、部件库（前 30）、
   代表字（前 8），每条资产导出到 `os/v2/layer2_masters/corpus_stage3/<cat>/<master_key>.json`。

**Stage 2/3 已知限制**：
- Stage 2 的轴稳定只作用于**直骨架段**；Stage 1 的 `wobble_rms_px` 来自骨架弧率代理，对直线
  Hough 段旋转不改变其几何弧率，因此 `wobble_before == wobble_after`，真实改善体现在
  `axis_jitter_before/after_deg`，不要把它当作曲线去抖模型。
- Stage 3 仍以显式书体标注为准；CalliTrain/CalliBench 大部分页面缺少书体标签（`unlabeled_skipped`），
  因此 `chassis_prior` 占比较高是数据事实，不是生成失败；后续可通过书家标注或视觉分类器补标后重跑。
- 笔画原子统计不含笔顺方向/提按时序（Stage 1 无方向），压力包络是图像距离场沿骨架的相对宽度；
  名家资产是统计先验资产，不是可直接渲染的矢量笔画库。

### 8.1 全量运行结果（mogu@88e03de，2026-12-22）

Stage 2 全量（`--workers 2`，207.23s，0 条处理错误）：
- `corpus_stage2` = 390,347 行，覆盖率 100%：`ok` 390,336，`stage1_no_ink` 11；
- 规则分流：`unknown_adaptive` 321,712，`running_cursive_adaptive` 46,436，`orthodox_hv_prior` 22,188；
- 书体方向不变量校验（`direction_fixes`）0 次翻转（Stage 1 已规范方向）；
- 楷/隶/篆 `orthodox_hv_prior` 实际调整 107,050 条横竖骨架，平均 `axis_jitter`
  **11.2954° → 8.2461°（-27.0%）**；行/草与未知书体不改几何；全体均值 13.2852° → 13.1119°。

Stage 3 全量（59.22s）：
- 准入候选 58,314 行：kai 10,033 / running 24,237 / cursive 16,394 / clerical 4,719 / seal 2,931；
  `unlabeled_skipped` 298,763（CalliTrain/CalliBench 缺显式书体的生产准入行，未伪造归类）；
- 骨架库 51,000 行（5×10,200），全部通过 `category_statistical_skeleton.schema.json` 校验；

| 书体 | glyphs | works | masters | observed/mixed/prior | observed_chars | 分类置信度 |
|---|---:|---:|---:|---|---:|---:|
| kai | 10,033 | 654 | 91 | 928 / 1,525 / 7,747 | 2,518 | 0.95 |
| running | 24,237 | 1,609 | 262 | 1,645 / 1,633 / 6,922 | 3,389 | 0.95 |
| cursive | 16,394 | 1,251 | 167 | 1,325 / 1,464 / 7,411 | 2,842 | 0.95 |
| clerical | 4,719 | 489 | 48 | 487 / 1,087 / 8,626 | 1,608 | 0.949 |
| seal | 2,931 | 234 | 38 | 305 / 904 / 8,991 | 1,223 | 0.923 |

- 名家资产 606 条，覆盖 421 位书家；导出 `layer1_categories/corpus_stage3` 67MB、
  `layer2_masters/corpus_stage3` 7.2MB（均 gitignore，不入补丁）；
- 全量回归：`121 passed, 2 skipped`。

### 8.2 采集语料到骨架/字体的桥接：`corpus ingest-glyphs`

Stage 3 的 `corpus_stage3*` 是统计/资产层，不会直接生成 `glyphs` 表；在跑 L1/L2/TTF 前需要先桥接 Stage 2 笔画为规范 `callig-ir/2.0`：

```bash
PYTHONPATH=src python -m mogu.cli corpus ingest-glyphs \
  --out corpus/harvested/corpus_bridge_summary.json

# 之后可运行完整下游
PYTHONPATH=src python -m mogu.cli stats build-category --all-scripts --full-charset
PYTHONPATH=src python -m mogu.cli stats build-style --all-corpus \
  --out corpus/harvested/master_style_summary.json
PYTHONPATH=src python -m mogu.cli pipeline font --master <master_key> \
  --charset gb2312 --render-only --max-overview-pages 2
```

桥接只读 `corpus_stage2.status='ok'` + `corpus_stage0.production_eligible=1` + 五大书体显式标注的行；把 `strokes_z` 解压为中心线/压力宽度，并把 `copy_A` 映射为 `tracing_copy`。IR 文件写入 gitignored 的 `os/v2/glyphs/corpus/<script>/<record_id>.json`，不进入任何补丁；图片二进制始终只在外部缓存。

### 8.3 全量 Stage2→GlyphIR→L1→L2→字体运行结果（2026-12-22）

- **桥接**：`corpus ingest-glyphs` 扫描全量 58,314 条合格记录，写入 `glyphs` 表 58,314 条、`accepted=1` 58,314 条（此前为 0），失败 0；按书体 kai 10,033 / running 24,237 / cursive 16,394 / clerical 4,719 / seal 2,931；共 611 个 master_id（606 个有书家名家 + 5 个 `unattributed_<script>`）。IR 文件 433MB 位于已 gitignore 的 `os/v2/glyphs/corpus/`。
- **L1 五书体全字集骨架**：`stats build-category --all-scripts --full-charset` 生成 5×10,200 行，`stats audit` 五书体全部 `passed=true`：

| 书体 | 总字 | observed | mixed | assembled | audit |
|---|---:|---:|---:|---:|---|
| kai | 10,200 | 1,399 | 1,054 | 7,747 | passed |
| running | 10,200 | 2,188 | 1,090 | 6,922 | passed |
| cursive | 10,200 | 1,749 | 1,040 | 7,411 | passed |
| clerical | 10,200 | 797 | 777 | 8,626 | passed |
| seal | 10,200 | 565 | 644 | 8,991 | passed |

- **L2 名家风格包**：`stats build-style --all-corpus --shard-count 2` 为全部 606 个 Stage 3 名家资产生成 `os/v2/layer2_masters/<master_key>/style_pack.json`，0 失败。
- **字体编译与栅格 QA**（代表名家，`--render-only --max-overview-pages 2`）：

| 书体 | 名家 | master_key | 编译字/GB2312 覆盖 | 栅格 QA | 备注 |
|---|---|---|---:|---|---|
| kai | 陈荆鸿 | `m_b08e31bc2a41_kai` | 607 / 607 | pass | 隔离 1 个碎片字「烛」后重建通过 |
| running | 启功 | `m_15217f3402f4_running` | 554 / 554 | pass | 修复稀疏字面积下限后失败字形 0 |
| cursive | 于右任 | `m_5ca99953101c_cursive` | 678 / 678 | pass | 0 failed |
| clerical | 胡汉民 | `m_3ed9d9dc9e4a_clerical` | 235 / 235 | pass | 0 failed |
| seal | 孙晓云 | `m_b467b6c0a606_seal` | 108 / 108 | pass | 0 failed |

- **未见字链路**：用新生成的 kai L1/L2 资产执行 `compose unseen --master m_b08e31bc2a41_kai --chars 龘鑫` 成功生成 `style-fit-request/1.0`（每个请求含骨架先验、morphology 36 维、名家画像），`yanshi-fit style-fit` 0.86s 产出 3 个候选（`accepted=null`，符合未验收门禁）。
- **发现问题并修复**：① corpus 平面与 `glyphs`/字体平面无桥接；② 字体 pipeline 默认写死 `kai` 且不把推断书体传入轮廓/形态先验；③ 单个 Hough 碎片化源字（「烛」）导致整个字体发布 failed，现改为小比例结构缺陷自动隔离重建并记录 `quarantined_glyphs`；④ 稀疏合法汉字（如「八」）面积 0.63% 被 1% 下限误拒，下限调整为 0.5%（标点仍 0.2%）。

---

---

## 9. Stage 2B 专家维度形态层（`corpus_morphology` 与 Stage 3 扩展）

针对专家意见补齐旧 Stage 2/3 缺失的动作/章法/墨色维度。新增 `corpus_morphology`
（`src/mogu/corpus/morphology.py`，PK `record_id`）并在 `corpus_stage3` 记录内写入
`morphology_stats`、在书体主骨架与名家资产内写入 `morphology_macro`。

```bash
# Stage 2B：派生笔画动作/拓扑 + 页级字距行距 + 灰度墨色（读外部缓存，不落图片）
PYTHONPATH=src python -m mogu.cli corpus morphology --workers 2 \
  --out corpus/harvested/morphology_summary.json

# 摘要 / 串联运行（stage23 现为 stage2 → morphology → stage3）
PYTHONPATH=src python -m mogu.cli corpus morphology-summary
PYTHONPATH=src python -m mogu.cli corpus stage23 --workers 2 --cache-dir ~/.cache/mogu_corpus_images
```

### 9.1 维度清单（`morphology_json`）

- `stroke_morphology`
  - `stroke_class_distribution`：六类笔画占比与归一化熵；
  - `stroke_class_transitions`：相邻笔画类别转移对（`heng>shu` 等）与转移数；
  - `length_profile`：逐笔弦长、长度占比向量、`length_ratio_cv`、`max_stroke_ratio`、主笔
    `main_stroke`（类别/长度占比/角度/归一化位置/笔序位置）；
  - `entry_exit_profile`：起笔/收笔相对弦角、端部压力比（`tip pressure / stroke median`）、
    尖锋/圆钝/顿笔分类（pointed ≤0.70，swollen ≥1.30）；
  - `pressure_rhythm`：12 点压力包络的峰值位置、峰数、后半/前半升降比、首尾不对称度；
  - `turn_shape`：**连接笔画对转角**（`turn_basis=connected_stroke_pair_junctions`）计数
    （≥20°、≥45°）、最大/平均转角、方折比（≥45°）、圆转比（20°..45°）；另保留段内
    `intra_stroke_turn_count_ge_20 / intra_stroke_max_turn_deg_mean / curvature_deg_per_1000`
    （Stage 2 是 Hough 直段，`turn_pts` 为空，段内转角≈0，所以横折角必须落到连接级）；
  - `connection_topology`：笔画端点/中点最近距离图（阈值 40/1000）、连接对数、平均度、
    孤立笔画比、牵丝长度、连接笔画弦角差（记录 `order_source=hough_spine_order`）；
  - `structural_morphology`：部件槽位面积熵、最大部件面积占比、光学重心偏移
    `centroid_offset_x/y`、IDS 操作符与笔画数差；
  - `stroke_details`：逐笔明细（起收角/端部类型/压力峰/转角/曲率/弧弦比）。
- `page_layout`（来自 `corpus_characters.bbox_norm`，不读图）
  - 单字 `glyph_area_norm / glyph_width_norm / glyph_height_norm`、同列字间距 `char_gap_ratio`、
    字距 `char_pitch_ratio`、列内相对位置；
  - 页级 `line_count / chars_per_line_mean / line_pitch_ratio / line_axis_slope_abs_deg /
    line_axis_sway_norm / page_glyph_size_cv`；默认竖排按列聚类，`line_index` 可用时优先；
  - 无 bbox 的 HCSU 独立字返回 `available=false, reason=no_bbox`，不伪造。
- `ink_tone`（来自外部缓存灰度裁剪图；只读，不落图）
  - `ink_tone_mean/std/p10/p90`、`ink_tone_contrast`（墨迹与背景灰度差）；
  - `flying_white_ratio`：3×3 闭运算补洞面积 / 闭运算后墨迹面积（小孔/飞白代理）；
  - `dry_brush_ratio`：墨迹外轮廓填充内、暗度 < 0.60×p90 的面积占比（枯笔/淡墨代理，
    包含封闭部件内部空白，属轮廓级代理）。
  - 无图/平坦/无墨分别返回 `image_missing / flat_image / no_ink`；Stage 2 非 ok 行只写 stub。

### 9.2 Stage 3 聚合与先验增强

- `corpus_stage3.record_json["morphology_stats"]`：`observed/mixed` 单字对 50 个形态指标按
  页面均衡权重聚合，并以同一 `α=n/(n+6)` 向书体形态先验收缩（`source=shrunk_to_category`
  或 `raw`）；`chassis_prior` 缺字使用书体形态先验（`source=category_prior`）。
- `corpus_stage3_category_masters.payload_json["morphology_macro"]`：五书体形态均值/方差/
  样本数/有效样本数，并随 `master_skeleton.json` 导出。
- `corpus_stage3_master_assets.asset_json["morphology_macro"]`：名家形态原始与向书体先验收缩
  后（`α=n/(n+25)`）的均值/方差，随名家 JSON 导出。

### 9.3 对照专家意见的覆盖情况

| 专家维度 | 落地字段 |
|---|---|
| 笔画类别分布 | `stroke_class_distribution` / `class_*_ratio` |
| 笔顺与连接拓扑 | `stroke_class_transitions`、`connection_topology`（启发式笔序，非真实笔顺） |
| 起收笔习惯 | `entry_exit_profile`、`entry/exit_tip_ratio`、pointed/swollen 分类 |
| 转折方式 | `turn_shape`：连接笔画对 `square_turn_ratio / round_turn_ratio / turn_count_ge_20`；段内 `curvature_deg_per_1000`（Hough 直段下为连接级代理） |
| 提按节奏 | `pressure_rhythm`（峰值位置/峰数/升降比/不对称度） |
| 笔画相对长度与主笔 | `length_profile`、`max_stroke_ratio`、`main_stroke` |
| 部件结构比例 | `structural_morphology` + Stage 3 `component_slots` |
| 重心与倾斜基线 | `centroid_offset_x/y`、Stage 1 `zhonggong/kangjian` |
| 字距/行距/章法 | `page_layout`（字距、字距比、行距比、行轴斜率与摆动） |
| 墨色层次/飞白 | `ink_tone`（灰度暗度分布、flying white、dry brush） |
| 异体/俗字选择 | 仍未做（需跨样本字形聚类，属于下一阶段） |

### 9.4 限制

- 笔序来自 Stage 1 Hough 骨架线段顺序，不是从真迹恢复的真实笔顺；连接图使用端点/中点
  最近距离（阈值 40/1000），对断笔和粘连敏感。
- Stage 2 的笔画是 Hough 拟合直段（`turn_pts=[]`），不能从单段折线测横折；`turn_shape`
  的方折/圆转改为连接笔画对的弦角差代理（≥45° 方折、20°..45° 圆转），只反映连接级
  转角倾向，不等于原迹圆转弧笔的真实曲率；段内曲率单独保留在 `curvature_deg_per_1000`。
- 页级布局假设竖排按列聚类；横排或多栏页面会退化；HCSU 无页级 bbox，相关指标缺失。
- `flying_white_ratio` 只捕小孔，`dry_brush_ratio` 是外轮廓内灰度低阈值占比（会把封闭部件
  内部空白计入），二者是图像代理而非宣纸/拓本物理墨色测量。
- Stage 3 端到端只统计显式五大书体且生产准入的行（58,314）；其余 298,763 未标书体行仍不强行归类。
