# 页图元数据补全（一图一行）

日期：2026-12-24
范围：`gtang666/CalliTrain` 与 `gtang666/CalliBench` 中 `effective_script=unknown` 的 **7,592 张原始页图**（CalliTrain 5,772、CalliBench 1,820；共 274,602 个字符）。

## 产出

- `os/v2/enrichment/page_metadata_enrichment.csv`：UTF-8 BOM，7,592 行，一图一行。
- `os/v2/enrichment/page_metadata_enrichment.parquet`：同结构列存版。
- `os/v2/enrichment/page_metadata_enrichment.jsonl`：逐行 JSON，便于导入。
- SQLite 表 `corpus_source_enrichment`（主库 `os/v2/index.sqlite`）：保存原始值、补全值、来源、置信度、证据 JSON。
- 高置信补全（作者/朝代/作品名）已同步到 `corpus_sources`、`corpus_characters`、`corpus_stage2.calligrapher`；推测书体和视觉复核书体只保留在补全表，不改写 Stage2 的 `effective_script=unknown`，避免状态不一致。
- `os/v2/enrichment/visual_script_labels.json`：4,159 张原缺书体页图的视觉复核标签映射（`source_id -> script`）。

## 核心覆盖（7,592 张页图）

| 字段 | 补全前 | 补全后（表内） | 说明 |
|---|---:|---:|---|
| 作者 `author` | 2,341 (30.8%) | **7,008 (92.3%)** | 其中 3,612 有明确/词典证据（原有 2,341 + 文本 1,271），3,396 为低置信落款候选 |
| 朝代 `dynasty` | 2,249 (29.6%) | **3,574 (47.1%)** | 原有 2,249；作者-朝代映射 919；纪年线索 406 |
| 书体 `script` | 0 | **7,592 (100%)** | 作者书体弱先验 3,433（`author_script_prior*`）+ 视觉复核 4,159（`visual_review`，置信度 0.6）；不写回主表 |
| 作品名 `work_title` | 0 | **303 (4.0%)** | 仅当 OCR 文本出现 `《...》` 书名号时提取；不凭空补 |
| 版式 `layout` | 222 (2.9%) | 222 (2.9%) | 沿用 CalliBench `layout` 标注 |
| 文本 `ground_truth_text` | 7,592 (100%) | 7,592 (100%) | 原样保留，可直接作为 GT |

作者来源分布：`existing` 2,341、`text_tail_alias` 973、`text_full_name` 200、`text_explicit_suffix_alias` 98、`signature_candidate` 3,396、无候选 584。
书体来源：作者先验 3,433 张（`>=0.8` 567 张、`0.6–0.8` 2,028 张、`0.3–0.6` 838 张），视觉复核 4,159 张（`visual_review`，固定置信度 0.6）。

视觉复核分布（4,159 张）：行书 `running` 3,008、隶书 `clerical` 572、楷书 `kai` 521、篆书 `seal` 42、草书 `cursive` 16。该标签为助手查看 8×8 联系表（每页缩略图 + 原文 `ground_truth_text` 辅助）后的主观快速判定，属弱标注；许多特征不明显的页图保守归为行书，不能与人工/上游标注等价，使用时应按 `script_source=visual_review` 过滤或抽样复核。

## 字段说明

- 标识/溯源：`source_id`, `dataset_id`, `image_filename`, `image_url`, `source_path`, `image_width`, `image_height`, `license`, `commercial_use_allowed`。
- 内容：`char_count`, `unique_char_count`, `char_sequence`, `ground_truth_text`, `line_text`。
- 原始值：`original_calligrapher`, `original_dynasty`, `original_script`, `original_work_title`, `original_layout`。
- 补全值：`author`, `author_source`, `author_confidence`, `author_guess`, `author_guess_confidence`；`dynasty`, `dynasty_source`, `dynasty_confidence`；`work_title`, `work_title_source`, `work_title_confidence`, `work_title_candidates`；`script`, `script_label`, `script_source`, `script_confidence`, `script_prior_total_chars`；`layout`, `layout_source`。
- 质控：`missing_fields`（仍为空的字段列表）、`evidence_json`（匹配位置/别名/支持字符数）、`updated_at`。

## 证据规则

1. **作者**：先在全文匹配既有 440 人书家词典（按长度降序、取最靠后的命中）；再匹配签名尾部与 `某某书/题` 的 2–4 字别名（含人工别名表：`右任→于右任`、`散耳→林散之`、`选堂→饶宗颐`、`大千/张爰→张大千` 等）；未命中则取落款末尾 2–4 字作为 `signature_candidate`，置信度固定 0.35，仅作线索。
2. **朝代**：沿用原字段；否则用作者在库内的朝代分布（众数占比）；再否则从文本中的公元纪年/民国与清代年号线索推断（置信度 0.55–0.65）。
3. **书体**：只使用“已知书体字符按作者聚合”的分布，不训练页图分类器。推断书体保留在补全表，带 `author_script_prior` 来源与支持字符数，供人工/视觉复核后再决定是否入库。
4. **作品名**：只认文本中的 `《...》`，避免把诗句首句误当作品名。
5. **书体视觉复核**：仅在显式书体与作者书体先验均缺失时回退使用；写入 `script_source=visual_review`、置信度 0.6，并在 `evidence_json.script` 记录来源。重复运行不带 `--visual-labels` 时，`collect_page_rows` 会从补全表读取并保留既有 `visual_review` 标签，不会被清空或覆盖作者先验。
6. **别名匹配**：仅用于签名尾部或“某书/题”显式后缀；正文内普通词语不做别名匹配，以降低“关山月”这类诗句词误判。

## 未补齐项与原因

- 584 张页图落款无可解析姓名；4,018 张无可靠朝代；7,289 张文本中无书名号作品名；7,370 张无版式标注。书体字段已通过视觉复核补齐（但为弱标注，见上）。
- 这些页图的原始数据本身不包含相应字段，文本中也没有足够证据；补全表用 `missing_fields` 明示，未用随机值填充。
- 已排查的可选外部渠道：
  - `CalliBench choice/style`（750 行）、`choice/author`（1,194 行）、`choice/layout`（806 行）与本库页图按 `image_filename` 匹配：style 的 606 张全部已在既有书体标注集合中（对 7,592 张未知页图为 0 命中），author 561 张、layout 222 张也已在原字段中，无法新增补全。
  - 集古作 `cha.jiguzuo.com` 单字索引可解析作者/出处，但按字查询返回的是全站该字条目（高频书家如赵孟頫、王羲之出现数百次），无法高置信归因到具体页图；`sfzd.jiguzuo.com` 详情页返回 503。
  - 本地 HOG + LinearSVC 用 2,957 张已标注页图做 5 折交叉验证，准确率仅 36.6%（低于多数类 running 的 50%），不满足作为书体标签使用的质量线，因此未用于补全。
- 如需继续提升覆盖率，建议下一步接入有标注数据的视觉书体分类器（或 VLM 复核 `signature_candidate` 与书体先验），并针对 `signature_candidate` 3,396 条做人工/联网核验；对 `visual_review` 4,159 条建议按书体分层抽样人工复核，若复核一致率达标再考虑写入 `corpus_sources.script` / Stage2 并重跑 Stage1–3。

## 复现

```bash
python scripts/enrich_page_metadata.py \
  --db os/v2/index.sqlite \
  --out-dir os/v2/enrichment \
  --dataset gtang666/CalliTrain --dataset gtang666/CalliBench \
  --visual-labels os/v2/enrichment/visual_script_labels.json \
  --apply
```
`--visual-labels` 仅填补缺失书体，不覆盖显式标签或作者先验；不带该参数重跑也会保留已写入的 `visual_review` 书体。
不带 `--apply` 为只读试算；重复执行不会改变已补全行的来源（保留 `original_*` 快照）。单元测试：`pytest -q tests/test_page_enrichment.py`。
