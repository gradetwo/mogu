# Mogu SQLite → Parquet + DuckDB Analytics Lake & 全链路修复说明（2026-12-24）

## 1. 目标与总体架构

SQLite 继续作为**事务型写入与可恢复阶段状态**的 source of truth；新增列式分析湖承载大批量统计、跨表 JOIN 与 Stage 3 读取：

```
SQLite os/v2/index.sqlite  (事务写入 / 断点续跑)
        │
        ├── 导出（DuckDB sqlite_scan 小表 / PyArrow 流式大表，自动选择）
        ▼
os/v2/lake/
  ├── tables/<table>.parquet   # 每张 SQLite 表一个 ZSTD Parquet，原子 tmp→rename
  ├── lake.duckdb              # 持久化 DuckDB views：每张表 + 常用派生视图
  └── manifest.json            # 行数/字节/列/引擎/耗时 + SQLite(含 -wal) 指纹
        │
        ▼
DuckDB 查询 / `corpus stage3 --lake-dir` 自动向量化读取
```

核心模块：`src/mogu/store/analytics.py`

- `export_sqlite_to_parquet(db_path, lake_dir)`：导出 16 张 Mogu 表；每表生成 `<table>.parquet`；最后原子写入 `manifest.json`。
- 引擎自适应：
  - 行数 `< 5000` 的小表：DuckDB `sqlite_scan`（延迟低，0.3–0.7s/表）。
  - 大表：`sqlite3` 顺序游标 + PyArrow 流式 writer（2000 行/批，控制内存）。
  - 实测 `corpus_characters`（390,347 行）：DuckDB `sqlite_scan` 125.8s，而 PyArrow 流式 **10.3s（约 12×）**；最终导出仍统一由 DuckDB 建视图查询。
  - 离线/无法安装 DuckDB sqlite 扩展时自动回退 PyArrow，不影响产物格式。
- 派生视图（`lake.duckdb`）：`corpus_stage2_ok`、`corpus_stage0_eligible`、`glyphs_accepted`、`stage2_by_script`、`stage3_by_script`。
- 新鲜度：`manifest.json` 记录 SQLite 主库 `size/mtime_ns` **以及 `-wal` 文件的 `wal_size/wal_mtime_ns`**；任何写入（包括未 checkpoint 的 WAL 写入）都会使湖标记为 stale，Stage 3 自动回退 SQLite 直到重新导出。
- 内存安全：大 JSON 表（morphology）使用小批次流式写，实测 RSS 约 350MB（4GB 内存主机可完成全量导出）。

### CLI

```bash
# 导出 / 同步全库（默认输出 os/v2/lake）
PYTHONPATH=src python -m mogu.cli corpus lake-export --db os/v2/index.sqlite --lake-dir os/v2/lake

# 查看新鲜度、行数、字节、列
PYTHONPATH=src python -m mogu.cli corpus lake-stats --db os/v2/index.sqlite --lake-dir os/v2/lake --check-fresh

# 直接执行只读分析 SQL（DuckDB + Parquet）
PYTHONPATH=src python -m mogu.cli corpus lake-query \
  --lake-dir os/v2/lake \
  --sql "SELECT COALESCE(script,'unknown') s, COUNT(*) n FROM corpus_stage2_ok GROUP BY 1 ORDER BY n DESC"
```

`corpus stage3 / stage23` 新增 `--lake-dir`（默认：若 `<db_dir>/lake` 新鲜则自动使用）与 `--no-lake`（强制 SQLite）。Stage 3 summary 新增：
- `reader`: `duckdb_parquet` 或 `sqlite`
- `lake`: `{"lake_dir": ..., "reader": "duckdb_parquet"}`
- 读取 `stage2/stage0/morphology` 改为 DuckDB 向量化 JOIN + `json_extract_string`，避免 Python 侧逐行 SQLite JSON 扫描。

## 2. 同步修复的其他全链路问题

| 问题 | 修复 |
|---|---|
| 字体两道 QA 门禁不一致（`pipeline font` 永远 `pending_qa`，`font yanshi-qa` 单独存在） | `run_font_pipeline` 串联 yanshi-fit 结构/能量 QA（可用 `--no-yanshi-qa` 关闭，`--yanshi-qa-fit-bin/--yanshi-qa-limit/--yanshi-qa-workers` 配置）；统一输出 `overall_qa_status` / `raster_status` / `yanshi_qa_status`，VLM pass 不能覆盖 yanshi flagged；manifest、SQLite `fonts.qa_status` 同步更新，`--yanshi-qa-apply` 可将 flagged 字形入人工复核队列。 |
| 草书 `冬/龙` 因 yanshi 笔数先验坍缩为 1 导致 `topology_count_mismatch`（`expected=1/actual=6~7`） | 仅对 running/cursive 且视觉证据达标（`soft_iou/loss/confidence` 均过阈值）时，将笔数先验不一致降级为 advisory（`script_count_prior_relaxed`），保留原始 `raw_topology_count_ok`；正书（kai/clerical/seal）仍严格判失败。真实数据回归：龙 `.837 IoU` 通过并带 advisory；冬 `.776 IoU` 仍因 `low_soft_iou` 合理 flagged。 |
| `select-exemplars` 的 `stroke_roles_covered=0` | L0 chassis 的笔类字段是 `stroke_order_priors`，旧代码只读 `stroke_kinds/strokes`；改为同时读取 `stroke_order_priors` 与 `stroke_roles`，并在 coverage 增加 `*_total` 分母与 `new_stroke_roles`。 |
| Stage 0/1 启动逐 source 执行 17,568 次 `COUNT(*)` | 改为一次 `GROUP BY source_id` 统计；写库批次 500→2000（`flush_batch`），启用 WAL/NORMAL；默认 worker 2→4。 |
| 摘要耗时/进度不可观测 | Stage2 增加顶层 `elapsed_sec` 与 `rows_per_sec`；morphology 增加顶层 `elapsed_sec`/`rows_per_sec`；L1 `build-category --all-scripts` 输出每书体开始/完成耗时与总耗时；L2 `build-style --all-corpus` 增加 `elapsed_sec/masters_per_sec/low_sample_masters/sample_size_tiers`。 |
| L1 observed 支撑偏薄且无告警 | `meta.json` 与 `audit_category_skeleton` 增加 `observed_ratio`（exact 与 support 两种口径）、`chars_with_observed_support`、`mean/max_observed_glyphs` 与低观测 `warnings`（不阻断但纳入发布检查）。 |
| L2 名家小样本无治理标记 | `style_pack.json` 增加 `sample_size_tier`（very_small/small/medium/large）、`low_sample`、`effective_sample_size`、`sample_size`（含阈值与 warnings）；批量摘要按 tier 统计。 |
| `test_stats_and_retrieve.py` 单文件运行循环导入 | `mogu.retrieve.index` 改为在启用 morphology 时惰性导入 `mogu.compose.morphology_prior`，消除 `compose ↔ retrieve` 包初始化环。 |

## 3. 测试与验证

- 新增 `tests/test_analytics_lake_and_fixes.py`：覆盖 Parquet 导出、DuckDB 视图查询、新鲜度（SQLite 修改后 stale）、PyArrow 离线回退、CLI 往返、Stage3 lake helper、exemplar 角色覆盖、草书笔数宽松策略、字体管线串联 yanshi QA 与 `overall_qa_status`。
- 全量 `pytest`：194 passed，2 skipped（`os/v2/runs/pytest_final_20261224.log`）。
- 真实 Stage 3 验证（全量 102,921 eligible rows、五书体）：SQLite reader 540.6s → Parquet+DuckDB lake `reader=duckdb_parquet` **145.9s（约 3.7×）**；期间发现并修复 `init_db()` 在新鲜度判断前打开写连接导致湖被误判 stale 的问题（并补回归测试），最终重导 Stage3 三张变更表后 `fresh=true`。
- 实机全量导出：`os/v2/lake` 共 16 张 Parquet 表、21 个 DuckDB 视图、2,147,611 行、约 2.04GB（ZSTD），总耗时 374.2s；其中 `corpus_stage1` 753MiB、`corpus_stage2` 665MiB、`corpus_morphology` 427MiB；`os/v2/runs/lake_export_20261224.json` 记录逐表行数/字节/耗时，`lake-stats --check-fresh` 返回 `fresh=true`。