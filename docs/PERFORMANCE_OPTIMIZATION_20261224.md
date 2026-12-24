# Mogu 性能优化记录（2026-12-24）

**基线**：`mogu aa1cfd0`（Parquet+DuckDB 分析湖已落地）
**范围**：GlyphIR ingest、L1/L2 统计、Morphology、Stage 0/1、Stage 3 与 Parquet 湖增量同步
**验证环境**：2 vCPU / 4 GiB，`os/v2/index.sqlite` 约 10 GiB，390k Stage 0/1/2 行

## 1. 优化项

| 阶段 | 改动 |
|---|---|
| GlyphIR `corpus ingest-glyphs` | 新增 `--workers`（默认 4）并行 JSON 序列化/小文件写入/SHA256；`--batch-size` 默认 250→1000；进度日志按 ≥2000 条输出；worker 失败时清理已写 IR 文件并事务回滚；输出 `target.workers/batch_size`。 |
| L1 `stats build-category` | `query_glyphs` 下推 `script=cat`（原来每个书体拉全量 10 万+ 行再 Python 过滤，重复 5 次）；IR JSON 改为有界 256 行分块 + 最多 4 线程并行预取；保留 provenance/confidence 硬过滤与原有统计口径。 |
| L2 `stats build-style --all-corpus` | 新增 `--workers N` 进程池：每个 worker 独立 Repository 连接并复用 chassis/L1 先验缓存；顶层 picklable job `build_master_style_pack_job` 单名家失败隔离；summary 新增 `workers`。 |
| Stage 2B Morphology | worker 直接返回紧凑 `metrics` 字典，主进程不再对每行 `json.loads(morphology_json)`（原来 390k 次重复解析）；`workers` 默认自适应 `min(4, cpu)`。 |
| Stage 0/1 | `ProcessPool.map` 分块默认 1→自适应 1–8，减少 17,568 个源页任务 IPC 次数；保留一次 `GROUP BY` 统计、2000 行批量写、WAL/NORMAL。 |
| Stage 3 读取 | lake 读取改为 DuckDB `fetchmany(2000)` 流式 dict 迭代，不再 `fetchall()` 物化 102,921 行大 JSON/压缩 strokes；保留 list helper 兼容测试。 |
| Parquet+DuckDB 湖 | 表级签名（rows / max_rowid / updated_at / 小表 digest）支持 `--incremental` 只重导变更表；`tables=` 子集导出会合并保留其余表 manifest 与 DuckDB 视图（修复子集导出覆盖 manifest 的隐患）；Parquet 行数用 PyArrow footer 元数据（避免 COUNT 全扫描）；Stage3 `corpus_stage3` 改用 DuckDB `sqlite_scan`（2.6s vs PyArrow 117s）；索引 `idx_corpus_stage3_updated(updated_at)`；修复零字节 `-wal` mtime 导致误判 stale。 |
| Stage 3 CLI 自动同步 | `corpus stage3/stage23` 使用新鲜 lake 完成后，自动增量重导 `corpus_stage3*` 三张小表并刷新 manifest，结束即 `fresh=true`，无需手工删 parquet 重导；同步失败只记录 `lake_sync.error`，不丢失 Stage 3 结果。 |

## 2. 实测结果

| 项目 | 优化前 | 优化后 |
|---|---|---|
| 无变化全量 lake 增量导出 | 全量约 374s | **1.6–4.3s**（16/16 表复用，`fresh=true`） |
| Stage 3 后 lake 同步 | 123.6s（PyArrow 重导 stage3） | **17.5s**（DuckDB 导出 + 增量签名 + 视图重建） |
| Stage 3 读取（102,921 eligible rows） | SQLite 540.6s；lake 初版 145.9s | `reader=duckdb_parquet`，流式读取实测 **99.6–168.9s**（受冷/热盘波动） |
| L1 seal full-charset 重建 | 重复拉全量 glyph rows + 串行读 IR | **63.1s**；counts 与之前一致（observed=743, mixed=681, assembled=8776, total=10200） |
| L2 `--all-corpus --limit 24 --workers 4` | 仅手工双分片、单进程 | 24/24 成功，0 失败，**291.0s** |
| 全量 pytest（改动后） | — | **190 passed / 2 skipped**（exit 0，`os/v2/runs/pytest_optimized_final_20261224.log`） |

新增回归测试：
- lake 增量全量复用 + 单表 dirty 刷新 + manifest 合并 + 流式 Stage3 读取一致；
- GlyphIR 并行 worker/batch 写入与 L2 并行 job 产物验证。

## 3. 证据路径

- `os/v2/runs/lake_incremental_warm_20261224.json`：首次签名迁移/增量导出
- `os/v2/runs/stage3_optimized_20261224.json` / `stage3_optimized_final_20261224.json`
- `os/v2/runs/l1_seal_optimized_20261224.json`
- `os/v2/runs/l2_workers4_limit24_20261224.json`
- `os/v2/runs/pytest_optimized_final_20261224.log`
- `os/v2/lake/manifest.json`（含 `source_signature`，最终 `fresh=true`）
