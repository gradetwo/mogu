# Mogu Calligraphy OS — 多书家共用书法操作系统规格

面向“批量打造多套古人真迹字库、兼顾几十至数百字极稀缺样本”的核心场景，Mogu 采用**三层解耦 + 书风基座残差 + 亚字级收割 + 排版同质化校准 + 无损增量精修**架构。每接入一位新书家，无需重写万字工程，只需输入真迹骨架、选定血缘基座、自动收割偏旁与风格 DNA，再维护少量语义级补丁。

## 目录结构

- `schemas/`：三层核心 JSON Schema（Draft 2020-12）
  - `layer0_topology.schema.json`：通用拓扑底盘（IDS 部件树、笔画约束图、主次笔角色、帖学异体拓扑、偏旁级繁→简映射）
  - `layer1_style_dna.schema.json`：书风基座继承、残差收缩系数、结构与笔形 DNA、真迹驯化与推演律动参数
  - `layer2_harvest_override.schema.json`：真迹直通、亚字级收割部件库（含跨位置迁移规则）、无损语义 Delta Override
- `os/layer0/calligraphic_variants.json`：`辶/艹/雨/貝/鳥/馬/門/心` 帖学多拓扑变体表 + 14 组偏旁级繁→简风格降维规则（联动 `registry/reference/babelstone_ids.txt` 97,680 条 Unicode 16.0 IDS）
- `os/layer1/bases/`：6 套历史书风基座（`tang_ou_kai`、`tang_chu_slender`、`song_shangyi_running`、`han_caoquan_clerical`、`preqin_seal`、`tang_sun_cursive`）
- `os/layer1/calligraphers/`：由实测骨架自动提取的书家 DNA 包（含贝叶斯收缩系数 $\lambda = N / (N + 80)$）
- `os/layer2/harvested/`：按书家自动收割的亚字级偏旁库与万字覆盖率统计
- `os/overrides/`：无损语义级增量精修补丁（如 `huizong_shoujin.delta.json`）

## 六大机制落地设计

1. **Layer 0 通用拓扑底盘**：全系共用 97,680 条 Unicode 16.0 IDS 拆解树与笔画约束图，支持同字/同部首挂载多套帖学异体拓扑（如唐楷双点 `辶` vs 瘦金单点 `辶` vs 行书 S 形 `辶`），不强迫古帖迁就现代国字标准。
2. **Layer 1 书风基座继承 + 残差适配**：极小样本书家（如仅 39 字的《秾芳诗卷》或 8 字的赵之谦隶书）通过 `inherits_base` 继承血缘最近的时代基座，按 $\lambda = N / (N + 80)$ 融合真迹风格残差，杜绝生僻部件退化回现代印刷楷体。
3. **Layer 2 亚字级部件收割与跨位置迁移**：从几十个真迹字中递归切分偏旁并记录槽位（`standalone/left/right/top/bottom/surround/inner`），对只出现过独体字的部件（如 `木/火/土/日/月/口/王`）按书家压缩率与抗肩增量自动跨位置迁移。
4. **偏旁级繁→简风格降维**：建立 14 组高频繁简偏旁映射（`言→讠`、`金→钅`、`糸→纟`、`門→门`、`馬→马`、`鳥→鸟`、`貝→贝`、`車→车`、`頁→页`、`風→风`、`食→饣`、`見→见`、`韋→韦`、`魚→鱼`），继承真迹繁体偏旁的抗肩、顿笔与弧势。
5. **真迹与推演字同质化校准**：`harmonization.verbatim_taming` 对古帖原字做温和的视觉居中、字面率与墨密度对齐；`harmonization.inferred_jitter` 向推演字注入确定性的微重心错落、微倾角与笔压呼吸感，消除混排割裂。
6. **无损增量精修补丁（Delta Override）**：人工特调（如 `之/為/風/柏`）保存为语义级操作序列（`scale_component` / `shift_component` / `adjust_kangjian` / `tweak_pressure`），底层笔锋引擎升级或扩字重时可全量无损重放。

## 实测极小样本亚字级收割放大率（10,000 常用字基准）

| 书家 DNA 包 | 继承基座 | 真迹字数 $N$ | 残差权重 $\lambda$ | 收割独立部件 | 10k 全部件覆盖未见字 | 10k 部分覆盖未见字 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `huizong_shoujin_full` | `tang_chu_slender` | 1,020 | 0.927 | 1,566 | 5,705 | 3,634 |
| `huizong_nongfang_scarce40` | `tang_chu_slender` | 39 | 0.328 | 98 | 171 | 3,477 |
| `ouyangxun_jiuchenggong` | `tang_ou_kai` | 53 | 0.398 | 149 | 569 | 6,529 |
| `caoquan_clerical` | `han_caoquan_clerical` | 43 | 0.350 | 107 | 406 | 5,850 |
| `sushi_hanshi` | `song_shangyi_running` | 39 | 0.328 | 99 | 265 | 5,229 |
| `zhaozhiqian_clerical_pilot8` | `han_caoquan_clerical` | 8 | 0.091 | 24 | 19 | 819 |

## 快速验证命令

```bash
# 重新从语料与 BabelStone IDS 生成三层数据与覆盖统计
python3 scripts/mogu_os_bootstrap.py

# 演示 39 字《秾芳诗卷》极小样本如何分层求解未见字、简体字与 Delta 精修字
python3 scripts/mogu_os_solve.py \
  --dna os/layer1/calligraphers/huizong_nongfang_scarce40.json \
  --chars 穠柏江海风马龙之為
```
