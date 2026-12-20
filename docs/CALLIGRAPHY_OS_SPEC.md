# Mogu Calligraphy OS — 多书家共用书法操作系统规格

面向“批量打造多套古人真迹字库、兼顾几十至数百字极稀缺样本”的核心场景，Mogu 采用**四级原子化分层（微笔锋器官 → 笔画原子库 → 偏旁部件库 → 整字结构）+ 宏观/微观双轨 DNA + 书风基座残差 + 无损增量精修**架构。每接入一位新书家，只需输入真迹骨架、选定血缘基座，系统自动提取**微观笔锋器官原子**与**宏观结字 DNA**，即可跨书家迁移、器官级嫁接与连续插值泛化。

## 四级原子化架构（从最细笔锋到整字）

1. **Level 0 · 微笔锋器官（Entry / Body / Exit Organs）**：把单根笔画继续拆解为可独立提取、迁移、嫁接的三个笔锋器官：
   - **起笔器官（`entry_organ`）**：入锋形态（`square_chisel` 方笔切入 / `silkworm_head` 蚕头逆入 / `sharp_tip` 露锋尖入 / `round_hidden` 藏锋圆入）、起笔粗细比 `width_ratio`、峰值位置 `peak_pos_s`、入锋折角 `deflection_deg`。
   - **行笔器官（`body_organ`）**：中段腰度张力 `waist_ratio`、弧拱度 `arch_ratio`、中侧锋左右不对称度 `asymmetry_lr`、笔画倾角中位数 `slant_deg_median`。
   - **收笔器官（`exit_organ`）**：收锋形态（`heavy_dunbi` 重顿收笔 / `swallow_tail` 燕尾波磔 / `needle_tip` 悬针出锋 / `hook_flick` 挑钩出锋 / `round_stop` 回锋圆收）、收笔粗细比 `width_ratio`、顿放位置 `flare_pos_s`、出锋偏角 `deflection_deg`。
2. **Level 1 · 笔画原子库（Stroke Atom Bank，`os/layer1/stroke_atoms/*.atoms.json`）**：按基本笔画类（`heng / shu / pie / na / dian / ti / zhe_gou`）沉淀每位书家的实测 32 点归一化粗细包络 `r_curve_32[32]` 与左右侧锋不对称包络 `asym_curve_32[32]`，支持单器官嫁接（如 `曹全蚕头起笔 + 瘦金细腰行笔 + 曹全燕尾收笔`）与任意双书家连续插值（$\alpha \in [0,1]$）。
3. **Level 2 · 亚字级偏旁部件库（Radical Bank，`os/layer2/harvested/`）**：从几十个真迹字中递归切分偏旁并记录槽位（`standalone/left/right/top/bottom/surround/inner`），支持跨位置压缩迁移与 14 组繁→简偏旁降维。
4. **Level 3 · 宏观结字 DNA 与无损精修（Macro Structure DNA + Delta Overrides）**：以长宽比、上下比例、左右比例、字重心、中宫紧收度、分区扛肩曲线统领整字间架，再叠加无损语义补丁（`os/overrides/*.delta.json`）。

## 目录结构

- `schemas/`：核心 JSON Schema（Draft 2020-12）
  - `stroke_atom_bank.schema.json`：微笔锋器官与 32 点笔画原子库结构定义
  - `layer0_topology.schema.json`：通用拓扑底盘（IDS 部件树、笔画约束图、帖学异体拓扑、偏旁级繁→简映射）
  - `layer1_style_dna.schema.json`：书风基座继承、残差收缩系数、宏观结字 DNA、真迹驯化与推演律动参数
  - `layer2_harvest_override.schema.json`：真迹直通、亚字级收割部件库、无损语义 Delta Override
- `os/layer0/calligraphic_variants.json`：`辶/艹/雨/貝/鳥/馬/門/心` 帖学多拓扑变体表 + 14 组偏旁级繁→简规则（联动 97,680 条 Unicode 16.0 IDS）
- `os/layer1/bases/`：6 套历史书风基座（`tang_ou_kai`、`tang_chu_slender`、`song_shangyi_running`、`han_caoquan_clerical`、`preqin_seal`、`tang_sun_cursive`）
- `os/layer1/calligraphers/`：6 套实测宏观结字 DNA 包（含贝叶斯收缩系数 $\lambda = N / (N + 80)$）
- `os/layer1/stroke_atoms/`：6 套实测微观笔画原子库（`*.atoms.json`）
- `os/layer2/harvested/`：按书家自动收割的亚字级偏旁库与万字覆盖率统计
- `os/overrides/`：无损语义级增量精修补丁（如 `huizong_shoujin.delta.json`）

## 实测微观笔画原子对照（以单笔「横 `heng`」为例）

| 书家原子库 | 分析总笔画 | 起笔器官 (`entry`) | 行笔腰度 / 扛肩 | 中侧锋不对称 | 收笔器官 (`exit`) |
| :--- | ---: | :--- | :--- | ---: | :--- |
| `huizong_shoujin_full` | 11,035 | `square_chisel` (2.02x) | 0.96x / -12.0° | +0.080 | `heavy_dunbi` (1.46x) |
| `huizong_nongfang_scarce40` | 443 | `square_chisel` (2.00x) | 0.95x / -10.8° | +0.080 | `heavy_dunbi` (1.47x) |
| `ouyangxun_jiuchenggong` | 537 | `square_chisel` (1.42x) | 0.93x / -9.0° | +0.080 | `heavy_dunbi` (1.23x) |
| `caoquan_clerical` | 389 | `silkworm_head` (1.38x) | 0.93x / -2.9° | +0.080 | `swallow_tail` (1.21x) |
| `sushi_hanshi` | 340 | `round_hidden` (1.00x) | 1.00x / -5.1° | +0.000 | `round_stop` (1.00x) |
| `zhaozhiqian_clerical_pilot8` | 151 | `round_hidden` (1.00x) | 1.00x / +2.4° | +0.060 | `round_stop` (1.00x) |

## 实测宏观结字 DNA 对照（长宽比 / 上下比 / 左右比 / 字重心 / 中宫 / 扛肩）

| 书家 DNA 包 | 真迹数 $N$ | 长宽比 | 上下墨量比 | 左右墨量比 | 字重心 `(x, y)` | 中宫比 | 均扛肩 |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `huizong_shoujin_full` | 1,020 | 0.947 | 0.530 | 0.533 | (0.482, 0.485) | 0.385 | -11.76° |
| `huizong_nongfang_scarce40` | 39 | 1.085 | 0.536 | 0.537 | (0.480, 0.476) | 0.382 | -10.60° |
| `ouyangxun_jiuchenggong` | 53 | 0.994 | 0.519 | 0.520 | (0.478, 0.490) | 0.385 | -8.99° |
| `caoquan_clerical` | 43 | 1.284 | 0.471 | 0.531 | (0.485, 0.514) | 0.389 | -2.97° |
| `sushi_hanshi` | 39 | 0.930 | 0.511 | 0.492 | (0.506, 0.495) | 0.385 | -2.42° |
| `zhaozhiqian_clerical_pilot8` | 8 | 0.970 | 0.473 | 0.480 | (0.505, 0.540) | 0.430 | +2.80° |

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
# 1. 从真迹骨架自动提取 6 套微观笔画原子库（起笔/行笔/收笔器官 + 32点包络）
python3 scripts/mogu_stroke_atom_bank.py

# 2. 运行零外依赖四级原子合成器，生成验证图与合成骨架 JSONL
python3 scripts/mogu_os_synthesize.py

# 3. 全库语料与字体 QA 校验
python3 scripts/mogu_qa.py
```
