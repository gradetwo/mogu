# Mogu Calligraphy OS — 多书家共用书法操作系统规格

面向“批量打造多套古人真迹字库、兼顾几十至数百字极稀缺样本（如《秾芳诗帖》大字仅 39 字）”的核心场景，Mogu 采用**三层解耦架构（Layer 0 通用万字拓扑底盘 + Layer 1 书风基座与残差 DNA + Layer 2 真迹直通与亚字级收割）+ 双向排版同质化校准 + 无损语义级增量精修（Delta Override）**。每接入一位新书家，无需重写字库引擎代码，只需喂入真迹骨架、选定血缘基座，系统自动完成偏旁收割、跨槽迁移、风格残差拟合与万字推演。

## 六大核心支柱

1. **三层解耦架构（Layer 0 / Layer 1 / Layer 2）**
   - **Layer 0（`os/layer0/topology_chassis_10k.jsonl`）**：全系共用的一次性拓扑底盘，覆盖 **10,200 个汉字**（其中 **9,574 字**含完整笔画约束图，沉淀 **49,233 条** `T / L / X` 笔画搭接约束与 `primary / frame / secondary` 主次笔标签，**1,173 字**关联帖学异体拓扑）。底层持续迭代，所有古人字体自动受益。
   - **Layer 1（`os/layer1/bases/` + `os/layer1/calligraphers/` + `os/layer1/stroke_atoms/`）**：轻量化书家风格 DNA 包（宏观长宽比、上下/左右墨量比、重心、中宫紧收度、分区扛肩角曲线）+ 32 点微观笔锋器官原子库（起笔/行笔/收笔器官）。
   - **Layer 2（`corpus/*.jsonl` + `os/layer2/radical_banks/`）**：真迹原字直通（Tier A）与真迹实切部件覆盖层（Tier B），未见字由 Layer 1 基座+残差引擎推演补全（Tier C）。
2. **极小样本“亚字级收割”与跨槽同源迁移（`scripts/mogu_subchar_harvester.py`）**
   - 直接从稀疏真迹骨架中按 IDS 部件树切分归一化偏旁笔画子骨架，沉淀至 `os/layer2/radical_banks/<calligrapher>.radicals.json`。
   - 支持同源部件跨槽迁移（如真迹仅见独体 `木`，按该书家左偏旁压缩比与扛肩规律自动迁移为 `木@left` 并执行 `捺→点` 笔势避让），避免退回现代印刷体。
3. **书风基座继承 + 经验贝叶斯残差适配（`os/layer1/bases/`）**
   - 内置 **9 套典型历史书风基座**：`tang_ou_kai`（唐楷欧体）、`tang_yan_kai`（唐楷颜体）、`tang_chu_slender`（初唐褚薛瘦硬）、`jin_xiaokai`（魏晋小楷）、`song_shangyi_running`（北宋尚意行楷）、`yuanming_xiukai`（元明清秀楷）、`han_caoquan_clerical`（东汉曹全汉隶）、`preqin_seal`（先秦石鼓大篆）、`tang_sun_cursive`（初唐书谱草书）。
   - 求解器按真迹样本量 $N$ 自动计算经验贝叶斯收缩权重 $w = N / (N + 25)$，将书家残差叠加到血缘基座上。即便全帖仅 39 字，生僻部首（`舟 / 鬼 / 鹿 / 革`）也能保持纯正古帖气质，绝不露馅回退印刷楷体。
4. **帖学异体拓扑与偏旁级“繁→简”一致降维（`os/layer0/calligraphic_variants.json`）**
   - 内置 **12 组帖学异体拓扑**（`辶 / 艹 / 雨 / 貝 / 鳥 / 馬 / 門 / 心 / 示 / 衣 / 月 / 走`），支持不同书家挂载各自真实的古帖笔势拓扑。
   - 内置 **30 组偏旁级繁→简风格映射**（`言→讠`、`金→钅`、`糸→纟`、`門→门`、`馬→马`、`鳥→鸟`、`食→饣`、`貝→贝`、`車→车`、`見→见` 等），自动将繁体真迹的扛肩、折角与出锋规律无损迁移至现代简体字（`语 / 铁 / 红 / 门 / 马 / 鸟`）。
5. **真迹字与推演字的双向排版同质化校准（`apply_homogenization`）**
   - `exemplar_taming`（默认 `0.45`）：对真迹原字做可调强度的轻度现代横排驯化，统一视觉重心线、字面率与墨量密度，消除古帖竖排章法导致的极端大小与歪斜。
   - `synth_rhythm`（默认 `0.35`）：以字符哈希为确定性种子，反向将微随机重心错落、轻度倾角与字面呼吸感注入推演字，让 40 个真迹字与 9,960 个推演字混排毫无割裂感。
6. **无损语义级增量精修补丁（`os/overrides/*.delta.json`）**
   - 针对 `之 / 為 / 風 / 柏` 等高辨识度特例字，将人工微调保存为可重放的语义操作（`shift_component`、`scale_component`、`adjust_kangjian`、`tweak_pressure`），而非改死最终 TTF 轮廓。后续升级笔锋渲染器、扩充字重或优化拓扑求解器时，全部人工精修可 100% 无损重跑。

## 目录结构

- `schemas/`：核心 JSON Schema（Draft 2020-12）
  - `layer0_topology.schema.json`：通用拓扑底盘（IDS 部件树、笔画约束图、帖学异体、繁→简规则）
  - `layer1_style_dna.schema.json`：书风基座继承、残差权重、宏观结字 DNA、双向同质化参数
  - `layer2_harvest_override.schema.json`：真迹直通、亚字级收割部件库、无损语义 Delta Override
  - `stroke_atom_bank.schema.json`：微笔锋器官（起笔/行笔/收笔）与 32 点笔画原子库结构
- `os/layer0/`：`topology_chassis_10k.jsonl`（10,200 字底盘）+ `calligraphic_variants.json`（12 组帖学异体 + 30 组繁→简映射）
- `os/layer1/bases/`：9 套历史书风基座
- `os/layer1/calligraphers/`：6 套实测宏观结字 DNA 包
- `os/layer1/stroke_atoms/`：6 套实测微观笔画原子库（`*.atoms.json`）
- `os/layer2/radical_banks/`：6 套真实切分与跨槽迁移后的亚字级部件库（`*.radicals.json`）
- `os/overrides/`：无损语义级增量精修补丁（如 `huizong_shoujin.delta.json`）
- `assets/os_6pillar_proof.jpg`：六大支柱端到端视觉实测对照图（瘦金 39 字 / 欧楷 53 字 / 曹全 43 字 + Delta 重放）

## 实测亚字级部件收割统计（真实笔画子骨架）

| 书家语料库 | 继承基座 | 真迹字数 $N$ | 收割独立部件 | 部件槽位总数 | 跨槽左偏旁迁移 | 繁→简偏旁映射 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `huizong_shoujin_full` | `tang_chu_slender` | 1,020 | 1,439 | 1,768 | 9 | 25 |
| `huizong_nongfang_scarce40` | `tang_chu_slender` | 39 | 82 | 90 | 3 | 1 |
| `ouyangxun_jiuchenggong` | `tang_ou_kai` | 53 | 110 | 116 | 3 | 5 |
| `sushi_hanshi` | `song_shangyi_running` | 39 | 81 | 87 | 3 | 4 |
| `caoquan_clerical` | `han_caoquan_clerical` | 43 | 79 | 87 | 4 | 3 |
| `zhaozhiqian_clerical_pilot8` | `han_caoquan_clerical` | 8 | 15 | 16 | 1 | 0 |

## 实测微观笔画原子与宏观结字 DNA 对照

| 书家 DNA 包 | 分析笔画 | 横画起笔 / 收笔器官 | 长宽比 | 字重心 `(x, y)` | 中宫比 | 均扛肩 |
| :--- | ---: | :--- | ---: | :---: | ---: | ---: |
| `huizong_shoujin_full` | 11,035 | `square_chisel` / `heavy_dunbi` | 0.947 | (0.482, 0.485) | 0.385 | -11.76° |
| `huizong_nongfang_scarce40` | 443 | `square_chisel` / `heavy_dunbi` | 1.085 | (0.480, 0.476) | 0.382 | -10.60° |
| `ouyangxun_jiuchenggong` | 537 | `square_chisel` / `heavy_dunbi` | 0.994 | (0.478, 0.490) | 0.385 | -8.99° |
| `caoquan_clerical` | 389 | `silkworm_head` / `swallow_tail` | 1.284 | (0.485, 0.514) | 0.389 | -2.97° |
| `sushi_hanshi` | 340 | `round_hidden` / `round_stop` | 0.930 | (0.506, 0.495) | 0.385 | -2.42° |
| `zhaozhiqian_clerical_pilot8` | 151 | `round_hidden` / `round_stop` | 0.970 | (0.505, 0.540) | 0.430 | +2.80° |

## 一键复现与校验命令

```bash
# 1. 构建 Layer 0 万字拓扑底盘 + 9 大历史书风基座 + 12 异体 / 30 繁简规则
python3 scripts/mogu_build_layer0_chassis.py

# 2. 对全系书家语料执行亚字级偏旁切分、跨槽迁移与繁→简标记
python3 scripts/mogu_subchar_harvester.py

# 3. 运行六大支柱端到端引擎并生成实测对照图（assets/os_6pillar_proof.jpg）
python3 scripts/mogu_os_engine.py --proof

# 4. 单书家按需推演任意汉字（支持自定义真迹驯化度与推演律动度）
python3 scripts/mogu_os_engine.py --calligrapher huizong_nongfang_scarce40 --chars "仲晴和烛舟鬼鹿革语铁门马" --taming 0.45 --rhythm 0.35

# 5. 全库语料、10 套字体、注册表与书法操作系统全量 QA 校验
python3 scripts/mogu_qa.py
```
