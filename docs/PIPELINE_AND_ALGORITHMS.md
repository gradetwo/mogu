# Mogu（墨骨）全链路视觉 Agent 门禁与名家字体生产架构

Mogu（墨骨）已全面升级为 **“视觉 Agent 全链路硬门禁 + 数字指标辅助定位”** 的高还原度名家书法字体生产线。系统主线为：

> **海量真迹 / 视觉筛选临摹 → 五大书体全字集统计骨架 → 名家多维度资产与显式三层特征点 → 视觉 Agent 驱动的多候选风格迁移 → 高还原度名家字体（TTF / WOFF2）与 Studio 视觉回归**

核心铁律：**Stage 0–6 每个环节均由多角色视觉 Agent 持有否决权（Veto Power）；数字指标（Chamfer/DTW/EDT/LSB/墨量/糊墨/针孔）仅用于缺陷定位、回归告警与自动回流，不单独放行。**

## 1. Stage 0–6 全链路视觉 Agent 门禁矩阵

视觉 Agent 拆分为 5 个专业角色：`StructureAuditAgent`（结构审计）、`BrushworkAuditAgent`（笔法审计）、`StyleFidelityAgent`（风格还原）、`TypographyReadabilityAgent`（排版可读）、`RegressionAgent`（视觉回归）。每个阶段输出结构化判决 `artifacts/visual_qa/stage{0..6}_verdict.json`（遵循 `schemas/visual_gate_verdict.schema.json`）与对应视觉审计图板。

| 阶段 | 核心脚本 | 视觉 Agent 门禁重点 | 放行与回流规则 |
| :--- | :--- | :--- | :--- |
| **Stage 0** 来源与临摹筛选 | `scripts/mogu_stage0_provenance.py` | 去除版权分级，按来源类型（`authentic` / `copy_A` / `copy_B` / `synthetic`）与质量等级（`A/B/C`）、清晰度、残损、临摹相似度与个人风格污染筛选 | `C` 级隔离入 `quarantined_C_grade.json`；`copy_B` 仅作参考；`authentic-A` 与 `copy_A` 准入生产 |
| **Stage 1** 骨架合并、简化与三层特征点 | `src/mogu/corpus/stage01.py` + `stroke_geometry.py` | 骨架图追踪、交叉点配对合并、chassis 笔画数规范化、RDP 简化与三次 Bézier 拟合；同时提取结构/笔画/风格三层特征点（字面框、中宫、重心、起/折/收笔、压力包络、宽度采样、扛肩角、连笔率、顿挫指数） | 写入 `corpus_stage1`，中心线约简为稀疏控制点并带 Bézier 分段 |
| **Stage 1 低置信精修（可选）** | `src/mogu/corpus/yanshi_refine.py` | 用 `geometry_confidence` 筛选低置信/交叉歧义样本，调用 `yanshi-fit fit-single` 精修骨架/宽度/压力并映射回 Stage 1 schema；仅置信度提升时接受 | `corpus yanshi-refine --write` 回写 `corpus_stage1`，保留来源与前后分数 |
| **L2 物理先验增强（可选）** | `src/mogu/stats/physics_style.py` | 对名家 exemplar 跑 `fit-plate`，聚合笔锋角/压力/速度/驻留/滚转/材质等 robust 统计 | 写 `physics_prior.json` 并可嵌入 `style_pack.json`，经 `material_bounds` 进入 style-fit |
| **字体 yanshi QA（可选）** | `src/mogu/font/yanshi_qa.py` | TTF 渲染采样字形 → `fit-single` 能量/拓扑评分 → flagged + 修字提示 | 写 `yanshi_qa.json`、manifest、review queue |
| **Stage 2** 书体专用先验优化 | `scripts/mogu_feature_points.py` | 楷/隶/篆执行横平竖直稳态与方向先验；行/草启用自适应先验，严禁横平竖直硬拉平，保留合法连笔与气韵弧度 | 书体专用标准分流，优化前后对比图板视觉放行 |
| **Stage 3** 五大书体全字集骨架与名家资产 | `scripts/mogu_build_category_skeletons.py` | 重划五大顶级书体（`kai`、`running`、`cursive`、`clerical`、`seal`）；瘦金剥离至 `substyles/shoujin_under_kai` 不污染楷书先验；按作品均衡加权输出均值、方差与置信度 | 5×10,200 全字集统计骨架库（含 6,763 GB2312 标记）+ 名家私有部首/笔画资产视觉通过入库 |
| **Stage 4** 多候选迁移与 Pairwise 排序 | `scripts/mogu_os_engine.py`、`scripts/mogu_visual_agent_gate.py` | Tier-A 真迹先过视觉一致性校准；缺字生成 K=3 候选（名家私有部首+笔画、笔画语义 DTW 残差、Copy-A 临摹补丁/大类锚定），pairwise 排序选优并导出人工盲评表 | 视觉 Agent 排序选优 + 小样本 Weak-DNA（`N<=50`）与行草独立建模；不通过回流 Stage 3/4 |
| **Stage 5** 编译渲染与缺陷回流闭环 | `scripts/mogu_compile_family.py`、`scripts/mogu_visual_agent_gate.py` | 真实 TTF 多字号（16/24/48/96px）、多字重（Light/Regular/Bold）、竖排（`vert`）、标点与拉丁混排视觉验收 | 视觉门禁放行；数字异常自动写入 `os/layer2/defect_feedback.json` 回流 Stage 3/4 |
| **Stage 6** Studio 交互与全量回归 | `scripts/mogu_build_visual_studio.py`、`scripts/mogu_qa.py` | 内嵌视觉 Agent 门禁面板与三层特征点实时画布（`studio/mogu_visual_agent_studio.html`），Stage 0–6 全部 `PASS` 且 `veto_active=false` 方可发布 | `python3 scripts/mogu_qa.py` 强制校验 7/7 阶段视觉门禁与二进制字库不变量 |

## 2. 关键模型与算法升级

1. **来源质量与临摹库体系（无版权分级）**
   - `registry/provenance_quality_catalog.jsonl` 与 `registry/provenance_summary.json` 覆盖 2,673 条注册源与 1,534 个本地骨架字。
   - 临摹库 `os/layer2/imitation_bank/` 明确区分 `copy_A_imitations.json`（122 字，视觉通过可作缺字/部首补丁）、`copy_B_reference_only.json`（31 字，仅作参考防风格污染）与 `quarantined_C_grade.json`（42 个错标/残损字隔离）。

2. **显式三层特征点与名家私有笔画库**
   - 11 位书家/作品已建立 `os/layer1/feature_points/*.keypoints.json` 与 `os/layer1/master_strokes/*.strokes.json`。
   - 结构层（`ink_bbox`、`optical_centroid`、`zhonggong_ratio`、`component_slots`、`avoidance_pairs`）、笔画层（`entry_pt`、`body_samples`、`turn_pts`、`exit_pt`、`pressure_envelope`、`r_left_mean`/`r_right_mean`）、风格层（`kangjian_deg`、`arch_ratio`、`thick_thin_ratio`、`ligature_rate`、`corner_pause_index`、`ink_density`）。

3. **五大书体全字集统计骨架库（Layer 0c 升级）**
   - 顶级目录 `os/layer0_categories/` 严格限定为 5 大书体：`kai`、`running`、`cursive`、`clerical`、`seal`。
   - `os/layer0_categories/substyles/shoujin_under_kai.master_skeleton.json` 将宋徽宗瘦金体作为楷书子风格（含行书亲和度 `0.22`）独立管理。
   - `os/layer0_categories/full_charset_stats/<cat>_full_charset.jsonl` 为 10,200 字底盘（含 6,763 GB2312）输出每字 IDS 拓扑、槽位均值/方差、书体专用笔画数先验区间、笔顺先验、比例均值/方差与置信度。

4. **高还原度缺字迁移、Weak-DNA 与行草独立建模**
   - **Tier-A 一致性校准**：`calibrate_tier_a_consistency()` 对真迹字面、光学重心与笔宽做轻度一致性校准，避免真迹拼贴与合成字割裂。
   - **笔画语义对应迁移**：`apply_master_stroke_semantic_transfer()` 基于笔画类别、弦长比、倾角差与真迹优先权重匹配名家私有笔画库，迁移真实 `d_perp` 与非对称 `r_left/r_right` 笔锋包络。
   - **小样本 Weak-DNA 模式**：对样本量 `N <= 50` 的书家（如赵之谦 8 字、秾芳 40 字、寒食帖 45 字），自动切换大类骨架主导结构、名家特征点主导笔法的层级收缩策略。
   - **行草独立规则**：草书禁用楷书部首嫁接与横平竖直先验，启用连续笔势与省笔规则；行书支持合法牵丝连笔桥接。
   - **K=3 多候选与人工盲评校准**：`solve_character_multicandidate()` 生成 3 路候选并按结构/笔法/风格/可读性四维 pairwise 排序，同步导出 `artifacts/visual_qa/human_blind_eval_sheet.jpg` 供书法专家盲评校准。

## 3. 一键复现与全量校验

```bash
python3 scripts/mogu_stage0_provenance.py
python3 scripts/mogu_feature_points.py
python3 scripts/mogu_build_category_skeletons.py
python3 scripts/mogu_visual_agent_gate.py
python3 scripts/mogu_build_visual_studio.py
python3 scripts/mogu_qa.py
```
