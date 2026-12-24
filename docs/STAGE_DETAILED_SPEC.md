# Mogu × Yanshi 全链路 Stage 输入 / 输出 / 内部流程与算法详解

> 版本基线：`mogu@d2df889`（dev）、`yanshi@adbe5f3`（main）  
> 覆盖范围：语料采集登记（前置）→ Stage 0 视觉准入 → Stage 1 几何特征 → Stage 2 书体先验 → Stage 2B 专家形态层 → Stage 3 统计骨架与名家资产 → 下游先验桥接 → 请求组装与检索 → Yanshi style-fit → 字体编译与 QA。  
> 说明：仓库旧文档 `PIPELINE_AND_ALGORITHMS.md` 描述的是早期脚本版 Stage 0–6；本文以当前 `src/mogu/corpus/`、`src/mogu/compose/`、`crates/yanshi-ink-physics/` 实际运行代码为准。

---

## 0. 总览

```text
原始公开数据集（CalliTrain / CalliBench / HCSU）
        │  仅登记文本/bbox/作者/朝代/书体/许可/图片获取路径，不落图片入库
        ▼
[前置] 采集与登记  corpus_sources / corpus_characters / corpus_annotations
        │  fetch-images：图片仅下载到外部缓存 corpus_images 登记 local_relpath + sha256
        ▼
[Stage 0] 图像质量与视觉准入  corpus_stage0
        │  极性判定 → 墨迹 mask → 清晰度/对比度/连通域/裁切指标 → A/B/C 分级与准入
        ▼
[Stage 1] 归一化与几何骨架特征  corpus_stage1
        │  紧框缩放到 128 画布 108 内框 → 距离场 → 骨架化 → 骨架图追踪/交点配对合并 → RDP 简化 + 三次 Bézier 拟合 → 三层特征点
        ▼
[Stage 2] 书体先验与方向规范化  corpus_stage2
        │  笔画方向不变量 → 楷/隶/篆有界横竖轴阻尼；行/草/未知保持原始几何
        ▼
[Stage 2B] 专家形态层  corpus_morphology
        │  起收笔/转折/提按/主笔/连接拓扑/部件/重心/章法/墨色飞白 51 项指标
        │  （36 项字形几何可计算 + 8 项章法 + 7 项墨色/飞白）
        ▼
[Stage 3] 统计骨架与名家资产  corpus_stage3 + category_masters + master_assets
        │  页面均衡加权 → 经验贝叶斯收缩 → 5×10,200 骨架库 + 5 类主骨架 + 名家资产
        ▼
[下游 A] morphology_prior 先验桥接（char > master > category）
        ▼
[下游 B] request_builder 组装 style-fit 请求 + 偏旁原型检索与 morphology 排序
        ▼
[下游 C] Yanshi style-fit：多起点候选 + 六项能量优化 + morphology 几何转移 + 物理预览
        ▼
[下游 D] 字体编译：GlyphIR → 笔画带状多边形 → 布尔并集 → TTF/WOFF2 + 排版 QA
```

全链路共同原则：

1. **图片不进入数据库和仓库**：`corpus_images` 与外部缓存只登记路径、宽高、SHA256；特征与统计入库，导出资产写入已 gitignore 的 `os/v2/`。
2. **不伪造数据**：缺书体保持 `unknown` 而不强行归类；无 bbox 的字布局指标返回 `available=false`；无观测样本明确标 `chassis_prior`。
3. **页面均衡**：同一来源页内的每个字权重为 `1 / 该页准入字符数`，避免大幅面多字页支配统计。
4. **可追溯与幂等**：每条记录以 `record_id` 为主键；图片/记录/资产均带来源与置信度；全流程支持断点续跑与重算。
5. **未知不硬拉**：行书/草书和未知书体只做方向规范化，不施加楷书横平竖直先验。

---

## 1. 前置阶段：采集与登记（Stage -1）

### 1.1 输入
- 公开数据集：`gtang666/CalliTrain`、`gtang666/CalliBench`（7 个 config：Full_page_ocr、Author、Style、Layout、Bilingual、Intent、Region）、`Tongji209/HCSU`（bei/tie）。
- 采集命令：`python -m mogu.cli corpus harvest --all --import-db`；图片准备：`corpus fetch-images --cache-dir ~/.cache/mogu_corpus_images`。

### 1.2 内部流程与算法
1. **分块断点采集**：对 HuggingFace datasets-server 按 offset 分块缓存，HTTP 429 时按 `Retry-After` 指数退避，缓存文件可离线重放。
2. **字符框归一化**：CalliBench 像素坐标按 `imageWidth/imageHeight` 归一为 `bbox_norm`（0..1），同时保留 `bbox_px` 与 `polygon_norm`。
3. **文本真值**：`ground_truth_text` 取整页 `annotation.reference`（缺失回退 `answer`）；CalliTrain 进行行级对齐；保留 `line_index / line_text / char_index`。
4. **元数据融合**：显式页面标注（CalliBench Author/Style/Layout/flags、HCSU 作者/朝代/书体）优先；缺失作者时可用 reference 签名启发式匹配，但写入 `calligrapher_source=signature_text_heuristic` 并降低置信度；仍无依据保持 `null`。
5. **幂等去重**：`record_id = sha1(dataset|source|shape_idx|char|bbox)[:24]`；JSONL 导入 SQLite 支持 `--replace` 全量替换或按主键幂等 upsert。
6. **图片外部化**：`corpus fetch-images` 按 `source_id` 拉取原图到外部缓存，记录 `local_relpath / sha256 / image_width / image_height / status`；HCSU 加密 zip 使用公开密码解包匹配（支持短书体名/异体作者名回退）。

### 1.3 输出
- JSONL：`corpus/harvested/mogu_corpus_full.jsonl.gz`（`record_type=source|character|annotation`）。
- SQLite 表：
  - `corpus_sources`：来源页/文件级信息（作者、朝代、书体、许可、图片 URL、来源路径）；
  - `corpus_characters`：字符级（`record_id`、`source_id`、`char`、`bbox_norm`、`ground_truth_text`、`script`、`calligrapher`、`dynasty`、`line_index` 等）；
  - `corpus_annotations`：CalliBench 非字符 VQA/Region 标注；
  - `corpus_images`：外部缓存图片登记（`status`、`local_relpath`、`image_sha256` 等）。

> 当前全量快照参考：390,347 条字符记录、6,451 唯一汉字、17,712 来源页/来源单字、5,977 条 VQA/Region 标注记录。

---

## 2. Stage 0：图像质量与视觉准入

**代码位置**：`src/mogu/corpus/stage01.py`（`compute_stage0_from_crop`、`_select_ink_mask`、`_cleanup_mask`）  
**表**：`corpus_stage0`（PK `record_id`）  
**命令**：`python -m mogu.cli corpus stage0 --cache-dir ~/.cache/mogu_corpus_images --resume`（或 `corpus stage01` 联合运行）

### 2.1 输入
- `corpus_characters` 的 `record_id / source_id / dataset_id / char / bbox_norm`。
- `corpus_sources.metadata_json`（可选 `quality`、`provenance_class`）。
- `corpus_images` 指向的外部缓存原图（解码为灰度图；透明 PNG 先合成到白底）。
- 裁切逻辑：有 `bbox_norm` 时按归一化坐标裁剪，计算 `bbox_clip_ratio = 1 - 实际保留面积/原框面积`；无 bbox 的单字图（HCSU）直接使用整图。

### 2.2 内部流程与算法
1. **降采样**：若 `max(h,w) > 192`，按比例用 `INTER_AREA` 缩到最长边 192 再算指标，降低噪声与计算量，同时保持尺度一致性。
2. **清晰度/对比度**：
   - 清晰度 `blur_score = Var(Laplacian(gray))`；
   - 对比度 `contrast = std(gray)`；
   - 若灰度范围 `< 8` 直接判 `flat`（平坦/空图）。
3. **自适应极性判定**：对灰度图做 Otsu 二值化，得到 `dark` 与 `light` 两个候选墨迹掩码；对每个掩码计算评分：
   - 墨迹占比 `ink_ratio` 过低（<0.004）或过高（>0.78）重罚；
   - 四边 2px 边界墨迹比例 `edge_ratio` 越高越差；
   - 偏离典型占比 0.22 的绝对值；
   - 选择得分更低者为墨迹掩码，输出 `polarity ∈ {dark_ink, light_ink, flat}`。
4. **去噪与连通域统计**：
   - 8 邻域 `connectedComponentsWithStats`；
   - 移除面积 `< max(2, 0.04% 总墨迹)` 的散点；
   - 统计总连通域数、显著连通域数（面积 ≥ max(3, 0.5% 总墨迹)）、最大连通域占比 `largest_component_ratio`。
5. **几何质量指标**：
   - `ink_ratio = 墨迹像素 / 裁切面积`；
   - `edge_ink_ratio = 四边 2px 墨迹比例`；
   - `bbox_fill = 紧框面积 / 裁切面积`。
6. **阈值分级**（`THRESHOLDS`，版本 `stage0-v1`）：

| 判定 | Fatal（C 级隔离） | Warning（B 级参考） |
|---|---|---|
| 尺寸 | `min_side < 16` | `< 30` |
| 裁切 | `bbox_clip_ratio > 0.50` | `> 0.02` |
| 空图/墨量 | `flat` 或 `ink_ratio < 0.006` | `ink_ratio < 0.03` |
| 墨迹过重 | `ink_ratio > 0.82` | `> 0.62` |
| 对比度 | `< 10.0` | `< 26.0` |
| 清晰度 | `blur < 15.0` | `< 180.0` |
| 边界/碎片 | — | `edge_ratio > 0.25`；显著连通域 ≥3 且最大占比 <0.35；显著连通域 >14；`bbox_fill < 0.06`；来源质量 `blurry` |
| 来源质量 | `missing` | `blurry` |

7. **分级与准入**：
   - 任意 Fatal → `grade=C, gate=FAIL`；
   - 否则任意 Warning → `grade=B, gate=REVIEW`；
   - 否则 `grade=A, gate=PASS`。
   - 来源分类 `provenance_class`：HCSU `tie` → `copy_A`（法帖摹刻），HCSU `bei` 及其他来源默认 `authentic`；可由 `metadata_json.provenance_class` 覆盖。
   - `production_eligible = (grade == "A" and provenance_class in ("authentic","copy_A"))`；
   - `reference_only = (grade != "C") and not production_eligible`。
8. **连续评分**：
   - `clarity = 0.45*min(1, blur/300) + 0.20*min(1, contrast/45) + 0.20*min(1, min_side/48) + 0.15*min(1, ink_ratio/0.08)`；来源 `blurry` 乘 0.7；
   - `damage = 0.45*min(1, clip_ratio) + 0.35*min(1, max(0, edge_ratio-0.02)/0.30) + 0.20*min(1, max(0, sig_comps-1)/6)`。

### 2.3 输出
`corpus_stage0` 字段：
- 身份：`record_id`, `source_id`, `dataset_id`, `char`；
- 判定：`provenance_class`, `quality_grade`, `visual_gate_status`, `production_eligible`, `reference_only`, `defect_tags_json`；
- 指标：`clarity_score`, `damage_score`, `crop_px_w/h`, `image_width/height`, `ink_ratio`, `edge_ink_ratio`, `blur_score`, `contrast`, `ink_components`, `bbox_clip_ratio`, `metrics_json`（含 `polarity`、连通域总数/显著数、最大占比、bbox_fill、source_quality、thresholds_version）。

### 2.4 失败状态
- 无图/解码失败/bbox 无效/裁切过小/空墨 → 生成 C 级失败行（`defect_tags_json` 写明 `image_unavailable`、`image_decode_failed`、`bbox_invalid`、`empty_ink` 等），Stage 1 仍写 stub 保持一一对应。

### 2.5 边界
- 阈值基于 320 张 CalliTrain + 60 张 HCSU 抽样校准；`metrics_json` 保留原始指标，可重标定。
- 本 Stage 是图像质量/完整性门禁，不判断书法艺术水平或作者归属。

---

## 3. Stage 1：归一化、骨架与三层特征点

**代码位置**：`src/mogu/corpus/stage01.py`（`extract_stage1_from_mask`、`_extract_skeleton_strokes`、`_normalize_mask`、`_classify_stroke`）  
**表**：`corpus_stage1`（PK `record_id`）  
**命令**：`python -m mogu.cli corpus stage1 --cache-dir ~/.cache/mogu_corpus_images --resume`（或 `corpus stage01` 复用 Stage 0 mask 一次解码）

### 3.1 输入
- 同一张外部缓存原图 + `bbox_norm`；Stage 0 的 `grade` 与墨迹 mask（联合运行时直接复用 `mask_raw`，不二次阈值）。
- 可选 Layer-0 结构底盘 `os/v2/layer0_structural/chassis_10k.jsonl`（提供 `stroke_count`、`ids_operator`）。

### 3.2 内部流程与算法
1. **对齐归一**：对墨迹 mask 取 tight bbox `(x0,x1,y0,y1)`，按最长边等比缩放到 128×128 画布中的 108×108 内框（短边居中，缩小用 `INTER_AREA`、放大用 `INTER_CUBIC`，阈值 >100 二值化）。避免形变，统一后续统计尺度。
2. **笔宽场与骨架**：
   - `dist = cv2.distanceTransform(canvas, DIST_L2, 5)` 得到每个墨迹像素的笔宽半径场；
   - `skeletonize(canvas)`：优先 scikit-image，不可用时回退 OpenCV 3×3 十字形态学细化（最多 32 轮）；
   - 8 邻域计数得到端点数 `endpoints`（度=1）与分叉像素簇 `junctions`（度≥3 连通域数）。
3. **骨架图追踪、笔画合并与规范化**（`src/mogu/corpus/stroke_geometry.py`）：
   - **图构建**：对细化骨架建立 8 邻域图，但对角线边仅在两个正交中间像素都不存在时保留，避免粗笔画拐角的三角捷径；度≠2 的像素聚类为端点/分叉节点；
   - **分支追踪**：从节点边界像素沿度=2 链追踪到下一个节点，保留真实边界像素作为端点（不用分叉簇质心，避免“不”等交叉字横画被质心拉弯）；
   - **交点簇收缩**：两个分叉节点之间长度 ≤8px 的短连接（粗交叉线细化后常产生多个相邻分叉）合并为一个 supernode；穿过 supernode 的连接两端先裁掉 2.5px 骨架扭曲段再桥接；
   - **交点配对**：在每个分叉节点按延长切向（取分支 35% 长度、最多 14px 的稳定段，避开像素钩角）枚举配对，使横/竖/撇等直通方向延续；拐角不配对，保留为真实笔画端点；不同书体有不同配对角阈值（楷 72°、行 92°、草 105°）；
   - **预期笔画数规范化**：用 chassis `stroke_count` 约束；先剔除刷毛碎屑/二值断片，再按“共享交点优先 + 小间隙直通”两轮贪心合并碎片（楷 5px、行 10px、草 14px 最大间隙）；楷/隶/篆若仍少于期望，在 ≥45° 最锐内部折角处拆分；行/草不拆连笔；
   - **中心线简化**：先在归一 0..1000 em 空间做 2 次端点保持的 [0.25,0.5,0.25] 轻度平滑，再用 Ramer-Douglas-Peucker（楷/隶/篆 10em、行 11em、草 12em）；直笔保留至少 4 个弧长采样点以承载压力/宽度剖面；
   - **曲线拟合**：在 ≥55° 且两腿 ≥18em 的折角处切分平滑段，每段用 Schneider 最小二乘三次 Bézier 拟合（迭代重参数化 + 最大误差递归分裂；楷/隶/篆误差 16em、行 18em、草 20em）；输出 `centerline_bezier` 分段控制点 `p0/c1/c2/p1` 与 `centerline_fit` 统计。
4. **逐笔画关键点**（坐标映射到 0..1000 归一空间）：
   - `entry_pt`、`exit_pt` 与 `body_samples` 来自简化后中心线（`body_samples = simplified[1:-1]`，点数随字形稀疏变化，不再固定 8 点）；
   - 沿原始骨架路径弧长重采样 12 点读取 `dist` 得到 `pressure_envelope`（除以均值）；
   - 沿简化中心线各点读取 `dist` 得到 `width_samples_em`（总宽，em），供桥接层保留提按宽度剖面；
   - `r_left_mean = r_right_mean = mean(dist samples)`（暂不区分左右锋）；`turn_pts` 来自 Bézier 折角检测；
   - `centerline_simplified`、`centerline_bezier`、`centerline_fit` 写入 stroke keypoints；`arc_chord_ratio = 简化中心线弧长 / 弦长`；弦角取首尾点；折角/弯曲较大时用拟合曲线保留形状；
   - 若图追踪未得到任何路径，回退用骨架首尾生成一条 `dian` 笔画。
5. **笔画类别分类**（角度 `|ang|`、`chord_norm`、方向）：
   - `|ang| ≤ 22°`：`chord_norm < 60 且 |ang| > 12` → `dian`，否则 `heng`；
   - `||ang|-90°| ≤ 20°` → `shu`；
   - `chord_norm < 55 且 |ang| > 25` → `dian`；
   - `dy < 0, dx > 0` → `ti`；`dx < 0, dy ≥ 0` → `pie`；`dx ≥ 0, dy ≥ 0` → `na`；其余 → `dian`。
   - 若 Hough 未提出任何线段但骨架像素 ≥2，回退用骨架首尾生成一条 `dian` 笔画（12 点压力恒 1.0）。
6. **结构层特征**（在归一画布上）：
   - `ink_bbox`（映射回 0..1000）；
   - `optical_centroid`：以 `dist` 为权重的像素质心；
   - `zhonggong_ratio`：以字框中心为中心、边长 `108*0.5=54` 的中心正方形的墨迹量 / 全字墨迹量；
   - `aspect_ratio = 紧框宽/高`；
   - `lr_ratio = 质心左侧墨迹像素占比`，`tb_ratio = 质心上方占比`；
   - `component_slots`：8 邻域连通域按面积降序取前 6 个，记录 `bbox`、`centroid`、`area_ratio`；
   - `ids_operator` / `benchmark_stroke_count` / `stroke_count_delta = 当前段数 - 基准笔画数`（无基准为 null）。
7. **笔画层与风格层**：
   - `thick_thin_ratio = P85(骨架处 dist) / max(1.2, P25(...))`，截断到 `[1,4]`；
   - `corner_pause_index = 分叉处平均半径 / 骨架中位半径`（无分叉为 1），截断 `[0.5,2.5]`；
   - `ligature_rate = 分叉点簇数 / max(1, 段数)`，截断 ≤1；
   - `kangjian_deg`：长横（`heng` 且 `chord_norm ≥ 110`、弧率 <1.12）角度中位数；无长横用短横（-18°..16°、60..110）中位数，再无为 0；
   - `arch_ratio = 长横弧率中位数`（无则 0）；
   - `wobble_rms_px = 长横/竖的 arch*chord_norm 中位数`（无则 0）；
   - `wavy_strokes_count`：`wobble > 6.5` 的数量；
   - `ink_density = min(0.95, 墨迹像素 / (紧框像素 * 1.35))`。

### 3.3 输出
`corpus_stage1`：
- 基本：`record_id/source_id/dataset_id/char/script/calligrapher`；
- 状态：`status ∈ {ok, no_ink, no_image, image_decode_failed, crop_invalid, extract_error}`，`quality_grade` 透传 Stage 0；
- `ink_bbox_json`、`stroke_count`；
- `structural_json`：`ink_bbox / optical_centroid / zhonggong_ratio / aspect_ratio / lr_ratio / tb_ratio / ids_operator / component_slots / benchmark_stroke_count / stroke_count_delta` 等；
- `style_json`：`kangjian_deg / arch_ratio / thick_thin_ratio / ligature_rate / corner_pause_index / ink_density / wobble_rms_px / wavy_strokes_count / has_horizontal_stroke` 等；
- `stroke_keypoints_z`：zlib 压缩的 stroke keypoints JSON 数组（每条含 `stroke_idx, stroke_class, entry_pt, body_samples, turn_pts, exit_pt, pressure_envelope[12], r_left_mean, r_right_mean, chord_angle_deg, arc_chord_ratio, width_samples_em, centerline_simplified, centerline_bezier, centerline_fit`）；`structural_json` 不含新字段，`skeleton_stats.stroke_geometry` 记录图节点/分支数、合并/拆分/删除数与拟合容差（在 Stage 1 返回对象的统计中，便于诊断）。

### 3.4 边界
- 骨架图合并得到的是**无书写方向、无真实笔顺**的几何 spine；`stroke_count` 是合并后的几何笔画段数（已用 chassis `stroke_count` 规范化，但不等同于专家笔顺标注），`stroke_count_delta` 仍作基准参考。
- 行草牵丝与楷书折笔在二值骨架中会粘连，`ligature_rate` 是分叉点簇数/段数的代理；复杂篆草需要更细的笔画分离模型。
- 无原图或解码失败的字仍写 stub 行，保证 `corpus_stage0/1/2/...` 行数一一对齐。

---

## 4. Stage 2：书体先验优化与方向规范化

**代码位置**：`src/mogu/corpus/stage2.py`（`optimize_stage1_features`、`canonicalize_stroke_direction`）  
**表**：`corpus_stage2`（PK `record_id`）  
**命令**：`python -m mogu.cli corpus stage2 --workers 2`（或 `corpus stage23`）

### 4.1 输入
- `corpus_stage1` 中 `status='ok'`（非 ok 行透传为 `stage1_<status>` stub）。
- 解压 `stroke_keypoints_z`、读取 `structural_json`、`style_json`、`script`、`char`、`calligrapher`。

### 4.2 内部流程与算法
1. **书体规范化**：`canonical_script` 将标签归入 `kai / running / cursive / clerical / seal`，否则 `unknown`；规则分流：
   - `kai / clerical / seal` → `orthodox_hv_prior`；
   - `running / cursive` → `running_cursive_adaptive`；
   - 其他 → `unknown_adaptive`。
2. **笔画方向规范化（所有书体）**：按 `stroke_class` 定义目标方向（图像坐标 x 右、y 下）：

| 笔画类别 | 目标方向角 | 说明 |
|---|---|---|
| `heng` | 0° | 左 → 右 |
| `shu` | 90° | 上 → 下 |
| `pie` | 135° | 右上 → 左下 |
| `na` | 45° | 左上 → 右下 |
| `ti` | -35° | 左下 → 右上 |
| `dian` | 向下为主 | 近水平点优先向右 |

   对每条笔画比较当前方向与目标/反向的角差，若反向更接近则反转 `body_samples`、`pressure_envelope`、`turn_pts`、`centerline_simplified` 与 `width_samples_em`，并反转/交换 `centerline_bezier` 各段控制点 `p0↔p1, c1↔c2`，交换 `r_left_mean/r_right_mean`；写入 `stage2_direction_normalized=true` 与 `stage2_reversed`。
3. **楷/隶/篆横竖轴有界阻尼（`orthodox_hv_prior`）**：
   - 只选 `stroke_class in {heng, shu}`、弦长 `chord ≥ 70`、`arc_chord_ratio ≤ 1.15` 的候选；
   - 方向粗筛：横 `|ang| ≤ 28°`，竖 `|ang-90°| ≤ 18°`；
   - 若同字同类候选 ≥2：目标角取中位数；偏差 ≤10° 用系数 0.22，>10° 用 0.35，单次最大修正 6°；
   - 若只有 1 条候选：目标角用书体先验（楷 `-3.5°`、隶 `-1.5°`、篆 `0°`；竖统一 90°），系数 0.10，最大修正 2°；
   - 仅当 `|delta| ≤ 25°` 且 `|adj| ≥ 0.2°` 才绕笔画质心旋转，同时旋转 `centerline_simplified/turn_pts/centerline_bezier` 控制点，保留扛肩角与篆书弧线，不硬拉平到 0°/90°。
4. **行/草/未知书体自适应**：仅执行方向规范化，不做横竖轴旋转；记录与正交书体同样的 `axis_jitter_before = axis_jitter_after` 诊断值，保留连笔、弧线和原始几何，不伪造书体标签。
5. **几何重拟合**：方向反转/轴旋转后，用 `simplify_and_fit_em` 对笔画重新执行 RDP 简化与三次 Bézier 拟合；若笔画已带 `centerline_simplified/centerline_fit`（新版 Stage 1）更新 `entry_pt/body_samples/exit_pt`，旧格式且未改动的行草样本保留原采样以兼容。`prior_log.geometry_fit` 记录 `beziers_fitted / cubic_segments / centerline_points_in / centerline_points_out`。
6. **重算风格量**：重新计算 `kangjian_deg`（长横优先中位角，无长横用短横）、`has_horizontal_stroke`；`wobble_before = wobble_after`（直段旋转不改变弧率，诚实记录）；`prior_log` 记录 `direction_fixes / axis_adjusted / axis_candidates / axis_jitter_before_deg / axis_jitter_after_deg / rule_mode / ligatures_preserved` 等。

### 4.3 输出
`corpus_stage2`：
- `status`（`ok` 或 `stage1_<status>`），`stroke_count`；
- `strokes_z`：zlib 压缩优化后笔画 JSON（含 `stage2_direction_normalized`、`stage2_reversed`、`stage2_axis_correction_deg`，以及重拟合后的 `centerline_simplified / centerline_bezier / centerline_fit / width_samples_em`）；
- `structural_json`：透传 Stage 1 结构层；
- `style_json`：更新后风格层，追加 `stage2` 日志；
- `prior_log_json`：完整规则日志；
- 审计列：`rule_mode`, `quality_grade`, `direction_fixes`, `axis_adjusted`, `axis_jitter_before_deg`, `axis_jitter_after_deg`, `wobble_before`, `wobble_after`。

> 全量参考：390,347 行；`ok` 390,336，`stage1_no_ink` 11；`unknown_adaptive` 321,712、`running_cursive_adaptive` 46,436、`orthodox_hv_prior` 22,188；正交书体调整 107,050 条横竖骨架，轴抖动均值 11.2954° → 8.2461°（-27.0%），方向翻转校验 0 次。

### 4.4 边界
- 轴稳定只作用于直骨架段；`wobble_rms_px` 来自骨架弧率代理，旋转不改变该值，真实改善看 `axis_jitter_*`。
- Stage 1 没有真实笔顺与左右锋区分，Stage 2 不恢复笔顺。

---

### 4.5 缺失书体标签的保守回填（`corpus infer-scripts`）

部分采集数据集（CalliTrain / CalliBench 的若干导出）缺少 `script` 字段，Stage 2 会将其归入 `unknown` 自适应规则，Stage 3 统计时计入 `unlabeled_skipped`。`corpus infer-scripts` 按名家（`calligrapher`）聚合其**已有标注**样本，仅当主书体支持数 ≥ `--min-support`（默认 3）且纯度 ≥ `--purity`（默认 0.8）时，才把该名家其余未标注样本回填为该主书体，来源记为 `script_source=inferred_calligrapher_majority(k/n)`；证据不足的名家与匿名样本保持未标注。

默认仅只读演练并输出可回填行数；加 `--write` 会同时更新 `corpus_characters.script` 与 `corpus_stage1.script`（便于 Stage 2 直接读取），**随后必须重跑 `corpus stage2`**（Stage 2 会按书体先验重新优化笔画并写入 `corpus_stage2.effective_script`），再运行 Stage 3 及下游。全库只读演练（2026-12-23）：312 位有名家样本的名家中 171 位可回填，覆盖 47,112 行，其余 321,714 行保持不变。

## 5. Stage 2B：专家维度形态层

**代码位置**：`src/mogu/corpus/morphology.py`（`extract_stroke_morphology`、`extract_page_layout`、`extract_ink_tone_from_crop`、`assemble_morphology`）  
**表**：`corpus_morphology`（PK `record_id`）  
**命令**：`python -m mogu.cli corpus morphology --workers 2 --out corpus/harvested/morphology_summary.json`（`stage23` 现为 stage2 → morphology → stage3）

### 5.1 输入
- 每页一个 worker 任务：读 `corpus_characters` 的全部同页字符（含 `bbox_norm`、`line_index`、`char_index`）+ `corpus_images` 外部缓存原图（按页仅解码一次）。
- `corpus_stage2` 的 `strokes_z`（笔顺为 Hough spine 顺序，非真实笔顺）、`structural_json`（部件槽位、质心）。

### 5.2 内部流程与算法
输出 `morphology_json` 由三块组成：`stroke_morphology`、`page_layout`、`ink_tone`，最终汇总成 51 个数值 `metrics`（`MORPHOLOGY_KEYS`）。

#### 5.2.1 笔画动作/拓扑（`extract_stroke_morphology`）
1. **笔画类别分布**：统计六类 `heng/shu/pie/na/dian/ti` 计数与占比；归一化熵 `H / ln(6)`。
2. **相邻转移**：按启发式笔画顺序统计相邻类别对 `a>b` 的次数与总转移数（如 `heng>shu`）。
3. **长度/主笔**：逐笔弦长 `chord = dist(entry, exit)`；`length_ratios = chord / sum(chords)`；`length_ratio_cv = std/mean`；`max_stroke_ratio`；主笔取最长笔画，记录其 `length_ratio / order_position / mid_x_norm / mid_y_norm`。
4. **起收笔动作**：
   - 起笔方向角 `atan2(body[0]-entry) - chord_angle`，收笔 `atan2(exit-body[-1]) - chord_angle`，取绝对值均值；
   - 端部压力比 `entry_tip_ratio = env[0]/median(env)`，`exit_tip_ratio = env[-1]/median(env)`；
   - `pointed_tip_ratio`：所有起/收端中 `ratio ≤ 0.70` 的占比；`swollen_tip_ratio`：`ratio ≥ 1.30` 占比（`≤0.70=尖锋/露锋`，`≥1.30=顿笔/圆钝`）。
5. **提按节奏（12 点压力包络）**：
   - `pressure_peak_index_mean`：峰值位置（0..1）；
   - `pressure_peak_count_mean`：局部极大且 `> mean*1.05` 的峰数；
   - `pressure_rise_ratio_mean = mean(后半段)/mean(前半段)`；
   - `pressure_asymmetry_mean = (mean(后4点)-mean(前4点))/mean(全12点)`。
6. **转折方式**：
   - Stage 2 笔画为 Hough 直段，段内 `turn_pts=[]`，所以主代理改为**连接笔画对弦角差**：对每条最近端点/中点距离 ≤40（0..1000 归一单位）的笔画对，计算 `turn = min(|Δangle|, 180-|Δangle|)`；
   - `turn >= 20°` 计入连接转角；其中 `>=45°` 为方折，`20°..45°` 为圆转：`square_turn_ratio = n45 / n20`，`round_turn_ratio = 1 - square_turn_ratio`；
   - 段内转角与曲率仍保留在 `curvature_deg_per_1000` / `intra_stroke_*` 供审计。
7. **连接拓扑图**：每笔取 `{entry, mid, exit}` 3 个节点，笔画间最小点距 ≤ `THRESH=40` 连边；统计 `connected_pair_count / mean_degree / isolated_stroke_ratio / ligature_length_mean / ligature_turn_angle_mean_deg`；`order_source="hough_spine_order"`。
8. **部件结构/重心**：由 Stage 1 `component_slots` 的 `area_ratio` 计算 `component_count / component_area_entropy / max_component_area_ratio`；由 `optical_centroid` 得 `centroid_offset_x = x/1000 - 0.5`、`centroid_offset_y = y/1000 - 0.5`；保留 `ids_operator / stroke_count_delta`。

#### 5.2.2 页面布局（`extract_page_layout`）
输入为同页 `corpus_characters.bbox_norm`，不读图：
1. **列聚类**：若 ≥80% 字符有 `line_index`，直接按 `line_index` 分组；否则按 x 中心排序做贪心聚类，阈值 `max(0.45*中位字宽, 0.06)`（允许轻微倾斜）。
2. **列内排序与轴拟合**：每列按 y 中心排序；对列内中心拟合 `x = a*y + b`（最小二乘），得到列轴斜率角 `|atan(a)|` 和残差 RMS / 中位字宽（摆动 `line_axis_sway_norm`）。
3. **字距与行距**：
   - 字间距 `gap = max(0, next_top - current_bottom)`，`char_gap_ratio = gap / 中位字高`；
   - 行内中心距 `pitch = next_yc - current_yc`，`char_pitch_ratio = pitch / 中位字高`；
   - 列间距 `line_pitch_ratio = 相邻列中心 x 距离中位数 / 中位字宽`；
   - 字面占比 `glyph_area_norm / glyph_width_norm / glyph_height_norm`；
   - 页级 `page_glyph_size_cv = 字高 CV`、`line_count`、`chars_per_line_mean`。
4. 无 bbox（HCSU 独立字）返回 `available=false, reason=no_bbox`，不计入统计。

#### 5.2.3 灰度墨色/飞白（`extract_ink_tone_from_crop`）
1. 对页图按 bbox 裁剪、最长边缩到 ≤160；复用 Stage 0 的 Otsu 极性判定与 mask 清理。
2. **墨色灰度**：`dark_ink` 时 `darkness = 1 - gray/255`，`light_ink` 时 `darkness = gray/255`；在墨迹 mask 内统计 `mean/std/p10/p90`；`ink_tone_contrast = 墨迹平均暗度 - 背景平均暗度`。
3. **飞白代理**：3×3 闭运算补小孔，`flying_white_ratio = 新增闭孔像素 / 闭运算后墨迹面积`。
4. **枯笔/淡墨代理**：取墨迹外轮廓填充的完整剪影，统计其中 `darkness < 0.60 * p90` 的面积占比 `dry_brush_ratio`（会把封闭部件内部空白计入，属轮廓级代理）。
5. 无图/平坦/无墨返回 `image_missing` / `flat_image` / `no_ink`。

### 5.3 输出
`corpus_morphology`：
- `record_id`, `source_id`, `dataset_id`, `char`, `effective_script`, `status`, `ink_status`, `created_at`；
- `morphology_json`：`schema_version="mogu-corpus-morphology/1.0"`，包含：
  - `stroke_morphology`（`stroke_class_distribution`、`stroke_class_transitions`、`length_profile`、`entry_exit_profile`、`pressure_rhythm`、`turn_shape`、`connection_topology`、`structural_morphology`、逐笔 `stroke_details`、`metrics`）；
  - `page_layout`（9 项布局指标 + 状态）；
  - `ink_tone`（7 项墨色指标 + 状态 + 定义说明）；
  - `metrics`（51 项统一扁平指标）、`extraction_notes`。
- 51 项指标分组：6 类笔画占比+熵+转移数(8)、长度/主笔(4)、起收笔(5)、提按(4)、转折(5)、连接拓扑(5)、部件/重心(4)、布局(8)、墨色(7)；布局记录另存 `char_pitch_ratio`（不计入 51 主指标）。其中 36 项可由原型笔画几何计算并带容差/权重，8 项章法经 `layout_hints`、7 项墨色经材质提示消费。

### 5.4 边界
- 笔序/连接图来自 Hough 骨架顺序与端点/中点距离（阈值 40/1000），不是真实笔顺；对断笔和粘连敏感。
- 方折/圆转是连接笔画对弦角差代理，不等同于真实弧笔曲率；真实曲率作为 `curvature_deg_per_1000` 单独保留。
- 页级布局假设竖排按列聚类，横排/多栏会退化；HCSU 无 bbox，布局指标缺失。
- 飞白/枯笔是图像灰度代理，不能等同于宣纸/拓本物理墨色；无原图时仅写 stub。

---

## 6. Stage 3：统计骨架库与名家资产

**代码位置**：`src/mogu/corpus/stage3.py`（`run_stage3`、`_observed_char_record`、`_unseen_char_record`、`_build_category_master`）  
**表**：`corpus_stage3`、`corpus_stage3_category_masters`、`corpus_stage3_master_assets`  
**导出**：`os/v2/layer1_categories/corpus_stage3/<cat>/{full_charset.jsonl,master_skeleton.json}`、`os/v2/layer2_masters/corpus_stage3/<cat>/<master_key>.json`  
**命令**：`python -m mogu.cli corpus stage3 --out corpus/harvested/stage3_summary.json`

### 6.1 输入与过滤
- `corpus_stage2 s2 JOIN corpus_stage0 s0`，条件：
  - 默认：`s2.status='ok' AND s0.production_eligible=1`（Stage 0 A 级 + `authentic/copy_A`）；
  - `--include-reference` 放宽为 `s0.provenance_class in ('authentic','copy_A')` 的 A/B；
  - 显式书体属于 `kai/running/cursive/clerical/seal` 才进入分类统计，SQL 层过滤；其余准入行计入 `unlabeled_skipped`，不强行归类。
- `LEFT JOIN corpus_morphology` 读取 `metrics` 形态指标。
- Layer-0 结构底盘 `layer0_structural/chassis_10k.jsonl`（10,200 字）：提供 `char / ids / ids_operator / components / stroke_count / stroke_order_priors / in_gb2312`。

### 6.2 内部流程与算法
1. **页面均衡权重**：`src_weight[source_id] = 1 / max(1, 该页准入字符数)`；聚合时每个字用该权重，避免大幅面多字页支配统计。
2. **在线加权统计 `WStat`**：维护 `n, sw=Σw, sw2=Σw², swx=Σw·x, swx2=Σw·x²`；输出：
   - `mean = swx/sw`；
   - `var = max(0, swx2/sw - mean²)`；
   - `n_eff = sw²/sw2`。
3. **分类聚合（5 类）**：每类累计 11 项宏指标（`aspect, zhonggong, kangjian, stroke_count, thick_thin, ink_density, arch, ligature, wobble, stroke_radius, stroke_len`）、6 类笔画原子 `StrokeAtomAcc`（角度/弦弧比/弦长/半径的加权均值方差 + 12 点压力包络均值/方差）、51 项 morphology 的 `WStat`、按 `(部件, 语义槽位)` 聚合的 `radical_bank` 与代表字、按字分组 `by_char`。
   - **部件槽位几何**：对 `⿰/⿱/⿲/⿳/包围/单一` 等 IDS 操作符，使用 `OP_SLOT_LAYOUTS` 生成各语义槽位框。左右/上下两部件先用笔画 bbox 中点坐标排序，取中间区域最大空白间隙作为自适应分割线（向模板边界轻微正则化），解决真迹整体偏移/缩放；三部件与包围结构按包含它的最小槽位框归类（包围内框优先，外框笔画留在 `outer`；越界笔画按归一化边界距离归最近槽）。每个 `(部件, slot)` 仅保留最佳 exemplar 中属于该槽位的笔画，生成 `radical_bank` 的 `strokes`、`stroke_kind_signature`、`stroke_count`、`bbox_em`（实际部件笔画 bbox）、`width_ratio`、`height_ratio`、`aspect_ratio` 与 provenance 字段；不再把整字笔画复制给每个部件或统一标 `single`。
   - **整字 exemplar 笔画**：对每个字的最佳 exemplar 另存压缩后的整字 `exemplar_strokes`（`kind/centerline_em/widths_em`），随 `full_charset.jsonl` 与 DB `record_json` 导出，供未见字拟合在没有旧 L1 `skeleton.jsonl` 时作为完整基础骨架。
4. **经验贝叶斯收缩**（均值/方差）：
   \[
   \alpha = \min(0.95, n/(n+6)) \quad(\text{单字})
   \]
   \[
   \mu = \alpha\mu_{obs} + (1-\alpha)\mu_{prior}
   \]
   \[
   \sigma^2 = \alpha\sigma^2_{obs} + (1-\alpha)\sigma^2_{prior} + \alpha(1-\alpha)(\mu_{obs}-\mu_{prior})^2
   \]
   - 观测字有支持时向所属书体先验收缩；`source = observed`（n≥3 且 ≥2 个作品页）或 `mixed`；`confidence = cat_conf * (0.35 + 0.65*alpha)`。
   - 单字形态指标按同一 α 收缩：有书体先验时 `source=shrunk_to_category`，无先验则 `raw`；缺字写 `category_prior`。
5. **无观测字（`chassis_prior`）**：
   - 笔画数均值 `= chassis_stroke_count * SCRIPT_STROKE_RULES[cat].mean_scale`，方差用 `var_base`；`min_allowed/max_allowed` 按书体比例上下界；
   - 书体规则：楷 1.00/0.90..1.15、隶 0.98/0.85..1.15、篆 1.04/0.82..1.25、行 0.86/0.60..1.10、草 0.54/0.25..1.00；
   - 比例/笔画统计直接用书体 macro 先验；部件槽位用 `OP_SLOT_LAYOUTS` 的 IDS 布局均值，`box_var=42.0`；
   - `confidence = 0.30 * cat_conf`，明确不伪造观测。
6. **部件槽位（观测字）**：`box_var = 18 + 24*(1-alpha)`，槽位框来自 IDS 操作符布局（`OP_SLOT_LAYOUTS`），随支持度增大方差缩小。
7. **书体主骨架**：每类输出 `macro_metrics`、`morphology_macro`（51 项均值/方差/样本数/有效样本数）、6 类笔画原子、`radical_bank`（按权重取前 50）、`exemplars`（前 32 字）、`source_stats`；分类置信度：
   \[
   conf = \min(0.98,\ 0.30 + 0.65(1 - e^{-n_{eff}/120}))
   \]
8. **名家资产**：按 `(calligrapher, script_category)` 聚合，使用同一页面权重：
   - 先验强度 `PRIOR_STRENGTH=25`，\[
     \alpha_{master} = \min(0.95, n/(n+25))
     \]
   - 11 项宏指标、笔画原子（角度/弧比/弦长/半径/压力包络）、morphology 均向书体先验收缩；输出 `raw_macro_metrics` 与收缩后 `macro_metrics`、`raw_stroke_atoms` 与收缩后 `stroke_atoms`、`morphology_macro`（含 raw/收缩）、部件库前 30、代表字前 8；
   - `master_key = "m_" + sha1(calligrapher+"|"+cat)[:12] + "_" + cat`；按 `glyph_count` 降序写库与导出 JSON。
9. **导出**：每类写 `full_charset.jsonl`（10,200 行，含 observed/mixed/chassis_prior）与 `master_skeleton.json`；写 `index_summary.json`、`index.json`；重复运行先 `DELETE` 三张表再重建，保证幂等。

### 6.3 输出
- `corpus_stage3`（5×10,200=51,000 行）：`script_category, char, in_gb2312, ids, ids_operator, components_json, source, support_count, work_count, master_count, confidence, stroke_count_prior_json, proportion_stats_json, component_slots_json, stroke_order_priors_json, stroke_stats_json, morphology_stats(record_json 内), top_masters_json, record_json, updated_at`。
- `full_charset.jsonl` 行字段：`schema_version, char, script_category, in_gb2312, ids, ids_operator, components, component_slots, stroke_count_prior, stroke_order_priors, proportion_stats, stroke_stats, morphology_stats, exemplar_support_count, work_count, master_count, n_eff, shrink_weight, source, confidence, weighting_mode, top_masters, exemplar_record_id, exemplar_source_id, exemplar_strokes, updated_at`。
- `corpus_stage3_category_masters`（5 行）+ `master_skeleton.json`：`macro_metrics, morphology_macro, morphology_dimensions, stroke_atoms, radical_bank, exemplars, source_stats`。
- `corpus_stage3_master_assets`（606 条）+ 名家 JSON：`calligrapher, script_category, glyph_count, work_count, support_chars, confidence, shrink_weight, prior_strength, weighting_mode, macro_metrics, raw_macro_metrics, morphology_macro, stroke_atoms, raw_stroke_atoms, radical_bank, exemplars, master_key`；`radical_bank` 每条包含 `component, slot, count, weight, source_glyph_id, source_record_id, calligrapher, stroke_count, confidence, stroke_kind_signature, bbox_em, width_ratio, height_ratio, aspect_ratio, strokes[]`（`radical-proto/2.0`）。

> 全量参考：准入 58,314 行（unlabeled_skipped 298,763）；51,000 骨架行（observed+mixed 合计约 22,729，其余 chassis_prior）；606 条名家资产覆盖 421 位书家。

### 6.4 边界
- 仅统计显式标书体的生产准入样本；未标书体行不归类，`chassis_prior` 占比较高是数据事实。
- 笔画原子统计不含真实笔顺方向与提按时序；名家资产是统计先验资产，不是可直接渲染的矢量笔画库。
- `radical_bank` 现已带笔画几何与语义槽位，但槽位归属是按自适应间隙/模板槽位框与笔画 bbox 中点做的确定性启发式，跨槽长笔画/复杂包围结构可能误分；几何仍是最佳 exemplar 的统计原型，不是逐部件平均矢量。

---

## 7. 下游环节 A：Morphology 先验桥接

**代码位置**：`src/mogu/compose/morphology_prior.py`  
**输出对象**：`morphology-prior/1.0`（供 `request_builder`、检索、字体排版消费）

### 7.1 输入与优先级
- 类别先验：`os/v2/layer1_categories/corpus_stage3/{script}/master_skeleton.json` 的 `morphology_macro`；
- 名家先验：`os/v2/layer2_masters/corpus_stage3/{script}/{master_id}.json`（先按文件名精确匹配，再按 `master_key`/`calligrapher` 匹配）；
- 单字观测：`full_charset.jsonl` 中该 `char` 的 `morphology_stats`；判定 `char_observed`：任意项 `source != category_prior` 且 `n>0`（或 source 为 `raw/observed/mixed/shrunk_to_category`）。
- 优先级：**char_observed > master > category**；待合并键为三者并集。`source` 强制标注为 `raw/...`（char）、`master_prior`、`category_prior`，避免来源字段互相污染。

### 7.2 输出结构
```json
{
  "schema_version": "morphology-prior/1.0",
  "script": "kai", "char": "永", "master_id": "m_...",
  "sources": {"category": true, "master": true, "char": true, "char_observed": true,
               "metric_count": 51, "vector_metric_count": 36, "layout_metric_count": 8, "material_hint_count": 4},
  "metrics": {"entry_tip_ratio_mean": {"mean": 0.92, "var": 0.01, "n": 5, "source": "raw",
               "tolerance": 0.2, "weight": 0.9}, "...": {}},
  "layout_hints": {"glyph_area_norm": 0.07, "char_gap_ratio": 0.23, "line_pitch_ratio": 1.97, "...": 0.0},
  "material_hints": {"dry_edge_crispness": 0.51, "water_load": 0.41, "tip_ink": 0.96, "belly_ink": 0.85}
}
```
- **36 个几何可计算指标附带 `tolerance` 与 `weight`**（与 Yanshi 的 `MORPHOLOGY_TOLERANCES/WEIGHTS` 对齐）：在原有 24 项（笔画类占比/熵、弦长 CV/最大笔比、起收笔比值/尖端比、压力峰位/峰数/升降/不对称、方折/圆转比、平均度/孤立率、部件熵/最大占比、重心偏移）基础上，新增 `transition_pair_count / main_stroke_position / main_stroke_y_norm / entry_angle_abs_mean_deg / exit_angle_abs_mean_deg / turn_max_angle_mean_deg / turn_mean_angle_deg / curvature_deg_per_1000 / connected_pair_count / ligature_length_mean / ligature_turn_angle_mean_deg / component_count` 12 项动作拓扑与曲率指标。容差如熵 0.12、类占比 0.18、最大笔 0.06、端部 0.20、方折 0.18、重心 0.08、连接角 15–18°、主笔位置 0.25；权重端部/方折 0.9、弦长 CV 0.8、峰位 0.7 等。
- **分布自适应容差**：`effective_tolerance(tol, var) = min(2.5*tol, tol + 0.5*sqrt(max(0,var)))`；先验方差越大，允许偏离均值越多，避免只把样本硬拉到点均值；Python 检索相似度与 Yanshi 能量共用同一公式。
- **布局提示 8 项**：`glyph_area_norm, glyph_width_norm, glyph_height_norm, char_gap_ratio, line_pitch_ratio, line_axis_slope_abs_deg, line_axis_sway_norm, page_glyph_size_cv`；布局记录另存 `char_pitch_ratio`（不在 51 项主指标内，可按需作为 hint 读取）。
- **材质提示 4 项（7 项墨色全部参与）**：
  - `dry_edge_crispness = clamp(0.25 + 2.2*flying_white + 1.4*dry_brush + 0.30*ink_range + 0.15*ink_std, 0.05, 0.95)`；
  - `water_load = clamp(0.55 - 1.2*dry_brush - 1.6*flying_white - 0.30*ink_std - 0.25*ink_range, 0.15, 0.85)`，其中 `ink_range=p90-p10`；
  - `tip_ink = clamp(0.68 + 0.35*contrast + 0.12*max(0, p90-0.5), 0.55, 0.95)`；
  - `belly_ink = clamp(0.55 + 0.35*ink_tone_mean + 0.10*p10, 0.55, 0.95)`。
- **原型相似度**：`extract_prototype_morphology(proto)` 从原型 `strokes[].centerline_em / widths_em / kind / component_slot` 按 Stage 2B 同定义计算 36 项代理（entry/mid/exit 连接图阈值 40/1000、弦相对起收笔角、折线曲率、主笔位置/中点 y、槽位面积熵/最大占比、光心偏移、相邻笔画类转移数）；`morphology_similarity(prior, proto)` 使用 `effective_tolerance` 返回：
  \[
  sim = 1 - \frac{\sum_k w_k \cdot \min(1, |f_k - \mu_k|/\tau^{eff}_k)}{\sum_k w_k} \in [0,1]
  \]
  其中 `τ_eff = effective_tolerance(τ_k, var_k)`。

---

## 8. 下游环节 B：请求组装与偏旁原型检索

**代码位置**：`src/mogu/compose/request_builder.py`、`src/mogu/retrieve/index.py`  
**输出**：`style-fit-request/1.0` JSON（含 `request_sha256`）

### 8.1 `build_style_fit_request` 输入与流程
1. **骨架元数据**：
   - 优先读旧路径 `layer1_categories/{script}/skeleton.jsonl` 中该字；
   - 缺失时回退读 Stage 3 `corpus_stage3/{script}/full_charset.jsonl` 行，抽取 `char/ids/ids_operator/components/component_slots/stroke_count_prior/stroke_order_priors/proportion_stats/stroke_stats/morphology_stats/exemplar_strokes` 并标 `version=corpus-stage3/1.0`；若 `exemplar_strokes` 非空则同时映射为 `skeleton_prior.strokes`，让 Yanshi 直接以该字最佳真迹 exemplar 为完整基础骨架；
   - 若旧 skeleton 存在且拿到 morphology prior，则用 prior 指标覆盖 `morphology_stats` 并记录 `morphology_source`。
2. **morphology prior**：调 `build_morphology_prior(cfg, script, char, master_id)`；无任何 stage3 数据时返回 None，保持旧请求兼容。
3. **风格包**：读 `layer2_masters/{master_id}/style_pack.json`（不存在则该字段为 null 并走大类骨架默认路径）；把 mogu 风格包转换成 Yanshi `callig_style_pack` IR（`StylePackIr`）。
4. **偏旁原型检索**：调用 `retrieve_for_char(cfg, master_id, chassis_rec, top_k=5, allow_imitation, morphology_prior, script=script)`。
5. **权重归一**：
   ```text
   has_direct_radical = retrieval.radical_available
   small_sample = style_pack.glyph_count < shrinkage_prior_strength
   raw_weights = {
     radical: has_direct_radical ? 0.45 : 0.20,
     stroke:  small_sample ? 0.40 : 0.30,
     struct:  small_sample ? 0.15 : 0.30,
     material: 0.15,
     morphology: morphology_prior ? 0.18 : 0.0
   }
   weights[k] = round(raw_weights[k] / sum(raw_weights), 4)
   ```
6. **Token priors**：对 style pack 的每个 `style_tokens` 项，按 `identified_rate` 生成 `constraint_weight = clamp(identified_rate, 0.1, 1.0)`。
7. **材质边界**：
   - 风格包 `material` 每项取 `median ± 2*MAD`（MAD 下限 0.05）写 `material_bounds`；
   - morphology 的 4 项 `material_hints`（由 7 项墨色合成）若对应键已存在拟合边界，则做 **65% 风格包 median + 35% morphology** 融合，区间取二者并集（min/max），并记录 `plate_median`、`morphology_median`、`source="blended_style_pack+morphology_prior"`；对应键缺失时直接以 `median ± max(0.05, 25%*value)`（限制 0..1）写入并标 `source=morphology_prior`。
8. **Skeleton prior 处理**：有缺失则用默认单字 chassis（`components=[{slot:"single", radical: char}]`）；输出 `provenance_versions`（skeleton/style_pack 版本与 SHA256、yanshi 版本）并计算整包 `request_sha256`。

### 8.2 输出 payload 字段
`schema_version="style-fit-request/1.0"`、`text`、`master`、`script`（mogu `kai/clerical/seal/running/cursive` 映射到 Yanshi 命名 `kaishu/lishu/zhuanshu/xingshu/caoshu`）、`style_pack`、`variant`、`num_candidates`、`allow_imitation`、`provenance_versions`、`weights`、`skeleton_prior`、`token_priors`、`material_bounds`、`retrieval`、`morphology_prior`（仅当存在）、`seed`、`style_strength`、`request_sha256`。

### 8.3 检索算法（`retrieve_for_char`）
1. **原型来源**：优先读旧 `layer2_masters/{master_id}/radical_bank.jsonl`（跳过 `synthetic`，`imitation_A` 默认跳过、`allow_imitation=true` 才允许且总分 ×0.5）；缺失或无几何时回退 `layer2_masters/corpus_stage3/{script}/{master}.json`（精确文件名或按 `master_key`/`calligrapher` 匹配），再补充读取 `layer1_categories/corpus_stage3/{script}/master_skeleton.json` 中名家 top-30 未覆盖的部件原型（类别兜底），`prototype_source="corpus_stage3_radical_bank"`。
2. **组件规范化**：`_normalize_target_components` 同时兼容旧 `components: [{radical, slot}]` 与 Stage 3 字符串列表 `["木","公"]`，按 `ids_operator` 映射槽位名（`⿰→left/right`、`⿱→top/bottom`、包围→`outer/inner` 等）。
3. 对每个原型：
   - **组件命中** `comp_hit`：目标 `radical == component_id` 且槽位相同 → 1.0；仅组件相同但跨槽（`allow_cross_slot`）→ 0.65；否则 0；
   - **笔画签名相似度** `sig_sim = stroke_signature_similarity(target_sig, proto.stroke_kind_signature)`；
   - **质量** `qual = proto.confidence`；
   - **morphology 相似度**（有 prior 时）`morph_sim, residuals = morphology_similarity(prior, proto)`；
   - 评分：
     \[
     \text{score}=
     \begin{cases}
     0.38\cdot comp + 0.24\cdot sig + 0.18\cdot qual + 0.20\cdot morph, & \text{有 prior}\\
     0.45\cdot comp + 0.30\cdot sig + 0.25\cdot qual, & \text{无 prior}
     \end{cases}
     \]
     若 `imitation_A` 再乘 0.5；`score ≤ 0.05` 丢弃。
4. 对每个入选原型，把属于该部件的笔画中心线与宽度用 `resample_centerline(..., k=12)` 重采样为 12 点几何，写入 `geometry.strokes`（带 `component_slot`/`component_id`）；`breakdown` 含 `component_hit / signature_similarity / quality / imitation_penalty`，有 prior 时加 `morphology_similarity`；候选带 `morphology_residuals`。
5. 按分数降序取 `top_k`；`radical_available = any(component_hit > 0)`，无匹配标记 `fallback_reason="no_matching_master_radical_fallback_to_L1"`；返回 `morphology_used` 与 `prototype_source`。

---

## 9. 下游环节 C：Yanshi style-fit 多候选生成

**代码位置**：`crates/yanshi-ink-physics/src/callig_fit_style.rs`、`callig_fit_morph.rs`、`callig_fit_ir.rs`  
**命令**：`yanshi-fit style-fit --request <style_request.json> --out-dir <dir>`  
**输出**：`PlateIr`（`kind="style_fit"`, `accepted=null`, `quality.evaluation_kind="target_free_prior"`）+ 每候选预览墨图与 `ir.json`

### 9.1 输入
- `StyleFitRequest`（`deny_unknown_fields`，字段含）：`text/char`、`script`、`master/master_id`、`style_pack`、`weights`、`skeleton_prior`、`token_priors`、`material_bounds`、`retrieval`、`morphology_prior`、`num_candidates`、`work_size_px`（默认 128，clamp 64..512）、`seed`、`style_strength`（clamp 0..1.5）、`allow_imitation`、`provenance_versions`、`request_sha256`。
- 基础骨架分辨率：
  1. `skeleton_prior.strokes`（每条含 `centerline_em`/`widths_em` 或 `points_em` → `build_planned_strokes_from_items` 映射到工作画布 8% 边距内）；
  2. 无骨架则用 `retrieval.prototypes[0].geometry.strokes`；
  3. 再无则用 Yanshi 内置字形表；都没有则跳过该字并写 warning。

### 9.2 内部流程
1. **参数与权重解析**：
   - `StyleEnergyWeights` 默认 `{struct_e:0.30, layout:0.25, stroke:0.25, radical:0.10, smooth:0.10, morphology:0.0}`；
   - 解析请求 `weights` 中 `struct_e/struct/layout/stroke/radical/smooth/morphology`；有 `morphology_prior` 且未显式给 morphology 时默认 0.12；无 prior 强制 0；所有项除以总和归一；若 `radical_available` 且无显式权重启用检索偏置（radical 0.24、smooth 0.08）。
2. **材质融合**：基础材质 water=0.45、tip_ink=0.88、belly_ink=0.72、dry_edge=0.35、size_scale=1.0；有 `style_pack` 时按 `style_strength` 线性混合目标材质（size_scale clamp 0.88..1.12 防膨胀）；若有 `material_bounds`（含 mogu 的 morphology 材质提示），逐项取 median/标量/二维中点覆盖对应字段。
3. **候选生成（`init_presets` 6 组全部参与竞争）**：
   - 预设为 `canonical_balanced / tight_zhonggong / expansive_open / slender_sharp / bold_monumental / flowing_arch`；每组给定 `scale_x/scale_y/width_mul/nib_angle_deg/nib_ar/arch_px/slant_deg/contrast` 八个参数；
   - 差异化的目标中宫/高宽比锚定：`tight_zhonggong` `0.86/1.14`、`expansive_open` `1.14/0.88`、`slender_sharp` `0.90/1.18`、`bold_monumental` `1.08/0.92`、`flowing_arch` `0.96/1.04`，`canonical_balanced` 走 `1.0/1.0`；
   - 六个预设全部执行求解与能量排序，再按 `total` 取前 `num_candidates` 个（`num_candidates < 6` 时不再提前截断候选池）。
4. **参数作用 `apply_style_params`**：
   - 几何：缩放 `scale_x/y`（按 strength 混合）、正弦弧形 `arch_px`、斜势 `slant_deg`；
   - 笔宽：`width_mul` 与主/次笔反差 `contrast`（横竖折钩弯为主笔加粗，其余收细），叠乘风格包按笔画类宽度中位数比值（有界 clamp 0.55..1.12）、token priors 宽度修正（0.30 权重），并受 `orig_brush*(1+0.22*strength)` 上限约束；同步缩放逐点左右半宽；
   - 笔法语义：写 `entry_style/exit_style/corner_style/edge_mode`，覆盖 nib 角/扁度，应用 `token_priors`。
5. **Morphology 几何转移 `apply_morphology_transfer`**（在 `apply_style_params` 后）：
   - 由当前候选提取 proxy 特征，目标 `entry_tip_ratio_mean`、`exit_tip_ratio_mean`、`pressure_asymmetry_mean`、`pointed_tip_ratio`；
   - 计算起/收笔缩放系数 `clamp(target/current, 0.65, 1.55)`，按 `(1-u)^2` / `u^2` 沿笔画分配；再叠加线性不对称倾斜与尾段尖锋收细；逐点左右半宽 clamp `[0.15, 0.35*work_size]`，更新 `brush_size_px`；
   - **提按重心转移**：按目标 `pressure_peak_index_mean` 差值（clamp ±0.45）和 `pressure_rise_ratio_mean` 比值（clamp 0.72..1.38）沿 `(u-0.5)` 线性调整笔宽分布；
   - **主笔比例转移**：按目标 `max_stroke_ratio` 与当前差值（clamp ±0.12）对最长笔画围绕弦中点做有界缩放（±16% × `style_strength`）；
   - 当 `weights.morphology == 0` 或 `style_strength≈0` 时不执行转移。
6. **六项能量评估 `evaluate_style_energy`**：

| 能量项 | 定义 |
|---|---|
| `struct_e` | 候选与基础骨架逐点位移均值（归一化 work_size）×4，clamp 0..2 |
| `layout` | 以字候选包围盒中心 ±0.28 宽高统计笔画点内点比例 `zg`；`layout = |zg-target_zhonggong|*1.6 + |bw/bh-target_aspect|*0.8`，clamp 0..2 |
| `stroke` | 对风格包各笔画类分布，计算实际逐点中位笔宽 `w_em` 与 `[q10,q90]` 死区间隙（死区内 0），除以 `MAD*1.4826` 下限 12；nib 角/扁度同做死区偏差；按样本数平均 |
| `radical` | 按 `component_slot` 分组算槽位 bbox 宽高相对整字占比，与 `slot_distributions` 的 `width_ratio/height_ratio` 中位数 L1 偏差，平均 |
| `smooth` | 相邻三点方向余弦 `1-cos θ` 的均值，clamp 0..2，惩罚折线/抖动 |
| `morphology` | `MorphologyPrior::from_json` 解析的加权归一化残差：`sum(w*min(1,|proxy-target|/effective_tolerance(tol,var)))/sum(w)` ∈ [0,1]；36 项可计算代理（笔画类/弦长/端部/压力/转折/连接/部件/重心/转移数/主笔位置/起收笔角/折线曲率/连笔长度等） |

   总能量：
   \[
   E_{total}=w_{struct}E_{struct}+w_{layout}E_{layout}+w_{stroke}E_{stroke}+w_{radical}E_{radical}+w_{smooth}E_{smooth}+w_{morph}E_{morph}
   \]
   输出 `StyleEnergyBreakdown{struct_e, layout, stroke, radical, smooth, morphology: Option<f32>, total}`；无 morphology prior 时该字段不序列化，保持旧输出兼容。
7. **优化**：每候选做两轮由粗到细坐标下降（步长 1.0→0.5），每次试探 `scale_x ±0.03`、`scale_y ±0.03`、`width_mul ±0.06`、`nib_angle ±4°`，每步重新 `apply_style_params → apply_morphology_transfer → evaluate_style_energy`；严格降低 `total` 才接受。最后按 `total` 升序输出 `num_candidates` 个候选。
8. **确定性渲染与输出**：用 `render_strokes_to_ink_map`（bristle3d 弹性笔毫、two_phase_fluid 渗流、xuan_substrate 纸张、reservoir 蓄墨、pigment_alum 留白等模块）按候选 seed 渲染预览墨图；构造 `PlateIr`：每字形赋 `glyph_id`、`quality.accepted=null`、`evaluation_kind="target_free_prior"`、候选 `style_candidate` 含 `initializer/energy/constraints_satisfied=(total<1.2)/render_preview`、`provenance` 含 warm_start/final loss 与迭代数；返回 `preview_inks`。

### 9.3 边界
- Yanshi 消费 36 项几何可计算 morphology（权重化 proxy 能量 + 宽度/主笔转移 + 分布自适应容差）；7 项墨色经 4 项材质提示进入材质渲染；8 项章法进入字体 manifest/QA 排版，不直接改变单字几何；未见字 exemplar 笔画与偏旁原型均来自统计资产，不代表真实笔顺。
- `style_fit` 输出是候选生成结果，不是唯一真值还原；`quality.accepted=null` 需后续视觉/人工校验。
- 六个预设锚定已全部对齐（含 `bold_monumental` / `flowing_arch`），但预设参数仍是人工设定先验，需用留字交叉验证/专家盲评校准。

---

## 9.5 语料桥接：Stage 2 笔画 → callig-ir/2.0 GlyphIR（`corpus/bridge.py`）

L1 `stats build-category`、L2 `stats build-style` 与字体编译读取 `glyphs` 表 + GlyphIR 文件，而采集 Stage 0–3 的数据存放在 `corpus_*` 表。`corpus ingest-glyphs` 补上两条数据面之间的桥接：

1. **输入过滤**：与 Stage 3 一致 `corpus_stage2.status='ok' AND corpus_stage0.production_eligible=1 AND effective_script IN (5 大书体)`；可按 `--scripts` / `--master`（Stage 3 `master_key` 或书家名）/ `--limit` 过滤。
2. **逐条转换**：解压 `strokes_z`；优先用 `centerline_simplified`（无则 `entry_pt + body_samples + exit_pt`）组成 0..1000 em 中心线并去除相邻重复点；优先用 `width_samples_em`（无则 `pressure_envelope` 重采样后乘 Stage 1 半径）得到 `widths_em/width_left_em/width_right_em`（限制 3..220 em）；附带保留 `centerline_bezier`、`curve_fit`、`turn_points_em`；`stroke_class → kind`；`copy_A → tracing_copy`，其余认证映射到 `provenance_grade`；`quality_grade A/B/C → confidence 0.92/0.84/0.72` 且 `accepted=true`。
3. **身份与溯源**：`master_id` 复用 Stage 3 的稳定键 `m_<sha1(calligrapher|script)[:12]>_<script>`（无书家记为 `unattributed_<script>`）；`work_id = source_id`，`source.plate_id = record_id`，`glyph_id = <master_id>/<source_id>/<char>/<record_id[:8]>`，并写入 dataset/source/record/calligrapher 以便回溯。
4. **入库**：IR 紧凑 JSON 写入 `os/v2/glyphs/corpus/<script>/<record_id>.json`（已 gitignore），批量 `INSERT OR REPLACE INTO glyphs`；按确定性 `glyph_id` 幂等，`--force` 才重写。前 20 条与每 500 条抽样执行完整 JSON-Schema 校验，全部记录在转换器中强制检查笔画点数/宽度长度一致。
5. **下游消费**：桥接后即可运行 `stats build-category --all-scripts --full-charset`、`stats build-style --all-corpus`、`pipeline unseen` 与 `pipeline font --render-only`。字体默认只包含该名家已观测到的字，GB2312 覆盖率按实际编译数记录；未观测字需走 `pipeline unseen`（需配置 VLM 审核）补齐后再编译。

---

## 10. 下游环节 D：字体编译与 QA 输出

**代码位置**：`src/mogu/font/builder.py`、`outlines.py`、`union.py`、`coverage.py`、`render.py`  
**命令入口**：`build_ttf_font(cfg, master_id, glyph_irs, ...)` + `render_font_qa_sheets(...)`

### 10.1 输入
- 一组 GlyphIR（`callig-ir/2.0`，每个字包含 `strokes[].centerline_em / widths_em / width_left_em / width_right_em / entry_style / exit_style`）及 `master_id / weight / charset / script`。
- 配置 `cfg.fonts`：`units_per_em`、`ascender`、`descender`、`line_gap`。

### 10.2 内部流程与算法
1. **字符集过滤与重复字选择**：
   - 过滤非单字符；`charset` 可为 `all` / `gb2312` / 文件路径；
   - 同一个 Unicode 码点有多个 GlyphIR 时按质量排序选优：`glyph_quality_rank`（accepted > topology_ok > soft_iou > confidence > -loss），ties 按 `glyph_id` 字典序；其他变体存 `fallback_by_cp`，主候选编译失败可回退。
2. **笔画轮廓生成**：
   - `stroke_ir_to_polygon`：若 StrokeIR 带 `centerline_bezier` 则按曲线弧长/弦长采样三次 Bézier 并按弧长比例插值宽度，否则按 `max_chord_em=8` 细分中心线；宽度支持非对称 `width_left_em/width_right_em`（回退 `widths_em/2`），法向偏移得到左右边界，再按 `entry_style/exit_style` 生成端帽：尖锋（tapered/露锋/出锋/悬针/燕尾）收成一点，方切（square/chisel）延长切平，其余圆帽用 5 点圆弧近似。
3. **布尔并集与合法性校验 `union_and_validate_polygons`**：
   - 用 skia-pathops `OpBuilder` 非零绕数（WINDING）合并所有笔画多边形，保留内部闭合孔洞（如“口”中空）；
   - Shapely 简化（tol=0.4em）与合法性校验；面积比低于 `min_area_ratio`（默认 0.005，稀疏 1–2 笔汉字约 0.6%；标点符号放宽到 0.002）或高于 `max_area_ratio` 判为失败，写入 `failed_glyphs`。
4. **轮廓缓存**：按 `sha256(v2:gid:ir_sha256:min_area:max_area)[:24]` 缓存简化前轮廓 JSON；命中刷新 mtime 作 LRU；冷启动 ≥32 个时用 `ProcessPoolExecutor` 并行（最多 4  worker），失败回退串行。
5. **构建 TTF**：fontTools `FontBuilder` 建立 `.notdef`、space、`uniXXXX` 字形；设置 `glyf / cmap / hmtx（全角宽 upm）/ vmtx / hhea / vhea / name / OS2 / post`；每个字形 `lsb=xMin`，`tsb=ascender-yMax`；保存 TTF，并尝试同轮廓导出 WOFF2（失败回退 WOFF）。
6. **竖排支持**：对 `_VERTICAL_FORM_PAIRS` 中的字符合成旋转/垂直表现字形，注册 `vert` 替换；无竖排变体时为纯表意字建立 identity 映射，保证 GSUB 表存在；`vmtx/vhea` 写入垂直度量。
7. **章法提示写入 manifest**：调用 `build_morphology_prior(script, master_id)` 取 `layout_hints / sources`，写 `morphology_layout_hints` 与 `morphology_layout_source`（无数据时为空）。
8. **覆盖统计与 manifest**：`analyze_ttf_coverage` 读 cmap 统计总码点、CJK 数、GB2312 覆盖数与覆盖率、空字形、重复组；输出 manifest 含路径、SHA256、编译字形数、缓存命中、失败/重复选字记录、capabilities、coverage、morphology hints。
9. **QA 渲染与自动隔离**：
   - `verify_ttf_raster_ink`：FreeType 栅格化（默认 64px），检查空字、极端墨占比、碎片化、复杂字内部孔洞坍塌、源 IR 拓扑笔数与栅格连通域不一致；
   - `render_font_qa_sheets`：输出多字号横排 `specimen_multisize.png`、竖排 `specimen_vertical.png`、分页总览 `specimen_overview_p{idx}.png`；竖排 row_step/col_step 由 manifest 的 `char_gap_ratio` / `line_pitch_ratio` 计算：`row_step = clamp(round(44*(1.18+0.35*gap)),48,68)`，`col_step = clamp(round(44*(0.95+0.25*line_pitch)),56,88)`；无 hints 时默认 56/64；
   - 若栅格检查仅发现少量（≤5% 且 ≤20 字）非空白结构缺陷（如 Stage 1 Hough 碎片导致的 `fragmented_ink`），`pipeline font` 自动隔离这些字、复用同一 `build_id` 重建并重跑栅格 QA；隔离字写入 manifest 的 `quarantined_glyphs` 和 review queue，不冒充通过；空字或大面积结构缺陷仍整体 `failed`。`render_only` 也会把 `raster_check / qa_status / quarantined_glyphs` 写回 manifest。

### 10.3 输出
- `out_dir/{master_id}_{weight}.ttf`（必需）、`.woff2` 或 `.woff`（可选）、`manifest.json`；
- QA 图：`specimen_multisize.png`、`specimen_vertical.png`、`specimen_overview_p*.png` 及栅格拓扑检查报告；
- `FontBuildResult`：`ttf_path / manifest_path / compiled glyphs / failed / duplicate_glyphs / coverage / capabilities`。

---

## 11. 阶段总表与状态/回流

| 阶段 | 代码 | 输入 | 核心输出 | 失败/降级策略 |
|---|---|---|---|---|
| 前置采集 | `corpus/harvest.py` | HF 数据集分块 | JSONL + `corpus_sources/characters/annotations`；`corpus_images` 仅路径 | 断点缓存、429 退避；缺字段保持 null |
| Stage 0 | `corpus/stage01.py` | 字符 bbox + 外部原图 | `corpus_stage0` 质量指标与 A/B/C 分级 | C 级隔离；无图/解码失败写失败行 |
| Stage 1 | `corpus/stage01.py` | Stage 0 mask/原图 + chassis | `corpus_stage1` 三层特征 + 16 条 Hough spine | 非 ok 写 stub，行数对齐 |
| Stage 2 | `corpus/stage2.py` | Stage 1 ok 行 | `corpus_stage2` 优化笔画 + 日志 | 非 ok 透传 `stage1_<status>`；未知书体仅保方向 |
| Stage 2B | `corpus/morphology.py` | Stage 2 strokes + 同页 bbox + 原图 | `corpus_morphology` 51 项指标（笔画/布局/墨色） | 无 bbox 布局 unavailable；无图墨色 unavailable；保留 stub |
| Stage 3 | `corpus/stage3.py` | Stage 2 ok + Stage 0 eligible + morphology + chassis | 三张统计表 + 5×10,200 骨架 JSONL + 606 名家 JSON | 未标书体跳过计数；未观测字 `chassis_prior`；重跑前重建表 |
| 桥接 | `corpus/bridge.py` | Stage 2 ok + Stage 0 eligible + canonical script | `glyphs` 表 + gitignored `os/v2/glyphs/corpus/<script>/<record_id>.json`（callig-ir/2.0） | 空/非法笔画跳过并计数；已存在 glyph_id 幂等跳过 |
| 下游 A | `compose/morphology_prior.py` | Stage 3 导出 | `morphology-prior/1.0`（char>master>category） | 无数据返回 None，不阻塞旧链路 |
| 下游 B | `compose/request_builder.py` + `retrieve/index.py` | skeleton/style_pack/radical_bank/morphology prior | `style-fit-request/1.0` + 检索候选 | 旧资产缺失回退 Stage 3 metadata；无匹配原型标 fallback |
| 下游 C | `callig_fit_style.rs` + `callig_fit_morph.rs` | style-fit request | PlateIr + 3 候选预览 + 六项能量 | 无骨架跳过并 warning；无 prior 仍走旧能量；材质 bounds 缺失用默认 |
| 下游 D | `font/builder.py` 等 | GlyphIR 集合 | TTF/WOFF2 + manifest + QA 图 | 轮廓校验失败记 failed_glyphs 并可回退重复字；无 hints 保持默认排版 |

### 数据回溯关系
- 任意导出字/名家/骨架均可沿 `record_id → source_id → dataset_id + source_path + bbox_norm` 回到原始图片获取方式与文本真值（`ground_truth_text`）。
- 任意统计值均带 `n / n_eff / shrink_weight / source / confidence`；`corpus_annotations` 可回溯到原 VQA/Region 问题与答案。
- 图片二进制只在外部缓存，任何阶段产物（补丁/仓库/DB 元数据）不含图片字节。

---

## 12. 一键复现命令

```bash
# 0. 采集与图片准备（外部缓存，不入库）
PYTHONPATH=src python -m mogu.cli corpus harvest --all --import-db \
  --out corpus/harvested/mogu_corpus_full.jsonl.gz \
  --summary corpus/harvested/mogu_corpus_full_summary.json
PYTHONPATH=src python -m mogu.cli corpus fetch-images \
  --cache-dir ~/.cache/mogu_corpus_images --workers 32

# 1. Stage 0 + Stage 1
PYTHONPATH=src python -m mogu.cli corpus stage01 \
  --cache-dir ~/.cache/mogu_corpus_images --workers 2 \
  --out corpus/harvested/stage01_summary.json

# 2. Stage 2 → Stage 2B → Stage 3
PYTHONPATH=src python -m mogu.cli corpus stage2 --workers 2 \
  --out corpus/harvested/stage2_summary.json
PYTHONPATH=src python -m mogu.cli corpus morphology --workers 2 \
  --out corpus/harvested/morphology_summary.json
PYTHONPATH=src python -m mogu.cli corpus stage3 \
  --out corpus/harvested/stage3_summary.json

# 或串联 Stage 2→2B→3（需提供缓存目录）
PYTHONPATH=src python -m mogu.cli corpus stage23 --workers 2 \
  --cache-dir ~/.cache/mogu_corpus_images

# 3. Stage 2 → GlyphIR 桥接（供 L1/L2/font 使用；IR 文件位于 gitignored os/v2/glyphs/）
PYTHONPATH=src python -m mogu.cli corpus ingest-glyphs \
  --out corpus/harvested/corpus_bridge_summary.json

# 4. L1 五书体骨架 + 审计，L2 全部名家 style_pack
PYTHONPATH=src python -m mogu.cli stats build-category --all-scripts --full-charset
for s in kai running cursive clerical seal; do
  PYTHONPATH=src python -m mogu.cli stats audit --script "$s"
done
PYTHONPATH=src python -m mogu.cli stats build-style --all-corpus \
  --out corpus/harvested/master_style_summary.json

# 5. 字体编译与 QA（未配置 VLM 时用 --render-only，仅做栅格结构门禁与样张）
PYTHONPATH=src python -m mogu.cli pipeline font --master <master_key> \
  --charset gb2312 --render-only --max-overview-pages 2

# 6. 摘要查询
PYTHONPATH=src python -m mogu.cli corpus stage-summary
PYTHONPATH=src python -m mogu.cli corpus morphology-summary
PYTHONPATH=src python -m mogu.cli corpus stage3-summary

# 7. 下游：生成请求 + Yanshi style-fit
PYTHONPATH=src python -c "..."   # build_style_fit_request(...) 写出 style_request.json
yanshi-fit style-fit --request style_request.json --out-dir out_style_fit/

# 5. 下游：字体编译与 QA（Python）
# build_ttf_font(cfg, master_id=..., glyph_irs=..., script=...) -> render_font_qa_sheets(...)
```

### 12.1 2026-12-22 全量实跑结果

- `corpus ingest-glyphs`：58,314/58,314 合格字入库（`glyphs` 表 58,314，失败 0），按书体 kai 10,033 / running 24,237 / cursive 16,394 / clerical 4,719 / seal 2,931；611 个 master_id（606 名家 + 5 未署名）。
- `stats build-category --all-scripts --full-charset`：5×10,200 行，`stats audit` 全部 passed。
- `stats build-style --all-corpus --shard-count 2`：606/606 名家 style_pack 全部构建成功。
- 代表名家字体（`--render-only --max-overview-pages 2`）：陈荆鸿 kai 607 字（隔离「烛」后重建通过）、启功 running 554 字、于右任 cursive 678 字、胡汉民 clerical 235 字、孙晓云 seal 108 字；五体栅格 QA 均 passed，空字 0。
- `compose unseen --master m_b08e31bc2a41_kai --chars 龘鑫` → `yanshi-fit style-fit` 产出 3 候选，验证 L1/L2 新资产可被未见字链路消费。

---

## 13. 当前边界与后续可优化方向

1. **真实笔顺/左右锋**：Stage 1 的 Hough 骨架无书写方向与真实笔顺；morphology 中连接/转折是几何代理，不能替代行草笔势模型。后续可引入笔画分离网络或专家标注笔顺。
2. **部件几何仍是 exemplar 代理**：Stage 3 `radical_bank` 已带按语义槽位切分的笔画几何，检索在旧 L2 `radical_bank.jsonl` 缺失时可回退 Stage 3（名家 top-30 未覆盖部件再补类别库）；但两部件槽位靠最大间隙自适应切分、复杂包围靠模板盒包含关系，跨槽长笔/复杂包围仍可能误分，且每个部件只取最佳 exemplar 而不是多观测平均。后续可做按槽位对齐的部件几何统计平均/变体簇。
3. **形态维度消费**：Yanshi 已消费 36/51 几何可计算维度（含转移数、主笔位置/中点、起收笔角、折线曲率、连笔长度/转角、部件数），并带方差自适应容差；7 项墨色经 4 项材质提示进入；8 项章法提示进入字体 manifest/QA。其余 15 项本身是页面布局/图像墨色，不直接进入单字矢量能量；材料/章法端可继续扩展到笔画墨色分布（p10/p90）与行气约束。
4. **极性/骨架对模糊拓本**：Stage 0 的阈值与 Otsu 极性对低对比拓本/朱墨可能需重标；Stage 1 的骨架对粗重笔画会生成多段碎片，可结合笔宽场回归/细化优化。
5. **书体覆盖**：Stage 3 只统计五大书体显式标注样本，约 29.8 万条未标书体准入行被跳过；这些行的 `script_source/字体` 字段为空，不能无依据填造，可用书家/作品元数据或视觉分类器补标后重跑 Stage 3。
6. **评估闭环**：当前 style-fit 输出 `accepted=null`，需视觉/专家盲评或留字交叉验证（按部件覆盖度划分）来校准能量权重与 morphology 容差。

---

## 14. yanshi-fit 增强闭环（低置信精修 / L2 物理先验 / 字体 QA）

`yanshi-fit` 不替代 Stage 1–3 的批量几何/统计主路径，而是在三个明确缺口处选择性接入：

### 14.1 Stage 1 低置信 / 交叉歧义样本精修
- **置信度**：`geometry_confidence.score_stage1_geometry` 从笔画数偏差、合并纪律、曲线拟合残差、碎片丢弃比例、旧版稠密几何标记计算 0–1 分数（高 ≥0.78，中 ≥0.58，低 <0.58），写入 Stage 1 `structural_json.geometry_confidence`。
- **路由**：`corpus yanshi-refine` 扫描 `corpus_stage1`，仅对低于阈值的样本调用 `yanshi-fit fit-single`，将返回 IR 的 `centerline.knots`、`width_left/right_em`、`pressure` 映射回 Stage 1 笔画 schema，重新拟合 RDP/三次 Bézier，并仅在置信度提升时接受（`--write` 才回写 `corpus_stage1`）。
- **保留可追溯**：被精修行写入 `structural_json.yanshi_refine`（来源、IR 路径、前后置信度、yanshi quality metrics），笔画带 `yanshi_refined: true`。

```bash
# 只评估不回写
PYTHONPATH=src python -m mogu.cli corpus yanshi-refine --chars 不 --threshold 0.58 --limit 8
# 接受提升结果并回写 corpus_stage1
PYTHONPATH=src python -m mogu.cli corpus yanshi-refine --threshold 0.58 --limit 20 --write
```

### 14.2 L2 名家风格包物理先验增强
- **采样拟合**：`stats build-physics-prior --master <master_key>` 从 L2 `exemplars.jsonl` 取代表字（默认 6 个），还原原始 crop 后调用 `yanshi-fit fit-plate`。
- **聚合维度**：笔锋角 `nib_angle_deg`、笔尖长宽比 `nib_ar`、侧锋比例 `side_brush_ratio`、水墨/枯边/笔尖/笔肚/尺寸材质参数、压力/速度/驻留/滚转/提按宽度不对称分布、起收笔/转折/连接风格分布，以及拟合质量（soft IoU、total loss、width error、topology_ok_ratio）。除 `topology_ok_ratio` 外统计均用 robust summary（median/MAD/q10/q90）；`topology_ok_ratio` 为逐样本 0/1 通过率，单独输出 `{mean, median, min, max, n}`，以下游主指标取 `mean`（避免偶数样本 3/6 通过时 median 变成 0）。`physics_prior.json` 与 `style_pack.json` 均原子写入，嵌入的 `physics_prior_ref` 优先写相对风格包目录的路径（如 `physics_prior_runs/physics_prior.json`）保证跨机器可移植。
- **下游消费**：`--write-style-pack` 将 `physics_prior` 嵌入 L2 `style_pack.json`；`build_style_fit_request` 将其 `material_hints` 以 60/40 与既有材质边界融合进 `material_bounds`，供 yanshi-fit 的材质求解消费，并把笔锋角/压力/速度摘要写入 `retrieval.physics_prior` 供候选排序与审计。
- **批量/全量编排**：`--all-masters`（别名 `--all-corpus`）扫描 `layer2_masters/*/style_pack.json`，支持 `--workers N` 并发、`--master-limit` 限量、逐名家失败隔离（失败记录进 `errors` 并继续其余名家）；`--write-style-pack` 时默认跳过已嵌入且输入指纹未变的名家（`--no-skip-fresh` 强制重算）。输入指纹为 `sha256(selected exemplar ids + limit + work_size + passes)`，写入 `physics_prior.sources.input_fingerprint`，仅复用完全一致的样本与拟合参数；若风格包重建后丢失嵌入字段，但 `physics_prior_runs/physics_prior.json` 的指纹仍一致，则直接把已有先验重新嵌入，不重跑 yanshi-fit。CLI 的 JSON 结果只写到 stdout，逐名家进度统一写到 stderr（`--quiet` 关闭），因此管道重定向 `stdout` 可直接被 JSON 解析。
- **接进风格包构建**：`stats build-style --with-physics-prior` 在 `--all-corpus` 或单名家风格包写盘后自动执行物理先验阶段（等价于批量调用 `--all-masters --write-style-pack`），可用 `--physics-workers`、`--physics-exemplars`、`--physics-no-skip-fresh`、`--cache-dir` 调整；阶段摘要写入 `physics_prior` / `physics_prior_summary`，任一阶段有失败时返回码为 2。

```bash
# 单名家
PYTHONPATH=src python -m mogu.cli stats build-physics-prior --master m_b08e31bc2a41_kai \
  --limit 6 --write-style-pack
# 全量/批量（默认跳过指纹未变的名家，失败逐名家隔离）
PYTHONPATH=src python -m mogu.cli stats build-physics-prior --all-masters \
  --write-style-pack --workers 4 --out physics_prior_summary.json
# 风格包构建完成后自动作为可配置后置阶段
PYTHONPATH=src python -m mogu.cli stats build-style --all-corpus \
  --with-physics-prior --workers 4 --physics-workers 4
```

### 14.3 字体编译后 yanshi 能量/结构 QA
- **流程**：`font yanshi-qa --build-id <id>` 对编译后的 TTF 采样字形（默认 8 字，按 cmap 均匀覆盖；可用 `--chars` 指定），渲染成 192px 单字图后调用 `yanshi-fit fit-single`。
- **门禁**：消费 yanshi 质量字段 `total_loss / soft_iou / confidence / width_rel_err / topology_ok / topology_count_ok`，综合成 0–1 `score`；任一越阈值即 `flagged`，附 `repair_hints`（拓扑/轮廓合并、笔画数、宽度或重生成约束）。
- **落盘与回流**：报告写 `yanshi_qa/yanshi_qa.json`；`attach_yanshi_qa_to_manifest` 在字体 `manifest.json` 写 `yanshi_qa` 摘要与 `yanshi_qa_status`；`--apply` 将 flagged 字形加入 `HumanReviewQueue` 并带修字提示。

```bash
PYTHONPATH=src python -m mogu.cli font yanshi-qa --build-id <build_id> --limit 8 --apply
```
