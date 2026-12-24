# 骨架→字体全链路缺口修复（2026-12-24）

本次只处理实现/算法层缺口，不涉及书体覆盖率等数据问题。

## 修复清单

1. **L1 骨架桥接到字体编译**
   - 新增 `mogu.corpus.bridge.skeleton_row_to_glyph_ir` / `load_category_skeleton_irs`，把 `layer1_categories/<script>/skeleton.jsonl` 的 `assembled/mixed` 骨架转成合规 GlyphIR（provenance=synthetic，保留 skeleton_source / 观测数）。
   - `run_font_pipeline` 与 `font build` 默认把未被 accepted 观测字形覆盖的骨架并入编译集（`include_skeletons=True`，`--no-skeletons` 可关闭；`authentic_only` 时自动不并入）。
   - 实测楷书类别 master：编译字形 608 → **6747**（桥接 9325 个骨架，GB2312 覆盖 608 → 6747/6763），构建耗时约 4 分 28 秒。

2. **Stage2 自适应/未知分支方向校正不再 no-op**
   - `unknown_adaptive`、`running_cursive_adaptive` 也按字内中位轴做温和旋转（running/cursive 单笔最多 1.5°、多笔最多 4°，unknown 更温和），不再套用楷/隶/篆的刚性 0°/90° 先验，保留行草自然斜势。

3. **Stage1 笔画分类修正**
   - `_classify_stroke` 原按遍历方向判 `ti/pie`，但输入已做方向归一化，导致分支不可达、撇几乎绝迹。现按图像坐标中的线段朝向 + 弦长阈值分类：短斜笔→点，负斜率长笔→撇，短负斜率→提，正斜率→捺，水平→横，近垂直→竖。

4. **轮廓清理**
   - `union_and_validate_polygons` 增加微小开运算（半径 0.6 UPM）去毛刺/纸纹尖刺；移除面积过小的噪声小岛；按嵌套深度统一外轮廓 CCW(+)/内孔 CW(-) 方向，避免孔洞被吞；`stats` 新增 `hole_count`。

5. **同字变体风格一致性**
   - `builder.py` 新增 `glyph_style_descriptor`（长宽比、竖笔倾斜、平均笔宽、墨密度、弯曲度）；同字多变体在 accepted/topology 门禁之后，优先选距离该 master 中位风格最近的变体；manifest 记录 `style_consistency_selection` 与新的 selection policy。

6. **篆/隶书体几何语法**
   - 新增 `mogu.stats.script_grammar.apply_script_geometry_grammar`，在 L1 类别骨架构建时对 `assembled/mixed` 记录施加书体比例约束：篆书宽高比 ≤0.88 并轻度向中轴收拢；隶书宽高比 ≥1.10；`observed` 骨架不动，evidence 记录 `script_grammar`。

7. **QA 阻断/闭环一致性**
   - 字体流水线默认 `yanshi_qa_limit=24`、`yanshi_qa_apply=True`（`--no-yanshi-qa-apply` 可关），flagged 字形默认进入人工复核队列；`attach_yanshi_qa_to_manifest` 传入 repo 同步更新 `fonts.qa_status`。

8. **字符集过滤透明化**
   - manifest 新增 `skipped_by_charset_chars`（最多 500 样例）并写入 warning，不再静默丢字；记录 `skipped_by_charset` 总数。

## 验证

- 新增 `tests/test_system_gap_fixes.py`（7 项）及更新 `tests/test_corpus_stage23.py` 的自适应断言。
- 相关测试共 34 项通过：`test_system_gap_fixes.py`、`test_corpus_bridge.py`、`test_corpus_stage01.py`、`test_corpus_stage23.py`、`test_font_and_orchestrator.py`、`test_yanshi_integration.py`。
- 真实 L1 骨架抽样 5 种书体各 120 字，轮廓编译 600/600 成功。
