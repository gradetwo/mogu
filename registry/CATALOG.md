# Mogu 原始书法数据分类登记总表（0.0.25）

当前共登记 **1,169** 条原始数据源，其中 **1,163** 条为公版 / CC0 / MIT 兼容来源，已按书体拆分存放在 `registry/by_script/`。

## 1. 按书体分类统计

| 书体分类 | 登记数量 | 对应索引文件 |
| :--- | ---: | :--- |
| 行书（晋唐宋元明清） (`running`) | 419 | `registry/by_script/running.jsonl` |
| 多书体综合碑帖与博物馆卷轴 (`multi_script`) | 226 | `registry/by_script/multi_script.jsonl` |
| 篆书（甲骨/金文/石鼓/小篆） (`seal`) | 219 | `registry/by_script/seal.jsonl` |
| 楷书（含唐楷/魏碑/写经） (`kai`) | 149 | `registry/by_script/kai.jsonl` |
| 草书（今草/狂草/章草） (`cursive`) | 114 | `registry/by_script/cursive.jsonl` |
| 隶书（汉碑/简牍） (`clerical`) | 34 | `registry/by_script/clerical.jsonl` |
| 字形结构与笔顺基准（IDS/SVG） (`structural_ids`) | 5 | `registry/by_script/structural_ids.jsonl` |
| 瘦金体 (`shoujin`) | 3 | `registry/by_script/shoujin.jsonl` |

## 2. 按数据层级与来源机构统计

| 来源机构 | 登记数量 | 协议类型 |
| :--- | ---: | :--- |
| Wikimedia Commons | 894 | Public Domain |
| Art Institute of Chicago (Open Access) | 156 | CC0-1.0 |
| Cleveland Museum of Art (Open Access) | 79 | CC0-1.0 |
| Wikimedia Commons (Public Domain) | 25 | Public Domain |
| Mogu Corpus (Local) | 8 | Public Domain / MIT |
| GitHub (mandel59/babelstone-ids) | 1 | Public Reference |
| GitHub (chise/ids) | 1 | GPL-2.0-or-later |
| GitHub (skishore/makemeahanzi) | 1 | Arphic-PL / LGPL |
| GitHub (parsimohni/animCJK) | 1 | Arphic-PL / LGPL |
| KanjiVG | 1 | CC-BY-SA-3.0 |
| HuggingFace (Tongji209/HCSU) | 1 | CC-BY-NC-4.0 |
| GitHub (lhl322001/DiffACR) | 1 | Academic / Research |

## 3. 按朝代分布

| 朝代 | 登记数量 |
| :--- | ---: |
| 明 | 308 |
| 清 | 205 |
| 未标注/跨朝代 | 143 |
| 先秦-秦 | 130 |
| 宋 | 111 |
| 隋唐 | 107 |
| 元 | 87 |
| 魏晋南北朝 | 47 |
| 汉 | 23 |
| 跨朝代 | 7 |
| 当代合成 | 1 |

## 4. 字段规范（`raw_sources_catalog.jsonl`）

每行一条 JSON 记录，包含：`id`、`tier`、`script_family`、`dynasty`、`calligrapher`、`title`、`medium`、`license`、`commercial_mit_safe`、`source_institution`、`source_url`、`image_url`、`status`。重新运行 `python3 scripts/mogu_harvest_registry.py` 可增量刷新全表。
