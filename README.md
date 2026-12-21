# Mogu（墨骨）

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](https://github.com/the-shop/mitnc/blob/main/LICENSE)


中文书法笔画骨架数据集、四级笔锋原子合成引擎与开源字库（当前版本 `0.0.25`）。取材自公版历代碑帖与馆藏墨迹，覆盖篆、隶、楷、瘦金、行、草六大书体，已入库 **13 份**骨架语料（**1,534 字 / 15,694 笔**）、**13 款**生产级 OpenType 字体与 **2,673 条**分级原始碑帖源索引。

![字库样张](assets/mogu_all13_specimen.jpg)

## 目录结构

```text
fonts/      13 款 OpenType 字体（TTF + WOFF2）与即用样式表 mogu.css
corpus/     13 份 JSONL 笔画骨架数据（含中心线、笔宽、笔压与零漂移贝塞尔节点）
os/         Calligraphy OS 三层风格 DNA、6 套微观笔画原子库与合成试样
schemas/    四份 JSON Schema（拓扑、风格 DNA、收割覆盖、笔画原子库）
registry/   2,673 条分级原始碑帖与博物馆 CC0 源索引 + BabelStone IDS 全表（97,680 条）
studio/     3 个离线单文件 HTML 预览工具（实时排版、六体运笔、四层分版与异体）
scripts/    QA 校验、SVG 渲染、碑帖切字、四层分版与笔画原子合成脚本
docs/       Calligraphy OS 架构规范（CALLIGRAPHY_OS_SPEC.md）
assets/     字体全套样张与笔画原子合成验证图
index.html  静态展示首页（可直接用于 GitHub Pages）
```

## 字库清单

| 字体文件 | 书体 / 特性 | `cmap` | OpenType 特性 | WOFF2 |
| :--- | :--- | ---: | :--- | ---: |
| `Mogu-Shoujin-Light` / `Regular` / `Bold` | 瘦金体（三字重，简繁互通 + 数字 `0-9`） | 1,375 | `vert` | 356–393 KB |
| `Mogu-Shoujin-Reading` / `Display` | 瘦金体正文版 / 标题版（同源异体） | 1,375 | `calt`, `ss01`, `vert` | 368–375 KB |
| `Mogu-Caoquan-Regular` | 汉隶《曹全碑》常规版 | 91 | `vert` | 16.8 KB |
| `Mogu-Caoquan-Harmony` | 汉隶《曹全碑》谐和版（含重字异体） | 91 | `calt`, `ss01`, `ss02`, `vert` | 17.9 KB |
| `Mogu-Jiuchenggong-Regular` | 唐楷《九成宫醴泉铭》 | 103 | `vert` | 21.7 KB |
| `Mogu-Hanshi-Regular` | 宋行《寒食帖》 | 88 | `vert` | 15.1 KB |
| `Mogu-Shiguwen-Regular` | 大篆《石鼓文》 | 85 | `vert` | 19.5 KB |
| `Mogu-Chibi-Regular` | 元行《行书赤壁二赋》（赵孟頫，含重字异体） | 122 | `calt`, `ss01`, `ss02`, `vert` | 24.6 KB |
| `Mogu-Kuaixue-Regular` | 晋行《快雪时晴帖》（王羲之，含重字异体） | 65 | `calt`, `ss01`, `vert` | 8.5 KB |
| `Mogu-Yiying-Regular` | 汉隶《乙瑛碑》（东汉拓本，含重字异体） | 83 | `calt`, `ss01`, `vert` | 17.2 KB |

全部 13 款字体采用 TrueType 二次 B 样条轮廓、OS/2 v4、严格 `hmtx` LSB 对齐与 `vhea`/`vmtx` 竖排度量。启用 `calt` 后，连续重字（如 `翩翩`、`芳芳`、`或或`、`分分`）自动切换碑帖真实异体字形。

## Calligraphy OS 与笔画原子库

围绕“极小样本（39–53 字）泛化至通用字集”设计四级原子化管线（详见 [docs/CALLIGRAPHY_OS_SPEC.md](docs/CALLIGRAPHY_OS_SPEC.md)）：

- **微观笔锋器官提取**（`scripts/mogu_stroke_atom_bank.py`）：从真迹骨架提取 6 套书家的起笔/行笔/收笔 32 点包络与中侧锋不对称度。
- **零外依赖原子合成器**（`scripts/mogu_os_synthesize.py`）：支持稀缺真迹扩字、跨书家器官嫁接与连续插值泛化。

![笔画原子合成验证图](assets/os_stroke_atom_proof.jpg)

## 原始源索引（`registry/`）

共登记 **2,673 条**原始数据源（其中 **2,128 条**为 Public Domain / CC0-1.0 / MIT 可商用安全源，其余非商用或受限学术源已单独隔离标记），按书体拆分为 `registry/by_script/*.jsonl`，完整目录见 [registry/CATALOG.md](registry/CATALOG.md)。

## 快速使用

Web 直接引入样式表：

```html
<link rel="stylesheet" href="fonts/mogu.css">
<p class="mogu-calt" style="font-family: 'Mogu Shoujin Reading', serif;">
  翩翩芳芳，天地元黃，宇宙洪荒。
</p>
```

本地验证全库（语料、字体、源索引与 Calligraphy OS）：

```bash
pip install fonttools brotli
python3 scripts/mogu_qa.py
python3 scripts/mogu_render.py --corpus corpus/mogu_clerical_caoquan_48.jsonl --char 王 -o wang.svg
python3 scripts/mogu_os_synthesize.py
```

## 开源协议

本项目代码、工具页与公版碑帖提取成果采用 **MITNC-1.0**（见 [LICENSE](LICENSE)）。工整书体的标准笔顺与破损拓扑修复参考了 Make Me a Hanzi 笔画中轴数据（上游字形数据基于 Arphic Public License），特此注明。
