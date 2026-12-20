# Mogu（墨骨）

中文书法笔画骨架数据集与开源字库，取材自公版历代碑帖与墨迹（秾芳诗卷、瘦金千字文、九成宫醴泉铭、曹全碑、寒食帖、石鼓文、书谱），覆盖篆、隶、楷、瘦金、行、草六种书体，共 1,309 字（含 32 个 IDS 部件合成瘦金扩字）。

![字库样张](assets/specimen.jpg)

## 目录结构

```text
fonts/      10 款 OpenType 字体（TTF + WOFF2）与即用样式表 mogu.css
corpus/     8 份 JSONL 笔画骨架数据（含中心线、笔宽、笔压与贝塞尔节点）
studio/     3 个离线单文件 HTML 工具（实时排版、六体运笔、四层分版与异体预览）
scripts/    全库质检脚本 mogu_qa.py、矢量 SVG 渲染脚本 mogu_render.py 与四层分版引擎
assets/     字体样张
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

全部 10 款字体均采用 TrueType 二次 B 样条轮廓、OS/2 v4、严格 `hmtx` LSB 对齐与 `vhea`/`vmtx` 竖排度量。启用 `calt` 后，连续重字（如 `翩翩`、`芳芳`、`或或`、`分分`）会自动切换碑帖真实异体字形。

## 使用方式

网页直接引入全套字体：

```html
<link rel="stylesheet" href="./fonts/mogu.css">
<p class="mogu-calt" style="font-family: 'Mogu Shoujin Reading', serif;">翩翩芳芳，露露丹丹。</p>
```

运行命令行工具：

```bash
# 校验全部 8 份骨架 JSONL 与 10 款 TTF/WOFF2 二进制规范
python3 scripts/mogu_qa.py

# 将指定汉字骨架导出为可变笔宽矢量 SVG（加 --centerline 叠加中心线）
python3 scripts/mogu_render.py 王 --corpus corpus/mogu_clerical_caoquan_48.jsonl -o wang.svg
```

直接双击打开 `studio/mogu_live_type_studio.html`、`studio/mogu_brush_studio.html` 或 `studio/mogu_bank_selector_studio.html` 即可离线试打与预览。

## 许可协议

代码、预览工具及公版碑帖提取内容采用 [MIT License](LICENSE)。

工整书体的标准笔顺与破损拓扑校验参考了 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 的笔画中轴数据（上游字形数据基于 Arphic Public License）；如需商用再分发相关派生字形，请留意并保留对应开源声明。
