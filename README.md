# Mogu（墨骨）

中文书法笔画骨架数据集与开源字库，取材自公版历代碑帖与墨迹（秾芳诗卷、瘦金千字文、九成宫醴泉铭、曹全碑、寒食帖、石鼓文、书谱），覆盖篆、隶、楷、瘦金、行、草六种书体，共 1,309 字（含 32 个 IDS 部件合成瘦金扩字）。

![字库样张](assets/specimen.jpg)

## 目录结构

```text
fonts/    7 款 OpenType 字体（TTF + WOFF2）
corpus/   8 份 JSONL 笔画骨架数据（含中心线、笔宽、笔压与贝塞尔节点）
studio/   浏览器实时排版页与毛笔运笔预览页（单文件离线可用）
assets/   字体样张
```

## 字库清单

| 字体文件 | 书体 / 来源 | `cmap` 映射 | WOFF2 |
| :--- | :--- | ---: | ---: |
| `Mogu-Shoujin-Light` / `Regular` / `Bold` | 瘦金体（宋徽宗真迹 + IDS 扩字，三字重） | 1,375 | 356–393 KB |
| `Mogu-Jiuchenggong-Regular` | 唐楷（欧阳询《九成宫醴泉铭》） | 103 | 21.7 KB |
| `Mogu-Caoquan-Regular` | 汉隶（东汉《曹全碑》） | 91 | 16.8 KB |
| `Mogu-Hanshi-Regular` | 宋行（苏轼《寒食帖》） | 88 | 15.1 KB |
| `Mogu-Shiguwen-Regular` | 大篆（吴昌硕临《石鼓文》） | 85 | 19.5 KB |

字体均采用 TrueType 二次 B 样条轮廓、OS/2 v4、`vhea`/`vmtx` 与 `GSUB vert` 竖排标点替换，瘦金体支持常用简繁互通及等宽数字 `0-9`。

## 使用方式

网页引入 WOFF2：

```css
@font-face {
  font-family: "Mogu Shoujin";
  src: url("./fonts/Mogu-Shoujin-Regular.woff2") format("woff2");
  font-weight: 400;
  font-display: swap;
}
```

直接双击打开 `studio/mogu_live_type_studio.html` 可在线试打 7 款字体（支持横排与竖排切换）；`studio/mogu_brush_studio.html` 可查看六体运笔轨迹与笔序。

骨架数据位于 `corpus/*.jsonl`，每行一个字对象，主要字段为 `char`、`script_style`、`strokes[].profile`（`x`、`y`、`r`、`r_left`、`r_right`、`pressure`）与 `strokes[].bezier_nodes`。

## 许可协议

代码、预览工具及公版碑帖提取内容采用 [MIT License](LICENSE)。

工整书体的标准笔顺与破损拓扑校验参考了 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi) 的笔画中轴数据（上游字形数据基于 Arphic Public License）；如需商用再分发相关派生字形，请留意并保留对应开源声明。
