# 墨骨（Mogu）开源许可与商用合规边界说明

为确保开源社区、设计师及商用字库开发者在使用 Mogu 墨骨时清晰理解每一层资产的权利边界，本项目严格执行 **分层许可隔离（Tiered License Isolation）**：

| 层级 / 资产范围 | 代表路径 | 许可证 | 商用权限 | 署名/合规要求 |
| :--- | :--- | :--- | :--- | :--- |
| **代码、引擎、工具链与 Schema** | `scripts/`, `schemas/`, `os/layer1/`, `os/overrides/` | **MIT License** | 允许商用、修改、闭源分发 | 保留 MIT 版权与许可声明 |
| **历史公版碑帖/墨迹源及提取骨架** | `corpus/*.jsonl`, `registry/`（L1 / L3 / L4 标记为 `commercial_mit_safe: true`） | **Public Domain / CC0 1.0** | 允许商用与再创作 | 源自古代公版文物及博物馆 CC0/PD 开放馆藏；不含现代受保护摄影水印或商业编排版式 |
| **Layer 0 笔顺与拓扑底盘衍生数据** | `os/layer0/topology_chassis_10k.jsonl`, `os/layer0/calligraphic_variants.json` | **Arphic Public License (APL) / BabelStone IDS 条款** | 允许随字体与工具分发（须遵守 APL 衍生/告知条款） | 笔顺与部分基础中线拓扑源自 [Make Me a Hanzi](https://github.com/skishore/makemeahanzi)（Arphic Public License，源自文鼎 PL 楷/明）；部件拆分结构源自 BabelStone IDS |
| **学术研究隔离层（L5）** | `registry/` 中标记为 `L5_academic_dataset` 的条目（如 `SCUT-DLVCLab MCCD` 等） | **各自学术非商用许可** | **禁止直接用于商用字库或再分发** | 仅作索引登记与学术基准对照，绝不混入 Mogu 商用核心数据集或编译字体 |

## 商用字体发布核查清单

1. 若使用 **Layer 2 真迹骨架（Tier A）与亚字级拼装（Tier B 全拼）** 构建商用字库：全部数据来自公版/CC0 源与 MIT 工具链，无额外传染性义务。
2. 若使用 **Layer 0 拓扑底盘（Tier C 推演或 Partial Tier B 合成部件）** 生成并发布商用字体：请在字体 `name` 表与随附 `LICENSE.txt` 中明确声明 `Make Me a Hanzi` / Arphic Public License 衍生来源，或以自有独立笔顺拓扑数据替换 Layer 0。
3. 编译前请始终以 `registry/summary.json` 中的 `commercial_mit_safe_count` 与 `L5_academic_dataset` 隔离标记为准，切勿将 L5 学术条目混入生产语料库。
