"""Regression tests for runner capability probing, master entry/exit inference, and L1 spike filtering."""

from __future__ import annotations

from unittest.mock import patch

from mogu.config import YanshiConfig
from mogu.orchestrator.runner import YanshiFitRunner
from mogu.stats.category import _ir_has_vertical_spike_tangle
from mogu.stats.master_style import _infer_entry_exit_styles


LEGACY_ROOT_HELP = """yanshi-fit - 真迹图片逆向运笔拟合工具
用法:
yanshi-fit --image <png|jpg> --text <释文> [选项]
拟合选项:
--script <kaishu|xingshu|caoshu|lishu|zhuanshu>
--work-size <px>
"""

MODERN_ROOT_HELP = """yanshi-fit - 真迹逆向拟合、Agent 精修、未见字风格迁移与多版聚合 CLI
子命令:
yanshi-fit fit-plate  --image <img|png> --text <释文> --out-dir <dir> [选项]
yanshi-fit fit-single --image <img|png> --text <单字> --out-dir <dir> [选项]
yanshi-fit refine     --state <fit_state.bin> --request <agent_constraints.json> --out-dir <dir>
yanshi-fit style-fit  --request <style_req.json> --out-dir <dir>
--out-dir <dir>  --weight-map <wm.png>  --work-id <id>  --plate-id <id>
"""


def test_probe_capabilities_rejects_legacy_root_help_echo() -> None:
    runner = YanshiFitRunner(YanshiConfig(fit_bin="yanshi-fit-legacy"))

    def fake_help(args: list[str]) -> tuple[int, str]:
        if args == ["--capabilities"]:
            return 2, "未知参数: --capabilities"
        # Legacy single-mode binary ignores unknown subcommand when --help is passed
        return 0, LEGACY_ROOT_HELP

    with patch.object(runner, "_run_help", side_effect=fake_help):
        caps = runner.probe_capabilities()

    assert caps["style_fit"] is False
    assert caps["fit_single"] is False
    assert caps["refine"] is False
    assert caps["style_strength"] is False


def test_probe_capabilities_accepts_modern_subcommands() -> None:
    runner = YanshiFitRunner(YanshiConfig(fit_bin="yanshi-fit-modern"))

    def fake_help(args: list[str]) -> tuple[int, str]:
        if args == ["--capabilities"]:
            return 2, "未知参数: --capabilities"
        return 0, MODERN_ROOT_HELP

    with patch.object(runner, "_run_help", side_effect=fake_help):
        caps = runner.probe_capabilities()

    assert caps["fit_plate"] is True
    assert caps["fit_single"] is True
    assert caps["style_fit"] is True
    assert caps["refine"] is True
    assert caps["out_dir"] is True
    assert caps["style_strength"] is True


def test_infer_entry_exit_styles_preserves_explicit_and_infers_missing() -> None:
    # Explicit labels are always preserved verbatim
    en, ex, en_inf, ex_inf = _infer_entry_exit_styles(
        {"entry_style": "pressed_hook", "exit_style": "needle", "widths_em": [10.0, 20.0]},
        {"entry_width_ratio": 0.4, "exit_width_ratio": 1.6},
    )
    assert (en, ex, en_inf, ex_inf) == ("pressed_hook", "needle", False, False)

    # Missing labels are inferred conservatively from width ratios
    en2, ex2, en2_inf, ex2_inf = _infer_entry_exit_styles(
        {"widths_em": [12.0, 30.0, 36.0]},
        {"entry_width_ratio": 0.55, "exit_width_ratio": 1.25},
    )
    assert (en2, ex2, en2_inf, ex2_inf) == ("tapered_light", "heavy_press", True, True)

    # Without width profile, stays None instead of inventing labels
    en3, ex3, en3_inf, ex3_inf = _infer_entry_exit_styles({}, {})
    assert (en3, ex3, en3_inf, ex3_inf) == (None, None, False, False)


def test_ir_has_vertical_spike_tangle_catches_comb_and_keeps_clean_glyph() -> None:
    # Normal clean 日 (4 strokes)
    clean_ri = {
        "strokes": [
            {"centerline_em": [[300, 200], [300, 800]], "widths_em": [32, 32]},
            {"centerline_em": [[300, 200], [700, 200]], "widths_em": [30, 30]},
            {"centerline_em": [[700, 200], [700, 800]], "widths_em": [32, 32]},
            {"centerline_em": [[300, 500], [700, 500]], "widths_em": [28, 28]},
        ]
    }
    assert _ir_has_vertical_spike_tangle(clean_ri) is False

    # Dense 1px vertical needle-comb corruption
    needle_strokes = [
        {"centerline_em": [[200 + i * 38, 180], [200 + i * 38, 820]], "widths_em": [10, 10]}
        for i in range(16)
    ]
    assert _ir_has_vertical_spike_tangle({"strokes": needle_strokes}) is True
