import ast
from pathlib import Path

from mogu.parallel import resolve_workers
from mogu.stats.script_canonical import script_font_dirs


def test_resolve_workers_auto_and_explicit(monkeypatch):
    monkeypatch.delenv("MOGU_WORKERS", raising=False)
    assert resolve_workers() >= 1
    assert resolve_workers(3) == 3
    assert resolve_workers(999, max_cap=16) == 16
    assert resolve_workers(8, item_count=2) == 2
    assert resolve_workers(0, item_count=5) >= 1
    monkeypatch.setenv("MOGU_WORKERS", "7")
    assert resolve_workers(None) == 7
    assert resolve_workers(2) == 2


def test_cli_exposes_workers_for_batch_parallel_paths():
    src = Path("src/mogu/cli.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert "resolve_workers" in src
    for name in ("build_category_skeleton_job", "run_font_pipeline_job"):
        assert name in src
    assert "--workers" in src


def test_bundled_script_fonts_present_under_registry():
    root = Path("registry/reference/script_fonts").resolve()
    for script in ("running", "cursive", "clerical", "seal"):
        assert any(root.glob(f"{script}/*.ttf")), script
    dirs = script_font_dirs("running", None)
    assert root / "running" in dirs
