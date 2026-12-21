"""CLI smoke tests and repository hygiene guards (no hardcoded paths, no legacy imports)."""

from __future__ import annotations

import json
from pathlib import Path

from mogu.cli import main as cli_main

from .conftest import make_sample_ir

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_no_hardcoded_working_dir_paths_in_src_or_config() -> None:
    offenders: list[str] = []
    for path in list((REPO_ROOT / "src" / "mogu").rglob("*.py")) + [REPO_ROOT / "mogu.toml"]:
        text = path.read_text(encoding="utf-8")
        if "/working_dir/" in text:
            offenders.append(str(path.relative_to(REPO_ROOT)))
    assert offenders == [], f"Hardcoded /working_dir/ paths found: {offenders}"


def test_no_legacy_imports_in_src_mogu() -> None:
    offenders: list[str] = []
    for path in (REPO_ROOT / "src" / "mogu").rglob("*.py"):
        for line in path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith(("import legacy", "from legacy")):
                offenders.append(f"{path.relative_to(REPO_ROOT)}: {stripped}")
    assert offenders == [], f"Forbidden legacy imports found: {offenders}"


def test_cli_validate_ir_and_review_commands(tmp_path: Path, capsys) -> None:
    ir = make_sample_ir()
    ir_path = tmp_path / "sample_ir.json"
    ir_path.write_text(json.dumps(ir, ensure_ascii=False), encoding="utf-8")

    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(
        f'[paths]\nroot = "{(tmp_path / "os_v2").as_posix()}"\n',
        encoding="utf-8",
    )

    rc = cli_main(["--config", str(cfg_path), "validate", "ir", "--path", str(ir_path)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "valid"

    rc2 = cli_main(["--config", str(cfg_path), "review", "list"])
    assert rc2 == 0
    assert json.loads(capsys.readouterr().out) == []
