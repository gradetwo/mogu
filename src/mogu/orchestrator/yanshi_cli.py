"""Small, testable wrapper around the public ``yanshi-fit`` CLI.

The corpus / stats / font modules call these helpers for narrowly scoped tasks:
- ``fit_single``: refine a low-confidence Stage 1 character crop;
- ``fit_plate``: extract physical brush/kinematics observations for a master exemplar.

No daemon or private API is used; every call goes through the documented CLI and JSON files.
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

from mogu.compose.request_builder import yanshi_script_name


class YanshiFitError(RuntimeError):
    """Raised when yanshi-fit exits unsuccessfully or emits no readable IR."""


def _tail(text: str | bytes | None, limit: int = 1200) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    text = text.strip()
    return text[-limit:]


def _find_ir(out_dir: Path, explicit: Path | None = None) -> Path | None:
    if explicit is not None and explicit.exists():
        return explicit
    for name in ("ir.json", "plate_ir.json", "out_ir.json"):
        p = out_dir / name
        if p.exists():
            return p
    matches = sorted(out_dir.rglob("*.json"))
    for p in matches:
        if p.name in ("manifest.json", "fit_meta.json", "timing.json"):
            continue
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("glyphs"), list) and (doc.get("ir_version") or doc.get("kind")):
            return p
    return None


def _run_fit_command(
    fit_bin: str,
    subcommand: str,
    *,
    image: Path,
    text: str,
    script: str,
    out_dir: Path,
    work_size: int = 128,
    passes: int | None = None,
    timeout_sec: int = 180,
    evidence_level: str = "none",
    extra_args: list[str] | None = None,
) -> tuple[Path, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ir = out_dir / ("ir.json" if subcommand == "fit-single" else "plate_ir.json")
    cmd = [
        fit_bin,
        subcommand,
        "--image",
        str(image),
        "--text",
        text,
        "--script",
        yanshi_script_name(script),
        "--work-size",
        str(int(work_size)),
        "--out-dir",
        str(out_dir),
        "--out-ir",
        str(out_ir),
        "--evidence-level",
        str(evidence_level or "none"),
    ]
    if subcommand == "fit-single":
        cmd.extend(["--layout", "single_char"])
    if passes is not None:
        cmd.extend(["--passes", str(int(passes))])
    if extra_args:
        cmd.extend(extra_args)
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
    except FileNotFoundError as exc:
        raise YanshiFitError(f"yanshi-fit binary not found: {fit_bin}") from exc
    except subprocess.TimeoutExpired as exc:
        raise YanshiFitError(f"yanshi-fit {subcommand} timed out after {timeout_sec}s") from exc
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise YanshiFitError(
            f"yanshi-fit {subcommand} failed (rc={proc.returncode}, {elapsed:.2f}s): "
            f"{_tail(proc.stderr) or _tail(proc.stdout)}"
        )
    ir_path = _find_ir(out_dir, out_ir)
    if ir_path is None:
        raise YanshiFitError(f"yanshi-fit {subcommand} produced no IR JSON under {out_dir}")
    try:
        doc = json.loads(ir_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise YanshiFitError(f"invalid yanshi-fit IR JSON: {ir_path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise YanshiFitError(f"yanshi-fit IR must be a JSON object: {ir_path}")
    return ir_path, doc


def run_fit_single(
    image: str | Path,
    char: str,
    script: str,
    out_dir: str | Path,
    *,
    fit_bin: str = "yanshi-fit",
    work_size: int = 128,
    passes: int | None = None,
    timeout_sec: int = 180,
    evidence_level: str = "none",
    constraints_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run ``yanshi-fit fit-single`` and return the parsed IR document."""
    extra_args: list[str] | None = None
    if constraints_path is not None:
        cpath = Path(constraints_path)
        if not cpath.exists():
            raise YanshiFitError(f"constraints file not found: {cpath}")
        extra_args = ["--constraints", str(cpath)]
    _, doc = _run_fit_command(
        fit_bin,
        "fit-single",
        image=Path(image),
        text=str(char),
        script=script,
        out_dir=Path(out_dir),
        work_size=work_size,
        passes=passes,
        timeout_sec=timeout_sec,
        evidence_level=evidence_level,
        extra_args=extra_args,
    )
    return doc


def run_fit_plate(
    image: str | Path,
    text: str,
    script: str,
    out_dir: str | Path,
    *,
    fit_bin: str = "yanshi-fit",
    work_size: int = 128,
    passes: int | None = None,
    timeout_sec: int = 180,
    master: str | None = None,
    evidence_level: str = "none",
) -> dict[str, Any]:
    """Run ``yanshi-fit fit-plate`` and return the parsed IR document."""
    extra = ["--master", str(master)] if master else None
    _, doc = _run_fit_command(
        fit_bin,
        "fit-plate",
        image=Path(image),
        text=str(text),
        script=script,
        out_dir=Path(out_dir),
        work_size=work_size,
        passes=passes,
        timeout_sec=timeout_sec,
        evidence_level=evidence_level,
        extra_args=extra,
    )
    return doc