"""Subprocess wrapper for yanshi-fit CLI with temp JSON arguments, timeouts, and retries."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mogu.config import YanshiConfig
from mogu.ir.validate import validate_ir


@dataclass
class YanshiRunResult:
    command: list[str]
    returncode: int
    out_dir: Path
    stdout_log: Path
    stderr_log: Path
    elapsed_ms: int
    attempts: int


class YanshiFitRunner:
    """Invokes yanshi-fit exclusively through its public CLI and JSON files."""

    def __init__(self, cfg: YanshiConfig, *, max_retries: int = 2) -> None:
        self.cfg = cfg
        self.max_retries = max_retries

    def _run_subcommand(
        self,
        subcommand: str,
        payload_name: str,
        payload: dict[str, Any],
        run_dir: Path,
        *,
        extra_args: list[str] | None = None,
    ) -> YanshiRunResult:
        run_dir.mkdir(parents=True, exist_ok=True)
        req_path = run_dir / payload_name
        req_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        out_dir = run_dir / f"{subcommand}_out"
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.cfg.fit_bin,
            subcommand,
            "--request",
            str(req_path),
            "--out-dir",
            str(out_dir),
            "--jobs",
            str(self.cfg.jobs),
        ]
        if extra_args:
            cmd.extend(extra_args)

        stdout_log = run_dir / f"{subcommand}_stdout.log"
        stderr_log = run_dir / f"{subcommand}_stderr.log"
        t0 = time.monotonic()
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 2):
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=str(run_dir),
                    capture_output=True,
                    text=True,
                    timeout=self.cfg.timeout_sec,
                    check=False,
                )
                stdout_log.write_text(proc.stdout, encoding="utf-8")
                stderr_log.write_text(proc.stderr, encoding="utf-8")
                if proc.returncode == 0:
                    ir_path = out_dir / "ir.json"
                    if ir_path.exists():
                        ir_doc = json.loads(ir_path.read_text(encoding="utf-8"))
                        validate_ir(ir_doc)
                    return YanshiRunResult(
                        command=cmd,
                        returncode=0,
                        out_dir=out_dir,
                        stdout_log=stdout_log,
                        stderr_log=stderr_log,
                        elapsed_ms=int((time.monotonic() - t0) * 1000),
                        attempts=attempt,
                    )
                last_err = RuntimeError(
                    f"yanshi-fit {subcommand} exited with code {proc.returncode}: {proc.stderr[:300]}"
                )
            except subprocess.TimeoutExpired as exc:
                last_err = exc
            if attempt <= self.max_retries:
                time.sleep(min(2.0 ** (attempt - 1), 8.0))

        raise RuntimeError(f"yanshi-fit {subcommand} failed after {self.max_retries + 1} attempts: {last_err}")

    def fit_plate(self, crop_manifest: dict[str, Any], run_dir: Path) -> YanshiRunResult:
        return self._run_subcommand("fit-plate", "crop_manifest.json", crop_manifest, run_dir)

    def refine(self, constraints_doc: dict[str, Any], run_dir: Path) -> YanshiRunResult:
        return self._run_subcommand("refine", "agent_constraints.json", constraints_doc, run_dir)

    def style_fit(self, style_request: dict[str, Any], run_dir: Path) -> YanshiRunResult:
        return self._run_subcommand("style-fit", "style_fit_request.json", style_request, run_dir)
