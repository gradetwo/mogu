"""Subprocess wrapper for yanshi-fit CLI supporting both real yanshi-fit flags and v2 request protocol."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mogu.compose.constraints import to_yanshi_agent_constraints
from mogu.config import YanshiConfig
from mogu.ir.validate import validate_ir_or_plate


@dataclass
class YanshiRunResult:
    command: list[str]
    returncode: int
    out_dir: Path
    stdout_log: Path
    stderr_log: Path
    elapsed_ms: int
    attempts: int
    protocol: str = "v2_request"


class YanshiFitRunner:
    """Invokes yanshi-fit exclusively through its public CLI and JSON files.

    Supports both:
    - `yanshi_cli`: real yanshi-fit CLI (`fit-plate --image ... --text ... --script ... --work-size ... --out-ir ... --out-residual-dir ... [--constraints ...]`)
    - `v2_request`: request-file protocol (`<subcommand> --request <json> --out-dir <dir> --jobs <N>`)
    """

    def __init__(self, cfg: YanshiConfig, *, max_retries: int = 2) -> None:
        self.cfg = cfg
        self.max_retries = max_retries
        self._detected_protocol: str | None = None

    def detect_protocol(self) -> str:
        proto = (self.cfg.cli_protocol or "auto").lower()
        if proto in ("yanshi_cli", "v2_request"):
            return proto
        if self._detected_protocol is not None:
            return self._detected_protocol
        try:
            proc = subprocess.run(
                [self.cfg.fit_bin, "fit-plate", "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            help_text = (proc.stdout or "") + (proc.stderr or "")
            if "--image" in help_text and "--out-ir" in help_text:
                self._detected_protocol = "yanshi_cli"
            else:
                self._detected_protocol = "v2_request"
        except Exception:  # noqa: BLE001
            self._detected_protocol = "v2_request"
        return self._detected_protocol

    def _execute(
        self,
        cmd: list[str],
        *,
        subcommand: str,
        run_dir: Path,
        out_dir: Path,
        protocol: str,
        ir_candidates: list[Path] | None = None,
    ) -> YanshiRunResult:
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
                    for ir_path in (ir_candidates or [out_dir / "ir.json", out_dir / "plate_ir.json"]):
                        if ir_path.exists():
                            ir_doc = json.loads(ir_path.read_text(encoding="utf-8"))
                            validate_ir_or_plate(ir_doc)
                    return YanshiRunResult(
                        command=cmd,
                        returncode=0,
                        out_dir=out_dir,
                        stdout_log=stdout_log,
                        stderr_log=stderr_log,
                        elapsed_ms=int((time.monotonic() - t0) * 1000),
                        attempts=attempt,
                        protocol=protocol,
                    )
                last_err = RuntimeError(
                    f"yanshi-fit {subcommand} exited with code {proc.returncode}: {proc.stderr[:300]}"
                )
            except subprocess.TimeoutExpired as exc:
                last_err = exc
            if attempt <= self.max_retries:
                time.sleep(min(2.0 ** (attempt - 1), 8.0))

        raise RuntimeError(f"yanshi-fit {subcommand} failed after {self.max_retries + 1} attempts: {last_err}")

    def _run_v2_request(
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

        return self._execute(cmd, subcommand=subcommand, run_dir=run_dir, out_dir=out_dir, protocol="v2_request")

    def fit_plate_cli(
        self,
        *,
        plate_image: Path,
        text: str,
        script: str,
        run_dir: Path,
        constraints_path: Path | None = None,
        layout: str | None = None,
        work_size: int | None = None,
        master: str | None = None,
    ) -> YanshiRunResult:
        """Invoke real yanshi-fit `fit-plate` CLI with `--image/--text/--script/--out-ir/--out-compare`."""
        run_dir.mkdir(parents=True, exist_ok=True)
        out_dir = run_dir / "fit-plate_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_ir = out_dir / "plate_ir.json"
        out_compare = out_dir / "compare.png"
        residual_dir = out_dir / "residuals"
        residual_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.cfg.fit_bin,
            "fit-plate",
            "--image",
            str(plate_image),
            "--text",
            text,
            "--script",
            script,
            "--work-size",
            str(work_size or self.cfg.work_size),
            "--out-ir",
            str(out_ir),
            "--out-compare",
            str(out_compare),
            "--validate-ir",
            "--out-residual-dir",
            str(residual_dir),
        ]
        if master:
            cmd.extend(["--master", master])
        if layout:
            cmd.extend(["--layout", layout])
        if constraints_path is not None:
            cmd.extend(["--constraints", str(constraints_path)])

        return self._execute(
            cmd,
            subcommand="fit-plate",
            run_dir=run_dir,
            out_dir=out_dir,
            protocol="yanshi_cli",
            ir_candidates=[out_ir],
        )

    def fit_plate(
        self,
        crop_manifest: dict[str, Any],
        run_dir: Path,
        *,
        plate_image: Path | None = None,
        script: str = "kai",
        master: str | None = None,
        constraints_doc: dict[str, Any] | None = None,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli" and plate_image is not None:
            entries = crop_manifest.get("chars") or crop_manifest.get("glyphs") or []
            text = "".join(
                str(g.get("text") or g.get("char") or "")
                for g in entries
                if g.get("action", "keep") != "skip" and (g.get("text") or g.get("char"))
            )
            constraints_path: Path | None = None
            if constraints_doc is not None:
                run_dir.mkdir(parents=True, exist_ok=True)
                constraints_path = run_dir / "agent_constraints.json"
                yanshi_doc = to_yanshi_agent_constraints(constraints_doc)
                constraints_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            return self.fit_plate_cli(
                plate_image=plate_image,
                text=text or "永",
                script=script,
                run_dir=run_dir,
                constraints_path=constraints_path,
                master=master,
            )
        return self._run_v2_request("fit-plate", "crop_manifest.json", crop_manifest, run_dir)

    def refine(
        self,
        constraints_doc: dict[str, Any],
        run_dir: Path,
        *,
        plate_image: Path | None = None,
        char: str = "",
        script: str = "kai",
        master: str | None = None,
        crop_box: dict[str, Any] | None = None,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli" and plate_image is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            c_path = run_dir / "agent_constraints.json"
            yanshi_doc = to_yanshi_agent_constraints(constraints_doc)
            c_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            target_img = plate_image
            if isinstance(crop_box, dict) and all(k in crop_box for k in ("x", "y", "w", "h")):
                img = Image.open(plate_image).convert("RGB")
                iw, ih = img.size
                x0 = max(0, int(round(float(crop_box["x"]))))
                y0 = max(0, int(round(float(crop_box["y"]))))
                x1 = min(iw, max(x0 + 4, x0 + int(round(float(crop_box["w"])))))
                y1 = min(ih, max(y0 + 4, y0 + int(round(float(crop_box["h"])))))
                roi_path = run_dir / "refine_roi.png"
                img.crop((x0, y0, x1, y1)).save(roi_path)
                target_img = roi_path
            return self.fit_plate_cli(
                plate_image=target_img,
                text=char or "永",
                script=script,
                run_dir=run_dir,
                constraints_path=c_path,
                master=master,
            )
        return self._run_v2_request("refine", "agent_constraints.json", constraints_doc, run_dir)

    def style_fit(self, style_request: dict[str, Any], run_dir: Path) -> YanshiRunResult:
        return self._run_v2_request("style-fit", "style_fit_request.json", style_request, run_dir)
