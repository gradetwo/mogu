"""Subprocess wrapper for yanshi-fit CLI supporting both real yanshi-fit flags and v2 request protocol."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mogu.compose.constraints import translate_constraints_for_yanshi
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
    roi_origin: tuple[int, int] | None = None
    original_crop_box: dict[str, Any] | None = None
    dropped_constraints: list[dict[str, Any]] | None = None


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
        self._capabilities: dict[str, bool] | None = None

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

    def probe_capabilities(self) -> dict[str, bool]:
        """Probe supported yanshi-fit subcommands (fit-plate, fit-single, style-fit, refine)."""
        if self._capabilities is not None:
            return dict(self._capabilities)
        proto = self.detect_protocol()
        if proto == "v2_request":
            self._capabilities = {"fit_plate": True, "fit_single": True, "style_fit": True, "refine": True}
            return dict(self._capabilities)
        caps = {"fit_plate": True, "fit_single": False, "style_fit": False, "refine": False}
        try:
            proc = subprocess.run(
                [self.cfg.fit_bin, "--help"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            help_text = (proc.stdout or "") + (proc.stderr or "")
            caps["fit_single"] = "fit-single" in help_text
            caps["style_fit"] = "style-fit" in help_text
            caps["refine"] = "refine" in help_text
        except Exception:  # noqa: BLE001
            pass
        self._capabilities = caps
        return dict(caps)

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
            dropped: list[dict[str, Any]] = []
            if constraints_doc is not None:
                run_dir.mkdir(parents=True, exist_ok=True)
                constraints_path = run_dir / "agent_constraints.json"
                yanshi_doc, dropped = translate_constraints_for_yanshi(constraints_doc)
                constraints_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                if dropped:
                    (run_dir / "dropped_constraints.json").write_text(
                        json.dumps(dropped, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
            res = self.fit_plate_cli(
                plate_image=plate_image,
                text=text or "永",
                script=script,
                run_dir=run_dir,
                constraints_path=constraints_path,
                master=master,
            )
            res.dropped_constraints = dropped
            return res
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
        ir_doc: dict[str, Any] | None = None,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli" and plate_image is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
            c_path = run_dir / "agent_constraints.json"
            yanshi_doc, dropped = translate_constraints_for_yanshi(constraints_doc, ir_doc=ir_doc)
            c_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            if dropped:
                (run_dir / "dropped_constraints.json").write_text(
                    json.dumps(dropped, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            target_img = plate_image
            roi_origin: tuple[int, int] | None = None
            orig_cb: dict[str, Any] | None = None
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
                roi_origin = (x0, y0)
                orig_cb = {"x": x0, "y": y0, "w": x1 - x0, "h": y1 - y0}
                (run_dir / "refine_roi_meta.json").write_text(
                    json.dumps({"plate_image": str(plate_image), "roi_origin": [x0, y0], "crop_box": orig_cb}, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            res = self.fit_plate_cli(
                plate_image=target_img,
                text=char or "永",
                script=script,
                run_dir=run_dir,
                constraints_path=c_path,
                master=master,
            )
            res.roi_origin = roi_origin
            res.original_crop_box = orig_cb
            res.dropped_constraints = dropped
            return res
        return self._run_v2_request("refine", "agent_constraints.json", constraints_doc, run_dir)

    def style_fit(self, style_request: dict[str, Any], run_dir: Path) -> YanshiRunResult:
        caps = self.probe_capabilities()
        if self.detect_protocol() == "yanshi_cli" and not caps.get("style_fit", False):
            raise RuntimeError(
                f"yanshi-fit binary '{self.cfg.fit_bin}' uses yanshi_cli protocol without 'style-fit' subcommand "
                f"(capabilities={caps}). Upgrade yanshi-fit to a version supporting 'style-fit' before running unseen synthesis."
            )
        return self._run_v2_request("style-fit", "style_fit_request.json", style_request, run_dir)
