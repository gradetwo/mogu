"""Subprocess wrapper for yanshi-fit CLI supporting both real yanshi-fit flags and v2 request protocol."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mogu.compose.constraints import translate_constraints_for_yanshi
from mogu.config import YanshiConfig
from mogu.ir.canonical import sha256_file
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

    def _run_help(self, args: list[str]) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                [self.cfg.fit_bin, *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            return proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or "")
        except Exception:  # noqa: BLE001
            return -1, ""

    def detect_protocol(self) -> str:
        proto = (self.cfg.cli_protocol or "auto").lower()
        if proto in ("yanshi_cli", "v2_request"):
            return proto
        if self._detected_protocol is not None:
            return self._detected_protocol
        _, fp_help = self._run_help(["fit-plate", "--help"])
        _, root_help = self._run_help(["--help"])
        combined = fp_help + "\n" + root_help
        has_yanshi_flags = "--image" in combined and any(
            flag in combined for flag in ("--out-ir", "--out-compare", "--out-json", "--constraints", "--work-size")
        )
        has_v2_request_flags = "--request" in combined and "--out-dir" in combined
        if has_yanshi_flags and not has_v2_request_flags:
            self._detected_protocol = "yanshi_cli"
        else:
            self._detected_protocol = "v2_request"
        return self._detected_protocol

    def probe_capabilities(self) -> dict[str, bool]:
        """Probe supported yanshi-fit subcommands via --capabilities JSON or per-subcommand probing."""
        if self._capabilities is not None:
            return dict(self._capabilities)

        # 1. Machine-readable --capabilities JSON if supported by binary
        rc_cap, out_cap = self._run_help(["--capabilities"])
        if rc_cap == 0 and out_cap.strip().startswith("{"):
            try:
                parsed = json.loads(out_cap.strip())
                if isinstance(parsed, dict) and any(k in parsed for k in ("fit_plate", "style_fit", "fit_single")):
                    self._capabilities = {
                        "fit_plate": bool(parsed.get("fit_plate", True)),
                        "fit_single": bool(parsed.get("fit_single", False)),
                        "style_fit": bool(parsed.get("style_fit", False)),
                        "refine": bool(parsed.get("refine", False)),
                    }
                    return dict(self._capabilities)
            except Exception:  # noqa: BLE001
                pass

        proto = self.detect_protocol()
        if proto == "v2_request":
            self._capabilities = {"fit_plate": True, "fit_single": True, "style_fit": True, "refine": True}
            return dict(self._capabilities)

        _, root_help = self._run_help(["--help"])
        caps = {"fit_plate": True, "fit_single": False, "style_fit": False, "refine": False}
        for key, subcmd in (("fit_single", "fit-single"), ("style_fit", "style-fit"), ("refine", "refine")):
            # If root usage explicitly lists the subcommand (outside an error echo), accept it
            if subcmd in root_help and f"未知参数: {subcmd}" not in root_help and f"未知参数:{subcmd}" not in root_help:
                caps[key] = True
                continue
            rc_sub, sub_text = self._run_help([subcmd, "--help"])
            low = sub_text.lower()
            sub_reject_markers = (
                "未知子命令",
                "unknown subcommand",
                "invalid choice",
                f"未知参数: {subcmd}",
                f"未知参数:{subcmd}",
                f"unknown argument: {subcmd}",
                f"unknown option: {subcmd}",
                f"unrecognized arguments: {subcmd}",
                f"unrecognized argument: {subcmd}",
                f"unexpected argument '{subcmd}'",
                f"unexpected argument {subcmd}",
            )
            if any(m in sub_text or m in low for m in sub_reject_markers):
                caps[key] = False
                continue
            if rc_sub == 0 and ("--image" in sub_text or "--request" in sub_text):
                caps[key] = True
            elif "未知参数: --help" in sub_text or "未知参数:--help" in sub_text:
                # Real yanshi-fit accepts valid subcommands and then rejects `--help` as an unknown flag
                caps[key] = True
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

    def fit_single_cli(
        self,
        *,
        crop_image: Path,
        char: str,
        script: str,
        run_dir: Path,
        constraints_path: Path | None = None,
        work_size: int | None = None,
        master: str | None = None,
    ) -> YanshiRunResult:
        """Invoke real yanshi-fit `fit-single --layout single_char` on a single Curator crop."""
        run_dir.mkdir(parents=True, exist_ok=True)
        out_dir = run_dir / "fit-single_out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_ir = out_dir / "plate_ir.json"
        out_compare = out_dir / "compare.png"
        residual_dir = out_dir / "residuals"
        residual_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            self.cfg.fit_bin,
            "fit-single",
            "--image",
            str(crop_image),
            "--text",
            char,
            "--script",
            script,
            "--layout",
            "single_char",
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
        if constraints_path is not None:
            cmd.extend(["--constraints", str(constraints_path)])

        return self._execute(
            cmd,
            subcommand="fit-single",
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
        use_curator_crops: bool = False,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli" and plate_image is not None:
            entries = crop_manifest.get("chars") or crop_manifest.get("glyphs") or []
            kept_entries = [
                g
                for g in entries
                if g.get("action", "keep") != "skip" and (g.get("text") or g.get("char"))
            ]
            if use_curator_crops and kept_entries and all(isinstance(g.get("crop_box"), dict) for g in kept_entries):
                # Crop each Curator-approved box and run fit-single (or fit-plate single_char), then merge into plate_ir.json
                run_dir.mkdir(parents=True, exist_ok=True)
                merged_out = run_dir / "fit-plate_out"
                merged_out.mkdir(parents=True, exist_ok=True)
                merged_residuals = merged_out / "residuals"
                merged_residuals.mkdir(parents=True, exist_ok=True)
                merged_crops = merged_out / "crops"
                merged_crops.mkdir(parents=True, exist_ok=True)

                img = Image.open(plate_image).convert("RGB")
                iw, ih = img.size
                plate_sha = sha256_file(plate_image)
                plate_id_val = str(crop_manifest.get("plate_id") or plate_image.stem)
                use_single_subcmd = self.probe_capabilities().get("fit_single", False)

                shared_constraints_path: Path | None = None
                all_dropped: list[dict[str, Any]] = []
                if constraints_doc is not None:
                    shared_constraints_path = run_dir / "agent_constraints.json"
                    yanshi_doc, dropped_c = translate_constraints_for_yanshi(constraints_doc)
                    shared_constraints_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                    all_dropped.extend(dropped_c)
                    if all_dropped:
                        (run_dir / "dropped_constraints.json").write_text(
                            json.dumps(all_dropped, ensure_ascii=False, indent=2), encoding="utf-8"
                        )

                merged_glyphs: list[dict[str, Any]] = []
                base_envelope: dict[str, Any] | None = None
                last_res: YanshiRunResult | None = None
                total_elapsed_ms = 0
                expected_chars: list[str] = []

                for c_idx, g in enumerate(kept_entries):
                    ch = str(g.get("text") or g.get("char"))
                    expected_chars.append(ch)
                    cb = g["crop_box"]
                    x0 = max(0, int(round(float(cb["x"]))))
                    y0 = max(0, int(round(float(cb["y"]))))
                    x1 = min(iw, max(x0 + 4, x0 + int(round(float(cb["w"])))))
                    y1 = min(ih, max(y0 + 4, y0 + int(round(float(cb["h"])))))
                    c_dir = run_dir / f"curator_crop_{c_idx:03d}"
                    c_dir.mkdir(parents=True, exist_ok=True)
                    crop_p = c_dir / f"crop_{c_idx:03d}.png"
                    img.crop((x0, y0, x1, y1)).save(crop_p)
                    crop_sha = sha256_file(crop_p)
                    if use_single_subcmd:
                        last_res = self.fit_single_cli(
                            crop_image=crop_p,
                            char=ch,
                            script=script,
                            run_dir=c_dir,
                            constraints_path=shared_constraints_path,
                            master=master,
                        )
                    else:
                        last_res = self.fit_plate_cli(
                            plate_image=crop_p,
                            text=ch,
                            script=script,
                            run_dir=c_dir,
                            constraints_path=shared_constraints_path,
                            layout="single_char",
                            master=master,
                        )
                    total_elapsed_ms += last_res.elapsed_ms
                    sub_ir = json.loads((last_res.out_dir / "plate_ir.json").read_text(encoding="utf-8"))
                    if base_envelope is None:
                        base_envelope = {k: v for k, v in sub_ir.items() if k != "glyphs"}

                    sub_res_dir = last_res.out_dir / "residuals"
                    sub_res_files = sorted(sub_res_dir.glob("*.json")) if sub_res_dir.exists() else []
                    sub_compare = last_res.out_dir / "compare.png"
                    sub_renders = sorted(p for p in last_res.out_dir.glob("*render*.png"))

                    for sub_g_idx, g_item in enumerate(sub_ir.get("glyphs") or []):
                        out_g_idx = len(merged_glyphs)
                        g_item = dict(g_item)
                        g_item["source_crop"] = {"bbox_px": [x0, y0, x1 - x0, y1 - y0]}

                        # Shift 2x3 source_to_em from crop-local to full-plate pixel coordinates
                        for container in (g_item, g_item.get("source") if isinstance(g_item.get("source"), dict) else None):
                            if container is None:
                                continue
                            aff = container.get("source_to_em")
                            if isinstance(aff, list) and len(aff) == 2 and all(isinstance(r, list) and len(r) == 3 for r in aff):
                                a, b, tx = float(aff[0][0]), float(aff[0][1]), float(aff[0][2])
                                c_a, d_a, ty = float(aff[1][0]), float(aff[1][1]), float(aff[1][2])
                                container["source_to_em"] = [
                                    [round(a, 6), round(b, 6), round(tx - a * x0 - b * y0, 4)],
                                    [round(c_a, 6), round(d_a, 6), round(ty - c_a * x0 - d_a * y0, 4)],
                                ]

                        if isinstance(g_item.get("source"), dict):
                            g_src = dict(g_item["source"])
                            g_src["crop_image_sha256"] = crop_sha
                            g_src["image_sha256"] = plate_sha
                            g_src["plate_id"] = plate_id_val
                            g_item["source"] = g_src

                        # Copy per-glyph evidence (target crop, compare.png, render.png)
                        shutil.copy2(crop_p, merged_crops / f"glyph_{out_g_idx}_target.png")
                        if sub_compare.exists():
                            shutil.copy2(sub_compare, merged_crops / f"glyph_{out_g_idx}_compare.png")
                        if sub_renders:
                            shutil.copy2(sub_renders[min(sub_g_idx, len(sub_renders) - 1)], merged_crops / f"glyph_{out_g_idx}_render.png")

                        # Merge per-glyph residual JSON into merged_out/residuals/glyph_{out_g_idx}_residual.json
                        if sub_res_files:
                            src_res = sub_res_files[min(sub_g_idx, len(sub_res_files) - 1)]
                            try:
                                res_payload = json.loads(src_res.read_text(encoding="utf-8"))
                                if g_item.get("glyph_id"):
                                    res_payload["glyph_id"] = g_item["glyph_id"]
                                (merged_residuals / f"glyph_{out_g_idx}_residual.json").write_text(
                                    json.dumps(res_payload, ensure_ascii=False, indent=2), encoding="utf-8"
                                )
                            except Exception:  # noqa: BLE001
                                shutil.copy2(src_res, merged_residuals / f"glyph_{out_g_idx}_residual.json")

                        merged_glyphs.append(g_item)

                merged_doc = dict(base_envelope or {"ir_version": "callig-ir/2.0", "kind": "plate"})
                # Rebuild plate-level source metadata from original plate_image (NOT crop_000.png!)
                merged_source = dict(merged_doc.get("source") or {}) if isinstance(merged_doc.get("source"), dict) else {}
                merged_source.update(
                    {
                        "plate_id": plate_id_val,
                        "image_path": str(plate_image),
                        "image_sha256": plate_sha,
                        "width": iw,
                        "height": ih,
                    }
                )
                merged_doc["source"] = merged_source
                merged_doc["glyphs"] = merged_glyphs
                actual_chars = [str(g.get("char") or "") for g in merged_glyphs]
                merged_doc["plate_stats"] = {
                    "glyph_count": len(merged_glyphs),
                    "manifest_alignment": {
                        "expected_count": len(expected_chars),
                        "actual_count": len(actual_chars),
                        "expected_chars": expected_chars,
                        "actual_chars": actual_chars,
                        "aligned": expected_chars == actual_chars,
                    },
                }
                (merged_out / "plate_ir.json").write_text(json.dumps(merged_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                assert last_res is not None
                return YanshiRunResult(
                    command=last_res.command,
                    returncode=0,
                    out_dir=merged_out,
                    stdout_log=last_res.stdout_log,
                    stderr_log=last_res.stderr_log,
                    elapsed_ms=total_elapsed_ms,
                    attempts=1,
                    protocol="yanshi_cli",
                    dropped_constraints=all_dropped,
                )
            text = "".join(str(g.get("text") or g.get("char") or "") for g in kept_entries)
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
