"""Subprocess wrapper for yanshi-fit CLI supporting both real yanshi-fit flags and v2 request protocol."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import logging
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from mogu.compose.constraints import translate_constraints_for_yanshi
from mogu.config import YanshiConfig
import statistics

from mogu.ir.canonical import make_glyph_id, sha256_file
from mogu.ir.plate_adapter import _affine_to_2x3
from mogu.orchestrator.yanshi_cli import yanshi_script_name
from mogu.ir.validate import validate_ir_or_plate




def _shift_affine_origin(raw_affine: Any, ox: int, oy: int) -> Any:
    """Shift a 2x3 list OR yanshi 7-param affine dict from crop-local to full-plate pixel coordinates."""
    if raw_affine is None:
        return None
    m = _affine_to_2x3(raw_affine)
    a, b, tx = m[0][0], m[0][1], m[0][2]
    c, d, ty = m[1][0], m[1][1], m[1][2]
    new_tx = round(tx - a * ox - b * oy, 4)
    new_ty = round(ty - c * ox - d * oy, 4)
    if isinstance(raw_affine, dict):
        out = dict(raw_affine)
        out["tx"] = new_tx
        out["ty"] = new_ty
        return out
    if isinstance(raw_affine, list) and len(raw_affine) == 2 and all(isinstance(r, list) and len(r) == 3 for r in raw_affine):
        return [
            [round(a, 6), round(b, 6), new_tx],
            [round(c, 6), round(d, 6), new_ty],
        ]
    return raw_affine


def _filter_constraints_for_crop(
    constraints_doc: dict[str, Any] | None,
    *,
    entry_glyph_id: str | None,
    char: str,
) -> dict[str, Any] | None:
    """Select per-glyph constraints for a Curator crop without dropping global directives."""
    if not constraints_doc:
        return None
    target_gid = str(constraints_doc.get("glyph_id") or "").strip()
    target_char = str(constraints_doc.get("char") or "").strip()
    canonical_gid = str(constraints_doc.get("canonical_glyph_id") or "").strip()
    if not target_gid and not target_char:
        # Untargeted document: global directives apply to every crop as-is.
        return constraints_doc
    matched = False
    if target_gid:
        gids = {target_gid}
        if canonical_gid:
            gids.add(canonical_gid)
        if entry_glyph_id:
            entry = str(entry_glyph_id)
            matched = entry in gids or entry == f"export:{target_gid}" or (
                bool(canonical_gid) and entry == f"export:{canonical_gid}"
            )
        elif "/" in target_gid:
            # No exact manifest glyph_id available: fall back to the char segment of `master/work/char/idx`.
            parts = target_gid.split("/")
            if len(parts) >= 3 and parts[2] == char:
                matched = True
    elif target_char:
        matched = target_char == char

    if matched:
        return constraints_doc
    global_only: dict[str, Any] = {}
    for key in ("global_hints", "hard_veto", "weight_map_path", "weight_map", "schema_version"):
        if key == "weight_map" and "weight_map_path" in global_only:
            continue
        if key in constraints_doc and constraints_doc[key]:
            global_only[key] = constraints_doc[key]
    if global_only:
        global_only["glyph_id"] = ""
        return global_only
    return None

logger = logging.getLogger(__name__)

_KNOWN_MANIFEST_ACTIONS = {'keep', 'skip', 're_crop', 'split', 'merge'}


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
    skipped_invalid_crops: list[dict[str, Any]] | None = None
    fallback_reason: str | None = None
    state_glyph_id: str | None = None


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
        self._help_cache: dict[tuple[str, ...], tuple[int, str]] = {}

    def _run_help(self, args: list[str]) -> tuple[int, str]:
        cache_key = (str(self.cfg.fit_bin), *(str(a) for a in args))
        cached = self._help_cache.get(cache_key)
        if cached is not None:
            return cached
        try:
            proc = subprocess.run(
                [self.cfg.fit_bin, *args],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            res = (proc.returncode, (proc.stdout or "") + "\n" + (proc.stderr or ""))
        except Exception:  # noqa: BLE001
            res = (-1, "")
        self._help_cache[cache_key] = res
        return res

    def detect_protocol(self) -> str:
        proto = (self.cfg.cli_protocol or "auto").lower()
        if proto in ("yanshi_cli", "v2_request"):
            return proto
        if self._detected_protocol is not None:
            return self._detected_protocol
        rc_fp, fp_help = self._run_help(["fit-plate", "--help"])
        rc_root, root_help = self._run_help(["--help"])
        combined = (fp_help + "\n" + root_help).strip()
        if rc_fp == -1 and rc_root == -1 and not combined:
            # Binary is missing, non-executable, or crashed: fail closed instead of pretending v2_request works.
            self._detected_protocol = "unavailable"
            return self._detected_protocol
        has_yanshi_flags = "--image" in combined and any(
            flag in combined for flag in ("--out-ir", "--out-compare", "--out-json", "--constraints", "--work-size")
        )
        # Real yanshi-fit v0.3+ supports both `--image/--out-ir/--work-size` AND `--request/--out-dir`
        # (for style-fit/refine); treat any binary advertising yanshi-fit image CLI flags as `yanshi_cli`.
        if has_yanshi_flags:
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
                if isinstance(parsed, dict) and any(
                    k in parsed for k in ("fit_plate", "style_fit", "fit_single", "subcommands", "options")
                ):
                    sub = set()
                    if isinstance(parsed.get("subcommands"), list):
                        sub = {str(x).replace("-", "_") for x in parsed["subcommands"]}
                    opts = parsed.get("options") if isinstance(parsed.get("options"), dict) else {}
                    def _cap(name: str, sub_name: str, opt_flag: str | None = None) -> bool:
                        if name in parsed and isinstance(parsed[name], bool):
                            return bool(parsed[name])
                        if sub_name in sub:
                            return True
                        if opt_flag:
                            if opt_flag in opts:
                                return bool(opts[opt_flag])
                            if any(str(x) == opt_flag for x in (parsed.get("options") or [])):
                                return True
                        return False
                    self._capabilities = {
                        "fit_plate": _cap("fit_plate", "fit_plate"),
                        "fit_single": _cap("fit_single", "fit_single"),
                        "style_fit": _cap("style_fit", "style_fit"),
                        "refine": _cap("refine", "refine"),
                        "out_dir": _cap("out_dir", "out_dir", "--out-dir"),
                        "weight_map": _cap("weight_map", "weight_map", "--weight-map"),
                        "work_id": _cap("work_id", "work_id", "--work-id"),
                        "plate_id": _cap("plate_id", "plate_id", "--plate-id"),
                        "style_strength": _cap("style_strength", "style_strength", "--style-strength"),
                    }
                    return dict(self._capabilities)
            except Exception:  # noqa: BLE001
                pass

        proto = self.detect_protocol()
        if proto == "unavailable":
            self._capabilities = {
                "fit_plate": False, "fit_single": False, "style_fit": False, "refine": False,
                "out_dir": False, "weight_map": False, "work_id": False, "plate_id": False,
                "style_strength": False,
            }
            return dict(self._capabilities)
        if proto == "v2_request":
            self._capabilities = {
                "fit_plate": True, "fit_single": True, "style_fit": True, "refine": True,
                "out_dir": True, "weight_map": True, "work_id": True, "plate_id": True,
                "style_strength": True,
            }
            return dict(self._capabilities)

        _, fp_help = self._run_help(["fit-plate", "--help"])
        _, root_help = self._run_help(["--help"])
        combined_help = fp_help + "\n" + root_help
        root_norm = root_help.strip()
        root_lines_clean = [
            ln for ln in root_help.splitlines()
            if not any(
                bad in ln.lower()
                for bad in ("未知参数", "未知子命令", "unknown argument", "unknown subcommand", "unknown option", "unrecognized", "unexpected argument")
            )
        ]

        def _listed_as_subcommand(subcmd: str) -> bool:
            import re as _re
            pat = _re.compile(rf"(?:^|[\s|<\[]){_re.escape(subcmd)}(?:$|[\s|>\],])")
            return any(pat.search(ln) for ln in root_lines_clean)

        caps = {
            "fit_plate": True,
            "fit_single": False,
            "style_fit": False,
            "refine": False,
            "out_dir": ("--out-dir" in combined_help),
            "weight_map": ("--weight-map" in combined_help),
            "work_id": ("--work-id" in combined_help),
            "plate_id": ("--plate-id" in combined_help),
            "style_strength": False,
        }
        fp_low = fp_help.lower()
        if any(
            m in fp_help or m in fp_low
            for m in (
                "未知子命令",
                "unknown subcommand",
                "未知参数: fit-plate",
                "未知参数:fit-plate",
                "unknown argument: fit-plate",
                "unrecognized arguments: fit-plate",
            )
        ):
            caps["fit_plate"] = False

        for key, subcmd in (("fit_single", "fit-single"), ("style_fit", "style-fit"), ("refine", "refine")):
            # If root usage explicitly lists the subcommand (outside an error echo), accept it
            if _listed_as_subcommand(subcmd):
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
            # Legacy single-mode binaries ignore unknown positional subcommands when
            # `--help` is passed and simply echo root help with exit code 0.
            sub_norm = sub_text.strip()
            if rc_sub == 0 and root_norm and sub_norm == root_norm and not _listed_as_subcommand(subcmd):
                caps[key] = False
                continue
            if rc_sub == 0 and ("--image" in sub_text or "--request" in sub_text):
                if subcmd in sub_text:
                    caps[key] = True
                else:
                    caps[key] = False
            elif "未知参数: --help" in sub_text or "未知参数:--help" in sub_text:
                # Real yanshi-fit accepts valid subcommands and then rejects `--help` as an unknown flag
                caps[key] = True
        # yanshi-fit style-fit request accepts style_strength once style-fit itself is available.
        caps["style_strength"] = bool(caps.get("style_fit")) or ("--style-strength" in combined_help)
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
        weight_map_path: Path | None = None,
        work_id: str | None = None,
        plate_id: str | None = None,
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
        caps = self.probe_capabilities()
        if caps.get("out_dir", False):
            cmd.extend(["--out-dir", str(out_dir)])
        if weight_map_path is not None and weight_map_path.exists() and caps.get("weight_map", False):
            cmd.extend(["--weight-map", str(weight_map_path)])
        if work_id and caps.get("work_id", False):
            cmd.extend(["--work-id", str(work_id)])
        if plate_id and caps.get("plate_id", False):
            cmd.extend(["--plate-id", str(plate_id)])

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
        work_id: str | None = None,
        plate_id: str | None = None,
        weight_map_path: Path | None = None,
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
        caps = self.probe_capabilities()
        if caps.get("out_dir", False):
            cmd.extend(["--out-dir", str(out_dir)])
        if work_id and caps.get("work_id", False):
            cmd.extend(["--work-id", str(work_id)])
        if plate_id and caps.get("plate_id", False):
            cmd.extend(["--plate-id", str(plate_id)])
        if weight_map_path is not None and weight_map_path.exists() and caps.get("weight_map", False):
            cmd.extend(["--weight-map", str(weight_map_path)])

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
        work_id: str | None = None,
        existing_glyph_ids: set[str] | None = None,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli" and plate_image is not None:
            entries = crop_manifest.get("chars") or crop_manifest.get("glyphs") or []
            unknown_actions: list[dict[str, Any]] = []
            for e_idx, g in enumerate(entries):
                act = str(g.get("action", "keep"))
                if act not in _KNOWN_MANIFEST_ACTIONS:
                    unknown_actions.append({"index": e_idx, "char": g.get("text") or g.get("char"), "action": act})
            if unknown_actions:
                logger.warning("Curator manifest contains unknown actions (treated as keep): %s", unknown_actions)
            kept_entries = [
                g
                for g in entries
                if g.get("action", "keep") != "skip" and (g.get("text") or g.get("char"))
            ]
            fallback_reason: str | None = None
            if use_curator_crops and kept_entries and not all(isinstance(g.get("crop_box"), dict) for g in kept_entries):
                fallback_reason = "missing_crop_box"
                logger.warning(
                    "use_curator_crops=True requested but some manifest entries lack crop_box; falling back to whole-plate fit_plate"
                )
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

                all_dropped: list[dict[str, Any]] = []
                skipped_invalid_crops: list[dict[str, Any]] = []
                crop_tasks: list[dict[str, Any]] = []

                for c_idx, g in enumerate(kept_entries):
                    ch = str(g.get("text") or g.get("char"))
                    cb = g["crop_box"]
                    try:
                        raw_x = float(cb["x"])
                        raw_y = float(cb["y"])
                        raw_w = float(cb["w"])
                        raw_h = float(cb["h"])
                    except (KeyError, TypeError, ValueError):
                        skipped_invalid_crops.append({"index": c_idx, "char": ch, "crop_box": cb, "reason": "malformed_crop_box"})
                        continue
                    if raw_w < 4 or raw_h < 4 or raw_x >= iw or raw_y >= ih or (raw_x + raw_w) <= 0 or (raw_y + raw_h) <= 0:
                        skipped_invalid_crops.append({"index": c_idx, "char": ch, "crop_box": cb, "reason": "out_of_bounds_or_too_small"})
                        continue
                    x0 = max(0, int(round(raw_x)))
                    y0 = max(0, int(round(raw_y)))
                    x1 = min(iw, int(round(raw_x + raw_w)))
                    y1 = min(ih, int(round(raw_y + raw_h)))
                    if (x1 - x0) < 4 or (y1 - y0) < 4:
                        skipped_invalid_crops.append({"index": c_idx, "char": ch, "crop_box": cb, "reason": "clipped_too_small"})
                        continue

                    c_dir = run_dir / f"curator_crop_{c_idx:03d}"
                    c_dir.mkdir(parents=True, exist_ok=True)
                    crop_p = c_dir / f"crop_{c_idx:03d}.png"
                    img.crop((x0, y0, x1, y1)).save(crop_p)
                    crop_sha = sha256_file(crop_p)

                    # P0-4: per-glyph constraint filtering (never broadcast one glyph's constraints to others)
                    crop_constraints_path: Path | None = None
                    matched_c = _filter_constraints_for_crop(
                        constraints_doc,
                        entry_glyph_id=str(g.get("glyph_id") or "") or None,
                        char=ch,
                    )
                    if matched_c is not None:
                        crop_constraints_path = c_dir / "agent_constraints.json"
                        yanshi_doc, dropped_c = translate_constraints_for_yanshi(matched_c)
                        crop_constraints_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
                        all_dropped.extend(dropped_c)

                    crop_tasks.append(
                        {
                            "c_idx": c_idx,
                            "ch": ch,
                            "x0": x0,
                            "y0": y0,
                            "x1": x1,
                            "y1": y1,
                            "c_dir": c_dir,
                            "crop_p": crop_p,
                            "crop_sha": crop_sha,
                            "constraints_path": crop_constraints_path,
                            "plate_id": f"{plate_id_val}_c{c_idx:03d}",
                        }
                    )

                def _run_one_crop(task: dict[str, Any]) -> YanshiRunResult:
                    if use_single_subcmd:
                        return self.fit_single_cli(
                            crop_image=task["crop_p"],
                            char=task["ch"],
                            script=script,
                            run_dir=task["c_dir"],
                            constraints_path=task["constraints_path"],
                            master=master,
                            work_id=work_id or plate_id_val,
                            plate_id=task["plate_id"],
                        )
                    return self.fit_plate_cli(
                        plate_image=task["crop_p"],
                        text=task["ch"],
                        script=script,
                        run_dir=task["c_dir"],
                        constraints_path=task["constraints_path"],
                        layout="single_char",
                        master=master,
                        work_id=work_id or plate_id_val,
                        plate_id=task["plate_id"],
                    )

                max_crop_workers = min(max(1, int(self.cfg.jobs)), max(1, len(crop_tasks)))
                if max_crop_workers > 1 and len(crop_tasks) > 1:
                    with ThreadPoolExecutor(max_workers=max_crop_workers) as pool:
                        crop_results = list(pool.map(_run_one_crop, crop_tasks))
                else:
                    crop_results = [_run_one_crop(t) for t in crop_tasks]

                merged_glyphs: list[dict[str, Any]] = []
                crops_index: dict[str, dict[str, Any]] = {}
                base_envelope: dict[str, Any] | None = None
                last_res: YanshiRunResult | None = None
                total_elapsed_ms = 0
                expected_chars: list[str] = []
                char_counts: dict[str, int] = {}
                sub_plate_stats: list[tuple[dict[str, Any], int]] = []
                sub_materials: list[dict[str, Any]] = []
                agg_timing: dict[str, float] = {}
                agg_warnings: list[str] = []
                used_gids: set[str] = set(existing_glyph_ids or ())

                for task, sub_res in zip(crop_tasks, crop_results):
                    ch = task["ch"]
                    x0, y0, x1, y1 = task["x0"], task["y0"], task["x1"], task["y1"]
                    crop_p = task["crop_p"]
                    crop_sha = task["crop_sha"]
                    expected_chars.append(ch)
                    last_res = sub_res
                    total_elapsed_ms += sub_res.elapsed_ms

                    sub_ir_path = sub_res.out_dir / "plate_ir.json"
                    if not sub_ir_path.exists():
                        alt_ir = sub_res.out_dir / "ir.json"
                        if alt_ir.exists():
                            sub_ir_path = alt_ir
                        else:
                            continue
                    sub_ir = json.loads(sub_ir_path.read_text(encoding="utf-8"))
                    if base_envelope is None:
                        base_envelope = {k: v for k, v in sub_ir.items() if k != "glyphs"}
                    sub_glyph_count = max(1, len(sub_ir.get("glyphs") or []))
                    if isinstance(sub_ir.get("plate_stats"), dict):
                        sub_plate_stats.append((sub_ir["plate_stats"], sub_glyph_count))
                    for w in sub_ir.get("warnings") or []:
                        if str(w) not in agg_warnings:
                            agg_warnings.append(str(w))
                    if isinstance(sub_ir.get("material"), dict):
                        sub_materials.append(sub_ir["material"])
                    if isinstance(sub_ir.get("timing"), dict):
                        for tk, tv in sub_ir["timing"].items():
                            if isinstance(tv, (int, float)):
                                agg_timing[tk] = agg_timing.get(tk, 0.0) + float(tv)

                    sub_res_dir = sub_res.out_dir / "residuals"
                    sub_res_files = sorted(sub_res_dir.glob("*.json")) if sub_res_dir.exists() else []
                    sub_compare = sub_res.out_dir / "compare.png"
                    sub_glyphs_dir = sub_res.out_dir / "glyphs"
                    sub_renders_flat = sorted(p for p in sub_res.out_dir.glob("*render*.png"))

                    for sub_g_idx, g_item in enumerate(sub_ir.get("glyphs") or []):
                        g_item = dict(g_item)
                        raw_yanshi_gid = str(g_item.get("glyph_id") or "")
                        g_ch = str(g_item.get("char") or ch)
                        # Guarantee unique glyph_id consistent with provenance work_id and existing DB rows
                        occ = char_counts.get(g_ch, 0)
                        if existing_glyph_ids:
                            while make_glyph_id(master or "unknown_master", work_id or plate_id_val, g_ch, occ) in used_gids:
                                occ += 1
                        char_counts[g_ch] = occ + 1
                        unique_gid = make_glyph_id(master or "unknown_master", work_id or plate_id_val, g_ch, occ)
                        used_gids.add(unique_gid)
                        g_item["glyph_id"] = unique_gid
                        safe_gid = unique_gid.replace("/", "__")

                        # P0-1: preserve real yanshi SourceCropIr {plate_id, x, y, w, h, pad} & translate x/y
                        raw_sc = g_item.get("source_crop")
                        if isinstance(raw_sc, dict) and all(k in raw_sc for k in ("x", "y", "w", "h")):
                            shifted_sc = dict(raw_sc)
                            shifted_sc["plate_id"] = plate_id_val
                            shifted_sc["x"] = int(round(float(raw_sc["x"]))) + x0
                            shifted_sc["y"] = int(round(float(raw_sc["y"]))) + y0
                            shifted_sc["w"] = max(1, int(round(float(raw_sc["w"]))))
                            shifted_sc["h"] = max(1, int(round(float(raw_sc["h"]))))
                            shifted_sc.pop("crop_image_sha256", None)
                            g_item["source_crop"] = shifted_sc
                        else:
                            raw_pad = raw_sc.get("pad") if isinstance(raw_sc, dict) else None
                            if not isinstance(raw_pad, dict):
                                raw_pad = {"left": 0, "top": 0, "right": 0, "bottom": 0}
                            g_item["source_crop"] = {
                                "plate_id": plate_id_val,
                                "x": x0,
                                "y": y0,
                                "w": x1 - x0,
                                "h": y1 - y0,
                                "pad": dict(raw_pad),
                            }
                        # Keep crop hash outside yanshi SourceCropIr (not part of its serde schema)
                        g_item["crop_image_sha256"] = crop_sha

                        # P0-1: shift geometry.source_to_em (real yanshi 7-param dict OR 2x3 list), top-level, and source.source_to_em
                        if isinstance(g_item.get("geometry"), dict) and g_item["geometry"].get("source_to_em") is not None:
                            g_geom = dict(g_item["geometry"])
                            g_geom["source_to_em"] = _shift_affine_origin(g_geom["source_to_em"], x0, y0)
                            g_item["geometry"] = g_geom
                        if g_item.get("source_to_em") is not None:
                            g_item["source_to_em"] = _shift_affine_origin(g_item["source_to_em"], x0, y0)
                        if isinstance(g_item.get("source"), dict):
                            g_src = dict(g_item["source"])
                            if g_src.get("source_to_em") is not None:
                                g_src["source_to_em"] = _shift_affine_origin(g_src["source_to_em"], x0, y0)
                            g_src["crop_image_sha256"] = crop_sha
                            g_src["image_sha256"] = plate_sha
                            g_src["plate_id"] = plate_id_val
                            g_item["source"] = g_src

                        # P0-2 & P1-7 & P1-10: save per-glyph evidence & fit_state.bin keyed by unique glyph_id
                        idx_entry: dict[str, Any] = {"glyph_id": unique_gid, "char": g_ch}
                        t_dst = merged_crops / f"{safe_gid}_target.png"
                        y_target = sub_glyphs_dir / f"{sub_g_idx:03d}" / "target.png"
                        shutil.copy2(y_target if y_target.exists() else crop_p, t_dst)
                        idx_entry["target"] = str(t_dst)

                        y_render = sub_glyphs_dir / f"{sub_g_idx:03d}" / "render.png"
                        r_src: Path | None = None
                        if y_render.exists():
                            r_src = y_render
                        elif sub_renders_flat:
                            r_src = sub_renders_flat[min(sub_g_idx, len(sub_renders_flat) - 1)]
                        if r_src is not None and r_src.exists():
                            r_dst = merged_crops / f"{safe_gid}_render.png"
                            shutil.copy2(r_src, r_dst)
                            idx_entry["render"] = str(r_dst)

                        idx_entry["state_glyph_id"] = raw_yanshi_gid or unique_gid
                        y_state = sub_res.out_dir / "fit_state.bin"
                        if not y_state.exists():
                            y_state = sub_glyphs_dir / f"{sub_g_idx:03d}" / "fit_state.bin"
                        if y_state.exists():
                            fs_dst = merged_crops / f"{safe_gid}_fit_state.bin"
                            shutil.copy2(y_state, fs_dst)
                            idx_entry["fit_state"] = str(fs_dst)

                        if sub_compare.exists():
                            cmp_dst = merged_crops / f"{safe_gid}_compare.png"
                            shutil.copy2(sub_compare, cmp_dst)
                            idx_entry["compare"] = str(cmp_dst)

                        # Merge residual JSON keyed by safe_gid with updated glyph_id, char, and shifted source_crop
                        if sub_res_files:
                            src_res = sub_res_files[min(sub_g_idx, len(sub_res_files) - 1)]
                            res_dst = merged_residuals / f"{safe_gid}_residual.json"
                            try:
                                res_payload = json.loads(src_res.read_text(encoding="utf-8"))
                                res_payload["glyph_id"] = unique_gid
                                res_payload["char"] = g_ch
                                res_payload["source_crop"] = dict(g_item["source_crop"])
                                res_dst.write_text(json.dumps(res_payload, ensure_ascii=False, indent=2), encoding="utf-8")
                            except Exception:  # noqa: BLE001
                                shutil.copy2(src_res, res_dst)
                            idx_entry["residual"] = str(res_dst)

                        crops_index[unique_gid] = idx_entry
                        merged_glyphs.append(g_item)

                if all_dropped:
                    (run_dir / "dropped_constraints.json").write_text(
                        json.dumps(all_dropped, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                (merged_crops / "index.json").write_text(
                    json.dumps(crops_index, ensure_ascii=False, indent=2), encoding="utf-8"
                )

                merged_doc = dict(base_envelope or {"ir_version": "2.0", "kind": "plate_fit"})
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

                # P1-8: aggregate plate_stats, timing, & material across sub-runs instead of dropping them
                agg_stats: dict[str, Any] = {"glyph_count": len(merged_glyphs)}
                for mean_key in ("mean_final_loss", "mean_final_iou", "mean_final_l1"):
                    pairs = [
                        (float(s[mean_key]), w)
                        for s, w in sub_plate_stats
                        if isinstance(s.get(mean_key), (int, float))
                    ]
                    if pairs:
                        wsum = sum(w for _, w in pairs) or 1
                        agg_stats[mean_key] = round(sum(v * w for v, w in pairs) / wsum, 5)
                for sum_key in ("outer_evaluations", "total_inner_iterations", "elapsed_ms"):
                    vals = [int(s[sum_key]) for s, _ in sub_plate_stats if isinstance(s.get(sum_key), (int, float))]
                    if vals:
                        agg_stats[sum_key] = sum(vals)
                agg_stats.setdefault("elapsed_ms", total_elapsed_ms)

                if agg_timing:
                    merged_doc["timing"] = {k: round(v, 3) for k, v in agg_timing.items()}

                if sub_materials:
                    agg_mat: dict[str, Any] = dict(sub_materials[0])
                    for mk in ("fitted_nib_angle_deg", "fitted_nib_ar"):
                        mvals = [float(m[mk]) for m in sub_materials if isinstance(m.get(mk), (int, float))]
                        if mvals:
                            agg_mat[mk] = round(statistics.median(mvals), 4)
                    merged_doc["material"] = agg_mat

                actual_chars = [str(g.get("char") or "") for g in merged_glyphs]
                aligned = (expected_chars == actual_chars) and (len(merged_glyphs) == len(expected_chars))
                agg_stats["manifest_alignment"] = {
                    "expected_count": len(expected_chars),
                    "actual_count": len(actual_chars),
                    "expected_chars": expected_chars,
                    "actual_chars": actual_chars,
                    "aligned": aligned,
                    "skipped_invalid_crops": skipped_invalid_crops,
                    "unknown_actions": unknown_actions,
                }
                merged_doc["plate_stats"] = agg_stats
                merged_doc["warnings"] = agg_warnings
                if isinstance(merged_doc.get("producer"), dict):
                    merged_prod = dict(merged_doc["producer"])
                    merged_prod["run_id"] = f"curator_merge_{plate_id_val}"
                    merged_doc["producer"] = merged_prod

                if not aligned:
                    raise RuntimeError(
                        f"Curator crop merge manifest alignment failed: expected={expected_chars} actual={actual_chars}"
                    )
                if last_res is None or not merged_glyphs:
                    raise RuntimeError(
                        f"No valid curator crops remained after bounds validation (skipped={len(skipped_invalid_crops)})"
                    )
                (merged_out / "plate_ir.json").write_text(json.dumps(merged_doc, ensure_ascii=False, indent=2), encoding="utf-8")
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
                    skipped_invalid_crops=skipped_invalid_crops,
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
                work_id=work_id,
                plate_id=str(crop_manifest.get("plate_id") or plate_image.stem),
            )
            res.dropped_constraints = dropped
            res.fallback_reason = fallback_reason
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
        fit_state_path: Path | None = None,
        weight_map_path: Path | None = None,
        state_glyph_id: str | None = None,
    ) -> YanshiRunResult:
        proto = self.detect_protocol()
        if proto == "yanshi_cli":
            run_dir.mkdir(parents=True, exist_ok=True)
            c_path = run_dir / "agent_constraints.json"
            yanshi_doc, dropped = translate_constraints_for_yanshi(constraints_doc, ir_doc=ir_doc)
            wm_resolved: Path | None = weight_map_path
            if wm_resolved is None and isinstance(constraints_doc.get("weight_map_path"), str) and constraints_doc["weight_map_path"]:
                wm_resolved = Path(constraints_doc["weight_map_path"])
            if wm_resolved is not None and wm_resolved.exists():
                # yanshi AgentConstraints.weight_map uses serde alias="weight_map_path":
                # emit exactly one key to avoid duplicate-field deserialization errors.
                yanshi_doc.pop("weight_map_path", None)
                yanshi_doc["weight_map"] = str(wm_resolved)
            if state_glyph_id:
                yanshi_doc["glyph_id"] = str(state_glyph_id)
            c_path.write_text(json.dumps(yanshi_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            if dropped:
                (run_dir / "dropped_constraints.json").write_text(
                    json.dumps(dropped, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            caps = self.probe_capabilities()
            if caps.get("refine", False) and fit_state_path is not None and fit_state_path.exists():
                out_dir = run_dir / "refine_out"
                out_dir.mkdir(parents=True, exist_ok=True)
                cmd = [
                    self.cfg.fit_bin,
                    "refine",
                    "--state",
                    str(fit_state_path),
                    "--constraints",
                    str(c_path),
                    "--out-dir",
                    str(out_dir),
                ]
                if wm_resolved is not None and wm_resolved.exists() and caps.get("weight_map", False):
                    cmd.extend(["--weight-map", str(wm_resolved)])
                (run_dir / "refine_meta.json").write_text(
                    json.dumps(
                        {
                            "mode": "state_refine",
                            "glyph_id": str(constraints_doc.get("glyph_id") or (ir_doc or {}).get("glyph_id") or ""),
                            "state_glyph_id": state_glyph_id
                            or str(constraints_doc.get("glyph_id") or (ir_doc or {}).get("glyph_id") or ""),
                            "fit_state_path": str(fit_state_path),
                            "weight_map_path": str(wm_resolved) if wm_resolved is not None else None,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                res = self._execute(
                    cmd,
                    subcommand="refine",
                    run_dir=run_dir,
                    out_dir=out_dir,
                    protocol="yanshi_cli",
                    ir_candidates=[out_dir / "ir.json", out_dir / "plate_ir.json"],
                )
                res.dropped_constraints = dropped
                res.state_glyph_id = state_glyph_id or str(
                    constraints_doc.get("glyph_id") or (ir_doc or {}).get("glyph_id") or ""
                ) or None
                return res
            if plate_image is None:
                raise RuntimeError("yanshi_cli refine requires either fit_state_path (with refine subcommand) or plate_image")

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
            (run_dir / "refine_meta.json").write_text(
                json.dumps(
                    {
                        "mode": "roi_refit",
                        "glyph_id": str(constraints_doc.get("glyph_id") or (ir_doc or {}).get("glyph_id") or ""),
                        "fit_state_path": str(fit_state_path) if fit_state_path is not None else None,
                        "weight_map_path": str(wm_resolved) if wm_resolved is not None else None,
                        "roi_origin": list(roi_origin) if roi_origin is not None else None,
                        "crop_box": orig_cb,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            res = self.fit_plate_cli(
                plate_image=target_img,
                text=char or "永",
                script=script,
                run_dir=run_dir,
                constraints_path=c_path,
                master=master,
                weight_map_path=wm_resolved,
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
        # `generation_tier` is mogu-internal provenance metadata; current yanshi-fit
        # style-fit request schemas reject unknown fields, so strip it before sending.
        req_payload = dict(style_request)
        req_payload.pop("generation_tier", None)
        return self._run_v2_request("style-fit", "style_fit_request.json", req_payload, run_dir)
