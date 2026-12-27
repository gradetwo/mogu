"""BlindRank role: anonymized candidate ranking without exposing energy scores."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import re
import json
import uuid
from pathlib import Path
from typing import Any

from mogu.compose.candidates import CandidateRecord, anonymize_candidates_for_blind_rank
from mogu.vision.panels import generate_blind_rank_sheet
from mogu.vision.provider import VLMProvider
from mogu.vision.verdicts import HARD_VETO_CODES, validate_verdict_consistency

RUBRIC_PATH = Path(__file__).resolve().parent.parent / "rubrics" / "blind_rank_1.0.md"
PROMPT_VERSION = "blind_rank_1.0"


def run_blind_rank(
    provider: VLMProvider,
    *,
    char: str,
    script: str,
    master_id: str,
    candidates: list[CandidateRecord],
    reference_paths: list[Path],
    out_dir: Path,
    seed: int = 42,
    round_num: int = 1,
    swap_test: bool = False,
) -> tuple[dict[str, Any], str | None, dict[str, str]]:
    """Anonymize candidates, build comparison sheet, and invoke BlindRank VLM.

    When ``swap_test=True``, a second sheet with reversed candidate column order (same labels
    and images) is evaluated; a winner is accepted only when both orders agree, cancelling
    simple left/right position bias. Inconsistent pairs are recorded as ties (winner=None).
    Returns (verdict_doc, winner_candidate_id_or_None, label_to_candidate_id).
    """
    rubric_text = RUBRIC_PATH.read_text(encoding="utf-8")
    rubric_hash = hashlib.sha256(rubric_text.encode("utf-8")).hexdigest()[:16]

    blind_items, label_to_id = anonymize_candidates_for_blind_rank(candidates, seed=seed)
    sheet_info = generate_blind_rank_sheet(
        blind_items,
        reference_paths,
        char=char,
        script=script,
        out_path=out_dir / f"blind_rank_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(char)).strip('._') or hashlib.sha256(str(char).encode('utf-8')).hexdigest()[:8]}_s{seed}.png",
    )

    context = {
        "char": char,
        "script": script,
        "master_id": master_id,
        "labels": [b["label"] for b in blind_items],
    }
    prompt = f"{rubric_text}\n\n## Blind Comparison Context\n```json\n{json.dumps(context, ensure_ascii=False)}\n```\n"
    resp = provider.complete_json(
        role="blind_rank",
        prompt=prompt,
        prompt_version=PROMPT_VERSION,
        image_paths=[Path(sheet_info["sheet_path"])],
        extra_context={"char": char, "master_id": master_id, "seed": seed, "rubric_hash": rubric_hash},
    )
    verdict = dict(resp.parsed_json)
    verdict.setdefault("schema_version", "agent-verdict/1.0")
    verdict.setdefault("verdict_id", f"vb_{uuid.uuid4().hex[:12]}")
    verdict["role"] = "blind_rank"
    task = dict(verdict.get("task") or {})
    task.setdefault("glyph_id", f"blind_rank:{master_id}:{script}:{char}")
    task.setdefault("char", char)
    task.setdefault("script", script)
    task.setdefault("master_id", master_id)
    task.setdefault("round", int(round_num))
    verdict["task"] = task
    verdict["inputs"] = {
        "panel_sha256": sheet_info["sheet_sha256"],
        "sheet_sha256": sheet_info["sheet_sha256"],
        "prompt_version": PROMPT_VERSION,
        "rubric_hash": rubric_hash,
        "model": resp.model,
        "provider": resp.provider,
        "label_order": [b["label"] for b in blind_items],
    }
    validate_verdict_consistency(verdict)

    winner_label = verdict.get("winner")
    winner_id = label_to_id.get(str(winner_label)) if winner_label and verdict.get("verdict") == "pass" else None

    if swap_test and verdict.get("verdict") == "pass":
        rev_items = [
            {"label": b["label"], "render_path": b["render_path"]}
            for b in reversed(blind_items)
        ]
        rev_sheet = generate_blind_rank_sheet(
            rev_items,
            reference_paths,
            char=char,
            script=script,
            out_path=out_dir / f"blind_rank_{re.sub(r'[^A-Za-z0-9_.-]+', '_', str(char)).strip('._') or hashlib.sha256(str(char).encode('utf-8')).hexdigest()[:8]}_s{seed}_swapped.png",
        )
        rev_resp = provider.complete_json(
            role="blind_rank",
            prompt=prompt,
            prompt_version=PROMPT_VERSION,
            image_paths=[Path(rev_sheet["sheet_path"])],
            extra_context={
                "char": char,
                "master_id": master_id,
                "seed": seed,
                "swap_pass": 2,
                "rubric_hash": rubric_hash,
            },
        )
        rev_verdict = dict(rev_resp.parsed_json)
        rev_winner_label = rev_verdict.get("winner")
        rev_checklist = rev_verdict.get("checklist") or {}
        rev_hard_veto = sorted(
            set(rev_verdict.get("hard_veto") or [])
            | {c for c in HARD_VETO_CODES if isinstance(rev_checklist, dict) and rev_checklist.get(c) is True}
        )
        rev_needs_human = rev_verdict.get("needs_human") is True
        consistent = (
            not rev_hard_veto
            and not rev_needs_human
            and str(rev_verdict.get("verdict")) == "pass"
            and str(rev_winner_label) == str(winner_label)
        )
        verdict.setdefault("inputs", {})["swap_test"] = {
            "enabled": True,
            "consistent": bool(consistent),
            "first_winner_label": str(winner_label) if winner_label is not None else None,
            "swap_winner_label": str(rev_winner_label) if rev_winner_label is not None else None,
            "swap_panel_sha256": rev_sheet["sheet_sha256"],
            "swap_model": rev_resp.model,
            "swap_cache_hit": rev_resp.cache_hit,
        }
        if not consistent:
            # Position-order disagreement is treated as a tie / review trigger.
            verdict["swap_consistent"] = False
            winner_id = None
        else:
            verdict["swap_consistent"] = True
    return verdict, winner_id, label_to_id
