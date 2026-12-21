"""Human review queue (review_queue.jsonl) and human verdict writeback."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from mogu.store.repository import Repository


class HumanReviewQueue:
    def __init__(self, queue_path: Path) -> None:
        self.queue_path = queue_path
        self.queue_path.parent.mkdir(parents=True, exist_ok=True)

    def _read_all(self) -> list[dict[str, Any]]:
        if not self.queue_path.exists():
            return []
        items: list[dict[str, Any]] = []
        with self.queue_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        return items

    def _write_all(self, items: list[dict[str, Any]]) -> None:
        with self.queue_path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def enqueue(
        self,
        *,
        glyph_id: str,
        reason: str,
        evidence_paths: list[str],
        agent_verdict_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        item = {
            "item_id": f"rev_{uuid.uuid4().hex[:10]}",
            "glyph_id": glyph_id,
            "reason": reason,
            "evidence_paths": evidence_paths,
            "agent_verdict_id": agent_verdict_id,
            "metadata": metadata or {},
            "status": "pending",
            "human_verdict": None,
            "human_note": "",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "resolved_at": None,
        }
        with self.queue_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
        return item

    def list_items(self, *, status: str | None = "pending") -> list[dict[str, Any]]:
        items = self._read_all()
        if status is None:
            return items
        return [i for i in items if i.get("status") == status]

    def retry(self, item_id: str, *, note: str = "") -> dict[str, Any]:
        """Re-open a resolved queue item for another review/processing pass."""
        items = self._read_all()
        target: dict[str, Any] | None = None
        for item in items:
            if item.get("item_id") == item_id:
                item["status"] = "pending"
                item["human_verdict"] = None
                item["resolved_at"] = None
                item["retry_count"] = int(item.get("retry_count") or 0) + 1
                if note:
                    item["human_note"] = note
                target = item
                break
        if target is None:
            raise KeyError(f"Review queue item not found: {item_id}")
        self._write_all(items)
        return target

    def apply_human_verdict(
        self,
        item_id: str,
        *,
        verdict: str,
        note: str = "",
        repo: Repository | None = None,
    ) -> dict[str, Any]:
        if verdict not in ("pass", "reject", "revise"):
            raise ValueError(f"Invalid human verdict: {verdict!r}")
        items = self._read_all()
        target: dict[str, Any] | None = None
        for item in items:
            if item.get("item_id") == item_id:
                item["status"] = "resolved"
                item["human_verdict"] = verdict
                item["human_note"] = note
                item["resolved_at"] = datetime.now(timezone.utc).isoformat()
                target = item
                break
        if target is None:
            raise KeyError(f"Review queue item not found: {item_id}")
        self._write_all(items)

        if repo is not None:
            verdict_doc = {
                "schema_version": "agent-verdict/1.0",
                "verdict_id": f"vh_{uuid.uuid4().hex[:12]}",
                "role": "human",
                "task": {"glyph_id": target["glyph_id"], "round": 1, "review_item_id": item_id},
                "inputs": {"panel_sha256": "human_review", "evidence_paths": target.get("evidence_paths", []), "model": "human", "prompt_version": "human_1.0"},
                "checklist": {},
                "hard_veto": [] if verdict == "pass" else ["human_rejected"],
                "verdict": verdict,
                "scores": {"overall": 100.0 if verdict == "pass" else 0.0},
                "defects": [],
                "needs_human": False,
                "confidence": 1.0,
                "rationale": note or f"Human review decision: {verdict}",
            }
            repo.set_verdict(verdict_doc)
            if verdict == "pass":
                repo.mark_accepted(target["glyph_id"], True, agent_review=verdict_doc)
            elif verdict == "reject":
                repo.mark_accepted(target["glyph_id"], False, agent_review=verdict_doc)

        return target
