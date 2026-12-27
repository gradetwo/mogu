"""Explicit job state machines for plate fitting, unseen style-fit, and font builds."""

from __future__ import annotations

import uuid
from typing import Any

from mogu.store.repository import Repository

PLATE_STATES = (
    "pending",
    "curator_pending",
    "fit_queued",
    "fitting",
    "fit_done",
    "critic_reviewing",
    "revise",
    "refining",
    "accepted",
    "rejected",
    "human_queue",
)

UNSEEN_STATES = (
    "pending",
    "composed",
    "style_fit_queued",
    "candidates_ready",
    "blind_ranking",
    "retry_with_constraints",
    "accepted",
    "human_queue",
)

FONT_STATES = (
    "collecting",
    "outline_building",
    "compiled",
    "font_qa_reviewing",
    "published",
    "failed",
)

VALID_TRANSITIONS: dict[str, dict[str, set[str]]] = {
    "plate": {
        "pending": {"curator_pending", "human_queue"},
        "curator_pending": {"fit_queued", "rejected", "human_queue"},
        "fit_queued": {"fitting", "human_queue"},
        "fitting": {"fit_done", "human_queue"},
        "fit_done": {"critic_reviewing", "human_queue"},
        "critic_reviewing": {"accepted", "revise", "rejected", "human_queue"},
        "revise": {"refining", "human_queue"},
        "refining": {"critic_reviewing", "human_queue"},
        "accepted": set(),
        "rejected": set(),
        "human_queue": {"accepted", "rejected"},
    },
    "unseen": {
        "pending": {"composed", "human_queue"},
        "composed": {"style_fit_queued", "human_queue"},
        "style_fit_queued": {"candidates_ready", "human_queue"},
        "candidates_ready": {"blind_ranking", "human_queue"},
        "blind_ranking": {"accepted", "retry_with_constraints", "human_queue"},
        "retry_with_constraints": {"style_fit_queued", "human_queue"},
        "accepted": set(),
        "human_queue": {"accepted"},
    },
    "font": {
        "collecting": {"outline_building", "failed"},
        "outline_building": {"compiled", "failed"},
        "compiled": {"font_qa_reviewing", "failed"},
        "font_qa_reviewing": {"published", "failed"},
        "published": set(),
        "failed": set(),
    },
}


class JobStateMachine:
    """Append-only event-logged state machine backed by Repository."""

    def __init__(self, repo: Repository, *, kind: str, run_id: str | None = None, config_hash: str = "") -> None:
        if kind not in VALID_TRANSITIONS:
            raise ValueError(f"Unknown job kind: {kind!r}")
        self.repo = repo
        self.kind = kind
        self.run_id = run_id or f"{kind}_{uuid.uuid4().hex[:12]}"
        self.state = "collecting" if kind == "font" else "pending"
        self.repo.insert_run(self.run_id, kind=kind, status=self.state, config_hash=config_hash)
        self.repo.record_event(self.run_id, entity_id=self.run_id, state=self.state, detail={"kind": kind})

    def transition(self, next_state: str, *, payload: dict[str, Any] | None = None) -> str:
        allowed = VALID_TRANSITIONS[self.kind].get(self.state, set())
        if next_state not in allowed:
            raise ValueError(
                f"Invalid transition for {self.kind} run {self.run_id}: {self.state!r} -> {next_state!r}"
            )
        prev = self.state
        self.state = next_state
        if next_state in {"accepted", "rejected", "published", "failed"}:
            self.repo.finish_run(self.run_id, status=next_state)
        else:
            self.repo.update_run_status(self.run_id, status=next_state)
        self.repo.record_event(
            self.run_id,
            entity_id=self.run_id,
            state=next_state,
            detail={"prev": prev, **(payload or {})},
        )
        return self.state
