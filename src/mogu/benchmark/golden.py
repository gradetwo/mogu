"""Golden set management and regression benchmarking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mogu.vision.calibration import compute_calibration_metrics


def load_golden_set(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def run_golden_benchmark(
    golden_path: Path,
    *,
    min_agreement: float = 0.85,
) -> dict[str, Any]:
    """Evaluate a golden calibration JSONL file and emit agreement & drift summary."""
    rows = load_golden_set(golden_path)
    metrics = compute_calibration_metrics(rows, min_agreement=min_agreement)
    return {
        "suite": "golden",
        "golden_path": str(golden_path),
        **metrics,
    }
