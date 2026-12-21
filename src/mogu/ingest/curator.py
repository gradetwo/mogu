"""Consume and filter Vision Curator crop_manifest.json outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mogu.ir.validate import validate_crop_manifest


def consume_crop_manifest(manifest_path: str | Path, *, allow_c_grade: bool = False) -> dict[str, Any]:
    """Validate a Curator crop manifest and partition usable vs C-grade isolated crops."""
    data = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validate_crop_manifest(data)
    if not data["plate_usable"]:
        return {
            "plate_id": data["plate_id"],
            "plate_usable": False,
            "usable_chars": [],
            "isolated_c_chars": list(data["chars"]),
            "warnings": list(data.get("warnings", [])),
        }

    usable: list[dict[str, Any]] = []
    isolated: list[dict[str, Any]] = []
    for item in data["chars"]:
        if item["quality"] == "C" and not allow_c_grade:
            isolated.append(item)
        else:
            usable.append(item)
    return {
        "plate_id": data["plate_id"],
        "plate_usable": True,
        "usable_chars": usable,
        "isolated_c_chars": isolated,
        "damage_weight_map": data.get("damage_weight_map"),
        "warnings": list(data.get("warnings", [])),
    }
