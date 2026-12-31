"""Shared worker-count resolution for CPU-heavy mogu stages.

All parallel stages accept ``--workers`` (or ``workers=``).  ``None`` or ``0``
means auto: use ``$MOGU_WORKERS`` when set, otherwise every available CPU up
to a generous cap.  The default is intentionally high for the dedicated
multi-core / large-memory build server; callers can still pin a small number
when running on a laptop or when nesting pools.
"""

from __future__ import annotations

import os


MAX_AUTO_WORKERS = 64


def resolve_workers(
    requested: int | str | None = None,
    *,
    item_count: int | None = None,
    max_cap: int = MAX_AUTO_WORKERS,
) -> int:
    """Resolve an explicit/auto worker count against CPU count and task count."""
    raw: int | str | None = requested
    if raw is None or raw == "":
        raw = os.environ.get("MOGU_WORKERS")
    n: int | None = None
    if raw is not None and raw != "":
        try:
            n = int(raw)
        except (TypeError, ValueError):
            n = None
    if n is None or n <= 0:
        n = min(max(1, os.cpu_count() or 1), max(1, int(max_cap)))
    else:
        n = max(1, min(int(n), max(1, int(max_cap))))
    if item_count is not None:
        n = min(n, max(1, int(item_count)))
    return max(1, n)
