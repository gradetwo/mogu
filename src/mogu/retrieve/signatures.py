"""Stroke kind sequence signatures and normalized Levenshtein similarity."""

from __future__ import annotations

from typing import Sequence


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def stroke_signature_similarity(a: Sequence[str], b: Sequence[str]) -> float:
    denom = max(len(a), len(b), 1)
    return round(1.0 - edit_distance(a, b) / denom, 4)
