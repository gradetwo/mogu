"""r26: relaxed Simplified/Traditional guard, cursive trad guard, seal spike calibration."""

from __future__ import annotations

from mogu.font.builder import _guard_traditional_like, has_vertical_spike_tangle


def _guard(ch: str, ds: float, dt: float) -> bool:
    return _guard_traditional_like(
        ch,
        [{"centerline_em": [[100, 100], [900, 500]]}],
        simp_trad_deltas={},
        detect_traditional_in_simplified=lambda *_a, **_k: False,
        canonical_traditional_variants=lambda _c: ("敬",),
        canonical_simplified_traditional_distances=lambda *_a, **_k: (ds, dt),
    )


def test_relaxed_trad_guard_catches_near_and_complex_traditional_forms() -> None:
    # 军/国-like: Traditional scaffold slightly farther than Simplified, shared box
    # dilutes the ratio (old <=0.72 rule missed these).
    assert _guard("军", 2.09, 2.21) is True
    assert _guard("国", 1.01, 1.20) is True
    # Complex form (复/復) beyond the old 2.8 absolute cap but clearly Traditional.
    assert _guard("复", 5.11, 3.24) is True
    # Genuinely Simplified shape remains accepted.
    assert _guard("国", 1.2, 2.0) is False
    # Old extreme rule still works.
    assert _guard("爱", 2.0, 1.0) is True


def test_seal_vertical_spike_detector_is_calibrated_against_legit_dense_verticals() -> None:
    # Dense-but-clean seal vertical columns (俨/储/匾-like) hit the generic Kai
    # detector but must not be flagged for seal.
    import numpy as np

    mask = np.zeros((64, 64), dtype=np.uint8)
    for x in (14, 21, 28, 35, 42, 49, 56):
        mask[8:56, x] = 1  # 6 smooth vertical seal columns (~6 row transitions)
    mask[12:15, 14:56] = 1
    mask[48:51, 14:56] = 1
    assert has_vertical_spike_tangle(mask) is True
    assert has_vertical_spike_tangle(mask, script="seal") is False

    # Extreme full-height needle comb (11 simultaneous transitions/row) is rejected.
    extreme = np.zeros((64, 64), dtype=np.uint8)
    for x in range(10, 54, 3):
        extreme[8:56, x] = 1
    extreme[24:36, 18:42] = 1
    assert has_vertical_spike_tangle(extreme, script="seal") is True
