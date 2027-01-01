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


def test_tightened_trad_guard_rejects_overrelaxed_distance_rule() -> None:
    # f8fc0b6 relaxed this rule so broadly that near-tie shapes (Traditional
    # scaffold only ~0.1-0.2 cells closer) were downgraded en masse (v27 style
    # collapse).  Near-ties now stay accepted; a clear Traditional advantage
    # (including 复/復 where shared strokes dilute the absolute distance) is
    # rejected so it falls through to a clean Simplified fallback.
    assert _guard("军", 2.09, 2.21) is False
    assert _guard("国", 1.01, 1.20) is False
    # Near-tie where the Traditional median is 0.02 cells closer (running 國/愛):
    # must still fall back to the clean Simplified scaffold.
    assert _guard("国", 1.46, 1.44) is True
    assert _guard("复", 5.11, 3.24) is True
    assert _guard("国", 1.2, 2.0) is False
    assert _guard("爱", 2.0, 1.0) is True


def test_trad_guard_stroke_count_branch_does_not_misclassify_healthy_simplified() -> None:
    # Over-segmented but genuinely Simplified calligraphy (v28 false kills).
    def guard(ch: str, n: int, pair: tuple[int, int], detect: bool = False) -> bool:
        return _guard_traditional_like(
            ch,
            [{"centerline_em": [[100, 100], [900, 500]]} for _ in range(n)],
            simp_trad_deltas={ch: pair},
            detect_traditional_in_simplified=lambda *_a, **_k: detect,
            canonical_traditional_variants=lambda _c: (),
            canonical_simplified_traditional_distances=lambda *_a, **_k: (None, None),
        )

    assert guard("志", 10, (7, 14)) is False
    assert guard("险", 12, (9, 15)) is False
    assert guard("见", 6, (4, 7)) is False
    # Only when the stroke-count predicate itself confirms Traditional topology.
    assert guard("诗", 11, (8, 13), detect=True) is True

    # Extra-stroke Traditional shape whose shared strokes dilute Chamfer (running
    # 华 n=9 vs simp 6, ds 2.09 vs dt 2.21): reject when +3 strokes and dt <= ds+0.35.
    assert _guard_traditional_like(
        "华",
        [{"centerline_em": [[100, 100], [900, 500]]} for _ in range(9)],
        simp_trad_deltas={"华": (6, 11)},
        detect_traditional_in_simplified=lambda *_a, **_k: False,
        canonical_traditional_variants=lambda _c: ("華",),
        canonical_simplified_traditional_distances=lambda *_a, **_k: (2.09, 2.21),
    ) is True
    assert _guard_traditional_like(
        "险",
        [{"centerline_em": [[100, 100], [900, 500]]} for _ in range(12)],
        simp_trad_deltas={"险": (9, 15)},
        detect_traditional_in_simplified=lambda *_a, **_k: False,
        canonical_traditional_variants=lambda _c: ("險",),
        canonical_simplified_traditional_distances=lambda *_a, **_k: (1.0, 1.8),
    ) is False


def test_l1_cursive_fragmented_skeleton_is_downgraded() -> None:
    from mogu.font.builder import evaluate_font_candidate_guard

    strokes = [
        {"centerline_em": [[30 + i * 12, 20], [35 + i * 12, 45]]}
        for i in range(4)
    ]
    ir = {
        "char": "犭",
        "strokes": strokes,
        "provenance": {"generated_from": "mogu_l1_category_skeleton"},
    }
    resources = {
        "canonical_bbox": lambda _c: (0.0, 0.0, 900.0, 900.0),
        "canonical_chamfer_distance": lambda *_a, **_k: 0.0,
        "canonical_ink_proxy": lambda _c: 100000.0,
        "canonical_simplified_traditional_distances": lambda *_a, **_k: (None, None),
        "canonical_skeleton_strokes": lambda *_a, **_k: [],
        "canonical_stroke_counts": lambda: {},
        "canonical_traditional_variants": lambda _c: (),
        "simplified_traditional_stroke_deltas": lambda: {},
        "script_topology_reference_count": lambda *_a: 0,
        "topology_reference_chamfer": lambda *_a, **_k: 0.0,
    }
    reason = evaluate_font_candidate_guard(
        ir,
        char="犭",
        script="cursive",
        resources=resources,
        detect_traditional_in_simplified=lambda *_a, **_k: False,
    )
    assert reason == "canonical_incomplete_downgraded"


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
