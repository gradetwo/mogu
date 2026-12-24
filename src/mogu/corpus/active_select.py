"""Active Few-Shot Golden Exemplar Selector (Greedy Submodular Set Cover).

Selects a high-information-density 64-char or 108-char mother glyph set from the L0 chassis
maximizing coverage of radical@slot pairs, stroke-kind x structural-role pairs, and structure ops.
"""

from __future__ import annotations

from collections import Counter
from typing import Any


def _char_feature_sets(row: dict[str, Any]) -> tuple[set[str], set[str], set[str]]:
    """Extract (radical@slot keys, stroke_kind:role keys, structure_op keys) for one L0 row."""
    rad_slots: set[str] = set()
    op = str(row.get("structure_op") or row.get("ids_operator") or "single")
    for idx, comp in enumerate(row.get("components") or []):
        if isinstance(comp, dict):
            rad = str(comp.get("radical") or comp.get("char") or "")
            slot = str(comp.get("slot") or idx)
            if rad:
                rad_slots.add(f"{rad}@{slot}")
        elif isinstance(comp, str) and comp:
            rad_slots.add(f"{comp}@{idx}")

    stroke_roles: set[str] = set()
    # L0 chassis rows carry stroke kinds in ``stroke_order_priors`` (not
    # ``stroke_kinds``/``strokes``), so reading only the legacy names silently
    # produced an empty stroke_role feature set and coverage=0 for the full corpus.
    kinds = row.get("stroke_kinds") or row.get("strokes") or row.get("stroke_order_priors") or []
    roles = row.get("stroke_roles") or row.get("roles") or []
    n_items = max(len(kinds), len(roles))
    for i in range(n_items):
        item = kinds[i] if i < len(kinds) else None
        role_raw = roles[i] if i < len(roles) else "secondary"
        if isinstance(item, dict):
            k = str(item.get("kind") or item.get("stroke_class") or "unknown")
            r = str(item.get("role") or item.get("structural_role") or role_raw or "secondary")
        else:
            k = str(item) if item not in (None, "") else "unknown"
            r = str(role_raw) if role_raw not in (None, "") else "secondary"
        stroke_roles.add(f"{k}:{r}")

    ops = {op}
    return rad_slots, stroke_roles, ops


def select_golden_exemplars(
    chassis_rows: list[dict[str, Any]],
    *,
    k: int = 64,
    candidate_chars: set[str] | None = None,
    w_radical: float = 1.0,
    w_stroke_role: float = 1.5,
    w_structure: float = 1.2,
) -> dict[str, Any]:
    """Run greedy submodular maximum coverage to pick the top-k informative mother characters.

    Objective:
        U(S) = sum_{r in Rad@Slot} w_r * min(1, n_r(S) / 2)
             + sum_{sr in Stroke x Role} w_sr * I[sr in S]
             + sum_{op in StructureOps} w_op * I[op in S]
    """
    pool: list[tuple[str, set[str], set[str], set[str]]] = []
    rad_freq: Counter[str] = Counter()
    all_sr: set[str] = set()
    all_ops: set[str] = set()

    for row in chassis_rows:
        ch = str(row.get("char") or "")
        if not ch:
            continue
        if candidate_chars is not None and ch not in candidate_chars:
            continue
        rs, sr, ops = _char_feature_sets(row)
        if not (rs or sr):
            continue
        pool.append((ch, rs, sr, ops))
        rad_freq.update(rs)
        all_sr.update(sr)
        all_ops.update(ops)

    if not pool or k <= 0:
        return {
            "selected": [],
            "k": k,
            "coverage": {
                "radicals": 0, "stroke_roles": 0, "structures": 0,
                "radicals_covered": 0, "radicals_double_covered": 0,
                "stroke_roles_covered": 0, "structures_covered": 0,
                "radicals_total": 0, "stroke_roles_total": 0, "structures_total": 0,
            },
        }

    # Weight each radical@slot by log(1 + corpus_frequency) so high-yield radicals win first
    import math
    rad_weights = {r: w_radical * math.log1p(cnt) for r, cnt in rad_freq.items()}

    rad_counts: Counter[str] = Counter()
    covered_sr: set[str] = set()
    covered_ops: set[str] = set()
    chosen_idx: set[int] = set()
    selected: list[dict[str, Any]] = []

    target_k = min(k, len(pool))
    for step in range(target_k):
        best_i = -1
        best_gain = -1.0
        for i, (ch, rs, sr, ops) in enumerate(pool):
            if i in chosen_idx:
                continue
            gain = 0.0
            for r in rs:
                if rad_counts[r] < 2:
                    gain += 0.5 * rad_weights.get(r, w_radical)
            for s in sr:
                if s not in covered_sr:
                    gain += w_stroke_role
            for op in ops:
                if op not in covered_ops:
                    gain += w_structure
            if gain > best_gain:
                best_gain = gain
                best_i = i
        if best_i < 0 or best_gain <= 0.0:
            break
        chosen_idx.add(best_i)
        ch, rs, sr, ops = pool[best_i]
        new_sr = len(sr - covered_sr)
        for r in rs:
            rad_counts[r] += 1
        covered_sr.update(sr)
        covered_ops.update(ops)
        selected.append({
            "rank": step + 1,
            "char": ch,
            "marginal_gain": round(best_gain, 4),
            "new_radicals": len(rs),
            "new_stroke_roles": new_sr,
            "structure_op": next(iter(ops), "single"),
        })

    return {
        "k": target_k,
        "selected": selected,
        "chars": [s["char"] for s in selected],
        "coverage": {
            "radicals_covered": len(rad_counts),
            "radicals_double_covered": sum(1 for v in rad_counts.values() if v >= 2),
            "stroke_roles_covered": len(covered_sr),
            "structures_covered": len(covered_ops),
            "radicals_total": len(rad_freq),
            "stroke_roles_total": len(all_sr),
            "structures_total": len(all_ops),
        },
    }
