"""Regression tests for v14c audit guards: alt global collisions, near-duplicates, basic skeletons."""
from __future__ import annotations

import json
from copy import deepcopy

from fontTools.ttLib import TTFont

from mogu.config import MoguConfig
from mogu.font.builder import build_ttf_font
from mogu.font.coverage import detect_near_duplicate_glyphs
from mogu.stats.category import _explicit_skeleton_strokes

from .conftest import make_sample_ir


def test_basic_radical_explicit_skeletons_have_valid_topology() -> None:
    expected = {
        "十": 2,
        "凵": 2,
        "丸": 3,
        "忄": 3,
        "钅": 5,
        "厶": 2,
        "冖": 2,
        "口": 3,
        "彳": 3,
        "平": 5,
    }
    for ch, n in expected.items():
        strokes = _explicit_skeleton_strokes(ch)
        assert len(strokes) == n, ch
        for st in strokes:
            assert len(st["centerline_mean_em"]) >= 2, ch
            assert 9.0 <= float(st["width_mean_em"]) <= 34.0, ch
            assert bool(st.get("fallback")) is True, ch


def test_alt_glyph_cannot_collide_with_another_char_primary_outline(tmp_cfg: MoguConfig) -> None:
    # width_scale=3.0 lands inside the ink-normalization tolerance band so the
    # primary keeps its un-normalized outline; homogenize=False makes primary and
    # alt compilation deterministic and directly comparable.
    primary_a = make_sample_ir(char="永", glyph_id="m/永/0", width_scale=1.2)
    primary_b = make_sample_ir(char="和", glyph_id="m/和/1", width_scale=0.80)
    # Alt of B reuses A's exact source IR -> compiled outline equals A's primary outline.
    alt_b = deepcopy(primary_a)

    res = build_ttf_font(
        tmp_cfg,
        master_id="m",
        glyph_irs=[primary_a, primary_b],
        alt_glyph_irs={"和": alt_b},
        homogenize=False,
        weight="Regular",
    )
    tt = TTFont(str(res.ttf_path))
    order = set(tt.getGlyphOrder())
    tt.close()
    assert "uni6C38" in order and "uni548C" in order
    assert "uni548C.alt1" not in order
    manifest = json.loads(res.manifest_path.read_text(encoding="utf-8"))
    assert any("alt_global_outline_collision:和" in w for w in manifest.get("warnings") or [])


def test_detect_near_duplicate_glyphs_flags_nudged_duplicate_codepoints(tmp_cfg: MoguConfig) -> None:
    # Two distinct codepoints with the same source IR: builder's exact-duplicate guard
    # picks a 2-UPM nudge, leaving visually identical glyphs that byte-level checks miss.
    ir_a = make_sample_ir(char="永", glyph_id="m/永/0")
    ir_b = make_sample_ir(char="和", glyph_id="m/和/1")
    res = build_ttf_font(tmp_cfg, master_id="m", glyph_irs=[ir_a, ir_b], weight="Regular")
    report = detect_near_duplicate_glyphs(res.ttf_path)
    assert report["checked_count"] >= 2
    pair_sets = [set(p["chars"]) for p in report["near_duplicate_pairs"]]
    assert {"永", "和"} in pair_sets
    assert any(set(g) == {"永", "和"} for g in report["exact_groups"]) or any(
        set(p["chars"]) == {"永", "和"} and p["iou"] >= 0.90 for p in report["near_duplicate_pairs"]
    )

def test_final_outline_cache_reused_on_rebuild(tmp_cfg: MoguConfig) -> None:
    irs = [
        make_sample_ir(char="永", glyph_id="m/永/0"),
        make_sample_ir(char="和", glyph_id="m/和/1"),
    ]
    r1 = build_ttf_font(tmp_cfg, master_id="m_cache", glyph_irs=irs, weight="Regular")
    m1 = json.loads(r1.manifest_path.read_text(encoding="utf-8"))
    r2 = build_ttf_font(tmp_cfg, master_id="m_cache", glyph_irs=irs, weight="Regular")
    m2 = json.loads(r2.manifest_path.read_text(encoding="utf-8"))
    assert int(m2.get("final_outline_cache_hits") or 0) >= len(irs)
    assert int(m1.get("final_outline_cache_hits") or 0) == 0


def test_category_incremental_chars_and_pass1_cache(tmp_cfg: MoguConfig, tmp_repo) -> None:
    from mogu.stats.category import build_category_skeleton
    from .conftest import save_ir_to_repo

    chassis_path = tmp_cfg.paths.layer0_dir / "chassis_10k.jsonl"
    chassis_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ch in ("永", "明", "和"):
        rows.append({
            "char": ch, "ids": ch, "ids_operator": "single",
            "components": [{"slot": "single", "radical": ch}],
            "stroke_count": 3, "stroke_order_priors": ["heng", "shu", "na"],
        })
    chassis_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    for i, ch in enumerate(("永", "明")):
        save_ir_to_repo(tmp_cfg, tmp_repo, make_sample_ir(char=ch, glyph_id=f"m1/w1/{ch}/{i}", script="kai"), accepted=True)

    full = build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=True, version="2.0.0")
    assert full["total_chars"] == 3
    out_dir = tmp_cfg.paths.layer1_dir / "kai"
    assert (out_dir / "pass1_state.pkl.gz").exists()
    skel_before = {
        json.loads(ln)["char"]: ln
        for ln in (out_dir / "skeleton.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    }
    stroke_before = (out_dir / "stroke_stats.json").read_bytes()

    part = build_category_skeleton(
        tmp_cfg, tmp_repo, script="kai", full_charset=True, version="2.0.0",
        skip_fresh=False, chars=["永"],
    )
    assert part.get("pass1_cache_hit") is True
    assert part.get("partial_rebuild_count") == 1
    assert part.get("partial_rebuilt_ok") == 1
    assert part["total_chars"] == 3
    skel_after = {
        json.loads(ln)["char"]: ln
        for ln in (out_dir / "skeleton.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()
    }
    assert set(skel_after) == set(skel_before)
    # Unaffected chars keep byte-identical records; global stats file untouched in partial mode.
    assert skel_after["明"] == skel_before["明"]
    assert skel_after["和"] == skel_before["和"]
    assert (out_dir / "stroke_stats.json").read_bytes() == stroke_before
    assert (out_dir / "skeleton.npz").exists()


def test_cross_char_duplicate_sources_guard_flags_and_filters(tmp_cfg: MoguConfig, tmp_repo) -> None:
    from mogu.stats.category import build_category_skeleton
    from mogu.stats.cross_char_guard import compute_cross_char_duplicate_sources
    from .conftest import save_ir_to_repo

    # Shape B (thicker strokes) is shared between two different characters, while
    # 永 also has an independent genuine shape A -> B must be dropped from 永.
    ir_a = make_sample_ir(char="永", glyph_id="m1/w1/永/a", script="kai", width_scale=0.7)
    ir_b_yong = make_sample_ir(char="永", glyph_id="m1/w1/永/b", script="kai", width_scale=2.2)
    ir_b_he = make_sample_ir(char="和", glyph_id="m1/w1/和/b", script="kai", width_scale=2.2)
    for ir in (ir_a, ir_b_yong, ir_b_he):
        save_ir_to_repo(tmp_cfg, tmp_repo, ir, accepted=True)

    chassis_path = tmp_cfg.paths.layer0_dir / "chassis_10k.jsonl"
    chassis_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ch in ("永", "和"):
        rows.append({
            "char": ch, "ids": ch, "ids_operator": "single",
            "components": [{"slot": "single", "radical": ch}],
            "stroke_count": 3, "stroke_order_priors": ["heng", "shu", "na"],
        })
    chassis_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    meta = build_category_skeleton(tmp_cfg, tmp_repo, script="kai", full_charset=True, version="2.0.0")
    assert meta.get("cross_char_duplicate_pairs_count", 0) >= 1
    assert meta.get("cross_char_duplicate_ambiguous_count", 0) >= 2
    assert meta.get("cross_char_duplicate_excluded_source_count", 0) >= 1
    guard_doc = json.loads(
        (tmp_cfg.paths.layer1_dir / "kai" / "cross_char_duplicate_sources.json").read_text(encoding="utf-8")
    )
    assert any(set(p["chars"]) == {"永", "和"} for p in guard_doc.get("pairs") or [])


def test_fallback_scaffold_placeholders_are_distinct_and_use_script_weight() -> None:
    from mogu.stats.category import _fallback_component_strokes

    stats = {"heng": {"width_mean_em": {"median": 75.0}}, "shu": {"width_mean_em": {"median": 75.0}},
             "pie": {"width_mean_em": {"median": 75.0}}, "na": {"width_mean_em": {"median": 75.0}}}
    box = [500.0, 180.0, 760.0, 840.0]
    priors = ["pie", "shu", "heng"]
    a = _fallback_component_strokes("{59}", 1, box, priors, stats, 75.0)
    b = _fallback_component_strokes("{16}", 1, box, priors, stats, 75.0)
    assert 1 <= len(a) <= 4 and 1 <= len(b) <= 4
    assert [s["kind"] for s in a] != [s["kind"] for s in b]
    for st in a + b:
        # Not the old ~31em wireframe: scaffold must stay within the script's width family.
        assert 45.0 <= float(st["width_mean_em"]) <= 60.0


def test_ambiguous_only_source_is_dropped_so_assembly_can_run() -> None:
    from mogu.stats.category import _filter_ambiguous_source_locators

    single = [("gid_a", "/tmp/a.json", 1.0)]
    kept, removed = _filter_ambiguous_source_locators(single, {"gid_a"})
    assert kept == [] and removed == ["gid_a"]
    mixed = [("gid_a", "/tmp/a.json", 1.0), ("gid_b", "/tmp/b.json", 1.0)]
    kept2, removed2 = _filter_ambiguous_source_locators(mixed, {"gid_a"})
    assert [k[0] for k in kept2] == ["gid_b"] and removed2 == ["gid_a"]
    kept3, removed3 = _filter_ambiguous_source_locators(mixed, set())
    assert kept3 == mixed and removed3 == []
