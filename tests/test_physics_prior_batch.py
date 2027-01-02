"""Tests for batch physics-prior orchestration, freshness skip and build-style hook."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from mogu.cli import build_parser, main as cli_main
from mogu.config import load_config
from mogu.stats import physics_style
from mogu.stats.physics_style import (
    build_physics_prior_all_masters,
    build_physics_prior_for_style_pack,
    discover_physics_prior_masters,
    physics_prior_input_fingerprint,
)


def _make_cfg(tmp_path: Path):
    root = tmp_path / "os_v2"
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{root.as_posix()}"\n', encoding="utf-8")
    return load_config(cfg_path)


def _write_master(tmp_path: Path, master_id: str, *, exemplar_ids: list[str] | None = None) -> Path:
    cfg = _make_cfg(tmp_path)
    mdir = cfg.paths.layer2_dir / master_id
    mdir.mkdir(parents=True, exist_ok=True)
    ids = exemplar_ids or ["g1", "g2"]
    (mdir / "exemplars.jsonl").write_text(
        "\n".join(json.dumps({"glyph_id": gid, "char": "永", "confidence": 0.9}) for gid in ids) + "\n",
        encoding="utf-8",
    )
    (mdir / "style_pack.json").write_text(json.dumps({"master_id": master_id}), encoding="utf-8")
    return mdir


def test_aggregate_topology_ok_ratio_uses_mean() -> None:
    from mogu.stats.physics_style import aggregate_physics_observations

    obs = [{"quality": {"soft_iou": 0.8, "topology_ok_ratio": r}} for r in (1.0, 1.0, 1.0, 0.0, 0.0, 0.0)]
    prior = aggregate_physics_observations(obs, master_id="m_topo", script="kai")
    topo = prior["quality"]["topology_ok_ratio"]
    assert topo["mean"] == 0.5
    assert topo["median"] == 0.5
    assert topo["n"] == 6


def test_parser_exposes_batch_and_build_style_hook() -> None:
    parser = build_parser()
    batch = parser.parse_args(
        ["stats", "build-physics-prior", "--all-masters", "--workers", "3", "--write-style-pack"]
    )
    assert batch.all_corpus is True
    assert batch.master is None
    assert batch.workers == 3
    assert batch.write_style_pack is True

    style = parser.parse_args(
        ["stats", "build-style", "--all-corpus", "--with-physics-prior", "--physics-workers", "4"]
    )
    assert style.with_physics_prior is True
    assert style.physics_workers == 4

    style_single = parser.parse_args(["stats", "build-style", "--master", "m1", "--with-physics-prior"])
    assert style_single.master == "m1"
    assert style_single.with_physics_prior is True


def test_discover_masters_scans_layer2_style_packs(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    _write_master(tmp_path, "m_b")
    _write_master(tmp_path, "m_a")
    (cfg.paths.layer2_dir / "empty_master").mkdir(parents=True, exist_ok=True)
    assert discover_physics_prior_masters(cfg) == ["m_a", "m_b"]


def test_skip_fresh_avoids_db_and_returns_embedded_prior(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    mdir = _write_master(tmp_path, "m_fresh")
    ids = ["g1", "g2"]
    fp = physics_prior_input_fingerprint(ids, limit=2, work_size=128, passes=4)
    pack = {
        "master_id": "m_fresh",
        "physics_prior_ref": str(mdir / "physics_prior_runs" / "physics_prior.json"),
        "physics_prior": {
            "schema_version": "physics-prior/1.0",
            "sources": {"sample_count": 2, "input_fingerprint": fp},
            "material_hints": {"tip_ink": 0.7},
        },
    }
    (mdir / "style_pack.json").write_text(json.dumps(pack), encoding="utf-8")

    res = build_physics_prior_for_style_pack(
        cfg,
        master_id="m_fresh",
        db_path=tmp_path / "does_not_exist.sqlite",
        cache_dir=tmp_path / "no_cache",
        limit=2,
        write_style_pack=True,
        work_size=128,
        passes=4,
        skip_fresh=True,
    )
    assert res["status"] == "skipped_fresh"
    assert res["skipped_fresh"] is True
    assert res["sample_count"] == 2
    assert res["material_hints"] == {"tip_ink": 0.7}
    assert res["prior"]["schema_version"] == "physics-prior/1.0"

    # Different fit options change the fingerprint, so the stale prior must not be skipped.
    with pytest.raises((ValueError, sqlite3.OperationalError)):
        build_physics_prior_for_style_pack(
            cfg,
            master_id="m_fresh",
            db_path=tmp_path / "empty2.sqlite",
            cache_dir=tmp_path / "no_cache",
            limit=2,
            write_style_pack=True,
            work_size=64,
            passes=4,
            skip_fresh=True,
        )


def test_skip_fresh_reembeds_disk_prior_after_style_pack_rebuild(tmp_path: Path, monkeypatch) -> None:
    import mogu.ir.validate as validate_mod

    cfg = _make_cfg(tmp_path)
    mdir = _write_master(tmp_path, "m_rebuilt", exemplar_ids=["g1"])
    fp = physics_prior_input_fingerprint(["g1"], limit=1, work_size=128, passes=4)
    runs_dir = mdir / "physics_prior_runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    prior_path = runs_dir / "physics_prior.json"
    prior_path.write_text(
        json.dumps(
            {
                "schema_version": "physics-prior/1.0",
                "sources": {"sample_count": 1, "input_fingerprint": fp},
                "material_hints": {"water_load": 0.5},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(validate_mod, "validate_style_pack", lambda pack: None)

    res = build_physics_prior_for_style_pack(
        cfg,
        master_id="m_rebuilt",
        db_path=tmp_path / "does_not_exist.sqlite",
        cache_dir=tmp_path / "no_cache",
        limit=1,
        write_style_pack=True,
        work_size=128,
        passes=4,
        skip_fresh=True,
    )
    assert res["status"] == "skipped_fresh"
    assert res["skipped_fresh"] is True
    assert res["reembedded"] is True
    written = json.loads((mdir / "style_pack.json").read_text(encoding="utf-8"))
    assert written["physics_prior"]["sources"]["input_fingerprint"] == fp
    assert written["physics_prior_ref"] == "physics_prior_runs/physics_prior.json"


def test_batch_isolates_failures_and_omits_prior_payload(tmp_path: Path, monkeypatch) -> None:
    cfg = _make_cfg(tmp_path)

    def fake_build(cfg, *, master_id, **kwargs):
        if master_id == "m_ok":
            return {
                "master_id": master_id,
                "status": "built",
                "skipped_fresh": False,
                "sample_count": 2,
                "prior": {"very_large": "payload"},
            }
        if master_id == "m_fresh":
            return {
                "master_id": master_id,
                "status": "skipped_fresh",
                "skipped_fresh": True,
                "sample_count": 2,
                "prior": {"very_large": "payload"},
            }
        raise RuntimeError("all yanshi-fit plate runs failed")

    monkeypatch.setattr(physics_style, "build_physics_prior_for_style_pack", fake_build)
    res = build_physics_prior_all_masters(
        cfg,
        db_path=tmp_path / "db.sqlite",
        cache_dir=tmp_path / "cache",
        master_ids=["m_ok", "m_fresh", "m_bad"],
        write_style_pack=True,
        skip_fresh=True,
        workers=1,
    )
    assert res["requested"] == 3
    assert res["built"] == 1
    assert res["skipped_fresh"] == 1
    assert res["failed"] == 1
    assert res["errors"][0]["master_id"] == "m_bad"
    bad = [m for m in res["masters"] if m["master_id"] == "m_bad"][0]
    assert bad["status"] == "failed" and "yanshi-fit" in bad["error"]
    assert all("prior" not in m for m in res["masters"])
    assert all("ok" not in m for m in res["masters"])


def test_cli_all_masters_with_no_style_packs_is_empty_success(tmp_path: Path, capsys) -> None:
    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{(tmp_path / "os_v2").as_posix()}"\n', encoding="utf-8")
    rc = cli_main(
        [
            "--config",
            str(cfg_path),
            "stats",
            "build-physics-prior",
            "--all-corpus",
            "--write-style-pack",
            "--workers",
            "2",
        ]
    )
    out = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert out["status"] == "built_all_physics_prior"
    assert out["requested"] == 0
    assert out["failed"] == 0

    rc2 = cli_main(["--config", str(cfg_path), "stats", "build-physics-prior"])
    assert rc2 == 2


def test_build_style_all_corpus_hook_runs_physics_prior_phase(tmp_path: Path, monkeypatch, capsys) -> None:
    import mogu.cli as cli_mod

    cfg_path = tmp_path / "mogu.toml"
    cfg_path.write_text(f'[paths]\nroot = "{(tmp_path / "root").as_posix()}"\n', encoding="utf-8")

    class _FakeConn:
        def execute(self, sql, params=()):
            return self

        def fetchall(self):
            return [
                {"master_key": "m_a", "calligrapher": "A", "script_category": "kai", "glyph_count": 20},
                {"master_key": "m_b", "calligrapher": "B", "script_category": "running", "glyph_count": 10},
            ]

        def fetchone(self):
            return {"calligrapher": "A"}

    class _FakeRepo:
        conn = _FakeConn()

        def close(self):
            return None

    monkeypatch.setattr(cli_mod, "_open_repo", lambda cfg: _FakeRepo())
    monkeypatch.setattr(
        cli_mod,
        "build_master_style_pack",
        lambda *a, **kw: {
            "created_from": {"glyph_count": 10},
            "outliers": [],
            "sample_size_tier": "small",
            "low_sample": False,
            "effective_sample_size": 5,
        },
    )
    captured = {}

    def fake_phase(cfg, master_ids, *, default_workers=1, limit=6, cache_dir=None, skip_fresh=True):
        captured.update(
            {
                "master_ids": list(master_ids),
                "default_workers": default_workers,
                "limit": limit,
                "skip_fresh": skip_fresh,
            }
        )
        return {"status": "built_all_physics_prior", "requested": len(master_ids), "built": len(master_ids), "failed": 0}

    monkeypatch.setattr(cli_mod, "_run_physics_prior_phase", fake_phase)
    out = tmp_path / "summary.json"
    rc = cli_main(
        [
            "--config",
            str(cfg_path),
            "stats",
            "build-style",
            "--all-corpus",
            "--workers",
            "1",
            "--with-physics-prior",
            "--physics-workers",
            "2",
            "--physics-exemplars",
            "3",
            "--out",
            str(out),
        ]
    )
    printed = json.loads(capsys.readouterr().out)
    assert rc == 0
    assert captured["master_ids"] == ["m_a", "m_b"]
    assert captured["default_workers"] == 2
    assert captured["limit"] == 3
    assert printed["physics_prior"]["built"] == 2
    assert json.loads(out.read_text(encoding="utf-8"))["physics_prior"]["requested"] == 2

    def failing_phase(cfg, master_ids, **kwargs):
        return {"status": "built_all_physics_prior", "requested": 1, "built": 0, "failed": 1}

    monkeypatch.setattr(cli_mod, "_run_physics_prior_phase", failing_phase)
    rc_single = cli_main(
        ["--config", str(cfg_path), "stats", "build-style", "--master", "m_a", "--with-physics-prior"]
    )
    single_out = json.loads(capsys.readouterr().out)
    assert rc_single == 2
    assert single_out["physics_prior_summary"]["failed"] == 1