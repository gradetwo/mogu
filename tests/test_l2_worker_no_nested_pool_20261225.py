"""Regression test: outer L2 batch workers must not spawn nested process pools."""

from __future__ import annotations

from mogu.stats import master_style as ms


class _FakeRepo:
    def __init__(self, *a, **k):
        pass

    def close(self):
        pass


def test_build_master_style_pack_job_forces_single_worker(monkeypatch, tmp_path):
    seen = {}

    def fake_build(cfg, repo, **kwargs):
        seen.update(kwargs)
        return {
            "skipped_fresh": False,
            "created_from": {"glyph_count": 10},
            "outliers": [],
            "sample_size_tier": "small",
            "low_sample": False,
            "effective_sample_size": 10.0,
        }

    import mogu.store.repository as repo_mod

    monkeypatch.setattr(repo_mod, "Repository", _FakeRepo)
    monkeypatch.setattr(ms, "build_master_style_pack", fake_build)
    cfg = type("Cfg", (), {"paths": type("Paths", (), {"db_path": tmp_path / "db.sqlite", "os_v2": tmp_path, "layer2_dir": tmp_path / "l2"})()})()
    res = ms.build_master_style_pack_job(
        (cfg, "m1", "大师", "kai", "2.0.0", True, 10, False)
    )
    assert res["ok"] is True
    assert seen["workers"] == 1
    assert seen["skip_fresh"] is False