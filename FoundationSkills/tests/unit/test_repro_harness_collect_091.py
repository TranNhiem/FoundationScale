from types import SimpleNamespace

from foundationskills.core import harness_collect


def test_repro_existing_output_dir_not_fresh(tmp_path, monkeypatch):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "checkpoint-1").write_text("prior run", encoding="utf-8")
    monkeypatch.setattr(harness_collect, "_skill_md", lambda _name: None)
    monkeypatch.setattr(harness_collect, "_routing_registry_version", lambda: "unmeasured")
    provenance = SimpleNamespace(
        skill="demo",
        skill_version="1",
        fskills_version="test",
        fs_commit="deadbeef",
    )

    payload = harness_collect.collect(
        {"output_dir": str(output_dir)},
        provenance,
        pool_registry=tmp_path / "missing-models.yaml",
    )

    semantics = payload["reset_semantics"]
    assert "new location" not in semantics
    assert "never overwritten" not in semantics
