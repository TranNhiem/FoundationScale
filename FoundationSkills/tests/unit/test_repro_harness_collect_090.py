from types import SimpleNamespace

import foundationskills.core.harness_collect as hc


def test_repro_stale_manifest_reused(monkeypatch, tmp_path):
    monkeypatch.setattr(hc, "_skill_md", lambda _name: None)
    monkeypatch.setattr(hc, "_routing_registry_version", lambda: "test-routing")
    provenance = SimpleNamespace(
        skill="demo", skill_version="1", fskills_version="1", fs_commit="abc123"
    )
    original = {
        "container": "old-image",
        "output_dir": str(tmp_path / "old"),
        "seed": 7,
    }
    stale_manifest = hc.collect(original, provenance)
    assert not hc.validate_manifest(stale_manifest)

    changed = {**original, "container": "new-image", "harness_manifest": stale_manifest}
    attached = hc.attach(changed, provenance)

    assert attached["harness_manifest"] == hc.collect(changed, provenance)
