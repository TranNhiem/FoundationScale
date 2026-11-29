from foundationskills.cert import dossier


def test_repro_empty_beacon_rules(monkeypatch):
    monkeypatch.setattr(dossier.harness, "validate_manifest", lambda payload: [])
    monkeypatch.setattr(dossier.harness, "manifest_hash", lambda payload: "test-hash")
    results = [dossier.SuiteResult("empty", (), (), "PASS")]

    # A result requiring and firing no rules is not positive beacon evidence.
    assert not dossier.beacon_ok(results)

    report = dossier.build_dossier(
        {"schema": "valid-test-manifest"},
        results,
        grid={"h1": 0.1, "h2": 0.2},
    )
    assert report["beacon_ok"] is False
    assert report["verdict"] != "PASS"
