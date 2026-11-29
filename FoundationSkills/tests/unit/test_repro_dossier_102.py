from foundationskills.cert import dossier


def test_repro_nonfinite_fragility_scores(monkeypatch):
    monkeypatch.setattr(dossier.harness, "validate_manifest", lambda payload: [])
    monkeypatch.setattr(dossier.harness, "manifest_hash", lambda payload: "hash")
    fired = dossier.SuiteResult(
        fixture_id="must_fire",
        rule_ids_expected=("rule.a",),
        rule_ids_fired=("rule.a",),
        verdict="PASS",
    )

    for invalid_score in (float("nan"), float("inf"), float("-inf")):
        grid = {"h1": invalid_score, "h2": 0.5}
        assert dossier.robust_band(grid) is None

        report = dossier.build_dossier({}, [fired], grid)
        assert report["robust_band"] is None
        assert report["verdict"] == "UNMEASURED"
