from foundationskills.cert import dossier


def test_repro_red_suite_result_cannot_pass(monkeypatch):
    monkeypatch.setattr(dossier.harness, "validate_manifest", lambda payload: [])
    monkeypatch.setattr(dossier.harness, "manifest_hash", lambda payload: "test-hash")
    result = dossier.SuiteResult(
        fixture_id="f",
        rule_ids_expected=("r",),
        rule_ids_fired=("r",),
        verdict="RED",
    )

    assert dossier.beacon_ok([result]) is True
    payload = dossier.build_dossier({}, [result], {"h1": 0.1, "h2": 0.2})

    assert payload["beacon_ok"] is True
    assert payload["pass_rate"] == 0.0
    assert payload["verdict"] == "RED"
