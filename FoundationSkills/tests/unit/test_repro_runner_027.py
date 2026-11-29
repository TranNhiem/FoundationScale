from foundationskills.verification.runner import _side_effect_refusal


def test_repro_non_boolean_audit_flag(tmp_path):
    verification = tmp_path / "verification"
    verification.mkdir()
    (verification / "side_effects.json").write_text(
        '{"side_effects":"launches_jobs","audited_safe_fixtures":"false"}',
        encoding="utf-8",
    )

    refusal = _side_effect_refusal(tmp_path)

    assert refusal is not None, "a string audit flag must not authorize execution"
    assert "launches_jobs" in refusal
