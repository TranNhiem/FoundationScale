from foundationskills.core import experience


def test_repro_refused_row_never_writes_workdir(tmp_path, monkeypatch):
    monkeypatch.delenv("FSKILLS_EXPERIENCE_DIR", raising=False)
    workdir = tmp_path / "skill"
    workdir.mkdir()
    row = experience.outcome_row("demo", "1.0", {"action": "run"}, "REFUSED", [])

    experience.record(workdir, False, row)

    workdir_bank = workdir / ".fskills" / experience.FILENAME
    assert not workdir_bank.exists(), (
        "a REFUSED outcome must not create a skill-workdir experience bank"
    )
