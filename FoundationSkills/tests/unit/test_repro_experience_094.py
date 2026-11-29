from foundationskills.core import experience


def test_repro_record_follows_symlink(tmp_path, monkeypatch):
    monkeypatch.delenv("FSKILLS_EXPERIENCE_DIR", raising=False)
    workdir = tmp_path / "skill"
    bank_dir = workdir / ".fskills"
    bank_dir.mkdir(parents=True)
    outside = tmp_path / "outside.jsonl"
    original = '{"preexisting": true}\n'
    outside.write_text(original, encoding="utf-8")
    (bank_dir / experience.FILENAME).symlink_to(outside)

    row = {"schema": experience.SCHEMA, "verdict": "PASS"}
    written = experience.record(workdir, False, row)

    assert written is False
    assert outside.read_text(encoding="utf-8") == original
