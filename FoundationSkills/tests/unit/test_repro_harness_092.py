import pytest
from foundationskills.core import harness


def test_repro_skill_hash_oserror(tmp_path, monkeypatch):
    skill_md = tmp_path / "SKILL.md"
    skill_md.write_text("# demo\n", encoding="utf-8")

    def vanished_before_open(_path):
        raise FileNotFoundError("SKILL.md disappeared before hashing")

    monkeypatch.setattr(harness, "sha256_file", vanished_before_open)

    # A hashing failure must not become an indistinguishable, valid null pin.
    with pytest.raises(FileNotFoundError):
        harness.skill_pin("demo", "1.0.0", skill_md)
