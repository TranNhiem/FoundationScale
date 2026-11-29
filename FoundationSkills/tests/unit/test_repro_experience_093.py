import os

import foundationskills.core.experience as experience


def test_repro_short_write(tmp_path, monkeypatch):
    monkeypatch.setenv("FSKILLS_EXPERIENCE_DIR", str(tmp_path))
    target = tmp_path / experience.FILENAME
    first = {"schema": experience.SCHEMA, "run_id": "first", "measured": True}
    second = {"schema": experience.SCHEMA, "run_id": "second", "measured": True}
    real_write = os.write
    calls = 0

    def short_then_full(fd, data):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_write(fd, data[: len(data) // 2])
        return real_write(fd, data)

    monkeypatch.setattr(experience.os, "write", short_then_full)
    first_ok = experience.record(None, False, first)
    second_ok = experience.record(None, False, second)

    assert second_ok is True
    expected = [first, second] if first_ok else [second]
    assert experience.read(target) == expected
