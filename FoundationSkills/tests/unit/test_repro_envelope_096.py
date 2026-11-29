import json

import pytest
from foundationskills.core.envelope import RunEventLog


def test_repro_newline_terminated_corruption(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_bytes(b'{"seq": 1, "kind": "first", "data": {}}\nnot-json\n')
    log = RunEventLog(path)
    original = path.read_bytes()

    # A newline-terminated malformed line is corruption, not a torn write.
    with pytest.raises(json.JSONDecodeError):
        log.events()

    # append() must not acknowledge an event after silently ignoring corruption.
    with pytest.raises(json.JSONDecodeError):
        log.append("next", {})
    assert path.read_bytes() == original
