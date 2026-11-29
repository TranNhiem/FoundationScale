import json
from pathlib import Path, PureWindowsPath

import foundationskills.verification.fixtures as fixtures
import pytest


def test_repro_driveless_root_escape(tmp_path, monkeypatch):
    payload = {
        "kind": "good",
        "expected_status": "PASS",
        "workdir_files": {r"\outside\pwn.txt": "payload"},
    }
    (tmp_path / "escape.json").write_text(json.dumps(payload), encoding="utf-8")
    real_path = Path

    def windows_path(value):
        if value == tmp_path:
            return real_path(value)
        return PureWindowsPath(value)

    monkeypatch.setattr(fixtures, "Path", windows_path)

    with pytest.raises(ValueError, match="must stay inside the workdir"):
        fixtures.load_fixtures(tmp_path)
