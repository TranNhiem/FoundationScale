import json
from types import SimpleNamespace

from foundationskills.skills.compression import skill as compression


def test_repro_stale_preflight_report(tmp_path, monkeypatch):
    cap = tmp_path / "cap.json"
    stale = {"overall": "PASS", "checks": [{"name": "old_run", "status": "PASS"}]}
    cap.write_text(json.dumps(stale), encoding="utf-8")
    argv = ["python", "preflight.py", "--out", str(cap)]

    def run_without_writing_report(*args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="preflight ran", stderr="")

    monkeypatch.setattr(compression.subprocess, "run", run_without_writing_report)
    _, report = compression._subprocess_preflight(argv, timeout_s=1)

    assert report is None, (
        "a pre-existing cap.json must not be accepted as this invocation's evidence"
    )
