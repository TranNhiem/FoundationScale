import sys
import tracemalloc
from types import SimpleNamespace

from foundationskills.verification import runner


def test_repro_unbounded_child_output(tmp_path, monkeypatch):
    output_size = 8 * 1024 * 1024
    noisy_child = tmp_path / "noisy_child.py"
    noisy_child.write_text(
        f"#!{sys.executable}\nimport sys\nsys.stdout.write('x' * {output_size})\n",
        encoding="utf-8",
    )
    noisy_child.chmod(0o755)
    monkeypatch.setattr(
        runner,
        "load_acceptance",
        lambda _: SimpleNamespace(skill="demo", sha256="acceptance-hash"),
    )

    tracemalloc.start()
    try:
        result = runner.verify_run(
            "demo",
            {},
            tmp_path / "acceptance.json",
            python=str(noisy_child),
            timeout_s=10,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert result.verdict == "ERROR"
    assert not result.reasons[0].startswith(("child launch failed", "child timed out"))
    assert peak < output_size // 2, (
        f"parent retained buffered child output: peak={peak} bytes, "
        f"child output={output_size} bytes"
    )


def test_large_child_json_payload_is_still_parsed(tmp_path, monkeypatch) -> None:
    # Bounded capture must not truncate a legitimate >20 kB child JSON into an ERROR verdict.
    import json as _json
    import subprocess as _sp

    from foundationskills.verification import runner as _r

    payload = {"status": "PASS", "payload": {"blob": "x" * 50000}, "artifacts": [], "findings": []}

    def fake_run(argv, **kwargs):
        kwargs["stdout"].write(_json.dumps(payload).encode())
        return _sp.CompletedProcess(argv, 0)

    monkeypatch.setattr(_r.subprocess, "run", fake_run)
    acc = tmp_path / "acceptance.json"
    acc.write_text(
        _json.dumps(
            {
                "skill": "fs_status",
                "version": "1",
                "postconditions": [{"kind": "status_in", "allowed": ["PASS"]}],
            }
        )
    )
    verdict = _r.verify_run("fs_status", {}, acc, timeout_s=5.0)
    assert verdict.verdict == "PASS", verdict.reasons
    assert len(verdict.raw_output) <= 20000
