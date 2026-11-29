"""FSK-platform-07 inc. 3: three pilot CLIs emit the same fskills.envelope/1 plus a causal event
log that a fresh process can rebuild from disk alone."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from foundationskills import cli
from foundationskills.core.envelope import ENVELOPE_SCHEMA, FAILURE_CLASSES, validate_envelope

ROOT = Path(__file__).resolve().parents[2]


def _pilots(tmp_path: Path) -> dict[str, list[str]]:
    request = tmp_path / "data_request.json"
    request.write_text(
        json.dumps(
            {
                "target_format": "cpt",
                "sources": [{"uri": str(tmp_path / "absent" / "corpus.jsonl"), "kind": "jsonl"}],
            }
        ),
        encoding="utf-8",
    )
    absent = str(tmp_path / "absent.json")
    return {
        "data_engine": ["data", "run", "--request", str(request)],
        "vla": ["vla", "verify", "--model-id", "no-such-row", "--report", absent],
        "deployment": ["serve", "verify", "--spec", absent],
    }


@pytest.mark.parametrize("skill", ["data_engine", "vla", "deployment"])
def test_pilot_cli_emits_a_valid_envelope_and_causal_chain(tmp_path, monkeypatch, skill) -> None:
    monkeypatch.chdir(tmp_path)
    argv = _pilots(tmp_path)[skill]
    out = tmp_path / "env" / f"{skill}.json"
    rc = cli.main(["--envelope", str(out), *argv, "--workdir", str(tmp_path / "wd")])

    envelope = json.loads(out.read_text(encoding="utf-8"))
    assert validate_envelope(envelope) == []
    assert envelope["schema"] == ENVELOPE_SCHEMA
    assert envelope["skill"] == skill
    assert envelope["exit_code"] == rc  # the envelope preserves the CLI's exit code
    assert envelope["failure_class"] in FAILURE_CLASSES
    assert (envelope["failure_class"] == "none") == (envelope["status"] == "PASS")
    assert envelope["events_ref"] == str(out) + ".events.jsonl"

    # A fresh process rebuilds started -> finished -> envelope_written from the files alone.
    code = (
        "import json,sys;from pathlib import Path;"
        "from foundationskills.core.envelope import RunEventLog;"
        "log=RunEventLog(Path(sys.argv[1]));ev=log.events();"
        "print(json.dumps([e['kind'] for e in log.chain(ev[-1]['seq'])]))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, envelope["events_ref"]],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(tmp_path),
        env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"},
    )
    assert json.loads(proc.stdout) == ["started", "finished", "envelope_written", "usage_recorded"]
    events = [json.loads(line) for line in Path(envelope["events_ref"]).read_text().splitlines()]
    assert all(e["data"]["run_id"] == envelope["run_id"] for e in events)
    assert [e for e in events if e["kind"] == "envelope_written"][0]["data"]["path"] == str(out)


def test_same_envelope_shape_across_pilots(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    keys = set()
    for skill, argv in _pilots(tmp_path).items():
        out = tmp_path / f"{skill}.json"
        cli.main(["--envelope", str(out), *argv, "--workdir", str(tmp_path / "wd")])
        keys.add(tuple(sorted(json.loads(out.read_text(encoding="utf-8")))))
    assert len(keys) == 1


def test_no_envelope_flag_writes_nothing(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    argv = _pilots(tmp_path)["data_engine"]
    cli.main([*argv, "--workdir", str(tmp_path / "wd")])
    assert not list(tmp_path.rglob("*.events.jsonl"))
    assert cli._ENVELOPE_OUT is None


def test_envelope_run_appends_a_usage_record_that_stays_unmeasured_without_gpu_data(
    tmp_path, monkeypatch
) -> None:
    from foundationskills.runtime.usage_ledger import UsageLedger, arm_report

    monkeypatch.chdir(tmp_path)
    argv = _pilots(tmp_path)["data_engine"]
    out = tmp_path / "env.json"
    cli.main(["--envelope", str(out), "--usage-arm", "treatment", *argv, "--workdir", "wd"])
    records = UsageLedger(tmp_path / "env.json.usage.jsonl").records()
    assert len(records) == 1
    record = records[0]
    envelope = json.loads(out.read_text(encoding="utf-8"))
    assert (record.run_id, record.arm, record.stage) == (
        envelope["run_id"],
        "treatment",
        "data_engine",
    )
    assert record.wall_seconds is not None and record.wall_seconds >= 0
    assert record.gpus is None and record.tokens_in is None
    assert arm_report(records, {"gb200": 4.0}, arm="treatment")["status"] == "UNMEASURED"
