import argparse
import json

import pytest
from foundationskills.cli_ops import add_parsers
from foundationskills.runtime.run_store import RunStore


def invoke(argv, capsys):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    add_parsers(sub)
    args = parser.parse_args(argv)
    rc = args.func(args)
    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    lines = captured.out.splitlines()
    assert len(lines) == 1
    return rc, json.loads(lines[0])


@pytest.fixture
def skill(tmp_path):
    directory = tmp_path / "skill"
    directory.mkdir()
    (directory / "SKILL.md").write_text(
        """---
name: demo
allowed-tools: Read
---
# Demo

```python
print("ok")
```
""",
        encoding="utf-8",
    )
    (directory / "skill.py").write_text('print("ok")\n', encoding="utf-8")
    return directory


def build(skill, capsys, *extra):
    return invoke(
        [
            "release",
            "build",
            "--skill-dir",
            str(skill),
            "--skill",
            "demo",
            "--version",
            "1.0.0",
            "--owner",
            "ops",
            *extra,
        ],
        capsys,
    )


def test_release_build_verify_then_drift_is_red(skill, capsys):
    rc, body = build(skill, capsys)
    assert rc == 0
    assert body["verdict"] == "PASS"
    assert len(body["release_sha256"]) == 64
    assert (skill / "release.yaml").is_file()

    rc, body = invoke(["release", "verify", "--skill-dir", str(skill)], capsys)
    assert (rc, body["verdict"]) == (0, "PASS")

    (skill / "skill.py").write_text('print("drift")\n', encoding="utf-8")
    rc, body = invoke(["release", "verify", "--skill-dir", str(skill)], capsys)
    assert rc == 5
    assert body["verdict"] == "RED"
    assert body["problems"]


def test_archive_guard_restores_fenced_block(skill, tmp_path, capsys):
    assert build(skill, capsys)[0] == 0
    archive = tmp_path / "archive"
    rc, body = invoke(
        [
            "release",
            "archive",
            "--skill-dir",
            str(skill),
            "--archive-root",
            str(archive),
        ],
        capsys,
    )
    assert rc == 0
    assert body["verdict"] == "PASS"
    assert body["archive"]

    path = skill / "SKILL.md"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.replace('print("ok")', 'print("drift")'), encoding="utf-8")
    rc, body = invoke(
        [
            "release",
            "guard",
            "--skill-dir",
            str(skill),
            "--archive-root",
            str(archive),
        ],
        capsys,
    )
    assert rc == 0
    assert body["verdict"] == "PASS"
    assert path.read_text(encoding="utf-8") == original


def test_guard_without_archive_refuses_drift(skill, capsys):
    assert build(skill, capsys)[0] == 0
    skill_md = skill / "SKILL.md"
    text = skill_md.read_text(encoding="utf-8")
    fence_body = text.index("```") + 3
    drifted = text[:fence_body] + "\ndrifted doctrine" + text[fence_body:]
    skill_md.write_text(drifted, encoding="utf-8")
    rc, body = invoke(["release", "guard", "--skill-dir", str(skill)], capsys)
    assert rc == 96
    assert body["verdict"] == "REFUSED"
    assert body["reason"]


def test_build_with_bad_previous_is_json_refusal(skill, capsys):
    rc, body = build(skill, capsys, "--previous", "not-a-sha")
    assert rc == 96
    assert body["verdict"] == "REFUSED"
    assert body["reason"]


def test_recovery_plan_empty_store_passes(tmp_path, capsys):
    rc, body = invoke(
        ["recovery", "plan", "--store", str(tmp_path / "store"), "--adapter", "proc"],
        capsys,
    )
    assert rc == 0
    assert body == {"plans": [], "verdict": "PASS"}


def test_recovery_file_adapter_requires_receipts_root(tmp_path, capsys):
    rc, body = invoke(
        ["recovery", "plan", "--store", str(tmp_path / "store"), "--adapter", "file"],
        capsys,
    )
    assert rc == 96
    assert body["verdict"] == "REFUSED"


def test_recovery_intent_without_receipt_is_unmeasured(tmp_path, capsys):
    store = tmp_path / "store"
    RunStore(store).record_intent("k1", {"spec": {}})
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    rc, body = invoke(
        [
            "recovery",
            "plan",
            "--store",
            str(store),
            "--adapter",
            "file",
            "--receipts-root",
            str(receipts),
        ],
        capsys,
    )
    assert rc == 95
    assert body["verdict"] == "UNMEASURED"
    assert len(body["plans"]) == 1
    assert body["plans"][0]["next_action"] == "resume_launch"
