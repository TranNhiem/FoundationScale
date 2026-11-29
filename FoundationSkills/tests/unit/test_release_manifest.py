from __future__ import annotations

from pathlib import Path

import pytest
from foundationskills.core.release_manifest import (
    RELEASE_SCHEMA,
    ReleaseRefused,
    archive_release,
    build_release,
    doctrine_guard,
    load_release,
    package_files,
    rollback,
    verify_release,
    write_release,
)

SKILL_V1 = """---
name: demo
license: MIT
compatibility: python>=3.10
allowed-tools: [python]
---
# Demo

Introductory prose.

## Usage
Run `python skill.py`.

## Example

```python
print("v1")
```

## Notes
Original prose.

RULE-001 Stay safe.
"""


@pytest.fixture
def skill(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    (root / "verification").mkdir(parents=True)
    (root / "__pycache__").mkdir()
    (root / "SKILL.md").write_text(SKILL_V1, encoding="utf-8")
    (root / "skill.py").write_text('VALUE = "v1"\n', encoding="utf-8")
    (root / "verification" / "acceptance.json").write_text('{"status": "pass"}\n', encoding="utf-8")
    (root / "__pycache__" / "x.pyc").write_bytes(b"not release content")
    return root


def manifest_for(skill: Path, version: str = "1.0.0", previous: str | None = None) -> dict:
    return build_release(skill, skill="demo", version=version, owner="qa", previous_sha256=previous)


def drift_doctrine(skill: Path) -> None:
    path = skill / "SKILL.md"
    changed = path.read_text(encoding="utf-8").replace('print("v1")', 'print("drift")')
    path.write_text(changed, encoding="utf-8")


def test_build_write_load_round_trip_and_tamper(skill: Path) -> None:
    manifest = manifest_for(skill)
    assert manifest["schema"] == RELEASE_SCHEMA
    assert set(manifest["files"]) == {
        "SKILL.md",
        "skill.py",
        "verification/acceptance.json",
    }
    path = write_release(skill, manifest)
    assert path == skill / "release.yaml"
    assert load_release(path) == manifest

    tampered = {**manifest, "release_sha256": "0" * 64}
    write_release(skill, tampered)
    with pytest.raises(ReleaseRefused):
        load_release(path)


def test_verify_clean_and_all_problem_types(skill: Path) -> None:
    manifest = manifest_for(skill)
    write_release(skill, manifest)
    assert verify_release(skill, manifest) == []

    program = skill / "skill.py"
    original = program.read_bytes()
    program.unlink()
    assert "missing skill.py" in verify_release(skill, manifest)
    program.write_bytes(original + b"# changed\n")
    assert "changed skill.py" in verify_release(skill, manifest)
    (skill / "extra.py").write_text("EXTRA = True\n", encoding="utf-8")
    assert "unreleased extra.py" in verify_release(skill, manifest)
    drift_doctrine(skill)
    assert "doctrine changed" in verify_release(skill, manifest)


def test_symlink_is_refused(skill: Path) -> None:
    (skill / "linked.py").symlink_to(skill / "skill.py")
    with pytest.raises(ReleaseRefused):
        package_files(skill)


def test_archive_and_doctrine_guard_restores_exact_bytes(skill: Path, tmp_path: Path) -> None:
    manifest = manifest_for(skill)
    write_release(skill, manifest)
    original = (skill / "SKILL.md").read_bytes()
    archived = archive_release(skill, tmp_path / "archive", manifest)
    assert (archived / "release.yaml").is_file()

    drift_doctrine(skill)
    result = doctrine_guard(skill, manifest, tmp_path / "archive")
    assert result == {"verdict": "PASS", "exit_code": 0, "action": "restored"}
    assert (skill / "SKILL.md").read_bytes() == original


def test_doctrine_drift_without_archive_aborts(skill: Path) -> None:
    manifest = manifest_for(skill)
    drift_doctrine(skill)
    result = doctrine_guard(skill, manifest, None)
    assert result["verdict"] == "REFUSED"
    assert result["exit_code"] == 96
    assert result["action"] == "abort"
    assert result["reason"]


def test_prose_outside_frozen_surface_is_not_drift(skill: Path) -> None:
    manifest = manifest_for(skill)
    path = skill / "SKILL.md"
    prose = path.read_text(encoding="utf-8").replace(
        "Original prose.", "Revised prose with additional explanation."
    )
    path.write_text(prose, encoding="utf-8")
    assert doctrine_guard(skill, manifest, None) == {
        "verdict": "PASS",
        "exit_code": 0,
        "action": "none",
    }


def test_rollback_restores_v1_and_removes_v2_only_file(skill: Path, tmp_path: Path) -> None:
    archive = tmp_path / "archive"
    v1 = manifest_for(skill)
    write_release(skill, v1)
    original = {name: (skill / name).read_bytes() for name in v1["files"]}
    archive_release(skill, archive, v1)

    (skill / "skill.py").write_text('VALUE = "v2"\n', encoding="utf-8")
    (skill / "verification" / "acceptance.json").unlink()
    (skill / "v2_only.py").write_text("V2 = True\n", encoding="utf-8")
    v2 = manifest_for(skill, "2.0.0", v1["release_sha256"])
    write_release(skill, v2)

    assert rollback(skill, archive, v2) == {
        "restored": v1["release_sha256"],
        "files": len(v1["files"]),
    }
    for name, contents in original.items():
        assert (skill / name).read_bytes() == contents
    assert not (skill / "v2_only.py").exists()
    assert (skill / "__pycache__" / "x.pyc").exists()
    assert verify_release(skill, v1) == []
    with pytest.raises(ReleaseRefused):
        rollback(skill, archive, v1)


def test_a_crafted_manifest_cannot_write_outside_the_package(tmp_path) -> None:
    import hashlib as _h
    import json as _j

    import yaml as _y
    from foundationskills.core.release_manifest import ReleaseRefused, load_release

    body = {
        "schema": "fskills.release/1",
        "skill": "pkg",
        "version": "1",
        "owner": "o",
        "files": {"../../escape.txt": "0" * 64},
        "doctrine_sha256": "1" * 64,
        "rollback_to": None,
    }
    body["release_sha256"] = _h.sha256(
        _j.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    path = tmp_path / "release.yaml"
    path.write_text(_y.safe_dump(body), encoding="utf-8")
    with pytest.raises(ReleaseRefused):
        load_release(path)
