"""FSK-platform-10 inc. 1: release.yaml manifests, doctrine-hash restore-or-abort, rollback."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import yaml

from foundationskills.agent.frozen_surface import fingerprint as doctrine_fingerprint

RELEASE_SCHEMA = "fskills.release/1"
_HEX = re.compile(r"[0-9a-f]{64}")
_SKILL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class ReleaseRefused(ValueError):
    pass


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ReleaseRefused(message)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _manifest_sha256(manifest: dict) -> str:
    body = {key: value for key, value in manifest.items() if key != "release_sha256"}
    payload = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return _sha256(payload)


def _safe_rel(name: object) -> bool:
    """A manifest file name must stay inside the package: relative, no '..', no empty parts."""
    if not isinstance(name, str) or not name or name.startswith("/") or "\\" in name:
        return False
    return all(part not in ("", ".", "..") for part in name.split("/"))


def _is_hash(value: object) -> bool:
    return isinstance(value, str) and _HEX.fullmatch(value) is not None


def _atomic_write(path: Path, data: bytes) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    Path(temporary).replace(path)


def package_files(skill_dir: Path) -> dict[str, str]:
    _require(skill_dir.is_dir() and not skill_dir.is_symlink(), "invalid skill directory")
    files = {}
    for path in sorted(skill_dir.rglob("*")):
        if path.is_symlink():
            raise ReleaseRefused(f"symlink refused: {path}")
        relative = path.relative_to(skill_dir)
        name = relative.as_posix()
        if "__pycache__" in relative.parts or name.endswith(".pyc") or name == "release.yaml":
            continue
        if path.is_file():
            files[name] = _sha256(path.read_bytes())
    return files


def build_release(
    skill_dir: Path, *, skill: str, version: str, owner: str, previous_sha256: str | None
) -> dict:
    _require(all(isinstance(v, str) and v.strip() for v in (skill, version, owner)), "empty field")
    _require(_SKILL.fullmatch(skill) is not None, "skill name is not a safe path component")
    _require(previous_sha256 is None or _is_hash(previous_sha256), "invalid previous_sha256")
    skill_md = skill_dir / "SKILL.md"
    _require(skill_md.is_file(), "SKILL.md required")
    doctrine = doctrine_fingerprint(skill_md.read_text(encoding="utf-8"))
    manifest = {
        "schema": RELEASE_SCHEMA,
        "skill": skill,
        "version": version,
        "owner": owner,
        "files": package_files(skill_dir),
        "doctrine_sha256": doctrine,
        "rollback_to": previous_sha256,
    }
    manifest["release_sha256"] = _manifest_sha256(manifest)
    return manifest


def write_release(skill_dir: Path, manifest: dict) -> Path:
    path = skill_dir / "release.yaml"
    rendered = yaml.safe_dump(manifest, sort_keys=True).encode("utf-8")
    _atomic_write(path, rendered)
    return path


def _copy_release(source: Path, destination: Path, manifest: dict) -> None:
    _require(all(_safe_rel(name) for name in manifest["files"]), "unsafe file name in manifest")
    for name in manifest["files"]:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(target, (source / name).read_bytes())
    write_release(destination, manifest)


def load_release(path: Path) -> dict:
    try:
        manifest = yaml.safe_load(path.read_text(encoding="utf-8"))
        _require(isinstance(manifest, dict) and manifest.get("schema") == RELEASE_SCHEMA, "schema")
        identity = [manifest.get(k) for k in ("skill", "version", "owner")]
        _require(all(isinstance(v, str) and v for v in identity), "identity")
        _require(_SKILL.fullmatch(manifest["skill"]) is not None, "skill")
        files = manifest.get("files")
        _require(
            isinstance(files, dict) and all(_safe_rel(k) and _is_hash(v) for k, v in files.items()),
            "files",
        )
        hashes = (manifest.get("doctrine_sha256"), manifest.get("release_sha256"))
        _require(all(_is_hash(value) for value in hashes), "hashes")
        _require(
            manifest.get("rollback_to") is None or _is_hash(manifest["rollback_to"]), "rollback"
        )
        _require(_manifest_sha256(manifest) == manifest["release_sha256"], "release hash")
        return manifest
    except (OSError, UnicodeError, yaml.YAMLError, TypeError, ValueError) as exc:
        raise ReleaseRefused(f"invalid release: {path}") from exc


def verify_release(skill_dir: Path, manifest: dict) -> list[str]:
    current = package_files(skill_dir)
    expected = manifest["files"]
    problems = [
        ("missing " if name not in current else "changed ") + name
        for name in sorted(expected)
        if name not in current or current[name] != expected[name]
    ]
    problems.extend(f"unreleased {name}" for name in sorted(current.keys() - expected.keys()))
    try:
        actual = doctrine_fingerprint((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        actual = None
    if actual != manifest["doctrine_sha256"]:
        problems.append("doctrine changed")
    return problems


def archive_release(skill_dir: Path, archive_root: Path, manifest: dict) -> Path:
    _require(not verify_release(skill_dir, manifest), "release does not match package")
    destination = archive_root / manifest["skill"] / manifest["release_sha256"][:16]
    if destination.exists():
        _require(
            package_files(destination) == manifest["files"]
            and load_release(destination / "release.yaml") == manifest,
            "archive exists with different content",
        )
        return destination
    _copy_release(skill_dir, destination, manifest)
    return destination


def doctrine_guard(skill_dir: Path, manifest: dict, archive_root: Path | None) -> dict:
    try:
        current = doctrine_fingerprint((skill_dir / "SKILL.md").read_text(encoding="utf-8"))
    except (OSError, UnicodeError):
        current = None
    if current == manifest["doctrine_sha256"]:
        return {"verdict": "PASS", "exit_code": 0, "action": "none"}
    if archive_root is not None:
        archived = archive_root / manifest["skill"] / manifest["release_sha256"][:16] / "SKILL.md"
        try:
            data = archived.read_bytes()
            if doctrine_fingerprint(data.decode("utf-8")) == manifest["doctrine_sha256"]:
                _atomic_write(skill_dir / "SKILL.md", data)
                return {"verdict": "PASS", "exit_code": 0, "action": "restored"}
        except (OSError, UnicodeError):
            pass
    return {"verdict": "REFUSED", "exit_code": 96, "action": "abort", "reason": "drift"}


def rollback(skill_dir: Path, archive_root: Path, manifest: dict) -> dict:
    target = manifest.get("rollback_to")
    _require(_is_hash(target), "no rollback target")
    directory = archive_root / manifest["skill"] / target[:16]
    archived = load_release(directory / "release.yaml")
    _require(archived["release_sha256"] == target, "rollback hash mismatch")
    _require(not verify_release(directory, archived), "corrupt rollback archive")
    for name in package_files(skill_dir).keys() - archived["files"].keys():
        (skill_dir / name).unlink()
    _copy_release(directory, skill_dir, archived)
    _require(not verify_release(skill_dir, archived), "rollback verification failed")
    return {"restored": target, "files": len(archived["files"])}
