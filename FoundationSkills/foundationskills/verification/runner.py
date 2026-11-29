"""Subprocess-backed execution verifier and fixture qualification runner."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any

from foundationskills.core.envelope import FAILURE_CLASSES
from foundationskills.core.registry import get_skill
from foundationskills.verification.contract import (
    RawVerdict,
    evaluate_postconditions,
    load_acceptance,
)
from foundationskills.verification.fixtures import (
    QualificationReport,
    coverage_problems,
    load_fixtures,
)


def _child_env() -> dict[str, str]:
    """The child runs with cwd = the fresh workdir, so a relative PYTHONPATH would stop resolving:
    hand it this process's own import path, made absolute."""
    env = dict(os.environ)
    paths = [str(Path(p).resolve()) for p in sys.path if p and Path(p).is_dir()]
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def _ensure_skills() -> None:
    """Register the built-in skills (as the CLI does) so get_skill() finds them here."""
    from foundationskills.core.registry import list_skills
    from foundationskills.skills import register_builtin_skills

    if not list_skills():
        register_builtin_skills()


def _inputs_sha256(request: dict[str, Any]) -> str:
    canonical = json.dumps(
        request,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _failure(
    skill_name: str,
    checker_version: str,
    acceptance_sha256: str,
    inputs_sha256: str,
    reason: str,
    raw_output: str = "",
    fresh_workdir: str | None = None,
) -> RawVerdict:
    return RawVerdict(
        verdict="ERROR",
        source="executed",
        skill=skill_name,
        skill_status=None,
        checker_version=checker_version,
        acceptance_sha256=acceptance_sha256,
        inputs_sha256=inputs_sha256,
        postconditions=(),
        raw_output=raw_output[:20000],
        executed=False,
        fresh_workdir=fresh_workdir,
        reasons=(reason,),
        failure_class="verifier_error",
    )


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


_CHILD_STDOUT_LIMIT = 1 << 20  # bytes of child stdout read for JSON parsing (1 MiB)


def verify_run(
    skill_name: str,
    request: dict[str, Any],
    acceptance_path: str | Path,
    *,
    checker_version: str = "v1",
    timeout_s: float = 120.0,
    python: str = sys.executable,
    workdir_files: dict[str, Any] | None = None,
) -> RawVerdict:
    """Execute one request in a fresh workdir and verify its acceptance contract."""
    try:
        acceptance = load_acceptance(acceptance_path)
    except Exception as exc:
        return _failure(
            skill_name,
            checker_version,
            "",
            _inputs_sha256(request),
            f"acceptance load failed: {type(exc).__name__}: {exc}",
        )
    inputs_sha256 = _inputs_sha256(request)
    if acceptance.skill != skill_name:
        return _failure(
            skill_name,
            checker_version,
            acceptance.sha256,
            inputs_sha256,
            f"acceptance skill mismatch: {acceptance.skill!r} != {skill_name!r}",
        )

    workdir = Path(tempfile.mkdtemp(prefix="fs-verify-"))
    keep = os.environ.get("FS_VERIFY_KEEP") == "1"
    kept = str(workdir) if keep else None
    try:
        try:
            (workdir / "request.json").write_text(
                json.dumps(request, ensure_ascii=False),
                encoding="utf-8",
            )
            for rel, content in (workdir_files or {}).items():
                target = (workdir / rel).resolve()
                if workdir.resolve() not in target.parents:  # never seed outside the fresh workdir
                    raise ValueError(f"workdir_files path {rel!r} escapes the workdir")
                target.parent.mkdir(parents=True, exist_ok=True)
                text = (
                    content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
                )
                target.write_text(text, encoding="utf-8")
            with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
                proc = subprocess.run(
                    [python, "-m", "foundationskills.verification._child", skill_name,
                     str(workdir)],
                    cwd=workdir,
                    timeout=timeout_s,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=True,
                    check=False,
                    env=_child_env(),
                )
                stdout_file.seek(0)
                # Parse from a bounded but generous window (the child's JSON can exceed the 20 kB
                # kept as raw evidence); anything larger is refused below as unparseable, never
                # truncated into a different document.
                head = stdout_file.read(_CHILD_STDOUT_LIMIT)
                proc_stdout = head.decode("utf-8", errors="replace")
                stderr_file.seek(0)
                proc_stderr = stderr_file.read(20001).decode("utf-8", errors="replace")
        except subprocess.TimeoutExpired as exc:
            raw = _text(exc.stdout) + _text(exc.stderr)
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                f"child timed out after {timeout_s} seconds",
                raw,
                kept,
            )
        except Exception as exc:
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                f"child launch failed: {type(exc).__name__}: {exc}",
                fresh_workdir=kept,
            )

        raw = (proc_stdout + proc_stderr)[:20000]
        try:
            data = json.loads(proc_stdout)
        except (TypeError, json.JSONDecodeError) as exc:
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                f"child produced non-JSON output: {exc}",
                raw,
                kept,
            )
        if not isinstance(data, dict):
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                "child JSON output is not an object",
                raw,
                kept,
            )
        if "error" in data:
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                f"child error: {data['error']}",
                raw,
                kept,
            )
        if proc.returncode != 0:
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                f"child crashed with exit code {proc.returncode}",
                raw,
                kept,
            )
        status = data.get("status")
        if not isinstance(status, str):
            return _failure(
                skill_name,
                checker_version,
                acceptance.sha256,
                inputs_sha256,
                "child output has no string status",
                raw,
                kept,
            )

        postconditions = evaluate_postconditions(
            acceptance,
            request=request,
            status=status,
            payload=data.get("payload", {}),
            artifacts=data.get("artifacts", []),
            workdir=workdir,
        )
        passed = bool(postconditions) and all(p.ok for p in postconditions)
        reasons = () if postconditions else ("acceptance has no postconditions",)
        return RawVerdict(
            verdict="PASS" if passed else "FAIL",
            source="executed",
            skill=skill_name,
            skill_status=status,
            checker_version=checker_version,
            acceptance_sha256=acceptance.sha256,
            inputs_sha256=inputs_sha256,
            postconditions=postconditions,
            raw_output=raw,
            executed=True,
            fresh_workdir=kept,
            reasons=reasons,
            failure_class=_known_failure_class(data.get("failure_class")),
        )
    finally:
        if not keep:
            shutil.rmtree(workdir, ignore_errors=True)


def _known_failure_class(value: Any) -> str | None:
    """Keep the child's failure class only if it is one the envelope vocabulary defines."""
    return value if isinstance(value, str) and value in FAILURE_CLASSES else None


def qualify(skill_name: str, skill_dir: str | Path) -> QualificationReport:
    """Run all applicable qualification fixtures and summarize their verdicts."""
    root = Path(skill_dir)
    acceptance_path = root / "verification" / "acceptance.json"
    load_acceptance(acceptance_path)
    fixtures = load_fixtures(root / "verification" / "fixtures")
    cases: list[dict[str, Any]] = []
    for fixture in fixtures:
        actual_status: str | None = None
        verdict: str | None = None
        false_accept = false_reject = error = False
        failure_class: str | None = None
        if fixture.not_applicable is None:
            result = verify_run(
                skill_name,
                fixture.request or {},
                acceptance_path,
                workdir_files=fixture.workdir_files,
            )
            actual_status, verdict = result.skill_status, result.verdict
            failure_class = result.failure_class
            false_accept = actual_status == "PASS" and fixture.expected_status != "PASS"
            false_reject = fixture.expected_status == "PASS" and (
                actual_status != "PASS" or verdict != "PASS"
            )
            error = verdict == "ERROR"
        cases.append(
            {
                "name": fixture.name,
                "kind": fixture.kind,
                "expected_status": fixture.expected_status,
                "actual_status": actual_status,
                "verdict": verdict,
                "false_accept": false_accept,
                "false_reject": false_reject,
                "error": error,
                "failure_class": failure_class,
            }
        )
    return QualificationReport(
        skill=skill_name,
        cases=tuple(cases),
        false_accepts=sum(bool(c["false_accept"]) for c in cases),
        false_rejects=sum(bool(c["false_reject"]) for c in cases),
        errors=sum(bool(c["error"]) for c in cases),
        coverage_problems=tuple(coverage_problems(fixtures)),
    )


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        Path(temporary).replace(path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


_SAFE_SIDE_EFFECTS = ("none", "filesystem_only")


def _side_effect_refusal(skill_dir: Path) -> str | None:
    """Why this skill's fixtures must not be executed, or None when they may run.

    A skill may launch jobs, download or deploy; its fixtures then run only if
    verification/side_effects.json records an audit that every fixture is refusal-only.
    A missing or unreadable declaration is not evidence of safety.
    """
    path = skill_dir / "verification" / "side_effects.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"no readable {path.name}: side effects undeclared, refusing to execute fixtures"
    kind = data.get("side_effects")
    if kind in _SAFE_SIDE_EFFECTS or data.get("audited_safe_fixtures") is True:
        return None
    return (
        f"side_effects={kind!r}: fixtures could launch/download/deploy; "
        "pass --allow-side-effects deliberately"
    )


def main(argv: list[str] | None = None) -> int:
    """Qualify a skill from the command line and return its report exit code."""
    parser = argparse.ArgumentParser(prog="python -m foundationskills.verification")
    parser.add_argument("skill")
    parser.add_argument("--skill-dir", type=Path)
    parser.add_argument(
        "--allow-side-effects",
        action="store_true",
        help="run fixtures of a skill that may launch/download/deploy (never in CI)",
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    try:
        _ensure_skills()
        get_skill(args.skill)
    except Exception:
        return 96
    default_dir = (
        Path(__file__).resolve().parent.parent / "skills" / args.skill
    )  # the installed package
    skill_dir = Path(args.skill_dir or default_dir)
    refusal = _side_effect_refusal(skill_dir)
    if refusal and not args.allow_side_effects:
        print(f"[verify-skill:refused] {args.skill}: {refusal}", file=sys.stderr)
        return 96
    try:
        report = qualify(args.skill, skill_dir)
    except (
        OSError,
        ValueError,
    ) as exc:  # unreadable/malformed acceptance or fixtures: refuse, never crash
        print(f"[verify-skill:refused] {args.skill}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 96
    rendered = json.dumps(asdict(report), indent=2, sort_keys=True) + "\n"
    if args.out is None:
        print(rendered, end="")
    else:
        _write_atomic(args.out, rendered)
    return report.exit_code
