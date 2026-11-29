"""Isolated child process that executes one skill request."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

from foundationskills.core.contract import SkillContext
from foundationskills.core.envelope import classify_failure
from foundationskills.core.registry import get_skill


def _ensure_skills() -> None:
    """Register the built-in skills (as the CLI does) so get_skill() finds them here."""
    from foundationskills.core.registry import list_skills
    from foundationskills.skills import register_builtin_skills

    if not list_skills():
        register_builtin_skills()


def main(argv: list[str] | None = None) -> int:
    """Execute the requested skill and emit exactly one JSON result line."""
    args = sys.argv if argv is None else argv
    try:
        skill_name, workdir_arg = args[1], args[2]
        workdir = Path(workdir_arg)
        request = json.loads((workdir / "request.json").read_text(encoding="utf-8"))
        _ensure_skills()
        result = get_skill(skill_name).execute(request, SkillContext(workdir=workdir))
        output = {
            "status": result.status.value,
            "payload": result.payload,
            "artifacts": [
                {"path": artifact.path, "sha256": artifact.sha256} for artifact in result.artifacts
            ],
            "findings": [asdict(finding) for finding in result.findings],
            "failure_class": classify_failure(result),
        }
        print(json.dumps(output, default=str))
        return 0
    except Exception as exc:
        print(
            json.dumps(
                {"error": f"{type(exc).__name__}: {exc}"},
                default=str,
            )
        )
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
