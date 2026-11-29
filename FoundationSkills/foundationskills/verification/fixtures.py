"""Fixture loading, required-case coverage, and qualification reporting."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REQUIRED_KINDS = (
    "good",
    "bad",
    "stale",
    "missing",
    "truncated",
    "malformed",
    "null",
    "adversarial",
)
_STATUSES = {"PASS", "RED", "UNMEASURED", "REFUSED"}


@dataclass(frozen=True)
class Fixture:
    """One applicable qualification case or a declared non-applicable kind."""

    name: str
    kind: str
    request: dict | None
    expected_status: str | None
    not_applicable: str | None
    why: str
    workdir_files: dict | None = (
        None  # relative path -> JSON object or text, seeded into the fresh workdir
    )


def load_fixtures(directory: str | Path) -> list[Fixture]:
    """Load fixture JSON objects sorted by case name and validate their contract."""
    fixtures: list[Fixture] = []
    for path in Path(directory).glob("*.json"):
        if not path.is_file():
            continue
        data = json.loads(path.read_bytes())
        if not isinstance(data, dict):
            raise ValueError(f"{path}: fixture must be a JSON object")
        kind = data.get("kind")
        if kind not in REQUIRED_KINDS:
            raise ValueError(f"{path}: unknown fixture kind {kind!r}")
        expected = data.get("expected_status")
        not_applicable = data.get("not_applicable")
        if expected is not None and not_applicable is not None:
            raise ValueError(f"{path}: expected_status and not_applicable are mutually exclusive")
        if expected is None and not_applicable is None:
            raise ValueError(f"{path}: expected_status required without not_applicable")
        if expected is not None and expected not in _STATUSES:
            raise ValueError(f"{path}: invalid expected_status {expected!r}")
        request = data.get("request")
        if request is not None and not isinstance(request, dict):
            raise ValueError(f"{path}: request must be an object")
        workdir_files = data.get("workdir_files")
        if workdir_files is not None:
            if not isinstance(workdir_files, dict):
                raise ValueError(
                    f"{path}: workdir_files must be an object of relative path -> content"
                )
            for rel in workdir_files:
                parts = Path(rel).parts
                if (
                    not rel
                    or Path(rel).is_absolute()
                    or Path(rel).root
                    or ".." in parts
                    or rel == "request.json"
                ):
                    raise ValueError(
                        f"{path}: workdir_files path {rel!r} must stay inside the workdir"
                    )
        fixtures.append(
            Fixture(
                name=path.stem,
                kind=kind,
                request=request,
                expected_status=expected,
                not_applicable=not_applicable,
                why=data.get("why") or "",
                workdir_files=workdir_files,
            )
        )
    return sorted(fixtures, key=lambda fixture: fixture.name)


def coverage_problems(fixtures: Iterable[Fixture]) -> list[str]:
    """Report each required kind with neither an applicable nor N/A fixture."""
    covered = {fixture.kind for fixture in fixtures}
    return [
        f"missing required fixture kind: {kind}" for kind in REQUIRED_KINDS if kind not in covered
    ]


@dataclass(frozen=True)
class QualificationReport:
    """Aggregate qualification outcome and its doctrine-compliant exit code."""

    skill: str
    cases: tuple[dict[str, Any], ...]
    false_accepts: int
    false_rejects: int
    errors: int
    coverage_problems: tuple[str, ...]

    @property
    def exit_code(self) -> int:
        """Return RED for incorrect verdicts, UNMEASURED for incomplete evidence."""
        if self.false_accepts or self.false_rejects:
            return 5
        if self.errors or self.coverage_problems or not self.cases:
            return 95
        return 0
