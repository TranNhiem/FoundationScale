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
        fixtures.append(
            Fixture(
                name=path.stem,
                kind=kind,
                request=request,
                expected_status=expected,
                not_applicable=not_applicable,
                why=data.get("why") or "",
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
        if self.errors or self.coverage_problems:
            return 95
        return 0
