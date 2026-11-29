"""Acceptance contracts and tamper-evident raw verification verdicts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VERDICTS = ("PASS", "FAIL", "ERROR")
SOURCES = ("executed", "llm", "narrative")
_KINDS = {
    "status_in",
    "pass_requires_payload_keys",
    "pass_requires_artifacts",
    "refused_writes_nothing",
    "payload_echoes_request",
}
_MISSING = object()


@dataclass(frozen=True)
class PostconditionResult:
    """Outcome of one independently evaluated acceptance postcondition."""

    id: str
    ok: bool
    detail: str


@dataclass(frozen=True)
class Acceptance:
    """Acceptance definition frozen against the bytes that were loaded."""

    skill: str
    version: str
    postconditions: tuple[dict, ...]
    sha256: str


def load_acceptance(path: str | Path) -> Acceptance:
    """Load and validate an acceptance JSON file, hashing its original bytes."""
    raw = Path(path).read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("acceptance must be a JSON object")
    skill, version = data.get("skill"), data.get("version")
    if not isinstance(skill, str) or not skill.strip():
        raise ValueError("acceptance skill must be a non-blank string")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("acceptance version must be a non-blank string")
    postconditions = data.get("postconditions")
    if not isinstance(postconditions, list):
        raise ValueError("acceptance postconditions must be a list")
    for postcondition in postconditions:
        if not isinstance(postcondition, dict):
            raise ValueError("each postcondition must be an object")
        kind = postcondition.get("kind")
        if kind not in _KINDS:
            raise ValueError(f"unknown postcondition kind: {kind!r}")
        required_fields = {
            "status_in": ("allowed",),
            "pass_requires_payload_keys": ("keys",),
            "payload_echoes_request": ("pairs",),
        }.get(kind, ())
        if set(postcondition) - {"id", "kind", *required_fields}:
            raise ValueError(f"unknown fields for postcondition kind: {kind!r}")
        for field in required_fields:
            if not isinstance(postcondition.get(field), list):
                raise ValueError(f"{kind} {field} must be a list")
        if kind == "status_in" and not all(
            isinstance(status, str) for status in postcondition["allowed"]
        ):
            raise ValueError("status_in allowed must contain only strings")
        if kind == "pass_requires_payload_keys" and not all(
            isinstance(key, str) for key in postcondition["keys"]
        ):
            raise ValueError("pass_requires_payload_keys keys must contain only strings")
        if kind == "payload_echoes_request" and not all(
            isinstance(pair, list)
            and len(pair) == 2
            and all(isinstance(key, str) for key in pair)
            for pair in postcondition["pairs"]
        ):
            raise ValueError("payload_echoes_request pairs must contain two-string lists")
    return Acceptance(
        skill, version, tuple(dict(p) for p in postconditions), hashlib.sha256(raw).hexdigest()
    )


@dataclass(frozen=True)
class RawVerdict:
    """Observed verdict; narrative or unexecuted evidence cannot authorize PASS."""

    verdict: str
    source: str
    skill: str
    skill_status: str | None
    checker_version: str
    acceptance_sha256: str
    inputs_sha256: str
    postconditions: tuple[PostconditionResult, ...]
    raw_output: str
    executed: bool
    fresh_workdir: str | None
    reasons: tuple[str, ...]
    # One of core.envelope.FAILURE_CLASSES; None when the child produced no classification.
    failure_class: str | None = None

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise ValueError(f"invalid verdict: {self.verdict!r}")
        if self.source not in SOURCES:
            raise ValueError(f"invalid verdict source: {self.source!r}")
        object.__setattr__(self, "postconditions", tuple(self.postconditions))
        if type(self.executed) is not bool:
            raise TypeError("executed must be a boolean")
        if any(type(result.ok) is not bool for result in self.postconditions):
            raise TypeError("postcondition ok must be a boolean")
        object.__setattr__(self, "reasons", tuple(self.reasons))
        object.__setattr__(self, "raw_output", self.raw_output[:20000])
        if self.verdict == "PASS" and (
            not self.executed
            or self.source != "executed"
            or not self.postconditions
            or any(not result.ok for result in self.postconditions)
        ):
            raise ValueError("PASS requires executed evidence and successful postconditions")

    def authorizes(self) -> bool:
        """True only for an executed, fully verified run whose skill itself reported PASS.

        A correctly verified UNMEASURED/REFUSED/RED run passes verification but authorizes nothing.
        """
        return (
            self.verdict == "PASS"
            and self.source == "executed"
            and self.executed
            and self.skill_status == "PASS"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe representation containing every verdict field."""
        return {
            "verdict": self.verdict,
            "source": self.source,
            "skill": self.skill,
            "skill_status": self.skill_status,
            "checker_version": self.checker_version,
            "acceptance_sha256": self.acceptance_sha256,
            "inputs_sha256": self.inputs_sha256,
            "postconditions": [
                {"id": p.id, "ok": p.ok, "detail": p.detail} for p in self.postconditions
            ],
            "raw_output": self.raw_output,
            "executed": self.executed,
            "fresh_workdir": self.fresh_workdir,
            "reasons": list(self.reasons),
            "failure_class": self.failure_class,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RawVerdict:
        """Reconstruct a verdict from :meth:`to_dict` output."""
        values = dict(data)
        values["postconditions"] = tuple(
            PostconditionResult(**item) for item in values["postconditions"]
        )
        values["reasons"] = tuple(values["reasons"])
        return cls(**values)


def _dig(value: Any, dotted: str) -> Any:
    current = value
    for part in dotted.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return _MISSING
        current = current[part]
    return current


def _artifact_problems(artifacts: list[dict], workdir: str | Path) -> list[str]:
    if not artifacts:
        return ["PASS produced no artifacts"]
    root = Path(workdir).resolve()
    problems: list[str] = []
    for index, ref in enumerate(artifacts):
        try:
            supplied = Path(ref["path"])
            path = (supplied if supplied.is_absolute() else root / supplied).resolve()
            path.relative_to(root)
            if not path.is_file():
                problems.append(f"artifact {index} is missing: {ref['path']}")
            elif (
                ref.get("sha256") and hashlib.sha256(path.read_bytes()).hexdigest() != ref["sha256"]
            ):
                problems.append(f"artifact {index} sha256 mismatch: {ref['path']}")
        except (KeyError, OSError, TypeError, ValueError) as exc:
            problems.append(f"artifact {index} invalid: {exc}")
    return problems


def evaluate_postconditions(
    acceptance: Acceptance,
    *,
    request: dict,
    status: str | None,
    payload: dict | None,
    artifacts: list[dict],
    workdir: str | Path,
) -> tuple[PostconditionResult, ...]:
    """Purely evaluate all postconditions against one observed skill result."""
    results: list[PostconditionResult] = []
    for spec in acceptance.postconditions:
        kind = spec["kind"]
        try:
            if kind == "status_in":
                allowed = spec.get("allowed", [])
                ok = status in allowed
                detail = f"status {status!r}; allowed {allowed!r}"
            elif (
                status != "PASS"
                and kind.startswith("pass_requires_")
                or status != "PASS"
                and kind == "payload_echoes_request"
            ):
                ok, detail = True, f"not applicable for status {status!r}"
            elif kind == "pass_requires_payload_keys":
                keys = spec.get("keys", [])
                missing = [
                    key for key in keys if not isinstance(payload, Mapping) or key not in payload
                ]
                ok = not missing
                detail = "all required payload keys present" if ok else f"missing keys: {missing!r}"
            elif kind == "pass_requires_artifacts":
                problems = _artifact_problems(artifacts, workdir)
                ok = not problems
                detail = "artifacts present and valid" if ok else "; ".join(problems)
            elif kind == "refused_writes_nothing":
                if status not in ("REFUSED", "RED", "UNMEASURED"):
                    ok, detail = True, f"not applicable for status {status!r}"
                else:
                    directory = Path(workdir) / "artifacts"
                    files = (
                        [p for p in directory.rglob("*") if p.is_file()]
                        if directory.exists()
                        else []
                    )
                    ok = not files
                    detail = (
                        "artifacts directory has no files"
                        if ok
                        else f"unexpected files: {len(files)}"
                    )
            elif kind == "payload_echoes_request":
                mismatches = []
                for payload_key, request_key in spec.get("pairs", []):
                    left, right = _dig(payload, payload_key), _dig(request, request_key)
                    if left is _MISSING or right is _MISSING or left != right:
                        mismatches.append(f"{payload_key} != {request_key}")
                ok = not mismatches
                detail = "payload echoes request" if ok else "; ".join(mismatches)
            else:
                ok, detail = False, f"unknown postcondition kind: {kind!r}"
        except Exception as exc:  # A broken check is evidence of failure, never a pass.
            ok, detail = False, f"{type(exc).__name__}: {exc}"
        results.append(PostconditionResult(str(spec.get("id", kind)), ok, detail))
    return tuple(results)
