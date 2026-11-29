"""Stable result envelopes and append-only run event logs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from foundationskills.core.contract import SkillResult
from foundationskills.core.status import Status

ENVELOPE_SCHEMA = "fskills.envelope/1"
MAX_INLINE_CHARS = 4000
FAILURE_CLASSES = (
    "none",
    "refusal",
    "validation_failure",
    "timeout",
    "unavailable_dependency",
    "malformed_output",
    "verifier_error",
    "budget_exhausted",
    "check_failed",
    "unmeasured",
)


def classify_failure(
    result: SkillResult,
    *,
    timed_out: bool = False,
    verifier_error: bool = False,
    budget_exhausted: bool = False,
    dependency_missing: bool = False,
    malformed_output: bool = False,
) -> str:
    """Classify a result, giving explicit operational flags precedence."""
    flags = (verifier_error, timed_out, budget_exhausted, dependency_missing, malformed_output)
    if result.status is Status.PASS and any(flags):
        raise ValueError("a PASS result cannot carry a failure flag")
    ordered = (
        (verifier_error, "verifier_error"),
        (timed_out, "timeout"),
        (budget_exhausted, "budget_exhausted"),
        (dependency_missing, "unavailable_dependency"),
        (malformed_output, "malformed_output"),
    )
    for enabled, name in ordered:
        if enabled:
            return name
    if result.status is Status.REFUSED:
        categorized = any(
            str(finding.evidence.get("category", "")).lower() in {"schema", "input"}
            for finding in result.findings
        )
        refusal = (result.refusal or "").lower()
        if categorized and any(word in refusal for word in ("schema", "invalid", "malformed")):
            return "validation_failure"
        return "refusal"
    return {
        Status.PASS: "none",
        Status.RED: "check_failed",
        Status.UNMEASURED: "unmeasured",
    }[result.status]


def _bounded(text: str) -> str:
    return text if len(text) <= MAX_INLINE_CHARS else text[:MAX_INLINE_CHARS]


def _json_safe(value: Any) -> Any:
    if isinstance(value, Enum):
        return _json_safe(value.value)
    if isinstance(value, str):
        if len(value) <= MAX_INLINE_CHARS:
            return value
        return {
            "truncated": True,
            "chars": len(value),
            "sha256": hashlib.sha256(value.encode("utf-8")).hexdigest(),
        }
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, Mapping):
        return {_bounded(str(key)): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return [_json_safe(item) for item in sorted(value, key=repr)]
    if isinstance(value, Path):
        return _json_safe(str(value))
    return _json_safe(str(value))


def build_envelope(
    result: SkillResult,
    *,
    skill: str,
    run_id: str,
    failure_class: str | None = None,
    events_ref: str | None = None,
) -> dict:
    """Build a JSON-safe envelope containing artifact references, never contents."""
    chosen = classify_failure(result) if failure_class is None else failure_class
    if chosen not in FAILURE_CLASSES:
        raise ValueError(f"unknown failure_class: {chosen!r}")
    if (result.status is Status.PASS) != (chosen == "none"):
        raise ValueError("failure_class must be 'none' exactly when status is PASS")
    findings = [
        {
            "rule_id": finding.rule_id,
            "severity": finding.severity.value,
            "message": _bounded(finding.message),
        }
        for finding in result.findings
    ]
    artifacts = [
        {"path": artifact.path, "sha256": artifact.sha256, "type": artifact.type}
        for artifact in result.artifacts
    ]
    return {
        "schema": ENVELOPE_SCHEMA,
        "skill": skill,
        "run_id": run_id,
        "status": result.status.value,
        "exit_code": result.exit_code,
        "failure_class": chosen,
        "refusal": None if result.refusal is None else _bounded(result.refusal),
        "findings": findings,
        "artifacts": artifacts,
        "payload": _json_safe(result.payload),
        "events_ref": events_ref,
    }


def validate_envelope(env: dict) -> list[str]:
    """Return structural and consistency problems; an empty list means valid."""
    if not isinstance(env, dict):
        return ["envelope must be an object"]
    problems: list[str] = []
    required = (
        "schema",
        "skill",
        "run_id",
        "status",
        "exit_code",
        "failure_class",
        "refusal",
        "findings",
        "artifacts",
        "payload",
        "events_ref",
    )
    for key in required:
        if key not in env:
            problems.append(f"missing required key: {key}")
    if "schema" in env and env["schema"] != ENVELOPE_SCHEMA:
        problems.append(f"invalid schema: {env['schema']!r}")
    status: Status | None = None
    try:
        status = Status(env.get("status"))
    except (TypeError, ValueError):
        problems.append(f"invalid status: {env.get('status')!r}")
    else:
        if env.get("exit_code") != status.exit_code:
            problems.append(
                f"exit_code {env.get('exit_code')!r} does not match {status.value} "
                f"exit code {status.exit_code}"
            )
    failure_class = env.get("failure_class")
    if failure_class not in FAILURE_CLASSES:
        problems.append(f"invalid failure_class: {failure_class!r}")
    elif status is not None:
        if status is Status.PASS and failure_class != "none":
            problems.append("PASS requires failure_class 'none'")
        elif status is not Status.PASS and failure_class == "none":
            problems.append("non-PASS status requires a non-'none' failure_class")

    def visit(value: Any, where: str) -> None:
        if isinstance(value, str):
            if len(value) > MAX_INLINE_CHARS:
                problems.append(f"string at {where} exceeds {MAX_INLINE_CHARS} characters")
        elif isinstance(value, Mapping):
            for key, item in value.items():
                visit(key, f"{where}.<key>")
                visit(item, f"{where}.{key}")
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                visit(item, f"{where}[{index}]")

    visit(env, "$")
    return problems


class RunEventLog:
    """An append-only JSONL event log whose parent links form causal chains."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.RLock()

    def append(self, kind: str, data: dict[str, Any], *, parent: int | None = None) -> int:
        """Append and durably flush one event, returning its sequence number."""
        with self._lock:
            existing = self.events()
            sequences = {event["seq"] for event in existing}
            if parent is not None and parent not in sequences:
                raise ValueError(f"parent sequence does not exist: {parent!r}")
            seq = max(sequences, default=0) + 1
            run_id = str(
                (existing[0].get("run_id") if existing else None)
                or data.get("run_id")
                or self.path.stem
            )
            event = {
                "run_id": run_id,
                "seq": seq,
                "parent": parent,
                "kind": kind,
                "at": datetime.now(timezone.utc).isoformat(),
                "data": data,
            }
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            with os.fdopen(fd, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            return seq

    def events(self) -> list[dict[str, Any]]:
        """Read events, tolerating only an unparseable final line."""
        if not self.path.exists():
            return []
        text = self.path.read_text(encoding="utf-8")
        lines = text.splitlines()
        parsed: list[dict[str, Any]] = []
        for index, line in enumerate(lines):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                if index == len(lines) - 1 and not text.endswith("\n"):
                    break
                raise
            if not isinstance(event, dict):
                raise ValueError(f"event line {index + 1} is not an object")
            parsed.append(event)
        return parsed

    def chain(self, seq: int) -> list[dict[str, Any]]:
        """Return the root-to-seq chain, raising for missing or dangling links."""
        by_seq = {event.get("seq"): event for event in self.events()}
        if seq not in by_seq:
            raise KeyError(f"unknown event sequence: {seq!r}")
        chain: list[dict[str, Any]] = []
        seen: set[int] = set()
        current: int | None = seq
        while current is not None:
            if current in seen:
                raise ValueError(f"cycle in event parent chain at {current}")
            seen.add(current)
            event = by_seq.get(current)
            if event is None:
                raise ValueError(f"dangling parent sequence: {current!r}")
            chain.append(event)
            current = event.get("parent")
        chain.reverse()
        return chain
