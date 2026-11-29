"""Unit tests for result envelopes and run event logs."""

from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import unittest
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from foundationskills.core.artifacts import ArtifactRef
from foundationskills.core.contract import Finding, Severity, SkillResult
from foundationskills.core.envelope import (
    ENVELOPE_SCHEMA,
    FAILURE_CLASSES,
    MAX_INLINE_CHARS,
    RunEventLog,
    build_envelope,
    classify_failure,
    validate_envelope,
)
from foundationskills.core.status import Status


class EnvelopeTests(unittest.TestCase):
    """Exercise classification, envelope construction, and validation."""

    @staticmethod
    def make_result(
        status: Status,
        *,
        payload: dict[str, Any] | None = None,
        artifacts: tuple[ArtifactRef, ...] = (),
        findings: tuple[Finding, ...] = (),
        refusal: str | None = None,
    ) -> SkillResult:
        if status is Status.REFUSED and refusal is None:
            refusal = "missing required input"
        return SkillResult(
            status=status,
            payload={} if payload is None else payload,
            artifacts=artifacts,
            findings=findings,
            refusal=refusal,
        )

    def test_every_failure_class_and_flag_precedence(self) -> None:
        schema_finding = Finding("FSK-SCHEMA", Severity.BLOCK, "bad input", {"category": "schema"})
        cases = {
            "none": (self.make_result(Status.PASS), {}),
            "refusal": (self.make_result(Status.REFUSED, refusal="missing model weights"), {}),
            "validation_failure": (
                self.make_result(
                    Status.REFUSED,
                    findings=(schema_finding,),
                    refusal="invalid schema: malformed request",
                ),
                {},
            ),
            "timeout": (self.make_result(Status.UNMEASURED), {"timed_out": True}),
            "unavailable_dependency": (
                self.make_result(Status.UNMEASURED),
                {"dependency_missing": True},
            ),
            "malformed_output": (self.make_result(Status.RED), {"malformed_output": True}),
            "verifier_error": (self.make_result(Status.UNMEASURED), {"verifier_error": True}),
            "budget_exhausted": (self.make_result(Status.RED), {"budget_exhausted": True}),
            "check_failed": (self.make_result(Status.RED), {}),
            "unmeasured": (self.make_result(Status.UNMEASURED), {}),
        }
        self.assertEqual(set(cases), set(FAILURE_CLASSES))
        for expected, (result, flags) in cases.items():
            with self.subTest(expected=expected):
                self.assertEqual(classify_failure(result, **flags), expected)
        result = self.make_result(Status.RED)
        self.assertEqual(
            classify_failure(result, timed_out=True, verifier_error=True),
            "verifier_error",
        )

    def test_refusal_validation_requires_category_and_refusal_wording(self) -> None:
        finding = Finding("FSK-INPUT", Severity.BLOCK, "bad", {"category": "input"})
        without_wording = self.make_result(
            Status.REFUSED, findings=(finding,), refusal="required input is absent"
        )
        self.assertEqual(classify_failure(without_wording), "refusal")
        without_category = self.make_result(Status.REFUSED, refusal="invalid input")
        self.assertEqual(classify_failure(without_category), "refusal")

    def test_pass_with_any_failure_flag_is_a_contradiction(self) -> None:
        flags = (
            "timed_out",
            "verifier_error",
            "budget_exhausted",
            "dependency_missing",
            "malformed_output",
        )
        for flag in flags:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                classify_failure(self.make_result(Status.PASS), **{flag: True})

    def test_exit_codes_are_preserved_for_all_statuses(self) -> None:
        expected = {
            Status.PASS: 0,
            Status.RED: 5,
            Status.UNMEASURED: 95,
            Status.REFUSED: 96,
        }
        for status, exit_code in expected.items():
            with self.subTest(status=status):
                result = self.make_result(status)
                envelope = build_envelope(result, skill="demo", run_id="run-1")
                self.assertEqual(envelope["schema"], ENVELOPE_SCHEMA)
                self.assertEqual(envelope["status"], status.value)
                self.assertEqual(envelope["exit_code"], exit_code)
                self.assertEqual(envelope["exit_code"], result.exit_code)

    def test_large_payload_and_finding_strings_are_bounded(self) -> None:
        size = MAX_INLINE_CHARS + 137
        payload = {
            "large": "x" * size,
            "nested": [{"large": "y" * (MAX_INLINE_CHARS + 1)}],
            "path": Path("artifact.txt"),
        }
        finding = Finding("FSK-WARN", Severity.WARN, "m" * size)
        envelope = build_envelope(
            self.make_result(Status.PASS, payload=payload, findings=(finding,)),
            skill="demo",
            run_id="run-large",
        )
        truncated = envelope["payload"]["large"]
        self.assertEqual(
            truncated,
            {
                "truncated": True,
                "chars": size,
                "sha256": hashlib.sha256(("x" * size).encode("utf-8")).hexdigest(),
            },
        )
        self.assertEqual(len(envelope["findings"][0]["message"]), MAX_INLINE_CHARS)

        def strings(value: Any) -> Iterator[str]:
            if isinstance(value, str):
                yield value
            elif isinstance(value, dict):
                for key, item in value.items():
                    yield from strings(key)
                    yield from strings(item)
            elif isinstance(value, list):
                for item in value:
                    yield from strings(item)

        self.assertTrue(all(len(text) <= MAX_INLINE_CHARS for text in strings(envelope)))
        self.assertEqual(validate_envelope(envelope), [])
        json.dumps(envelope)

    def test_artifacts_are_referenced_not_inlined(self) -> None:
        secret = "artifact contents must never be copied into the envelope"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.txt"
            path.write_text(secret, encoding="utf-8")
            artifact = ArtifactRef(type="text", id="artifact-1", path=str(path), sha256="a" * 64)
            envelope = build_envelope(
                self.make_result(Status.RED, artifacts=(artifact,)),
                skill="demo",
                run_id="run-artifact",
            )
        self.assertEqual(
            envelope["artifacts"],
            [{"path": str(path), "sha256": "a" * 64, "type": "text"}],
        )
        self.assertNotIn(secret, json.dumps(envelope))

    def test_validate_catches_tampering_and_build_rejects_bad_classes(self) -> None:
        envelope = build_envelope(self.make_result(Status.PASS), skill="demo", run_id="run-valid")
        self.assertEqual(validate_envelope(envelope), [])
        tampered = copy.deepcopy(envelope)
        tampered["exit_code"] = 5
        problems = validate_envelope(tampered)
        self.assertTrue(any("exit_code" in problem for problem in problems))
        tampered["payload"]["long"] = "z" * (MAX_INLINE_CHARS + 1)
        self.assertTrue(any("exceeds" in problem for problem in validate_envelope(tampered)))
        with self.assertRaises(ValueError):
            build_envelope(
                self.make_result(Status.PASS),
                skill="demo",
                run_id="run",
                failure_class="not-a-class",
            )
        with self.assertRaises(ValueError):
            build_envelope(
                self.make_result(Status.RED),
                skill="demo",
                run_id="run",
                failure_class="none",
            )


class RunEventLogTests(unittest.TestCase):
    """Exercise durable event reconstruction and causal parent chains."""

    def test_append_parent_chain_and_fresh_reconstruction(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            log = RunEventLog(path)
            first = log.append("start", {"run_id": "run-1"})
            second = log.append("check", {"n": 2}, parent=first)
            third = log.append("other", {"n": 3}, parent=first)
            fourth = log.append("finish", {"n": 4}, parent=second)
            self.assertEqual((first, second, third, fourth), (1, 2, 3, 4))
            events = log.events()
            self.assertEqual(len(events), 4)
            self.assertTrue(
                all(
                    set(event) == {"run_id", "seq", "parent", "kind", "at", "data"}
                    for event in events
                )
            )
            expected = [first, second, fourth]
            self.assertEqual([event["seq"] for event in log.chain(fourth)], expected)
            fresh = RunEventLog(path)
            self.assertEqual(fresh.chain(fourth), log.chain(fourth))
            with self.assertRaises(ValueError):
                fresh.append("orphan", {}, parent=999)
            with path.open("a", encoding="utf-8") as handle:
                handle.write("{unparseable-final-line")
            self.assertEqual(len(RunEventLog(path).events()), 4)

    def test_chain_rejects_a_dangling_parent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "dangling.jsonl"
            event = {
                "run_id": "run-1",
                "seq": 1,
                "parent": 99,
                "kind": "check",
                "at": "now",
                "data": {},
            }
            path.write_text(json.dumps(event) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                RunEventLog(path).chain(1)


if __name__ == "__main__":
    unittest.main()
