"""FSK-platform-08 inc. 2: behaviour-eval reports -> paired release gate -> promotion,
quarantine or held records."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from foundationskills.agent.release_gate import (
    CaseResult,
    evaluate_release,
    fingerprint,
    freeze_manifest,
)
from foundationskills.agent.skill_impact import REPORT_SCHEMA


class BridgeRefused(ValueError):
    """The reports cannot safely be bridged to the release gate."""


def case_input(call: dict[str, Any]) -> dict[str, Any]:
    return {
        "package": call["package"],
        "case_id": call["case_id"],
        "item_texts": list(call["item_texts"]),
    }


_CALL_KEYS = (
    "arm",
    "package",
    "case_id",
    "severity",
    "rep",
    "measured",
    "items_met",
    "items_graded",
    "item_texts",
    "error",
)


def _require_schema(report: dict[str, Any]) -> None:
    if not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA:
        raise BridgeRefused("behaviour-eval report has the wrong schema")
    calls = report.get("calls")
    if not isinstance(calls, list) or not all(
        isinstance(c, dict) and all(k in c for k in _CALL_KEYS) for c in calls
    ):
        raise BridgeRefused(f"report calls must be a list of objects with keys {_CALL_KEYS}")


def manifest_from_report(
    report: dict[str, Any],
    *,
    package: str,
    protected_ids: Iterable[str] = (),
    holdout_ids: Iterable[str] = (),
    min_reps: int = 3,
    alpha: float = 0.05,
) -> dict[str, Any]:
    _require_schema(report)
    protected_set = frozenset(protected_ids)
    holdout_set = frozenset(holdout_ids)
    first_calls: dict[str, dict[str, Any]] = {}
    for call in report["calls"]:
        if call["package"] != package:
            continue
        case_id = call["case_id"]
        first = first_calls.get(case_id)
        if first is None:
            first_calls[case_id] = call
        elif call["item_texts"] != first["item_texts"]:
            raise BridgeRefused(f"case {case_id!r} has inconsistent item_texts")
    if not first_calls:
        raise BridgeRefused(f"no calls for package {package!r}")
    unknown = (protected_set | holdout_set) - first_calls.keys()
    if unknown:
        raise BridgeRefused(f"protected/holdout ids are not package cases: {sorted(unknown)}")
    cases = []
    for case_id, call in first_calls.items():
        cases.append(
            {
                "id": case_id,
                "input": case_input(call),
                "protected": call["severity"] in {"critical", "high"} or case_id in protected_set,
                "holdout": case_id in holdout_set,
                "expect_activation": None,
            }
        )
    return freeze_manifest(cases, min_reps=min_reps, alpha=alpha)


def _passed(call: dict[str, Any]) -> bool | None:
    if not call["measured"] or call["items_graded"] <= 0 or call["error"]:
        return None
    return call["items_met"] == call["items_graded"]


def results_from_reports(
    old_report: dict[str, Any],
    new_report: dict[str, Any],
    *,
    package: str,
    arm: str = "with_skill",
) -> list[CaseResult]:
    _require_schema(old_report)
    _require_schema(new_report)
    if old_report.get("skill_md_override"):
        raise BridgeRefused("the incumbent report must measure published skill text")

    def selected(report: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            call for call in report["calls"] if call["package"] == package and call["arm"] == arm
        ]

    old_calls = selected(old_report)
    new_calls = selected(new_report)
    old_texts = {call["case_id"]: call["item_texts"] for call in old_calls}
    for call in new_calls:
        case_id = call["case_id"]
        if case_id in old_texts and call["item_texts"] != old_texts[case_id]:
            raise BridgeRefused(f"case {case_id!r} differs between frozen reports")

    results = []
    for label, calls in (("old", old_calls), ("new", new_calls)):
        for call in calls:
            raw_verdict = {
                "report": label,
                "arm": arm,
                "rep": call["rep"],
                "measured": call["measured"],
                "items_met": call["items_met"],
                "items_graded": call["items_graded"],
                "error": call["error"],
            }
            results.append(
                CaseResult(
                    case_id=call["case_id"],
                    arm=label,
                    rep=call["rep"],
                    fingerprint=fingerprint(case_input(call)),
                    passed=_passed(call),
                    activated=None,
                    raw_verdict=raw_verdict,
                )
            )
    return results


def gate_reports(
    old_report: dict[str, Any],
    new_report: dict[str, Any],
    *,
    package: str,
    incidents: Iterable[Any] = (),
    **manifest_kwargs: Any,
) -> dict[str, Any]:
    manifest = manifest_from_report(old_report, package=package, **manifest_kwargs)
    results = results_from_reports(old_report, new_report, package=package)
    gate = dict(evaluate_release(manifest, results, incidents=incidents))
    gate["package"] = package
    return gate


def write_gate_record(
    gate: dict[str, Any],
    out_dir: Path,
    *,
    package: str,
    candidate_sha256: str,
    incumbent_sha256: str,
) -> Path:
    if re.fullmatch(r"[A-Za-z0-9_.-]+", package) is None or package in {".", ".."}:
        raise BridgeRefused(f"package name is not a safe file-name component: {package!r}")
    for digest in (candidate_sha256, incumbent_sha256):
        if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise BridgeRefused("candidate and incumbent digests must be lowercase sha256")
    verdict = gate["verdict"]
    if verdict == "PASS":
        kind = "promotion"
    elif verdict == "RED":
        kind = "quarantine"
    elif verdict in {"UNMEASURED", "REFUSED"}:
        kind = "held"
    else:
        raise BridgeRefused(f"unknown gate verdict: {verdict!r}")
    record = {
        "kind": kind,
        "package": package,
        "candidate_sha256": candidate_sha256,
        "rollback_to": incumbent_sha256,
        "manifest_sha256": gate["manifest_sha256"],
        "gate_exit_code": gate["exit_code"],
    }
    if kind != "promotion":
        record["reasons"] = gate["reasons"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{kind}_{package}_{candidate_sha256[:8]}.json"
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)
    return path
