"""FSK-platform-08 inc. 1: pre-registered paired release gate (frozen manifest, per-case flips,
protected/incident regressions and false activations block regardless of aggregate gain)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from statistics import fmean, pstdev

from foundationskills.agent.admit import paired_signflip_p

MANIFEST_SCHEMA = "fskills.release_manifest/1"


def _digest(value: object) -> str:
    canonical = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def fingerprint(case_input: object) -> str:
    return _digest(case_input)


def freeze_manifest(cases: list[dict], *, min_reps: int = 3, alpha: float = 0.05) -> dict:
    if min_reps < 1 or not 0 < alpha < 1:
        raise ValueError("min_reps must be positive and alpha must be in (0, 1)")
    ids = [case.get("id") for case in cases]
    if any(not isinstance(case_id, str) or not case_id for case_id in ids):
        raise ValueError("case ids must be non-empty strings")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate case id")
    frozen = [
        {
            "id": case["id"],
            "fingerprint": fingerprint(case.get("input")),
            "protected": case.get("protected", False),
            "holdout": case.get("holdout", False),
            "expect_activation": case.get("expect_activation"),
        }
        for case in sorted(cases, key=lambda case: case["id"])
    ]
    manifest = {"schema": MANIFEST_SCHEMA, "min_reps": min_reps, "alpha": alpha, "cases": frozen}
    manifest["sha256"] = _digest(manifest)
    return manifest


def verify_manifest(manifest: dict) -> list[str]:
    if not isinstance(manifest, dict):
        return ["manifest is not an object"]
    problems: list[str] = []
    reps, alpha, cases = manifest.get("min_reps"), manifest.get("alpha"), manifest.get("cases")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        problems.append("invalid schema")
    if not isinstance(reps, int) or isinstance(reps, bool) or reps < 1:
        problems.append("invalid min_reps")
    if not isinstance(alpha, (int, float)) or isinstance(alpha, bool) or not 0 < alpha < 1:
        problems.append("invalid alpha")
    if not isinstance(cases, list):
        problems.append("invalid cases")
        cases = []
    ids: list[str] = []
    for case in cases:
        valid = isinstance(case, dict) and {
            "id",
            "fingerprint",
            "protected",
            "holdout",
            "expect_activation",
        }.issubset(case)
        if valid:
            valid = (
                isinstance(case["id"], str)
                and bool(case["id"])
                and isinstance(case["fingerprint"], str)
                and isinstance(case["protected"], bool)
                and isinstance(case["holdout"], bool)
                and (
                    case["expect_activation"] is None or isinstance(case["expect_activation"], bool)
                )
            )
        if not valid:
            problems.append("invalid case fields")
        else:
            ids.append(case["id"])
    if len(set(ids)) != len(ids):
        problems.append("duplicate case id")
    try:
        payload = {key: value for key, value in manifest.items() if key != "sha256"}
        digest = _digest(payload)
    except (TypeError, ValueError):
        problems.append("manifest is not canonicalizable")
    else:
        if not isinstance(manifest.get("sha256"), str) or digest != manifest.get("sha256"):
            problems.append("sha256 mismatch")
    return problems


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    arm: str
    rep: int
    fingerprint: str
    passed: bool | None
    activated: bool | None
    raw_verdict: dict

    def __post_init__(self) -> None:
        if self.arm not in ("old", "new"):
            raise ValueError("arm must be 'old' or 'new'")
        if self.rep < 0:
            raise ValueError("rep must be non-negative")


def _stats(pairs: list[tuple[float, float]]) -> dict:
    if not pairs:
        return {"mean_old": None, "mean_new": None, "gain": None, "p": None, "n": 0}
    gain, p_value = paired_signflip_p(pairs)
    return {
        "mean_old": fmean(pair[0] for pair in pairs),
        "mean_new": fmean(pair[1] for pair in pairs),
        "gain": gain,
        "p": p_value,
        "n": len(pairs),
    }


def evaluate_release(
    manifest: dict, results: list[CaseResult], *, incidents: tuple[str, ...] = ()
) -> dict:
    report: dict = {
        "verdict": "PASS",
        "exit_code": 0,
        "reasons": [],
        "refusals": [],
        "unmeasured": [],
        "flips": [],
        "missed_activations": [],
        "development": {},
        "holdout": {},
        "rep_spread": {"old": 0.0, "new": 0.0},
        "incidents": list(incidents),
        "manifest_sha256": manifest.get("sha256") if isinstance(manifest, dict) else None,
        "raw_verdicts": [
            {"case_id": r.case_id, "arm": r.arm, "rep": r.rep, "raw_verdict": r.raw_verdict}
            for r in results
        ],
    }
    problems = verify_manifest(manifest)
    if problems:
        report.update(verdict="REFUSED", exit_code=96, reasons=problems, refusals=problems)
        return report
    cases = manifest["cases"]
    by_id = {case["id"]: case for case in cases}
    seen: set[tuple[str, str, int]] = set()
    for result in results:
        key = (result.case_id, result.arm, result.rep)
        if result.case_id not in by_id:
            report["refusals"].append(f"unregistered case: {result.case_id}")
        elif result.fingerprint != by_id[result.case_id]["fingerprint"]:
            report["refusals"].append(f"fingerprint mismatch: {result.case_id}")
        if key in seen:
            report["refusals"].append(
                f"duplicate result: {result.case_id}/{result.arm}/{result.rep}"
            )
        seen.add(key)
    for incident in incidents:
        if incident not in by_id:
            report["refusals"].append(f"unknown incident: {incident}")
    if report["refusals"]:
        report.update(verdict="REFUSED", exit_code=96, reasons=list(report["refusals"]))
        return report
    graded: dict[tuple[str, str], list[bool]] = {}
    for result in results:
        if result.passed is not None:
            graded.setdefault((result.case_id, result.arm), []).append(result.passed)
    rates = {key: fmean(values) for key, values in graded.items()}
    unmeasured, measured, reasons, flips, missed = [], [], [], [], []
    protected = {case["id"] for case in cases if case["protected"]} | set(incidents)
    for case in cases:
        case_id = case["id"]
        old_key, new_key = (case_id, "old"), (case_id, "new")
        enough = [len(graded.get(key, [])) >= manifest["min_reps"] for key in (old_key, new_key)]
        (measured if all(enough) else unmeasured).append(case_id)
        if old_key in rates and new_key in rates:
            old_rate, new_rate = rates[old_key], rates[new_key]
            kind = (
                "regression"
                if old_rate >= 0.5 > new_rate
                else "fix"
                if old_rate < 0.5 <= new_rate
                else None
            )
            if kind:
                flips.append(
                    {"id": case_id, "kind": kind, "old_rate": old_rate, "new_rate": new_rate}
                )
            if case_id in protected and new_rate < old_rate:
                reasons.append(f"protected regression: {case_id}")
        new_results = [r for r in results if r.case_id == case_id and r.arm == "new"]
        activated = any(r.activated is True for r in new_results)
        if (
            case["expect_activation"] is not None
            and not activated
            and any(r.activated is None for r in new_results)
            and case_id not in unmeasured
        ):
            unmeasured.append(case_id)  # declared activation expectation, but no telemetry
        if case["expect_activation"] is False and activated:
            reasons.append(f"false activation: {case_id}")
        if case["expect_activation"] is True and not activated:
            missed.append(case_id)
    dev_pairs = [
        (rates[(case_id, "old")], rates[(case_id, "new")])
        for case_id in measured
        if not by_id[case_id]["holdout"]
    ]
    hold_pairs = [
        (rates[(case_id, "old")], rates[(case_id, "new")])
        for case_id in measured
        if by_id[case_id]["holdout"]
    ]
    development, holdout = _stats(dev_pairs), _stats(hold_pairs)
    spread = {}
    for arm in ("old", "new"):
        per_rep: dict[int, list[bool]] = {}
        for result in results:
            if (
                result.arm == arm
                and result.passed is not None
                and not by_id[result.case_id]["holdout"]
            ):
                per_rep.setdefault(result.rep, []).append(result.passed)
        aggregates = [fmean(values) for _, values in sorted(per_rep.items())]
        spread[arm] = pstdev(aggregates) if aggregates else 0.0
    if reasons:
        verdict, exit_code = "RED", 5
    elif unmeasured:
        verdict, exit_code = "UNMEASURED", 95
        reasons = [
            f"insufficient graded reps or activation telemetry: {case_id}" for case_id in unmeasured
        ]
    else:
        if not dev_pairs or not (development["gain"] > 0 and development["p"] < manifest["alpha"]):
            reasons.append("no significant development gain")
        if any(case["holdout"] for case in cases) and holdout["gain"] < 0:
            reasons.append("holdout regressed")
        verdict, exit_code = ("RED", 5) if reasons else ("PASS", 0)
    report.update(
        verdict=verdict,
        exit_code=exit_code,
        reasons=reasons,
        unmeasured=unmeasured,
        flips=flips,
        missed_activations=missed,
        development=development,
        holdout=holdout,
        rep_spread=spread,
    )
    return report
