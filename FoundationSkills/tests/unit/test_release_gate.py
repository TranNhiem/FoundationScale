from __future__ import annotations

from dataclasses import replace

import pytest
from foundationskills.agent.release_gate import (
    CaseResult,
    evaluate_release,
    freeze_manifest,
)


def _dataset() -> tuple[dict, list[CaseResult]]:
    cases = [{"id": f"dev-{i}", "input": {"i": i}} for i in range(8)]
    cases += [{"id": f"hold-{i}", "input": {"h": i}, "holdout": True} for i in range(2)]
    cases[0]["protected"] = True
    cases[1]["expect_activation"] = False
    manifest = freeze_manifest(cases)
    fingerprints = {case["id"]: case["fingerprint"] for case in manifest["cases"]}
    results = []
    for case in cases:
        for arm in ("old", "new"):
            for rep in range(3):
                results.append(
                    CaseResult(
                        case_id=case["id"],
                        arm=arm,
                        rep=rep,
                        fingerprint=fingerprints[case["id"]],
                        passed=arm == "new" or case.get("holdout", False),
                        activated=False if "expect_activation" in case else None,
                        raw_verdict={"case": case["id"], "arm": arm, "rep": rep},
                    )
                )
    return manifest, results


def _set_passed(results: list[CaseResult], case_id: str, arm: str, value: bool) -> None:
    for index, result in enumerate(results):
        if result.case_id == case_id and result.arm == arm:
            results[index] = replace(result, passed=value)


def test_clean_improvement_passes_with_flips_and_raw_verdicts() -> None:
    manifest, results = _dataset()
    report = evaluate_release(manifest, results)
    assert report["verdict"] == "PASS"
    assert report["exit_code"] == 0
    assert len(report["flips"]) == 8
    assert {flip["kind"] for flip in report["flips"]} == {"fix"}
    assert len(report["raw_verdicts"]) == len(results)
    assert report["raw_verdicts"][0]["raw_verdict"] == results[0].raw_verdict


def test_protected_regression_blocks_despite_aggregate_improvement() -> None:
    manifest, results = _dataset()
    _set_passed(results, "dev-0", "old", True)
    _set_passed(results, "dev-0", "new", False)
    report = evaluate_release(manifest, results)
    assert report["development"]["gain"] > 0
    assert report["verdict"] == "RED"
    assert report["exit_code"] == 5
    assert "protected regression: dev-0" in report["reasons"]


def test_false_activation_blocks_despite_aggregate_improvement() -> None:
    manifest, results = _dataset()
    index = next(
        i
        for i, result in enumerate(results)
        if result.case_id == "dev-1" and result.arm == "new" and result.rep == 0
    )
    results[index] = replace(results[index], activated=True)
    report = evaluate_release(manifest, results)
    assert report["verdict"] == "RED"
    assert report["exit_code"] == 5
    assert "false activation: dev-1" in report["reasons"]


def test_incident_is_treated_as_protected() -> None:
    manifest, results = _dataset()
    _set_passed(results, "dev-2", "old", True)
    _set_passed(results, "dev-2", "new", False)
    report = evaluate_release(manifest, results, incidents=("dev-2",))
    assert report["exit_code"] == 5
    assert "protected regression: dev-2" in report["reasons"]


def test_tampering_and_unregistered_cases_are_refused() -> None:
    manifest, results = _dataset()
    results[0] = replace(results[0], fingerprint="0" * 64)
    report = evaluate_release(manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("REFUSED", 96)
    assert report["refusals"]

    manifest, results = _dataset()
    results.append(CaseResult("ghost", "old", 0, "0" * 64, True, None, {"opaque": True}))
    report = evaluate_release(manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("REFUSED", 96)
    assert report["refusals"]

    manifest, results = _dataset()
    bad_manifest = dict(manifest)
    bad_manifest["sha256"] = "0" * 64
    report = evaluate_release(bad_manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("REFUSED", 96)


def test_unmeasured_and_block_precedence() -> None:
    manifest, results = _dataset()
    results = [
        result
        for result in results
        if not (result.case_id == "dev-1" and result.arm == "new" and result.rep == 0)
    ]
    report = evaluate_release(manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("UNMEASURED", 95)
    assert "dev-1" in str(report["unmeasured"])

    _set_passed(results, "dev-0", "old", True)
    _set_passed(results, "dev-0", "new", False)
    report = evaluate_release(manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("RED", 5)
    assert "protected regression: dev-0" in report["reasons"]


def test_no_gain_is_red() -> None:
    manifest, results = _dataset()
    results = [replace(result, passed=True) for result in results]
    report = evaluate_release(manifest, results)
    assert (report["verdict"], report["exit_code"]) == ("RED", 5)
    assert "no significant development gain" in report["reasons"]


def test_freeze_manifest_validation_errors() -> None:
    valid = [{"id": "a", "input": 1}]
    with pytest.raises(ValueError):
        freeze_manifest([valid[0], {"id": "a", "input": 2}])
    with pytest.raises(ValueError):
        freeze_manifest([{"id": "", "input": 1}])
    with pytest.raises(ValueError):
        freeze_manifest(valid, min_reps=0)
    for alpha in (0.0, 1.0):
        with pytest.raises(ValueError):
            freeze_manifest(valid, alpha=alpha)


def test_missing_activation_telemetry_is_unmeasured_not_pass() -> None:
    manifest, results = _dataset()
    results = [
        replace(r, activated=None) if r.case_id == "dev-1" and r.arm == "new" else r
        for r in results
    ]
    report = evaluate_release(manifest, results)
    assert report["verdict"] == "UNMEASURED"
    assert report["exit_code"] == 95
    assert "dev-1" in report["unmeasured"]
