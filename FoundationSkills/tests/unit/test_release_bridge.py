import json
from collections.abc import Callable
from pathlib import Path

import pytest
from foundationskills.agent.release_bridge import (
    BridgeRefused,
    gate_reports,
    manifest_from_report,
    results_from_reports,
    write_gate_record,
)
from foundationskills.agent.skill_impact import REPORT_SCHEMA

CANDIDATE = "a" * 64
INCUMBENT = "b" * 64
OVERRIDE = {"candidate": "text"}


def make_report(
    *,
    met: int | Callable[[int], int] = 1,
    measured: bool = True,
    schema: str = REPORT_SCHEMA,
    override: dict[str, str] | None = None,
    text: str = "item",
) -> dict:
    calls = []
    for case in range(8):
        for rep in range(3):
            items_met = met(case) if callable(met) else met
            calls.append(
                {
                    "arm": "with_skill",
                    "package": "pkg",
                    "case_id": f"c{case}",
                    "severity": "high" if case == 0 else "",
                    "rep": rep,
                    "measured": measured,
                    "items_met": items_met if measured else 0,
                    "items_graded": 1 if measured else 0,
                    "item_texts": [text],
                    "error": None,
                }
            )
    return {
        "schema": schema,
        "skill_md_override": override or {},
        "calls": calls,
    }


def test_manifest_marks_high_severity_case_protected() -> None:
    manifest = manifest_from_report(
        make_report(), package="pkg", protected_ids=("c1",), holdout_ids=("c2",)
    )
    cases = {case["id"]: case for case in manifest["cases"]}
    assert len(cases) == 8
    assert cases["c0"]["protected"] is True
    assert cases["c1"]["protected"] is True
    assert cases["c2"]["holdout"] is True
    assert cases["c3"]["protected"] is False


def test_improvement_passes_and_writes_promotion(tmp_path: Path) -> None:
    old = make_report(met=0)
    new = make_report(met=1, override=OVERRIDE)
    gate = gate_reports(old, new, package="pkg")
    assert gate["verdict"] == "PASS"

    path = write_gate_record(
        gate,
        tmp_path,
        package="pkg",
        candidate_sha256=CANDIDATE,
        incumbent_sha256=INCUMBENT,
    )
    record = json.loads(path.read_text())
    assert path.name == "promotion_pkg_aaaaaaaa.json"
    assert record["kind"] == "promotion"
    assert record["rollback_to"] == INCUMBENT
    assert record["candidate_sha256"] == CANDIDATE
    assert list(tmp_path.iterdir()) == [path]


def test_high_case_regression_is_red_and_quarantined(tmp_path: Path) -> None:
    old = make_report(met=1)
    new = make_report(met=lambda case: 0 if case == 0 else 1, override=OVERRIDE)
    gate = gate_reports(old, new, package="pkg")
    assert gate["verdict"] == "RED"

    path = write_gate_record(
        gate,
        tmp_path,
        package="pkg",
        candidate_sha256=CANDIDATE,
        incumbent_sha256=INCUMBENT,
    )
    record = json.loads(path.read_text())
    assert path.name == "quarantine_pkg_aaaaaaaa.json"
    assert record["kind"] == "quarantine"
    assert record["reasons"] == gate["reasons"]
    assert record["reasons"]


def test_unmeasured_candidate_is_held_never_promoted(tmp_path: Path) -> None:
    old = make_report(met=1)
    new = make_report(measured=False, override=OVERRIDE)
    gate = gate_reports(old, new, package="pkg")
    assert gate["verdict"] == "UNMEASURED"

    path = write_gate_record(
        gate,
        tmp_path,
        package="pkg",
        candidate_sha256=CANDIDATE,
        incumbent_sha256=INCUMBENT,
    )
    record = json.loads(path.read_text())
    assert path.name == "held_pkg_aaaaaaaa.json"
    assert record["kind"] == "held"
    assert record["reasons"] == gate["reasons"]
    assert not list(tmp_path.glob("promotion_*.json"))


def test_wrong_schema_is_refused() -> None:
    with pytest.raises(BridgeRefused):
        manifest_from_report(make_report(schema="wrong"), package="pkg")


def test_incumbent_override_is_refused() -> None:
    old = make_report(override=OVERRIDE)
    new = make_report(override=OVERRIDE)
    with pytest.raises(BridgeRefused):
        results_from_reports(old, new, package="pkg")


def test_changed_item_texts_are_refused() -> None:
    old = make_report()
    new = make_report(override=OVERRIDE, text="changed")
    with pytest.raises(BridgeRefused):
        results_from_reports(old, new, package="pkg")


def test_bad_sha_is_refused(tmp_path: Path) -> None:
    gate = {"verdict": "PASS", "manifest_sha256": "m", "gate_exit_code": 0}
    with pytest.raises(BridgeRefused):
        write_gate_record(
            gate,
            tmp_path,
            package="pkg",
            candidate_sha256="not-a-sha",
            incumbent_sha256=INCUMBENT,
        )
    assert not list(tmp_path.iterdir())


def test_malformed_calls_and_unsafe_package_names_are_refused(tmp_path) -> None:
    from foundationskills.agent.release_bridge import (
        BridgeRefused,
        manifest_from_report,
        write_gate_record,
    )
    from foundationskills.agent.skill_impact import REPORT_SCHEMA

    with pytest.raises(BridgeRefused):
        manifest_from_report(
            {"schema": REPORT_SCHEMA, "calls": [{"arm": "with_skill"}]}, package="pkg"
        )
    gate = {"verdict": "PASS", "manifest_sha256": "0" * 64, "exit_code": 0, "reasons": []}
    with pytest.raises(BridgeRefused):
        write_gate_record(
            gate, tmp_path, package="../x", candidate_sha256="a" * 64, incumbent_sha256="b" * 64
        )
