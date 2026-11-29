"""Regression tests for verified findings from the 2026-11-30 overnight review (doctrine: empty or
masked evidence is never PASS; RED is never reported as UNMEASURED)."""

from __future__ import annotations

import pytest
from foundationskills.core import ledger
from foundationskills.core.plan_dag import Plan, closure
from foundationskills.core.status import Status, worst
from foundationskills.runtime.cost_report import StageUsage, build_cost_report
from foundationskills.runtime.usage_ledger import UsageRecord, paired_economics


def test_red_beats_unmeasured_in_exit_aggregation() -> None:
    codes = (5, 95, 0)
    assert worst(*(Status.from_exit_code(c) for c in codes)).exit_code == 5
    assert max(codes) == 95  # the numeric max the CLI used to return


def test_empty_plan_closes_unmeasured_not_pass() -> None:
    out = closure(Plan(id="p", goal="g", nodes=()), {})
    assert out["verdict"] == "UNMEASURED"
    assert "plan has no nodes" in out["reasons"]


def test_ledger_extra_cannot_overwrite_the_verdict() -> None:
    row = ledger.record(
        "skill",
        "s",
        "1",
        verdict="RED",
        exit_code=5,
        wall_clock_ms=1.0,
        extra={"verdict": "PASS", "exit_code": 0, "note": "kept"},
    )
    assert (row["verdict"], row["exit_code"], row["note"]) == ("RED", 5, "kept")


def test_cost_report_with_no_stages_is_unmeasured() -> None:
    report = build_cost_report([], {}, gain=1.0)
    assert report["status"] == "UNMEASURED" and report["complete"] is False
    assert report["gain_per_cost"] is None
    measured = build_cost_report([StageUsage("s", 1, 3600.0, "gb200")], {"gb200": 2.0})
    assert measured["status"] == "MEASURED"


def test_paired_economics_refuses_identical_arms() -> None:
    record = UsageRecord(
        run_id="r",
        arm="A",
        stage="s",
        kind="skill",
        executor="x",
        gpus=1,
        wall_seconds=3600.0,
        gpu_type="gb200",
        tokens_in=1,
        tokens_out=1,
    )
    with pytest.raises(ValueError):
        paired_economics([record], {"gb200": 1.0}, {"A": 1.0}, treatment="A", control="A")
