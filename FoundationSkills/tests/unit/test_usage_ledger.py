from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from foundationskills.runtime.usage_ledger import (
    UsageLedger,
    UsageRecord,
    arm_report,
    paired_economics,
)

PRICES = {"a100": 2.0}


def make_record(
    run_id: str = "run-t",
    arm: str = "treatment",
    stage: str = "train",
    kind: str = "skill",
    *,
    gpus: int | None = 2,
    tokens_in: int | None = 100,
    tokens_out: int | None = 20,
) -> UsageRecord:
    return UsageRecord(
        run_id=run_id,
        arm=arm,
        stage=stage,
        kind=kind,
        executor="gpu-worker",
        gpus=gpus,
        wall_seconds=3600.0,
        gpu_type="a100",
        tokens_in=tokens_in,
        tokens_out=tokens_out,
    )


def full_records() -> list[UsageRecord]:
    return [
        make_record(),
        make_record(stage="evaluate", kind="evaluation", gpus=1),
        make_record(
            stage="overhead",
            kind="control_plane",
            gpus=1,
            tokens_in=50,
            tokens_out=5,
        ),
        make_record(run_id="run-c", arm="control", gpus=1),
    ]


def outcomes() -> dict[str, float | None]:
    return {"treatment": 10.0, "control": 4.0}


def test_record_round_trip_and_unknown_keys() -> None:
    record = replace(
        make_record(),
        queue_seconds=1.5,
        verification_seconds=2.5,
        retries=2,
        storage_bytes=4096,
    )
    assert UsageRecord.from_dict(record.to_dict()) == record
    with pytest.raises(ValueError):
        UsageRecord.from_dict({**record.to_dict(), "unexpected": True})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("kind", "unknown"),
        ("run_id", ""),
        ("arm", ""),
        ("stage", ""),
        ("executor", ""),
        ("retries", -1),
    ],
)
def test_record_validation(field: str, value: object) -> None:
    data = make_record().to_dict()
    data[field] = value
    with pytest.raises(ValueError):
        UsageRecord.from_dict(data)


def test_ledger_torn_tail_is_ignored_but_corruption_raises(tmp_path: Path) -> None:
    path = tmp_path / "usage.jsonl"
    ledger = UsageLedger(path)
    record = make_record()
    ledger.append(record)
    with path.open("a", encoding="utf-8") as stream:
        stream.write('{"torn":')
    assert ledger.records() == [record]

    encoded = json.dumps(record.to_dict())
    path.write_text(f"{encoded}\nnot-json\n{encoded}", encoding="utf-8")
    with pytest.raises(ValueError):
        ledger.records()


def test_full_data_is_measured_and_counts_all_stage_kinds() -> None:
    records = full_records()
    report = arm_report(records, PRICES, arm="treatment")
    assert report["status"] == "MEASURED"
    assert report["total_gpu_hours"] == pytest.approx(4.0)
    assert report["total_cost"] == pytest.approx(8.0)
    assert report["by_kind"] == {
        "skill": 2.0,
        "evaluation": 1.0,
        "control_plane": 1.0,
    }
    assert report["tokens"] == {"in": 250, "out": 45, "status": "MEASURED"}
    assert report["runs"] == ["run-t"]
    assert report["executors"] == ["gpu-worker"]

    paired = paired_economics(records, PRICES, outcomes(), treatment="treatment", control="control")
    assert paired["status"] == "MEASURED"
    assert paired["reasons"] == []
    assert paired["reconciled"] is True
    assert paired["gain_per_dollar"] == pytest.approx(6.0 / 8.0)


@pytest.mark.parametrize("missing", ["price", "gpus"])
def test_missing_usage_or_price_fails_closed(missing: str) -> None:
    records = full_records()
    prices = {} if missing == "price" else PRICES
    if missing == "gpus":
        records[0] = replace(records[0], gpus=None)
    report = arm_report(records, prices, arm="treatment")
    assert report["status"] == "UNMEASURED"
    assert report["complete"] is False

    paired = paired_economics(records, prices, outcomes(), treatment="treatment", control="control")
    assert paired["status"] == "UNMEASURED"
    assert paired["gain_per_dollar"] is None
    assert paired["reasons"]


def test_missing_tokens_makes_economics_unmeasured() -> None:
    records = full_records()
    records[0] = replace(records[0], tokens_in=None)
    report = arm_report(records, PRICES, arm="treatment")
    assert report["tokens"] == {"in": None, "out": None, "status": "UNMEASURED"}
    paired = paired_economics(records, PRICES, outcomes(), treatment="treatment", control="control")
    assert paired["status"] == "UNMEASURED"
    assert paired["gain_per_dollar"] is None


def test_unattributed_run_prevents_reconciliation() -> None:
    records = [*full_records(), make_record(run_id="orphan", arm="observer")]
    paired = paired_economics(records, PRICES, outcomes(), treatment="treatment", control="control")
    assert paired["reconciled"] is False
    assert paired["unattributed_runs"] == ["orphan"]
    assert paired["status"] == "UNMEASURED"
    assert paired["gain_per_dollar"] is None


def test_missing_outcome_and_empty_arm_fail_closed() -> None:
    paired = paired_economics(
        full_records(),
        PRICES,
        {"treatment": 10.0},
        treatment="treatment",
        control="control",
    )
    assert paired["status"] == "UNMEASURED"
    assert paired["gain_per_dollar"] is None
    assert paired["reasons"]

    empty = arm_report([], PRICES, arm="treatment")
    assert empty["status"] == "UNMEASURED"
    assert empty["complete"] is False
    assert empty["reason"] == "no usage records for arm"


def test_append_after_a_crash_drops_the_torn_tail_instead_of_fusing(tmp_path: Path) -> None:
    ledger = UsageLedger(tmp_path / "usage.jsonl")
    first = make_record()
    ledger.append(first)
    with ledger.path.open("a", encoding="utf-8") as handle:
        handle.write('{"run_id": "torn')  # a crashed append that never returned
    second = replace(first, run_id="run-after-crash")
    ledger.append(second)
    assert ledger.records() == [first, second]
