from __future__ import annotations

import pytest
from foundationskills.runtime.run_store import (
    ReceiptUnavailable,
    RunStore,
    RunStoreCorrupt,
    RunStoreError,
    launch_once,
)
from foundationskills.runtime.slurm_receipts import SlurmReceiptAdapter

KEY = "0123456789abcdef0123456789abcdef"
SPEC = {"script": "/tmp/job.sbatch"}
SUBMIT = "2025-01-02T03:04:05"
ROW = f"731|{KEY}|COMPLETED|0:0|{SUBMIT}"


class FakeRunner:
    def __init__(self, *responses: tuple[int, str, str]) -> None:
        self.responses = list(responses)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> tuple[int, str, str]:
        self.calls.append(argv)
        return self.responses.pop(0)


@pytest.mark.parametrize(("stdout", "job_id"), [("731", "731"), ("731;cluster", "731")])
def test_dispatch_argv_and_receipt(stdout: str, job_id: str) -> None:
    runner = FakeRunner((0, stdout, ""))
    adapter = SlurmReceiptAdapter(runner=runner)
    spec = {"script": "/tmp/job.sbatch", "sbatch_args": ["--time=00:05:00", "--mem=1G"]}

    assert adapter.dispatch(KEY, spec) == job_id
    assert runner.calls == [
        [
            "sbatch",
            "--parsable",
            f"--job-name={KEY}",
            "--time=00:05:00",
            "--mem=1G",
            "/tmp/job.sbatch",
        ]
    ]


@pytest.mark.parametrize("key", ["", "-bad", "bad key", "a" * 129])
def test_dispatch_refuses_bad_keys(key: str) -> None:
    runner = FakeRunner()
    with pytest.raises(ValueError):
        SlurmReceiptAdapter(runner=runner).dispatch(key, SPEC)
    assert runner.calls == []


@pytest.mark.parametrize("arg", ["--job-name=other", "-J", "--parsable", "--wrap=hostname", "time"])
def test_dispatch_refuses_forbidden_sbatch_args(arg: str) -> None:
    runner = FakeRunner()
    spec = {"script": "/tmp/job.sbatch", "sbatch_args": [arg]}
    with pytest.raises(ValueError):
        SlurmReceiptAdapter(runner=runner).dispatch(KEY, spec)
    assert runner.calls == []


def test_dispatch_failure_raises_run_store_error() -> None:
    runner = FakeRunner((1, "", "sbatch exploded"))
    with pytest.raises(RunStoreError, match="sbatch exploded"):
        SlurmReceiptAdapter(runner=runner).dispatch(KEY, SPEC)


def test_lookup_without_rows_returns_none_and_uses_expected_argv() -> None:
    runner = FakeRunner((0, "", ""), (0, "", ""))
    assert SlurmReceiptAdapter(runner=runner).lookup(KEY) is None
    assert runner.calls == [
        [
            "sacct",
            "--noheader",
            "--parsable2",
            "--allocations",
            f"--name={KEY}",
            "--format=JobID,JobName,State,ExitCode,Submit",
            "--starttime=now-30days",
        ],
        ["squeue", "--noheader", "--format=%i|%j|%T", f"--name={KEY}"],
    ]


def test_lookup_single_row_returns_terminal_receipt() -> None:
    runner = FakeRunner((0, ROW + "\n", ""))
    assert SlurmReceiptAdapter(runner=runner).lookup(KEY) == {
        "key": KEY,
        "receipt_ref": "731",
        "state": "COMPLETED",
        "exit_code": "0:0",
        "submit": SUBMIT,
        "terminal": True,
    }


def test_lookup_ignores_prefix_similar_job_names() -> None:
    other = f"700|{KEY}-child|FAILED|1:0|{SUBMIT}"
    runner = FakeRunner((0, other + "\n" + ROW + "\n", ""))
    receipt = SlurmReceiptAdapter(runner=runner).lookup(KEY)
    assert receipt is not None
    assert receipt["receipt_ref"] == "731"


def test_lookup_rejects_duplicate_job_ids() -> None:
    duplicate = f"732|{KEY}|RUNNING|0:0|{SUBMIT}"
    runner = FakeRunner((0, ROW + "\n" + duplicate + "\n", ""))
    with pytest.raises(RunStoreCorrupt):
        SlurmReceiptAdapter(runner=runner).lookup(KEY)


def test_lookup_failure_is_unavailable_never_none() -> None:
    runner = FakeRunner((1, "", "accounting unavailable"))
    with pytest.raises(ReceiptUnavailable, match="accounting unavailable"):
        SlurmReceiptAdapter(runner=runner).lookup(KEY)


def test_launch_once_adopts_existing_job_without_duplicate_dispatch(tmp_path) -> None:
    runner = FakeRunner((0, ROW + "\n", ""), (0, ROW + "\n", ""))
    adapter = SlurmReceiptAdapter(runner=runner)

    result = launch_once(RunStore(tmp_path), adapter, KEY, SPEC)

    assert result["dispatched_now"] is False
    assert result["receipt_ref"] == "731"
    assert result["receipt"]["key"] == KEY
    assert len(runner.calls) == 2
    assert all(call[0] == "sacct" for call in runner.calls)


def test_job_not_yet_in_accounting_is_found_in_the_live_queue(tmp_path) -> None:
    # slurmdbd lag: sacct is empty seconds after sbatch, squeue already lists the job. Without the
    # squeue check launch_once would treat the key as never dispatched and submit a duplicate.
    runner = FakeRunner(
        (0, "", ""), (0, f"731|{KEY}|PENDING\n", ""), (0, "", ""), (0, f"731|{KEY}|PENDING\n", "")
    )
    out = launch_once(RunStore(tmp_path), SlurmReceiptAdapter(runner=runner), KEY, SPEC)
    assert out["receipt_ref"] == "731" and out["dispatched_now"] is False
    assert not any(call[0] == "sbatch" for call in runner.calls)


def test_squeue_failure_is_unavailable_never_none() -> None:
    runner = FakeRunner((0, "", ""), (1, "", "slurm_load_jobs error"))
    with pytest.raises(ReceiptUnavailable):
        SlurmReceiptAdapter(runner=runner).lookup(KEY)
