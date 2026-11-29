"""Unit tests for exactly-once launch journaling and reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from foundationskills.runtime.run_store import (
    FakeScheduler,
    ReceiptUnavailable,
    RunStore,
    RunStoreCorrupt,
    RunStoreError,
    SimulatedCrash,
    idempotency_key,
    launch_once,
    reconcile,
)


def _key(attempt: int) -> str:
    """Build a distinct, valid idempotency key for a test."""
    return idempotency_key(f"{attempt:064x}", "b" * 64, attempt)


def test_happy_path_dispatches_once_and_replays_receipt(tmp_path: Path) -> None:
    """A completed launch is replayed without another scheduler submission."""
    store = RunStore(tmp_path)
    scheduler = FakeScheduler()
    key = _key(1)
    spec = {"workload": "happy-path"}

    first = launch_once(store, scheduler, key, spec)

    assert first["key"] == key
    assert first["dispatched_now"] is True
    assert isinstance(first["receipt_ref"], str)
    assert first["receipt_ref"]
    assert first["receipt"] == scheduler.lookup(key)
    assert scheduler.submissions == {key: 1}
    assert store.state(key) == "RECEIPTED"

    second = launch_once(store, scheduler, key, spec)

    assert second["key"] == key
    assert second["dispatched_now"] is False
    assert second["receipt_ref"] == first["receipt_ref"]
    assert second["receipt"] == first["receipt"]
    assert scheduler.submissions == {key: 1}


def test_crash_before_dispatch_resumes_with_one_submission(tmp_path: Path) -> None:
    """A crash before submission leaves an INTENT that can safely resume."""
    store = RunStore(tmp_path)
    scheduler = FakeScheduler()
    scheduler.crash_before_dispatch = True
    key = _key(2)

    with pytest.raises(SimulatedCrash):
        launch_once(store, scheduler, key, {"workload": "before-crash"})

    assert store.state(key) == "INTENT"
    assert scheduler.submissions.get(key, 0) == 0

    scheduler.crash_before_dispatch = False
    result = launch_once(store, scheduler, key, {"workload": "before-crash"})

    assert result["dispatched_now"] is True
    assert result["receipt"] == scheduler.lookup(key)
    assert scheduler.submissions == {key: 1}
    assert store.state(key) == "RECEIPTED"


def test_crash_after_dispatch_recovers_without_duplicate(tmp_path: Path) -> None:
    """Recovery uses the scheduler record instead of dispatching a second time."""
    store = RunStore(tmp_path)
    scheduler = FakeScheduler()
    scheduler.crash_after_dispatch = True
    key = _key(3)
    spec = {"workload": "after-crash"}

    with pytest.raises(SimulatedCrash):
        launch_once(store, scheduler, key, spec)

    scheduler_receipt = scheduler.lookup(key)
    assert scheduler_receipt is not None
    assert scheduler.submissions == {key: 1}
    assert store.state(key) == "INTENT"

    scheduler.crash_after_dispatch = False
    result = launch_once(store, scheduler, key, spec)

    assert result["dispatched_now"] is False
    assert result["receipt"] == scheduler_receipt
    assert scheduler.submissions == {key: 1}
    assert store.state(key) == "RECEIPTED"


def test_duplicate_intent_is_refused(tmp_path: Path) -> None:
    """A journal key cannot be started more than once."""
    store = RunStore(tmp_path)
    key = _key(4)
    store.record_intent(key, {"workload": "duplicate"})

    with pytest.raises(RunStoreError):
        store.record_intent(key, {"workload": "duplicate"})

    assert store.state(key) == "INTENT"
    assert len(store.history(key)) == 1


def test_illegal_lifecycle_transitions_are_refused(tmp_path: Path) -> None:
    """Only transitions in the declared launch lifecycle are accepted."""
    store = RunStore(tmp_path)

    receipted_key = _key(5)
    store.record_intent(receipted_key, {})
    with pytest.raises(RunStoreError):
        store.record_receipt(receipted_key, {"status": "too-early"})
    with pytest.raises(RunStoreError):
        store.record_failed(receipted_key, "not dispatched")

    store.record_dispatched(receipted_key, "receipt-5")
    with pytest.raises(RunStoreError):
        store.record_dispatched(receipted_key, "receipt-5-again")
    with pytest.raises(RunStoreError):
        store.record_abandoned(receipted_key, "already dispatched")

    store.record_receipt(receipted_key, {"status": "complete"})
    assert store.state(receipted_key) == "RECEIPTED"
    with pytest.raises(RunStoreError):
        store.record_failed(receipted_key, "terminal")
    with pytest.raises(RunStoreError):
        store.record_abandoned(receipted_key, "terminal")
    with pytest.raises(RunStoreError):
        store.record_receipt(receipted_key, {"status": "again"})

    abandoned_key = _key(6)
    store.record_intent(abandoned_key, {})
    store.record_abandoned(abandoned_key, "operator decision")
    assert store.state(abandoned_key) == "ABANDONED"
    with pytest.raises(RunStoreError):
        store.record_dispatched(abandoned_key, "receipt-6")

    failed_key = _key(7)
    store.record_intent(failed_key, {})
    store.record_dispatched(failed_key, "receipt-7")
    store.record_failed(failed_key, "scheduler failure")
    assert store.state(failed_key) == "FAILED"
    with pytest.raises(RunStoreError):
        store.record_receipt(failed_key, {"status": "too-late"})


def test_torn_final_journal_line_is_ignored(tmp_path: Path) -> None:
    """An unparseable final fragment does not hide earlier valid entries."""
    store = RunStore(tmp_path)
    key = _key(8)
    store.record_intent(key, {"workload": "torn-write"})
    journal = tmp_path / f"{key}.jsonl"
    history_before = store.history(key)

    with journal.open("ab") as stream:
        stream.write(b'{"seq": 2, "state": "DISPATCHED"')

    assert store.history(key) == history_before
    assert store.state(key) == "INTENT"
    assert store.pending() == [key]


def test_corrupt_middle_journal_line_raises(tmp_path: Path) -> None:
    """Corruption before the final line is never silently ignored."""
    store = RunStore(tmp_path)
    key = _key(9)
    store.record_intent(key, {"workload": "corrupt-middle"})
    journal = tmp_path / f"{key}.jsonl"
    valid_later_entry = {
        "seq": 2,
        "state": "DISPATCHED",
        "at": "1970-01-01T00:00:00+00:00",
        "data": {"receipt_ref": "receipt-9"},
    }

    with journal.open("ab") as stream:
        stream.write(b"not valid JSON\n")
        stream.write(json.dumps(valid_later_entry).encode("utf-8") + b"\n")

    with pytest.raises(RunStoreCorrupt):
        store.history(key)
    with pytest.raises(RunStoreCorrupt):
        store.state(key)
    with pytest.raises(RunStoreCorrupt):
        store.pending()


def test_reconcile_uses_lookup_and_never_dispatches(tmp_path: Path) -> None:
    """Reconciliation can recover an existing submission without resubmitting."""
    store = RunStore(tmp_path)
    scheduler = FakeScheduler()
    scheduler.crash_after_dispatch = True
    key = _key(10)

    with pytest.raises(SimulatedCrash):
        launch_once(store, scheduler, key, {"workload": "reconcile"})

    scheduler.crash_after_dispatch = False
    outcomes = reconcile(store, scheduler)

    assert [outcome["key"] for outcome in outcomes] == [key]
    assert scheduler.submissions == {key: 1}
    assert store.state(key) == "RECEIPTED"

    unknown_key = _key(11)
    store.record_intent(unknown_key, {"workload": "never-submitted"})
    outcomes = reconcile(store, scheduler)

    assert [outcome["key"] for outcome in outcomes] == [unknown_key]
    assert scheduler.submissions == {key: 1}
    assert scheduler.submissions.get(unknown_key, 0) == 0
    assert store.state(unknown_key) == "INTENT"


def test_dispatched_launch_without_scheduler_record_is_unavailable(
    tmp_path: Path,
) -> None:
    """A missing scheduler receipt is UNMEASURED rather than guessed."""
    store = RunStore(tmp_path)
    scheduler = FakeScheduler()
    key = _key(12)
    store.record_intent(key, {"workload": "missing-receipt"})
    store.record_dispatched(key, "unknown-scheduler-reference")

    with pytest.raises(ReceiptUnavailable):
        launch_once(store, scheduler, key, {"workload": "missing-receipt"})

    assert scheduler.submissions.get(key, 0) == 0
    assert store.state(key) == "DISPATCHED"


def test_journal_is_append_only_and_reads_do_not_rewrite_it(tmp_path: Path) -> None:
    """Every state append grows the journal, while reads leave it unchanged."""
    store = RunStore(tmp_path)
    key = _key(13)
    journal = tmp_path / f"{key}.jsonl"
    receipt = {"status": "complete", "value": 42}

    store.record_intent(key, {"workload": "append-only"})
    sizes = [journal.stat().st_size]
    store.record_dispatched(key, "receipt-13")
    sizes.append(journal.stat().st_size)
    store.record_receipt(key, receipt)
    sizes.append(journal.stat().st_size)

    assert sizes[0] > 0
    assert all(current > previous for previous, current in zip(sizes, sizes[1:], strict=False))

    bytes_before_reads = journal.read_bytes()
    size_before_reads = journal.stat().st_size
    result = launch_once(store, FakeScheduler(), key, {"workload": "append-only"})

    assert result["receipt"] == receipt
    assert result["receipt_ref"] == "receipt-13"
    assert result["dispatched_now"] is False
    assert store.state(key) == "RECEIPTED"
    assert len(store.history(key)) == 3
    assert journal.stat().st_size == size_before_reads
    assert journal.read_bytes() == bytes_before_reads


def test_append_after_a_torn_tail_seals_it_instead_of_corrupting_the_journal(
    tmp_path: Path,
) -> None:
    """Crash mid-write leaves a partial line; recovery must append cleanly and stay readable."""
    store = RunStore(tmp_path)
    key = _key(21)
    store.record_intent(key, {"workload": "torn"})
    journal = tmp_path / f"{key}.jsonl"
    with journal.open("ab") as fh:
        fh.write(b'{"seq":2,"state":"DISPA')  # crash mid-write of record_dispatched
    assert store.state(key) == "INTENT"  # torn tail ignored
    store.record_dispatched(key, "receipt-21")  # recovery appends after the torn bytes
    assert store.state(key) == "DISPATCHED"
    assert [e["state"] for e in store.history(key)] == ["INTENT", "DISPATCHED"]
    size = journal.stat().st_size
    store.record_receipt(key, {"status": "ok"})
    assert journal.stat().st_size > size and store.state(key) == "RECEIPTED"


def test_run_key_cannot_escape_the_store_root(tmp_path) -> None:
    import pytest
    from foundationskills.runtime.run_store import RunStore, RunStoreError

    store = RunStore(tmp_path / "store")
    for key in ("/tmp/escape", "../up", "a/b", "", ".hidden"):
        with pytest.raises(RunStoreError):
            store.record_intent(key, {})
    assert not (tmp_path / "up.jsonl").exists()


def test_receipt_naming_a_different_job_is_refused(tmp_path) -> None:
    import pytest
    from foundationskills.runtime.run_store import (
        RunStore,
        RunStoreCorrupt,
        launch_once,
        reconcile,
    )

    class Swapped:
        def dispatch(self, key, spec):  # noqa: ARG002
            return "job-A"

        def lookup(self, key):  # noqa: ARG002
            return None if not getattr(self, "sent", False) else {"receipt_ref": "job-B"}

    store = RunStore(tmp_path)
    adapter = Swapped()
    store.record_intent("k1", {"spec": {}})
    store.record_dispatched("k1", "job-A")
    adapter.sent = True
    with pytest.raises(RunStoreCorrupt):
        launch_once(store, adapter, "k1", {})
    out = reconcile(store, adapter)
    assert out == [
        {"key": "k1", "state": "DISPATCHED", "status": "mismatch", "error": out[0]["error"]}
    ]
    assert store.state("k1") == "DISPATCHED"  # nothing recorded on a mismatch
