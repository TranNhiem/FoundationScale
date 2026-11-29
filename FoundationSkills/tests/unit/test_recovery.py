from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import foundationskills.runtime.recovery as recovery
import foundationskills.runtime.run_store as rs
import pytest


class Adapter:
    def __init__(self, result: dict | None = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls = 0

    def lookup(self, _key: str) -> dict | None:
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


def _entry(state: str, data: dict | None = None) -> dict:
    return {"seq": 1, "state": state, "at": "now", "data": data or {}}


def _history_store(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    entries: list[dict],
) -> rs.RunStore:
    store = rs.RunStore(tmp_path)
    monkeypatch.setattr(store, "history", lambda _key: entries)
    return store


def _journal_bytes(root: Path) -> dict[Path, bytes]:
    return {path: path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_migration_preserves_history_and_is_idempotent() -> None:
    spec = {"command": "echo hi", "nested": {"b": 2, "a": 1}}
    entries = [
        _entry(rs.INTENT, {"spec": spec, "keep": [1, 2]}),
        _entry(rs.DISPATCHED, {"receipt_ref": "r1"}),
    ]
    entries[0]["extra"] = "also kept"
    snapshot = deepcopy(entries)
    upgraded = recovery.migrate_entries(entries)

    assert entries == snapshot
    assert upgraded[0]["schema"] == upgraded[1]["schema"] == 2
    assert upgraded[0]["data"]["spec_sha256"] == recovery.spec_sha256(spec)
    restored = deepcopy(upgraded)
    for entry in restored:
        entry.pop("schema")
    restored[0]["data"].pop("spec_sha256")
    assert restored == snapshot
    assert upgraded[0] is not entries[0]
    assert upgraded[0]["data"] is not entries[0]["data"]
    assert recovery.migrate_entries(upgraded) == upgraded


@pytest.mark.parametrize("schema", [3, "2", None])
def test_migration_refuses_future_or_non_integer_schema(schema: object) -> None:
    entry = _entry(rs.INTENT)
    entry["schema"] = schema
    with pytest.raises(recovery.RecoveryRefused):
        recovery.migrate_entries([entry])


def test_empty_history_is_unmeasured(tmp_path: Path) -> None:
    adapter = Adapter()
    plan = recovery.plan_recovery(rs.RunStore(tmp_path), adapter, "missing")
    assert (plan.state, plan.next_action, plan.verdict, plan.exit_code) == (
        None,
        "operator",
        "UNMEASURED",
        95,
    )
    assert plan.reason == "no journal"
    assert adapter.calls == 0


@pytest.mark.parametrize(
    ("state", "verdict", "exit_code"),
    [(rs.RECEIPTED, "PASS", 0), (rs.FAILED, "RED", 5), (rs.ABANDONED, "UNMEASURED", 95)],
)
def test_terminal_states_are_never_relaunched(
    state: str, verdict: str, exit_code: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = _history_store(tmp_path, monkeypatch, [_entry(state)])
    adapter = Adapter()
    plan = recovery.plan_recovery(store, adapter, "k")
    assert (plan.next_action, plan.verdict, plan.exit_code) == ("none", verdict, exit_code)
    assert adapter.calls == 0


def test_crash_before_and_after_dispatch(tmp_path: Path) -> None:
    store = rs.RunStore(tmp_path)
    scheduler = rs.FakeScheduler()
    spec = {"command": "echo hi"}
    for key in ("before", "after"):
        store.record_intent(key, spec)
    scheduler.dispatch("after", spec)

    before = recovery.plan_recovery(store, scheduler, "before")
    after = recovery.plan_recovery(store, scheduler, "after")
    assert (before.next_action, before.verdict, before.exit_code) == (
        "resume_launch",
        "UNMEASURED",
        95,
    )
    assert (after.next_action, after.verdict, after.exit_code) == (
        "adopt_dispatch",
        "UNMEASURED",
        95,
    )
    assert scheduler.lookup("before") is None


def test_dispatched_recovery_branches(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    entries = [_entry(rs.DISPATCHED, {"receipt_ref": "r1"})]
    store = _history_store(tmp_path, monkeypatch, entries)
    awaiting = recovery.plan_recovery(store, Adapter(), "k")
    unavailable = recovery.plan_recovery(store, Adapter(error=rs.ReceiptUnavailable("down")), "k")
    matching = recovery.plan_recovery(store, Adapter({"receipt_ref": "r1"}), "k")
    mismatch = recovery.plan_recovery(store, Adapter({"receipt_ref": "other"}), "k")

    for plan in (awaiting, unavailable):
        assert (plan.next_action, plan.verdict, plan.exit_code) == (
            "await_receipt",
            "UNMEASURED",
            95,
        )
    assert (matching.next_action, matching.verdict, matching.exit_code) == (
        "record_receipt",
        "UNMEASURED",
        95,
    )
    assert (mismatch.next_action, mismatch.verdict, mismatch.exit_code) == (
        "operator",
        "REFUSED",
        96,
    )
    assert mismatch.reason == "receipt names a different job"


def test_intent_fail_closed_and_changed_input_skips_lookup(tmp_path: Path) -> None:
    store = rs.RunStore(tmp_path)
    spec = {"command": "old"}
    store.record_intent("k", spec)
    unavailable = recovery.plan_recovery(store, Adapter(error=rs.ReceiptUnavailable("down")), "k")
    corrupt = recovery.plan_recovery(store, Adapter(error=rs.RunStoreCorrupt("bad")), "k")
    assert (unavailable.next_action, unavailable.verdict, unavailable.exit_code) == (
        "operator",
        "UNMEASURED",
        95,
    )
    assert unavailable.reason == "cannot prove no dispatch"
    assert (corrupt.next_action, corrupt.verdict, corrupt.exit_code) == ("operator", "REFUSED", 96)

    adapter = Adapter({"receipt_ref": "r1"})
    changed = recovery.plan_recovery(store, adapter, "k", current_spec={"command": "new"})
    assert (changed.next_action, changed.verdict, changed.exit_code) == ("operator", "REFUSED", 96)
    assert changed.reason == "input changed since intent"
    assert adapter.calls == 0


def test_unknown_state_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = _history_store(tmp_path, monkeypatch, [_entry("MYSTERY")])
    plan = recovery.plan_recovery(store, Adapter(), "k")
    assert (plan.next_action, plan.verdict, plan.exit_code) == ("operator", "REFUSED", 96)


def test_plan_all_is_sorted_and_never_writes(tmp_path: Path) -> None:
    store = rs.RunStore(tmp_path)
    spec = {"command": "echo hi"}
    store.record_intent("b", spec)
    store.record_intent("a", spec)
    before = _journal_bytes(tmp_path)
    adapter = Adapter()
    plans = recovery.plan_all(store, adapter)

    assert [plan.key for plan in plans] == ["a", "b"]
    assert [plan.next_action for plan in plans] == ["resume_launch", "resume_launch"]
    assert adapter.calls == 2
    assert _journal_bytes(tmp_path) == before
