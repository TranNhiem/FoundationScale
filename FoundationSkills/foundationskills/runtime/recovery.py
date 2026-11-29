"""FSK-platform-05 inc. 2: read-only crash-recovery plans and RunStore journal migration."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from foundationskills.runtime.run_store import (
    ABANDONED,
    DISPATCHED,
    FAILED,
    INTENT,
    RECEIPTED,
    ReceiptAdapter,
    ReceiptUnavailable,
    RunStore,
    RunStoreCorrupt,
)

JOURNAL_SCHEMA = 2


class RecoveryRefused(ValueError):
    """Raised when a journal uses an unknown or unsafe format."""


@dataclass(frozen=True)
class RecoveryPlan:
    key: str
    state: str | None
    next_action: str
    verdict: str
    exit_code: int
    reason: str


def spec_sha256(spec: dict) -> str:
    payload = json.dumps(spec, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def migrate_entries(entries: list[dict]) -> list[dict]:
    migrated_entries = []
    for entry in entries:
        schema = entry.get("schema", 1)
        if isinstance(schema, bool) or not isinstance(schema, int):
            raise RecoveryRefused("journal schema must be an integer")
        if schema > JOURNAL_SCHEMA:
            raise RecoveryRefused("unknown future journal schema")

        migrated = dict(entry)
        if schema == JOURNAL_SCHEMA:
            migrated_entries.append(migrated)
            continue

        migrated["schema"] = JOURNAL_SCHEMA
        data = entry.get("data")
        if (
            entry.get("state") == INTENT
            and isinstance(data, dict)
            and "spec" in data
            and "spec_sha256" not in data
        ):
            migrated_data = dict(data)
            migrated_data["spec_sha256"] = spec_sha256(data["spec"])
            migrated["data"] = migrated_data
        migrated_entries.append(migrated)
    return migrated_entries


def plan_recovery(
    store: RunStore,
    adapter: ReceiptAdapter,
    key: str,
    *,
    current_spec: dict | None = None,
) -> RecoveryPlan:
    try:
        entries = migrate_entries(store.history(key))
    except (RecoveryRefused, RunStoreCorrupt) as exc:
        reason = str(exc) or "corrupt journal"
        return RecoveryPlan(key, None, "operator", "REFUSED", 96, reason)

    if not entries:
        return RecoveryPlan(key, None, "operator", "UNMEASURED", 95, "no journal")

    latest = entries[-1]
    state = latest.get("state")
    if state == RECEIPTED:
        return RecoveryPlan(key, state, "none", "PASS", 0, "receipt journaled")
    if state == FAILED:
        return RecoveryPlan(key, state, "none", "RED", 5, "launch failed")
    if state == ABANDONED:
        return RecoveryPlan(key, state, "none", "UNMEASURED", 95, "launch abandoned")
    if state not in {INTENT, DISPATCHED}:
        return RecoveryPlan(key, state, "operator", "REFUSED", 96, "unknown journal state")

    if current_spec is not None:
        intent = next(
            (entry for entry in reversed(entries) if entry.get("state") == INTENT),
            None,
        )
        intent_data = intent.get("data", {}) if intent is not None else {}
        if intent_data.get("spec_sha256") != spec_sha256(current_spec):
            return RecoveryPlan(key, state, "operator", "REFUSED", 96, "input changed since intent")

    try:
        record = adapter.lookup(key)
    except ReceiptUnavailable:
        if state == INTENT:
            return RecoveryPlan(
                key, state, "operator", "UNMEASURED", 95, "cannot prove no dispatch"
            )
        return RecoveryPlan(key, state, "await_receipt", "UNMEASURED", 95, "receipt unavailable")
    except RunStoreCorrupt as exc:
        reason = str(exc) or "corrupt scheduler record"
        return RecoveryPlan(key, state, "operator", "REFUSED", 96, reason)

    if state == INTENT:
        if record is None:
            return RecoveryPlan(
                key, state, "resume_launch", "UNMEASURED", 95, "no scheduler record"
            )
        return RecoveryPlan(
            key, state, "adopt_dispatch", "UNMEASURED", 95, "scheduler record exists"
        )

    if record is None:
        return RecoveryPlan(
            key, state, "await_receipt", "UNMEASURED", 95, "no scheduler record yet"
        )
    journal_data = latest.get("data", {})
    dispatch_ref = journal_data.get("receipt_ref")
    if dispatch_ref is not None and record.get("receipt_ref") == dispatch_ref:
        return RecoveryPlan(
            key, state, "record_receipt", "UNMEASURED", 95, "receipt not yet journaled"
        )
    return RecoveryPlan(key, state, "operator", "REFUSED", 96, "receipt names a different job")


def plan_all(
    store: RunStore,
    adapter: ReceiptAdapter,
    *,
    current_specs: dict[str, dict] | None = None,
) -> list[RecoveryPlan]:
    specs = current_specs or {}
    return [
        plan_recovery(store, adapter, key, current_spec=specs.get(key))
        for key in sorted(store.pending())
    ]
