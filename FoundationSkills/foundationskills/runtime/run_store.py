"""Append-only launch journals providing an exactly-once dispatch path."""

from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,200}")
INTENT = "INTENT"
DISPATCHED = "DISPATCHED"
RECEIPTED = "RECEIPTED"
FAILED = "FAILED"
ABANDONED = "ABANDONED"
_STATES = {INTENT, DISPATCHED, RECEIPTED, FAILED, ABANDONED}


_TORN_SEAL = "_TORN_SEALED"


def _is_seal(raw: bytes) -> bool:
    try:
        entry = json.loads(raw)
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(entry, dict) and entry.get("state") == _TORN_SEAL


def _torn_tail_bytes(path: Path) -> int:
    """Bytes after the last newline (a crash's partial final line); 0 when the file ends cleanly."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return 0
    if not data or data.endswith(b"\n"):
        return 0
    return len(data) - (data.rfind(b"\n") + 1)


class RunStoreError(RuntimeError):
    """Base error for invalid or unsafe run-store operations."""


class RunStoreCorrupt(RunStoreError):
    """Raised when a journal contains corruption that cannot be ignored."""


class ReceiptUnavailable(RunStoreError):
    """Raised when dispatch is known but no scheduler receipt is available."""


class SimulatedCrash(RuntimeError):
    """A deliberate FakeScheduler failure used by recovery tests."""


def idempotency_key(spec_sha256: str, plan_hash: str, attempt: int) -> str:
    """Return 32 hex characters from SHA-256 of the canonical JSON triple."""
    triple = json.dumps([spec_sha256, plan_hash, attempt], separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(triple.encode("utf-8")).hexdigest()[:32]


class RunStore:
    """Store one append-only, fsynced JSONL journal per idempotency key."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        # The key names a file under root: refuse anything that could leave it (absolute paths,
        # separators, "..") rather than let pathlib discard root for an absolute key.
        if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
            raise RunStoreError(f"invalid run key {key!r}: expected [A-Za-z0-9][A-Za-z0-9._-]*")
        return self.root / f"{key}.jsonl"

    def history(self, key: str) -> list[dict]:
        """Read valid entries, ignoring only an unparseable final line."""
        try:
            raw = self._path(key).read_bytes()
            lines = raw.splitlines()
        except FileNotFoundError:
            return []
        entries: list[dict] = []
        skip_next_seal = False
        for index, line in enumerate(lines):
            try:
                entry = json.loads(line)
            except (ValueError, UnicodeDecodeError) as exc:
                if index == len(lines) - 1 and not raw.endswith(b"\n"):
                    break  # torn tail of a crash mid-write: not yet sealed
                if index + 1 < len(lines) and _is_seal(lines[index + 1]):
                    skip_next_seal = True  # a torn line explicitly sealed by a later append
                    continue
                raise RunStoreCorrupt(f"corrupt journal line for {key}") from exc
            if skip_next_seal and isinstance(entry, dict) and entry.get("state") == _TORN_SEAL:
                skip_next_seal = False
                continue
            if (
                not isinstance(entry, dict)
                or entry.get("state") not in _STATES
                or not isinstance(entry.get("data"), dict)
            ):
                raise RunStoreCorrupt(f"invalid journal entry for {key}")
            entries.append(entry)
        return entries

    def state(self, key: str) -> str | None:
        """Return the latest valid state, or None for an unknown key."""
        entries = self.history(key)
        return None if not entries else entries[-1]["state"]

    def _append(self, key: str, state: str, data: dict) -> None:
        entries = self.history(key)
        path = self._path(key)
        created = not path.exists()
        entry = {
            "seq": len(entries) + 1,
            "state": state,
            "at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "data": data,
        }
        line = json.dumps(entry, sort_keys=True, separators=(",", ":")) + "\n"
        torn = _torn_tail_bytes(path)
        if torn:
            # Never write onto a crash's partial line: terminate it and seal it explicitly, so the
            # reader can tell an acknowledged torn write from real corruption (append-only kept).
            seal = {"state": _TORN_SEAL, "at": entry["at"], "data": {"torn_bytes": torn}}
            line = "\n" + json.dumps(seal, sort_keys=True, separators=(",", ":")) + "\n" + line
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT
        with os.fdopen(os.open(path, flags, 0o644), "a", encoding="utf-8") as handle:
            handle.write(line)
            handle.flush()
            os.fsync(handle.fileno())
        if created:
            directory_fd = os.open(self.root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)

    def record_intent(self, key: str, data: dict) -> None:
        """Create a launch journal, refusing any duplicate launch attempt."""
        path = self._path(key)
        if self.history(key) or (path.exists() and path.stat().st_size):
            raise RunStoreError(f"launch {key} already has an intent")
        self._append(key, INTENT, dict(data))

    def _require(self, key: str, expected: str) -> None:
        actual = self.state(key)
        if actual != expected:
            raise RunStoreError(f"illegal transition for {key}: {actual} -> {expected}")

    def record_dispatched(self, key: str, receipt_ref: str) -> None:
        """Record scheduler dispatch; valid only from INTENT."""
        self._require(key, INTENT)
        self._append(key, DISPATCHED, {"receipt_ref": receipt_ref})

    def record_receipt(self, key: str, receipt: dict) -> None:
        """Record terminal success; valid only from DISPATCHED."""
        self._require(key, DISPATCHED)
        self._append(key, RECEIPTED, {"receipt": receipt})

    def record_failed(self, key: str, reason: str) -> None:
        """Record terminal failure; valid only from DISPATCHED."""
        self._require(key, DISPATCHED)
        self._append(key, FAILED, {"reason": reason})

    def record_abandoned(self, key: str, reason: str) -> None:
        """Abandon an undispatched launch by operator decision."""
        self._require(key, INTENT)
        self._append(key, ABANDONED, {"reason": reason})

    def pending(self) -> list[str]:
        """Return sorted keys requiring reconciliation, never terminal keys."""
        result = []
        for path in self.root.glob("*.jsonl"):
            key = path.name[: -len(".jsonl")]
            if self.state(key) in {INTENT, DISPATCHED}:
                result.append(key)
        return sorted(result)


class ReceiptAdapter(Protocol):
    """Scheduler operations required for exactly-once launch and recovery."""

    def dispatch(self, key: str, spec: dict) -> str:
        """Submit once and return the scheduler's receipt reference."""
        ...

    def lookup(self, key: str) -> dict | None:
        """Return the scheduler's record for key, if one exists."""
        ...


class FakeScheduler(ReceiptAdapter):
    """In-memory scheduler with deterministic crash-injection knobs."""

    def __init__(
        self, *, crash_after_dispatch: bool = False, crash_before_dispatch: bool = False
    ) -> None:
        self.submissions: dict[str, int] = {}
        self.crash_after_dispatch = crash_after_dispatch
        self.crash_before_dispatch = crash_before_dispatch
        self._receipts: dict[str, dict] = {}

    def dispatch(self, key: str, spec: dict) -> str:
        """Record a submission and optionally crash on either side of it."""
        self.submissions.setdefault(key, 0)
        if self.crash_before_dispatch:
            raise SimulatedCrash("crash before dispatch")
        self.submissions[key] += 1
        ref = f"{key}-job-{self.submissions[key]}"
        self._receipts[key] = {"key": key, "receipt_ref": ref, "spec": dict(spec)}
        if self.crash_after_dispatch:
            raise SimulatedCrash("crash after dispatch")
        return ref

    def lookup(self, key: str) -> dict | None:
        """Return the in-memory scheduler receipt, if dispatch occurred."""
        return self._receipts.get(key)


def _receipt_ref(receipt: dict) -> str:
    ref = receipt.get("receipt_ref")
    if not isinstance(ref, str) or not ref:
        raise RunStoreError("scheduler record has no receipt_ref")
    return ref


def _matching_ref(entries: list[dict], receipt: dict) -> str:
    """The journal's dispatched ref, refusing a scheduler record that names a different job."""
    recorded = _recorded_ref(entries)
    found = _receipt_ref(receipt)
    if found != recorded:
        raise RunStoreCorrupt(f"scheduler receipt {found!r} does not match dispatched {recorded!r}")
    return recorded


def _recorded_ref(entries: list[dict]) -> str:
    for entry in reversed(entries):
        if entry["state"] == DISPATCHED:
            return entry["data"]["receipt_ref"]
    raise RunStoreCorrupt("receipted or dispatched journal lacks receipt_ref")


def launch_once(store: RunStore, adapter: ReceiptAdapter, key: str, spec: dict) -> dict:
    """Advance a launch through the only path permitted to dispatch work."""
    current = store.state(key)
    dispatched_now = False
    if current == RECEIPTED:
        entries = store.history(key)
        return {
            "key": key,
            "receipt_ref": _recorded_ref(entries),
            "receipt": entries[-1]["data"]["receipt"],
            "dispatched_now": False,
        }
    if current is None:
        store.record_intent(key, {"spec": spec})
        current = INTENT
    if current == INTENT:
        receipt = adapter.lookup(key)
        if receipt is None:
            ref = adapter.dispatch(key, spec)
            dispatched_now = True
        else:
            ref = _receipt_ref(receipt)
        store.record_dispatched(key, ref)
        current = DISPATCHED
    if current != DISPATCHED:
        raise RunStoreError(f"launch {key} is terminal or invalid: {current}")
    receipt = adapter.lookup(key)
    if receipt is None:
        raise ReceiptUnavailable(f"no scheduler receipt for {key}; outcome unmeasured")
    ref = _matching_ref(store.history(key), receipt)
    store.record_receipt(key, receipt)
    return {
        "key": key,
        "receipt_ref": ref,
        "receipt": receipt,
        "dispatched_now": dispatched_now,
    }


def reconcile(store: RunStore, adapter: ReceiptAdapter) -> list[dict]:
    """Advance pending launches using lookups only; never submit new work."""
    outcomes: list[dict] = []
    for key in store.pending():
        current = store.state(key)
        receipt = adapter.lookup(key)
        if receipt is None:
            outcomes.append({"key": key, "state": current, "status": "unavailable"})
            continue
        if current == INTENT:
            ref = _receipt_ref(receipt)
            store.record_dispatched(key, ref)
        else:
            try:
                ref = _matching_ref(store.history(key), receipt)
            except RunStoreCorrupt as exc:
                outcomes.append(
                    {"key": key, "state": current, "status": "mismatch", "error": str(exc)}
                )
                continue
        store.record_receipt(key, receipt)
        outcomes.append(
            {
                "key": key,
                "state": RECEIPTED,
                "status": "receipted",
                "receipt_ref": ref,
                "receipt": receipt,
            }
        )
    return outcomes
