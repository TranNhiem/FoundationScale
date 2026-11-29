"""Fail-closed approval and GPU-budget policy gate."""

from __future__ import annotations

import fcntl
import hmac
import json
import math
import os
import tempfile
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass(frozen=True)
class ApprovalDecision:
    """A scoped, expiring approval for one exact plan hash."""

    plan_hash: str
    approver: str
    approved_at: str
    expires_at: str
    scope: str


@dataclass(frozen=True)
class GateVerdict:
    """The policy decision and its stable, machine-readable rule identifier."""

    allowed: bool
    reason: str
    rule: str


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        result = float(value)
    except (OverflowError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _parse_utc(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = datetime.fromisoformat(text)
        offset = parsed.utcoffset()
    except ValueError:
        return None
    if parsed.tzinfo is None or offset != timedelta(0):
        return None
    return parsed.astimezone(timezone.utc)


class BudgetController:
    """Durable GPU-hour budget state with atomic, fail-closed updates."""

    _reserve_lock = threading.Lock()

    def __init__(self, root: Path):
        self.root = Path(root)
        self.state_path = self.root / "budget.json"

    def _read_state(self) -> tuple[float, float] | None:
        try:
            with self.state_path.open("r", encoding="utf-8") as stream:
                data = json.load(stream)
        except (OSError, ValueError, TypeError):
            return None
        if not isinstance(data, dict):
            return None
        limit = _number(data.get("limit_gpu_hours"))
        spent = _number(data.get("spent_gpu_hours"))
        if limit is None or spent is None or limit < 0 or spent < 0:
            return None
        return limit, spent

    def remaining(self) -> float | None:
        """Return remaining GPU hours, or None when they cannot be measured."""
        state = self._read_state()
        if state is None:
            return None
        remaining = state[0] - state[1]
        return remaining if math.isfinite(remaining) else None

    def _write(self, limit: float, spent: float) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        descriptor, temporary = tempfile.mkstemp(
            prefix=".budget-", suffix=".tmp", dir=str(self.root)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                json.dump(
                    {"limit_gpu_hours": limit, "spent_gpu_hours": spent},
                    stream,
                    allow_nan=False,
                )
                stream.flush()
                os.fsync(stream.fileno())
            Path(temporary).replace(self.state_path)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def set_limit(self, limit: float) -> bool:
        """Set the budget limit without resetting valid existing expenditure."""
        value = _number(limit)
        if value is None or value < 0:
            return False
        state = self._read_state()
        if state is None:
            if self.state_path.exists():
                return False
            spent = 0.0
        else:
            spent = state[1]
        try:
            self._write(value, spent)
        except (OSError, ValueError, TypeError):
            return False
        return True

    def reserve(self, gpu_hours: float) -> bool:
        """Atomically record a reservation, refusing invalid or excess requests."""
        request = _number(gpu_hours)
        if request is None or request < 0:
            return False
        # Thread lock for this process + flock on a sidecar file for every other process sharing the
        # budget: the read-check-write below must be one critical section or two reservations can
        # both see the same remaining budget and overspend it.
        self.root.mkdir(parents=True, exist_ok=True)
        with self._reserve_lock, (self.root / "budget.lock").open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            state = self._read_state()
            if state is None:
                return False
            limit, spent = state
            if request > limit - spent:
                return False
            try:
                self._write(limit, spent + request)
            except (OSError, ValueError, TypeError):
                return False
            return True


def evaluate(
    *,
    plan_hash: str,
    approval: ApprovalDecision | None,
    scope: str,
    requested_gpu_hours: float | None,
    budget: BudgetController,
    now: datetime,
) -> GateVerdict:
    """Evaluate approval and budget evidence without mutating budget state."""
    malformed = GateVerdict(False, "malformed gate input", "PG-MALFORMED")
    request = _number(requested_gpu_hours) if requested_gpu_hours is not None else None
    if (
        not isinstance(plan_hash, str)
        or not plan_hash
        or not isinstance(scope, str)
        or not scope
        or not isinstance(budget, BudgetController)
        or (requested_gpu_hours is not None and (request is None or request < 0))
        or not isinstance(now, datetime)
        or now.tzinfo is None
        or now.utcoffset() is None
    ):
        return malformed

    expires_at = None
    if approval is not None:
        if not isinstance(approval, ApprovalDecision):
            return malformed
        if (
            not isinstance(approval.plan_hash, str)
            or not approval.plan_hash
            or not isinstance(approval.approver, str)
            or not approval.approver
            or not isinstance(approval.scope, str)
            or not approval.scope
        ):
            return malformed
        expires_at = _parse_utc(approval.expires_at)
        if expires_at is None or _parse_utc(approval.approved_at) is None:
            return malformed

    if approval is None or not hmac.compare_digest(
        approval.plan_hash.encode("utf-8"), plan_hash.encode("utf-8")
    ):
        return GateVerdict(False, "approval is missing or plan hash differs", "PG-HASH")
    if now.astimezone(timezone.utc) >= expires_at:
        return GateVerdict(False, "approval has expired", "PG-EXPIRED")
    if approval.scope != scope:
        return GateVerdict(False, "approval scope does not match", "PG-SCOPE")

    remaining = budget.remaining()
    if request is None or remaining is None:
        return GateVerdict(False, "GPU request or budget is unmeasured", "PG-UNMEASURED")
    if request > remaining:
        return GateVerdict(False, "request exceeds remaining GPU budget", "PG-BUDGET")
    return GateVerdict(True, "approval and budget checks passed", "PG-OK")
