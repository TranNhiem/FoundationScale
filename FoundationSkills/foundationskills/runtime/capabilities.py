"""FSK-platform-06 inc. 1: run-scoped dispatch capabilities checked before any dispatch."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from foundationskills.runtime.policy_gate import ApprovalDecision, BudgetController, evaluate


@dataclass(frozen=True)
class Capability:
    run_id: str
    stage: str
    write_roots: tuple[str, ...]
    network: bool
    max_gpus: int
    max_wall_s: float
    tools: tuple[str, ...]
    expires_at: datetime

    def __post_init__(self) -> None:
        if not self.write_roots or any(
            not root or not Path(root).is_absolute() for root in self.write_roots
        ):
            raise ValueError("write_roots must contain only non-empty absolute paths")
        if self.max_gpus < 0 or self.max_wall_s < 0:
            raise ValueError("capability limits cannot be negative")
        offset = self.expires_at.utcoffset()
        if self.expires_at.tzinfo is None or offset is None or offset.total_seconds() != 0:
            raise ValueError("expires_at must be timezone-aware UTC")


@dataclass(frozen=True)
class DispatchRequest:
    run_id: str
    stage: str
    plan_hash: str
    scope: str
    gpu_hours: float
    gpus: int
    wall_s: float
    writes: tuple[str, ...]
    needs_network: bool
    tools: tuple[str, ...]
    credentials: tuple[str, ...] = ()


@dataclass(frozen=True)
class Denial:
    check: str
    reason: str
    fix: str


@dataclass(frozen=True)
class Grant:
    run_id: str
    stage: str
    token: str


def _within(path: str, roots: tuple[str, ...]) -> bool:
    target = Path(os.path.realpath(os.path.normpath(path)))
    return any(target.is_relative_to(Path(os.path.realpath(root))) for root in roots)


class DispatchGuard:
    def __init__(self, budget: BudgetController, ledger_dir: Path) -> None:
        self.budget = budget
        ledger_dir.mkdir(parents=True, exist_ok=True)
        self.ledger = ledger_dir / "grants.jsonl"

    def authorize(
        self,
        request: DispatchRequest,
        capability: Capability,
        approval: ApprovalDecision | None,
        *,
        now: datetime,
        allowed_credentials: frozenset[str] = frozenset(),
    ) -> Grant | Denial:
        deny = Denial
        if request.run_id != capability.run_id or request.stage != capability.stage:
            return deny("capability.run", "run/stage mismatch", "use the matching capability")
        if now.tzinfo is None or now.utcoffset() is None:
            return deny("capability.expired", "now is naive", "pass aware UTC now")
        if now >= capability.expires_at:
            return deny("capability.expired", "capability expired", "issue a fresh capability")
        verdict = evaluate(
            plan_hash=request.plan_hash,
            approval=approval,
            scope=request.scope,
            requested_gpu_hours=request.gpu_hours,
            budget=self.budget,
            now=now,
        )
        if not verdict.allowed:
            code = getattr(verdict, "code", getattr(verdict, "rule", "PG-UNKNOWN"))
            reason = f"{code}: {verdict.reason}"
            return deny("policy_gate", reason, "fix plan/scope/expiry or GPU hours")
        if not all(_within(path, capability.write_roots) for path in request.writes):
            return deny("capability.write_root", "outside write roots", "use a configured root")
        if request.needs_network and not capability.network:
            return deny("capability.network", "network denied", "use a network capability")
        if request.gpus < 0 or request.gpus > capability.max_gpus:
            return deny("capability.gpus", "GPU limit exceeded", "request fewer GPUs")
        if request.wall_s < 0 or request.wall_s > capability.max_wall_s:
            return deny("capability.wall", "wall limit exceeded", "request less wall time")
        if any(tool not in capability.tools for tool in request.tools):
            return deny("capability.tools", "tool not allowed", "amend capability or remove it")
        if not set(request.credentials) <= allowed_credentials:
            return deny("credential.escalation", "credential not allowed", "remove it or allow it")
        key = {"run_id": request.run_id, "stage": request.stage, "plan_hash": request.plan_hash}
        # Ledger check, budget reservation and grant record are ONE critical section across threads
        # and processes; otherwise two callers holding the same approval could both be granted.
        with (self.ledger.parent / "grants.lock").open("a") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            return self._grant_once(request, key)

    def _grant_once(self, request: DispatchRequest, key: dict[str, str]) -> Grant | Denial:
        deny = Denial
        try:
            with self.ledger.open(encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
        except FileNotFoundError:
            records = []
        except (OSError, ValueError):
            return deny("approval.reused", "grant ledger unreadable", "repair grants.jsonl")
        if any(isinstance(r, dict) and key.items() <= r.items() for r in records):
            return deny("approval.reused", "grant already recorded", "use a new run/stage/plan")
        if not self.budget.reserve(request.gpu_hours):
            return deny("budget", "GPU reservation failed", "reduce hours or raise budget")
        token = hashlib.sha256(
            f"{request.run_id}|{request.stage}|{request.plan_hash}".encode()
        ).hexdigest()
        try:
            with self.ledger.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({**key, "token": token}, sort_keys=True) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
        except OSError:
            return deny("grant.record", "cannot persist grant", "restore a writable ledger")
        return Grant(request.run_id, request.stage, token)


class FakeExecutor:
    def __init__(self) -> None:
        self.grants: list[Grant] = []

    def dispatch(self, grant: Grant) -> None:
        if not isinstance(grant, Grant):
            raise ValueError("FakeExecutor accepts only a Grant")
        self.grants.append(grant)


def run_guarded(
    guard: DispatchGuard,
    executor: FakeExecutor,
    request: DispatchRequest,
    capability: Capability,
    approval: ApprovalDecision | None,
    *,
    now: datetime,
    allowed_credentials: frozenset[str] = frozenset(),
) -> dict[str, object]:
    result = guard.authorize(
        request, capability, approval, now=now, allowed_credentials=allowed_credentials
    )
    if isinstance(result, Denial):
        return {"dispatched": False, "denial": asdict(result), "grant_token": None}
    executor.dispatch(result)
    return {"dispatched": True, "denial": None, "grant_token": result.token}
