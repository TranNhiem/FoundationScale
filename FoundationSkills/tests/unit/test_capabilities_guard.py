from __future__ import annotations

import hashlib
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from foundationskills.runtime.capabilities import (
    Capability,
    DispatchGuard,
    DispatchRequest,
    FakeExecutor,
    run_guarded,
)
from foundationskills.runtime.policy_gate import ApprovalDecision, BudgetController

NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)


def make_approval(
    *, plan_hash: str = "plan-hash", expires_at: str = "2025-01-01T01:00:00+00:00"
) -> ApprovalDecision:
    return ApprovalDecision(
        plan_hash=plan_hash,
        approver="release-manager",
        approved_at="2024-12-31T23:00:00+00:00",
        expires_at=expires_at,
        scope="training",
    )


def make_capability(root: Path) -> Capability:
    return Capability(
        run_id="run-1",
        stage="train",
        write_roots=(str(root),),
        network=False,
        max_gpus=2,
        max_wall_s=60.0,
        tools=("python",),
        expires_at=NOW + timedelta(hours=1),
    )


def make_request(**changes: object) -> DispatchRequest:
    base = DispatchRequest(
        run_id="run-1",
        stage="train",
        plan_hash="plan-hash",
        scope="training",
        gpu_hours=0.25,
        gpus=1,
        wall_s=30.0,
        writes=(),
        needs_network=False,
        tools=("python",),
    )
    return replace(base, **changes)


def _controller(root: Path, limit: float | None) -> BudgetController:
    """A BudgetController under root; limit None leaves the controller state unset (UNMEASURED)."""
    controller = BudgetController(root / "budget")
    if limit is not None:
        assert controller.set_limit(limit)
    return controller


def invoke(
    tmp_path: Path,
    *,
    request: DispatchRequest | None = None,
    decision: ApprovalDecision | None = None,
    controller: BudgetController | None = None,
) -> tuple[dict[str, object], FakeExecutor]:
    if controller is None:
        controller = _controller(tmp_path, 10.0)
    guard = DispatchGuard(controller, tmp_path / "ledger")
    executor = FakeExecutor()
    result = run_guarded(
        guard,
        executor,
        request or make_request(),
        make_capability(tmp_path / "root"),
        decision or make_approval(),
        now=NOW,
    )
    return result, executor


def assert_denied(result: dict[str, object], executor: FakeExecutor, check: str) -> None:
    assert result["dispatched"] is False
    assert result["grant_token"] is None
    denial = result["denial"]
    assert isinstance(denial, dict)
    assert denial["check"] == check
    assert denial["reason"]
    assert denial["fix"]
    assert executor.grants == []


def test_expired_approval_is_denied(tmp_path: Path) -> None:
    decision = make_approval(expires_at="2024-12-31T23:59:59+00:00")
    result, executor = invoke(tmp_path, decision=decision)
    assert_denied(result, executor, "policy_gate")
    assert "PG-EXPIRED" in str(result["denial"])


def test_changed_plan_is_denied(tmp_path: Path) -> None:
    result, executor = invoke(tmp_path, request=make_request(plan_hash="changed"))
    assert_denied(result, executor, "policy_gate")
    assert "PG-HASH" in str(result["denial"])


def test_exhausted_budget_is_denied(tmp_path: Path) -> None:
    controller = _controller(tmp_path, 0.25)
    assert controller.reserve(0.25)
    result, executor = invoke(tmp_path, controller=controller)
    assert_denied(result, executor, "policy_gate")
    assert "PG-BUDGET" in str(result["denial"])


def test_unmeasured_budget_is_denied(tmp_path: Path) -> None:
    result, executor = invoke(tmp_path, controller=_controller(tmp_path, None))
    assert_denied(result, executor, "policy_gate")
    assert "PG-UNMEASURED" in str(result["denial"])


def test_credential_escalation_is_denied(tmp_path: Path) -> None:
    request = make_request(credentials=("production-deployer",))
    result, executor = invoke(tmp_path, request=request)
    assert_denied(result, executor, "credential.escalation")


@pytest.mark.parametrize("traversal", [False, True])
def test_out_of_root_write_is_denied(tmp_path: Path, traversal: bool) -> None:
    root = tmp_path / "root"
    path = root / "nested" / ".." / ".." / "escape.txt" if traversal else tmp_path / "x"
    result, executor = invoke(tmp_path, request=make_request(writes=(str(path),)))
    assert_denied(result, executor, "capability.write_root")


@pytest.mark.parametrize(
    ("changes", "check"),
    [
        ({"needs_network": True}, "capability.network"),
        ({"gpus": 3}, "capability.gpus"),
        ({"wall_s": 61.0}, "capability.wall"),
        ({"tools": ("python", "curl")}, "capability.tools"),
    ],
)
def test_resource_denials(tmp_path: Path, changes: dict[str, object], check: str) -> None:
    result, executor = invoke(tmp_path, request=make_request(**changes))
    assert_denied(result, executor, check)


def test_valid_approval_dispatches_exactly_once(tmp_path: Path) -> None:
    controller = _controller(tmp_path, 10.0)
    ledger = tmp_path / "ledger"
    executor = FakeExecutor()
    arguments = (make_request(), make_capability(tmp_path / "root"), make_approval())
    first = run_guarded(DispatchGuard(controller, ledger), executor, *arguments, now=NOW)
    expected = hashlib.sha256(b"run-1|train|plan-hash").hexdigest()
    assert first == {"dispatched": True, "denial": None, "grant_token": expected}
    assert [grant.token for grant in executor.grants] == [expected]

    second = run_guarded(DispatchGuard(controller, ledger), executor, *arguments, now=NOW)
    assert second["dispatched"] is False
    assert second["grant_token"] is None
    assert second["denial"]["check"] == "approval.reused"
    assert len(executor.grants) == 1
    assert len((ledger / "grants.jsonl").read_text().splitlines()) == 1


def test_concurrent_attempts_with_one_approval_dispatch_once(tmp_path: Path) -> None:
    import threading

    controller = _controller(tmp_path, 10.0)
    ledger = tmp_path / "ledger"
    executor = FakeExecutor()
    arguments = (make_request(), make_capability(tmp_path / "root"), make_approval())
    results: list[dict[str, object]] = []

    def attempt() -> None:
        results.append(
            run_guarded(DispatchGuard(controller, ledger), executor, *arguments, now=NOW)
        )

    threads = [threading.Thread(target=attempt) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert sum(1 for r in results if r["dispatched"]) == 1
    assert len(executor.grants) == 1
