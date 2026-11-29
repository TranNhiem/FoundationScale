"""Unit tests for the fail-closed policy gate and durable budget."""

import json
import math
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from foundationskills.runtime.policy_gate import (
    ApprovalDecision,
    BudgetController,
    evaluate,
)

NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)


class PolicyGateTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.budget = BudgetController(self.root)
        self.assertTrue(self.budget.set_limit(10.0))

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def approval(self, **changes: object) -> ApprovalDecision:
        values = {
            "plan_hash": "plan-abc",
            "approver": "reviewer",
            "approved_at": "2024-12-31T00:00:00Z",
            "expires_at": "2025-01-02T00:00:00+00:00",
            "scope": "training",
        }
        values.update(changes)
        return ApprovalDecision(**values)

    def verdict(self, **changes: object):
        arguments = {
            "plan_hash": "plan-abc",
            "approval": self.approval(),
            "scope": "training",
            "requested_gpu_hours": 1.0,
            "budget": self.budget,
            "now": NOW,
        }
        arguments.update(changes)
        return evaluate(**arguments)

    def test_ok_and_evaluation_does_not_reserve(self) -> None:
        before = self.budget.state_path.read_bytes()
        result = self.verdict()
        self.assertTrue(result.allowed)
        self.assertEqual(result.rule, "PG-OK")
        self.assertEqual(self.budget.remaining(), 10.0)
        self.assertEqual(self.budget.state_path.read_bytes(), before)

    def test_missing_and_changed_hash_deny(self) -> None:
        self.assertEqual(self.verdict(approval=None).rule, "PG-HASH")
        changed = self.verdict(approval=self.approval(plan_hash="other"))
        self.assertFalse(changed.allowed)
        self.assertEqual(changed.rule, "PG-HASH")

    def test_expiry_denies_at_expiration_instant(self) -> None:
        approval = self.approval(expires_at=NOW.isoformat())
        result = self.verdict(approval=approval, now=NOW - timedelta(seconds=1))
        self.assertEqual(result.rule, "PG-OK")
        self.assertEqual(self.verdict(approval=approval).rule, "PG-EXPIRED")

    def test_scope_mismatch_denies(self) -> None:
        result = self.verdict(scope="evaluation")
        self.assertFalse(result.allowed)
        self.assertEqual(result.rule, "PG-SCOPE")

    def test_malformed_inputs_deny_before_other_rules(self) -> None:
        cases = (
            {"requested_gpu_hours": math.nan},
            {"requested_gpu_hours": -1.0},
            {"approval": self.approval(expires_at="not-a-date")},
            {"approval": self.approval(approved_at="2025-01-01T00:00:00+01:00")},
            {"now": NOW.replace(tzinfo=None)},
            {"approval": None, "requested_gpu_hours": math.inf},
        )
        for changes in cases:
            with self.subTest(changes=changes):
                self.assertEqual(self.verdict(**changes).rule, "PG-MALFORMED")

    def test_unmeasured_request_and_missing_budget_deny(self) -> None:
        self.assertEqual(self.verdict(requested_gpu_hours=None).rule, "PG-UNMEASURED")
        missing = BudgetController(self.root / "missing")
        result = self.verdict(budget=missing)
        self.assertFalse(result.allowed)
        self.assertEqual(result.rule, "PG-UNMEASURED")

    def test_unreadable_or_nonfinite_budget_denies_as_unmeasured(self) -> None:
        for contents in ("{", "[]", '{"limit_gpu_hours": NaN, "spent_gpu_hours": 0}'):
            with self.subTest(contents=contents):
                self.budget.state_path.write_text(contents, encoding="utf-8")
                self.assertIsNone(self.budget.remaining())
                self.assertEqual(self.verdict().rule, "PG-UNMEASURED")

    def test_over_budget_denies_and_equal_remaining_is_allowed(self) -> None:
        self.assertEqual(self.verdict(requested_gpu_hours=10.1).rule, "PG-BUDGET")
        self.assertEqual(self.verdict(requested_gpu_hours=10.0).rule, "PG-OK")

    def test_reserve_refuses_invalid_and_excess_requests(self) -> None:
        for request in (math.nan, math.inf, -math.inf, -0.1, 10.1):
            with self.subTest(request=request):
                self.assertFalse(self.budget.reserve(request))
        self.assertEqual(self.budget.remaining(), 10.0)
        self.assertTrue(self.budget.reserve(2.5))
        self.assertEqual(self.budget.remaining(), 7.5)
        self.assertEqual(BudgetController(self.root).remaining(), 7.5)
        state = json.loads(self.budget.state_path.read_text(encoding="utf-8"))
        self.assertEqual(state["spent_gpu_hours"], 2.5)

    def test_set_limit_refuses_invalid_values_without_mutation(self) -> None:
        for limit in (math.nan, math.inf, -1.0):
            with self.subTest(limit=limit):
                self.assertFalse(self.budget.set_limit(limit))
        self.assertEqual(self.budget.remaining(), 10.0)
        self.assertTrue(self.budget.reserve(2.0))
        self.assertTrue(self.budget.set_limit(12.0))
        self.assertEqual(self.budget.remaining(), 10.0)


if __name__ == "__main__":
    unittest.main()
