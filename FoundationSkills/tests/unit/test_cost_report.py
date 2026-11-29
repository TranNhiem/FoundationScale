"""Unit tests for fail-closed GPU cost reports."""

import math
import unittest

from foundationskills.runtime.cost_report import StageUsage, build_cost_report, stage_gpu_hours


class StageGpuHoursTests(unittest.TestCase):
    """Exercise usage validation and GPU-hour conversion."""

    def test_valid_and_zero_usage(self) -> None:
        self.assertEqual(
            stage_gpu_hours(StageUsage("train", 2, 1800.0, "a100")),
            1.0,
        )
        self.assertEqual(
            stage_gpu_hours(StageUsage("idle", 0, 1800.0, "a100")),
            0.0,
        )
        self.assertEqual(
            stage_gpu_hours(StageUsage("idle", 2, 0.0, "a100")),
            0.0,
        )

    def test_missing_negative_and_non_finite_usage(self) -> None:
        invalid = [
            StageUsage("missing-gpus", None, 1.0, "a100"),
            StageUsage("missing-wall", 1, None, "a100"),
            StageUsage("negative-gpus", -1, 1.0, "a100"),
            StageUsage("negative-wall", 1, -1.0, "a100"),
            StageUsage("nan-wall", 1, math.nan, "a100"),
            StageUsage("infinite-wall", 1, math.inf, "a100"),
            StageUsage("infinite-gpus", 10**400, 1.0, "a100"),
        ]
        for usage in invalid:
            with self.subTest(stage=usage.stage):
                self.assertIsNone(stage_gpu_hours(usage))

    def test_non_finite_gpus_are_rejected(self) -> None:
        usage = StageUsage("nan-gpus", math.nan, 1.0, "a100")  # type: ignore[arg-type]
        self.assertIsNone(stage_gpu_hours(usage))

    def test_overflowing_gpu_hours_are_unmeasured(self) -> None:
        usage = StageUsage("overflow", 10**308, 3600.0, "a100")
        self.assertIsNone(stage_gpu_hours(usage))


class CostReportTests(unittest.TestCase):
    """Exercise measured totals, incomplete reports, and gain reporting."""

    def test_complete_report_and_gain_per_cost(self) -> None:
        report = build_cost_report(
            [
                StageUsage("train", 2, 3600.0, "a100"),
                StageUsage("eval", 1, 1800.0, "h100"),
            ],
            {"a100": 3.0, "h100": 4.0},
            gain=4.0,
        )
        self.assertTrue(report["complete"])
        self.assertEqual(report["status"], "MEASURED")
        self.assertEqual(report["total_gpu_hours"], 2.5)
        self.assertEqual(report["total_cost"], 8.0)
        self.assertEqual(report["gain_per_cost"], 0.5)
        rows = report["stages"]
        self.assertEqual(rows[0]["cost"], 6.0)
        self.assertEqual(rows[1]["cost"], 2.0)
        self.assertTrue(all(row["status"] == "MEASURED" for row in rows))

    def test_missing_price_is_unmeasured_and_never_zero(self) -> None:
        report = build_cost_report(
            [
                StageUsage("known", 2, 3600.0, "a100"),
                StageUsage("unknown", 1, 3600.0, "tpu"),
            ],
            {"a100": 2.0},
            gain=10.0,
        )
        unknown = report["stages"][1]
        self.assertEqual(unknown["status"], "UNMEASURED")
        self.assertIsNone(unknown["price"])
        self.assertIsNone(unknown["cost"])
        self.assertEqual(report["total_gpu_hours"], 2.0)
        self.assertEqual(report["total_cost"], 4.0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["status"], "UNMEASURED")
        self.assertIsNone(report["gain_per_cost"])

    def test_invalid_usage_does_not_contribute_to_totals(self) -> None:
        report = build_cost_report(
            [StageUsage("unobserved", None, 60.0, "a100")],
            {"a100": 2.0},
        )
        row = report["stages"][0]
        self.assertIsNone(row["gpu_hours"])
        self.assertIsNone(row["cost"])
        self.assertEqual(row["status"], "UNMEASURED")
        self.assertEqual(report["total_gpu_hours"], 0.0)
        self.assertEqual(report["total_cost"], 0.0)
        self.assertFalse(report["complete"])

    def test_invalid_prices_are_unmeasured(self) -> None:
        for price in (math.nan, math.inf, -1.0):
            with self.subTest(price=price):
                report = build_cost_report(
                    [StageUsage("train", 1, 3600.0, "a100")],
                    {"a100": price},
                )
                row = report["stages"][0]
                self.assertEqual(row["status"], "UNMEASURED")
                self.assertIsNone(row["price"])
                self.assertIsNone(row["cost"])
                self.assertEqual(report["total_cost"], 0.0)

    def test_non_finite_cost_is_unmeasured(self) -> None:
        report = build_cost_report(
            [StageUsage("overflow", 1, 1e308, "a100")],
            {"a100": 1e308},
        )
        self.assertEqual(report["stages"][0]["status"], "UNMEASURED")
        self.assertIsNone(report["stages"][0]["cost"])
        self.assertFalse(report["complete"])

    def test_gain_requires_finite_gain_and_positive_cost(self) -> None:
        stages = [StageUsage("train", 1, 3600.0, "a100")]
        for gain in (None, math.nan, math.inf, -math.inf):
            with self.subTest(gain=gain):
                report = build_cost_report(stages, {"a100": 2.0}, gain=gain)
                self.assertIsNone(report["gain_per_cost"])

        negative = build_cost_report(stages, {"a100": 2.0}, gain=-4.0)
        self.assertEqual(negative["gain_per_cost"], -2.0)
        zero_cost = build_cost_report(stages, {"a100": 0.0}, gain=4.0)
        self.assertTrue(zero_cost["complete"])
        self.assertIsNone(zero_cost["gain_per_cost"])

    def test_empty_report_is_unmeasured_not_a_measured_zero(self) -> None:
        # No observations: a zero total is the all([]) shape, never a measurement (review 2026-11-30).
        report = build_cost_report([], {}, gain=1.0)
        self.assertEqual(report["stages"], [])
        self.assertEqual(report["total_gpu_hours"], 0.0)
        self.assertEqual(report["total_cost"], 0.0)
        self.assertFalse(report["complete"])
        self.assertEqual(report["status"], "UNMEASURED")
        self.assertIsNone(report["gain_per_cost"])


if __name__ == "__main__":
    unittest.main()
