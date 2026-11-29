"""Fail-closed GPU usage and cost reporting."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class StageUsage:
    """Observed GPU usage for one pipeline stage."""

    stage: str
    gpus: int | None
    wall_seconds: float | None
    gpu_type: str | None


def _finite_nonnegative(value: object) -> float | None:
    """Convert a value to a finite, nonnegative float, or return None."""
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(converted) or converted < 0.0:
        return None
    return converted


def stage_gpu_hours(u: StageUsage) -> float | None:
    """Return measured GPU-hours, or None for missing or invalid usage."""
    gpus = _finite_nonnegative(u.gpus)
    wall_seconds = _finite_nonnegative(u.wall_seconds)
    if gpus is None or wall_seconds is None:
        return None
    hours = gpus * wall_seconds / 3600.0
    return hours if math.isfinite(hours) else None


def build_cost_report(
    stages: list[StageUsage],
    prices_per_gpu_hour: dict[str, float],
    *,
    gain: float | None = None,
) -> dict[str, object]:
    """Build a report whose totals include only fully measured stages."""
    rows: list[dict[str, object]] = []
    total_gpu_hours = 0.0
    total_cost = 0.0
    complete = True

    for usage in stages:
        hours = stage_gpu_hours(usage)
        price = None
        if usage.gpu_type is not None:
            price = _finite_nonnegative(prices_per_gpu_hour.get(usage.gpu_type))

        cost: float | None = None
        status = "UNMEASURED"
        if hours is None:
            reason = "missing or invalid GPU usage"
        elif price is None:
            reason = "missing or invalid GPU price"
        else:
            candidate_cost = hours * price
            if not math.isfinite(candidate_cost):
                reason = "non-finite stage cost"
            else:
                cost = candidate_cost
                status = "MEASURED"
                reason = ""
                total_gpu_hours += hours
                total_cost += cost

        complete = complete and status == "MEASURED"
        rows.append(
            {
                "stage": usage.stage,
                "gpu_hours": hours,
                "price": price,
                "cost": cost,
                "status": status,
                "reason": reason,
            }
        )

    if not stages:  # no observations: a zero total is not a measurement
        complete = False
    gain_per_cost: float | None = None
    if complete and gain is not None and math.isfinite(gain) and total_cost > 0.0:
        gain_per_cost = gain / total_cost

    return {
        "stages": rows,
        "total_gpu_hours": total_gpu_hours,
        "total_cost": total_cost,
        "complete": complete,
        "status": "MEASURED" if complete else "UNMEASURED",
        "gain_per_cost": gain_per_cost,
    }
