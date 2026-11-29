"""Joined usage and paired-arm economics, with unmeasured values kept explicit."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from foundationskills.runtime.cost_report import StageUsage, build_cost_report, stage_gpu_hours

STAGE_KINDS = ("skill", "evaluation", "control_plane")


@dataclass(frozen=True)
class UsageRecord:
    run_id: str
    arm: str
    stage: str
    kind: str
    executor: str
    gpus: int | None
    wall_seconds: float | None
    gpu_type: str | None
    tokens_in: int | None
    tokens_out: int | None
    queue_seconds: float | None = None
    verification_seconds: float | None = None
    retries: int = 0
    storage_bytes: int | None = None

    def __post_init__(self) -> None:
        if self.kind not in STAGE_KINDS:
            raise ValueError(f"invalid stage kind: {self.kind!r}")
        for name in ("run_id", "arm", "stage", "executor"):
            if not getattr(self, name):
                raise ValueError(f"{name} must not be empty")
        if self.retries < 0:
            raise ValueError("retries must be nonnegative")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> UsageRecord:
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown usage record keys: {', '.join(sorted(unknown))}")
        return cls(**data)


class UsageLedger:
    def __init__(self, path: Path):
        self.path = path

    def append(self, record: UsageRecord) -> None:
        self._drop_torn_tail()
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record.to_dict(), sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _drop_torn_tail(self) -> None:
        """Cut an unterminated last line (a crashed append that never returned) before appending,
        so the next record cannot fuse with it into a corrupt mid-file line."""
        if not self.path.exists():
            return
        raw = self.path.read_bytes()
        if raw and not raw.endswith(b"\n"):
            with self.path.open("r+b") as handle:
                handle.truncate(raw.rfind(b"\n") + 1)
                handle.flush()
                os.fsync(handle.fileno())

    def records(self) -> list[UsageRecord]:
        raw = self.path.read_bytes() if self.path.exists() else b""
        lines = raw.splitlines(keepends=True)
        if lines and not raw.endswith(b"\n"):
            lines.pop()
        result: list[UsageRecord] = []
        for number, line in enumerate(lines, 1):
            try:
                payload = json.loads(line)
                result.append(UsageRecord.from_dict(payload))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"malformed usage ledger line {number}") from exc
        return result


def _finite(value: object) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError, OverflowError):
        return None


def arm_report(
    records: list[UsageRecord],
    prices_per_gpu_hour: dict[str, float],
    *,
    arm: str,
    gain: float | None = None,
) -> dict[str, object]:
    selected = [record for record in records if record.arm == arm]
    usages = [
        StageUsage(f"{r.run_id}:{r.stage}", r.gpus, r.wall_seconds, r.gpu_type) for r in selected
    ]
    report = build_cost_report(usages, prices_per_gpu_hour, gain=gain)
    by_kind = {kind: 0.0 for kind in STAGE_KINDS}
    for record, usage, row in zip(selected, usages, report["stages"], strict=True):
        if row["status"] == "MEASURED":
            by_kind[record.kind] += stage_gpu_hours(usage) or 0.0
    pairs = [(r.tokens_in, r.tokens_out) for r in selected]
    tokens_ok = bool(selected) and all(
        isinstance(v, int) and not isinstance(v, bool) and v >= 0 for pair in pairs for v in pair
    )
    tokens = {
        "in": sum(pair[0] or 0 for pair in pairs) if tokens_ok else None,
        "out": sum(pair[1] or 0 for pair in pairs) if tokens_ok else None,
        "status": "MEASURED" if tokens_ok else "UNMEASURED",
    }
    report.update(
        arm=arm,
        runs=sorted({r.run_id for r in selected}),
        by_kind=by_kind,
        tokens=tokens,
        retries=sum(r.retries for r in selected),
        executors=sorted({r.executor for r in selected}),
    )
    if not selected:
        report.update(status="UNMEASURED", complete=False, reason="no usage records for arm")
    return report


def paired_economics(
    records: list[UsageRecord],
    prices_per_gpu_hour: dict[str, float],
    outcomes: dict[str, float | None],
    *,
    treatment: str,
    control: str,
) -> dict[str, object]:
    if treatment == control:
        raise ValueError("treatment and control must be different arms")
    values = (_finite(outcomes.get(treatment)), _finite(outcomes.get(control)))
    gain = _finite(values[0] - values[1]) if all(v is not None for v in values) else None
    reports = {
        "treatment": arm_report(records, prices_per_gpu_hour, arm=treatment, gain=gain),
        "control": arm_report(records, prices_per_gpu_hour, arm=control),
    }
    unattributed = sorted({r.run_id for r in records if r.arm not in (treatment, control)})
    reconciled = not unattributed
    reasons: list[str] = []
    for name, report in reports.items():
        if not report["complete"]:
            reasons.append(f"{name} arm is incomplete")
        if report["tokens"]["status"] != "MEASURED":
            reasons.append(f"{name} tokens are UNMEASURED")
    if not reconciled:
        reasons.append("unattributed runs")
    if gain is None:
        reasons.append("gain is missing or invalid")
    cost = _finite(reports["treatment"]["total_cost"])
    if cost is None or cost <= 0.0:
        reasons.append("treatment total cost is not positive")
    gain_per_dollar: float | None = None
    if not reasons and gain is not None and cost is not None:
        gain_per_dollar = gain / cost
        if not math.isfinite(gain_per_dollar):
            gain_per_dollar = None
            reasons.append("non-finite gain per dollar")
    return {
        "treatment": reports["treatment"],
        "control": reports["control"],
        "reconciled": reconciled,
        "unattributed_runs": unattributed,
        "gain": gain,
        "gain_per_dollar": gain_per_dollar,
        "reasons": reasons,
        "status": "MEASURED" if gain_per_dollar is not None else "UNMEASURED",
    }
