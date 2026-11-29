"""Manifest-verified rubric sets, set calibration, and per-task judge dispatch."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from foundationscale.agentic_rl.harness.base import EpisodeOutcome, EpisodeTask
from foundationscale.agentic_rl.rewards.base import RewardFn, RewardVerdict
from foundationscale.agentic_rl.rewards.judge import (
    JudgeCalibrationRefusal,
    JudgeClient,
    JudgeParseError,
    JudgeRewardFn,
    Rubric,
)

__all__ = ("RubricSet", "RubricSetRewardFn", "require_set_calibrated")


def _bad(where: str, field: str, detail: str) -> JudgeParseError:
    return JudgeParseError(f"{where}: field '{field}' {detail}")


def _string(where: str, field: str, value: object) -> str:
    if not isinstance(value, str) or not value:
        raise _bad(where, field, f"is {value!r}: it must be a non-empty str")
    return value


@dataclass(frozen=True)
class RubricSet:
    """A non-empty, digest-stamped collection whose rubric files were hash-verified."""

    rubric_set_id: str
    digest: str
    _rubrics: dict[str, Rubric] = field(repr=False)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._rubrics))

    def get(self, rubric_id: str) -> Rubric:
        return self._rubrics[rubric_id]

    def __contains__(self, rubric_id: object) -> bool:
        return isinstance(rubric_id, str) and rubric_id in self._rubrics

    @classmethod
    def load(cls, manifest_path: str | Path) -> RubricSet:
        where = "RubricSet.load"
        path = Path(manifest_path)
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as failure:
            raise _bad(
                where, "manifest_path", f"is {str(path)!r} ({type(failure).__name__})"
            ) from None
        if not isinstance(raw, dict):
            raise _bad(where, "document", "must be a JSON object")
        set_id = _string(where, "rubric_set_id", raw.get("rubric_set_id"))
        entries = raw.get("rubrics")
        if not isinstance(entries, list) or not entries:
            raise _bad(where, "rubrics", "must be a non-empty list")
        root = path.parent.resolve()
        rubrics: dict[str, Rubric] = {}
        pairs: list[tuple[str, str]] = []
        for index, entry in enumerate(entries):
            prefix = f"rubrics[{index}]"
            if not isinstance(entry, dict):
                raise _bad(where, prefix, "must be a JSON object")
            rubric_id = _string(where, f"{prefix}.rubric_id", entry.get("rubric_id"))
            if rubric_id in rubrics:
                raise _bad(where, f"{prefix}.rubric_id", f"is {rubric_id!r}: ids must be unique")
            relative = _string(where, f"{prefix}.path", entry.get("path"))
            expected = _string(where, f"{prefix}.sha256", entry.get("sha256"))
            if len(expected) != 64 or any(c not in "0123456789abcdefABCDEF" for c in expected):
                raise _bad(where, f"{prefix}.sha256", "must be 64 hexadecimal characters")
            try:
                resolved = (root / relative).resolve()
            except (OSError, RuntimeError, ValueError) as failure:
                raise _bad(
                    where, f"{prefix}.path", f"is invalid ({type(failure).__name__})"
                ) from None
            if Path(relative).is_absolute() or not resolved.is_relative_to(root):
                raise _bad(where, f"{prefix}.path", f"is {relative!r}: it escapes the manifest dir")
            try:
                data = resolved.read_bytes()
            except OSError as failure:
                raise _bad(
                    where, f"{prefix}.path", f"is unreadable ({type(failure).__name__})"
                ) from None
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected.lower():
                raise _bad(
                    where, f"{prefix}.sha256", f"is {expected!r}: the file hashes to {actual}"
                )
            try:
                rubric = Rubric.from_json(resolved)
            except (OSError, ValueError) as failure:
                raise _bad(
                    where, f"{prefix}.path", f"does not load as a Rubric: {failure}"
                ) from None
            if rubric.rubric_id != rubric_id:
                raise _bad(
                    where,
                    f"{prefix}.rubric_id",
                    f"is {rubric_id!r}: the file declares {rubric.rubric_id!r}",
                )
            rubrics[rubric_id] = rubric
            pairs.append((rubric_id, actual))
        encoded = json.dumps(sorted(pairs), separators=(",", ":")).encode("utf-8")
        return cls(set_id, hashlib.sha256(encoded).hexdigest(), rubrics)


def require_set_calibrated(
    report_path: str | Path,
    rubric_set: RubricSet,
    judge_model: str,
    *,
    min_agreement: float,
    min_n: int,
) -> dict[str, object]:
    """Gate a set report by identity, digest, serving model, measured n, and agreement."""
    where = "require_set_calibrated"
    if not isinstance(rubric_set, RubricSet):
        raise _bad(where, "rubric_set", "must be a RubricSet")
    if not isinstance(judge_model, str) or not judge_model:
        raise _bad(where, "judge_model", "must be a non-empty str")
    if (
        isinstance(min_agreement, bool)
        or not isinstance(min_agreement, (int, float))
        or not math.isfinite(min_agreement)
        or not 0.0 <= min_agreement <= 1.0
    ):
        raise _bad(where, "min_agreement", "must be a finite number in [0.0, 1.0]")
    if isinstance(min_n, bool) or not isinstance(min_n, int) or min_n < 0:
        raise _bad(where, "min_n", "must be an int in [0, +inf), bool excluded")
    try:
        report = json.loads(Path(report_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as failure:
        raise JudgeCalibrationRefusal(
            f"{where}: field 'report_path' is {str(report_path)!r} ({type(failure).__name__})"
        ) from None
    if not isinstance(report, dict):
        raise JudgeCalibrationRefusal(f"{where}: field 'report.document' must be an object")
    required = ("rubric_set_id", "rubric_set_digest", "judge_model", "agreement", "n")
    for name in required:
        if name not in report:
            raise JudgeCalibrationRefusal(f"{where}: field 'report.{name}' is missing")
    expected = {
        "rubric_set_id": rubric_set.rubric_set_id,
        "rubric_set_digest": rubric_set.digest,
        "judge_model": judge_model,
    }
    for name, value in expected.items():
        if report[name] != value:
            raise JudgeCalibrationRefusal(
                f"{where}: field 'report.{name}' is {report[name]!r}: its legal value is {value!r}"
            )
    agreement = report["agreement"]
    if (
        isinstance(agreement, bool)
        or not isinstance(agreement, (int, float))
        or not math.isfinite(agreement)
        or not 0.0 <= agreement <= 1.0
    ):
        raise JudgeCalibrationRefusal(f"{where}: field 'report.agreement' must be in [0.0, 1.0]")
    n = report["n"]
    if isinstance(n, bool) or not isinstance(n, int) or n < 0:
        raise JudgeCalibrationRefusal(f"{where}: field 'report.n' must be a non-negative int")
    if n < min_n:
        raise JudgeCalibrationRefusal(f"{where}: field 'report.n' is {n}: minimum is {min_n}")
    if agreement < min_agreement:
        raise JudgeCalibrationRefusal(
            f"{where}: field 'report.agreement' is {agreement!r}: minimum is {min_agreement}"
        )
    return report


@dataclass(frozen=True)
class RubricSetRewardFn(RewardFn):
    """Dispatch to cached single-rubric judges; transport timeout remains client-owned."""

    rubric_set: RubricSet
    client: JudgeClient
    decode: Callable[[Sequence[int]], str]
    votes: int = 1
    max_spread: float = 0.34
    max_answer_chars: int = 16000
    reference_key: str | None = None
    _cache: dict[str, JudgeRewardFn] = field(default_factory=dict, init=False, repr=False)

    async def score(self, task: EpisodeTask, outcome: EpisodeOutcome) -> RewardVerdict:
        metadata = task.metadata
        rubric_id = metadata.get("rubric_id") if isinstance(metadata, Mapping) else None
        field_name = "task.metadata['rubric_id']"
        if not isinstance(rubric_id, str) or rubric_id not in self.rubric_set:
            raise JudgeParseError(
                f'RubricSetRewardFn.score: field "{field_name}" is {rubric_id!r}: '
                "it must be a string naming a loaded rubric"
            )
        reward = self._cache.get(rubric_id)
        if reward is None:
            reward = JudgeRewardFn(
                client=self.client,
                rubric=self.rubric_set.get(rubric_id),
                decode=self.decode,
                votes=self.votes,
                max_spread=self.max_spread,
                max_answer_chars=self.max_answer_chars,
                reference_key=self.reference_key,
            )
            self._cache[rubric_id] = reward
        return await reward.score(task, outcome)
