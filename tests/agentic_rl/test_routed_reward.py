"""reward.kind="routed": several reward kinds in one run, routed per task by reward_kind."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl.config import AgenticConfigRefusal, build_config
from foundationscale.agentic_rl.contracts import Termination
from foundationscale.agentic_rl.harness.base import EpisodeOutcome, EpisodeTask
from foundationscale.agentic_rl.rewards.base import (
    MathRewardFn,
    RewardFnRefusal,
    RoutedRewardFn,
    ScienceRewardFn,
)
from foundationscale.agentic_rl.rewards.math import MathAnswerReward
from foundationscale.agentic_rl.rewards.science import ScienceAnswerReward

REPO = Path(__file__).resolve().parents[2]
MUSIC_CONFIG = REPO / "examples" / "agentic_rl" / "music_s0.json"


def _raw(reward: dict[str, Any]) -> dict[str, Any]:
    raw = json.loads(MUSIC_CONFIG.read_text())
    raw["rollout"]["tasks_path"] = str(REPO / raw["rollout"]["tasks_path"])
    raw["reward"] = reward
    return raw


def _outcome(submitted: str) -> EpisodeOutcome:
    return EpisodeOutcome(
        trajectory_turns=(), prompt_turns=(), termination=Termination.STOP,
        submitted_answer=submitted, abstention_reason=None,
    )  # fmt: skip


def _task(metadata: dict[str, str]) -> EpisodeTask:
    return EpisodeTask(
        uid="t-1", session_id="t-1#0", messages=({"role": "user", "content": "q"},),
        metadata=metadata,
    )  # fmt: skip


def _router() -> RoutedRewardFn:
    return RoutedRewardFn(
        routes={
            "math": MathRewardFn(scorer=MathAnswerReward(), decode=lambda ids: ""),
            "science": ScienceRewardFn(scorer=ScienceAnswerReward(), decode=lambda ids: ""),
        }
    )


def _score(metadata: dict[str, str], answer: str) -> tuple[float | None, str | None]:
    verdict = asyncio.run(_router().score(_task(metadata), _outcome(answer)))
    return verdict.value, verdict.reason


def test_each_task_is_scored_by_its_own_route() -> None:
    assert _score({"reward_kind": "math", "answer": "1/2"}, r"\boxed{0.5}") == (1.0, "correct")
    science = {
        "reward_kind": "science", "checker": "label", "answer": "Paris",
        "choices": '["London", "Paris"]',
    }  # fmt: skip
    assert _score(science, r"\boxed{B}") == (1.0, "correct")  # the letter names Paris
    # The same task routed to math compares "B" with "Paris": routing really matters.
    assert _score({**science, "reward_kind": "math"}, r"\boxed{B}")[0] == 0.0


def test_a_missing_or_unrouted_kind_refuses_by_name() -> None:
    with pytest.raises(RewardFnRefusal, match=r"metadata\['reward_kind'\] is NoneType"):
        _score({"answer": "1"}, r"\boxed{1}")
    with pytest.raises(RewardFnRefusal, match=r"\['math', 'science'\]"):
        _score({"reward_kind": "swe"}, r"\boxed{1}")


def test_router_construction_refusals() -> None:
    with pytest.raises(RewardFnRefusal, match="non-empty mapping"):
        RoutedRewardFn(routes={})
    with pytest.raises(RewardFnRefusal, match="score\\(\\) method"):
        RoutedRewardFn(routes={"math": object()})  # type: ignore[dict-item]
    with pytest.raises(RewardFnRefusal, match="field 'key'"):
        RoutedRewardFn(routes={"math": _router()}, key="")


def test_config_routes_are_validated() -> None:
    config = build_config(_raw({"kind": "routed", "routes": ["math", "science"]}), {})
    assert config.reward.kind == "routed" and config.reward.routes == ("math", "science")
    for bad in ([], ["math", "math"], ["swe"], "math", None):
        with pytest.raises(AgenticConfigRefusal, match="reward.routes"):
            build_config(_raw({"kind": "routed", "routes": bad}), {})
    with pytest.raises(AgenticConfigRefusal, match="never reads it"):
        build_config(_raw({"kind": "math", "routes": ["math"]}), {})
    cli = build_config(_raw({"kind": "routed"}), {"reward.routes": '["science"]'})
    assert cli.reward.routes == ("science",)
    with pytest.raises(AgenticConfigRefusal, match="reward.routes"):
        build_config(_raw({"kind": "routed"}), {"reward.routes": "science"})


def test_real_run_builds_the_router() -> None:
    import foundationscale.agentic_rl.cli as cli_module

    host = cli_module._build_real_run(
        build_config(_raw({"kind": "routed", "routes": ["math", "science"]}), {})
    )
    assert isinstance(host.reward, RoutedRewardFn)
    assert sorted(host.reward.routes) == ["math", "science"]
