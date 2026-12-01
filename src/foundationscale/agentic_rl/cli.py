"""``foundationscale-agentic-rl``: build and run one agentic RL training run from
a declared, provenance-tracked JSON config (see ``config.py``).

Exit taxonomy is EXACTLY the four codes ``train/cli.py`` uses: ``EXIT_PASS``
(0, success), ``EXIT_RED`` (5, a crash -- ``train/cli.py``'s own words: "the
answer train gives for 'crashed'"), ``EXIT_UNMEASURED`` (95, ran but measured
nothing -- the all([]) shape this whole plane refuses as a silent pass),
``EXIT_REFUSE`` (96, a declaration this plane will not honour, caught before
or instead of running). These four literals are RE-DECLARED below rather than
imported from ``train.loop`` -- see that constant block's own comment for why
(``train.loop`` imports torch/transformers at module scope, and importing
from it here would defeat ``--dry-run``'s own "imports no torch" claim before
a single line of ``main()`` ran); a drift test
(``test_cli.py::test_exit_constants_match_train_loops_real_values``) pins
these four values against ``train.loop``'s real ones, in a test process where
that import cost is already paid, so the two sets cannot silently diverge.

Two phases, two different levels of totality, mirroring ``train/cli.py``'s own
split and for the same reason (see its docstring): command-line parsing and
config loading have no other adjudicator and are wrapped in a broad
``except Exception`` here; ``--dry-run``'s object construction and the real
run's construction + ``RLTrainer.run()`` are each wrapped in their OWN
dedicated ``try``/``except`` (catching the plane's own ``ValueError``-rooted
refusals and ``TrainerRefusal`` as REFUSE, anything else as RED) so that a
``SystemExit`` raised deep inside ``RLTrainer.run()`` (``rl.trainer.
_refuse_exit_96``) still passes through untouched -- ``SystemExit`` is a
``BaseException``, never caught by ``except Exception``, so it reaches the
process with the exit code it already carries, exactly as ``train/cli.py``
relies on for its own ``train()`` call.

The real run imports ``transformers.AutoTokenizer`` LAZILY, inside
``_build_real_run``, and nowhere else in this module imports torch or
transformers: everything else this package needs (``RLTrainConfig``,
``RLTrainer``, the engine/env/harness/reward/task machinery) is torch-free by
construction (see each module's own docstring), so ``--dry-run`` -- which
never reaches ``_build_real_run`` -- imports neither.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from foundationscale.agentic_rl.config import (
    AgenticConfigRefusal,
    AgenticRLConfig,
    load_config,
)
from foundationscale.agentic_rl.curriculum import FrontierTaskSource
from foundationscale.agentic_rl.engines.fleet import EngineFleet, EngineServer, EngineServerSpec
from foundationscale.agentic_rl.envs.base import EnvSpec, get_env_backend
from foundationscale.agentic_rl.gemma4_tools import Gemma4ToolCallParser
from foundationscale.agentic_rl.harness.base import ChatTokenizer, EpisodeBudget, SamplingParams
from foundationscale.agentic_rl.harness.gemma4_protocol import (
    from_hf_tokenizer as gemma4_inline_from_hf,
)
from foundationscale.agentic_rl.harness.native_tool_loop import CompactionPolicy, NativeToolLoop
from foundationscale.agentic_rl.host_tools import EngineWorldTools, WorldToolsRegistry
from foundationscale.agentic_rl.rewards.base import (
    MathRewardFn,
    MusicRewardFn,
    RoutedRewardFn,
    ScienceRewardFn,
)
from foundationscale.agentic_rl.rewards.judge import (
    JudgeRewardFn,
    OpenAIJudgeClient,
    Rubric,
    require_calibrated,
)
from foundationscale.agentic_rl.rewards.judge_set import (
    RubricSet,
    RubricSetRewardFn,
    require_set_calibrated,
)
from foundationscale.agentic_rl.rewards.math import MathAnswerReward
from foundationscale.agentic_rl.rewards.music import MusicReward
from foundationscale.agentic_rl.rewards.science import ScienceAnswerReward
from foundationscale.agentic_rl.rewards.swe import SweReward
from foundationscale.agentic_rl.rollout_host import RolloutHost
from foundationscale.agentic_rl.stability import (
    CollapseDetected,
    GuardConfig,
    StabilityGuard,
)
from foundationscale.agentic_rl.tasks import TaskSource
from foundationscale.agentic_rl.tools import (
    HermesJsonToolCallParser,
    QwenXmlToolCallParser,
    ToolCallParser,
    default_tools,
    edit_tools,
)
from foundationscale.agentic_rl.weight_sync import DiskWeightSync
from foundationscale.rl.trainer import RLTrainConfig, RLTrainer, TrainerRefusal

__all__ = ("EXIT_PASS", "EXIT_RED", "EXIT_REFUSE", "EXIT_UNMEASURED", "build_parser", "main")

# SAME VALUES as foundationscale.train.loop's EXIT_PASS/EXIT_RED/EXIT_UNMEASURED/
# EXIT_REFUSE (0/5/95/96) -- re-STATED here rather than imported, deliberately.
# `foundationscale.train.loop` imports torch and transformers at MODULE scope
# (transitively, via `foundationscale.families`), so `from
# foundationscale.train.loop import EXIT_PASS` would import torch the moment
# this module is imported -- defeating --dry-run's own "imports no torch"
# claim before a single line of main() ran. tests/agentic_rl/test_cli.py pins
# these four literals against train.loop's real values (in a test process,
# where that cost is already paid) so the two sets cannot silently drift.
EXIT_PASS = 0
EXIT_RED = 5
EXIT_UNMEASURED = 95
EXIT_REFUSE = 96

_REFUSE_MARKER = "[fs:agentic-rl:refuse]"
_RED_MARKER = "[fs:agentic-rl:red]"
_UNMEASURED_MARKER = "[fs:agentic-rl:unmeasured]"

# Same literal as weight_sync.DiskWeightSync's own private constant (duplicated
# rather than imported -- see config.py's identical constant and comment for
# why). Used only to substitute policy.model_path into the FIRST launch of a
# weight_sync_mode="restart" fleet; config.py's build_config already refuses,
# at config time, a restart-mode config whose engine.command never names it.
_MODEL_PATH_PLACEHOLDER = "{model_path}"

_REDACTED = "<redacted>"


@dataclass(frozen=True)
class _HFChatTokenizer:
    """Adapts a ``transformers`` tokenizer to the ``ChatTokenizer`` protocol via
    ``apply_chat_template(..., tokenize=True)``. Built only on the real-run path
    (see ``_build_real_run``) -- never during ``--dry-run``.
    """

    tokenizer: Any

    def render(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        tools: Sequence[Mapping[str, Any]] | None,
        add_generation_prompt: bool,
    ) -> list[int]:
        rendered = self.tokenizer.apply_chat_template(
            list(messages),
            tools=list(tools) if tools is not None else None,
            add_generation_prompt=add_generation_prompt,
            tokenize=True,
            return_dict=False,
        )
        # transformers 5 can still hand back a BatchEncoding (a mapping carrying
        # "input_ids") -- measured on the first GPU smoke run, where list() of it
        # produced the KEY strings. Read the ids out by name; anything else is
        # refused rather than guessed at.
        if isinstance(rendered, Mapping):
            if "input_ids" not in rendered:
                raise AgenticConfigRefusal(
                    f"tokenizer.apply_chat_template returned a mapping without "
                    f"'input_ids' (keys: {sorted(rendered)}); cannot read token ids"
                )
            rendered = rendered["input_ids"]
        ids = list(rendered)
        if ids and isinstance(ids[0], (list, tuple)):
            if len(ids) != 1:
                raise AgenticConfigRefusal(
                    f"tokenizer.apply_chat_template returned {len(ids)} sequences "
                    f"for 1 conversation; expected exactly 1"
                )
            ids = list(ids[0])
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        decoded = self.tokenizer.decode(list(ids))
        return str(decoded)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="foundationscale-agentic-rl",
        description=(
            "Multi-turn, tool-using agentic RL training from a declared JSON "
            "config. Exit codes: 0 PASS, 5 RED, 95 UNMEASURED, 96 REFUSE."
        ),
    )
    parser.add_argument("--config", required=True, help="path to a JSON config file")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        metavar="dotted.key=value",
        help="override one declared config key; repeatable",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "validate the config and build every object that needs no GPU or "
            "server, print the resolved config with provenance as JSON, and "
            "exit 0 without training"
        ),
    )
    return parser


def _make_parser(parser_name: str) -> ToolCallParser:
    if parser_name == "qwen_xml":
        return QwenXmlToolCallParser()
    if parser_name == "gemma4":
        return Gemma4ToolCallParser()
    return HermesJsonToolCallParser()


def _sampling_params(config: AgenticRLConfig) -> SamplingParams:
    return SamplingParams(
        temperature=config.sampling.temperature,
        top_p=config.sampling.top_p,
        top_k=config.sampling.top_k,
        min_p=config.sampling.min_p,
        presence_penalty=config.sampling.presence_penalty,
        repetition_penalty=config.sampling.repetition_penalty,
        max_new_tokens=config.sampling.max_new_tokens,
    )


def _episode_budget(config: AgenticRLConfig) -> EpisodeBudget:
    return EpisodeBudget(
        step_limit=config.budget.step_limit,
        max_response_tokens=config.budget.max_response_tokens,
        max_observation_chars=config.budget.max_observation_chars,
    )


# The policy's tools run in the same interpreter/image as the trainer and engine. Unless a run
# overrides these keys in env.env, pip refuses to install outside a virtualenv and never reaches an
# index, so an agent cannot `pip install` into (and silently break) the training environment.
# Measured 2026-12-01: rollout installs of pmdarima pulled scikit-learn without joblib, after which
# `transformers` (and so vLLM and the trainer) could no longer import in that container.
TOOL_ENV_DEFAULTS: Mapping[str, str] = MappingProxyType(
    {"PIP_REQUIRE_VIRTUALENV": "1", "PIP_NO_INDEX": "1"}
)


def _env_spec(config: AgenticRLConfig) -> EnvSpec:
    return EnvSpec(
        backend=config.env.backend,
        env={**TOOL_ENV_DEFAULTS, **config.env.env},
        exec_timeout_s=config.env.exec_timeout_s,
        episode_timeout_s=config.env.episode_timeout_s,
        max_output_bytes=config.env.max_output_bytes,
        allow_unsandboxed=config.env.allow_unsandboxed,
        signature=config.env.signature,
    )


def _engine_server_spec(config: AgenticRLConfig) -> EngineServerSpec:
    return EngineServerSpec(
        kind=config.engine.kind,
        command=config.engine.command,
        port=config.engine.port,
        served_model_name=config.engine.served_model_name,
        startup_timeout_s=config.engine.startup_timeout_s,
        request_timeout_s=config.engine.request_timeout_s,
        host=config.engine.host,
        log_dir=config.engine.log_dir,
        reload_mode=config.engine.reload_mode,
        env=config.engine.env,
    )


def _engine_servers(config: AgenticRLConfig) -> tuple[EngineServer, ...]:
    """One EngineServer, or one per ``engine.replica_gpus`` entry (own port and
    CUDA_VISIBLE_DEVICES each)."""
    import dataclasses

    base = _engine_server_spec(config)
    gpus = [g.strip() for g in config.engine.replica_gpus.split(",") if g.strip()]
    if not gpus:
        return (EngineServer(base),)
    servers = []
    for i, gpu in enumerate(gpus):
        port = base.port + i
        command = list(base.command)
        for k in range(len(command) - 1):
            if command[k] == "--port":
                command[k + 1] = str(port)
        env = {**dict(base.env or {}), "CUDA_VISIBLE_DEVICES": gpu}
        servers.append(
            EngineServer(
                dataclasses.replace(base, command=type(base.command)(command), port=port, env=env)
            )
        )
    return tuple(servers)


def _music_reward(config: AgenticRLConfig) -> MusicReward:
    assert config.reward.abc2midi_bin is not None  # build_config requires it for kind="music"
    return MusicReward(abc2midi_bin=config.reward.abc2midi_bin, timeout_s=config.reward.timeout_s)


@dataclass(frozen=True)
class _JudgeSetup:
    """``reward.kind="judge"``: the rubric and client, built only after the calibration
    gate passed (``require_calibrated``) and the key variable (if declared) exists."""

    rubric: Rubric | None
    client: OpenAIJudgeClient
    # Set mode (reward.judge_rubric_set_path): per-task rubrics, set-level calibration.
    rubric_set: RubricSet | None = None


def _judge_setup(config: AgenticRLConfig) -> _JudgeSetup:
    judge = config.reward.judge
    assert judge is not None  # config: required whenever reward.kind == "judge"
    if judge.api_key_env is not None and not os.environ.get(judge.api_key_env):
        # Names the VARIABLE only; its value is never read into a message.
        raise AgenticConfigRefusal(
            f"reward.judge_api_key_env: environment variable {judge.api_key_env!r} is unset or "
            f"empty -- every judge call would abstain, so the run is refused up front"
        )
    rubric: Rubric | None = None
    rubric_set: RubricSet | None = None
    if judge.rubric_set_path is not None:
        rubric_set = RubricSet.load(judge.rubric_set_path)
        require_set_calibrated(
            judge.calibration_path,
            rubric_set,
            judge.model,
            min_agreement=judge.min_agreement,
            min_n=judge.min_n,
        )
    else:
        assert judge.rubric_path is not None  # config: exactly one of the two is set
        rubric = Rubric.from_json(judge.rubric_path)
        require_calibrated(
            judge.calibration_path, rubric, min_agreement=judge.min_agreement, min_n=judge.min_n
        )
    client = OpenAIJudgeClient(
        base_url=judge.base_url,
        model=judge.model,
        api_key_env=judge.api_key_env,
        timeout_s=judge.timeout_s,
    )
    return _JudgeSetup(rubric=rubric, client=client, rubric_set=rubric_set)


def _reward_scorer(
    config: AgenticRLConfig,
) -> (
    MusicReward
    | MathAnswerReward
    | ScienceAnswerReward
    | SweReward
    | _JudgeSetup
    | dict[str, MathAnswerReward | ScienceAnswerReward]
):
    """The scorer ``reward.kind`` names (built without a GPU, so ``--dry-run`` checks it); for
    ``reward.kind="routed"`` one scorer per route."""
    if config.reward.kind == "routed":
        return {
            route: MathAnswerReward() if route == "math" else ScienceAnswerReward()
            for route in config.reward.routes
        }
    if config.reward.kind == "judge":
        return _judge_setup(config)
    if config.reward.kind == "math":
        return MathAnswerReward()
    if config.reward.kind == "science":
        return ScienceAnswerReward()
    if config.reward.kind == "swe":
        return SweReward(
            partial_credit=config.reward.partial_credit,
            format_gate=config.reward.format_gate,
            tamper=config.reward.swe_tamper,
        )
    return _music_reward(config)


def _task_source(config: AgenticRLConfig) -> TaskSource | FrontierTaskSource:
    base = TaskSource(path=config.rollout.tasks_path, seed=config.rollout.seed)
    if config.rollout.curriculum == "frontier":
        return FrontierTaskSource(
            base=base,
            seed=config.rollout.seed,
            min_obs=config.rollout.curriculum_min_obs,
            floor=config.rollout.curriculum_floor,
            state_path=config.rollout.curriculum_state_path,
            revisit_fraction=config.rollout.curriculum_revisit_fraction,
        )
    return base


def _build_non_gpu_objects(config: AgenticRLConfig) -> dict[str, Any]:
    """Validate and build every object ``--dry-run`` can build without a GPU or
    a server running: the tool registry and parser, the sampling/budget/env
    declarations, the (unstarted) engine server and fleet, the reward scorer,
    and the task pool. Raises the plane's own named ``ValueError``-rooted
    refusals on a bad declaration; never imports torch or transformers.
    """
    tools = edit_tools() if config.harness.tools == "default_edit" else default_tools()
    parser = _make_parser(config.harness.parser)
    sampling = _sampling_params(config)
    budget = _episode_budget(config)
    env_spec = _env_spec(config)
    engine_spec = _engine_server_spec(config)
    fleet = EngineFleet(servers=_engine_servers(config))
    reward = _reward_scorer(config)
    tasks = _task_source(config)
    return {
        "tools": tools,
        "parser": parser,
        "sampling": sampling,
        "budget": budget,
        "env_spec": env_spec,
        "engine_spec": engine_spec,
        "fleet": fleet,
        "reward": reward,
        "tasks": tasks,
    }


def _stability_guard(config: AgenticRLConfig) -> StabilityGuard | None:
    """Build the optional collapse guard; refuse a retention that could not keep its peak."""
    stab = config.stability
    if stab is None:
        return None
    if stab.best_k > 0 and config.policy.keep_last < 2:
        raise AgenticConfigRefusal(
            f"stability.best_k is {stab.best_k} but policy.keep_last is "
            f"{config.policy.keep_last}: the checkpoint behind a best rollout is published one "
            f"step earlier, so at least 2 of the newest checkpoints must survive each prune"
        )
    return StabilityGuard(
        GuardConfig(
            ema_alpha=stab.ema_alpha,
            drop_from_peak=stab.drop_from_peak,
            min_steps=stab.min_steps,
            best_k=stab.best_k,
            action=stab.action,
        )
    )


def _media_renderer(config: AgenticRLConfig, load_processor: Any = None) -> Any:
    """MM-1b: the rollout-side image renderer, wired from ``trainer.media_cas_root``.

    One key drives both sides -- the harness renders prompt images from that CAS and the
    trainer re-collates pixels from the same CAS -- so the two cannot disagree on where the
    bytes live. ``None`` (no media_cas_root) leaves the harness text-only, and a task row
    carrying ``prompt_media`` is then refused by NativeToolLoop rather than silently
    stripped of its images.
    """
    cas_root = config.trainer.get("media_cas_root")
    if cas_root is None:
        return None
    if config.harness.parser != "gemma4":
        raise AgenticConfigRefusal(
            f"trainer.media_cas_root is set but harness.parser is {config.harness.parser!r}: "
            "media episodes require the gemma4 parser (inline observations)"
        )
    if not os.path.isdir(str(cas_root)):  # noqa: PTH112 -- cli.py uses os.path throughout
        raise AgenticConfigRefusal(f"trainer.media_cas_root is {cas_root!r}: not a directory")
    from foundationscale.agentic_rl.harness.media_render import MediaPromptRenderer

    if load_processor is None:
        from transformers import AutoProcessor  # lazy: only the real-run media path needs it

        load_processor = AutoProcessor.from_pretrained
    return MediaPromptRenderer(
        processor=load_processor(config.policy.model_path), cas_root=str(cas_root)
    )


def _build_real_run(config: AgenticRLConfig) -> RolloutHost:
    """Build the full real-run object graph: tokenizer, the ``ChatTokenizer``
    adapter over it, the harness, the (unstarted) engine fleet, the
    environment backend and the reward adapter -- everything
    ``RolloutHost.rollout(step)`` needs. Starting the fleet and running the
    trainer are the caller's job (see ``_run``), so this function never talks
    to a GPU or a socket either.
    """
    from transformers import AutoTokenizer  # lazy: only this real-run path needs it

    tokenizer = AutoTokenizer.from_pretrained(config.policy.model_path)
    chat_tokenizer: ChatTokenizer = _HFChatTokenizer(tokenizer=tokenizer)
    # Gemma-4 answers tool calls inline in the model's own turn; refuses a tokenizer that
    # lacks the protocol's marker tokens rather than dropping every tool result.
    inline = gemma4_inline_from_hf(tokenizer) if config.harness.parser == "gemma4" else None
    world = EngineWorldTools(config.harness.tool_world) if config.harness.tool_world else None
    base_tools = edit_tools() if config.harness.tools == "default_edit" else default_tools()
    loop_tools = (
        {"submit": base_tools["submit"], **world.specs()} if world is not None else base_tools
    )
    # Per-task world routing (harness.tool_worlds): world tasks get submit + their world's tools.
    world_registry = (
        WorldToolsRegistry(config.harness.tool_worlds) if config.harness.tool_worlds else None
    )
    harness = NativeToolLoop(
        tools=loop_tools,
        host_tools=world,
        world_tools=world_registry,
        parser=_make_parser(config.harness.parser),
        tokenizer=chat_tokenizer,
        sampling=_sampling_params(config),
        advertise_tools=config.harness.tools in ("default", "default_edit"),
        inline_observations=inline,
        compaction=(
            None
            if config.harness.compaction == "off"
            else CompactionPolicy(
                mode=config.harness.compaction,
                trigger_tokens=config.harness.compaction_trigger_tokens,
                keep_turns=config.harness.compaction_keep_turns,
                max_segments=config.harness.compaction_max_segments,
                episode_tokens=config.harness.compaction_episode_tokens or None,
            )
        ),
        media_renderer=_media_renderer(config),
    )
    fleet = EngineFleet(servers=_engine_servers(config))
    scorer = _reward_scorer(config)
    reward: (
        MusicRewardFn
        | MathRewardFn
        | ScienceRewardFn
        | SweReward
        | JudgeRewardFn
        | RubricSetRewardFn
        | RoutedRewardFn
    )
    if isinstance(scorer, dict):
        reward = RoutedRewardFn(
            routes={
                route: (
                    MathRewardFn(scorer=sub, decode=chat_tokenizer.decode)
                    if isinstance(sub, MathAnswerReward)
                    else ScienceRewardFn(scorer=sub, decode=chat_tokenizer.decode)
                )
                for route, sub in scorer.items()
            }
        )
    elif isinstance(scorer, _JudgeSetup):
        judge = config.reward.judge
        assert judge is not None
        if scorer.rubric_set is not None:
            reward = RubricSetRewardFn(
                rubric_set=scorer.rubric_set,
                client=scorer.client,
                decode=chat_tokenizer.decode,
                votes=judge.votes,
                max_spread=judge.max_spread,
            )
        else:
            assert scorer.rubric is not None
            reward = JudgeRewardFn(
                client=scorer.client,
                rubric=scorer.rubric,
                decode=chat_tokenizer.decode,
                votes=judge.votes,
                max_spread=judge.max_spread,
            )
    elif isinstance(scorer, SweReward):
        reward = scorer  # reads the verify() report in outcome.metadata; needs no decoding
    elif isinstance(scorer, MathAnswerReward):
        reward = MathRewardFn(scorer=scorer, decode=chat_tokenizer.decode)
    elif isinstance(scorer, ScienceAnswerReward):
        reward = ScienceRewardFn(scorer=scorer, decode=chat_tokenizer.decode)
    else:
        reward = MusicRewardFn(scorer=scorer, decode=chat_tokenizer.decode)
    # save_fn stays None: RolloutHost.publish() builds its OWN save around the
    # real model/tokenizer/ctx it receives from RLTrainer.run() (via
    # rl.distributed.save_checkpoint), never through weight_sync.save_fn --
    # see rollout_host.py's and weight_sync.py's own docstrings for why no
    # closure built HERE, before the policy exists, could serve that call.
    weight_sync = DiskWeightSync(
        publish_root=config.publish_root,
        fleet=fleet,
        mode=config.engine.weight_sync_mode,
        keep_last=config.policy.keep_last,
        archive_every=config.policy.archive_every,
    )
    guard = _stability_guard(config)
    return RolloutHost(
        tasks=_task_source(config),
        tasks_per_step=config.rollout.tasks_per_step,
        group_size=config.rollout.group_size,
        harness=harness,
        env_backend=get_env_backend(config.env.backend),
        env_spec=_env_spec(config),
        reward=reward,
        budget=_episode_budget(config),
        max_concurrency=config.rollout.max_concurrency,
        fleet=fleet,
        group_by_harness=config.rollout.group_by_harness,
        weight_sync=weight_sync,
        sharding=config.trainer["sharding"],
        declared_max_infra_rate=config.rollout.max_infra_rate,
        async_prefetch=config.rollout.async_prefetch,
        prefetch_limit=config.trainer.get("max_steps") if config.rollout.async_prefetch else None,
        engine_recovery_retries=config.rollout.engine_recovery_retries,
        recovery_rerun=config.rollout.recovery_rerun,
        dynamic_sampling=config.rollout.dynamic_sampling,
        max_refill_rounds=config.rollout.max_refill_rounds,
        publish_deadline_s=config.rollout.publish_deadline_s,
        episode_deadline_s=config.rollout.episode_deadline_s,
        trace_dir=config.rollout.trace_dir,
        declared_max_lag=config.engine.max_policy_lag,
        servable_base_model_dir=(
            config.policy.model_path if config.policy.servable_publish else None
        ),
        guard=guard,
    )


def _print_refusal(exc: Exception) -> None:
    print(f"{_REFUSE_MARKER} declaration rejected: {exc}")


def _print_red(exc: Exception, *, where: str) -> None:
    traceback.print_exc(file=sys.stderr)
    print(
        f"{_RED_MARKER} unhandled {type(exc).__name__} {where}: {exc}. Adjudicated "
        f"RED (5) rather than allowed to exit 1, which sits outside the 0/5/95/96 "
        f"contract. Full traceback on stderr"
    )


def _redact_env_values(payload: dict[str, Any]) -> dict[str, Any]:
    """Return ``config.as_json()``'s dict with every VALUE in ``engine.env`` and
    ``env.env`` replaced by ``"<redacted>"`` -- keys, and every other field
    (including ``provenance``, which names only the SOURCE of each key, never a
    secret), are left untouched.

    ``--dry-run`` prints THIS redacted copy, never the real one: both are
    explicit env allow-lists a config may declare to carry secrets (API tokens,
    credentials) into the engine/env subprocess's environment, and printing
    them verbatim would leak them into the run's log.
    """
    redacted = dict(payload)
    for section in ("engine", "env"):
        section_dict = dict(redacted[section])
        section_dict["env"] = dict.fromkeys(section_dict.get("env", {}), _REDACTED)
        redacted[section] = section_dict
    return redacted


def _start_fleet_for_initial_launch(fleet: EngineFleet, config: AgenticRLConfig) -> None:
    """Start every server in ``fleet`` for the run's FIRST launch.

    ``weight_sync_mode="reload_endpoint"`` (the default): unchanged, starts every
    server with its declared ``spec.command`` verbatim via ``EngineFleet.start_all``.

    ``weight_sync_mode="restart"``: substitutes ``config.policy.model_path`` for
    the declared ``"{model_path}"`` placeholder in each ``EngineServer``'s command,
    for this ONE launch -- mirroring ``weight_sync.DiskWeightSync._restart_push``'s
    own substitution, which otherwise only runs on a LATER restart (after the
    first published checkpoint). Without this, the fleet's first ``EngineServer.
    start()`` would launch with the placeholder reaching the engine verbatim as
    an argv entry, crashing before any rollout runs. ``server.spec`` itself is
    NEVER mutated (the same "declared template survives" contract
    ``_restart_push`` keeps) -- only this one launch's command is substituted.
    A failure partway through leaves earlier servers running, exactly like
    ``EngineFleet.start_all``'s own documented contract (the caller decides
    whether to ``stop_all``).
    """
    if config.engine.weight_sync_mode != "restart":
        fleet.start_all()
        return
    for server in fleet.servers:
        # cli.py's _build_real_run only ever builds EngineServer (never the
        # legacy SGLangServer, which has no declared command/placeholder) --
        # config.py's build_config also already refuses, at config time, a
        # weight_sync_mode="restart" config whose engine.command does not
        # declare the placeholder, so every server reached here has one.
        assert isinstance(server, EngineServer)
        substituted_command = tuple(
            part.replace(_MODEL_PATH_PLACEHOLDER, config.policy.model_path)
            for part in server.spec.command
        )
        server.start(command=substituted_command)


def _dry_run(config: AgenticRLConfig) -> int:
    try:
        _build_non_gpu_objects(config)
    except ValueError as exc:
        _print_refusal(exc)
        return EXIT_REFUSE
    except Exception as exc:  # noqa: BLE001 -- adjudicated RED, see module docstring
        _print_red(exc, where="during --dry-run")
        return EXIT_RED
    payload = _redact_env_values(config.as_json())
    print(json.dumps(payload, indent=2, sort_keys=True, default=str))
    return EXIT_PASS


def _unscorable_sampling(config: AgenticRLConfig) -> list[str]:
    """Sampling settings the trainer cannot reproduce when scoring (named, in order)."""
    sampling = config.sampling
    bad = []
    if sampling.min_p != 0.0:
        bad.append(f"sampling.min_p={sampling.min_p!r} (neutral 0.0)")
    if sampling.presence_penalty != 0.0:
        bad.append(f"sampling.presence_penalty={sampling.presence_penalty!r} (neutral 0.0)")
    if sampling.repetition_penalty != 1.0:
        bad.append(f"sampling.repetition_penalty={sampling.repetition_penalty!r} (neutral 1.0)")
    return bad


def _run(config: AgenticRLConfig) -> int:
    try:
        host = _build_real_run(config)
    except ValueError as exc:
        _print_refusal(exc)
        return EXIT_REFUSE
    except Exception as exc:  # noqa: BLE001 -- adjudicated RED, see module docstring
        _print_red(exc, where="building the run")
        return EXIT_RED

    max_steps = config.trainer["max_steps"]
    if max_steps > 1 and host.weight_sync is None and not config.engine.allow_stale_policy:
        # Named, explicit guard -- never relied on as a mere invariant of
        # _build_real_run always supplying a DiskWeightSync (see the module
        # docstring): running more than one step with no weight sync wired
        # means the fleet keeps serving the INITIAL weights forever, so every
        # rollout after the first is silently off-policy. engine.
        # allow_stale_policy=true is the explicit, provenance-recorded opt-in
        # out of this refusal.
        print(
            f"{_REFUSE_MARKER} declaration rejected: trainer.max_steps={max_steps} > 1 "
            f"with no weight sync wired: the engine fleet would keep serving the "
            f"policy's INITIAL weights for every step, making every rollout after "
            f"the first silently off-policy. Declare engine.allow_stale_policy=true "
            f"to run anyway (e.g. for a deliberate smoke test), or wire weight sync."
        )
        return EXIT_REFUSE

    if max_steps > 1 and config.rollout.max_infra_rate is None:
        # Undeclared, the ROLLOUT infra gate can only abstain (NOT_ESTABLISHED) every
        # step. Measured: a hung vLLM engine turned every trajectory into an infra
        # failure and the run still ended EXIT 0 having trained nothing.
        print(
            f"{_REFUSE_MARKER} declaration rejected: trainer.max_steps={max_steps} > 1 "
            f"with no rollout.max_infra_rate: the infra gate would have no bound to "
            f"adjudicate, so a dead engine or sandbox pool would fail every rollout "
            f"silently. Declare the fraction of infra-failed trajectories a step may "
            f"tolerate (0.25 suits single-turn tasks; sandboxed multi-turn runs may "
            f"need 0.3-0.5)."
        )
        return EXIT_REFUSE

    unscorable = _unscorable_sampling(config)
    if unscorable:
        # The trainer scores tokens with the engine's temperature / top-k / top-p
        # (RLTrainConfig.score_*); anything else reshaping the sampled distribution
        # would leave every update off-policy with no way to correct it.
        print(
            f"{_REFUSE_MARKER} declaration rejected: {', '.join(unscorable)}: the "
            f"trainer can score tokens only under temperature, top_k and top_p, so "
            f"training on rollouts sampled this way would be silently off-policy. "
            f"Set them to their neutral values for training."
        )
        return EXIT_REFUSE

    assert host.fleet is not None  # _build_real_run always supplies one
    fleet = host.fleet
    try:
        _start_fleet_for_initial_launch(fleet, config)
        trainer_config = RLTrainConfig(
            model=config.policy.model_path,
            algorithm=config.policy.algorithm,
            rollout_source=host,
            score_temperature=config.sampling.temperature,
            score_top_p=config.sampling.top_p,
            score_top_k=config.sampling.top_k,
            **config.trainer,
        )
        reports = RLTrainer(trainer_config).run()
    except TrainerRefusal as exc:
        _print_refusal(exc)
        return EXIT_REFUSE
    except CollapseDetected as exc:
        print(f"[fs:agentic-rl:collapse] {exc}", file=sys.stderr, flush=True)
        return EXIT_RED
    except Exception as exc:  # noqa: BLE001 -- adjudicated RED, see module docstring
        _print_red(exc, where="running the trainer")
        return EXIT_RED
    finally:
        # A failed start_all() leaves earlier servers running (EngineFleet's
        # own documented contract); stop_all() is idempotent per server, so
        # this cleans up a partial start exactly as fully as a complete one.
        fleet.stop_all()

    if not reports:
        print(
            f"{_UNMEASURED_MARKER} run() completed but reported 0 steps: nothing "
            f"was measured -- the all([]) shape this plane refuses as a silent pass"
        )
        return EXIT_UNMEASURED
    return EXIT_PASS


def main(argv: Sequence[str] | None = None) -> int:
    """Bind the command line and config, then hand off to ``_dry_run``/``_run``.

    Mirrors ``train/cli.py``'s own split exactly (see its docstring for the
    full reasoning): the pre-handoff region (parsing, config loading) is
    wrapped in one broad ``except Exception`` here because nothing else
    adjudicates it; the handoff itself is NOT wrapped here, because
    ``_dry_run``/``_run`` are each already total over 0/5/95/96 on their own.
    """
    try:
        parser = build_parser()
        try:
            args = parser.parse_args(argv)
        except SystemExit as exc:
            if exc.code is None or exc.code == 0:
                raise
            print(
                f"{_REFUSE_MARKER} declaration rejected: the command line did not "
                f"parse (argparse exit {exc.code}); its own diagnosis is on stderr "
                f"above this line"
            )
            return EXIT_REFUSE
        try:
            config = load_config(args.config, args.set_overrides)
        except AgenticConfigRefusal as exc:
            print(f"{_REFUSE_MARKER} config refused: {exc}")
            return EXIT_REFUSE
    except Exception as exc:  # noqa: BLE001 -- adjudicated RED, see module docstring
        _print_red(exc, where="escaped command-line binding")
        return EXIT_RED

    if args.dry_run:
        return _dry_run(config)
    return _run(config)


if __name__ == "__main__":
    raise SystemExit(main())
