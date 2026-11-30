"""``AgenticRLConfig``: declared, provenance-tracked configuration for one
FoundationScale agentic RL run, parsed from a JSON file plus repeatable
``--set dotted.key=value`` command-line overrides.

Every leaf value resolves from exactly one of three sources, recorded in
``AgenticRLConfig.provenance`` keyed by its dotted path: ``"cli"`` (a ``--set``
override), ``"config"`` (the JSON file), or ``"default"`` (neither supplied --
the field's own declared default). This is the doctrine ``train/cli.py``
applies to its own declared axes, carried into this plane: a run's manifest
must be able to say WHERE every knob's value came from, never merely what it
is. An unknown key, a value of the wrong type, or a missing REQUIRED key is
refused by :class:`AgenticConfigRefusal`, naming the exact dotted key -- this
module imports no torch and no transformers (``RLTrainConfig`` itself has no
such import at module scope; see its own module for where the lazy imports
live), so building a declared, provenance-tracked config is possible, and
required of ``--dry-run``, before touching a GPU.

Every ``--set`` override is also required to land somewhere: after every
section is built, :func:`build_config` refuses (naming the exact dotted
key(s)) any override that no field resolver above ever read -- an unknown
section, a field name typo'd within a known section, or a key this loader
declares not ``--set``-able at all (``engine.env``/``env.env``'s mapping
values, ``engine.command``'s full argv). Before this check existed, such an
override was silently dropped: the run proceeded as if ``--set`` had never
been given, with provenance still claiming the config file's (or default's)
value.

``trainer{}`` is the one section this module does NOT hand-declare a field
list for: its keys are READ from ``rl.trainer.RLTrainConfig``'s own
dataclass fields (minus ``model``/``algorithm``/``rollout_source``/``dataset``,
which are owned elsewhere or refused outright -- see
:data:`_TRAINER_FORBIDDEN_KEYS`: ``dataset`` is refused by name because the
rollout source replaces the corpus draw entirely, so a dataset declared here
would never be read), so a field RLTrainer adds or removes is reflected here
automatically rather than drifting behind a hand-maintained duplicate.

A JSON object anywhere in the file may carry a ``"_doc"`` string key, used by
the example config to comment itself (JSON has no comments); this loader
strips it before any key is validated and never treats it as an unknown key.
"""

from __future__ import annotations

import contextlib
import json
import types
import typing
from collections.abc import Mapping, Sequence
from dataclasses import MISSING, dataclass, field
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, Literal

from foundationscale.rl.trainer import RLTrainConfig

__all__ = (
    "AgenticConfigRefusal",
    "AgenticRLConfig",
    "BudgetConfig",
    "EngineConfig",
    "EnvConfig",
    "HarnessConfig",
    "PolicyConfig",
    "Provenance",
    "RewardConfig",
    "RolloutConfig",
    "SamplingConfig",
    "load_config",
    "parse_set_overrides",
)

Provenance = Literal["config", "cli", "default"]

_DOC_KEY = "_doc"
# Same literal as weight_sync.DiskWeightSync's own private constant (duplicated
# rather than imported: this module declares zero dependency on weight_sync.py
# or anything under engines/, keeping the "no torch, no transformers" claim
# above free of extra import surface to audit). Only used to refuse, at config
# time, a weight_sync_mode="restart" declaration whose command never names it.
_MODEL_PATH_PLACEHOLDER = "{model_path}"
# Owned elsewhere, or refused outright: model/algorithm come from the
# `policy` section (one source of truth for what is trained and how);
# rollout_source is always the internally-built RolloutHost -- never a value
# a config file could state; dataset is refused by name -- the rollout
# source replaces the corpus draw entirely, so a declared dataset would
# never be read (see RLTrainConfig.dataset / RLTrainer.run()'s own refusal).
_TRAINER_FORBIDDEN_REASONS: dict[str, str] = {
    "model": "model is declared under 'policy' instead",
    "algorithm": "algorithm is declared under 'policy' instead",
    "rollout_source": "rollout_source is always the internally-built RolloutHost",
    "dataset": (
        "the rollout source replaces the corpus, so a dataset here would be declared and never read"
    ),
    "score_temperature": "the trainer scores with sampling.temperature, the engine's own value",
    "score_top_p": "the trainer scores with sampling.top_p, the engine's own value",
    "score_top_k": "the trainer scores with sampling.top_k, the engine's own value",
}
_TRAINER_FORBIDDEN_KEYS = frozenset(_TRAINER_FORBIDDEN_REASONS)


class AgenticConfigRefusal(ValueError):
    """A malformed config file, an unknown/mistyped/missing key, or a bad
    ``--set`` override. Every message names the full dotted key.
    """


def _described(value: object) -> str:
    return f"{type(value).__name__} {value!r}"


def _strip_doc(raw: object, *, dotted_prefix: str) -> dict[str, Any]:
    """Return ``raw`` as a plain ``dict``, with any ``"_doc"`` key removed.

    Refuses a non-mapping section outright: every section of this config is a
    JSON object, and a list/scalar in its place names no field to read.
    """
    if not isinstance(raw, Mapping):
        raise AgenticConfigRefusal(f"{dotted_prefix}: is {_described(raw)}, expected a JSON object")
    return {key: value for key, value in raw.items() if key != _DOC_KEY}


def _optional(py_type: Any) -> tuple[bool, Any]:
    """``(True, T)`` for a declared ``T | None`` union, else ``(False, py_type)``."""
    if typing.get_origin(py_type) is types.UnionType:
        args = typing.get_args(py_type)
        non_none = tuple(a for a in args if a is not type(None))
        if len(args) == 2 and len(non_none) == 1:
            return True, non_none[0]
    return False, py_type


def _validate_json_scalar(value: object, py_type: Any, *, dotted_key: str) -> Any:
    """Check a JSON-decoded ``value`` against a declared scalar ``py_type``
    (``str``/``int``/``float``/``bool``, optionally ``| None``), returning it
    unchanged (floats accept an int value, widened).
    """
    optional, base_type = _optional(py_type)
    if value is None:
        if optional:
            return None
        raise AgenticConfigRefusal(f"{dotted_key}: is null, and this key does not accept null")
    if base_type is bool:
        if type(value) is not bool:
            raise AgenticConfigRefusal(f"{dotted_key}: is {_described(value)}, expected a bool")
        return value
    if base_type is int:
        if type(value) is not int:
            raise AgenticConfigRefusal(f"{dotted_key}: is {_described(value)}, expected an int")
        return value
    if base_type is float:
        if type(value) is bool or not isinstance(value, (int, float)):
            raise AgenticConfigRefusal(f"{dotted_key}: is {_described(value)}, expected a float")
        return float(value)
    if base_type is str:
        if not isinstance(value, str):
            raise AgenticConfigRefusal(f"{dotted_key}: is {_described(value)}, expected a str")
        return value
    raise AgenticConfigRefusal(
        f"{dotted_key}: this loader has no scalar rule for declared type {base_type!r} "
        f"(internal: every trainer field must be str/int/float/bool, optionally | None)"
    )


def _coerce_cli_scalar(raw: str, py_type: Any, *, dotted_key: str) -> Any:
    """Parse a ``--set`` override's raw string against a declared scalar ``py_type``."""
    optional, base_type = _optional(py_type)
    if optional and raw.strip().lower() == "null":
        return None
    if base_type is bool:
        lowered = raw.strip().lower()
        if lowered == "true":
            return True
        if lowered == "false":
            return False
        raise AgenticConfigRefusal(
            f"--set {dotted_key}={raw!r}: expected 'true' or 'false' for a bool key"
        )
    if base_type is int:
        try:
            return int(raw)
        except ValueError as exc:
            raise AgenticConfigRefusal(f"--set {dotted_key}={raw!r}: not a valid int") from exc
    if base_type is float:
        try:
            return float(raw)
        except ValueError as exc:
            raise AgenticConfigRefusal(f"--set {dotted_key}={raw!r}: not a valid float") from exc
    if base_type is str:
        return raw
    raise AgenticConfigRefusal(
        f"--set {dotted_key}={raw!r}: this loader has no scalar rule for declared type "
        f"{base_type!r} (internal)"
    )


def _resolve_scalar(
    *,
    dotted_key: str,
    field_name: str,
    section_raw: Mapping[str, Any],
    overrides: Mapping[str, str],
    py_type: Any,
    default: Any,
    required: bool,
    provenance: dict[str, Provenance],
) -> Any:
    """One leaf's three-way resolution: ``--set`` wins over the config file,
    which wins over the declared default; refuses a still-missing REQUIRED leaf.
    """
    if dotted_key in overrides:
        value = _coerce_cli_scalar(overrides[dotted_key], py_type, dotted_key=dotted_key)
        provenance[dotted_key] = "cli"
        return value
    if field_name in section_raw:
        value = _validate_json_scalar(section_raw[field_name], py_type, dotted_key=dotted_key)
        provenance[dotted_key] = "config"
        return value
    if required:
        raise AgenticConfigRefusal(f"{dotted_key}: missing required key")
    provenance[dotted_key] = "default"
    return default


def _refuse_unknown_keys(
    section_raw: Mapping[str, Any], allowed: frozenset[str], *, section: str
) -> None:
    unknown = sorted(set(section_raw) - allowed)
    if unknown:
        dotted = ", ".join(f"{section}.{key}" for key in unknown)
        raise AgenticConfigRefusal(f"unknown key(s): {dotted}")


def _refuse_unconsumed_overrides(
    overrides: Mapping[str, str], provenance: Mapping[str, Provenance]
) -> None:
    """Refuse any ``--set`` override whose dotted key was never read while building
    every section above.

    A key that WAS read sets ``provenance[key] == "cli"`` -- either via
    :func:`_resolve_scalar`, or one of this module's few hand-written cross-field
    resolutions (``engine.kind``, ``engine.weight_sync_mode``, ``engine.reload_mode``,
    ``harness.parser``) that set it the same way. Anything left in ``overrides``
    with no matching ``"cli"`` entry named no real field this loader declares: an
    unknown section (``nosuch.section=1``), a field name typo'd within a known
    section (``policy.model_paht=...``), or a key explicitly refused earlier by its
    own dedicated message (``engine.env``, ``env.env``, ``engine.command`` -- none
    of which reaches this check, since each raises before ``build_config`` gets
    here). Before this check existed, every one of these was silently dropped: the
    run proceeded as if ``--set`` had never been given, with provenance still
    claiming the config file's (or default's) value.
    """
    consumed = {key for key, source in provenance.items() if source == "cli"}
    unconsumed = sorted(set(overrides) - consumed)
    if unconsumed:
        raise AgenticConfigRefusal(
            f"--set: key(s) never read by any declared field: {', '.join(unconsumed)}"
        )


@dataclass(frozen=True)
class PolicyConfig:
    model_path: str
    algorithm: str = "agentic_grpo"
    # True (default): a real run plumbs model_path to RolloutHost as
    # servable_base_model_dir, so RolloutHost.publish completes each
    # published checkpoint for serving (foundationscale.agentic_rl.servable)
    # before pushing it to the fleet -- needed whenever model_path is a
    # multimodal model the trainer loads as text-only. False is a declared
    # opt-out (e.g. model_path is already text-only, so there is nothing to
    # complete) recorded in provenance like every other key.
    servable_publish: bool = True
    # Published-checkpoint retention (weight_sync.DiskWeightSync): the keep_last newest
    # step dirs, plus every archive_every-th step when set, plus any step the stability
    # guard protects as one of its best_k.
    keep_last: int = 2
    archive_every: int | None = None


@dataclass(frozen=True)
class EngineConfig:
    kind: Literal["sglang", "vllm"]
    command: tuple[str, ...]
    port: int
    served_model_name: str | None = None
    startup_timeout_s: float = 120.0
    # Per-HTTP-request ceiling for generation and control calls. Long agentic
    # generations (thousands of tokens) outlast short defaults -- measured: 12k-token
    # music responses timed out at 60 s and every episode abstained as infra.
    request_timeout_s: float = 600.0
    weight_sync_mode: Literal["reload_endpoint", "restart"] = "reload_endpoint"
    host: str = "127.0.0.1"
    log_dir: str = "."
    # False (default): the CLI refuses a config that would run more than one
    # step with no weight sync wired, naming the gap -- running many steps
    # while the fleet keeps serving the INITIAL weights makes every rollout
    # after the first silently off-policy, without the run ever saying so.
    # True is a declared, explicit opt-in to that staleness (e.g. a smoke run
    # that does not care), recorded in provenance like every other key.
    allow_stale_policy: bool = False
    # The declared lag bound the WEIGHT_SYNC gates
    # (foundationscale.gates.agentic_gates.StalenessGate) read as
    # RolloutHost.declared_max_lag: how many steps a rollout session's policy
    # version may trail the just-published one. 1 is the S0 default -- a
    # synchronous weight sync should never leave a session more than one
    # publish behind.
    max_policy_lag: int = 1
    # Forwarded verbatim to EngineServerSpec.reload_mode (-> a kind="vllm"
    # server's VLLMClient.reload_mode); None means the /collective_rpc
    # "reload_weights" RPC is unproven for this deployment (see
    # engines/vllm.py's UNPROBED ASSUMPTIONS). REQUIRED (refused if absent) for
    # kind="vllm" + weight_sync_mode="reload_endpoint": without it,
    # VLLMClient.reload_weights refuses at the first publish(), after a GPU is
    # already resident -- refusing at config time instead costs nothing.
    reload_mode: Literal["collective_rpc"] | None = None
    # Comma-separated GPU ids for engine REPLICAS (e.g. "0,1,2"): one server per GPU, port = base
    # port + i,
    # CUDA_VISIBLE_DEVICES set per replica; sessions round-robin across them. "" keeps the single
    # engine.
    replica_gpus: str = ""
    # The engine subprocess's COMPLETE environment -- an explicit allow-list,
    # never merged with this process's own os.environ (same "nothing is ever
    # inherited" rule EngineServerSpec.env and EnvSpec.env both already keep).
    # A real vLLM/SGLang launch typically needs at least PATH, HOME,
    # CUDA_VISIBLE_DEVICES, and (for vLLM's dev-RPC reload) VLLM_SERVER_DEV_MODE.
    env: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class EnvConfig:
    backend: str
    exec_timeout_s: float = 120.0
    episode_timeout_s: float = 3600.0
    max_output_bytes: int = 65536
    env: Mapping[str, str] = field(default_factory=dict)
    allow_unsandboxed: bool = False
    signature: str = "off"


@dataclass(frozen=True)
class HarnessConfig:
    # "gemma4" also switches tool results to Gemma-4's inline layout (harness.gemma4_protocol).
    parser: Literal["qwen_xml", "hermes_json", "gemma4"]
    name: str = "native_tool_loop"
    tools: Literal["default", "default_edit", "none"] = "default"
    # Hidden-state world (agentic_rl.host_tools): an engine tool_env served in the trainer
    # process; tools become submit + that world's tools, with NO bash. None = bash/submit.
    tool_world: str | None = None
    # Per-task world routing: the ALLOWED engine tool_envs; a task opts in via
    # metadata['tool_world'].
    # Mutually exclusive with tool_world. Empty (default) = byte-identical legacy behaviour.
    tool_worlds: tuple[str, ...] = ()
    # ARL-17 context compaction: "off" (default) | "external" | "policy".
    compaction: str = "off"
    compaction_trigger_tokens: int = 24000
    compaction_keep_turns: int = 2
    compaction_max_segments: int = 4
    # Episode-wide response-token cap across segments (0 = uncapped); see CompactionPolicy.
    compaction_episode_tokens: int = 0


@dataclass(frozen=True)
class BudgetConfig:
    step_limit: int
    max_response_tokens: int
    max_observation_chars: int


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    presence_penalty: float
    repetition_penalty: float
    max_new_tokens: int


@dataclass(frozen=True)
class RolloutConfig:
    tasks_path: str
    tasks_per_step: int
    group_size: int
    max_concurrency: int
    group_by_harness: bool = False
    seed: int = 0
    # The declared bound the ROLLOUT gates
    # (foundationscale.gates.agentic_gates.RolloutAbstentionGate) read as
    # RolloutHost.declared_max_infra_rate. None (the default) is a declared
    # absence, not a declared 0.0 or 1.0 -- the gate abstains honestly
    # (AbstentionKind.NOT_ESTABLISHED) rather than adjudicating a bound nobody set.
    max_infra_rate: float | None = None
    # RolloutHost.engine_recovery_retries: how many times a step whose EVERY attempt
    # was an engine infra failure (a hung engine) may restart the fleet, re-push the
    # last published checkpoint and re-run. 0 (the default) keeps recovery off.
    engine_recovery_retries: int = 0
    # RolloutHost.recovery_rerun: which rows a recovery retry re-runs -- "all" (the
    # default, the original behaviour) or "engine_rows" (only the ENGINE infra rows;
    # measured rows are kept, refused if the re-run changed the served policy version).
    recovery_rerun: str = "all"
    # RolloutHost.dynamic_sampling / max_refill_rounds (ARL-G06): "off" (default) or "refill"
    # (drop zero-spread, fully measured groups and refill with fresh tasks, DAPO-style).
    dynamic_sampling: str = "off"
    max_refill_rounds: int = 2
    # RolloutHost.publish_deadline_s: wall-clock deadline on one whole publish; on expiry
    # the run dumps every thread's stack and exits RED (5). None (default) = no deadline.
    publish_deadline_s: float | None = None
    # RolloutHost.episode_deadline_s: hard wall-clock deadline on one episode; on expiry it
    # abstains as infra:EpisodeDeadlineExceeded. None (default) = no deadline.
    episode_deadline_s: float | None = None
    # ARL-20 frontier curriculum: "off" (default, uniform draws) or "frontier" (weight tasks by
    # 4p(1-p) of their measured pass rate; see agentic_rl.curriculum).
    curriculum: str = "off"
    curriculum_min_obs: int = 4
    curriculum_floor: float = 0.05
    # Share of each batch reserved for measured, unsaturated tasks (see FrontierTaskSource).
    curriculum_revisit_fraction: float = 0.5
    # Optional registry file: loaded if present, saved after every step (resume / reuse).
    curriculum_state_path: str | None = None
    # ARL-21: directory for fs.trace/v1 span traces of every step's trajectories; None = off.
    trace_dir: str | None = None
    # One-step-off-policy async rollout (RolloutHost.async_prefetch): generation of step k+1
    # overlaps training of k.
    async_prefetch: bool = False


@dataclass(frozen=True)
class JudgeConfig:
    """``reward.kind="judge"`` (ARL-G02): an OpenAI-compatible judge model scoring a
    declared rubric. ``api_key_env`` NAMES an environment variable read at call time
    -- the key itself never enters the config, its provenance or any log. The
    run refuses to start unless ``calibration_path`` holds a calibration report
    for this rubric with ``agreement >= min_agreement`` over ``>= min_n`` items.
    """

    base_url: str
    model: str
    # Exactly one of rubric_path (one rubric for every task) and rubric_set_path (a
    # hash-verified manifest; each task names its rubric in metadata['rubric_id']).
    rubric_path: str | None
    calibration_path: str
    api_key_env: str | None = None
    min_agreement: float = 0.8
    min_n: int = 30
    votes: int = 1
    max_spread: float = 0.34
    timeout_s: float = 120.0
    rubric_set_path: str | None = None


@dataclass(frozen=True)
class RewardConfig:
    # Required for kind="music" (the scorer converts ABC with it); unused (None) otherwise.
    abc2midi_bin: str | None
    kind: Literal["music", "math", "swe", "judge", "science", "routed"] = "music"
    timeout_s: float = 60.0
    # Required for kind="judge"; None otherwise.
    judge: JudgeConfig | None = None
    # kind="swe" only: what a DiffGuard tampering report does -- "report" (scoring unchanged)
    # or "zero" (tampered episodes score 0.0; an unmeasured guard abstains). ARL-G14.
    swe_tamper: str = "report"
    # kind="swe" only: score the fraction of fail_to_pass tests passing instead of all-or-nothing.
    partial_credit: bool = False
    # kind="swe" + partial_credit only: an unresolved episode with a malformed tool call scores 0.0.
    format_gate: bool = False
    # kind="routed" only: the reward kinds a multi-field run routes to, per task, by the task's
    # metadata["reward_kind"] (rewards.base.RoutedRewardFn). Empty otherwise.
    routes: tuple[str, ...] = ()


@dataclass(frozen=True)
class StabilityConfig:
    """Optional collapse guard (``foundationscale.agentic_rl.stability.GuardConfig``)."""

    ema_alpha: float = 0.3
    drop_from_peak: float = 0.5
    min_steps: int = 10
    best_k: int = 0
    action: str = "warn"


@dataclass(frozen=True)
class AgenticRLConfig:
    """The fully resolved, provenance-tracked configuration for one run.

    ``trainer`` is a plain ``dict`` of the ``RLTrainConfig`` keyword arguments
    this config declared or defaulted (everything EXCEPT ``model``/
    ``algorithm``/``rollout_source``, supplied by the caller at the point it
    builds the real ``RLTrainConfig`` -- see ``cli.py`` -- and ``dataset``,
    refused outright since the rollout source replaces the corpus), not a
    dataclass of its own: its field set is read from ``RLTrainConfig`` dynamically (see the
    module docstring), so there is no second, hand-maintained schema to drift.
    """

    policy: PolicyConfig
    trainer: Mapping[str, Any]
    engine: EngineConfig
    env: EnvConfig
    harness: HarnessConfig
    budget: BudgetConfig
    sampling: SamplingConfig
    rollout: RolloutConfig
    reward: RewardConfig
    publish_root: str
    provenance: Mapping[str, Provenance]
    # None = the section was absent: no guard runs and nothing changes for old configs.
    stability: StabilityConfig | None = None

    def as_json(self) -> dict[str, Any]:
        """The resolved config as a plain JSON-able dict, with ``provenance``
        alongside it -- exactly what ``cli.py --dry-run`` prints.
        """

        def _section(obj: Any) -> Any:
            if isinstance(obj, Mapping):
                return dict(obj)
            return {f.name: getattr(obj, f.name) for f in dataclass_fields(obj)}

        return {
            "policy": _section(self.policy),
            "trainer": _section(self.trainer),
            "engine": _section(self.engine),
            "env": _section(self.env),
            "harness": _section(self.harness),
            "budget": _section(self.budget),
            "sampling": _section(self.sampling),
            "rollout": _section(self.rollout),
            "reward": _section(self.reward),
            "publish_root": self.publish_root,
            "stability": None if self.stability is None else _section(self.stability),
            "provenance": dict(self.provenance),
        }


def parse_set_overrides(raw_overrides: Sequence[str]) -> dict[str, str]:
    """Parse repeated ``--set dotted.key=value`` strings into a dict, refusing a
    malformed entry (no ``=``) or a dotted key repeated across two ``--set``s.
    """
    overrides: dict[str, str] = {}
    for entry in raw_overrides:
        if "=" not in entry:
            raise AgenticConfigRefusal(
                f"--set {entry!r}: expected 'dotted.key=value' (no '=' found)"
            )
        dotted_key, _, value = entry.partition("=")
        dotted_key = dotted_key.strip()
        if not dotted_key:
            raise AgenticConfigRefusal(f"--set {entry!r}: the dotted key is empty")
        if dotted_key in overrides:
            raise AgenticConfigRefusal(
                f"--set {dotted_key}: given twice ({overrides[dotted_key]!r} and {value!r})"
            )
        overrides[dotted_key] = value
    return overrides


def _section_overrides(overrides: Mapping[str, str], *, section: str) -> dict[str, str]:
    """Filter ``overrides`` to this section's keys -- KEEPING the full dotted key
    (never stripped): every downstream check (``_resolve_scalar`` and this
    module's few hand-written cross-field checks) looks up by the full
    ``section.field`` key, so the filtered dict must still be keyed that way.
    """
    prefix = f"{section}."
    return {dotted: value for dotted, value in overrides.items() if dotted.startswith(prefix)}


def _build_policy(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> PolicyConfig:
    section = _strip_doc(raw, dotted_prefix="policy")
    local_overrides = _section_overrides(overrides, section="policy")
    _refuse_unknown_keys(
        section,
        frozenset({"model_path", "algorithm", "servable_publish", "keep_last", "archive_every"}),
        section="policy",
    )
    model_path = _resolve_scalar(
        dotted_key="policy.model_path",
        field_name="model_path",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default=None,
        required=True,
        provenance=provenance,
    )
    algorithm = _resolve_scalar(
        dotted_key="policy.algorithm",
        field_name="algorithm",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="agentic_grpo",
        required=False,
        provenance=provenance,
    )
    servable_publish = _resolve_scalar(
        dotted_key="policy.servable_publish",
        field_name="servable_publish",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=True,
        required=False,
        provenance=provenance,
    )
    keep_last = _resolve_scalar(
        dotted_key="policy.keep_last",
        field_name="keep_last",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=2,
        required=False,
        provenance=provenance,
    )
    archive_every = _resolve_scalar(
        dotted_key="policy.archive_every",
        field_name="archive_every",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=None,
        required=False,
        provenance=provenance,
    )
    return PolicyConfig(
        model_path=model_path,
        algorithm=algorithm,
        servable_publish=servable_publish,
        keep_last=keep_last,
        archive_every=archive_every,
    )


def _trainer_field_table() -> dict[str, tuple[Any, Any, bool]]:
    """``{field_name: (py_type, default, required)}`` for every ``RLTrainConfig``
    field this config may set -- every declared field MINUS
    :data:`_TRAINER_FORBIDDEN_KEYS`, read dynamically so a future RLTrainConfig
    field change needs no edit here.
    """
    hints = typing.get_type_hints(RLTrainConfig)
    table: dict[str, tuple[Any, Any, bool]] = {}
    for declared_field in dataclass_fields(RLTrainConfig):
        if declared_field.name in _TRAINER_FORBIDDEN_KEYS:
            continue
        required = declared_field.default is MISSING and declared_field.default_factory is MISSING
        default = None if required else declared_field.default
        table[declared_field.name] = (hints[declared_field.name], default, required)
    return table


def _build_trainer(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> dict[str, Any]:
    section = _strip_doc(raw, dotted_prefix="trainer")
    local_overrides = _section_overrides(overrides, section="trainer")
    table = _trainer_field_table()
    forbidden_present = sorted(set(section) & _TRAINER_FORBIDDEN_KEYS)
    if forbidden_present:
        details = "; ".join(
            f"trainer.{key} ({_TRAINER_FORBIDDEN_REASONS[key]})" for key in forbidden_present
        )
        raise AgenticConfigRefusal(f"unknown key(s): {details}")
    _refuse_unknown_keys(section, frozenset(table), section="trainer")
    resolved: dict[str, Any] = {}
    for field_name, (py_type, default, required) in table.items():
        resolved[field_name] = _resolve_scalar(
            dotted_key=f"trainer.{field_name}",
            field_name=field_name,
            section_raw=section,
            overrides=local_overrides,
            py_type=py_type,
            default=default,
            required=required,
            provenance=provenance,
        )
    return resolved


def _build_engine(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> EngineConfig:
    section = _strip_doc(raw, dotted_prefix="engine")
    local_overrides = _section_overrides(overrides, section="engine")
    allowed = frozenset(
        {
            "kind",
            "command",
            "port",
            "served_model_name",
            "startup_timeout_s",
            "request_timeout_s",
            "weight_sync_mode",
            "host",
            "log_dir",
            "allow_stale_policy",
            "max_policy_lag",
            "reload_mode",
            "env",
            "replica_gpus",
        }
    )
    _refuse_unknown_keys(section, allowed, section="engine")

    kind_raw = section.get("kind")
    if "engine.kind" in local_overrides:
        kind_raw = local_overrides["engine.kind"]
        provenance["engine.kind"] = "cli"
    elif "kind" in section:
        provenance["engine.kind"] = "config"
    else:
        raise AgenticConfigRefusal("engine.kind: missing required key")
    if kind_raw not in ("sglang", "vllm"):
        raise AgenticConfigRefusal(
            f"engine.kind: is {_described(kind_raw)}, expected 'sglang' or 'vllm'"
        )
    kind: Literal["sglang", "vllm"] = kind_raw

    if "engine.command" in local_overrides:
        raise AgenticConfigRefusal(
            "--set engine.command=...: the engine subprocess's full argv is a JSON "
            "array, not settable via --set; edit the config file"
        )
    if "command" not in section:
        raise AgenticConfigRefusal("engine.command: missing required key")
    command_raw = section["command"]
    if (
        isinstance(command_raw, (str, bytes))
        or not isinstance(command_raw, Sequence)
        or not command_raw
        or not all(isinstance(part, str) and part for part in command_raw)
    ):
        raise AgenticConfigRefusal(
            f"engine.command: is {_described(command_raw)}, expected a non-empty JSON array "
            f"of non-empty strings (the full argv)"
        )
    provenance["engine.command"] = "config"
    command = tuple(command_raw)

    port = _resolve_scalar(
        dotted_key="engine.port",
        field_name="port",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=None,
        required=True,
        provenance=provenance,
    )
    served_model_name = _resolve_scalar(
        dotted_key="engine.served_model_name",
        field_name="served_model_name",
        section_raw=section,
        overrides=local_overrides,
        py_type=str | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    startup_timeout_s = _resolve_scalar(
        dotted_key="engine.startup_timeout_s",
        field_name="startup_timeout_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=120.0,
        required=False,
        provenance=provenance,
    )
    request_timeout_s = _resolve_scalar(
        dotted_key="engine.request_timeout_s",
        field_name="request_timeout_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=600.0,
        required=False,
        provenance=provenance,
    )
    weight_sync_mode_raw = section.get("weight_sync_mode", "reload_endpoint")
    if "engine.weight_sync_mode" in local_overrides:
        weight_sync_mode_raw = local_overrides["engine.weight_sync_mode"]
        provenance["engine.weight_sync_mode"] = "cli"
    elif "weight_sync_mode" in section:
        provenance["engine.weight_sync_mode"] = "config"
    else:
        provenance["engine.weight_sync_mode"] = "default"
    if weight_sync_mode_raw not in ("reload_endpoint", "restart"):
        raise AgenticConfigRefusal(
            f"engine.weight_sync_mode: is {_described(weight_sync_mode_raw)}, expected "
            f"'reload_endpoint' or 'restart'"
        )
    weight_sync_mode: Literal["reload_endpoint", "restart"] = weight_sync_mode_raw
    if weight_sync_mode == "restart" and not any(
        _MODEL_PATH_PLACEHOLDER in part for part in command
    ):
        raise AgenticConfigRefusal(
            f"engine.command: is {_described(command)}, but engine.weight_sync_mode is "
            f"'restart', which requires the command to declare the "
            f"{_MODEL_PATH_PLACEHOLDER!r} placeholder at least once -- substituted with "
            f"policy.model_path on the FIRST launch, and with each published checkpoint "
            f"thereafter by weight_sync.DiskWeightSync -- or a config-time crash is "
            f"deferred to a cluster launch that sends the literal placeholder to the "
            f"engine as an argv entry"
        )
    host = _resolve_scalar(
        dotted_key="engine.host",
        field_name="host",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="127.0.0.1",
        required=False,
        provenance=provenance,
    )
    log_dir = _resolve_scalar(
        dotted_key="engine.log_dir",
        field_name="log_dir",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default=".",
        required=False,
        provenance=provenance,
    )
    allow_stale_policy = _resolve_scalar(
        dotted_key="engine.allow_stale_policy",
        field_name="allow_stale_policy",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    max_policy_lag = _resolve_scalar(
        dotted_key="engine.max_policy_lag",
        field_name="max_policy_lag",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=1,
        required=False,
        provenance=provenance,
    )
    reload_mode_raw = section.get("reload_mode")
    if "engine.reload_mode" in local_overrides:
        # Routed through the SAME cli-scalar coercion every other optional field
        # uses (via _resolve_scalar) rather than taking the raw string verbatim:
        # without it, "--set engine.reload_mode=null" produced the literal str
        # "null" here, which then failed the "None or 'collective_rpc'" check
        # below -- the loader's own null -> None convention bypassed for this
        # one hand-written field.
        reload_mode_raw = _coerce_cli_scalar(
            local_overrides["engine.reload_mode"], str | None, dotted_key="engine.reload_mode"
        )
        provenance["engine.reload_mode"] = "cli"
    elif "reload_mode" in section:
        provenance["engine.reload_mode"] = "config"
    else:
        provenance["engine.reload_mode"] = "default"
    if reload_mode_raw is not None and reload_mode_raw != "collective_rpc":
        raise AgenticConfigRefusal(
            f"engine.reload_mode: is {_described(reload_mode_raw)}, expected None or "
            f"'collective_rpc'"
        )
    reload_mode: Literal["collective_rpc"] | None = reload_mode_raw
    env_mapping = section.get("env", {})
    if "engine.env" in local_overrides:
        raise AgenticConfigRefusal(
            "--set engine.env=...: the engine subprocess's env allow-list is a JSON "
            "object, not settable via --set; edit the config file"
        )
    if not isinstance(env_mapping, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env_mapping.items()
    ):
        raise AgenticConfigRefusal(
            f"engine.env: is {_described(env_mapping)}, expected a JSON object of str to str"
        )
    provenance["engine.env"] = "config" if "env" in section else "default"
    if kind == "vllm" and not served_model_name:
        raise AgenticConfigRefusal(
            "engine.served_model_name: missing required key (required when engine.kind "
            "is 'vllm': every /v1/completions request must carry it as 'model')"
        )
    if kind == "vllm" and weight_sync_mode == "reload_endpoint" and reload_mode is None:
        raise AgenticConfigRefusal(
            "engine.reload_mode: missing required key (required when engine.kind is "
            "'vllm' and engine.weight_sync_mode is 'reload_endpoint': without it, "
            "VLLMClient.reload_weights refuses at the first publish() -- declare "
            "engine.reload_mode='collective_rpc' once it is proven on the cluster, or "
            "use engine.weight_sync_mode='restart' instead)"
        )
    replica_gpus = _resolve_scalar(
        dotted_key="engine.replica_gpus",
        field_name="replica_gpus",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="",
        required=False,
        provenance=provenance,
    )
    if replica_gpus and not all(g.strip().isdigit() for g in replica_gpus.split(",")):
        raise AgenticConfigRefusal(
            f"engine.replica_gpus: is {replica_gpus!r}, expected comma-separated GPU indices "
            f"like '0,1,2'"
        )
    return EngineConfig(
        kind=kind,
        command=command,
        port=port,
        served_model_name=served_model_name,
        startup_timeout_s=startup_timeout_s,
        request_timeout_s=request_timeout_s,
        weight_sync_mode=weight_sync_mode,
        host=host,
        max_policy_lag=max_policy_lag,
        log_dir=log_dir,
        allow_stale_policy=allow_stale_policy,
        replica_gpus=replica_gpus,
        reload_mode=reload_mode,
        env=dict(env_mapping),
    )


def _build_env(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> EnvConfig:
    section = _strip_doc(raw, dotted_prefix="env")
    local_overrides = _section_overrides(overrides, section="env")
    allowed = frozenset(
        {
            "backend",
            "exec_timeout_s",
            "episode_timeout_s",
            "max_output_bytes",
            "env",
            "allow_unsandboxed",
            "signature",
        }
    )
    _refuse_unknown_keys(section, allowed, section="env")
    backend = _resolve_scalar(
        dotted_key="env.backend",
        field_name="backend",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default=None,
        required=True,
        provenance=provenance,
    )
    exec_timeout_s = _resolve_scalar(
        dotted_key="env.exec_timeout_s",
        field_name="exec_timeout_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=120.0,
        required=False,
        provenance=provenance,
    )
    episode_timeout_s = _resolve_scalar(
        dotted_key="env.episode_timeout_s",
        field_name="episode_timeout_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=3600.0,
        required=False,
        provenance=provenance,
    )
    max_output_bytes = _resolve_scalar(
        dotted_key="env.max_output_bytes",
        field_name="max_output_bytes",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=65536,
        required=False,
        provenance=provenance,
    )
    env_mapping = section.get("env", {})
    if "env.env" in local_overrides:
        raise AgenticConfigRefusal(
            "--set env.env=...: the env allow-list is a JSON object, not settable via --set; "
            "edit the config file"
        )
    if not isinstance(env_mapping, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in env_mapping.items()
    ):
        raise AgenticConfigRefusal(
            f"env.env: is {_described(env_mapping)}, expected a JSON object of str to str"
        )
    provenance["env.env"] = "config" if "env" in section else "default"
    allow_unsandboxed = _resolve_scalar(
        dotted_key="env.allow_unsandboxed",
        field_name="allow_unsandboxed",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    signature = _resolve_scalar(
        dotted_key="env.signature",
        field_name="signature",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="off",
        required=False,
        provenance=provenance,
    )
    if signature not in ("off", "manifest", "content"):
        raise AgenticConfigRefusal(
            f"env.signature: is {_described(signature)}, expected one of "
            f"('off', 'manifest', 'content')"
        )
    return EnvConfig(
        backend=backend,
        exec_timeout_s=exec_timeout_s,
        episode_timeout_s=episode_timeout_s,
        max_output_bytes=max_output_bytes,
        env=dict(env_mapping),
        allow_unsandboxed=allow_unsandboxed,
        signature=signature,
    )


def _build_harness(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> HarnessConfig:
    section = _strip_doc(raw, dotted_prefix="harness")
    local_overrides = _section_overrides(overrides, section="harness")
    _refuse_unknown_keys(
        section,
        frozenset(
            {
                "name",
                "parser",
                "tools",
                "compaction",
                "compaction_trigger_tokens",
                "compaction_keep_turns",
                "compaction_max_segments",
                "compaction_episode_tokens",
                "tool_world",
                "tool_worlds",
            }
        ),
        section="harness",
    )
    name = _resolve_scalar(
        dotted_key="harness.name",
        field_name="name",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="native_tool_loop",
        required=False,
        provenance=provenance,
    )
    if name != "native_tool_loop":
        raise AgenticConfigRefusal(
            f"harness.name: is {_described(name)}, but 'native_tool_loop' is the only "
            f"harness this plane builds"
        )
    parser_raw = section.get("parser")
    if "harness.parser" in local_overrides:
        parser_raw = local_overrides["harness.parser"]
        provenance["harness.parser"] = "cli"
    elif "parser" in section:
        provenance["harness.parser"] = "config"
    else:
        raise AgenticConfigRefusal("harness.parser: missing required key")
    if parser_raw not in ("qwen_xml", "hermes_json", "gemma4"):
        raise AgenticConfigRefusal(
            f"harness.parser: is {_described(parser_raw)}, expected 'qwen_xml', 'hermes_json' "
            f"or 'gemma4'"
        )
    parser: Literal["qwen_xml", "hermes_json", "gemma4"] = parser_raw
    tools = _resolve_scalar(
        dotted_key="harness.tools",
        field_name="tools",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="default",
        required=False,
        provenance=provenance,
    )
    if tools not in ("default", "default_edit", "none"):
        raise AgenticConfigRefusal(
            f"harness.tools: is {_described(tools)}, expected 'default' (advertise the tool "
            f"registry in the prompt), 'default_edit' (the same plus the str_replace file-edit "
            f"tool) or 'none' (render prompts without the tool schema)"
        )
    tools_mode: Literal["default", "default_edit", "none"] = tools
    tool_world = _resolve_scalar(
        dotted_key="harness.tool_world",
        field_name="tool_world",
        section_raw=section,
        overrides=local_overrides,
        py_type=str | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    if tool_world is not None and (not tool_world or "@" not in tool_world):
        raise AgenticConfigRefusal(
            f"harness.tool_world: is {_described(tool_world)}: expected null or an AI-Native Data "
            f"Engine tool_env name like 'factory-telemetry@v1'"
        )
    if tool_world is not None and tools_mode != "default":
        raise AgenticConfigRefusal(
            f"harness.tool_world: is set, but harness.tools={tools_mode!r}: a world run offers "
            f"exactly submit + the world's tools ('none' would hide them, making the world "
            f"unusable; 'default_edit' file tools have no files without bash)"
        )
    tool_worlds = _resolve_tool_worlds(section, local_overrides, provenance)
    if tool_worlds and tool_world is not None:
        raise AgenticConfigRefusal(
            "harness.tool_worlds: is set together with harness.tool_world -- use one: tool_world "
            "makes every task a world task, tool_worlds lets each task opt in via "
            "metadata['tool_world']"
        )
    if tool_worlds and tools_mode != "default":
        raise AgenticConfigRefusal(
            f"harness.tool_worlds: is set, but harness.tools={tools_mode!r}: world episodes offer "
            f"submit + the world's tools and other episodes the default tools"
        )
    compaction = _resolve_scalar(
        dotted_key="harness.compaction",
        field_name="compaction",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="off",
        required=False,
        provenance=provenance,
    )
    if compaction not in ("off", "external", "policy"):
        raise AgenticConfigRefusal(
            f"harness.compaction: is {_described(compaction)}, expected one of "
            f"('off', 'external', 'policy')"
        )
    limits: dict[str, int] = {}
    for key, default, low in (
        ("compaction_trigger_tokens", 24000, 1),
        ("compaction_keep_turns", 2, 0),
        ("compaction_max_segments", 4, 2),
        ("compaction_episode_tokens", 0, 0),
    ):
        value = _resolve_scalar(
            dotted_key=f"harness.{key}",
            field_name=key,
            section_raw=section,
            overrides=local_overrides,
            py_type=int,
            default=default,
            required=False,
            provenance=provenance,
        )
        if value < low:
            raise AgenticConfigRefusal(f"harness.{key}: is {value}, expected an int >= {low}")
        limits[key] = value
    return HarnessConfig(
        name=name,
        parser=parser,
        tools=tools_mode,
        tool_world=tool_world,
        tool_worlds=tool_worlds,
        compaction=compaction,
        compaction_trigger_tokens=limits["compaction_trigger_tokens"],
        compaction_keep_turns=limits["compaction_keep_turns"],
        compaction_max_segments=limits["compaction_max_segments"],
        compaction_episode_tokens=limits["compaction_episode_tokens"],
    )


def _build_budget(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> BudgetConfig:
    section = _strip_doc(raw, dotted_prefix="budget")
    local_overrides = _section_overrides(overrides, section="budget")
    allowed = frozenset({"step_limit", "max_response_tokens", "max_observation_chars"})
    _refuse_unknown_keys(section, allowed, section="budget")
    values = {
        name: _resolve_scalar(
            dotted_key=f"budget.{name}",
            field_name=name,
            section_raw=section,
            overrides=local_overrides,
            py_type=int,
            default=None,
            required=True,
            provenance=provenance,
        )
        for name in sorted(allowed)
    }
    return BudgetConfig(**values)


def _build_sampling(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> SamplingConfig:
    section = _strip_doc(raw, dotted_prefix="sampling")
    local_overrides = _section_overrides(overrides, section="sampling")
    int_fields = frozenset({"top_k", "max_new_tokens"})
    float_fields = frozenset(
        {"temperature", "top_p", "min_p", "presence_penalty", "repetition_penalty"}
    )
    allowed = int_fields | float_fields
    _refuse_unknown_keys(section, allowed, section="sampling")
    values: dict[str, Any] = {}
    for name in sorted(allowed):
        values[name] = _resolve_scalar(
            dotted_key=f"sampling.{name}",
            field_name=name,
            section_raw=section,
            overrides=local_overrides,
            py_type=int if name in int_fields else float,
            default=None,
            required=True,
            provenance=provenance,
        )
    return SamplingConfig(**values)


def _build_rollout(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> RolloutConfig:
    section = _strip_doc(raw, dotted_prefix="rollout")
    local_overrides = _section_overrides(overrides, section="rollout")
    allowed = frozenset(
        {
            "tasks_path",
            "tasks_per_step",
            "group_size",
            "max_concurrency",
            "group_by_harness",
            "seed",
            "max_infra_rate",
            "engine_recovery_retries",
            "recovery_rerun",
            "dynamic_sampling",
            "max_refill_rounds",
            "publish_deadline_s",
            "episode_deadline_s",
            "curriculum",
            "curriculum_min_obs",
            "curriculum_floor",
            "curriculum_revisit_fraction",
            "curriculum_state_path",
            "trace_dir",
            "async_prefetch",
        }
    )
    _refuse_unknown_keys(section, allowed, section="rollout")
    tasks_path = _resolve_scalar(
        dotted_key="rollout.tasks_path",
        field_name="tasks_path",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default=None,
        required=True,
        provenance=provenance,
    )
    tasks_per_step = _resolve_scalar(
        dotted_key="rollout.tasks_per_step",
        field_name="tasks_per_step",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=None,
        required=True,
        provenance=provenance,
    )
    group_size = _resolve_scalar(
        dotted_key="rollout.group_size",
        field_name="group_size",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=None,
        required=True,
        provenance=provenance,
    )
    max_concurrency = _resolve_scalar(
        dotted_key="rollout.max_concurrency",
        field_name="max_concurrency",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=None,
        required=True,
        provenance=provenance,
    )
    group_by_harness = _resolve_scalar(
        dotted_key="rollout.group_by_harness",
        field_name="group_by_harness",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    seed = _resolve_scalar(
        dotted_key="rollout.seed",
        field_name="seed",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=0,
        required=False,
        provenance=provenance,
    )
    max_infra_rate = _resolve_scalar(
        dotted_key="rollout.max_infra_rate",
        field_name="max_infra_rate",
        section_raw=section,
        overrides=local_overrides,
        py_type=float | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    engine_recovery_retries = _resolve_scalar(
        dotted_key="rollout.engine_recovery_retries",
        field_name="engine_recovery_retries",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=0,
        required=False,
        provenance=provenance,
    )
    recovery_rerun = _resolve_scalar(
        dotted_key="rollout.recovery_rerun",
        field_name="recovery_rerun",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="all",
        required=False,
        provenance=provenance,
    )
    if recovery_rerun not in ("all", "engine_rows"):
        raise AgenticConfigRefusal(
            f"rollout.recovery_rerun: {recovery_rerun!r} is not one of 'all', 'engine_rows'"
        )
    dynamic_sampling = _resolve_scalar(
        dotted_key="rollout.dynamic_sampling",
        field_name="dynamic_sampling",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="off",
        required=False,
        provenance=provenance,
    )
    if dynamic_sampling not in ("off", "refill"):
        raise AgenticConfigRefusal(
            f"rollout.dynamic_sampling: {dynamic_sampling!r} is not one of 'off', 'refill'"
        )
    max_refill_rounds = _resolve_scalar(
        dotted_key="rollout.max_refill_rounds",
        field_name="max_refill_rounds",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=2,
        required=False,
        provenance=provenance,
    )
    if max_refill_rounds < 1:
        raise AgenticConfigRefusal(f"rollout.max_refill_rounds: {max_refill_rounds!r} must be >= 1")
    publish_deadline_s = _resolve_scalar(
        dotted_key="rollout.publish_deadline_s",
        field_name="publish_deadline_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    if publish_deadline_s is not None and not (0.0 < publish_deadline_s < float("inf")):
        raise AgenticConfigRefusal(
            f"rollout.publish_deadline_s: {publish_deadline_s!r} must be null or a finite "
            f"number of seconds > 0"
        )
    episode_deadline_s = _resolve_scalar(
        dotted_key="rollout.episode_deadline_s",
        field_name="episode_deadline_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    if episode_deadline_s is not None and not (0.0 < episode_deadline_s < float("inf")):
        raise AgenticConfigRefusal(
            f"rollout.episode_deadline_s: {episode_deadline_s!r} must be null or a finite "
            f"number of seconds > 0"
        )
    curriculum = _resolve_scalar(
        dotted_key="rollout.curriculum",
        field_name="curriculum",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="off",
        required=False,
        provenance=provenance,
    )
    if curriculum not in ("off", "frontier"):
        raise AgenticConfigRefusal(
            f"rollout.curriculum: {curriculum!r} is not one of 'off', 'frontier'"
        )
    curriculum_min_obs = _resolve_scalar(
        dotted_key="rollout.curriculum_min_obs",
        field_name="curriculum_min_obs",
        section_raw=section,
        overrides=local_overrides,
        py_type=int,
        default=4,
        required=False,
        provenance=provenance,
    )
    curriculum_floor = _resolve_scalar(
        dotted_key="rollout.curriculum_floor",
        field_name="curriculum_floor",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=0.05,
        required=False,
        provenance=provenance,
    )
    if curriculum_min_obs < 1 or not 0.0 < curriculum_floor <= 1.0:
        raise AgenticConfigRefusal(
            f"rollout.curriculum_min_obs / rollout.curriculum_floor: {curriculum_min_obs!r} / "
            f"{curriculum_floor!r}: min_obs must be >= 1 and the floor must lie in (0, 1]"
        )
    curriculum_revisit_fraction = _resolve_scalar(
        dotted_key="rollout.curriculum_revisit_fraction",
        field_name="curriculum_revisit_fraction",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=0.5,
        required=False,
        provenance=provenance,
    )
    if not 0.0 <= curriculum_revisit_fraction <= 1.0:
        raise AgenticConfigRefusal(
            f"rollout.curriculum_revisit_fraction: {curriculum_revisit_fraction!r} must lie in "
            f"[0, 1]"
        )
    curriculum_state_path = _resolve_scalar(
        dotted_key="rollout.curriculum_state_path",
        field_name="curriculum_state_path",
        section_raw=section,
        overrides=local_overrides,
        py_type=str | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    if curriculum_state_path is not None and curriculum != "frontier":
        raise AgenticConfigRefusal(
            f"rollout.curriculum_state_path: is set, but rollout.curriculum={curriculum!r} "
            f"never reads it"
        )
    trace_dir = _resolve_scalar(
        dotted_key="rollout.trace_dir",
        field_name="trace_dir",
        section_raw=section,
        overrides=local_overrides,
        py_type=str | None,
        default=None,
        required=False,
        provenance=provenance,
    )
    if trace_dir is not None and not trace_dir:
        raise AgenticConfigRefusal("rollout.trace_dir: must be null or a non-empty path")
    async_prefetch = _resolve_scalar(
        dotted_key="rollout.async_prefetch",
        field_name="async_prefetch",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    return RolloutConfig(
        async_prefetch=async_prefetch,
        tasks_path=tasks_path,
        tasks_per_step=tasks_per_step,
        group_size=group_size,
        max_concurrency=max_concurrency,
        group_by_harness=group_by_harness,
        seed=seed,
        max_infra_rate=max_infra_rate,
        engine_recovery_retries=engine_recovery_retries,
        recovery_rerun=recovery_rerun,
        dynamic_sampling=dynamic_sampling,
        max_refill_rounds=max_refill_rounds,
        publish_deadline_s=publish_deadline_s,
        episode_deadline_s=episode_deadline_s,
        curriculum=curriculum,
        curriculum_min_obs=curriculum_min_obs,
        curriculum_floor=curriculum_floor,
        curriculum_state_path=curriculum_state_path,
        curriculum_revisit_fraction=curriculum_revisit_fraction,
        trace_dir=trace_dir,
    )


def _build_reward(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> RewardConfig:
    section = _strip_doc(raw, dotted_prefix="reward")
    local_overrides = _section_overrides(overrides, section="reward")
    allowed = frozenset(
        {
            "kind",
            "abc2midi_bin",
            "timeout_s",
            "swe_tamper",
            "partial_credit",
            "format_gate",
            "routes",
            *_JUDGE_KEYS,
        }
    )
    _refuse_unknown_keys(section, allowed, section="reward")
    kind = _resolve_scalar(
        dotted_key="reward.kind",
        field_name="kind",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="music",
        required=False,
        provenance=provenance,
    )
    if kind not in ("music", "math", "swe", "judge", "science", "routed"):
        raise AgenticConfigRefusal(
            f"reward.kind: is {_described(kind)}, but this plane builds only 'music', 'math', "
            f"'swe', 'judge', 'science' and 'routed'"
        )
    routes = _resolve_routes(section, local_overrides, provenance, kind=kind)
    abc2midi_bin = _resolve_scalar(
        dotted_key="reward.abc2midi_bin",
        field_name="abc2midi_bin",
        section_raw=section,
        overrides=local_overrides,
        py_type=str | None,
        default=None,
        required=kind == "music",
        provenance=provenance,
    )
    if kind != "music" and abc2midi_bin is not None:
        raise AgenticConfigRefusal(
            f"reward.abc2midi_bin: is set, but reward.kind={kind!r} never uses it -- a declared "
            f"setting nothing reads would read as if it mattered"
        )
    timeout_s = _resolve_scalar(
        dotted_key="reward.timeout_s",
        field_name="timeout_s",
        section_raw=section,
        overrides=local_overrides,
        py_type=float,
        default=60.0,
        required=False,
        provenance=provenance,
    )
    judge = _build_judge(section, local_overrides, provenance, kind=kind)
    swe_tamper = _resolve_scalar(
        dotted_key="reward.swe_tamper",
        field_name="swe_tamper",
        section_raw=section,
        overrides=local_overrides,
        py_type=str,
        default="report",
        required=False,
        provenance=provenance,
    )
    if swe_tamper not in ("report", "zero"):
        raise AgenticConfigRefusal(
            f"reward.swe_tamper: is {_described(swe_tamper)}: it must be 'report' or 'zero'"
        )
    if swe_tamper != "report" and kind != "swe":
        raise AgenticConfigRefusal(
            f"reward.swe_tamper: is {swe_tamper!r}, but reward.kind={kind!r} never reads it"
        )
    partial_credit = _resolve_scalar(
        dotted_key="reward.partial_credit",
        field_name="partial_credit",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    if partial_credit and kind != "swe":
        raise AgenticConfigRefusal(
            f"reward.partial_credit: is true, but reward.kind={kind!r} never uses it -- only the "
            f"'swe' scorer has partial credit"
        )
    format_gate = _resolve_scalar(
        dotted_key="reward.format_gate",
        field_name="format_gate",
        section_raw=section,
        overrides=local_overrides,
        py_type=bool,
        default=False,
        required=False,
        provenance=provenance,
    )
    if format_gate and not partial_credit:
        raise AgenticConfigRefusal(
            "reward.format_gate: is true, but reward.partial_credit is false -- the gate only "
            "withholds partial credit, so without it the setting would change nothing"
        )
    return RewardConfig(
        kind=kind,
        abc2midi_bin=abc2midi_bin,
        timeout_s=timeout_s,
        partial_credit=partial_credit,
        format_gate=format_gate,
        judge=judge,
        swe_tamper=swe_tamper,
        routes=routes,
    )


# Reward kinds a routed (multi-field) run can route to: the ones whose scorer needs no per-run
# setup beyond the task's own metadata and share the local tool environment.
ROUTABLE_KINDS = ("math", "science")


def _resolve_tool_worlds(
    section: Mapping[str, Any],
    overrides: Mapping[str, Any],
    provenance: dict[str, Provenance],
) -> tuple[str, ...]:
    """``harness.tool_worlds``: an optional list of distinct engine tool_env names."""
    if "harness.tool_worlds" in overrides:
        raw, provenance["harness.tool_worlds"] = overrides["harness.tool_worlds"], "cli"
    elif "tool_worlds" in section:
        raw, provenance["harness.tool_worlds"] = section["tool_worlds"], "config"
    else:
        return ()
    if isinstance(raw, str):  # a CLI override arrives as text: accept a JSON list
        with contextlib.suppress(ValueError):
            raw = json.loads(raw)
    if (
        not isinstance(raw, list)
        or not all(isinstance(w, str) and "@" in w and w for w in raw)
        or len(set(raw)) != len(raw)
    ):
        raise AgenticConfigRefusal(
            f"harness.tool_worlds: is {_described(raw)}: expected a list of distinct engine "
            f"tool_env names like ['factory-telemetry@v1', 'factory-telemetry@v3a']"
        )
    return tuple(raw)


def _resolve_routes(
    section: Mapping[str, Any],
    overrides: Mapping[str, Any],
    provenance: dict[str, Provenance],
    *,
    kind: str,
) -> tuple[str, ...]:
    """``reward.routes``: required (a non-empty list of distinct ROUTABLE_KINDS) when
    ``reward.kind == "routed"``; refused otherwise, naming the field."""
    if "reward.routes" in overrides:
        raw, provenance["reward.routes"] = overrides["reward.routes"], "cli"
    elif "routes" in section:
        raw, provenance["reward.routes"] = section["routes"], "config"
    else:
        raw = None
    if kind != "routed":
        if raw is not None:
            raise AgenticConfigRefusal(
                f"reward.routes: is set, but reward.kind={kind!r} never reads it -- only "
                f"reward.kind='routed' routes rewards per task"
            )
        return ()
    if isinstance(raw, str):  # a CLI override arrives as text: accept a JSON list
        with contextlib.suppress(ValueError):
            raw = json.loads(raw)
    if (
        not isinstance(raw, list)
        or not raw
        or not all(isinstance(r, str) for r in raw)
        or len(set(raw)) != len(raw)
        or not set(raw) <= set(ROUTABLE_KINDS)
    ):
        raise AgenticConfigRefusal(
            f"reward.routes: is {_described(raw)}: reward.kind='routed' needs a non-empty list of "
            f"distinct reward kinds from {list(ROUTABLE_KINDS)}"
        )
    return tuple(raw)


# reward.judge_* keys -> (JudgeConfig field, type, default, required when kind == "judge")
_JUDGE_FIELDS: dict[str, tuple[str, Any, Any, bool]] = {
    "judge_base_url": ("base_url", str, None, True),
    "judge_model": ("model", str, None, True),
    "judge_rubric_path": ("rubric_path", str | None, None, False),
    "judge_rubric_set_path": ("rubric_set_path", str | None, None, False),
    "judge_calibration_path": ("calibration_path", str, None, True),
    "judge_api_key_env": ("api_key_env", str | None, None, False),
    "judge_min_agreement": ("min_agreement", float, 0.8, False),
    "judge_min_n": ("min_n", int, 30, False),
    "judge_votes": ("votes", int, 1, False),
    "judge_max_spread": ("max_spread", float, 0.34, False),
    "judge_timeout_s": ("timeout_s", float, 120.0, False),
}
_JUDGE_KEYS = frozenset(_JUDGE_FIELDS)


def _build_judge(
    section: Mapping[str, Any],
    local_overrides: dict[str, str],
    provenance: dict[str, Provenance],
    *,
    kind: str,
) -> JudgeConfig | None:
    """Resolve the ``reward.judge_*`` keys: all required when ``kind == "judge"``,
    and refused outright otherwise (a declared setting nothing reads)."""
    if kind != "judge":
        stray = sorted(
            key for key in _JUDGE_KEYS if key in section or f"reward.{key}" in local_overrides
        )
        if stray:
            raise AgenticConfigRefusal(
                f"reward.{stray[0]}: is set, but reward.kind={kind!r} never uses it -- "
                f"judge settings are read only by reward.kind='judge'"
            )
        return None
    values: dict[str, Any] = {}
    for key, (field_name, py_type, default, required) in _JUDGE_FIELDS.items():
        values[field_name] = _resolve_scalar(
            dotted_key=f"reward.{key}",
            field_name=key,
            section_raw=section,
            overrides=local_overrides,
            py_type=py_type,
            default=default,
            required=required,
            provenance=provenance,
        )
    for field_name in ("base_url", "model", "calibration_path"):
        if not values[field_name]:
            raise AgenticConfigRefusal(f"reward.judge_{field_name}: must be a non-empty str")
    if bool(values["rubric_path"]) == bool(values["rubric_set_path"]):
        raise AgenticConfigRefusal(
            f"reward.judge_rubric_path / reward.judge_rubric_set_path: are "
            f"{values['rubric_path']!r} / {values['rubric_set_path']!r}: exactly one must be a "
            f"non-empty str (one rubric for every task, or a manifest of per-task rubrics)"
        )
    if not 0.0 < values["min_agreement"] <= 1.0:
        raise AgenticConfigRefusal(
            f"reward.judge_min_agreement: is {values['min_agreement']!r}: it must lie in (0, 1]"
        )
    if values["min_n"] < 1 or values["votes"] < 1:
        raise AgenticConfigRefusal(
            f"reward.judge_min_n / reward.judge_votes: are {values['min_n']!r} / "
            f"{values['votes']!r}: both must be >= 1"
        )
    if not 0.0 <= values["max_spread"] <= 1.0 or not values["timeout_s"] > 0.0:
        raise AgenticConfigRefusal(
            f"reward.judge_max_spread / reward.judge_timeout_s: are "
            f"{values['max_spread']!r} / {values['timeout_s']!r}: the spread must lie in "
            f"[0, 1] and the timeout must be > 0"
        )
    return JudgeConfig(**values)


def _build_stability(
    raw: Mapping[str, Any], overrides: dict[str, str], provenance: dict[str, Provenance]
) -> StabilityConfig:
    section = _strip_doc(raw, dotted_prefix="stability")
    local_overrides = _section_overrides(overrides, section="stability")
    types: dict[str, tuple[type, Any]] = {
        "ema_alpha": (float, 0.3),
        "drop_from_peak": (float, 0.5),
        "min_steps": (int, 10),
        "best_k": (int, 0),
        "action": (str, "warn"),
    }
    _refuse_unknown_keys(section, frozenset(types), section="stability")
    values = {
        name: _resolve_scalar(
            dotted_key=f"stability.{name}",
            field_name=name,
            section_raw=section,
            overrides=local_overrides,
            py_type=py_type,
            default=default,
            required=False,
            provenance=provenance,
        )
        for name, (py_type, default) in types.items()
    }
    return StabilityConfig(**values)


_SECTION_NAMES = (
    "policy",
    "trainer",
    "engine",
    "env",
    "harness",
    "budget",
    "sampling",
    "rollout",
    "reward",
)


def build_config(raw_config: Mapping[str, Any], overrides: Mapping[str, str]) -> AgenticRLConfig:
    """Build and validate an :class:`AgenticRLConfig` from an already-JSON-decoded
    mapping plus parsed ``--set`` overrides (see :func:`parse_set_overrides`).
    """
    top = _strip_doc(raw_config, dotted_prefix="<config root>")
    allowed_top = frozenset({*_SECTION_NAMES, "publish_root", "stability"})
    unknown_top = sorted(set(top) - allowed_top)
    if unknown_top:
        raise AgenticConfigRefusal(f"unknown key(s): {', '.join(unknown_top)}")
    provenance: dict[str, Provenance] = {}
    sections: dict[str, Any] = {}
    for name in _SECTION_NAMES:
        section_raw = top.get(name, {})
        builder = {
            "policy": _build_policy,
            "trainer": _build_trainer,
            "engine": _build_engine,
            "env": _build_env,
            "harness": _build_harness,
            "budget": _build_budget,
            "sampling": _build_sampling,
            "rollout": _build_rollout,
            "reward": _build_reward,
        }[name]
        sections[name] = builder(section_raw, dict(overrides), provenance)
    publish_root = _resolve_scalar(
        dotted_key="publish_root",
        field_name="publish_root",
        section_raw=top,
        overrides=dict(overrides),
        py_type=str,
        default=None,
        required=True,
        provenance=provenance,
    )
    stability = (
        _build_stability(top["stability"], dict(overrides), provenance)
        if "stability" in top
        else None
    )
    _refuse_unconsumed_overrides(overrides, provenance)
    _refuse_engine_policy_mismatch(sections["engine"], sections["policy"])
    if sections["rollout"].async_prefetch and sections["engine"].max_policy_lag < 2:
        raise AgenticConfigRefusal(
            f"rollout.async_prefetch: is true, but engine.max_policy_lag="
            f"{sections['engine'].max_policy_lag} -- a prefetched batch is generated before the "
            f"previous push, so it trains 2 updates behind; declare engine.max_policy_lag >= 2"
        )
    return AgenticRLConfig(
        policy=sections["policy"],
        trainer=sections["trainer"],
        engine=sections["engine"],
        env=sections["env"],
        harness=sections["harness"],
        budget=sections["budget"],
        sampling=sections["sampling"],
        rollout=sections["rollout"],
        reward=sections["reward"],
        publish_root=publish_root,
        provenance=provenance,
        stability=stability,
    )


def _served_model(command: Sequence[str]) -> str | None:
    """The model a vLLM (``serve <model>``) or SGLang (``--model[-path] <m>``) command
    serves, or ``None`` when the command does not name one."""
    toks = list(command)
    for i, tok in enumerate(toks[:-1]):
        if tok == "serve" and not toks[i + 1].startswith("-"):
            return toks[i + 1]
        if tok in ("--model", "--model-path"):
            return toks[i + 1]
    return None


def _refuse_engine_policy_mismatch(engine: EngineConfig, policy: PolicyConfig) -> None:
    """Refuse an engine command that serves a different model than the one trained.

    Measured on GB200 (2026-10-13): a run template kept ``vllm serve <9B qwen3_5 checkpoint>`` while
    policy.model_path pointed at Gemma-4-E4B / Qwen3.5-4B. The trainer loaded one model,
    the fleet sampled from another (Gemma-tokenized prompt ids decoded by a Qwen vocabulary
    -> no parsable output), and the first weight push failed. Nothing refused it.
    """
    served = _served_model(engine.command)
    if served is None or served == _MODEL_PATH_PLACEHOLDER:
        return
    if Path(served).expanduser() != Path(policy.model_path).expanduser():
        raise AgenticConfigRefusal(
            f"engine.command serves {served!r} but policy.model_path is "
            f"{policy.model_path!r}: the fleet would sample from a different model than the one "
            f"being trained. Name the same path, or use {_MODEL_PATH_PLACEHOLDER!r}."
        )


def load_config(path: str, raw_overrides: Sequence[str]) -> AgenticRLConfig:
    """Read ``path`` as JSON, apply ``--set`` overrides, and build a validated,
    provenance-tracked :class:`AgenticRLConfig`.

    Refuses (naming ``path``) a missing/unreadable file or invalid JSON, before
    any key is validated.
    """
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise AgenticConfigRefusal(f"{path}: could not be read ({exc})") from exc
    try:
        decoded = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AgenticConfigRefusal(f"{path}: invalid JSON ({exc})") from exc
    if not isinstance(decoded, Mapping):
        raise AgenticConfigRefusal(f"{path}: is {_described(decoded)}, expected a JSON object")
    overrides = parse_set_overrides(raw_overrides)
    return build_config(decoded, overrides)
