"""Host-executed tools over a hidden world (hidden-state tool server, slice 1).

Some tasks are answered by investigating a simulated world whose specification IS the answer
(e.g. the AI-Native Data Engine's ``factory-telemetry@v1``: the spec lists the injected faults).
Such a world must never be readable by the policy. :class:`EngineWorldTools` keeps it out of reach
by construction: the tools execute in the trainer process (``call``), the world is rebuilt from the
task's ``metadata[spec_key]`` -- which the policy never sees -- and a run that uses world tools gets
NO ``bash`` (see ``NativeToolLoop.host_tools`` and ``harness.tool_world``), so the policy has no
way to read a file at all. The policy's only access to the world is the fixed tool API.

Tool errors (unknown source, malformed window, ...) are observations for the policy, never
exceptions. A task without a usable world spec is a data bug: the binding returns an explicit
error observation naming the field, and the reward stays the engine verifier's business.
"""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from foundationscale.agentic_rl.harness.base import EpisodeTask
from foundationscale.agentic_rl.tools import ToolSpec

MAX_OBSERVATION_CHARS = 8000
_ARG_NAME = re.compile(r'"(\w+)"\s*:')
_RESERVED_WORLD_TOOL_NAMES = frozenset({"submit", "bash", "str_replace"})


class HostToolRefusal(ValueError):
    """A world-tool binding that cannot be built (names the field)."""


def _well_formed_env_name(value: object) -> bool:
    return isinstance(value, str) and bool(value) and "@" in value


@dataclass(frozen=True)
class EngineWorldTools:
    """The tools of one Data Engine ``tool_env`` plugin (e.g. ``factory-telemetry@v1``)."""

    env: str
    spec_key: str = "env_spec"
    _plugin: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not _well_formed_env_name(self.env):
            raise HostToolRefusal(
                f"EngineWorldTools: field 'env' is {self.env!r}: expected an engine tool_env name "
                f"like 'factory-telemetry@v1'"
            )
        try:
            from aidef import plugins  # type: ignore[import-not-found,unused-ignore]
        except ImportError as exc:
            raise HostToolRefusal(
                f"EngineWorldTools: field 'env' {self.env!r} needs the AI-Native Data Engine on "
                f"the trainer PYTHONPATH ({exc})"
            ) from None
        try:
            plugin = plugins.get("tool_env", self.env)
        except Exception as exc:  # noqa: BLE001 -- an unknown env is a config error, named here
            raise HostToolRefusal(
                f"EngineWorldTools: the engine has no tool_env {self.env!r}"
            ) from exc
        tools = (plugin.meta or {}).get("tools")
        if not isinstance(tools, Mapping) or not tools:
            raise HostToolRefusal(f"EngineWorldTools: tool_env {self.env!r} declares no tools")
        object.__setattr__(self, "_plugin", plugin)

    def specs(self) -> dict[str, ToolSpec]:
        """One ToolSpec per world tool; argument names come from the engine's own hints."""
        out: dict[str, ToolSpec] = {}
        for name, hint in self._plugin.meta["tools"].items():
            names = sorted(set(_ARG_NAME.findall(str(hint))))
            out[name] = ToolSpec(
                name=name,
                description=f"{self.env} tool {name}. Arguments: {hint}",
                parameters={
                    "type": "object",
                    "properties": {n: {"description": n} for n in names},
                    "additionalProperties": False,
                },
            )
        return out

    async def call(self, name: str, arguments: Mapping[str, Any], task: EpisodeTask) -> str:
        """Run one world tool for ``task``'s hidden world; the result is an observation string."""
        raw = (task.metadata or {}).get(self.spec_key)
        try:
            spec = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            spec = None
        if not isinstance(spec, dict):
            error = f"task {task.uid!r} carries no usable metadata[{self.spec_key!r}] world spec"
            return json.dumps({"error": error})
        try:
            out = self._plugin.impl(name, json.dumps(dict(arguments)), {"spec": spec})
        except Exception as exc:  # noqa: BLE001 -- tool faults are observations, not crashes
            out = json.dumps({"error": f"{type(exc).__name__}: {str(exc)[:120]}"})
        text = out if isinstance(out, str) else json.dumps(out)
        return text[:MAX_OBSERVATION_CHARS]


@dataclass(frozen=True)
class WorldToolSet:
    """The immutable, cached per-episode tool set for one exact world name."""

    world: str
    binding: EngineWorldTools
    specs: Mapping[str, ToolSpec]
    tools: Mapping[str, ToolSpec]
    tools_schema: tuple[Mapping[str, Any], ...]

    @property
    def host_tools(self) -> EngineWorldTools:
        return self.binding


class WorldToolsRegistry:
    """Lazy, concurrent-safe cache of allowlisted engine world bindings.

    Bindings are keyed by the exact world name. Plugin lookup, ``specs()`` derivation, the
    submit-plus-world registry, and its OpenAI schema all happen at most once per world and
    submit specification. The lock is synchronous deliberately: construction contains no await,
    and this also prevents duplicate construction if episodes are driven from different threads.
    """

    def __init__(self, allowed_tool_worlds: Iterable[str] = ()) -> None:
        if isinstance(allowed_tool_worlds, str):
            raise HostToolRefusal(
                "WorldToolsRegistry: field 'allowed_tool_worlds' must be a sequence of engine "
                "tool_env names, not one string"
            )
        names = tuple(allowed_tool_worlds)
        for name in names:
            if not _well_formed_env_name(name):
                raise HostToolRefusal(
                    f"WorldToolsRegistry: field 'allowed_tool_worlds' contains {name!r}: expected "
                    f"an engine tool_env name like 'factory-telemetry@v1'"
                )
        if len(set(names)) != len(names):
            raise HostToolRefusal(
                "WorldToolsRegistry: field 'allowed_tool_worlds' contains duplicate world names"
            )
        self.allowed: tuple[str, ...] = names
        self._allowed_set = frozenset(names)
        self._bindings: dict[str, EngineWorldTools] = {}
        self._specs: dict[str, Mapping[str, ToolSpec]] = {}
        self._toolsets: dict[tuple[str, int], WorldToolSet] = {}
        self._lock = threading.Lock()

    @property
    def allowed_tool_worlds(self) -> tuple[str, ...]:
        return self.allowed

    def __contains__(self, name: object) -> bool:
        return name in self._allowed_set

    def _check_allowed(self, name: str) -> None:
        if name not in self._allowed_set:
            raise HostToolRefusal(
                f"WorldToolsRegistry: field 'name' is {name!r}, which is not in the allowed set "
                f"{list(self.allowed)!r}"
            )

    def _binding_locked(self, name: str) -> EngineWorldTools:
        binding = self._bindings.get(name)
        if binding is not None:
            return binding
        binding = EngineWorldTools(name)
        specs = binding.specs()
        reserved = sorted(_RESERVED_WORLD_TOOL_NAMES.intersection(specs))
        if reserved:
            raise HostToolRefusal(
                f"WorldToolsRegistry: tool_env {name!r} declares reserved tool name(s) "
                f"{reserved!r}; a world episode exposes only submit and its own world tools"
            )
        self._bindings[name] = binding
        self._specs[name] = MappingProxyType(specs)
        return binding

    def get(self, name: str) -> EngineWorldTools:
        """Return the one cached binding for ``name``; disallowed names are config refusals."""
        self._check_allowed(name)
        with self._lock:
            return self._binding_locked(name)

    def select(self, name: str, *, submit: ToolSpec) -> WorldToolSet:
        """Return cached submit+world tools and their cached, deterministically ordered schema."""
        self._check_allowed(name)
        key = (name, id(submit))
        with self._lock:
            binding = self._binding_locked(name)
            selected = self._toolsets.get(key)
            if selected is not None:
                return selected
            specs = self._specs[name]
            tools: dict[str, ToolSpec] = {"submit": submit}
            tools.update(specs)
            if not set(specs) <= set(tools):
                raise HostToolRefusal(
                    f"WorldToolsRegistry: field 'tools' for {name!r} does not contain every "
                    f"tool served by its host binding"
                )
            frozen_tools = MappingProxyType(tools)
            selected = WorldToolSet(
                world=name,
                binding=binding,
                specs=specs,
                tools=frozen_tools,
                tools_schema=tuple(tool.to_openai() for tool in frozen_tools.values()),
            )
            self._toolsets[key] = selected
            return selected
