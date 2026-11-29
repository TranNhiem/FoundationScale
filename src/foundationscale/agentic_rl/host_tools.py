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
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from foundationscale.agentic_rl.harness.base import EpisodeTask
from foundationscale.agentic_rl.tools import ToolSpec

MAX_OBSERVATION_CHARS = 8000
_ARG_NAME = re.compile(r'"(\w+)"\s*:')


class HostToolRefusal(ValueError):
    """A world-tool binding that cannot be built (names the field)."""


@dataclass(frozen=True)
class EngineWorldTools:
    """The tools of one Data Engine ``tool_env`` plugin (e.g. ``factory-telemetry@v1``)."""

    env: str
    spec_key: str = "env_spec"
    _plugin: Any = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.env, str) or "@" not in self.env:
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
