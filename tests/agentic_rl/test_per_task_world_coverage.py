"""Focused refusal and caching tests for per-task tool-world routing."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl.config import AgenticConfigRefusal, build_config
from foundationscale.agentic_rl.harness.base import EpisodeTask
from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoopRefusal
from foundationscale.agentic_rl.host_tools import (
    EngineWorldTools,
    HostToolRefusal,
    WorldToolsRegistry,
)
from foundationscale.agentic_rl.tools import default_tools

_SPEC = importlib.util.spec_from_file_location(
    "_ptw_loop_helpers", Path(__file__).with_name("test_native_tool_loop.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_H = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _H
_SPEC.loader.exec_module(_H)
REPO = Path(__file__).resolve().parents[2]
V3A = "fake-world@v3a"
V3B = "fake-world@v3b"


def _fake_engine(
    monkeypatch: pytest.MonkeyPatch,
    declarations: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    constructed: list[str] = []
    if declarations is None:
        declarations = {
            V3A: {"count": '{"source": "..."}', "describe": "{}"},
            V3B: {"count": '{"source": "..."}', "describe": "{}"},
        }

    def impl(tool: str, args: str, state: Any) -> str:
        return json.dumps({"tool": tool, "arguments": json.loads(args), "state": state})

    def get(kind: str, name: str) -> Any:
        assert kind == "tool_env"
        if name not in declarations:
            raise KeyError(name)
        constructed.append(name)
        return types.SimpleNamespace(impl=impl, meta={"tools": declarations[name]})

    plugins = types.ModuleType("aidef.plugins")
    plugins.get = get  # type: ignore[attr-defined]
    aidef = types.ModuleType("aidef")
    aidef.plugins = plugins  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aidef", aidef)
    monkeypatch.setitem(sys.modules, "aidef.plugins", plugins)
    return constructed


def _task(uid: str, world: object) -> EpisodeTask:
    return EpisodeTask(
        uid=uid,
        session_id=f"{uid}#0",
        metadata={"tool_world": world},
        messages=({"role": "user", "content": "q"},),
    )


def _raw_config() -> dict[str, Any]:
    raw = json.loads((REPO / "examples" / "agentic_rl" / "music_s0.json").read_text())
    raw["rollout"]["tasks_path"] = str(REPO / raw["rollout"]["tasks_path"])
    return raw


def test_registry_validates_names_and_exposes_allowlist() -> None:
    with pytest.raises(HostToolRefusal) as caught:
        WorldToolsRegistry(V3A)
    assert "allowed_tool_worlds" in str(caught.value)
    assert "not one string" in str(caught.value)

    with pytest.raises(HostToolRefusal) as caught:
        WorldToolsRegistry(("not-an-engine-world",))
    assert "not-an-engine-world" in str(caught.value)
    assert "factory-telemetry@v1" in str(caught.value)

    with pytest.raises(HostToolRefusal) as caught:
        WorldToolsRegistry((V3A, V3A))
    assert "duplicate world names" in str(caught.value)

    registry = WorldToolsRegistry((V3A,))
    assert registry.allowed_tool_worlds == (V3A,)
    assert V3A in registry
    assert V3B not in registry
    with pytest.raises(HostToolRefusal) as caught:
        registry.get(V3B)
    assert V3B in str(caught.value)
    assert V3A in str(caught.value)


def test_registry_constructs_once_and_reuses_selected_toolset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed = _fake_engine(monkeypatch)
    registry = WorldToolsRegistry((V3A,))

    binding = registry.get(V3A)
    assert binding.env == V3A
    assert registry.get(V3A) is binding
    assert constructed == [V3A]

    submit = default_tools()["submit"]
    selected = registry.select(V3A, submit=submit)
    assert registry.select(V3A, submit=submit) is selected
    assert selected.host_tools is binding
    assert set(selected.specs) == {"count", "describe"}
    assert set(selected.tools) == {"submit", "count", "describe"}
    assert [entry["function"]["name"] for entry in selected.tools_schema] == [
        "submit",
        "count",
        "describe",
    ]
    assert constructed == [V3A]


def test_registry_refuses_reserved_world_tool_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_engine(monkeypatch, {V3A: {"count": "{}", "submit": "{}"}})
    registry = WorldToolsRegistry((V3A,))

    with pytest.raises(HostToolRefusal) as caught:
        registry.get(V3A)
    assert V3A in str(caught.value)
    assert "reserved tool name(s)" in str(caught.value)
    assert "submit" in str(caught.value)


class _DisappearingSpecs:
    """Fault injection: dict.update sees no keys, while iteration sees a served tool."""

    def keys(self) -> tuple[str, ...]:
        return ()

    def __iter__(self) -> Iterator[str]:
        return iter(("count",))


def test_select_retains_served_tool_consistency_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_engine(monkeypatch)
    registry = WorldToolsRegistry((V3A,))
    registry.get(V3A)

    # Valid public inputs cannot desynchronise the cached specs from the published tools.
    # Corrupt that internal invariant to exercise the defensive public-select refusal.
    monkeypatch.setattr(registry, "_specs", {V3A: _DisappearingSpecs()})
    with pytest.raises(HostToolRefusal) as caught:
        registry.select(V3A, submit=default_tools()["submit"])
    assert V3A in str(caught.value)
    assert "does not contain every tool served by its host binding" in str(caught.value)


def test_loop_refuses_a_non_registry_world_tools_value() -> None:
    loop = _H._loop(tools=default_tools())

    with pytest.raises(NativeToolLoopRefusal) as caught:
        dataclasses.replace(loop, world_tools=object())
    assert "field 'world_tools'" in str(caught.value)
    assert "WorldToolsRegistry" in str(caught.value)


def test_loop_world_tools_require_submit() -> None:
    tools = dict(default_tools())
    tools.pop("submit")
    loop = _H._loop(tools=tools)

    with pytest.raises(NativeToolLoopRefusal) as caught:
        dataclasses.replace(loop, world_tools=WorldToolsRegistry((V3A,)))
    assert "world_tools" in str(caught.value)
    assert "requires 'submit'" in str(caught.value)


def test_loop_refuses_legacy_host_disallowed_by_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed = _fake_engine(monkeypatch)
    binding = EngineWorldTools(V3A)
    tools = {**default_tools(), **binding.specs()}
    loop = _H._loop(tools=tools)

    with pytest.raises(NativeToolLoopRefusal) as caught:
        dataclasses.replace(
            loop,
            host_tools=binding,
            world_tools=WorldToolsRegistry((V3B,)),
        )
    message = str(caught.value)
    assert "host_tools" in message and "world_tools" in message
    assert V3A in message and V3B in message
    assert constructed == [V3A]


def test_public_admission_validates_legacy_world_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_engine(monkeypatch)
    binding = EngineWorldTools(V3A)
    tools = {**default_tools(), **binding.specs()}
    loop = dataclasses.replace(_H._loop(tools=tools), host_tools=binding)

    assert loop.validate_task_admission(_task("admitted", V3A)) is None
    with pytest.raises(NativeToolLoopRefusal) as caught:
        loop.validate_task_admission(_task("malformed", "no-version-tag"))
    message = str(caught.value)
    assert "malformed" in message
    assert "metadata['tool_world']" in message
    assert "no-version-tag" in message and V3A in message


def test_config_parses_cli_world_list_and_refuses_duplicates() -> None:
    config = build_config(
        _raw_config(),
        {"harness.tool_worlds": json.dumps([V3A, V3B])},
    )
    assert config.harness.tool_worlds == (V3A, V3B)

    with pytest.raises(AgenticConfigRefusal) as caught:
        build_config(_raw_config(), {"harness.tool_worlds": [V3A, V3A]})
    assert "harness.tool_worlds" in str(caught.value)
    assert "distinct engine" in str(caught.value)


def test_config_world_list_requires_default_tools() -> None:
    raw = _raw_config()
    raw["harness"]["tool_worlds"] = [V3A]
    raw["harness"]["tools"] = "none"

    with pytest.raises(AgenticConfigRefusal) as caught:
        build_config(raw, {})
    assert "harness.tool_worlds" in str(caught.value)
    assert "harness.tools='none'" in str(caught.value)
