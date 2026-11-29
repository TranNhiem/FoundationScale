"""Hidden-state world tools executed in the trainer (agentic_rl.host_tools + NativeToolLoop)."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl import markup
from foundationscale.agentic_rl.config import AgenticConfigRefusal, build_config
from foundationscale.agentic_rl.contracts import SegmentKind
from foundationscale.agentic_rl.harness.base import EpisodeTask
from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoopRefusal
from foundationscale.agentic_rl.host_tools import EngineWorldTools, HostToolRefusal
from foundationscale.agentic_rl.tools import default_tools

_SPEC = importlib.util.spec_from_file_location(
    "_hst_loop_helpers", Path(__file__).with_name("test_native_tool_loop.py")
)
assert _SPEC is not None and _SPEC.loader is not None
_H = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _H
_SPEC.loader.exec_module(_H)

REPO = Path(__file__).resolve().parents[2]
WORLD = {"faults": {"WT-01": 3}}


def _fake_engine(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str, Any]]:
    calls: list[tuple[str, str, Any]] = []

    def impl(tool: str, args: str, state: Any) -> str:
        calls.append((tool, args, state))
        if tool == "boom":
            raise RuntimeError("world crashed")
        if tool == "count":
            a = json.loads(args)
            return json.dumps(
                {
                    "source": a.get("source"),
                    "faults": state["spec"]["faults"].get(a.get("source"), 0),
                }
            )
        return json.dumps({"tools": ["count", "boom"]})

    plugin = types.SimpleNamespace(
        impl=impl, meta={"tools": {"describe": "{}", "count": '{"source": "..."}', "boom": "{}"}}
    )

    def get(kind: str, name: str) -> Any:
        if (kind, name) != ("tool_env", "fake-world@v1"):
            raise KeyError(name)
        return plugin

    plugins = types.ModuleType("aidef.plugins")
    plugins.get = get  # type: ignore[attr-defined]
    aidef = types.ModuleType("aidef")
    aidef.plugins = plugins  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aidef", aidef)
    monkeypatch.setitem(sys.modules, "aidef.plugins", plugins)
    return calls


def _task(spec: object = WORLD) -> EpisodeTask:
    meta = {"env_spec": json.dumps(spec)} if spec is not None else {}
    return EpisodeTask(
        uid="w", session_id="w#0", messages=({"role": "user", "content": "q"},), metadata=meta
    )


def _call_text(name: str, **args: str) -> str:
    body = "".join(
        markup.PARAMETER_OPEN_PREFIX + k + markup.TAG_CLOSE + v + markup.PARAMETER_CLOSE
        for k, v in args.items()
    )
    return (
        markup.TOOL_CALL_OPEN
        + markup.FUNCTION_OPEN_PREFIX
        + name
        + markup.TAG_CLOSE
        + body
        + markup.FUNCTION_CLOSE
        + markup.TOOL_CALL_CLOSE
    )


def test_specs_and_calls_rebuild_the_hidden_world(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_engine(monkeypatch)
    world = EngineWorldTools("fake-world@v1")
    specs = world.specs()
    assert sorted(specs) == ["boom", "count", "describe"]
    assert dict(specs["count"].parameters)["properties"].keys() == {"source"}
    out = asyncio.run(world.call("count", {"source": "WT-01"}, _task()))
    assert json.loads(out) == {"source": "WT-01", "faults": 3}
    assert calls[-1][2] == {"spec": WORLD}  # the world comes from task metadata, never the prompt
    crashed = asyncio.run(world.call("boom", {}, _task()))
    assert "RuntimeError: world crashed" in crashed  # a tool fault is an observation
    missing = asyncio.run(world.call("count", {"source": "WT-01"}, _task(spec=None)))
    assert "metadata['env_spec']" in missing
    bad = asyncio.run(world.call("count", {}, _task(spec="not-a-dict")))
    assert "no usable" in bad


def test_binding_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch)
    with pytest.raises(HostToolRefusal, match="field 'env'"):
        EngineWorldTools("no-version")
    with pytest.raises(HostToolRefusal, match="has no tool_env"):
        EngineWorldTools("other@v1")
    monkeypatch.setitem(sys.modules, "aidef", None)
    with pytest.raises(HostToolRefusal, match="PYTHONPATH"):
        EngineWorldTools("fake-world@v1")


def test_a_declared_world_without_tools_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch)
    sys.modules["aidef.plugins"].get = lambda kind, name: types.SimpleNamespace(meta={}, impl=None)  # type: ignore[attr-defined]
    with pytest.raises(HostToolRefusal, match="declares no tools"):
        EngineWorldTools("fake-world@v1")


def test_the_loop_routes_world_tools_and_has_no_bash(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch)
    world = EngineWorldTools("fake-world@v1")
    tools = {"submit": default_tools()["submit"], **world.specs()}
    loop = _H._loop(tools=tools, host_tools=world)
    generations = [
        _H._generation(_call_text("count", source="WT-01")),
        _H._generation(_H._submit_call_text("three faults")),
    ]
    env = _H.FakeEnvironment(execute_fn=lambda command: pytest.fail("no shell in a world run"))
    outcome = _H._run(loop, _task(), _H.ScriptedClient(generations), env, _H._budget())
    observation = next(t for t in outcome.trajectory_turns if t.kind == SegmentKind.TOOL_RESULT)
    assert observation.token_ids and outcome.submitted_answer == "three faults"
    with pytest.raises(NativeToolLoopRefusal, match="not in 'tools'"):
        _H._loop(tools=default_tools(), host_tools=world)


def test_config_tool_world() -> None:
    raw = json.loads((REPO / "examples" / "agentic_rl" / "music_s0.json").read_text())
    raw["rollout"]["tasks_path"] = str(REPO / raw["rollout"]["tasks_path"])
    raw["harness"]["tool_world"] = "factory-telemetry@v1"
    assert build_config(raw, {}).harness.tool_world == "factory-telemetry@v1"
    raw["harness"]["tool_world"] = "factory"
    with pytest.raises(AgenticConfigRefusal, match="harness.tool_world"):
        build_config(raw, {})
    raw["harness"].update({"tool_world": "factory-telemetry@v1", "tools": "none"})
    with pytest.raises(AgenticConfigRefusal, match="unusable"):
        build_config(raw, {})


def test_an_unparseable_world_spec_is_an_observation(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch)
    task = EpisodeTask(
        uid="w", session_id="w#0", messages=({"role": "user", "content": "q"},),
        metadata={"env_spec": "{not json"},
    )  # fmt: skip
    out = asyncio.run(EngineWorldTools("fake-world@v1").call("count", {}, task))
    assert "no usable" in out
