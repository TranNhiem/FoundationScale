"""Per-task hidden-world routing mixed with ordinary bash episodes."""

from __future__ import annotations

import asyncio
import dataclasses
import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from foundationscale.agentic_rl import markup
from foundationscale.agentic_rl.config import AgenticConfigRefusal, build_config
from foundationscale.agentic_rl.envs.base import ExecResult
from foundationscale.agentic_rl.harness.base import EpisodeTask
from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoopRefusal
from foundationscale.agentic_rl.host_tools import WorldToolsRegistry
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


def _fake_engine(monkeypatch: pytest.MonkeyPatch) -> tuple[list[str], list[Any]]:
    constructed: list[str] = []
    states: list[Any] = []

    def impl(tool: str, args: str, state: Any) -> str:
        states.append(state)
        source = json.loads(args).get("source")
        return json.dumps({"faults": state["spec"]["faults"].get(source, 0)})

    def get(kind: str, name: str) -> Any:
        assert kind == "tool_env"
        if name not in (V3A, "fake-world@v3b"):
            raise KeyError(name)
        constructed.append(name)
        return types.SimpleNamespace(
            impl=impl, meta={"tools": {"count": '{"source": "..."}', "describe": "{}"}}
        )

    plugins = types.ModuleType("aidef.plugins")
    plugins.get = get  # type: ignore[attr-defined]
    aidef = types.ModuleType("aidef")
    aidef.plugins = plugins  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aidef", aidef)
    monkeypatch.setitem(sys.modules, "aidef.plugins", plugins)
    return constructed, states


def _task(uid: str, world: object = None) -> EpisodeTask:
    metadata = (
        {}
        if world is None
        else {"tool_world": world, "env_spec": json.dumps({"faults": {"WT-01": 3}})}
    )
    return EpisodeTask(
        uid=uid, session_id=f"{uid}#0", metadata=metadata,
        messages=({"role": "user", "content": "q"},),
    )  # fmt: skip


def _call(name: str, **args: str) -> str:
    body = "".join(
        markup.PARAMETER_OPEN_PREFIX + k + markup.TAG_CLOSE + v + markup.PARAMETER_CLOSE
        for k, v in args.items()
    )
    return (
        markup.TOOL_CALL_OPEN + markup.FUNCTION_OPEN_PREFIX + name + markup.TAG_CLOSE
        + body + markup.FUNCTION_CLOSE + markup.TOOL_CALL_CLOSE
    )  # fmt: skip


def _loop(registry: WorldToolsRegistry) -> Any:
    return dataclasses.replace(_H._loop(tools=default_tools()), world_tools=registry)


def test_mixed_batch_and_world_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed, states = _fake_engine(monkeypatch)
    registry = WorldToolsRegistry((V3A,))
    loop = _loop(registry)
    bash_commands: list[str] = []

    def bash(command: str) -> ExecResult:
        bash_commands.append(command)
        return ExecResult(
            stdout="bash-ok",
            stderr="",
            exit_code=0,
            timed_out=False,
            truncated_bytes=0,
            seconds=0.0,
        )

    world_env = _H.FakeEnvironment(execute_fn=lambda _: pytest.fail("world episode used bash"))
    bash_env = _H.FakeEnvironment(execute_fn=bash)
    world_client = _H.ScriptedClient(
        [
            _H._generation(_call("count", source="WT-01")),
            _H._generation(_H._submit_call_text("world done")),
        ]
    )
    bash_client = _H.ScriptedClient(
        [
            _H._generation(_call("bash", command="pwd")),
            _H._generation(_H._submit_call_text("bash done")),
        ]
    )

    async def batch() -> tuple[Any, Any]:
        return await asyncio.gather(
            loop.run_episode(_task("world", V3A), client=world_client, env=world_env,
                             budget=_H._budget()),
            loop.run_episode(_task("bash"), client=bash_client, env=bash_env,
                             budget=_H._budget()),
        )  # fmt: skip

    world_out, bash_out = asyncio.run(batch())
    assert (world_out.submitted_answer, bash_out.submitted_answer) == ("world done", "bash done")
    assert bash_commands == ["pwd"]
    assert states == [{"spec": {"faults": {"WT-01": 3}}}]
    assert constructed == [V3A]
    assert world_out.metadata["tool_world"] == V3A
    assert bash_out.metadata["tool_world"] == "default"
    selected = registry.select(V3A, submit=default_tools()["submit"])
    assert set(selected.tools) == {"submit", "count", "describe"}
    assert (
        "bash" not in selected.tools and "bash" not in selected.tools_schema[0]["function"]["name"]
    )


def test_unknown_world_refuses_before_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch)
    loop = _loop(WorldToolsRegistry((V3A,)))

    class NoGeneration:
        async def generate(self, *args: Any) -> Any:
            pytest.fail("an unknown world reached generation")

    with pytest.raises(NativeToolLoopRefusal) as caught:
        asyncio.run(loop.run_episode(
            _task("bad-task", "unknown@v9"), client=NoGeneration(),
            env=_H.FakeEnvironment(), budget=_H._budget(),
        ))  # fmt: skip
    message = str(caught.value)
    assert "bad-task" in message and "metadata['tool_world']" in message
    assert "unknown@v9" in message and V3A in message


def test_config_tool_worlds_and_mutual_exclusion() -> None:
    raw = json.loads((REPO / "examples" / "agentic_rl" / "music_s0.json").read_text())
    raw["rollout"]["tasks_path"] = str(REPO / raw["rollout"]["tasks_path"])
    assert build_config(raw, {}).harness.tool_worlds == ()
    raw["harness"]["tool_worlds"] = [V3A]
    assert build_config(raw, {}).harness.tool_worlds == (V3A,)
    raw["harness"]["tool_world"] = V3A
    with pytest.raises(AgenticConfigRefusal) as caught:
        build_config(raw, {})
    assert "harness.tool_world" in str(caught.value)
    assert "harness.tool_worlds" in str(caught.value)
