"""Tool env defaults: agents cannot pip-install into the shared training interpreter."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from foundationscale.agentic_rl.cli import TOOL_ENV_DEFAULTS, _env_spec


def _config(env: dict[str, str]) -> SimpleNamespace:
    section = SimpleNamespace(
        backend="local",
        env=env,
        exec_timeout_s=120.0,
        episode_timeout_s=3600.0,
        max_output_bytes=65536,
        allow_unsandboxed=True,
        signature="off",
    )
    return SimpleNamespace(env=section)


def test_defaults_refuse_pip_installs():
    spec = _env_spec(_config({}))
    assert spec.env["PIP_REQUIRE_VIRTUALENV"] == "1"
    assert spec.env["PIP_NO_INDEX"] == "1"


def test_declared_env_is_kept_and_wins_on_overlap():
    spec = _env_spec(_config({"PYTHONPATH": "/tools", "PIP_NO_INDEX": "0"}))
    assert spec.env["PYTHONPATH"] == "/tools"
    assert spec.env["PIP_NO_INDEX"] == "0"
    assert spec.env["PIP_REQUIRE_VIRTUALENV"] == "1"


def test_defaults_are_read_only():
    with pytest.raises(TypeError):
        TOOL_ENV_DEFAULTS["PIP_NO_INDEX"] = "0"  # type: ignore[index]
