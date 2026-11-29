import pytest

from foundationscale.agentic_rl.sandbox import enroot


def test_repro_spawn_error_redacts_secrets(tmp_path, monkeypatch):
    spec = enroot.SandboxSpec(
        name="repro",
        image="unused.sqsh",
        data_root=str(tmp_path / "data"),
        image_store=str(tmp_path / "images"),
        scratch_root=str(tmp_path / "scratch"),
        network="public",
        env={"API_TOKEN": "secret-token"},
    )
    sandbox = enroot.EnrootSandbox(spec)
    sandbox._started = True

    def missing_enroot(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "enroot")

    monkeypatch.setattr(enroot.subprocess, "Popen", missing_enroot)
    with pytest.raises(enroot.SandboxError) as caught:
        sandbox.exec("curl -H 'Authorization: Bearer bearer-token' https://example.invalid")

    message = str(caught.value)
    assert "secret-token" not in message
    assert "bearer-token" not in message
