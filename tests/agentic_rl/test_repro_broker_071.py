from pathlib import Path

from foundationscale.agentic_rl.sandbox import broker


def test_repro_token_toctou(tmp_path, monkeypatch):
    token_file = tmp_path / "broker-token"
    token_file.write_text("owner-token\n")
    token_file.chmod(0o600)
    real_read_text = Path.read_text

    def replace_after_permission_check(self, *args, **kwargs):
        if self == token_file:
            token_file.unlink()
            token_file.write_text("attacker-token\n")
            token_file.chmod(0o644)
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", replace_after_permission_check)

    try:
        token = broker.read_token(token_file)
    except broker.SandboxRefusal:
        return  # Rejecting the replaced, world-readable file is also correct.

    # A race-safe implementation may read the original file through its opened fd,
    # but must never return the token from the unchecked replacement.
    assert token == "owner-token"
