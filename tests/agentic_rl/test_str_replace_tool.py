"""str_replace: the opt-in file-edit tool (harness.tools = "default_edit").

Motivation (2026-11-29 failure analysis): ~74% of episodes end on the token budget and whole-file
heredoc writes were 73% of tool-call text -- a targeted edit costs only the changed lines.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from foundationscale.agentic_rl.tools import default_tools, edit_tools, str_replace_command


def _run(cmd: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["sh", "-c", cmd], cwd=cwd, capture_output=True, text=True, timeout=30)


def test_edits_exactly_one_occurrence(tmp_path: Path) -> None:
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 2\nz = 3\n")
    r = _run(str_replace_command(str(f), "y = 2", "y = 20"), tmp_path)
    assert r.returncode == 0 and "edited" in r.stdout
    assert f.read_text() == "x = 1\ny = 20\nz = 3\n"


@pytest.mark.parametrize("old,count", [("missing", 0), ("= ", 3)])
def test_refuses_zero_or_ambiguous_matches_and_leaves_the_file(tmp_path: Path, old, count) -> None:
    f = tmp_path / "a.py"
    f.write_text("x = 1\ny = 2\nz = 3\n")
    r = _run(str_replace_command(str(f), old, "Q"), tmp_path)
    assert r.returncode != 0 and f"matches {count} times" in r.stderr
    assert f.read_text() == "x = 1\ny = 2\nz = 3\n"


def test_creates_a_missing_file_only_with_an_empty_old_str(tmp_path: Path) -> None:
    new = tmp_path / "pkg" / "new.py"
    assert _run(str_replace_command(str(new), "", "print(1)\n"), tmp_path).returncode == 0
    assert new.read_text() == "print(1)\n"
    r = _run(str_replace_command(str(tmp_path / "nope.py"), "x", "y"), tmp_path)
    assert r.returncode != 0 and "does not exist" in r.stderr


def test_hostile_text_is_data_never_shell(tmp_path: Path) -> None:
    f = tmp_path / "a.sh"
    f.write_text("echo old\n")
    evil = 'echo "$(touch PWNED)" `touch PWNED2`; rm -rf ~ \' " \\\n$HOME'
    r = _run(str_replace_command(str(f), "echo old", evil), tmp_path)
    assert r.returncode == 0
    assert f.read_text() == evil + "\n"
    assert not (tmp_path / "PWNED").exists() and not (tmp_path / "PWNED2").exists()


def test_edit_tool_is_opt_in() -> None:
    assert "str_replace" not in default_tools()
    assert set(edit_tools()) == {"bash", "submit", "str_replace"}
