from pathlib import Path

from foundationskills.vetting import gate
from foundationskills.vetting.scan import CheckResult


def test_repro_install_symlink_race(tmp_path, monkeypatch):
    files = {"SKILL.md": b"vetted bytes"}
    project = tmp_path / "project"
    project.mkdir()
    target = project / "skills" / "demo"
    outside = tmp_path / "outside.txt"
    outside.write_bytes(b"original")

    def ok(*args, **kwargs):
        return CheckResult(id="VG-01", title="ok", status="PASS", note="")

    monkeypatch.setattr(gate._lock_mod, "read_tree", lambda path: files)
    monkeypatch.setattr(gate._lock_mod, "load_lock", lambda path: {})
    monkeypatch.setattr(gate._lock_mod, "lock_entry", lambda data, name: {})
    monkeypatch.setattr(gate._lock_mod, "tree_digest", lambda tree: "d" * 64)
    monkeypatch.setattr(gate._scan_mod, "parse_frontmatter", lambda data: {"description": "d"})
    collaborators = (
        (gate._lock_mod, ("check_source", "check_pins", "check_license", "check_scripts_policy")),
        (
            gate._scan_mod,
            (
                "check_network",
                "check_credentials",
                "check_dynamic_exec",
                "check_html_comments",
                "check_invisible_unicode",
                "check_allowed_tools",
                "check_github",
            ),
        ),
    )
    for module, names in collaborators:
        for name in names:
            monkeypatch.setattr(module, name, ok)

    real_exists = Path.exists

    def raced_exists(path):
        if path == target:
            # Attacker acts after validation, while target.exists() returns False.
            target.mkdir(parents=True)
            (target / "SKILL.md").symlink_to(outside)
            return False
        return real_exists(path)

    monkeypatch.setattr(Path, "exists", raced_exists)
    gate.run_gate(
        tmp_path / "skill",
        tmp_path / "skills.lock",
        "demo",
        advisory=lambda description, text: {"consistent": True},
        install_to=target,
        project_root=project,
    )

    assert outside.read_bytes() == b"original", "install followed a symlink outside project_root"
