from foundationskills.vetting import gate


def test_repro_advisory_string_truthiness(tmp_path, monkeypatch):
    def passed(cid):
        return gate.CheckResult(id=cid, title=cid, status="PASS", note="ok")

    monkeypatch.setattr(gate._lock_mod, "read_tree", lambda path: {"SKILL.md": b"body"})
    monkeypatch.setattr(gate._lock_mod, "load_lock", lambda path: {})
    monkeypatch.setattr(gate._lock_mod, "lock_entry", lambda data, name: {})
    monkeypatch.setattr(gate._lock_mod, "tree_digest", lambda files: "a" * 64)
    monkeypatch.setattr(gate._scan_mod, "parse_frontmatter", lambda data: {"description": "desc"})

    simple_checks = {
        gate._lock_mod: {
            "check_source": "VG-01",
            "check_pins": "VG-02",
            "check_license": "VG-03",
            "check_scripts_policy": "VG-10",
        },
        gate._scan_mod: {
            "check_network": "VG-04",
            "check_credentials": "VG-05",
            "check_dynamic_exec": "VG-06",
            "check_html_comments": "VG-07",
            "check_invisible_unicode": "VG-08",
            "check_allowed_tools": "VG-09",
            "check_github": "VG-14",
        },
    }
    for module, checks in simple_checks.items():
        for function_name, cid in checks.items():
            monkeypatch.setattr(module, function_name, lambda *args, cid=cid: passed(cid))

    def advisory(description, skill_text):
        return {"consistent": "false", "reason": "description contradicts body"}

    report = gate.run_gate(
        tmp_path / "skill",
        tmp_path / "skills.lock",
        "demo",
        advisory=advisory,
        project_root=tmp_path,
    )
    vg11 = next(check for check in report["checks"] if check["id"] == "VG-11")
    assert vg11["status"] == "UNMEASURED"
    assert report["status"] == "UNMEASURED"
    assert report["exit_code"] == 95
