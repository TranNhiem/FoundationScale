from foundationskills.core.status import Status
from foundationskills.skills.compression import skill as skill_module


def test_repro_empty_preflight_report(tmp_path, monkeypatch):
    monkeypatch.setattr(
        skill_module,
        "preflight_argv",
        lambda *args: ["preflight.py", "--out", str(tmp_path / "cap.json")],
    )
    request = {"model": "unused", "artifact_root": str(tmp_path), "bits": 4}

    for report in ({}, {"overall": "UNKN", "checks": []}):
        skill = skill_module.CompressionSkill(
            preflight_runner=lambda argv, timeout_s, report=report: (0, report)
        )
        result = skill._check(request)
        assert result.status is Status.UNMEASURED, (
            f"exit-0 preflight without successful evaluated checks passed: {report}"
        )
