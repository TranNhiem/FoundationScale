"""Executable checks for the verification contract, fixtures, runner, and qualifier."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
from foundationskills.core.status import Status
from foundationskills.verification.contract import (
    Acceptance,
    PostconditionResult,
    RawVerdict,
    evaluate_postconditions,
    load_acceptance,
)
from foundationskills.verification.fixtures import (
    REQUIRED_KINDS,
    coverage_problems,
    load_fixtures,
)
from foundationskills.verification.runner import qualify, verify_run

ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = ROOT / "foundationskills" / "skills" / "fs_status"
ACCEPTANCE_PATH = SKILL_DIR / "verification" / "acceptance.json"
FIXTURE_DIR = SKILL_DIR / "verification" / "fixtures"


def make_raw(**changes: Any) -> RawVerdict:
    """Build an otherwise valid executed PASS verdict for invariant tests."""
    data: dict[str, Any] = {
        "verdict": "PASS",
        "source": "executed",
        "skill": "fs_status",
        "skill_status": "PASS",
        "checker_version": "v1",
        "acceptance_sha256": "a" * 64,
        "inputs_sha256": "b" * 64,
        "postconditions": (PostconditionResult("ok", True, "measured"),),
        "raw_output": "",
        "executed": True,
        "fresh_workdir": None,
        "reasons": (),
    }
    data.update(changes)
    return RawVerdict(**data)


def fixture_request(kind: str) -> dict[str, Any]:
    """Return one applicable fs_status fixture request by required kind."""
    fixture = next(item for item in load_fixtures(FIXTURE_DIR) if item.kind == kind)
    assert fixture.request is not None
    return fixture.request


def test_acceptance_is_frozen_with_file_hash_and_expected_kinds() -> None:
    """Acceptance covers both terminal statuses and all PASS/REFUSED obligations."""
    acceptance = load_acceptance(ACCEPTANCE_PATH)
    kinds = {item["kind"] for item in acceptance.postconditions}
    assert acceptance.skill == "fs_status"
    assert acceptance.version == "0.1.0"
    assert acceptance.sha256 == hashlib.sha256(ACCEPTANCE_PATH.read_bytes()).hexdigest()
    assert kinds == {
        "status_in",
        "pass_requires_payload_keys",
        "pass_requires_artifacts",
        "refused_writes_nothing",
        "payload_echoes_request",
    }


def test_raw_verdict_pass_invariants_and_round_trip() -> None:
    """Unexecuted, non-executed-source, unchecked, or failed checks cannot PASS."""
    verdict = make_raw()
    assert verdict.authorizes()
    assert RawVerdict.from_dict(verdict.to_dict()) == verdict
    invalid = (
        {"executed": False},
        {"source": "llm"},
        {"source": "narrative"},
        {"postconditions": ()},
        {"postconditions": (PostconditionResult("bad", False, "failed"),)},
    )
    for changes in invalid:
        with pytest.raises(ValueError):
            make_raw(**changes)


def test_llm_source_never_authorizes() -> None:
    """Even an executed LLM-labelled row lacks the executed-source authorization."""
    verdict = make_raw(verdict="FAIL", source="llm", skill_status=None, postconditions=())
    assert not verdict.authorizes()


def test_fixture_coverage_and_doctrine_statuses() -> None:
    """All required cases exist, with only the genuinely inapplicable stale case exempt."""
    fixtures = load_fixtures(FIXTURE_DIR)
    by_kind = {fixture.kind: fixture for fixture in fixtures}
    assert set(by_kind) == set(REQUIRED_KINDS)
    assert coverage_problems(fixtures) == []
    assert by_kind["good"].expected_status == Status.PASS.value
    assert by_kind["stale"].not_applicable
    for kind in REQUIRED_KINDS:
        if kind not in {"good", "stale"}:
            assert by_kind[kind].expected_status == Status.REFUSED.value


def test_refused_writes_nothing_postcondition(tmp_path: Path) -> None:
    """An artifact file invalidates REFUSED, while an empty artifacts directory passes."""
    acceptance = Acceptance("fs_status", "0.1.0", ({"kind": "refused_writes_nothing"},), "c" * 64)
    arguments = {
        "request": {},
        "status": "REFUSED",
        "payload": {},
        "artifacts": [],
        "workdir": tmp_path,
    }
    assert evaluate_postconditions(acceptance, **arguments)[0].ok
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "unexpected.json").write_text("{}", encoding="utf-8")
    assert not evaluate_postconditions(acceptance, **arguments)[0].ok


def test_real_verify_run_good_and_refused() -> None:
    """The real child produces measured PASS for good input and clean REFUSED for bad input."""
    good = verify_run("fs_status", fixture_request("good"), ACCEPTANCE_PATH)
    assert good.verdict == "PASS"
    assert good.skill_status == Status.PASS.value
    assert good.executed and good.authorizes()
    assert good.acceptance_sha256 == load_acceptance(ACCEPTANCE_PATH).sha256
    assert all(item.ok for item in good.postconditions)
    assert len(good.raw_output) <= 20000

    refused = verify_run("fs_status", fixture_request("bad"), ACCEPTANCE_PATH)
    assert refused.skill_status == Status.REFUSED.value
    assert refused.verdict == "PASS"
    assert refused.executed
    assert all(item.ok for item in refused.postconditions)


def test_unknown_skill_is_error_not_pass(tmp_path: Path) -> None:
    """A child registry failure is an unexecuted ERROR, never positive evidence."""
    name = "fs_skill_that_cannot_exist"
    path = tmp_path / "acceptance.json"
    path.write_text(
        json.dumps(
            {
                "skill": name,
                "version": "1",
                "postconditions": [{"kind": "status_in", "allowed": ["PASS"]}],
            }
        ),
        encoding="utf-8",
    )
    verdict = verify_run(name, {}, path, timeout_s=30.0)
    assert verdict.verdict == "ERROR"
    assert not verdict.executed
    assert verdict.skill_status is None
    assert verdict.postconditions == ()
    assert verdict.reasons
    assert not verdict.authorizes()


def test_qualify_fs_status() -> None:
    """The complete fixture matrix qualifies without false decisions or coverage gaps."""
    report = qualify("fs_status", SKILL_DIR)
    assert report.skill == "fs_status"
    assert report.false_accepts == 0
    assert report.false_rejects == 0
    assert report.errors == 0
    assert report.coverage_problems == ()
    assert report.exit_code == 0


def test_cli_default_skill_dir_resolves_from_the_package_not_the_cwd(tmp_path, monkeypatch) -> None:
    from foundationskills.verification.runner import main as verify_main

    monkeypatch.chdir(tmp_path)  # anywhere but the repo
    assert verify_main(["fs_status", "--out", str(tmp_path / "r.json")]) == 0
    assert verify_main(["no_such_skill"]) == 96


def test_malformed_acceptance_is_a_refusal_not_a_crash(tmp_path) -> None:
    from foundationskills.verification.runner import main as verify_main

    skill_dir = tmp_path / "fs_status"
    (skill_dir / "verification" / "fixtures").mkdir(parents=True)
    (skill_dir / "verification" / "acceptance.json").write_text('{"skill": "fs_status"} trailing')
    assert verify_main(["fs_status", "--skill-dir", str(skill_dir)]) == 96


def test_withdrawing_the_evidence_flips_the_verdict() -> None:
    """Roadmap exit gate: the same claim PASSes with its evidence and stops passing without it."""
    from pathlib import Path

    from foundationskills.verification.runner import verify_run

    acc = Path(__file__).resolve().parents[2] / (
        "foundationskills/skills/measured_or_unmeasured/verification/acceptance.json"
    )
    claim = {"id": "c", "claim": "recorded", "asserted_status": "PASS"}
    with_evidence = verify_run(
        "measured_or_unmeasured",
        {"claims": [{**claim, "evidence": "request.json#claims"}], "artifact_id": "flip-a"},
        acc,
    )
    withdrawn = verify_run(
        "measured_or_unmeasured",
        {"claims": [{**claim, "evidence": "request.json#no_such_field"}], "artifact_id": "flip-b"},
        acc,
    )
    assert with_evidence.skill_status == "PASS" and with_evidence.authorizes()
    assert (
        withdrawn.skill_status == "UNMEASURED"
        and not withdrawn.authorizes()
        or withdrawn.skill_status != "PASS"
    )


def test_workdir_files_seed_the_fresh_workdir_and_cannot_escape(tmp_path) -> None:
    import json as _json

    import pytest as _pytest
    from foundationskills.verification.fixtures import load_fixtures

    fx_dir = tmp_path / "fixtures"
    fx_dir.mkdir()
    (fx_dir / "good.json").write_text(
        _json.dumps(
            {
                "kind": "good",
                "request": {},
                "expected_status": "PASS",
                "why": "x",
                "workdir_files": {"../escape.json": {"a": 1}},
            }
        )
    )
    with _pytest.raises(ValueError, match="inside the workdir"):
        load_fixtures(fx_dir)


def test_side_effecting_skill_fixtures_are_refused_unless_audited(tmp_path) -> None:
    import json as _json

    from foundationskills.verification.runner import main as verify_main

    for kind, audited, expect in (("launches_jobs", None, 96), ("downloads", None, 96)):
        d = tmp_path / kind / "verification"
        (d / "fixtures").mkdir(parents=True)
        payload = {"skill": "fs_status", "side_effects": kind}
        if audited:
            payload["audited_safe_fixtures"] = audited
        (d / "side_effects.json").write_text(_json.dumps(payload))
        assert verify_main(["fs_status", "--skill-dir", str(tmp_path / kind)]) == expect
    undeclared = tmp_path / "undeclared" / "verification" / "fixtures"
    undeclared.mkdir(parents=True)
    assert verify_main(["fs_status", "--skill-dir", str(tmp_path / "undeclared")]) == 96


def test_failure_class_is_recorded_per_run_and_per_qualify_case(tmp_path: Path) -> None:
    """Every verdict carries the envelope failure class; ERROR runs are verifier_error."""
    good = verify_run("fs_status", fixture_request("good"), ACCEPTANCE_PATH)
    assert good.failure_class == "none"
    refused = verify_run("fs_status", fixture_request("bad"), ACCEPTANCE_PATH)
    assert refused.failure_class in {"refusal", "validation_failure"}
    assert RawVerdict.from_dict(refused.to_dict()).failure_class == refused.failure_class

    path = tmp_path / "acceptance.json"
    path.write_text(
        json.dumps(
            {
                "skill": "fs_skill_that_cannot_exist",
                "version": "1",
                "postconditions": [{"kind": "status_in", "allowed": ["PASS"]}],
            }
        ),
        encoding="utf-8",
    )
    error = verify_run("fs_skill_that_cannot_exist", {}, path, timeout_s=30.0)
    assert error.failure_class == "verifier_error"

    report = qualify("fs_status", SKILL_DIR)
    for case in report.cases:
        if case["verdict"] is None:
            assert case["failure_class"] is None
        elif case["actual_status"] == Status.PASS.value:
            assert case["failure_class"] == "none"
        else:
            assert case["failure_class"] not in (None, "none")


def test_unknown_child_failure_class_is_dropped() -> None:
    """A child cannot inject a class outside the envelope vocabulary."""
    from foundationskills.verification.runner import _known_failure_class

    assert _known_failure_class("refusal") == "refusal"
    assert _known_failure_class("totally_fine") is None
    assert _known_failure_class(3) is None


def test_old_verdict_dicts_without_failure_class_still_load() -> None:
    data = make_raw().to_dict()
    data.pop("failure_class")
    assert RawVerdict.from_dict(data).failure_class is None
