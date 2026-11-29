from foundationskills.verification import fixtures


def test_repro_empty_evidence_passes():
    na_fixtures = [
        fixtures.Fixture(
            name=kind,
            kind=kind,
            request=None,
            expected_status=None,
            not_applicable="not applicable to this skill",
            why="declared non-applicable",
        )
        for kind in fixtures.REQUIRED_KINDS
    ]
    problems = fixtures.coverage_problems(na_fixtures)
    assert problems == []

    report = fixtures.QualificationReport(
        skill="s",
        cases=(),
        false_accepts=0,
        false_rejects=0,
        errors=0,
        coverage_problems=tuple(problems),
    )
    assert report.exit_code == 95, "empty evidence must be UNMEASURED, not PASS"
