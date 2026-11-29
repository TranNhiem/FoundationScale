from foundationskills.core.change_contract import check


def test_repro_enumeration_failure_not_silent():
    def paths():
        yield "README.txt"
        raise RuntimeError("diff enumeration failed")

    problems = check("", paths())

    assert problems, "enumeration failure must not be reported as a successful check"
