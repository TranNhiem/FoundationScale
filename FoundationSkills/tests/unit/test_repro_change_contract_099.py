from foundationskills.core import change_contract


def test_repro_dotdot_protected_path():
    touched = "sandbox/../FoundationSkills/foundationskills/core/change_contract.py"
    assert change_contract.check("", [touched]) == ["missing Change-Contract block"]
