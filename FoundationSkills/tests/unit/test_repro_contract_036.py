import pytest
from foundationskills.verification.contract import RawVerdict


def test_repro_from_dict_rejects_non_boolean_flags():
    data = {
        "verdict": "PASS",
        "source": "executed",
        "skill": "example",
        "skill_status": "PASS",
        "checker_version": "1",
        "acceptance_sha256": "a" * 64,
        "inputs_sha256": "b" * 64,
        "postconditions": [{"id": "p", "ok": "false", "detail": ""}],
        "raw_output": "",
        "executed": "false",
        "fresh_workdir": None,
        "reasons": [],
        "failure_class": None,
    }

    with pytest.raises((TypeError, ValueError)):
        RawVerdict.from_dict(data)
