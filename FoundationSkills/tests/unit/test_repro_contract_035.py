import json

import pytest
from foundationskills.verification.contract import load_acceptance


def test_repro_postcondition_schema_validation(tmp_path):
    malformed = {
        "misspelled_required_keys": {
            "kind": "pass_requires_payload_keys",
            "required_keys": ["model"],
        },
        "string_status_allowlist": {
            "kind": "status_in",
            "allowed": "UNMEASURED",
        },
    }
    for name, postcondition in malformed.items():
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "skill": "demo",
                    "version": "1",
                    "postconditions": [postcondition],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_acceptance(path)
