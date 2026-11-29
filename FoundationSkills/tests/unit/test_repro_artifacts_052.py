import json

import pytest
from foundationskills.core import artifacts


def test_repro_non_object_payload(tmp_path, monkeypatch):
    monkeypatch.setattr(artifacts.Provenance, "from_dict", classmethod(lambda cls, data: object()))
    monkeypatch.setattr(artifacts.Artifact, "validate", lambda self: [])
    path = tmp_path / "claim_set.duplicate.json"
    path.write_text(
        json.dumps(
            {
                "type": "claim_set",
                "id": "duplicate",
                "payload": [["verdict", "RED"], ["verdict", "PASS"]],
                "provenance": {},
                "schema_version": 1,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(artifacts.SchemaError):
        artifacts.read_artifact(path)
