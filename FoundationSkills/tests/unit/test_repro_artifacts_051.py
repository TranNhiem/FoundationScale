import pytest
from foundationskills.core import artifacts


def test_repro_duplicate_payload_keys(tmp_path, monkeypatch):
    source = tmp_path / "eval_report.duplicate.json"
    source.write_text(
        '{"type":"eval_report","id":"duplicate",'
        '"payload":{"verdict":"RED","verdict":"PASS"},"provenance":{}}',
        encoding="utf-8",
    )
    # Isolate JSON decoding from unrelated provenance and schema requirements.
    monkeypatch.setattr(artifacts.Provenance, "from_dict", classmethod(lambda cls, data: None))
    monkeypatch.setattr(artifacts.Artifact, "validate", lambda self: [])

    with pytest.raises(artifacts.SchemaError):
        artifacts.read_artifact(source, expect_type="eval_report")
