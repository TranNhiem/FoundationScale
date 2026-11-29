import pytest
from foundationskills.core import schema


def test_repro_windows_schema_traversal(monkeypatch):
    def unexpected_files(package):
        raise AssertionError("filesystem consulted for an unsafe schema name")

    monkeypatch.setattr(schema.resources, "files", unexpected_files)
    for name in (r"..\outside", r"C:\outside", r"\\server\share\outside"):
        with pytest.raises(ValueError, match="relative name inside schemas"):
            schema.load_schema(name)
