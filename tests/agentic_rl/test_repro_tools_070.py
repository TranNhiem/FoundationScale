import base64
import builtins
import io
import sys

import pytest

from foundationscale.agentic_rl import tools


def test_repro_edit_write_failure_preserves_original(tmp_path, monkeypatch):
    target = tmp_path / "live.txt"
    original = "before\nreplace me\nafter\n"
    target.write_text(original, encoding="utf-8")
    real_open, real_io_open = builtins.open, io.open

    class DiskFullWriter:
        def __init__(self, raw):
            self.raw = raw

        def write(self, data):
            raise OSError("simulated disk full")

        def __getattr__(self, name):
            return getattr(self.raw, name)

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            self.raw.close()

    def failing_writes(opener):
        def open_file(file, mode="r", *args, **kwargs):
            raw = opener(file, mode, *args, **kwargs)
            return DiskFullWriter(raw) if "w" in mode else raw

        return open_file

    # Cover direct open(), Path/tempfile writes, and os.fdopen()-based atomic fixes.
    monkeypatch.setattr(builtins, "open", failing_writes(real_open))
    monkeypatch.setattr(io, "open", failing_writes(real_io_open))

    def encode(value):
        return base64.b64encode(value.encode("utf-8")).decode("ascii")

    argv = ["str_replace", *(encode(v) for v in (str(target), "replace me", "replacement"))]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises((OSError, SystemExit)):
        exec(compile(tools._STR_REPLACE_SCRIPT, "<str_replace>", "exec"), {})

    assert target.read_text(encoding="utf-8") == original
