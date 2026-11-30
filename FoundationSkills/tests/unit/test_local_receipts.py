from __future__ import annotations

import contextlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import pytest
from foundationskills.runtime.local_receipts import FileReceiptAdapter, ProcessScanAdapter
from foundationskills.runtime.run_store import (
    ReceiptUnavailable,
    RunStore,
    RunStoreCorrupt,
    RunStoreError,
    launch_once,
)


def _wait_for_exit(adapter: FileReceiptAdapter, key: str, pid: int) -> dict:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        with contextlib.suppress(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
        record = adapter.lookup(key)
        if record is not None and record["alive"] is False:
            return record
        time.sleep(0.05)
    pytest.fail(f"process {pid} did not exit within five seconds")


def _cmdline(root: Path, pid: int, *argv: str) -> None:
    directory = root / str(pid)
    directory.mkdir(parents=True)
    (directory / "cmdline").write_bytes("\0".join(argv).encode() + b"\0")


def test_file_dispatch_lookup_and_duplicate(tmp_path: Path) -> None:
    adapter = FileReceiptAdapter(tmp_path)
    key = "launch-1"
    spec = {"argv": [sys.executable, "-c", "import time; time.sleep(0.2)"]}

    receipt_ref = adapter.dispatch(key, spec)
    payload = json.loads((tmp_path / f"{key}.receipt.json").read_text())
    pid = payload["pid"]
    assert isinstance(pid, int)
    assert payload["receipt_ref"] == receipt_ref
    assert receipt_ref == f"{socket.gethostname()}:{pid}"

    record = adapter.lookup(key)
    assert record is not None
    assert (record["alive"], record["terminal"]) == (True, False)
    with pytest.raises(RunStoreError):
        adapter.dispatch(key, spec)

    final = _wait_for_exit(adapter, key, pid)
    assert (final["alive"], final["terminal"]) == (False, True)


def test_file_malformed_receipt_is_unavailable(tmp_path: Path) -> None:
    adapter = FileReceiptAdapter(tmp_path)
    (tmp_path / "bad.receipt.json").write_text("{", encoding="utf-8")
    with pytest.raises(ReceiptUnavailable):
        adapter.lookup("bad")


def test_file_remote_receipt_has_unknown_liveness(tmp_path: Path) -> None:
    key = "remote"
    host = socket.gethostname() + ".elsewhere"
    payload = {
        "key": key,
        "receipt_ref": f"{host}:123",
        "pid": 123,
        "host": host,
        "started_at": "2024-01-01T00:00:00+00:00",
        "state": "running",
    }
    path = tmp_path / f"{key}.receipt.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    record = FileReceiptAdapter(tmp_path).lookup(key)
    assert record is not None
    assert record == {**payload, "alive": None, "terminal": None}


def test_launch_once_dispatches_only_once(tmp_path: Path) -> None:
    root = tmp_path / "receipts"
    root.mkdir()
    marker = tmp_path / "starts"
    code = (
        "import os,time;"
        f"fd=os.open({str(marker)!r},os.O_CREAT|os.O_APPEND|os.O_WRONLY);"
        "os.write(fd,b'x');time.sleep(0.5)"
    )
    spec = {"argv": [sys.executable, "-c", code]}
    adapter = FileReceiptAdapter(root)
    key = "once"
    store = RunStore(tmp_path / "store")

    launch_once(store, adapter, key, spec)
    launch_once(store, adapter, key, spec)

    payload = json.loads((root / f"{key}.receipt.json").read_text())
    _wait_for_exit(adapter, key, payload["pid"])
    assert marker.read_bytes() == b"x"


def test_process_scan_exact_corrupt_and_unreadable(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()
    _cmdline(proc, 101, "worker", "--run-key=abc")
    _cmdline(proc, 102, "worker", "--run-key=abcd")
    unreadable = proc / "103"
    unreadable.mkdir()
    (unreadable / "cmdline").mkdir()
    adapter = ProcessScanAdapter(proc_root=proc)

    record = adapter.lookup("abc")
    expected = {
        "key": "abc",
        "receipt_ref": f"{socket.gethostname()}:101",
        "pid": 101,
        "alive": True,
        "terminal": False,
    }
    assert record == expected
    assert adapter.lookup("ab") is None

    _cmdline(proc, 104, "worker", "--run-key=abc")
    with pytest.raises(RunStoreCorrupt):
        adapter.lookup("abc")


def test_process_scan_missing_proc_and_read_only_dispatch(tmp_path: Path) -> None:
    adapter = ProcessScanAdapter(proc_root=tmp_path / "missing")
    with pytest.raises(ReceiptUnavailable):
        adapter.lookup("abc")
    with pytest.raises(RunStoreError, match="read-only"):
        adapter.dispatch("abc", {})


def test_claim_without_receipt_is_unavailable_not_never_dispatched(tmp_path) -> None:
    # A crash between Popen and the receipt write leaves only the claim:
    # lookup must not report "never dispatched".
    import pytest as _pytest
    from foundationskills.runtime.run_store import ReceiptUnavailable as _RU

    adapter = FileReceiptAdapter(tmp_path)
    (tmp_path / "k1.claim").write_text("")
    with _pytest.raises(_RU):
        adapter.lookup("k1")
