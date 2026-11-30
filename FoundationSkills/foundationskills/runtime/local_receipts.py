"""FSK-platform-05 inc. 3: read-only receipt adapters for launches outside Slurm.

FileReceiptAdapter claims a key with an O_EXCL ``<key>.claim`` file BEFORE starting the process.
A crash between Popen and the receipt write leaves a claim without a receipt, which lookup reports
as ReceiptUnavailable (dispatch cannot be disproved) instead of None, and two concurrent dispatches
of one key cannot both start. Known limit: liveness is os.kill(pid, 0), so a recycled pid on the
same host reads as alive. ProcessScanAdapter finds processes by an exact --run-key=<key> argv item.
"""

from __future__ import annotations

import json
import os
import re
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .run_store import (
    ReceiptUnavailable,
    RunStoreCorrupt,
    RunStoreError,
)

_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
        raise ValueError(f"invalid run key: {key!r}")


class FileReceiptAdapter:
    def __init__(self, root: Path):
        self.root = root

    def dispatch(self, key: str, spec: dict[str, object]) -> str:
        _validate_key(key)
        argv = spec.get("argv")
        if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
            raise ValueError("spec['argv'] must be a non-empty list of strings")
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / f"{key}.receipt.json"
        try:
            os.close(
                os.open(self.root / f"{key}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            )
        except FileExistsError as exc:
            raise RunStoreError(f"{key} was already dispatched (claim exists)") from exc
        except OSError as exc:
            raise ReceiptUnavailable(f"cannot claim {key}") from exc

        host = socket.gethostname()
        with (self.root / f"{key}.log").open("ab") as log:
            process = subprocess.Popen(
                argv, cwd=spec.get("cwd"), stdout=log, stderr=log, start_new_session=True
            )
        receipt_ref = f"{host}:{process.pid}"
        receipt = {
            "key": key,
            "receipt_ref": receipt_ref,
            "pid": process.pid,
            "host": host,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "state": "started",
        }
        tmp = path.with_name(f".{path.name}.{process.pid}.tmp")
        tmp.write_text(json.dumps(receipt), encoding="utf-8")
        tmp.replace(path)
        return receipt_ref

    def lookup(self, key: str) -> dict[str, object] | None:
        _validate_key(key)
        path = self.root / f"{key}.receipt.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            if (self.root / f"{key}.claim").exists():
                raise ReceiptUnavailable(
                    f"{key} is claimed but has no receipt: dispatch cannot be disproved"
                ) from None
            return None
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            raise ReceiptUnavailable(f"cannot read receipt for {key}") from exc
        if not isinstance(data, dict) or data.get("key") != key:
            raise ReceiptUnavailable(f"malformed or mismatched receipt for {key}")

        host = data.get("host")
        pid = data.get("pid")
        if not isinstance(host, str) or not isinstance(data.get("receipt_ref"), str):
            raise ReceiptUnavailable(f"malformed receipt for {key}")
        if pid is not None and (not isinstance(pid, int) or isinstance(pid, bool)):
            raise ReceiptUnavailable(f"malformed pid in receipt for {key}")

        if host != socket.gethostname():
            alive = None
        else:
            if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
                raise ReceiptUnavailable(f"local receipt for {key} has no usable pid")
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
            except PermissionError:
                alive = True
            except OSError as exc:
                raise ReceiptUnavailable(f"cannot inspect process for {key}") from exc
            else:
                alive = True

        record = dict(data)
        record["alive"] = alive
        record["terminal"] = None if alive is None else not alive
        return record


class ProcessScanAdapter:
    def __init__(self, proc_root: Path = Path("/proc")):
        self.proc_root = proc_root

    def dispatch(self, key: str, spec: dict[str, object]) -> str:  # noqa: ARG002 - protocol signature
        _validate_key(key)
        raise RunStoreError("ProcessScanAdapter is read-only")

    def lookup(self, key: str) -> dict[str, object] | None:
        _validate_key(key)
        try:
            entries = list(self.proc_root.iterdir())
        except OSError as exc:
            raise ReceiptUnavailable(f"cannot list {self.proc_root}") from exc

        target = f"--run-key={key}".encode()
        matches: list[int] = []
        for entry in entries:
            if not entry.name.isdigit():
                continue
            try:
                argv = (entry / "cmdline").read_bytes().split(b"\0")
            except OSError:
                continue
            if target in argv:
                matches.append(int(entry.name))

        if len(matches) > 1:
            raise RunStoreCorrupt(f"multiple processes found for {key}")
        if not matches:
            return None
        pid = matches[0]
        return {
            "key": key,
            "receipt_ref": f"{socket.gethostname()}:{pid}",
            "pid": pid,
            "alive": True,
            "terminal": False,
        }
