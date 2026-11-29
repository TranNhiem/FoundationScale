"""FSK-platform-05 inc. 1: Slurm as the RunStore receipt source (job name == idempotency key).

``lookup`` returns None only after BOTH the accounting database (sacct) and the live queue
(squeue) answered successfully with no job of that name: slurmdbd lags submission by seconds, so
sacct alone could report "never dispatched" for a job sbatch just accepted, and launch_once would
submit it twice. Any failed query raises ReceiptUnavailable instead of returning None. Known limit:
sacct is asked for the last 30 days, so a journal left in INTENT longer needs an operator.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Callable
from pathlib import Path

from foundationskills.runtime.run_store import (
    ReceiptUnavailable,
    RunStoreCorrupt,
    RunStoreError,
)

Runner = Callable[[list[str]], tuple[int, str, str]]

TERMINAL = {
    "COMPLETED",
    "FAILED",
    "CANCELLED",
    "TIMEOUT",
    "OUT_OF_MEMORY",
    "NODE_FAIL",
    "PREEMPTED",
    "BOOT_FAIL",
    "DEADLINE",
}

_KEY_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
_SBATCH_RE = re.compile(r"(\d+)(?:;\S+)?")
_FORBIDDEN_SBATCH_ARGS = ("--job-name", "-J", "--parsable", "--wrap")


def _default_runner(argv: list[str]) -> tuple[int, str, str]:
    try:
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except subprocess.TimeoutExpired as exc:
        return 124, "", str(exc)
    except OSError as exc:
        return 127, "", str(exc)
    return result.returncode, result.stdout, result.stderr


def _validate_key(key: str) -> None:
    if not isinstance(key, str) or _KEY_RE.fullmatch(key) is None:
        raise ValueError(f"invalid Slurm idempotency key: {key!r}")


class SlurmReceiptAdapter:
    """Use Slurm job names and accounting records as launch receipts."""

    def __init__(
        self,
        runner: Runner = _default_runner,
        sbatch: str = "sbatch",
        sacct: str = "sacct",
        user: str | None = None,
        squeue: str = "squeue",
    ) -> None:
        self._runner = runner
        self._sbatch = sbatch
        self._sacct = sacct
        self._squeue = squeue
        self._user = user

    def dispatch(self, key: str, spec: dict) -> str:
        """Submit an sbatch script once and return its numeric job ID."""
        _validate_key(key)
        script = spec.get("script")
        if not isinstance(script, str) or not Path(script).is_absolute():
            raise ValueError("spec['script'] must be an absolute path string")

        sbatch_args = spec.get("sbatch_args", [])
        if not isinstance(sbatch_args, list):
            raise ValueError("spec['sbatch_args'] must be a list of strings")
        for arg in sbatch_args:
            if (
                not isinstance(arg, str)
                or not arg.startswith("--")
                or any(forbidden in arg for forbidden in _FORBIDDEN_SBATCH_ARGS)
            ):
                raise ValueError(f"unsafe sbatch argument: {arg!r}")

        argv = [
            self._sbatch,
            "--parsable",
            f"--job-name={key}",
            *sbatch_args,
            script,
        ]
        returncode, stdout, stderr = self._runner(argv)
        match = _SBATCH_RE.fullmatch(stdout.rstrip("\r\n"))
        if returncode != 0 or match is None:
            excerpt = stderr.strip()[:300]
            raise RunStoreError(f"sbatch failed for {key}: {excerpt}")
        return match.group(1)

    def lookup(self, key: str) -> dict | None:
        """Return the unique receipt for key, or None after a successful empty query."""
        _validate_key(key)
        argv = [
            self._sacct,
            "--noheader",
            "--parsable2",
            "--allocations",
            f"--name={key}",
            "--format=JobID,JobName,State,ExitCode,Submit",
            "--starttime=now-30days",
        ]
        if self._user is not None:
            argv.append(f"--user={self._user}")

        returncode, stdout, stderr = self._runner(argv)
        if returncode != 0:
            excerpt = stderr.strip()[:300]
            raise ReceiptUnavailable(f"sacct failed for {key}: {excerpt}")

        matches: list[tuple[str, str, str, str, str]] = []
        for line in stdout.splitlines():
            if not line.strip():
                continue
            fields = line.split("|")
            if len(fields) != 5:
                raise ReceiptUnavailable(f"unparseable sacct receipt for {key}")
            row = (fields[0], fields[1], fields[2], fields[3], fields[4])
            if row[1] == key:
                if not row[0]:
                    raise ReceiptUnavailable(f"empty Slurm job ID for {key}")
                matches.append(row)

        if not matches:
            return self._queued(key)
        job_ids = {row[0] for row in matches}
        if len(job_ids) != 1:
            raise RunStoreCorrupt(f"multiple Slurm jobs found for {key}: {sorted(job_ids)}")

        job_id, _, state, exit_code, submit = matches[-1]
        state_parts = state.split()
        return {
            "key": key,
            "receipt_ref": job_id,
            "state": state,
            "exit_code": exit_code,
            "submit": submit,
            "terminal": bool(state_parts) and state_parts[0] in TERMINAL,
        }

    def _queued(self, key: str) -> dict | None:
        """Live-queue check for a job accounting has not recorded yet (no slurmdbd lag)."""
        argv = [self._squeue, "--noheader", "--format=%i|%j|%T", f"--name={key}"]
        if self._user is not None:
            argv.append(f"--user={self._user}")
        returncode, stdout, stderr = self._runner(argv)
        if returncode != 0:
            raise ReceiptUnavailable(f"squeue failed for {key}: {stderr.strip()[:300]}")
        ids = {
            fields[0]
            for fields in (line.split("|") for line in stdout.splitlines() if line.strip())
            if len(fields) == 3 and fields[1] == key and fields[0]
        }
        if not ids:
            return None
        if len(ids) != 1:
            raise RunStoreCorrupt(f"multiple queued Slurm jobs for {key}: {sorted(ids)}")
        job_id = ids.pop()
        return {
            "key": key,
            "receipt_ref": job_id,
            "state": "QUEUED",
            "exit_code": "",
            "submit": "",
            "terminal": False,
        }
