"""Operator subcommands: fskills release {build,verify,archive,guard,rollback} and recovery plan."""

import argparse
import json
from collections.abc import Callable
from dataclasses import asdict
from functools import wraps
from pathlib import Path

from foundationskills.core.release_manifest import (
    archive_release,
    build_release,
    doctrine_guard,
    load_release,
    rollback,
    verify_release,
    write_release,
)
from foundationskills.runtime.local_receipts import FileReceiptAdapter, ProcessScanAdapter
from foundationskills.runtime.recovery import plan_all
from foundationskills.runtime.run_store import RunStore
from foundationskills.runtime.slurm_receipts import SlurmReceiptAdapter

Handler = Callable[[argparse.Namespace], int]


def _emit(payload: dict, code: int) -> int:
    print(json.dumps(payload, sort_keys=True))
    return code


def _guarded(func: Handler) -> Handler:
    @wraps(func)
    def wrapped(args: argparse.Namespace) -> int:
        try:
            return func(args)
        except (ValueError, OSError, RuntimeError) as exc:  # RunStoreError is a RuntimeError
            return _emit({"verdict": "REFUSED", "reason": str(exc)}, 96)

    return wrapped


def _load(args: argparse.Namespace) -> dict:
    return load_release(args.skill_dir / "release.yaml")


@_guarded
def _release_build(args: argparse.Namespace) -> int:
    manifest = build_release(
        args.skill_dir,
        skill=args.skill,
        version=args.version,
        owner=args.owner,
        previous_sha256=args.previous,
    )
    path = write_release(args.skill_dir, manifest)
    payload = {
        "verdict": "PASS",
        "release_sha256": manifest["release_sha256"],
        "path": str(path),
    }
    return _emit(payload, 0)


@_guarded
def _release_verify(args: argparse.Namespace) -> int:
    problems = verify_release(args.skill_dir, _load(args))
    if problems:
        return _emit({"verdict": "RED", "problems": problems}, 5)
    return _emit({"verdict": "PASS"}, 0)


@_guarded
def _release_archive(args: argparse.Namespace) -> int:
    archive = archive_release(args.skill_dir, args.archive_root, _load(args))
    return _emit({"verdict": "PASS", "archive": str(archive)}, 0)


@_guarded
def _release_guard(args: argparse.Namespace) -> int:
    result = doctrine_guard(args.skill_dir, _load(args), args.archive_root)
    return _emit(result, result["exit_code"])


@_guarded
def _release_rollback(args: argparse.Namespace) -> int:
    result = rollback(args.skill_dir, args.archive_root, _load(args))
    return _emit(result | {"verdict": "PASS"}, 0)


@_guarded
def _recovery_plan(args: argparse.Namespace) -> int:
    if args.adapter == "slurm":
        adapter = SlurmReceiptAdapter()
    elif args.adapter == "file":
        if args.receipts_root is None:
            raise ValueError("--receipts-root is required for the file adapter")
        adapter = FileReceiptAdapter(args.receipts_root)
    else:
        adapter = ProcessScanAdapter()
    plans = plan_all(RunStore(args.store), adapter)
    verdicts = {plan.verdict for plan in plans}
    verdict = "PASS"
    for candidate in ("REFUSED", "RED", "UNMEASURED"):
        if candidate in verdicts:
            verdict = candidate
            break
    codes = {"PASS": 0, "RED": 5, "UNMEASURED": 95, "REFUSED": 96}
    payload = {"plans": [asdict(plan) for plan in plans], "verdict": verdict}
    return _emit(payload, codes[verdict])


def add_parsers(sub) -> None:
    release = sub.add_parser("release")
    release_sub = release.add_subparsers(dest="release_command", required=True)

    build = release_sub.add_parser("build")
    build.add_argument("--skill-dir", type=Path, required=True)
    build.add_argument("--skill", required=True)
    build.add_argument("--version", required=True)
    build.add_argument("--owner", required=True)
    build.add_argument("--previous")
    build.set_defaults(func=_release_build)

    verify = release_sub.add_parser("verify")
    verify.add_argument("--skill-dir", type=Path, required=True)
    verify.set_defaults(func=_release_verify)

    archive = release_sub.add_parser("archive")
    archive.add_argument("--skill-dir", type=Path, required=True)
    archive.add_argument("--archive-root", type=Path, required=True)
    archive.set_defaults(func=_release_archive)

    guard = release_sub.add_parser("guard")
    guard.add_argument("--skill-dir", type=Path, required=True)
    guard.add_argument("--archive-root", type=Path)
    guard.set_defaults(func=_release_guard)

    restore = release_sub.add_parser("rollback")
    restore.add_argument("--skill-dir", type=Path, required=True)
    restore.add_argument("--archive-root", type=Path, required=True)
    restore.set_defaults(func=_release_rollback)

    recovery = sub.add_parser("recovery")
    recovery_sub = recovery.add_subparsers(dest="recovery_command", required=True)
    plan = recovery_sub.add_parser("plan")
    plan.add_argument("--store", type=Path, required=True)
    plan.add_argument("--adapter", choices=("slurm", "file", "proc"), required=True)
    plan.add_argument("--receipts-root", type=Path)
    plan.set_defaults(func=_recovery_plan)
