
"""``fskills`` -- the FoundationSkills command line.

Exit codes are only the contract codes:

* 0 PASS, 5 RED (unexpected crash -> ``[fskills:cli:red]`` + traceback),
* 95 UNMEASURED (a skill result's own verdict passes through),
* 96 REFUSED (argparse errors -- a declaration that did not parse -- and any
  refusal, including a missing skill/recipe/catalog or a confirmation gate).

Skills come from ``foundationskills.skills.register_builtin_skills()``,
imported lazily so skill-free subcommands (probe/hash/launch) work even while
other parts of the package are being built in parallel.
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any

from foundationskills.core import SkillContext, get_skill
from foundationskills.core.orchestrator import ConfirmationRequired, plan_hash
from foundationskills.interfaces.fs.launch import LaunchRefused


class _Parser(argparse.ArgumentParser):
    """argparse whose usage errors exit 96 (REFUSED), never 2."""

    def error(self, message: str) -> None:
        self.print_usage(sys.stderr)
        print(f"[fskills:cli:refuse] declaration rejected: {message}", file=sys.stderr)
        raise SystemExit(96)


def _load_payload(path: str) -> dict[str, Any]:
    """Read a JSON file; unwrap an artifact envelope to its payload if present."""
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a JSON object")
    if "payload" in data and "type" in data and isinstance(data["payload"], dict):
        return dict(data["payload"])
    return data


def _ensure_skills() -> None:
    from foundationskills.skills import register_builtin_skills

    register_builtin_skills()


def _execute(skill_name: str, request: dict[str, Any], workdir: str) -> int:
    from foundationskills.interfaces.fs.capabilities import probe

    _ensure_skills()
    skill = get_skill(skill_name)
    ctx_workdir = Path(workdir)
    ctx_workdir.mkdir(parents=True, exist_ok=True)
    if _ENVELOPE_OUT is None:
        result = skill.execute(request, SkillContext(workdir=ctx_workdir, capabilities=probe()))
    else:
        result = _execute_with_envelope(skill_name, skill, request, ctx_workdir, _ENVELOPE_OUT)
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return int(result.exit_code)


# Set by main() from the global ``--envelope PATH`` flag; read by every _execute-based subcommand.
_ENVELOPE_OUT: Path | None = None
# Set by main() from ``--usage-arm``: the release arm a usage record is attributed to.
_USAGE_ARM = "default"


def _execute_with_envelope(
    skill_name: str, skill: Any, request: dict[str, Any], workdir: Path, out: Path
) -> Any:
    """Run a skill and write the versioned envelope plus its causal event log (FSK-platform-07).

    The event log sits beside the envelope (``<out>.events.jsonl``) and the envelope names it in
    ``events_ref``, so a fresh process can rebuild started -> finished -> envelope_written from disk
    alone. The request is recorded by sha256 only, never inlined.
    """
    import hashlib
    import os
    import uuid

    from foundationskills.core.envelope import RunEventLog, build_envelope, validate_envelope
    from foundationskills.interfaces.fs.capabilities import probe

    run_id = uuid.uuid4().hex
    out.parent.mkdir(parents=True, exist_ok=True)
    events_path = out.with_name(out.name + ".events.jsonl")
    log = RunEventLog(events_path)
    request_sha = hashlib.sha256(
        json.dumps(request, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    started = log.append(
        "started", {"run_id": run_id, "skill": skill_name, "request_sha256": request_sha}
    )
    import time

    t0 = time.monotonic()
    result = skill.execute(request, SkillContext(workdir=workdir, capabilities=probe()))
    wall = time.monotonic() - t0
    envelope = build_envelope(result, skill=skill_name, run_id=run_id, events_ref=str(events_path))
    problems = validate_envelope(envelope)
    if problems:
        raise ValueError(f"envelope failed validation: {problems}")
    finished = log.append(
        "finished",
        {
            "run_id": run_id,
            "status": envelope["status"],
            "failure_class": envelope["failure_class"],
        },
        parent=started,
    )
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(envelope, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(out)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    written = log.append(
        "envelope_written", {"run_id": run_id, "path": str(out), "sha256": digest}, parent=finished
    )
    _record_usage(out, run_id, skill_name, wall, result, log, written)
    return result


def _record_usage(
    out: Path, run_id: str, skill_name: str, wall: float, result: Any, log: Any, parent: int
) -> None:
    """FSK-platform-09 inc. 2: one UsageRecord per envelope run, in ``<out>.usage.jsonl``.

    Wall time is always measured here; GPUs and tokens are taken from the skill's payload only
    when it reports them (``usage.gpus`` / ``usage.tokens_in`` / ``usage.tokens_out``), and are
    otherwise None so the joined economics stay UNMEASURED instead of a fabricated zero.
    """
    from foundationskills.runtime.usage_ledger import UsageLedger, UsageRecord

    reported = result.payload.get("usage") if isinstance(result.payload, dict) else None
    reported = reported if isinstance(reported, dict) else {}

    def _int(key: str) -> int | None:
        value = reported.get(key)
        ok = isinstance(value, int) and not isinstance(value, bool) and value >= 0
        return value if ok else None

    gpu_type = reported.get("gpu_type")
    record = UsageRecord(
        run_id=run_id,
        arm=_USAGE_ARM,
        stage=skill_name,
        kind="skill",
        executor="fskills-cli",
        gpus=_int("gpus"),
        wall_seconds=wall,
        gpu_type=gpu_type if isinstance(gpu_type, str) and gpu_type else None,
        tokens_in=_int("tokens_in"),
        tokens_out=_int("tokens_out"),
    )
    ledger_path = out.with_name(out.name + ".usage.jsonl")
    UsageLedger(ledger_path).append(record)
    log.append("usage_recorded", {"run_id": run_id, "path": str(ledger_path)}, parent=parent)


def _cmd_manifest(args: argparse.Namespace) -> int:
    from foundationskills.interfaces.fs import manifest

    rows = manifest.read()
    if args.json:
        print(json.dumps(rows, sort_keys=True))
    else:
        for row in rows:
            note = f"  ({row['reason']})" if row["reason"] else ""
            print(f"{row['status']:12} {row['key']}: measured {row['measured']!r}{note}")
        if not rows:
            print("unmeasured: FoundationScale declares no capability manifest")
    return manifest.exit_code(rows)


def _cmd_limits(args: argparse.Namespace) -> int:
    from foundationskills.interfaces.fs import limits

    try:
        caps = json.loads(Path(args.probe_json).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"refused: probe record unreadable: {exc}", file=sys.stderr)
        return 96
    source = args.probe_json
    if args.check:
        readme = Path(args.check)
        try:
            text = readme.read_text(encoding="utf-8")
            fresh = limits.replace_section(text, limits.render(caps, source))
        except (OSError, ValueError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 96
        if fresh != text:
            print(f"stale: {readme} limits differ from {source}; run --write", file=sys.stderr)
            return 5
        print(f"fresh: {readme} limits match {source}")
        return 0
    if args.write:
        try:
            changed = limits.write_readme(Path(args.write), caps, source)
        except (OSError, ValueError) as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 96
        print(f"{'updated' if changed else 'unchanged'}: {args.write}")
        return 0
    print(limits.render(caps, source))
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    # A completed probe returns 0 even when FS is unavailable: "available" is
    # measured data in the payload, not a verdict on the command.
    from foundationskills.interfaces.fs.capabilities import probe

    caps = probe(deep=bool(args.deep))
    data = caps.to_dict()
    if args.json:
        print(json.dumps(data, sort_keys=True))
    else:
        print(json.dumps(data, indent=2, sort_keys=True))
    return 0


def _cmd_skills(args: argparse.Namespace) -> int:
    _ensure_skills()
    from foundationskills.core import REGISTRY

    if args.skills_command == "list":
        print(json.dumps(REGISTRY.names(), indent=2))
        return 0
    try:
        skill = REGISTRY.get(args.name)
    except KeyError:
        print(f"[fskills:cli:refuse] missing: skill {args.name!r} is not registered", file=sys.stderr)
        return 96
    description = {
        "name": skill.name,
        "version": skill.version,
        "description": skill.description,
        "scope": skill.scope.to_dict(),
        "consumes": list(skill.consumes),
        "produces": list(skill.produces),
        "rules": [
            {"rule_id": r.rule_id, "description": r.description, "severity": r.severity.value, "phase": r.phase}
            for r in skill.rules
        ],
        "fs_interface": {
            "entries": list(skill.fs_interface.entries),
            "emits": list(skill.fs_interface.emits),
            "apis": list(skill.fs_interface.apis),
            "notes": skill.fs_interface.notes,
        },
    }
    print(json.dumps(description, indent=2, sort_keys=True))
    return 0


def _cmd_data(args: argparse.Namespace) -> int:
    with open(args.request, "r", encoding="utf-8") as handle:
        request = json.load(handle)
    if not isinstance(request, dict):
        raise ValueError(f"{args.request} is not a JSON object")
    return _execute("data_engine", request, args.workdir or "fskills-data")


def _cmd_plan(args: argparse.Namespace) -> int:
    request: dict[str, Any] = {"goal": _load_payload(args.goal)}
    if args.readiness:
        request["readiness"] = _load_payload(args.readiness)
    if args.hardware:
        request["hardware_id"] = args.hardware
    return _execute("training.planner", request, args.workdir or "fskills-plan")


def _cmd_vla(args: argparse.Namespace) -> int:
    """A4.10: plan a VLA eval of a SUPPORTED registry row (spec behind the hash) or judge its report."""
    if args.vla_cmd == "plan":
        request: dict[str, Any] = {"action": "plan", "model_id": args.model_id, "mode": args.mode}
        for key in ("checkpoint", "out", "serve_cmd"):
            if getattr(args, key):
                request[key] = getattr(args, key)
    else:
        request = {"action": "verify", "model_id": args.model_id, "report": args.report}
    return _execute("vla", request, args.workdir or "fskills-vla")


def _cmd_serve(args: argparse.Namespace) -> int:
    """A4.9: plan a GPU-confined vLLM deployment (emits a launch spec; never launches) or verify a running endpoint."""
    if args.serve_cmd == "plan":
        request: dict[str, Any] = {"action": "plan", "model": args.model, "gpu": args.gpu, "port": args.port,
                                   "served_name": args.served_name, "modality": args.modality,
                                   "max_model_len": args.max_model_len}
        if args.adapter:
            request["adapter"] = args.adapter
    else:
        request = {"action": "verify", "spec": args.spec}
    return _execute("deployment", request, args.workdir or "fskills-serve")


def _cmd_merge(args: argparse.Namespace) -> int:
    """A4.7: plan a LoRA merge (emits a launch spec; never launches) or verify a launched merge (structure + parity)."""
    if args.merge_cmd == "plan":
        request: dict[str, Any] = {"action": "plan", "base": args.base, "adapter": args.adapter, "out": args.out,
                                   "store_dtype": args.store_dtype, "device_map": args.device_map}
    else:
        request = {"action": "verify", "spec": args.spec, "parity": not args.no_parity, "device": args.device}
        if args.max_ratio is not None:
            request["max_ratio"] = args.max_ratio
    return _execute("merging", request, args.workdir or "fskills-merge")


def _cmd_self_improve(args: argparse.Namespace) -> int:
    """C9: governed SKILL.md self-improvement.

    propose writes drafts only; hash prints the admission hash for the operator; admit writes SKILL.md on PASS only.
    """
    import inspect

    from foundationskills.agent import admit as ad, diagnose, edit_search, prune_verify

    _ensure_skills()
    skill = get_skill(args.skill)
    skill_md = Path(inspect.getfile(type(skill))).with_name("SKILL.md")
    old = skill_md.read_text(encoding="utf-8")
    if args.si_cmd == "propose":
        from foundationskills.skills.data_engine.llm_backend import make_backend

        hyps = [h for path in args.report
                for h in diagnose.hypotheses(json.loads(Path(path).read_text(encoding="utf-8")))]
        if not hyps:
            print(json.dumps({"status": "UNMEASURED", "reason": "no repeated with_skill misses in the given reports"}))
            return 95
        cfg: dict[str, Any] = {"kind": "openai_compatible", "base_url": args.base_url, "model": args.model,
                               "api_key_env": args.api_key_env}
        backend = make_backend(cfg, "self_improve")
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        kept = []
        for i, cand in enumerate(edit_search.propose(backend, old, hyps, n=args.n)):
            problems = prune_verify.stage0(old, cand, skill, build_parser())
            target = out / f"{args.skill}.candidate{i}.md"
            if not problems:
                target.write_text(cand, encoding="utf-8")
                kept.append(str(target))
        print(json.dumps({"status": "PASS" if kept else "UNMEASURED", "hypotheses": len(hyps), "drafts": kept,
                          "next": "measure each draft, then `fskills self-improve hash` and `admit`"}, indent=2))
        return 0 if kept else 95
    if args.si_cmd == "evidence":
        from foundationskills.agent.self_improve_evidence import build_evidence

        load = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))  # noqa: E731
        sides = {side: {"routing_behaviour": load(getattr(args, f"{side}_behaviour")),
                        "oracle": load(getattr(args, f"{side}_oracle")), "routing": load(getattr(args, f"{side}_routing"))}
                 for side in ("inc", "cand")}
        ev = build_evidence(args.package, sides["inc"], sides["cand"], beacon=args.beacon)
        Path(args.out).write_text(json.dumps(ev, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(ev, indent=2))
        return 0 if ev["measured"] else 95
    new = Path(args.candidate).read_text(encoding="utf-8")
    evidence = json.loads(Path(args.evidence).read_text(encoding="utf-8"))
    if args.si_cmd == "hash":
        print(ad.admission_hash(ad.admission_payload(args.skill, old, new, evidence)))
        return 0
    result = ad.admit(args.skill, old, new, evidence, args.confirm)
    if result["verdict"] == "PASS":
        skill_md.write_text(new, encoding="utf-8")  # the only writer: after the conjunctive gate and a typed-back hash
        result["written"] = str(skill_md)
    print(json.dumps(result, indent=2))
    return {"PASS": 0, "RED": 5, "UNMEASURED": 95, "REFUSED": 96}[result["verdict"]]


def _cmd_lifecycle(args: argparse.Namespace) -> int:
    """C10.2: propose lifecycle changes from a ledger (never applied), or record an operator-approved change."""
    from foundationskills.core import ledger, lifecycle

    if args.lifecycle_cmd == "approve":
        try:
            entry = lifecycle.approve(args.state, args.skill, args.to, args.approver, {"note": args.note or ""})
        except ValueError as exc:
            print(f"[fskills:lifecycle:refuse] {exc}", file=sys.stderr)
            return 96
        print(json.dumps({args.skill: entry}, indent=2))
        return 0
    rows = ledger.read(args.ledger) if Path(args.ledger).is_file() else []
    if not rows:
        print(json.dumps({"status": "UNMEASURED", "reason": f"no ledger rows at {args.ledger}"}))
        return 95
    names = sorted({r.get("skill_name") for r in rows if r.get("kind") == "skill" and r.get("skill_name")})
    found = lifecycle.proposals(rows, lifecycle.load_state(args.state), names)
    print(json.dumps({"status": "PASS", "proposals": found, "note": "proposals only; approve each with "
                      "`fskills lifecycle approve`"}, indent=2))
    return 0


def _cmd_triage(args: argparse.Namespace) -> int:
    """C8: SkillTriage over behaviour reports (run) and operator approval of proposed regression cases (approve)."""
    from foundationskills.agent import skill_triage as st

    if args.triage_cmd == "approve":
        try:
            row = st.approve(args.proposals, args.id, args.approver)
        except (KeyError, ValueError) as exc:
            print(f"[fskills:triage:refuse] {exc}", file=sys.stderr)
            return 96
        print(json.dumps(row, indent=2))
        return 0
    findings, totals = [], {"pairs": 0}
    for path in args.report:
        report = json.loads(Path(path).read_text(encoding="utf-8"))
        result = st.triage(report)
        totals["pairs"] += result["pairs"]
        findings += result["findings"]
        if args.proposals:
            st.propose(result["findings"], args.proposals, report)
    counts: dict[str, int] = {}
    for finding in findings:
        counts[finding["direction"]] = counts.get(finding["direction"], 0) + 1
    print(json.dumps({"status": "PASS" if totals["pairs"] else "UNMEASURED", **totals, "counts": counts}, indent=2))
    return 0 if totals["pairs"] else 95


def _cmd_experience(args: argparse.Namespace) -> int:
    """C6: promoted lessons (>= 3 independent measured outcomes) from an experience bank. Advisory only."""
    from foundationskills.core import experience

    path = experience.bank_path(args.workdir)
    rows = experience.read(path) if path else []
    if not rows:
        print(json.dumps({"status": "UNMEASURED", "reason": f"no experience recorded at {path}"}))
        return 95
    found = experience.lessons(rows, skill=args.skill)
    print(json.dumps({"status": "PASS", "rows": len(rows), "lessons": found, "note": "advisory only"}, indent=2))
    return 0


def _cmd_ledger(args: argparse.Namespace) -> int:
    """C4: summarize a run's ledger.jsonl per skill (read-only). 95 when there is no ledger to read."""
    from foundationskills.core import ledger

    path = Path(args.workdir) / ledger.FILENAME
    if not path.is_file():
        print(json.dumps({"status": "UNMEASURED", "reason": f"no ledger at {path}"}))
        return 95
    rows = [r for r in ledger.read(path) if not args.skill or r.get("skill_name") == args.skill]
    print(json.dumps({"status": "PASS", "rows": len(rows), "skills": ledger.summarize(rows)}, indent=2, sort_keys=True))
    return 0


def _cmd_change_contract(args: argparse.Namespace) -> int:
    """C2: a diff touching protected code must carry a Change-Contract block; exit 5 (RED) when it does not."""
    from foundationskills.core.change_contract import check, needs_contract

    message = Path(args.message_file).read_text(encoding="utf-8")
    paths = [line.strip() for line in Path(args.paths_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    problems = check(message, paths)
    print(json.dumps({"status": "RED" if problems else "PASS", "needs_contract": needs_contract(paths),
                      "problems": problems}, indent=2))
    return 5 if problems else 0


def _cmd_skillmd(args: argparse.Namespace) -> int:
    """C1: generated SKILL.md usage blocks. check exits 5 (RED) on any missing/stale block; build rewrites one skill."""
    import inspect

    from foundationskills.agent import skillmd
    from foundationskills.core.registry import REGISTRY

    _ensure_skills()
    parser = build_parser()
    names = [args.skill] if args.skill else sorted(REGISTRY.names())
    problems: dict[str, list[str]] = {}
    for name in names:
        skill = get_skill(name)
        path = Path(inspect.getfile(type(skill))).with_name("SKILL.md")
        if not path.is_file() or skillmd.cli_path(skill) is None:
            continue  # no SKILL.md, or no CLI surface to document
        text = path.read_text(encoding="utf-8")
        if args.skillmd_cmd == "build":
            block = skillmd.render_block(skillmd.usage_model(skill, parser))
            path.write_text(skillmd.replace_block(text, block), encoding="utf-8")
            print(f"{name}: wrote generated usage block ({skillmd.block_sha256(block)[:12]})")
        elif found := skillmd.check(skill, parser, text):
            problems[name] = found
    if args.skillmd_cmd == "check":
        print(json.dumps({"status": "RED" if problems else "PASS", "problems": problems}, indent=2, sort_keys=True))
        return 5 if problems else 0
    return 0


def _cmd_compress(args: argparse.Namespace) -> int:
    """A4.8: preflight check, plan an RTN weight-only measurement (emits a launch spec; never launches), or verify it."""
    if args.compress_cmd == "check":
        request: dict[str, Any] = {"action": "check", "model": args.model, "artifact_root": args.artifact_root,
                                   "bits": args.bits}
    elif args.compress_cmd == "plan":
        request = {"action": "plan", "model": args.model, "text_file": args.text_file, "bits": args.bits,
                   "group_size": args.group_size, "budget_ppl_ratio": args.budget_ppl_ratio, "results": args.results,
                   "artifact_root": args.artifact_root, "format": args.format, "ctx": args.ctx}
    else:
        request = {"action": "verify", "spec": args.spec}
    if getattr(args, "python", None):
        request["python"] = args.python
    return _execute("compression", request, args.workdir or "fskills-compress")


def _cmd_experiments_index(args: argparse.Namespace) -> int:
    """A4.6: auto_research's read-only experiment index over run outputs, journals and campaign ledgers."""
    request = {"action": "index", "scan_roots": list(args.root)}
    return _execute("auto_research", request, args.workdir or "fskills-experiments")


def _cmd_emit(args: argparse.Namespace) -> int:
    request: dict[str, Any] = {
        "plan": _load_payload(args.plan),
        "dataset": _load_payload(args.dataset),
        "model": args.model,
        "output_root": args.output_root,
        "nodes": int(args.nodes),
        "gpus_per_node": int(args.gpus_per_node),
        "hardware_id": args.hardware or "local",
        "run_prefix": "fskills",
    }
    return _execute("training.emit", request, args.workdir or "fskills-emit")


def _cmd_launch(args: argparse.Namespace) -> int:
    from foundationskills.interfaces.fs.launch import launch

    spec = _load_payload(args.spec)
    try:
        result = launch(spec, confirm=args.confirm, submit=not args.no_submit,
                        measurement_only=bool(getattr(args, "measurement_only", False)))
    except ConfirmationRequired as exc:
        print(f"[fskills:cli:refuse] {exc}", file=sys.stderr)
        return 96
    except LaunchRefused as exc:
        print(f"[fskills:cli:refuse] {exc}", file=sys.stderr)
        return 96
    print(json.dumps(result, indent=2, sort_keys=True))
    rc = result.get("returncode")
    if rc is None:  # submitted to the scheduler: the verdict arrives with the job
        return 0
    return int(rc) if int(rc) in (0, 5, 95, 96) else 5


def _cmd_eval(args: argparse.Namespace) -> int:
    request = _eval_request(args)
    if getattr(args, "dry_run", False):
        return _eval_dry_run(request)
    workdir = args.workdir or str(Path(args.out).parent)
    return _execute("evaluation", request, workdir)


def _eval_request(args: argparse.Namespace) -> dict[str, Any]:
    request: dict[str, Any] = {"benchmarks": [b for b in args.benchmarks.split(",") if b], "out": args.out}
    if getattr(args, "suite", None) == "skill-behaviour":  # A4.5: behaviour-eval reports as a benchmark
        request = {"suite": "skill-behaviour", "reports": list(args.report or ()), "out": args.out}
        if args.max_unmeasured_fraction is not None:
            request["max_unmeasured_fraction"] = args.max_unmeasured_fraction
        return request
    if getattr(args, "suite", None) == "harbor":  # A4.5: Harbor job directories plus their nop negative controls
        request = {"suite": "harbor", "job_dirs": list(args.job_dir or ()), "control_dirs": list(args.control_dir or ()),
                   "out": args.out}
        if args.tasks_file:
            request["tasks_file"] = args.tasks_file
        if args.max_unmeasured_fraction is not None:
            request["max_unmeasured_fraction"] = args.max_unmeasured_fraction
        return request
    if getattr(args, "suite", None):  # A4.3: a scoring suite takes only its own inputs
        return {"suite": args.suite, "manifest": args.manifest, "base_predictions": args.base_predictions,
                "tuned_predictions": args.tuned_predictions, "out": args.out}
    for key in ("policy", "eval_cache"):  # policy and eval_cache serve the lm-eval mode; the skill names a missing one
        if getattr(args, key, None) is not None:
            request[key] = getattr(args, key)
    for key in ("checkpoint", "base", "run_manifest", "baseline_cache", "num_fewshot", "seed", "gen_kwargs",
                "limit", "dtype", "batch_size", "device", "include_path"):
        if getattr(args, key) is not None:
            request[key] = getattr(args, key)
    if args.parallelize:
        request["parallelize"] = True
    if getattr(args, "heldout", None):
        request["heldout"] = json.loads(Path(args.heldout).read_text(encoding="utf-8"))
    return request


def _eval_dry_run(request: dict[str, Any]) -> int:
    """Input checks only (the launch prologue): 0 when the run could start, 96 with the refusal otherwise."""
    from foundationskills.core.schema import SchemaError, assert_valid
    from foundationskills.skills.evaluation.skill import EvalSkill

    skill = EvalSkill()
    try:
        assert_valid(request, skill.input_schema, "evaluation request")
    except SchemaError as exc:
        print(f"[fskills:eval:refuse] invalid request: {str(exc).split('; ', 1)[0]}", file=sys.stderr)
        return 96
    blockers = [f for f in skill.check_inputs(request, SkillContext(workdir=Path(request["out"]).parent))
                if f.severity.name == "BLOCK"]
    for f in blockers:
        print(f"[fskills:eval:refuse] {f.rule_id}: {f.message}", file=sys.stderr)
    if not blockers:
        print("[fskills:eval:dry-run] inputs PASS")
    return 96 if blockers else 0


def _cmd_eval_emit(args: argparse.Namespace) -> int:
    from foundationskills.interfaces.fs.emit_eval import emit_eval

    spec = emit_eval(_eval_request(args), nodes=args.nodes, gpus_per_node=args.gpus_per_node,
                     hardware_id=args.hardware, python=args.python or sys.executable, run_name=args.run_name)
    target = Path(args.spec_out)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(spec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"spec": str(target), "executable": spec["executable"], "confirm": plan_hash(spec),
                      "missing": spec["missing"]}, indent=2, sort_keys=True))
    if not spec["executable"]:
        print(f"[fskills:eval:refuse] {spec['missing']}", file=sys.stderr)
        return 96
    return 0



def _cmd_verify_skill(args: argparse.Namespace) -> int:
    from foundationskills.verification.runner import main as verify_main

    argv = [args.skill]
    if args.skill_dir:
        argv += ["--skill-dir", args.skill_dir]
    if args.out:
        argv += ["--out", args.out]
    if args.allow_side_effects:
        argv += ["--allow-side-effects"]
    return verify_main(argv)

def _cmd_hash(args: argparse.Namespace) -> int:
    print(plan_hash(_load_payload(args.spec)))
    return 0


def _cmd_export_skills(args: argparse.Namespace) -> int:
    """`fskills export-skills` -- generate (or verify) the Agent Skills export tree."""
    from foundationskills.agent import export_skills as es_

    try:
        repo_root, plugin_root = es_._roots()
        if getattr(args, "check", False):
            problems = es_.check_tree(repo_root, plugin_root)
            if problems:
                print(json.dumps({"status": "RED", "problems": problems}))
                return 5
            print(json.dumps({"status": "PASS"}))
            return 0
        written = es_.write_tree(repo_root, plugin_root)
        print(json.dumps({"status": "PASS", "written": written}))
        return 0
    except es_.ExportRefused as exc:
        print(json.dumps({"status": "REFUSED", "reason": str(exc)}))
        return 96


def _cmd_routing_eval(args: argparse.Namespace) -> int:
    from foundationskills.agent import routing_eval as re_
    from foundationskills.skills.data_engine.llm_backend import LLMOpError, make_backend

    try:
        index = re_.load_index()
        if args.routing_command == "render":
            report = json.loads(Path(args.report).read_text(encoding="utf-8"))
            for path in re_.write_benchmarks(report, index):
                print(path)
            return 0
        cfg: dict[str, Any] = {"kind": "openai_compatible", "base_url": args.base_url, "model": args.model,
                               "timeout_s": args.timeout}
        if args.api_key_env:
            cfg["api_key_env"] = args.api_key_env
        if args.extra_body:
            cfg["extra_body"] = json.loads(args.extra_body)
        backend = make_backend(cfg, "routing_eval")
        report = re_.run_routing_eval(index, backend, arms=tuple(args.arms.split(",")), reps=args.reps,
                                      workers=args.workers, temperature=args.temperature,
                                      max_tokens=args.max_tokens, threshold=args.threshold,
                                      resume=(json.loads(Path(args.resume).read_text(encoding="utf-8"))
                                              if getattr(args, "resume", None) else None))
    except (re_.RoutingEvalRefused, LLMOpError, OSError, json.JSONDecodeError) as exc:
        print(f"[fskills:routing-eval:refuse] {exc}", file=sys.stderr)
        return 96
    re_.write_report(report, Path(args.out))
    if args.write_benchmarks and report["verdict"] != "unmeasured":
        for path in re_.write_benchmarks(report, index):
            print(path, file=sys.stderr)
    summary = {arm: report["results"][arm]["accuracy"] for arm in report["arms"]}
    print(json.dumps({"verdict": report["verdict"], "accuracy": summary, "uplift": report["uplift"],
                      "reasons": report["reasons"], "report": str(Path(args.out).resolve())}, indent=2))
    return int(report["exit_code"])


"""`fskills behaviour-eval` / `fskills oracle-cases` command functions for foundationskills/cli.py."""


def _case_source_of(args: argparse.Namespace) -> str:
    """The --cases value of the run subcommand ("render" takes the source from the stored report)."""
    value = getattr(args, "cases", None)
    return value if isinstance(value, str) and value else "routing"


def _cmd_skill_use_run(args: argparse.Namespace) -> int:
    """B6.1: run the four skill-use arms of one manifest into one report; exit 0/5/95, 96 on a refused manifest."""
    from foundationskills.agent import skill_use

    try:
        with open(args.manifest, "r", encoding="utf-8") as handle:
            report = skill_use.run(json.load(handle))
    except (OSError, ValueError) as exc:  # SkillUseRefused is a ValueError; so is malformed JSON
        print(f"[fskills:skill-use:refuse] {exc}", file=sys.stderr)
        return 96
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    summary = {arm: body["verdict"] for arm, body in report["arms"].items()}
    print(json.dumps({"verdict": report["verdict"], "arms": summary, "out": args.out}))
    return int(report["exit_code"])


def _cmd_behaviour_uplift(args: argparse.Namespace) -> int:
    """Paired with/without uplift per package (bootstrap CI over cases); optionally append the skill-impact ledger."""
    import datetime
    import hashlib

    from foundationskills.agent import skill_impact as si_

    if bool(args.ledger) != bool(args.change_family):
        print("[fskills:behaviour-eval:refuse] --ledger and --change-family go together", file=sys.stderr)
        return 96
    try:
        impacts, rows = [], []
        date = datetime.datetime.now(datetime.timezone.utc).date().isoformat()
        for raw in args.report:
            data = Path(raw).read_bytes()
            impact = si_.paired_uplift(json.loads(data), n_boot=args.n_boot, seed=args.seed)
            impacts.append(impact)
            if args.ledger:
                rows += si_.ledger_rows(impact, change_family=args.change_family,
                                        report_sha256=hashlib.sha256(data).hexdigest(), date=date)
        appended = si_.append_ledger(Path(args.ledger), rows) if args.ledger else 0
    except (si_.SkillImpactRefused, OSError, json.JSONDecodeError) as exc:
        print(f"[fskills:behaviour-eval:refuse] {exc}", file=sys.stderr)
        return 96
    print(json.dumps({"reports": [{"cases": i["cases"], "reps": i["reps"], "exit_code": i["exit_code"],
                                   "packages": {n: {k: r[k] for k in ("with_rate", "without_rate", "mean_delta",
                                                                      "ci_low", "ci_high", "n_paired", "verdict")}
                                                for n, r in i["packages"].items()}} for i in impacts],
                      "ledger_rows_appended": appended}, indent=2))
    # Doctrine precedence (REFUSED > RED > UNMEASURED > PASS), never numeric max: max(5, 95) would
    # report a measured regression as UNMEASURED.
    from foundationskills.core.status import Status, worst

    return worst(*(Status.from_exit_code(int(i["exit_code"])) for i in impacts)).exit_code


def _cmd_behaviour_eval(args: argparse.Namespace) -> int:
    from foundationskills.agent import behaviour_eval as be_
    from foundationskills.agent import oracle_cases as oc_
    from foundationskills.agent.routing_eval import load_index
    from foundationskills.skills.data_engine.llm_backend import LLMOpError, make_backend

    if args.behaviour_command == "round":
        from foundationskills.agent import writing_round

        return writing_round.run_cli(args)
    if args.behaviour_command == "ab":
        from foundationskills.agent import skill_ab

        try:
            before = json.loads(Path(args.before).read_text())
            after = json.loads(Path(args.after).read_text())
            result = skill_ab.ab_compare(before, after, n_boot=args.n_boot, seed=args.seed)
        except (OSError, ValueError) as exc:
            print(f"[fskills:behaviour-eval:refuse] {exc}", file=sys.stderr)
            return 96
        if bool(args.ledger) != bool(args.change_family):
            print("[fskills:behaviour-eval:refuse] --ledger and --change-family go together",
                  file=sys.stderr)
            return 96
        if args.ledger:
            import datetime as _dt

            from foundationskills.agent import writing_round

            stamp = _dt.datetime.now(_dt.timezone.utc).date().isoformat()
            row = writing_round.ledger_row(result, after, change_family=args.change_family,
                                           decision=f"ab:{result['verdict']}", date=stamp)
            writing_round.append_ledger(Path(args.ledger), [row])
        print(json.dumps(result, indent=2))
        return {"keep": 0, "reject": 5, "unmeasured": 95}[result["verdict"]]
    if args.behaviour_command == "uplift":
        return _cmd_behaviour_uplift(args)
    try:
        index = load_index()
        if args.behaviour_command == "render":
            report = json.loads(Path(args.report).read_text(encoding="utf-8"))
            for path in be_.write_behaviour(report, index):
                print(path)
            return 0
        agent_cfg: dict[str, Any] = {"kind": "openai_compatible", "base_url": args.agent_base_url,
                                     "model": args.agent_model, "timeout_s": args.timeout}
        if args.agent_api_key_env:
            agent_cfg["api_key_env"] = args.agent_api_key_env
        if args.agent_extra_body:
            agent_cfg["extra_body"] = json.loads(args.agent_extra_body)
        judge_cfg: dict[str, Any] = {"kind": "openai_compatible", "base_url": args.judge_base_url,
                                     "model": args.judge_model, "timeout_s": args.timeout}
        if args.judge_api_key_env:
            judge_cfg["api_key_env"] = args.judge_api_key_env
        if args.judge_extra_body:
            judge_cfg["extra_body"] = json.loads(args.judge_extra_body)
        agent = make_backend(agent_cfg, "behaviour_eval.agent")
        judge = make_backend(judge_cfg, "behaviour_eval.judge")
        packages = None
        if args.packages:
            packages = tuple(part.strip() for part in args.packages.split(",") if part.strip())
        resume = json.loads(Path(args.resume).read_text(encoding="utf-8")) if args.resume else None
        cal_from = [json.loads(Path(path).read_text(encoding="utf-8"))
                    for path in (getattr(args, "calibration_from", None) or [])] or None
        overrides = {}
        for item in getattr(args, "skill_md_override", None) or []:
            name, _, path = item.partition("=")
            overrides[name] = Path(path).read_text(encoding="utf-8")
        report = be_.run_behaviour_eval(index, agent, judge, cases=_case_source_of(args), reps=args.reps,
                                        workers=args.workers, agent_max_tokens=args.agent_max_tokens,
                                        threshold=args.threshold, judge_max_tokens=args.judge_max_tokens,
                                        packages=packages, resume=resume, calibration_from=cal_from,
                                        skill_md_overrides=overrides or None)
    except (be_.BehaviourEvalRefused, oc_.OracleCasesRefused, LLMOpError, OSError,
            json.JSONDecodeError) as exc:
        print(f"[fskills:behaviour-eval:refuse] {exc}", file=sys.stderr)
        return 96
    be_.write_report(report, Path(args.out))
    from foundationskills.core import ledger as _ledger  # C4.3: eval-call token rows beside the report

    for row in be_.ledger_rows(report):
        _ledger.append(Path(args.out).parent, row)
        if _ledger.shared_dir() is not None:
            _ledger.append(_ledger.shared_dir(), row)
    if args.write_behaviour and report["verdict"] != "unmeasured":
        for path in be_.write_behaviour(report, index):
            print(path, file=sys.stderr)
    summary = {arm: report["results"][arm]["item_pass_rate"] for arm in report["arms"]}
    print(json.dumps({"verdict": report["verdict"], "item_pass_rate": summary, "uplift": report["uplift"],
                      "reasons": report["reasons"], "report": str(Path(args.out).resolve())}, indent=2))
    return int(report["exit_code"])


def _cmd_oracle_cases(args: argparse.Namespace) -> int:
    from foundationskills.agent import oracle_cases as oc_
    from foundationskills.agent.routing_eval import load_index
    from foundationskills.skills.data_engine.llm_backend import LLMOpError, make_backend

    try:
        packages = [str(entry["package"]) for entry in load_index()]
        if args.oracle_command == "check":
            problems: dict[str, list[str]] = {}
            for package in packages:
                try:
                    cases, _digest = oc_.load_cases(package)
                except oc_.OracleCasesRefused as exc:
                    problems[package] = [str(exc)]  # a missing file is a problem: this package is not current
                    continue
                found = oc_.check_cases(package, cases)
                if found:
                    problems[package] = found
            if not problems:
                print(json.dumps({"schema": oc_.SCHEMA, "packages": packages, "current": True}, indent=2))
                return 0
            for package in sorted(problems):
                for problem in problems[package]:
                    print(f"{package}: {problem}")
            return 5
        cfg: dict[str, Any] = {"kind": "openai_compatible", "base_url": args.base_url,
                               "model": args.model, "timeout_s": args.timeout}
        if args.api_key_env:
            cfg["api_key_env"] = args.api_key_env
        if args.extra_body:
            cfg["extra_body"] = json.loads(args.extra_body)
        cases_by_package = oc_.build_cases(make_backend(cfg, "oracle_cases"), workers=args.workers)
        paths = oc_.write_cases(cases_by_package)
    except (oc_.OracleCasesRefused, LLMOpError, OSError, json.JSONDecodeError) as exc:
        print(f"[fskills:oracle-cases:refuse] {exc}", file=sys.stderr)
        return 96
    print(json.dumps({"schema": oc_.SCHEMA, "model": str(args.model),
                      "packages": {package: len(cases) for package, cases in sorted(cases_by_package.items())},
                      "written": [str(path) for path in paths]}, indent=2))
    return 0


def _cmd_recipes(args: argparse.Namespace) -> int:
    from foundationskills.skills.training.knowledge import load_recipes

    recipes = load_recipes()
    if args.recipes_command == "list":
        out = []
        for recipe in recipes:
            index = dict(recipe.raw.get("index") or {})
            if args.stage and index.get("stage") != args.stage:
                continue
            if args.goal and index.get("goal") != args.goal:
                continue
            if args.family and index.get("family") != args.family:
                continue
            out.append({"id": recipe.raw.get("id"), "title": recipe.raw.get("title"), "index": index})
        print(json.dumps(out, indent=2, sort_keys=True))
        return 0
    matches = [r for r in recipes if r.raw.get("id") == args.id]
    if not matches:
        print(f"[fskills:cli:refuse] missing: recipe {args.id!r}", file=sys.stderr)
        return 96
    print(json.dumps(matches[0].raw, indent=2, sort_keys=True))
    return 0


def _cmd_datasets(args: argparse.Namespace) -> int:
    import yaml
    from importlib import resources

    rel = resources.files("foundationskills.skills.data_engine").joinpath("catalog", "public_datasets.yaml")
    try:
        with rel.open("r", encoding="utf-8") as handle:
            catalog = yaml.safe_load(handle)
    except FileNotFoundError:
        print(
            "[fskills:cli:refuse] missing: data_engine catalog public_datasets.yaml",
            file=sys.stderr,
        )
        return 96
    entries = catalog or []
    out = []
    for entry in entries:
        if args.goal and args.goal not in (entry.get("goals") or []):
            continue
        if args.stage and args.stage not in (entry.get("formats") or []):
            continue
        if args.domain and args.domain not in (entry.get("domains") or []):
            continue
        out.append(entry)
    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="fskills", description="FoundationSkills command line (exit 0/5/95/96).")
    parser.add_argument(
        "--envelope",
        metavar="PATH",
        help="also write the fskills.envelope/1 result envelope (and PATH.events.jsonl) for "
        "skill-running subcommands (data run, plan, vla, serve, merge, compress, emit, eval, ...)",
    )
    parser.add_argument(
        "--usage-arm",
        metavar="NAME",
        default="default",
        help="release arm the --envelope run's usage record is attributed to (PATH.usage.jsonl)",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)

    p = sub.add_parser("probe", help="probe the installed FoundationScale")
    p.add_argument("--deep", action="store_true")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=_cmd_probe)

    p = sub.add_parser(
        "verify-skill",
        help="re-run a skill's fixtures in fresh processes and qualify its checker; exit 0/5/95/96",
    )
    p.add_argument("skill")
    p.add_argument("--skill-dir", default=None, help="defaults to foundationskills/skills/<skill>")
    p.add_argument("--out", default=None, help="write the qualification report JSON here (atomic)")
    p.add_argument("--allow-side-effects", action="store_true", help="never in CI")
    p.set_defaults(func=_cmd_verify_skill)

    p = sub.add_parser("limits", help="README limits generated from a probe record (A5.3)")
    p.add_argument("--probe-json", required=True, help="output of `fskills probe --deep --json`")
    p.add_argument("--write", metavar="README", help="rewrite this file's marked limits section")
    p.add_argument("--check", metavar="README", help="exit 5 when this file's section is stale")
    p.set_defaults(func=_cmd_limits)

    p = sub.add_parser("manifest", help="FS self-declared capability manifests (A5.2)")
    manifest_sub = p.add_subparsers(dest="manifest_command", required=True, parser_class=_Parser)
    p_check = manifest_sub.add_parser("check", help="verify every declared entry; exit 0/5/95")
    p_check.add_argument("--json", action="store_true")
    p_check.set_defaults(func=_cmd_manifest)

    p = sub.add_parser("skills", help="inspect registered skills")
    skills_sub = p.add_subparsers(dest="skills_command", required=True, parser_class=_Parser)
    p_list = skills_sub.add_parser("list")
    p_list.set_defaults(func=_cmd_skills)
    p_describe = skills_sub.add_parser("describe")
    p_describe.add_argument("name")
    p_describe.set_defaults(func=_cmd_skills)

    p = sub.add_parser("data", help="data engine operations")
    data_sub = p.add_subparsers(dest="data_command", required=True, parser_class=_Parser)
    p_run = data_sub.add_parser("run")
    p_run.add_argument("--request", required=True)
    p_run.add_argument("--workdir", default=None)
    p_run.set_defaults(func=_cmd_data)

    p = sub.add_parser("plan", help="build a training plan from a goal")
    p.add_argument("--goal", required=True)
    p.add_argument("--readiness", default=None)
    p.add_argument("--hardware", default=None)
    p.add_argument("--workdir", default=None)
    p.set_defaults(func=_cmd_plan)

    p = sub.add_parser("vla", help="VLA planning (A4.10): plan an eval of a SUPPORTED policy, or judge its report")
    vla_sub = p.add_subparsers(dest="vla_cmd", required=True)
    p_vp = vla_sub.add_parser("plan", help="render FS's Level 3 eval step for a SUPPORTED VLA row (never launches)")
    p_vp.add_argument("--model-id", dest="model_id", required=True, help="a foundationscale.upstream.vla_models id")
    p_vp.add_argument("--mode", default="eval", choices=["eval", "finetune", "rl", "driving"])
    p_vp.add_argument("--checkpoint", default=None, help="checkpoint the policy server serves (default: the row's)")
    p_vp.add_argument("--out", default=None, help="report path foundationscale.vla.eval writes")
    p_vp.add_argument("--serve-cmd", dest="serve_cmd", default=None, help="policy server command ({model}, {port})")
    p_vp.add_argument("--workdir", default=None)
    p_vp.set_defaults(func=_cmd_vla)
    p_vv = vla_sub.add_parser("verify", help="judge an eval report against the row's published rate; exit 0/5/95/96")
    p_vv.add_argument("--model-id", dest="model_id", required=True)
    p_vv.add_argument("--report", required=True)
    p_vv.add_argument("--workdir", default=None)
    p_vv.set_defaults(func=_cmd_vla)

    p = sub.add_parser("serve", help="deployment (A4.9): plan -> fskills launch --confirm -> verify")
    serve_sub = p.add_subparsers(dest="serve_cmd", required=True)
    p_sp = serve_sub.add_parser("plan", help="probe a vLLM deployment and emit its GPU-confined fs_launch_spec")
    p_sp.add_argument("--model", required=True, help="full or merged checkpoint (or the base, with --adapter)")
    p_sp.add_argument("--adapter", default=None, help="LoRA adapter served unmerged (--enable-lora)")
    p_sp.add_argument("--gpu", required=True, help="the leased GPU UUID (fs-gpus claim); the server is confined to it")
    p_sp.add_argument("--port", type=int, default=18841)
    p_sp.add_argument("--served-name", dest="served_name", default="model")
    p_sp.add_argument("--modality", default="text", choices=["text", "vision"])
    p_sp.add_argument("--max-model-len", dest="max_model_len", type=int, default=16384)
    p_sp.add_argument("--workdir", default=None)
    p_sp.set_defaults(func=_cmd_serve)
    p_sv = serve_sub.add_parser("verify", help="health + placement + smoke of a running endpoint; exit 0/5/95/96")
    p_sv.add_argument("--spec", required=True)
    p_sv.add_argument("--workdir", default=None)
    p_sv.set_defaults(func=_cmd_serve)

    p = sub.add_parser("merge", help="LoRA merge (A4.7): plan -> fskills launch --confirm -> verify")
    merge_sub = p.add_subparsers(dest="merge_cmd", required=True)
    p_mp = merge_sub.add_parser("plan", help="probe the merge and emit its fs_launch_spec (never launches)")
    p_mp.add_argument("--base", required=True)
    p_mp.add_argument("--adapter", required=True)
    p_mp.add_argument("--out", required=True, help="merged checkpoint directory (must be absent or empty)")
    p_mp.add_argument("--store-dtype", dest="store_dtype", default="float32", choices=["float32", "bfloat16"],
                      help="float32 keeps the adapter's small updates; bfloat16 rounds them away (measured, ME-HO-001)")
    p_mp.add_argument("--device-map", dest="device_map", default="cpu")
    p_mp.add_argument("--workdir", default=None)
    p_mp.set_defaults(func=_cmd_merge)
    p_mv = merge_sub.add_parser("verify", help="structural checks + numeric parity of a launched merge; exit 0/5/95/96")
    p_mv.add_argument("--spec", required=True, help="the merge fs_launch_spec written by `fskills merge plan`")
    p_mv.add_argument("--device", default="cuda:0")
    p_mv.add_argument("--no-parity", dest="no_parity", action="store_true", help="skip parity (verdict UNMEASURED)")
    p_mv.add_argument("--max-ratio", dest="max_ratio", type=float, default=None)
    p_mv.add_argument("--workdir", default=None)
    p_mv.set_defaults(func=_cmd_merge)

    p = sub.add_parser("self-improve", help="C9 governed SKILL.md self-improvement: propose drafts | hash | admit")
    si_sub = p.add_subparsers(dest="si_cmd", required=True)
    q = si_sub.add_parser("propose", help="mine misses, generate prose-only drafts, stage-0 prune (writes drafts only)")
    q.add_argument("--skill", required=True)
    q.add_argument("--report", action="append", required=True, help="behaviour-eval report(s) of this skill")
    q.add_argument("--out", required=True, help="drafts directory (never the skill package)")
    q.add_argument("--n", type=int, default=3)
    q.add_argument("--base-url", dest="base_url", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--api-key-env", dest="api_key_env", default=None)
    q.set_defaults(func=_cmd_self_improve)
    q = si_sub.add_parser("evidence", help="build admission evidence from measured incumbent/candidate reports")
    q.add_argument("--skill", required=True)
    q.add_argument("--package", required=True, help="routing package name, e.g. fskills-compression")
    for side in ("inc", "cand"):
        for kind in ("behaviour", "oracle", "routing"):
            q.add_argument(f"--{side}-{kind}", dest=f"{side}_{kind}", required=True)
    q.add_argument("--beacon", default=None,
                   help="activation beacon: text the candidate's answers show when the increment fires (required to admit)")
    q.add_argument("--out", required=True)
    q.set_defaults(func=_cmd_self_improve)
    for verb in ("hash", "admit"):
        q = si_sub.add_parser(verb)
        q.add_argument("--skill", required=True)
        q.add_argument("--candidate", required=True)
        q.add_argument("--evidence", required=True, help="JSON: measured, target, incumbent{...}, candidate{...}")
        if verb == "admit":
            q.add_argument("--confirm", default=None, help="the admission hash you read from `self-improve hash`")
        q.set_defaults(func=_cmd_self_improve)

    p = sub.add_parser("lifecycle", help="C10.2 skill lifecycle: propose from the ledger; operator approves each change")
    lc_sub = p.add_subparsers(dest="lifecycle_cmd", required=True)
    q = lc_sub.add_parser("propose")
    q.add_argument("--ledger", required=True, help="a ledger.jsonl (e.g. FSKILLS_LEDGER_DIR/ledger.jsonl)")
    q.add_argument("--state", required=True, help="the lifecycle state file (FSKILLS_LIFECYCLE_FILE)")
    q.set_defaults(func=_cmd_lifecycle)
    q = lc_sub.add_parser("approve")
    q.add_argument("--state", required=True)
    q.add_argument("--skill", required=True)
    q.add_argument("--to", required=True, help="active | downweighted | quarantined | retired")
    q.add_argument("--approver", required=True)
    q.add_argument("--note", default=None)
    q.set_defaults(func=_cmd_lifecycle)

    p = sub.add_parser("triage", help="C8 SkillTriage: attribute failures/cost to skills; approve proposed regressions")
    tr_sub = p.add_subparsers(dest="triage_cmd", required=True)
    q = tr_sub.add_parser("run")
    q.add_argument("--report", action="append", required=True, help="behaviour-eval report(s) with both arms")
    q.add_argument("--proposals", default=None, help="JSONL file to append proposed regression cases to")
    q.set_defaults(func=_cmd_triage)
    q = tr_sub.add_parser("approve")
    q.add_argument("--proposals", required=True)
    q.add_argument("--id", required=True)
    q.add_argument("--approver", required=True, help="who approves (recorded)")
    q.set_defaults(func=_cmd_triage)

    p = sub.add_parser("experience", help="C6 experience bank: promoted lessons from measured outcomes (advisory)")
    ex_sub = p.add_subparsers(dest="experience_cmd", required=True)
    q = ex_sub.add_parser("lessons")
    q.add_argument("--workdir", default=None, help="skill workdir (ignored when FSKILLS_EXPERIENCE_DIR is set)")
    q.add_argument("--skill", default=None)
    q.set_defaults(func=_cmd_experience)

    p = sub.add_parser("ledger", help="C4 cost/trace ledger: summarize a run directory's ledger.jsonl")
    ld_sub = p.add_subparsers(dest="ledger_cmd", required=True)
    q = ld_sub.add_parser("summarize")
    q.add_argument("--workdir", required=True, help="directory holding ledger.jsonl (a skill workdir or run dir)")
    q.add_argument("--skill", default=None)
    q.set_defaults(func=_cmd_ledger)

    p = sub.add_parser("change-contract", help="C2: check a commit message carries a Change-Contract for protected paths")
    cc_sub = p.add_subparsers(dest="cc_cmd", required=True)
    q = cc_sub.add_parser("check")
    q.add_argument("--message-file", dest="message_file", required=True, help="the commit message")
    q.add_argument("--paths-file", dest="paths_file", required=True, help="changed paths, one per line (git diff --name-only)")
    q.set_defaults(func=_cmd_change_contract)

    p = sub.add_parser("skillmd", help="generated SKILL.md usage blocks (C1): build one skill | check (5 on drift)")
    skillmd_sub = p.add_subparsers(dest="skillmd_cmd", required=True)
    for verb in ("build", "check"):
        q = skillmd_sub.add_parser(verb)
        q.add_argument("--skill", required=(verb == "build"), default=None,
                       help="registered skill name (build: required, never rewrites every skill at once)")
        q.set_defaults(func=_cmd_skillmd)

    p = sub.add_parser("compress", help="compression (A4.8 v1, RTN weight-only): check | plan -> fskills launch --confirm -> verify")
    compress_sub = p.add_subparsers(dest="compress_cmd", required=True)
    p_cc = compress_sub.add_parser("check", help="run the vendored preflight.py; exit 0/95/96")
    p_cp = compress_sub.add_parser("plan", help="preflight, probe and emit the fskills-compress fs_launch_spec (never launches)")
    for q in (p_cc, p_cp):
        q.add_argument("--model", required=True, help="local HF checkpoint directory")
        q.add_argument("--artifact-root", dest="artifact_root", required=True, help="where preflight writes cap.json")
        q.add_argument("--bits", type=int, default=4, choices=[4, 8])
        q.add_argument("--python", default=None, help="interpreter that will run the worker (default: this one)")
        q.add_argument("--workdir", default=None)
        q.set_defaults(func=_cmd_compress)
    p_cp.add_argument("--text-file", dest="text_file", required=True, help="held-out .txt/.jsonl for the ppl ratio")
    p_cp.add_argument("--group-size", dest="group_size", type=int, default=128)
    p_cp.add_argument("--ctx", type=int, default=2048, help="eval window length (a harness config of the fragility grid)")
    p_cp.add_argument("--budget-ppl-ratio", dest="budget_ppl_ratio", type=float, default=None,
                      help="pre-registered max compressed/base ppl ratio in (1.0, 2.0]; absent -> REFUSED (CP-IN-004)")
    p_cp.add_argument("--results", required=True, help="results JSON the worker writes (must not exist)")
    p_cp.add_argument("--format", default="rtn", help="v1 supports only rtn; anything else is REFUSED (CP-IN-003)")
    p_cv = compress_sub.add_parser("verify", help="judge the worker's results against the plan; exit 0/5/95/96")
    p_cv.add_argument("--spec", required=True, help="the fs_launch_spec written by `fskills compress plan`")
    p_cv.add_argument("--workdir", default=None)
    p_cv.set_defaults(func=_cmd_compress)

    p = sub.add_parser("experiments", help="experiment management (auto_research, A4.6)")
    experiments_sub = p.add_subparsers(dest="experiments_cmd", required=True)
    p_index = experiments_sub.add_parser(
        "index", help="index FS run manifests, orchestrator journals and campaign ledgers; exit 0/95/96")
    p_index.add_argument("--root", action="append", required=True,
                         help="a directory to scan (repeatable): run outputs, workdirs or ledger dirs")
    p_index.add_argument("--workdir", default=None)
    p_index.set_defaults(func=_cmd_experiments_index)

    p = sub.add_parser("emit", help="emit FS launch specs from a plan")
    p.add_argument("--plan", required=True)
    p.add_argument("--dataset", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output-root", dest="output_root", required=True)
    p.add_argument("--nodes", type=int, default=1)
    p.add_argument("--gpus-per-node", dest="gpus_per_node", type=int, default=1)
    p.add_argument("--hardware", default=None)
    p.add_argument("--workdir", default=None)
    p.set_defaults(func=_cmd_emit)

    p = sub.add_parser("launch", help="launch a confirmed fs_launch_spec")
    p.add_argument("--spec", required=True)
    p.add_argument("--confirm", default=None)
    p.add_argument("--no-submit", dest="no_submit", action="store_true")
    p.add_argument("--measurement-only", dest="measurement_only", action="store_true",
                   help="run a spec whose only gap is the hand-off (e.g. FS RL saves no checkpoint)")
    p.set_defaults(func=_cmd_launch)

    p = sub.add_parser("eval", help="evaluate a checkpoint against its base (lm-eval, offline)")
    eval_sub = p.add_subparsers(dest="eval_command", required=True, parser_class=_Parser)
    p_run = eval_sub.add_parser("run")
    p_run.add_argument("--checkpoint", default=None)
    p_run.add_argument("--base", default=None)
    p_run.add_argument("--run-manifest", dest="run_manifest", default=None)
    p_run.add_argument("--benchmarks", default="", help="comma-separated policy task names (may be empty with --heldout)")
    p_run.add_argument("--heldout", default=None,
                       help="JSON file with the held-out VLM loss block (data, max_length, video_frames, abs_epsilon, ...)")
    p_run.add_argument("--policy", default=None, help="eval policy (lm-eval and held-out modes)")
    p_run.add_argument("--eval-cache", dest="eval_cache", default=None,
                       help="pre-staged offline HF_HOME; nothing is downloaded (lm-eval and held-out modes)")
    p_run.add_argument("--suite", default=None, choices=["speech-longform", "harbor", "skill-behaviour"],
                       help="a scoring suite over prediction files or Harbor job directories instead of a harness run")
    p_run.add_argument("--job-dir", dest="job_dir", action="append", default=None,
                       help="harbor: a Harbor job directory to score (repeatable)")
    p_run.add_argument("--control-dir", dest="control_dir", action="append", default=None,
                       help="harbor: a nop-agent job directory over the same tasks (the negative controls; repeatable)")
    p_run.add_argument("--report", action="append", default=None,
                       help="skill-behaviour: a behaviour-eval JSON report (repeatable; include an oracle report)")
    p_run.add_argument("--tasks-file", dest="tasks_file", default=None,
                       help="harbor: the task universe, one task per line (default: the tasks seen)")
    p_run.add_argument("--max-unmeasured-fraction", dest="max_unmeasured_fraction", type=float, default=None,
                       help="harbor: tolerated fraction of unmeasured cells, declared up front (default 0)")
    p_run.add_argument("--manifest", default=None, help="speech-longform: whole-call manifest (JSONL)")
    p_run.add_argument("--base-predictions", dest="base_predictions", default=None,
                       help="speech-longform: the base model's NeMo output manifest (rows + pred_text)")
    p_run.add_argument("--tuned-predictions", dest="tuned_predictions", default=None,
                       help="speech-longform: the tuned model's NeMo output manifest (rows + pred_text)")
    p_run.add_argument("--out", required=True, help="path of eval_report.json")
    p_run.add_argument("--baseline-cache", dest="baseline_cache", default=None)
    p_run.add_argument("--num-fewshot", dest="num_fewshot", type=int, default=None)
    p_run.add_argument("--seed", type=int, default=None)
    p_run.add_argument("--gen-kwargs", dest="gen_kwargs", default=None)
    p_run.add_argument("--limit", type=int, default=None, help="smoke slice; the verdict can never be PASS")
    p_run.add_argument("--dtype", default=None)
    p_run.add_argument("--batch-size", dest="batch_size", default=None)
    p_run.add_argument("--device", default=None, help="e.g. cuda:0 or cpu (default: the harness's)")
    p_run.add_argument("--parallelize", action="store_true")
    p_run.add_argument("--include-path", dest="include_path", default=None)
    p_run.add_argument("--workdir", default=None)
    p_run.add_argument("--dry-run", dest="dry_run", action="store_true",
                       help="check inputs only (the launch prologue); nothing is evaluated")
    p_run.set_defaults(func=_cmd_eval)

    p_emit = eval_sub.add_parser("emit", help="emit an fs_launch_spec for a Slurm eval job; nothing is submitted")
    for action in p_run._actions:
        if action.dest not in ("help", "workdir", "dry_run"):
            p_emit._add_action(action)
    p_emit.add_argument("--spec-out", dest="spec_out", required=True, help="path of the fs_eval_launch_spec JSON")
    p_emit.add_argument("--nodes", type=int, default=1)
    p_emit.add_argument("--gpus", dest="gpus_per_node", type=int, default=1)
    p_emit.add_argument("--hardware", default="gb200", help="hardware id; 'local' emits no sbatch")
    p_emit.add_argument("--python", default=None,
                        help="interpreter the job runs (its lm_eval is version-checked); default: this interpreter "
                             "(a bare 'python' resolves through the node's PATH)")
    p_emit.add_argument("--run-name", dest="run_name", default="fskills-eval")
    p_emit.set_defaults(func=_cmd_eval_emit)

    p_hash = eval_sub.add_parser("hash", help="print the confirmation hash of an eval spec")
    p_hash.add_argument("--spec", required=True)
    p_hash.set_defaults(func=_cmd_hash)

    p_launch = eval_sub.add_parser("launch", help="launch a confirmed eval spec (dry-run first)")
    p_launch.add_argument("--spec", required=True)
    p_launch.add_argument("--confirm", default=None)
    p_launch.add_argument("--no-submit", dest="no_submit", action="store_true")
    p_launch.set_defaults(func=_cmd_launch)

    p = sub.add_parser("hash", help="print the confirmation hash of a spec/plan")
    p.add_argument("--spec", required=True)
    p.set_defaults(func=_cmd_hash)

    p = sub.add_parser("routing-eval", help="measure agent routing to skills on each package's evals/evals.json")
    routing_sub = p.add_subparsers(dest="routing_command", required=True, parser_class=_Parser)
    p_run = routing_sub.add_parser("run", help="ask an OpenAI-compatible model to route every eval case")
    p_run.add_argument("--base-url", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--api-key-env", default=None, help="NAME of the env var holding the key (never the key)")
    p_run.add_argument("--extra-body", default=None, help="JSON merged into each request body")
    p_run.add_argument("--arms", default="full,description,names_only")
    p_run.add_argument("--reps", type=int, default=3)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--temperature", type=float, default=0.6)
    p_run.add_argument("--max-tokens", type=int, default=2048)
    p_run.add_argument("--threshold", type=float, default=0.9)
    p_run.add_argument("--timeout", type=float, default=300.0)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--resume", default=None, help="earlier report of the SAME run: re-ask only its unmeasured calls")
    p_run.add_argument("--write-benchmarks", action="store_true",
                       help="write BENCHMARK.md per package unless unmeasured")
    p_run.set_defaults(func=_cmd_routing_eval)
    p_render = routing_sub.add_parser("render", help="write BENCHMARK.md per package from an existing report")
    p_render.add_argument("--report", required=True)
    p_render.set_defaults(func=_cmd_routing_eval)

    p = sub.add_parser("behaviour-eval", help="measure plan behaviour against each package's SKILL.md")
    behaviour_sub = p.add_subparsers(dest="behaviour_command", required=True, parser_class=_Parser)
    p_run = behaviour_sub.add_parser("run", help="ask an agent model to plan every positive eval case and grade it")
    p_run.add_argument("--agent-base-url", required=True)
    p_run.add_argument("--agent-model", required=True)
    p_run.add_argument("--agent-api-key-env", default=None, help="NAME of the env var holding the key (never the key)")
    p_run.add_argument("--agent-extra-body", default=None, help="JSON merged into each agent request body")
    p_run.add_argument("--judge-base-url", required=True)
    p_run.add_argument("--judge-model", required=True)
    p_run.add_argument("--judge-api-key-env", default=None, help="NAME of the env var holding the key (never the key)")
    p_run.add_argument("--judge-extra-body", default=None, help="JSON merged into each judge request body")
    p_run.add_argument("--packages", default=None, help="comma-separated skill names to include")
    p_run.add_argument("--cases", choices=("routing", "oracle"), default="routing",
                       help="case source: evals.json positives (routing) or evals/behaviour.json (oracle)")
    p_run.add_argument("--reps", type=int, default=2)
    p_run.add_argument("--workers", type=int, default=4)
    p_run.add_argument("--threshold", type=float, default=0.7)
    p_run.add_argument("--agent-max-tokens", type=int, default=4096)
    p_run.add_argument("--judge-max-tokens", type=int, default=2048)
    p_run.add_argument("--timeout", type=float, default=600.0)
    p_run.add_argument("--out", required=True)
    p_run.add_argument("--resume", default=None,
                       help="earlier report of the same run: reuse its measured calls, re-ask only the rest")
    p_run.add_argument("--calibration-from", dest="calibration_from", action="append", default=None,
                       help="earlier report(s) judged by the same judge model; their Tier A calibration is pooled "
                            "(repeatable) to cover judge-only cases")
    p_run.add_argument("--skill-md-override", dest="skill_md_override", action="append", default=None,
                       help="NAME=PATH: measure candidate SKILL.md text for one package (C9 stage 1; never published)")
    p_run.add_argument("--write-behaviour", action="store_true",
                       help="write BEHAVIOUR.md per package unless unmeasured")
    p_run.set_defaults(func=_cmd_behaviour_eval)
    p_render = behaviour_sub.add_parser("render", help="write BEHAVIOUR.md per package from an existing report")
    p_render.add_argument("--report", required=True)
    p_render.set_defaults(func=_cmd_behaviour_eval)
    p_uplift = behaviour_sub.add_parser("uplift", help="paired with/without uplift per package with a bootstrap CI")
    p_uplift.add_argument("--report", action="append", required=True, help="behaviour-eval report JSON (repeatable)")
    p_uplift.add_argument("--n-boot", type=int, default=2000)
    p_uplift.add_argument("--seed", type=int, default=0)
    p_uplift.add_argument("--ledger", default=None, help="append one row per package to this skill-impact ledger")
    p_uplift.add_argument("--change-family", default=None, help="ledger change family, e.g. baseline")
    p_uplift.set_defaults(func=_cmd_behaviour_eval)
    p_ab = behaviour_sub.add_parser("ab", help="A2.2 keep-only-if: paired with-skill A/B")
    p_ab.add_argument("--before", required=True, help="report before the writing change")
    p_ab.add_argument("--after", required=True, help="report after the writing change")
    p_ab.add_argument("--n-boot", type=int, default=2000)
    p_ab.add_argument("--seed", type=int, default=0)
    p_ab.add_argument("--ledger", default=None, help="append the result to this writing A/B ledger")
    p_ab.add_argument("--change-family", default=None, help="ledger change family (with --ledger)")
    p_ab.set_defaults(func=_cmd_behaviour_eval)
    p_round = behaviour_sub.add_parser("round", help="A2.2 writing round: measure, keep or revert")
    p_round.add_argument("--package", required=True, help="skill name, e.g. fskills-training")
    p_round.add_argument("--candidate", required=True, help="candidate SKILL.md (one family)")
    p_round.add_argument("--change-family", required=True)
    p_round.add_argument("--before-routing", required=True, help="routing report, current SKILL.md")
    p_round.add_argument("--before-oracle", required=True, help="oracle report, current SKILL.md")
    p_round.add_argument("--workdir", required=True, help="where the round's reports are written")
    p_round.add_argument("--ledger", default=None, help="A/B ledger (default evals/writing-ab.md)")
    for flag in ("--agent-base-url", "--agent-model", "--judge-base-url", "--judge-model"):
        p_round.add_argument(flag, required=True)
    optional = (
        "--agent-api-key-env", "--judge-api-key-env", "--agent-extra-body", "--judge-extra-body",
    )
    for flag in optional:
        p_round.add_argument(flag, default=None)
    for flag, default in (("--reps", "3"), ("--workers", "2"), ("--agent-max-tokens", "16384"),
                          ("--judge-max-tokens", "4096"), ("--timeout", "600")):
        p_round.add_argument(flag, default=default)
    p_round.set_defaults(func=_cmd_behaviour_eval)

    p = sub.add_parser("skill-use", help="B6.1 skill-use evaluation: arms A-D from one manifest into one report")
    skill_use_sub = p.add_subparsers(dest="skill_use_cmd", required=True)
    p_su = skill_use_sub.add_parser("run", help="score every arm of a manifest; exit 0/5/95 (96 refused)")
    p_su.add_argument("--manifest", required=True, help="skill-use manifest JSON (split, arm_a..arm_d)")
    p_su.add_argument("--out", required=True, help="path of the skill-use report JSON")
    p_su.set_defaults(func=_cmd_skill_use_run)

    p = sub.add_parser("oracle-cases", help="build and check the code-grounded oracle behaviour cases")
    oracle_sub = p.add_subparsers(dest="oracle_command", required=True, parser_class=_Parser)
    p_build = oracle_sub.add_parser("build", help="write evals/behaviour.json for every package")
    p_build.add_argument("--base-url", required=True)
    p_build.add_argument("--model", required=True)
    p_build.add_argument("--api-key-env", default=None, help="NAME of the env var holding the key (never the key)")
    p_build.add_argument("--extra-body", default=None, help="JSON merged into each request body")
    p_build.add_argument("--workers", type=int, default=4)
    p_build.add_argument("--timeout", type=float, default=600.0)
    p_build.set_defaults(func=_cmd_oracle_cases)
    p_check = oracle_sub.add_parser("check", help="compare every evals/behaviour.json with the current skeleton")
    p_check.set_defaults(func=_cmd_oracle_cases)

    p = sub.add_parser("recipes", help="browse recipe knowledge")
    recipes_sub = p.add_subparsers(dest="recipes_command", required=True, parser_class=_Parser)
    p_list = recipes_sub.add_parser("list")
    p_list.add_argument("--stage", default=None)
    p_list.add_argument("--goal", default=None)
    p_list.add_argument("--family", default=None)
    p_list.set_defaults(func=_cmd_recipes)
    p_show = recipes_sub.add_parser("show")
    p_show.add_argument("id")
    p_show.set_defaults(func=_cmd_recipes)

    p = sub.add_parser("datasets", help="discover public datasets")
    datasets_sub = p.add_subparsers(dest="datasets_command", required=True, parser_class=_Parser)
    p_discover = datasets_sub.add_parser("discover")
    p_discover.add_argument("--goal", required=True)
    p_discover.add_argument("--stage", required=True)
    p_discover.add_argument("--domain", default=None)
    p_discover.set_defaults(func=_cmd_datasets)

    p = sub.add_parser("export-skills", help="generate the spec-compliant skill export tree + plugin manifests")
    p.add_argument("--check", action="store_true",
                   help="do not write: report the drift of the export tree (exit 5 on drift)")
    p.set_defaults(func=_cmd_export_skills)

    from foundationskills.vetting.cli import add_parser as _add_vet_parser

    _add_vet_parser(sub)  # `fskills vet`: the A6.1 third-party skill vetting gate (VG-01..VG-15)
    from foundationskills.cli_ops import add_parsers as _add_ops_parsers

    _add_ops_parsers(sub)  # fskills release ... / fskills recovery plan (FSK-platform-10/-05)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code is None or exc.code == 0:
            return 0
        return int(exc.code) if isinstance(exc.code, int) else 96
    global _ENVELOPE_OUT, _USAGE_ARM
    _ENVELOPE_OUT = Path(args.envelope) if getattr(args, "envelope", None) else None
    _USAGE_ARM = str(getattr(args, "usage_arm", None) or "default")
    try:
        return int(args.func(args))
    except ConfirmationRequired as exc:
        print(f"[fskills:cli:refuse] {exc}", file=sys.stderr)
        return 96
    except LaunchRefused as exc:
        print(f"[fskills:cli:refuse] {exc}", file=sys.stderr)
        return 96
    except Exception as exc:  # noqa: BLE001 - the contract has no code for "crashed"
        traceback.print_exc(file=sys.stderr)
        print(f"[fskills:cli:red] unhandled {type(exc).__name__}: {exc}", file=sys.stderr)
        return 5


if __name__ == "__main__":
    raise SystemExit(main())
