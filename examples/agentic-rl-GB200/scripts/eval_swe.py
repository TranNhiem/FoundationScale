"""Held-out SWE-agent evaluation: resolve rate over N tasks x K samples, no training.

    python eval_swe.py --model CKPT --base-url http://127.0.0.1:18410 \
        --tasks swe_eval.jsonl [--n 24] [--samples 4] [--dump transcripts.jsonl]

Serve CKPT first with `vllm serve CKPT --served-model-name policy --port 18410`. Episodes run in
enroot_task sandboxes (FS_SANDBOX_* and, inside a container, FS_SANDBOX_BROKER* must be set), with
the training run's loop, tools, sampling (T 1.0, top_p 0.95), verify() and SweReward, so the score
is comparable to the rollout reward. Prints one JSON line (mean = resolve rate); --dump writes one
JSON line per episode with the decoded transcript, the verify() report and the verdict.
"""

import argparse
import asyncio
import json
import statistics
import sys
from dataclasses import replace
from pathlib import Path

from foundationscale.agentic_rl.cli import _HFChatTokenizer
from foundationscale.agentic_rl.engines.vllm import VLLMClient
from foundationscale.agentic_rl.envs.base import EnvInfraError, EnvSpec, get_env_backend
from foundationscale.agentic_rl.harness.base import EpisodeBudget, EpisodeTask, SamplingParams
from foundationscale.agentic_rl.harness.native_tool_loop import NativeToolLoop
from foundationscale.agentic_rl.rewards.swe import SweReward
from foundationscale.agentic_rl.tools import (
    HermesJsonToolCallParser,
    QwenXmlToolCallParser,
    default_tools,
    edit_tools,
)

START_ATTEMPTS = 3


async def evaluate(a: argparse.Namespace) -> dict:
    from transformers import AutoTokenizer

    tok = _HFChatTokenizer(AutoTokenizer.from_pretrained(a.model))
    client = VLLMClient(base_url=a.base_url, timeout_s=1800.0, served_model_name="policy")
    sampling = SamplingParams(
        temperature=1.0, top_p=0.95, top_k=0, min_p=0.0, presence_penalty=0.0,
        repetition_penalty=1.0, max_new_tokens=a.max_tokens,
    )  # fmt: skip
    loop = NativeToolLoop(
        tools=edit_tools() if a.tools == "default_edit" else default_tools(),
        parser=QwenXmlToolCallParser() if a.parser == "qwen_xml" else HermesJsonToolCallParser(),
        sampling=sampling,
        tokenizer=tok,
    )
    reward = SweReward(partial_credit=a.partial_credit)
    backend = get_env_backend(a.backend)
    spec = EnvSpec(backend=a.backend, env={}, exec_timeout_s=60.0, episode_timeout_s=1500.0)
    budget = EpisodeBudget(
        step_limit=a.step_limit, max_response_tokens=a.total_tokens, max_observation_chars=4096
    )
    with Path(a.tasks).open() as fh:
        tasks = [json.loads(line) for line in fh if line.strip()][: a.n]
    sem = asyncio.Semaphore(a.concurrency)
    done: dict[str, float] = {}
    if a.resume and a.dump and Path(a.dump).exists():
        # Keep the measured episodes of an earlier attempt; re-run the abstained ones.
        rows = [json.loads(ln) for ln in Path(a.dump).read_text().splitlines() if ln.strip()]
        wanted = {f"{t['uid']}#{k}" for t in tasks for k in range(a.samples)}
        # only this run's task x sample matrix: rows from another --n/--samples/--tasks never count
        kept = [r for r in rows if r["reward"] is not None and r["session"] in wanted]
        done = {r["session"]: r["reward"] for r in kept}
        Path(a.dump).write_text("".join(json.dumps(r) + "\n" for r in kept))
    dump = Path(a.dump).open("a" if a.resume else "w") if a.dump else None  # noqa: SIM115

    async def one(t: dict, k: int) -> float | None:
        async with sem:
            task = EpisodeTask(
                uid=t["uid"], session_id=f"{t['uid']}#{k}", messages=tuple(t["messages"]),
                metadata=t.get("metadata", {}),
            )  # fmt: skip
            env = None
            for attempt in range(
                START_ATTEMPTS
            ):  # a transient sandbox-start fault must not kill the whole eval
                env = backend.create_for_task(spec, task, instance_id=task.session_id)
                try:
                    await env.start()
                    break
                except EnvInfraError as exc:
                    try:
                        await env.close()
                    except EnvInfraError as close_exc:
                        print(
                            f"[eval] {task.session_id}: close after failed start: {close_exc}"[
                                :300
                            ],
                            flush=True,
                        )
                    env = None
                    print(
                        f"[eval] {task.session_id}: env start failed "
                        f"(attempt {attempt + 1}): {exc}"[:400],
                        flush=True,
                    )
                    await asyncio.sleep(5 * (attempt + 1))
            if env is None:  # abstain: an unstarted episode is not a failed episode
                if dump is not None:
                    dump.write(
                        json.dumps(
                            {
                                "session": task.session_id,
                                "reward": None,
                                "reason": "infra:env_start",
                                "termination": "abstained",
                            }
                        )
                        + "\n"
                    )
                    dump.flush()
                return None
            try:
                out = await loop.run_episode(task, client=client, env=env, budget=budget)
                report = await env.verify()
            except (
                EnvInfraError
            ) as exc:  # e.g. the fresh verifier container never came up: abstain, never 0
                print(
                    f"[eval] {task.session_id}: infra during episode/verify: {exc}"[:400],
                    flush=True,
                )
                if dump is not None:
                    dump.write(
                        json.dumps(
                            {
                                "session": task.session_id,
                                "reward": None,
                                "reason": "infra:episode",
                                "termination": "abstained",
                            }
                        )
                        + "\n"
                    )
                    dump.flush()
                return None
            finally:
                try:
                    await env.close()
                except EnvInfraError as close_exc:
                    print(f"[eval] {task.session_id}: close failed: {close_exc}"[:300], flush=True)
            out = replace(out, metadata={**out.metadata, **report})
            verdict = await reward.score(task, out)
            if dump is not None:
                text = tok.decode([i for turn in out.trajectory_turns for i in turn.token_ids])
                dump.write(json.dumps({
                    "session": task.session_id, "reward": verdict.value, "reason": verdict.reason,
                    "termination": str(out.termination), "report": dict(report), "transcript": text,
                }) + "\n")  # fmt: skip
                dump.flush()
            return verdict.value

    todo = [(t, k) for t in tasks for k in range(a.samples) if f"{t['uid']}#{k}" not in done]
    res = list(done.values()) + list(await asyncio.gather(*(one(t, k) for t, k in todo)))
    if dump is not None:
        dump.close()
    vals = [v for v in res if v is not None]
    return {
        "model": a.model, "tasks": len(tasks), "samples": a.samples, "measured": len(vals),
        "abstained": len(res) - len(vals), "mean": statistics.fmean(vals) if vals else None,
        "resolved": sum(v == 1.0 for v in vals), "parser": a.parser, "tools": a.tools,
    }  # fmt: skip


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--model", required=True, help="checkpoint dir (for the tokenizer)")
    p.add_argument("--base-url", required=True, help="the vLLM server serving the checkpoint")
    p.add_argument("--tasks", required=True, help="held-out task JSONL")
    p.add_argument("--step-limit", type=int, default=20, help="max model turns")
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--samples", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=8000, help="per model turn")
    p.add_argument("--total-tokens", type=int, default=16000, help="per episode")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--parser", choices=["qwen_xml", "hermes_json"], default="qwen_xml")
    p.add_argument(
        "--tools",
        choices=["default", "default_edit"],
        default="default",
        help="tool set: bash+submit, or the same plus the str_replace file-edit tool",
    )
    p.add_argument(
        "--partial-credit",
        action="store_true",
        help="score the fraction of fail_to_pass tests passing",
    )
    p.add_argument(
        "--backend",
        choices=["enroot_task", "harbor_task"],
        default="enroot_task",
        help="harbor_task for Harbor-format tasks (make_harbor_tasks.py)",
    )
    p.add_argument("--dump", default=None, help="write per-episode transcripts here (JSONL)")
    p.add_argument(
        "--resume", action="store_true",
        help="keep the measured episodes already in --dump and run only the rest (after an "
        "engine hang, restart the server and re-run with --resume)",
    )  # fmt: skip
    result = asyncio.run(evaluate(p.parse_args()))
    print(json.dumps(result))
    if not result["measured"]:  # nothing measured is UNMEASURED, never a clean exit
        sys.exit(95)


if __name__ == "__main__":
    main()
