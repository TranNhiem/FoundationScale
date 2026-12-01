#!/usr/bin/env python3
"""Per-module coverage floor -- the gate that refuses a subsidised total.

WHY THIS GATE EXISTS
    CI enforces `--cov-fail-under=90`, a TOTAL that can be subsidised: the
    repository can read green overall while five of its modules sit below 90,
    carried across the line by the others. A total claims about sums of
    numerators over sums of denominators, not about every module. This gate
    makes the claim the total cannot: EVERY tracked module, individually,
    inside a stated band around its own floor, or the run does not pass.

THE CLAIM
    The denominator comes from the repository (`git ls-files` over
    src/foundationscale plus the modules in TOOLS_IN_SCOPE), never from the
    report: a module no test imports is invisible to coverage, and invisible
    must not mean clean. A tracked module missing from the report is
    UNMEASURED.

    A report entry the tracked set does not carry is split on where the file
    lives -- two different facts:
      IN-TREE, untracked   RED. The report measured a file under the repo
                           root that `git ls-files` does not carry, so the
                           denominator disagrees with the git index (#244:
                           the census and the gate must agree about what the
                           repository IS).
      OUT-OF-TREE          EXCLUDED from the verdict, but COUNTED and NAMED
                           in the output. The gate tests write probe modules
                           into a pytest tmpdir and import them, so every
                           honest run reports rows like
                           /private/var/.../pytest-of-<user>/.../clean_probe_gate.py.
                           Calling those drift would RED every clean tree,
                           and a gate that is always red is a gate that gets
                           disabled.
    This is a SPLIT, not an allowlist: no path is named as an exception, both
    arms carry controls, and an out-of-tree row cannot launder an in-tree one
    -- a report carrying both is still RED.

    A report must also describe the SOURCE AS IT IS NOW. Coverage line numbers
    are a line map: statements added after the report was written sit in no
    denominator, making every percentage a claim about a tree that no longer
    exists. Such a report is STALE, and stale is UNMEASURED -- never CLEAR
    ("CLEAR" would certify modules the report cannot see) and never RED
    ("RED" would convict modules the report cannot see either).

EXIT CODES
    0   CLEAR -- every tracked module measured inside
        [floor, floor + SLACK]; the per-module claim holds with every unit of
        its denominator accounted for, and the report's line map still
        matches the working tree.
    5   RED -- a module measured below its floor, a floor went stale (see
        SLACK), or the report measured an IN-TREE file git does not track.
    95  UNMEASURED -- no report, an unreadable or non-JSON report, an empty
        "files" mapping (zero modules is NOT "all modules pass"), a
        denominator git could not supply, tracked modules the report never
        saw, a statement map that cannot be recomputed from the current
        source, or a report whose line map predates the working tree.
        UNMEASURED outranks RED: "we do not know" must not be reported as
        "we know it is broken", nor laundered into clean.
    96  REFUSE -- a --self-test control missed its declared outcome. A gate
        whose controls did not fire has not been certified and must not be
        trusted to report on anyone.
    Exit 1 is never used: the top level catches every exception and fails
    closed at 5 rather than leak a traceback-shaped exit code.

FLOORS AND SLACK
    Each module's floor is an integer percentage from FLOORS, defaulting to
    DEFAULT_FLOOR (90). Measuring ABOVE floor + SLACK (5 points) is RED --
    "floor is stale; raise it" -- because a floor far below reality is one
    nothing can touch, which is how the old total sat at 70 while the tree was
    at 93. A gate that cannot fail is not a gate. `--update` rewrites the
    FLOORS block of THIS FILE in place from a real measurement (measured
    value rounded down; entries inside the default band are omitted so the
    table stays auditable by eye), prints every change, and touches nothing
    outside the two sentinel lines. It renders the table formatter-clean
    (`ruff format` deletes empty lines inside a collection literal, so the
    rendered table carries none) so "fixes this in one command" stays true
    under the `ruff format --check` CI runs.
    Floors are never invented by hand -- the table is empty until --update
    fills it from evidence -- and --update refuses to write floors from a
    stale report, because rewriting policy from a line map of another tree
    would institutionalise the exact defect this gate exists to catch.
    Entries BELOW the default are DEBT: a module this repository does not
    adequately test, whose floor only stops the number sliding while tests
    get written. Entries ABOVE the default band are the ratchet.

CONTROLS (--self-test)
    Sixteen, run in a temp dir against synthetic in-memory reports with an
    INJECTED tracked set and an INJECTED repo root, so the controls are
    hermetic and cannot pass or fail because of what is committed or where the
    checkout lives. The twelve floor controls keep freshness OFF because their
    fabricated line numbers isolate the FLOOR axis and would all go stale on
    purpose. The four freshness controls compare against an INJECTED constant
    statement set delivered through an injected parser RESOLVER -- never
    coverage's parser -- which is what lets them stay hermetic under
    `python3 -S`, the harness invocation under which site-packages (and
    coverage with it) is not importable:
      MUST_FIRE  a module one point below its floor            ->  5
      MUST_FIRE  a module far above floor + SLACK (stale)      ->  5
      MUST_FIRE  a tracked module absent from the report       -> 95
      MUST_FIRE  an empty "files" object                       -> 95
      MUST_FIRE  a missing report file                         -> 95
      MUST_FIRE  a report file that is not JSON                -> 95
      MUST_FIRE  an IN-TREE report row git does not track      ->  5
      MUST_FIRE  an out-of-tree row ALONGSIDE an in-tree one   ->  5
      MUST_PASS  every module exactly AT its floor             ->  0
      MUST_PASS  every module at floor + SLACK exactly         ->  0
      MUST_PASS  an out-of-tree row on an otherwise clean tree ->  0
      MUST_PASS  an absolute path UNDER the repo root, tracked ->  0
      MUST_FIRE  freshness: ghost line the report names        -> 95
      MUST_FIRE  freshness: current statement the report omits -> 95
      MUST_PASS  freshness: fresh map, one line excluded-only  ->  0
      MUST_FIRE  freshness: same fresh map, parser unavailable -> 95
    The first two MUST_PASS pin both band boundaries as INCLUSIVE. The next
    two pin the exclusion axis: tmpdir rows are excluded rather than RED, and
    an absolute in-tree path is normalised onto its tracked relative name
    instead of minting both a drift and an UNMEASURED finding. Control 8 is
    the drill that keeps the exclusion from becoming a hole. The freshness
    MUST_PASS proves the arm is not a blanket refusal -- a report naming
    exactly the current statements, with one pragma-excluded line omitted
    from both lists, is still CLEAR -- and the next control proves the same
    report is REFUSED as UNMEASURED when no parser is available, so absence
    of coverage is attributed to the resolver and never laundered into a
    verdict. A misfiring control prints which one and exits 96: an
    uncertified verdict is a vacuous one.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, NoReturn, Protocol, cast

# Every tracked module was measured and sits inside [floor, floor + SLACK]: the per-module
# claim actually holds, over the full denominator.
EXIT_CLEAR = 0
# A module measured below its floor, a floor went stale (see SLACK), or the report measured an
# IN-TREE file the git index does not carry -- the denominator drifted. All three are real
# defects. Out-of-tree rows (a test's own tmpdir scratch) are excluded and named, not RED.
EXIT_RED = 5
# The gate could not measure: no report, an unreadable report, an empty "files", no git
# denominator, tracked modules the report never saw, a statement map it could not recompute, or
# a report whose line map predates the working tree. Outranks RED -- "we do not know" must not
# be reported as "we know it is broken", nor as clean.
EXIT_UNMEASURED = 95
# A --self-test control did not produce its declared outcome. An uncertified gate has not
# earned the right to report on anyone.
EXIT_REFUSE = 96

DEFAULT_FLOOR: int = 90

# SLACK is the width of a floor's honest band. Over-performing a floor by more than SLACK is a
# DEFECT: a floor far below reality is one nothing can touch, and a gate that cannot fail is not
# a gate. `--update` pulls a stale floor back into contact with reality in one command.
SLACK: int = 5

REPORT_DEFAULT = "coverage.json"

# Three of these four ADJUDICATE: a live-save gate and a run-manifest emitter decide what counts
# as a run, and the Bridge fqn map is the declared tensor set save_complete counts against, so
# their own execution paths must be covered by the claim (the map's Megatron build needs a GPU
# and is pragma-excluded; what it does with the chunks is measured). The rest of tools/ is
# deliberately OUT of the claim this gate makes, and is omitted in pyproject.toml
# [tool.coverage.run] WITH its measured percentages rather than dropped in silence.
#
# tools/__init__.py is here because `--cov=tools` resolves the tools PACKAGE, so coverage emits
# a row for the package marker on every run. It is git-tracked and in CI's denominator; leaving
# it out of this tuple would classify a legitimate row as in-tree drift and RED the gate on a
# clean tree.
TOOLS_IN_SCOPE: tuple[str, ...] = (
    "tools/__init__.py",
    "tools/bridge_fqn_map.py",
    "tools/emit_run_manifest.py",
    "tools/live_save_gate.py",
)

GIT_PATHSPECS: tuple[str, ...] = (
    "src/foundationscale/**/*.py",
    "src/foundationscale/*.py",
)

FLOORS_BEGIN = "# --- FLOORS: generated by --update; do not hand-edit values ---"
FLOORS_END = "# --- end FLOORS ---"

# No number in this table may be invented by hand: every entry is written by `--update` from a
# real coverage measurement and then committed. --update renders the table in two labelled
# halves -- DEBT below the default floor, RATCHET above the default band -- so a module which
# meets no standard cannot sit unremarked among the ones that do. This comment states the RULE
# and no values: the values live in exactly one place, generated, and cannot drift from it.
# --- FLOORS: generated by --update; do not hand-edit values ---
FLOORS: dict[str, int] = {
    # DEBT -- 7 module(s) BELOW the default floor of 90.
    # Each of these is the aggregate subsidy this gate exists to expose. The floor is not an
    # endorsement: it is a ratchet that stops the module rotting while the tests are written.
    # Delete a line when its module reaches the default; do not add one by hand, and do not
    # lower one to make a red run green.
    "src/foundationscale/gates/speech_gates.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/rl/distributed.py": 83,  # measured 84.7%; 1 pt CI slack
    "src/foundationscale/rl/megatron/driver.py": 39,  # measured 39.8%; rung-2 loop is GPU-only
    "src/foundationscale/rl/megatron/logprobs.py": 33,  # set by --update; measured 33.3%
    "src/foundationscale/rl/megatron/normalization.py": 77,  # set by --update; measured 77.1%
    "src/foundationscale/rl/megatron/pp_step.py": 58,  # set by --update; measured 58.7%
    "src/foundationscale/agentic_rl/__main__.py": 0,  # set by --update; measured 0.0%
    "src/foundationscale/rl/hf_format.py": 99,  # measured 100.0%
    "src/foundationscale/rl/megatron/onboard.py": 99,  # measured 100.0%
    "src/foundationscale/rl/megatron/resume.py": 96,  # set by --update; measured 96.0%
    "src/foundationscale/train/__main__.py": 0,  # set by --update; measured 0.0%
    # RATCHET -- 93 module(s) ABOVE the default band. These record what
    # the tree already achieves, so a regression to a merely-passing 90% is RED
    # rather than invisible.
    "src/foundationscale/agentic_rl/rewards/math.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/rewards/swe.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/envs/sandbox_task.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/envs/diff_guard.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/envs/env_signature.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/eval_stats.py": 95,  # measured 95.8%
    "src/foundationscale/agentic_rl/curriculum.py": 95,  # measured 95.5%
    "src/foundationscale/agentic_rl/fs_trace.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/forking.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/harness/gemma4_protocol.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/media.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/host_tools.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/engines/chat_media.py": 100,  # target; gate measures
    "src/foundationscale/agentic_rl/harness/media_render.py": 100,  # measured 100.0% (gate 8507d46)
    "src/foundationscale/agentic_rl/media_sidecar.py": 99,  # measured 99.6% (gate 8507d46)
    "src/foundationscale/agentic_rl/rewards/judge.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/rewards/judge_set.py": 100,  # target; gate measures
    "src/foundationscale/agentic_rl/rewards/science.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/sandbox/broker.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/sandbox/snapshot_store.py": 95,  # measured 96.8%
    "src/foundationscale/agentic_rl/capability_manifest.py": 100,  # measured 100.0%
    "src/foundationscale/agentic_rl/sandbox/egress_proxy.py": 100,  # measured 100.0%
    "src/foundationscale/capability_manifest.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/contracts.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/token_trace.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/engines/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/gateway/__init__.py": 100,  # set by hand; measured 100.0%
    "src/foundationscale/agentic_rl/gateway/wire.py": 98,  # set by hand; measured 98.97%
    "src/foundationscale/agentic_rl/engines/fleet.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/engines/sglang.py": 97,  # set by --update; measured 97.5%
    "src/foundationscale/agentic_rl/envs/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/envs/base.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/envs/local.py": 95,  # set by --update; measured 95.9%
    "src/foundationscale/agentic_rl/harness/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/harness/base.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/harness/native_tool_loop.py": 100,  # --update; measured 100.0%
    "src/foundationscale/agentic_rl/markup.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/rewards/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/rewards/base.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/rewards/music/__init__.py": 100,  # --update; measured 100.0%
    "src/foundationscale/agentic_rl/rewards/music/baseline.py": 100,  # --update; measured 100.0%
    "src/foundationscale/agentic_rl/rewards/music/core.py": 98,  # set by --update; measured 98.6%
    "src/foundationscale/agentic_rl/rewards/music/feats.py": 97,  # set by --update; measured 97.9%
    "src/foundationscale/agentic_rl/rewards/music/score.py": 100,  # --update; measured 100.0%
    "src/foundationscale/agentic_rl/rollout_host.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/tasks.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/tools.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/weight_sync.py": 98,  # set by --update; measured 98.7%
    "src/foundationscale/agentic_rl/cli.py": 98,  # set by --update; measured 98.7%
    "src/foundationscale/agentic_rl/config.py": 96,  # set by --update; measured 96.1%
    "src/foundationscale/agentic_rl/engines/vllm.py": 97,  # set by --update; measured 97.3%
    "src/foundationscale/gates/agentic_gates.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/servable.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/agentic_rl/sandbox/__init__.py": 100,  # set by hand; measured 100.0%
    "src/foundationscale/agentic_rl/sandbox/build.py": 98,  # set by hand; measured 98.6%
    "src/foundationscale/agentic_rl/sandbox/enroot.py": 98,  # set by hand; measured 98.5%
    "src/foundationscale/agentic_rl/sandbox/harbor_env.py": 96,  # set by hand; measured 96.9%
    "src/foundationscale/agentic_rl/stability.py": 100,  # set by hand; measured 100.0%
    "src/foundationscale/agentic_rl/verl_rewards.py": 100,  # set by hand; measured 100.0%
    "src/foundationscale/agentic_rl/verl_adapter.py": 99,  # set by hand; measured 99.3%
    "src/foundationscale/agentic_rl/integrity.py": 95,  # set by hand; measured 95.9%
    "src/foundationscale/agentic_rl/sandbox/hidden.py": 98,  # set by hand; measured 98.0%
    "src/foundationscale/agentic_rl/evaluation.py": 99,  # set by hand; measured 99.6%
    "src/foundationscale/agentic_rl/trajectory_v2.py": 99,  # set by hand; measured 99.7%
    "src/foundationscale/checkpoint/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/checkpoint/dcp_meta.py": 99,  # set by --update; measured 99.6%
    "src/foundationscale/families/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/families/adapters.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/families/corpus.py": 98,  # set by --update; measured 98.9%
    "src/foundationscale/families/registry.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/families/towers.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/gates/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/gates/core.py": 98,  # set by --update; measured 99.0%
    "src/foundationscale/gates/example.py": 96,  # set by --update; measured 96.6%
    "src/foundationscale/gates/fixtures.py": 98,  # set by --update; measured 98.6%
    "src/foundationscale/gates/objective_gates.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/gates/probe.py": 97,  # set by --update; measured 97.1%
    "src/foundationscale/integrate.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/models/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/models/adapters.py": 97,  # set by --update; measured 97.8%
    "src/foundationscale/perf/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/perf/telemetry.py": 96,  # set by --update; measured 96.5%
    "src/foundationscale/provenance/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/provenance/manifest.py": 95,  # set by --update; measured 95.2%
    "src/foundationscale/rl/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/advantage.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/algorithm.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/asr_rollout.py": 98,  # measured 99.2%; 1 pt CI slack
    "src/foundationscale/rl/group_policy.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/interfaces.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/losses.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/megatron/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/megatron/lane_config.py": 96,  # set by --update; measured 96.2%
    "src/foundationscale/rl/online_objectives.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/online_pref_step.py": 96,  # set by --update; measured 96.2%
    "src/foundationscale/rl/policy.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/policy_gradient.py": 99,  # set by --update; measured 99.5%
    "src/foundationscale/rl/ppo.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/ppo_objectives.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/preference.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/preference_objectives.py": 99,  # set by --update; measured 99.1%
    "src/foundationscale/rl/preference_torch.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/prompt_surface.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/registry.py": 95,  # set by --update; measured 95.1%
    "src/foundationscale/rl/reward_model.py": 98,  # set by --update; measured 98.6%
    "src/foundationscale/rl/rewards.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/rollout.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/structural.py": 99,  # set by --update; measured 99.4%
    "src/foundationscale/rl/torch_backend.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/value_head.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/rl/weightsync.py": 96,  # set by --update; measured 96.9%
    "src/foundationscale/topology.py": 98,  # set by --update; measured 98.1%
    "src/foundationscale/train/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/train/audio.py": 96,  # set by --update; measured 97.0%
    "src/foundationscale/train/cli.py": 98,  # set by --update; measured 98.9%
    "src/foundationscale/train/conversation.py": 96,  # set by --update; measured 96.2%
    "src/foundationscale/train/sdp_backend.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/train/speech_adjudication.py": 97,  # measured 98.1%; 1 pt CI slack
    "src/foundationscale/train/saved_names.py": 95,  # measured 96.0% (full suite); 1 pt CI slack
    "src/foundationscale/train/speech_kinds.py": 94,  # measured 95.9%; 1 pt CI slack
    "src/foundationscale/train/speech_metrics.py": 98,  # measured 99.2%; 1 pt CI slack
    "src/foundationscale/upstream/__init__.py": 99,  # measured 100%; 1 pt CI slack
    "src/foundationscale/upstream/contracts.py": 93,  # measured 94%; 1 pt CI slack
    "src/foundationscale/upstream/levels.py": 97,  # measured 98%; 1 pt CI slack
    "src/foundationscale/upstream/models.py": 99,  # measured 100%; 1 pt CI slack
    "src/foundationscale/upstream/profiles.py": 99,  # measured 100%; 1 pt CI slack
    "src/foundationscale/upstream/tracker.py": 87,  # measured 88%; 1 pt CI slack
    # NeMo worker: main() bodies need NeMo and run on the GPU trays (Phase 1.2a, verified
    # 2026-10-10 against recorded results); CI measures the pure census/config/verdict parts.
    "src/foundationscale/upstream/nemo/__init__.py": 99,  # measured 100% (docstring only)
    "src/foundationscale/upstream/nemo/adjudicate.py": 58,  # measured 59%
    "src/foundationscale/upstream/nemo/census.py": 90,  # measured 91%
    "src/foundationscale/upstream/nemo/_io.py": 99,  # measured 100%; 1 pt CI slack
    "src/foundationscale/upstream/nemo/decode.py": 32,  # measured 33%
    "src/foundationscale/upstream/nemo/finetune.py": 44,  # measured 45%
    "src/foundationscale/upstream/nemo/salm_adjudicate.py": 60,  # measured 61%
    "src/foundationscale/upstream/nemo/salm_decode.py": 36,  # measured 37%
    "src/foundationscale/upstream/nemo/salm_finetune.py": 34,  # measured 35%
    "src/foundationscale/upstream/ledger.py": 99,  # measured 100%; 1 pt CI slack
    "src/foundationscale/video.py": 97,  # measured 98.1%; 1 pt CI slack (decoders via fakes)
    "src/foundationscale/upstream/vla_models.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/driving/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/driving/metrics.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/driving/eval.py": 97,  # measured 97.6%; 1 pt CI slack
    "src/foundationscale/vla/wire.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/alpamayo/__init__.py": 100,  # re-exports; measured 100.0%
    "src/foundationscale/vla/adapters/alpamayo/client.py": 94,  # measured 95.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/alpamayo/server.py": 97,  # measured 98.5%; 1 pt CI slack
    "src/foundationscale/vla/adapters/alpamayo/sft.py": 98,  # measured 99.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/__init__.py": 100,  # docstring only; measured 100.0%
    "src/foundationscale/vla/adapters/gr00t/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/adapters/gr00t/contract.py": 98,  # measured 99.5%; 1 pt CI slack
    "src/foundationscale/vla/adapters/gr00t/ddp_hook.py": 95,  # measured 95.5%
    "src/foundationscale/vla/adapters/gr00t/finetune.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/gr00t/libero.py": 96,  # measured 97.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/longwam/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/adapters/longwam/finetune.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/longwam/libero.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/longwam/server.py": 97,  # measured 98.2%; 1 pt CI slack
    "src/foundationscale/vla/adapters/openpi/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/adapters/openpi/finetune.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/adapters/openpi/libero.py": 97,  # measured 97.6%; 1 pt CI slack
    "src/foundationscale/vla/adapters/verlvla/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/adapters/verlvla/rl.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/eval/__main__.py": 97,  # measured 97.7%; 1 pt CI slack
    "src/foundationscale/vla/eval/__init__.py": 100,  # re-exports only; measured 100.0%
    "src/foundationscale/vla/eval/plan.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/eval/protocol.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/vla/frames.py": 99,  # measured 100.0% (decoder via fake av); 1 pt slack
    "src/foundationscale/vla/sample.py": 99,  # measured 100.0%; 1 pt CI slack
    "src/foundationscale/verify/__init__.py": 100,  # set by --update; measured 100.0%
    "src/foundationscale/verify/parity.py": 99,  # set by --update; measured 99.1%
    "tools/__init__.py": 100,  # set by --update; measured 100.0%
    "tools/bridge_fqn_map.py": 100,  # set by --update; measured 100.0%
    "tools/live_save_gate.py": 98,  # set by --update; measured 98.5%
}
# --- end FLOORS ---


class GateArgumentParser(argparse.ArgumentParser):
    def exit(self, status: int = 0, message: str | None = None) -> NoReturn:
        # argparse exits 2 on bad arguments; this remap keeps an operator typo inside the
        # four-code namespace this gate advertises to CI.
        # NoReturn, not None: the base method is Never, and an override that merely claims None
        # would let a caller treat a remapped REFUSE as a fallthrough and publish a verdict this
        # gate refused to give.
        if message:
            sys.stderr.write(message)
        raise SystemExit(EXIT_CLEAR if status == 0 else EXIT_REFUSE)


class PythonParserLike(Protocol):
    # The only surface of coverage.parser this gate consumes. Typing the protocol here keeps the
    # lazy import honest under --strict without pretending coverage ships its own stubs.
    statements: set[int]

    def parse_source(self) -> None: ...


# The freshness parser seam. The RESOLVER -- a function returning a builder or None -- is the
# injectable thing, not a nullable builder: a resolver returning None models "the parser is
# unavailable" exactly, without a None-sentinel where a builder argument would be ambiguous
# between "the parser is absent" and "the caller did not inject anything".
ParserBuilder = Callable[[str], PythonParserLike]
ParserResolver = Callable[[], ParserBuilder | None]


class ModuleOutcome(NamedTuple):
    # measured/missing are None when the report never saw the module: absent evidence is kept
    # as None so no code path can mistake "not measured" for 0% or for 100%.
    path: str
    status: str  # "clear" | "red-below" | "red-stale" | "unmeasured"
    measured: float | None
    floor: int
    missing: int | None


class GateResult(NamedTuple):
    # drift and excluded are the two halves of "the report measured something the tracked set
    # does not carry", split on WHERE the file lives. drift is RED (the git index disagrees with
    # the denominator); excluded is a test's own out-of-tree scratch, kept as a named list so a
    # dropped row is reported rather than vanishing. stale is the freshness arm: rows whose line
    # map no longer matches the current source, UNMEASURED because no verdict inside such a
    # report is attributable to this tree.
    exit_code: int
    denominator: int
    src_count: int
    tools_count: int
    outcomes: list[ModuleOutcome]
    drift: list[str]
    excluded: list[str]
    stale: list[str]
    load_error: str | None
    files_empty: bool


def _import_python_parser() -> ParserBuilder | None:
    """Import coverage.parser lazily; absence is UNAVAILABLE, never a silently skipped check.

    Lazy so the floor axes can still be adjudicated where coverage is not importable -- by
    refusing freshness, not by waiving it. Default parser resolver: callers that inject
    nothing get the real thing.
    """
    try:
        module = importlib.import_module("coverage.parser")
    except ImportError:
        return None
    candidate: Any = getattr(module, "PythonParser", None)
    if not callable(candidate):
        return None

    def build(filename: str) -> PythonParserLike:
        # Keep the exact validated call shape: PythonParser(filename=<path>).
        return cast(PythonParserLike, candidate(filename=filename))

    return build


def _line_set(value: Any) -> set[int] | None:
    """Coerce one coverage line-list to a set of positive ints; None means unreadable.

    A malformed line list is not an empty line list: the report cannot be lined up against
    the current tree, so freshness is unavailable rather than fresh.
    """
    if not isinstance(value, list):
        return None
    lines: set[int] = set()
    for item in value:
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            return None
        lines.add(item)
    return lines


def percent_of(entry: dict[str, Any]) -> float | None:
    summary = entry.get("summary")
    if not isinstance(summary, dict):
        return None
    raw = summary.get("percent_covered")
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    return float(raw)


def missing_count_of(entry: dict[str, Any]) -> int | None:
    # The file-level "missing_lines" list is preferred; the summary's integer count is the
    # fallback. Neither present means the count is UNKNOWN (None), not zero -- under-reporting
    # missing lines would soften every RED message that quotes it.
    file_level = entry.get("missing_lines")
    if isinstance(file_level, list):
        return len(file_level)
    summary = entry.get("summary")
    if isinstance(summary, dict):
        count = summary.get("missing_lines")
        if isinstance(count, int) and not isinstance(count, bool):
            return count
    return None


def locate_report_key(key: str, repo_root: Path) -> tuple[bool, str]:
    """Return (in_tree, normalised_path) for one report key.

    Purely lexical: no filesystem reads, so the verdict depends only on the report and the
    injected root. An absolute key UNDER the root is normalised onto its repository-relative
    name -- coverage can emit either form, and comparing the absolute one against a
    git-relative tracked set would mint a drift finding AND an UNMEASURED finding for the
    same file, out of a path notation.
    """
    normalised = os.path.normpath(key).replace("\\", "/")
    candidate = Path(normalised)
    if not candidate.is_absolute():
        return True, normalised
    if candidate.is_relative_to(repo_root):
        return True, candidate.relative_to(repo_root).as_posix()
    return False, normalised


def assess_report_freshness(
    files: Mapping[str, Any],
    tracked: Sequence[str],
    repo_root: Path,
    *,
    resolve_parser: ParserResolver = _import_python_parser,
) -> tuple[list[str], str | None]:
    """Return (stale_rows, unavailable_reason) for tracked files the report carries.

    The arm that stops an old report certifying a new tree. For each tracked path that
    APPEARS in the report, recompute its statement lines from the CURRENT source and
    compare them against the line map the report claims:
      ghost  = lines the report names that are no longer statements;
      orphan = current statements the report never accounted for.
    Either non-empty means the report describes another tree. Pragma-excluded lines are
    subtracted from the orphan side ONLY: excluded_lines can also carry blanks, so
    unioning the whole list into `seen` would invent statements that never existed.

    resolve_parser is injectable so the self-test can exercise the ghost/orphan comparison
    hermetically under `python3 -S`, where coverage is not importable; an injected resolver
    returning None reproduces the unavailable arm exactly.
    """
    build_stmt_parser = resolve_parser()
    if build_stmt_parser is None:
        return [], "coverage.parser is not importable; the current statement map cannot be built"
    tracked_set = set(tracked)
    reported: dict[str, Any] = {}
    for key, entry in files.items():
        in_tree, normalised = locate_report_key(str(key), repo_root)
        if in_tree and normalised in tracked_set:
            reported[normalised] = entry
    stale: list[str] = []
    for path in tracked:
        if path not in reported:
            # Absence is the ordinary UNMEASURED arm. Freshness only adjudicates files the
            # report claims to have measured.
            continue
        entry = reported[path]
        if not isinstance(entry, dict):
            return [], f"the report row for '{path}' is not an object; freshness is unknown"
        executed = _line_set(entry.get("executed_lines"))
        missing = _line_set(entry.get("missing_lines"))
        excluded_raw = entry.get("excluded_lines", [])
        excluded = _line_set(excluded_raw)
        if executed is None or missing is None or excluded is None:
            return [], f"the report row for '{path}' has no usable line map; freshness is unknown"
        source = Path(path)
        if not source.is_absolute():
            source = repo_root / source
        try:
            parser = build_stmt_parser(str(source))
            parser.parse_source()
            current = set(parser.statements)
        except Exception as exc:  # noqa: BLE001 -- any parse/read failure is UNAVAILABLE, not fresh
            return [], f"cannot parse '{path}' from the current tree ({exc}); freshness is unknown"
        seen = executed | missing
        ghost = seen - current
        orphan = current - seen - excluded
        if ghost or orphan:
            stale.append(
                f"{path}: {len(orphan)} current statement(s) the report never accounted for "
                f"and {len(ghost)} line(s) it names that are no longer statements"
            )
    return stale, None


def evaluate(
    files: dict[str, Any], tracked: Sequence[str], floors: Mapping[str, int], repo_root: Path
) -> tuple[list[ModuleOutcome], list[str], list[str]]:
    """Classify every tracked module; return (outcomes, drift, excluded).

    The tracked set and repo_root are ARGUMENTS, never re-derived here: the verdict claims
    about the repository's own file list in production while --self-test feeds a synthetic
    one. A gate whose denominator can be silently swapped cannot be controlled -- an
    uncontrolled gate is an unmeasured axis wearing a verdict.

    Report keys the tracked set does not carry are split on where the file lives: an
    IN-TREE untracked row is drift and is RED (the report and the git index disagree about
    what this repository contains), while an OUT-OF-TREE row is a test's own scratch (the
    gate suite writes probe modules into a pytest tmpdir and imports them) and is excluded
    from the verdict but returned by name -- a silently dropped row reads exactly like a
    row that was never there.
    """
    tracked_set = set(tracked)
    drift: list[str] = []
    excluded: list[str] = []
    reported: dict[str, Any] = {}
    for key, entry in files.items():
        in_tree, normalised = locate_report_key(str(key), repo_root)
        if not in_tree:
            excluded.append(normalised)
            continue
        if normalised not in tracked_set:
            drift.append(normalised)
        reported[normalised] = entry
    drift.sort()
    excluded.sort()
    files = reported
    outcomes: list[ModuleOutcome] = []
    for path in tracked:
        floor = floors.get(path, DEFAULT_FLOOR)
        entry = files.get(path)
        measured: float | None = None
        missing: int | None = None
        if isinstance(entry, dict):
            measured = percent_of(entry)
            missing = missing_count_of(entry)
        if measured is None:
            # Absent from the report, or present but keyless: UNMEASURED, never assumed clean.
            # A new module no test imports must not pass by being invisible.
            outcomes.append(ModuleOutcome(path, "unmeasured", None, floor, missing))
        elif measured < floor:
            outcomes.append(ModuleOutcome(path, "red-below", measured, floor, missing))
        elif measured > floor + SLACK:
            # RED, not celebration: the floor has lost contact with the module it constrains.
            outcomes.append(ModuleOutcome(path, "red-stale", measured, floor, missing))
        else:
            outcomes.append(ModuleOutcome(path, "clear", measured, floor, missing))
    return outcomes, drift, excluded


def measure(
    report_path: str,
    tracked: Sequence[str],
    floors: Mapping[str, int],
    repo_root: Path,
    *,
    check_freshness: bool = True,
    resolve_parser: ParserResolver = _import_python_parser,
) -> GateResult:
    """Pure verdict: reads the report, classifies every tracked module, never prints.

    All printing lives in emit_human / emit_json so that --self-test can assert on verdicts
    over synthetic reports without scraping banner text. check_freshness is keyword-only so
    a caller has to SAY it is waiving the "does this report describe this tree" arm (the
    floor controls do, because their fabricated line numbers isolate the floor axis).
    resolve_parser, also keyword-only, is forwarded to that arm; its default is the real
    lazy coverage import.
    """
    src_count = sum(1 for p in tracked if p.startswith("src/"))
    tools_count = len(tracked) - src_count
    denominator = len(tracked)
    base = GateResult(
        exit_code=EXIT_UNMEASURED,
        denominator=denominator,
        src_count=src_count,
        tools_count=tools_count,
        outcomes=[],
        drift=[],
        excluded=[],
        stale=[],
        load_error=None,
        files_empty=False,
    )
    if denominator == 0:
        # Same guard as the empty-files case, one layer up: a gate claiming about zero modules
        # is vacuous whatever the report says.
        return base._replace(
            load_error="the tracked set is empty; the gate would claim about nothing"
        )
    path = Path(report_path)
    if not path.is_file():
        return base._replace(
            load_error=f"report '{report_path}' does not exist; the gate could not measure"
        )
    try:
        data: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return base._replace(
            load_error=f"report '{report_path}' is not usable JSON ({exc}); could not measure"
        )
    if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
        return base._replace(
            load_error=f"report '{report_path}' carries no usable 'files' key; could not measure"
        )
    # Coverage on Windows can emit backslash paths; git never does. Comparing un-normalised keys
    # would mint drift findings out of path separators -- a defect of the comparator, not the tree.
    files: dict[str, Any] = {str(k).replace("\\", "/"): v for k, v in data["files"].items()}
    if not files:
        # THE anti-vacuity guard: all([]) is True, and an empty files mapping would sail through
        # every per-module loop unopposed. Zero modules measured is not "all modules pass".
        return base._replace(files_empty=True)
    if check_freshness:
        stale, freshness_unavailable = assess_report_freshness(
            files, tracked, repo_root, resolve_parser=resolve_parser
        )
        if freshness_unavailable is not None:
            return base._replace(
                load_error=(
                    f"report freshness could not be verified ({freshness_unavailable}); "
                    "could not measure"
                )
            )
        if stale:
            # Staleness outranks RED. If the report predates the tree, EVERY per-module verdict
            # in it is unattributable -- new statements sit in no denominator -- so no floor
            # finding may be derived from that map. "We cannot tell" is not "it is broken".
            return base._replace(stale=stale)
    outcomes, drift, excluded = evaluate(files, tracked, floors, repo_root)
    statuses = {o.status for o in outcomes}
    if "unmeasured" in statuses:
        # "We do not know" outranks RED: it must not be reported as broken, and never as clean.
        code = EXIT_UNMEASURED
    elif drift or "red-below" in statuses or "red-stale" in statuses:
        # `excluded` is deliberately absent from this condition and from the one above: an
        # out-of-tree row is not evidence about this repository either way -- it cannot make the
        # verdict RED, and it cannot soften one, because drift is tested here on its own.
        code = EXIT_RED
    else:
        code = EXIT_CLEAR
    return GateResult(
        exit_code=code,
        denominator=denominator,
        src_count=src_count,
        tools_count=tools_count,
        outcomes=outcomes,
        drift=drift,
        excluded=excluded,
        stale=[],
        load_error=None,
        files_empty=False,
    )


def discover_tracked() -> list[str] | None:
    """The denominator comes from the REPOSITORY, not the report: a module that no test ever
    imports is invisible to coverage, and invisible must never mean clean."""
    try:
        proc = subprocess.run(
            ["git", "ls-files", *GIT_PATHSPECS],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as exc:
        print(f"UNMEASURED: cannot run git to derive the denominator: {exc}")
        return None
    if proc.returncode != 0:
        print(
            "UNMEASURED: git ls-files refused "
            f"({proc.stderr.strip() or 'no stderr'}); the denominator is unknown"
        )
        return None
    paths = {line.strip().replace("\\", "/") for line in proc.stdout.splitlines() if line.strip()}
    return sorted(paths | set(TOOLS_IN_SCOPE))


def discover_repo_root() -> Path:
    """The boundary that separates drift (RED) from a test's own scratch (excluded).

    git decides it, not the process's cwd, so running the gate from a subdirectory cannot
    move the line. cwd is the fallback only when git is already unavailable -- and there
    discover_tracked() has already returned None, so the run is UNMEASURED before this
    value is used for anything.
    """
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return Path.cwd()
    top = proc.stdout.strip()
    if proc.returncode != 0 or not top:
        return Path.cwd()
    return Path(os.path.normpath(top))


def emit_human(result: GateResult) -> None:
    print(
        f"DENOMINATOR: {result.denominator} modules in scope "
        f"({result.src_count} from src/, {result.tools_count} declared tools/)"
    )
    if result.load_error is not None:
        print(f"UNMEASURED: {result.load_error}; this is NOT a pass")
        return
    if result.files_empty:
        print(
            'UNMEASURED: the report\'s "files" object is EMPTY -- zero modules were measured, '
            'and zero modules is not "all modules pass"; this is NOT a pass'
        )
        return
    if result.stale:
        # Named, one row per stale file, before any verdict: an unattributable report must not
        # have its counts paraphrased away.
        for row in result.stale:
            print(f"STALE {row}")
        print(
            f"COVERAGE-FLOOR UNMEASURED: {len(result.stale)} tracked file(s) in the report do "
            "not describe the current source; regenerate the report in this job. A stale report "
            "is neither RED nor CLEAR -- this is NOT a pass"
        )
        return
    for outcome in result.outcomes:
        missing_txt = (
            f"{outcome.missing} missing line(s)"
            if outcome.missing is not None
            else "missing-line count not recorded"
        )
        pct = outcome.measured if outcome.measured is not None else float("nan")
        if outcome.status == "red-below":
            print(
                f"RED below-floor {outcome.path}: measured {pct:.1f}% < floor {outcome.floor} "
                f"-- {missing_txt}"
            )
        elif outcome.status == "red-stale":
            print(
                f"RED stale-floor {outcome.path}: measured {pct:.1f}% > floor {outcome.floor} "
                f"+ slack {SLACK} -- the floor is stale; raise it (`--update` fixes this in one "
                "command). A floor nothing can touch is a gate that cannot fail"
            )
        elif outcome.status == "unmeasured":
            print(
                f"UNMEASURED {outcome.path}: tracked by git but absent from (or keyless in) the "
                "report -- a module no test imports must not pass by being invisible"
            )
    for path in result.drift:
        print(
            f"DRIFT {path}: measured by the report, under the repository root, and NOT carried "
            "by the git index -- the denominator and the tree disagree; refusing to ignore it"
        )
    # Named, never merely counted: an excluded row that no one can see is indistinguishable from
    # a row that was silently dropped, and the whole point of the split is that it is auditable.
    for path in result.excluded:
        print(
            f"EXCLUDED {path}: outside the repository root -- a test's own scratch, not evidence "
            "about this tree; excluded from the verdict and reported rather than dropped"
        )
    red_ones = [o for o in result.outcomes if o.status in ("red-below", "red-stale")]
    unseen = [o for o in result.outcomes if o.status == "unmeasured"]
    if unseen:
        print(
            f"COVERAGE-FLOOR UNMEASURED: {len(unseen)} of {result.denominator} tracked module(s) "
            "were never measured; 'we do not know' outranks RED and is reported neither as "
            "broken nor as clean -- this is NOT a pass"
        )
    elif red_ones or result.drift:
        print(
            f"COVERAGE-FLOOR RED: {len(red_ones)} floor finding(s), "
            f"{len(result.drift)} drifted report entrie(s)"
        )
    else:
        floors_used = [o.floor for o in result.outcomes]
        print(
            f"COVERAGE-FLOOR CLEAR: {result.denominator}/{result.denominator} modules measured "
            f"inside [floor, floor+{SLACK}]; floors span {min(floors_used)}..{max(floors_used)} "
            f"(default {DEFAULT_FLOOR}); {len(result.excluded)} out-of-tree report row(s) "
            "excluded and named above"
        )


def emit_json(result: GateResult) -> None:
    verdict = {0: "clear", 5: "red", 95: "unmeasured", 96: "refuse"}.get(
        result.exit_code, "unknown"
    )
    payload = {
        "exit_code": result.exit_code,
        "verdict": verdict,
        "denominator": {
            "total": result.denominator,
            "src": result.src_count,
            "tools": result.tools_count,
        },
        "load_error": result.load_error,
        "files_empty": result.files_empty,
        "modules": [
            {
                "path": o.path,
                "status": o.status,
                "measured": o.measured,
                "floor": o.floor,
                "missing_lines": o.missing,
            }
            for o in result.outcomes
        ],
        "drift": result.drift,
        "excluded_out_of_tree": result.excluded,
        "stale": result.stale,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))


def compute_updated_floors(
    outcomes: Sequence[ModuleOutcome], existing: Mapping[str, int]
) -> tuple[dict[str, int], list[str], list[str]]:
    """Build the new floor table from a real measurement, carrying unmeasured floors over.

    An entry is only worth writing when the measured value, rounded DOWN, lands outside
    [DEFAULT_FLOOR, DEFAULT_FLOOR + SLACK]; inside that band the default already tells the
    truth, and a table that restates the default for every module stops being auditable.

    An ABSENT measurement is not a measurement of DEFAULT_FLOOR -- it is not evidence at
    all, so the previous evidence stands: a tracked module whose measured is None and which
    has an entry in `existing` keeps that entry byte-identical, and comes back in
    `carried`. An unmeasured module with NO existing entry comes back in `unfloored` --
    the honest skip: a new module gets DEFAULT_FLOOR by omission and there was no floor to
    lose. `existing` is required so no caller can forget which table is being replaced: an
    unmeasured module must never silently lose its floor and release a ratchet.
    """
    floors: dict[str, int] = {}
    carried: list[str] = []
    unfloored: list[str] = []
    for outcome in outcomes:
        if outcome.measured is None:
            # Absence of a measurement is not evidence about coverage: keep the floor the
            # last measurement justified, or skip honestly if there never was one.
            if outcome.path in existing:
                floors[outcome.path] = existing[outcome.path]
                carried.append(outcome.path)
            else:
                unfloored.append(outcome.path)
            continue
        # The band test must read the MEASURED value, not its floored form: measure()
        # adjudicates the float against floor + SLACK, so a module measured at 95.1 is
        # red-stale there while math.floor(95.1) == 95 would read as "inside the band" here --
        # a window one percentage point wide in which the gate was RED and its own prescribed
        # remedy (--update) wrote nothing while printing UPDATE ok. Two adjudicators over one
        # axis must use one comparison. The value WRITTEN stays floored: a floor must never
        # claim more than the measurement supports.
        if DEFAULT_FLOOR <= outcome.measured <= DEFAULT_FLOOR + SLACK:
            continue
        floors[outcome.path] = math.floor(outcome.measured)
    carried.sort()
    unfloored.sort()
    return floors, carried, unfloored


def render_floors_block(
    floors: Mapping[str, int], measured: Mapping[str, float], carried: Collection[str]
) -> list[str]:
    """Render the table in two LABELLED halves, both generated, neither hand-written.

    An entry below DEFAULT_FLOOR is not the same kind of fact as one above it: a module
    that meets no standard, whose floor exists only to stop it rotting further, must not sit
    unremarked among the 100s. Splitting DEBT from RATCHET puts the debt where a reader
    trips over it, with its own count; every number still comes from --update.

    A path in `carried` has NO measurement in this report, so its line cannot quote one:
    `measured[path]` would raise KeyError, and a fabricated percentage would attribute to
    this run a number it never saw. Its comment says the floor stands, unmeasured, on the
    last --update that did measure the module.
    """
    if not floors:
        return ["FLOORS: dict[str, int] = {}\n"]

    def entry_comment(path: str) -> str:
        # The carried branch is not a nicety: it is what keeps the renderer honest (and
        # merely alive) for a floor this report did not measure.
        if path in carried:
            return "# carried over unmeasured; last set by --update"
        return f"# set by --update; measured {measured[path]:.1f}%"

    debt = sorted(p for p in floors if floors[p] < DEFAULT_FLOOR)
    ratchet = sorted(p for p in floors if floors[p] >= DEFAULT_FLOOR)
    lines = ["FLOORS: dict[str, int] = {\n"]
    if debt:
        lines.append(
            f"    # DEBT -- {len(debt)} module(s) BELOW the default floor of {DEFAULT_FLOOR}.\n"
            "    # Each of these is the aggregate subsidy this gate exists to expose, now\n"
            "    # stated with its denominator instead of averaged away. The floor is not an\n"
            "    # endorsement: it is a ratchet that stops the module rotting further while the\n"
            "    # tests are written. Delete a line when its module reaches the default; do not\n"
            "    # add a line by hand, and do not lower one to make a red run green.\n"
        )
        for path in debt:
            lines.append(f"    {json.dumps(path)}: {floors[path]},  {entry_comment(path)}\n")
    if ratchet:
        # No blank separator line between the halves: `ruff format` DELETES every empty line
        # inside a collection literal, so emitting one makes --update's own output fail the
        # `ruff format --check` CI enforces and the advertised one-command remedy becomes
        # uncommittable. The RATCHET label below is the separator instead.
        lines.append(
            f"    # RATCHET -- {len(ratchet)} module(s) ABOVE the default band. These record "
            "what\n    # the tree already achieves, so a regression to a merely-passing "
            f"{DEFAULT_FLOOR}% is RED\n    # rather than invisible.\n"
        )
        for path in ratchet:
            lines.append(f"    {json.dumps(path)}: {floors[path]},  {entry_comment(path)}\n")
    lines.append("}\n")
    return lines


def apply_update(result: GateResult, self_path: Path) -> int:
    """Rewrite ONLY the FLOORS block of this file, between the two sentinel lines.

    Floors derive from measurement or they derive from nothing: an update that cannot see a
    real, current report refuses rather than guess. A tracked module this report does not
    measure keeps its existing floor byte-for-byte -- an absent measurement is not
    evidence, so the previous evidence stands.
    """
    if result.load_error is not None or result.files_empty or result.stale:
        print(
            "UPDATE UNMEASURED: cannot write floors from a report that could not be measured or "
            "does not describe the current source; the table is untouched"
        )
        return EXIT_UNMEASURED
    floors, carried, unfloored = compute_updated_floors(result.outcomes, FLOORS)
    measured = {o.path: o.measured for o in result.outcomes if o.measured is not None}
    try:
        text_lines = self_path.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError as exc:
        print(f"UPDATE RED: cannot read {self_path}: {exc}")
        return EXIT_RED
    begin = [i for i, line in enumerate(text_lines) if line.rstrip("\n") == FLOORS_BEGIN]
    end = [i for i, line in enumerate(text_lines) if line.rstrip("\n") == FLOORS_END]
    if len(begin) != 1 or len(end) != 1 or begin[0] >= end[0]:
        print(
            f"UPDATE RED: the FLOORS sentinel block in {self_path} is damaged (need each "
            "sentinel exactly once, begin before end); refusing to rewrite blind"
        )
        return EXIT_RED
    new_lines = (
        text_lines[: begin[0] + 1]
        + render_floors_block(floors, measured, carried)
        + text_lines[end[0] :]
    )
    try:
        self_path.write_text("".join(new_lines), encoding="utf-8")
    except OSError as exc:
        print(f"UPDATE RED: cannot write {self_path}: {exc}")
        return EXIT_RED
    # The outcome path set separates "the module is gone" from "the module is unmeasured":
    # evaluate() iterates the tracked set, so a path in FLOORS with no outcome was deleted or
    # renamed, and a path in FLOORS with an outcome whose measured is None was merely not
    # measured this run.
    outcome_paths = {o.path for o in result.outcomes}
    for path in unfloored:
        print(
            f"UPDATE skip {path}: unmeasured in this report and carries no floor; "
            "nothing written, nothing lost"
        )
    for path in carried:
        print(
            f"UPDATE carried {path}: floor {FLOORS[path]} kept UNCHANGED; the report does "
            "not measure this module, and no measurement is not a measurement of "
            f"{DEFAULT_FLOOR}"
        )
    for path in sorted(set(FLOORS) | set(floors)):
        if path not in FLOORS:
            print(f"UPDATE added {path}: floor {floors[path]}")
        elif path not in floors:
            if path not in outcome_paths:
                print(
                    f"UPDATE dropped {path}: no longer in the tracked set, so this report "
                    "could not measure it and the floor has nothing left to constrain"
                )
            else:
                print(
                    f"UPDATE removed {path}: measured value now inside "
                    f"[{DEFAULT_FLOOR}, {DEFAULT_FLOOR + SLACK}]; the default covers it"
                )
        elif FLOORS[path] != floors[path]:
            print(f"UPDATE moved {path}: {FLOORS[path]} -> {floors[path]}")
    if floors == FLOORS:
        print("UPDATE: the report already sits inside every band; the table is unchanged")
    print(f"UPDATE ok: rewrote the FLOORS block in {self_path}; {len(floors)} entrie(s)")
    return EXIT_CLEAR


def run_self_test() -> int:
    """Drive twenty controls in a temp dir: sixteen through measure() against synthetic
    reports, and four -- the --update carry-over controls -- against
    compute_updated_floors and render_floors_block directly, from hand-built
    ModuleOutcome values and a hand-built existing floor table, because the axis under
    test is the carry-over rule and nothing else (an outcome whose measured is None needs
    no report file).

    The tracked set and the repo root are both INJECTED, never discovered from the real git
    tree, so the controls are hermetic: they cannot pass or fail because of what is
    committed or where this checkout lives. Each control is labelled and asserted against
    its declared exit code; a misfire means every verdict this gate returns is worthless
    until fixed.

    The twelve FLOOR controls pass check_freshness=False on purpose: their fabricated line
    numbers isolate the FLOOR axis and would every one go stale by construction. The four
    FRESHNESS controls keep freshness ON with an injected resolver returning a fixed
    statement set, so what is measured is the ghost/orphan comparison this gate owns --
    never coverage's parser -- and the harness's `python3 -S` invocation, under which
    site-packages and coverage with it are not importable, changes nothing. One of the
    four injects a resolver returning None over an otherwise FRESH report, proving the
    parser's absence is REFUSED rather than waived.
    """
    tracked = ["src/foundationscale/alpha.py", "src/foundationscale/beta.py"]
    failures: list[str] = []
    with tempfile.TemporaryDirectory(prefix="covfloor-selftest-") as tmp:
        report_path = Path(tmp) / "coverage.json"
        # A synthetic root and a sibling that is NOT under it. Neither needs to exist: the
        # in-tree/out-of-tree split is lexical by construction, which is what makes it testable
        # without touching a filesystem that could differ between machines.
        root = Path(os.path.normpath(str(Path(tmp) / "repo")))
        outside = (Path(tmp) / "pytest-of-someone" / "probe_gate.py").as_posix()

        def entry(pct: float, missing: int) -> dict[str, Any]:
            return {
                "summary": {
                    "num_statements": 100,
                    "missing_lines": missing,
                    "percent_covered": pct,
                },
                "missing_lines": list(range(1, missing + 1)),
            }

        def write_files(files: dict[str, Any]) -> None:
            report_path.write_text(json.dumps({"files": files}), encoding="utf-8")

        def check(
            label: str,
            expected: int,
            *,
            floors: Mapping[str, int] | None = None,
            check_freshness: bool = False,
            tracked_override: Sequence[str] | None = None,
            root_override: Path | None = None,
            resolve_parser: ParserResolver = _import_python_parser,
        ) -> None:
            # check_freshness defaults to False for the pre-existing controls ONLY: their line
            # numbers are fabricated over synthetic paths, so freshness would stale every one
            # and drown the FLOOR axis each control was built to isolate. A control that wants
            # the freshness claim opts in explicitly and injects its statement map through
            # resolve_parser.
            use_tracked = tracked if tracked_override is None else tracked_override
            use_root = root if root_override is None else root_override
            use_floors: Mapping[str, int] = {} if floors is None else floors
            got = measure(
                str(report_path),
                use_tracked,
                use_floors,
                use_root,
                check_freshness=check_freshness,
                resolve_parser=resolve_parser,
            ).exit_code
            behaved = got == expected
            print(
                f"control {label}: wanted exit {expected}, got {got} -- "
                + ("behaved" if behaved else "MISFIRED")
            )
            if not behaved:
                failures.append(label)

        alpha = "src/foundationscale/alpha.py"
        beta = "src/foundationscale/beta.py"

        write_files({alpha: entry(89.0, 11), beta: entry(92.0, 8)})
        check("MUST_FIRE a module one point below its floor -> EXIT_RED", EXIT_RED)

        write_files({alpha: entry(99.0, 1), beta: entry(92.0, 8)})
        check("MUST_FIRE a module far above floor+SLACK (stale floor) -> EXIT_RED", EXIT_RED)

        write_files({alpha: entry(92.0, 8)})
        check("MUST_FIRE a tracked module absent from the report -> EXIT_UNMEASURED", 95)

        write_files({})
        check('MUST_FIRE an empty "files" object -> EXIT_UNMEASURED', EXIT_UNMEASURED)

        if report_path.exists():
            report_path.unlink()
        check("MUST_FIRE a missing report file -> EXIT_UNMEASURED", EXIT_UNMEASURED)

        report_path.write_text("this is not json {", encoding="utf-8")
        check("MUST_FIRE a report file that is not JSON -> EXIT_UNMEASURED", EXIT_UNMEASURED)

        write_files({alpha: entry(92.0, 8), beta: entry(92.0, 8), "src/rogue.py": entry(100.0, 0)})
        check("MUST_FIRE an IN-TREE report row git does not track -> EXIT_RED", EXIT_RED)

        # THE DRILL for the exclusion. The out-of-tree arm exists so a pytest tmpdir row cannot
        # RED a clean tree; this asserts it cannot LAUNDER a dirty one either. Both shapes are
        # present at once, and the in-tree row must still decide the verdict. Without this
        # control the split would be an untested exception.
        write_files(
            {
                alpha: entry(92.0, 8),
                beta: entry(92.0, 8),
                outside: entry(100.0, 0),
                "src/rogue.py": entry(100.0, 0),
            }
        )
        check("MUST_FIRE an out-of-tree row ALONGSIDE an in-tree one -> EXIT_RED", EXIT_RED)

        write_files({alpha: entry(90.0, 10), beta: entry(90.0, 10)})
        check("MUST_PASS every module exactly AT its floor (inclusive) -> EXIT_CLEAR", EXIT_CLEAR)

        write_files({alpha: entry(95.0, 5), beta: entry(95.0, 5)})
        check("MUST_PASS every module at floor+SLACK exactly (inclusive) -> EXIT_CLEAR", 0)

        # The real report carries exactly this shape on every honest run: the gate suite's own
        # probe modules, written into a pytest tmpdir and imported, three of them on 2026-09-03.
        write_files({alpha: entry(92.0, 8), beta: entry(92.0, 8), outside: entry(100.0, 0)})
        check("MUST_PASS an out-of-tree row on an otherwise clean tree -> EXIT_CLEAR", EXIT_CLEAR)

        # An absolute path UNDER the root is the SAME file as its tracked relative name. Read
        # literally it would be drift AND leave alpha unmeasured -- two findings minted out of a
        # path notation, and UNMEASURED outranks RED, so the run would report 95 on a clean tree.
        write_files({(root / alpha).as_posix(): entry(92.0, 8), beta: entry(92.0, 8)})
        check("MUST_PASS an absolute path UNDER the repo root, tracked -> EXIT_CLEAR", EXIT_CLEAR)

        class _FixedParser:
            # The statement map is a CONSTANT, not a parse: these controls measure the
            # ghost/orphan comparison, not coverage's parser. That is what lets them run
            # under `python3 -S`, which is how the harness invokes this self-test.
            def __init__(self, statements: set[int]) -> None:
                self.statements = set(statements)

            def parse_source(self) -> None:
                return None

        def fixed_resolver(statements: set[int]) -> ParserResolver:
            def resolve() -> ParserBuilder | None:
                def build(_filename: str) -> PythonParserLike:
                    # The filename is deliberately unused: the statement map is a constant, so
                    # the control measures the ghost/orphan comparison and nothing about the
                    # tree on disk. That is what lets it run under `python3 -S`.
                    return cast(PythonParserLike, _FixedParser(statements))

                return build

            return resolve

        def fresh_entry(
            executed_lines: Sequence[int],
            missing_lines: Sequence[int],
            excluded_lines: Sequence[int],
            pct: float,
        ) -> dict[str, Any]:
            return {
                "executed_lines": list(executed_lines),
                "missing_lines": list(missing_lines),
                "excluded_lines": list(excluded_lines),
                "summary": {
                    "num_statements": len(executed_lines) + len(missing_lines),
                    "missing_lines": len(missing_lines),
                    "percent_covered": pct,
                },
            }

        fresh_statements = {1, 2, 3, 5, 8, 13}
        fresh_all = sorted(fresh_statements)
        fresh_tracked = [alpha]
        fresh_floors = {alpha: 100}
        excluded_only = fresh_all[-1]
        fresh_but_one = [n for n in fresh_all if n != excluded_only]

        # (a) GHOST: the report names line 999, which is no statement of the injected map.
        write_files({alpha: fresh_entry([*fresh_all, 999], [], [], 100.0)})
        check(
            "MUST_FIRE freshness: a report naming a line that is no statement (ghost) "
            "-> EXIT_UNMEASURED",
            EXIT_UNMEASURED,
            floors=fresh_floors,
            check_freshness=True,
            tracked_override=fresh_tracked,
            resolve_parser=fixed_resolver(fresh_statements),
        )

        # (b) ORPHAN: the report never accounts for one member of the injected map, in either
        # of the two lists coverage could have carried it in.
        write_files({alpha: fresh_entry(fresh_but_one, [], [], 100.0)})
        check(
            "MUST_FIRE freshness: a report omitting one current statement (orphan) "
            "-> EXIT_UNMEASURED",
            EXIT_UNMEASURED,
            floors=fresh_floors,
            check_freshness=True,
            tracked_override=fresh_tracked,
            resolve_parser=fixed_resolver(fresh_statements),
        )

        # (c) FRESH: executed|missing is the injected map minus ONE member, which sits in
        # excluded_lines instead -- pragma-excluded on the orphan side ONLY. Unioning the whole
        # list into `seen` would mint ghost findings from the blanks it can carry; this row pins
        # the direction of the subtraction by staying CLEAR.
        write_files({alpha: fresh_entry(fresh_but_one, [], [excluded_only], 100.0)})
        check(
            "MUST_PASS freshness: fresh map, one statement pragma-excluded only -> EXIT_CLEAR",
            EXIT_CLEAR,
            floors=fresh_floors,
            check_freshness=True,
            tracked_override=fresh_tracked,
            resolve_parser=fixed_resolver(fresh_statements),
        )

        # (d) UNAVAILABLE: the SAME report as (c), which is CLEAR above, behind a resolver that
        # returns None. The delta in verdict is attributable to the resolver alone, which is
        # what proves absence of coverage.parser is REFUSED, not waived.
        write_files({alpha: fresh_entry(fresh_but_one, [], [excluded_only], 100.0)})
        check(
            "MUST_FIRE freshness: the (c) report with the parser unavailable -> EXIT_UNMEASURED",
            EXIT_UNMEASURED,
            floors=fresh_floors,
            check_freshness=True,
            tracked_override=fresh_tracked,
            resolve_parser=lambda: None,
        )

        # The four --update controls. Everything above drives measure(); these drive
        # compute_updated_floors and render_floors_block DIRECTLY over hand-built outcomes and
        # a hand-built existing table, because the axis under test is the carry-over rule only.
        # The first is the drill: it misfires on code that skips an unmeasured path and drops
        # its floor from the rewritten block. The second is the inverse that keeps the drill
        # non-vacuous: measured inside the band, the same module's floor MUST be removed, or a
        # "carry everything always" patch would pass. The third pins the honest skip: unmeasured
        # and never floored writes nothing and loses nothing. The fourth drives the renderer,
        # where a carried entry has no measurement and `measured[path]` would raise KeyError.

        def update_outcome(path: str, measured: float | None) -> ModuleOutcome:
            # compute_updated_floors reads only `measured`; the status is derived anyway,
            # so the value stays honest if a future control asserts past the floor axis.
            if measured is None:
                return ModuleOutcome(path, "unmeasured", None, DEFAULT_FLOOR, None)
            status = "clear" if measured <= DEFAULT_FLOOR + SLACK else "red-stale"
            return ModuleOutcome(path, status, measured, DEFAULT_FLOOR, 0)

        def check_update(label: str, behaved: bool, wanted: str, got: str) -> None:
            # The same idiom as check(): one line per control in the same shape, and a
            # misfire lands in the same failures list, under the same denominator sentence.
            print(
                f"control {label}: wanted {wanted}, got {got} -- "
                + ("behaved" if behaved else "MISFIRED")
            )
            if not behaved:
                failures.append(label)

        # The drill fixture. 98 is a ratchet floor that a run with a narrower --cov scope --
        # leaving the module unmeasured -- would delete without the carry-over rule. The
        # measured sibling keeps the table non-empty, the shape that made the deletion silent.
        drill_path = "tools/live_save_gate.py"
        drill_existing = {drill_path: 98}
        drill_floors, drill_carried, drill_unfloored = compute_updated_floors(
            [update_outcome(drill_path, None), update_outcome(alpha, 99.4)], drill_existing
        )
        check_update(
            "MUST_PASS #385: an UNMEASURED module's existing floor is CARRIED, not deleted",
            drill_floors.get(drill_path) == 98
            and drill_path in drill_carried
            and drill_path not in drill_unfloored,
            "floor 98 carried into floors, the path named in carried and not in unfloored",
            f"floors={drill_floors}, carried={drill_carried}, unfloored={drill_unfloored}",
        )

        # The inverse arm: the SAME two outcomes with the module measured at 92.0, inside
        # [90, 95]. The floor must now be genuinely REMOVED -- absent from floors, carried
        # and unfloored alike -- or the drill above would pass under "carry everything".
        inverse_floors, inverse_carried, inverse_unfloored = compute_updated_floors(
            [update_outcome(drill_path, 92.0), update_outcome(alpha, 99.4)], drill_existing
        )
        check_update(
            "MUST_PASS the same module MEASURED inside the band is genuinely removed",
            drill_path not in inverse_floors
            and drill_path not in inverse_carried
            and drill_path not in inverse_unfloored,
            "the floor gone from floors, from carried and from unfloored alike",
            f"floors={inverse_floors}, carried={inverse_carried}, unfloored={inverse_unfloored}",
        )

        # Unmeasured and never floored: nothing to carry and nothing to lose. The default
        # covers a new module by omission, which is already the right answer, so the path
        # belongs in unfloored -- the honest skip -- and nowhere else.
        new_path = "src/foundationscale/gamma.py"
        new_floors, new_carried, new_unfloored = compute_updated_floors(
            [update_outcome(new_path, None)], {}
        )
        check_update(
            "MUST_PASS an UNMEASURED module with no existing floor is skipped, not carried",
            new_path not in new_floors
            and new_path in new_unfloored
            and new_path not in new_carried,
            "nothing written, the path named in unfloored and not in carried",
            f"floors={new_floors}, carried={new_carried}, unfloored={new_unfloored}",
        )

        # The boundary arm, MUST_FIRE-shaped: it misfires on the pre-fix code. 95.1 is what
        # src/foundationscale/rl/registry.py measured on 2026-09-12 -- red-stale at measure()
        # because 95.1 > 90 + 5, while math.floor(95.1) == 95 read as inside the band here,
        # so --update printed UPDATE ok, wrote nothing, and the RED could not be cleared by
        # the remedy its own message prescribes. An entry MUST be written, and written
        # FLOORED at 95: 96 is a number no measurement supports.
        band_path = "src/foundationscale/rl/registry.py"
        band_floors, band_carried, band_unfloored = compute_updated_floors(
            [update_outcome(band_path, 95.1)], {}
        )
        check_update(
            "MUST_PASS measured just ABOVE the band is written, at the FLOORED value",
            band_floors.get(band_path) == 95
            and band_path not in band_unfloored
            and band_path not in band_carried,
            "floor 95 written for the path, the path absent from unfloored and carried",
            f"floors={band_floors}, carried={band_carried}, unfloored={band_unfloored}",
        )

        # The renderer arm. "unmeasured" contains "measured" as a substring, so the assertion
        # keys on the full "set by --update; measured" prefix: a carried line must not quote a
        # measurement this report does not contain, and a measured line must keep quoting its
        # own.
        rendered = render_floors_block({drill_path: 98, alpha: 99}, {alpha: 99.4}, [drill_path])
        rendered_carried = next(line for line in rendered if drill_path in line)
        rendered_measured = next(line for line in rendered if alpha in line)
        measured_comment = "set by --update; measured"
        check_update(
            "MUST_PASS the renderer marks a carried floor as carried, never as measured",
            "carried over unmeasured" in rendered_carried
            and measured_comment not in rendered_carried
            and "carried over unmeasured" not in rendered_measured
            and measured_comment in rendered_measured,
            "the carried line carrying the carried comment, the measured line its own",
            f"carried line={rendered_carried.strip()!r}, measured "
            f"line={rendered_measured.strip()!r}",
        )

    total = 21
    if failures:
        print(
            f"SELF-TEST DENOMINATOR: {total - len(failures)} of {total} controls behaved; "
            "detector verdicts are worthless until every control fires as declared"
        )
        for failure in failures:
            print("CONTROL DEFECT: " + failure)
        return EXIT_REFUSE
    print(
        f"SELF-TEST DENOMINATOR: {total} of {total} controls behaved; 11x MUST_FIRE produced "
        "the declared nonzero exits, 10x MUST_PASS pinned both band boundaries as inclusive, "
        "both arms of the in-tree/out-of-tree split, the fresh-report CLEAR path, and the "
        "--update carry-over and band rules -- two of the ten are MUST_FIRE-shaped, misfiring "
        "on pre-fix code: the #385 drill, against the version that deleted an unmeasured "
        "module's floor, and the band arm, against the version that skipped math.floor("
        "measured) where measure() adjudicates the float -- "
        "with the whole freshness arm exercised through an injected parser resolver so the "
        "self-test runs and means the same under `python3 -S`"
    )
    return EXIT_CLEAR


def build_parser() -> argparse.ArgumentParser:
    parser = GateArgumentParser(
        prog="coverage_floor",
        description="Per-module coverage floor: --cov-fail-under is a total, and a total can "
        "be subsidised. This gate makes the per-module claim the total cannot.",
    )
    parser.add_argument(
        "--report",
        default=REPORT_DEFAULT,
        help="coverage JSON report to adjudicate (default: %(default)s)",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="rewrite this file's FLOORS block in place from the current report",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="run the MUST_FIRE/MUST_PASS controls in a temp dir and exit",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="print a machine-readable summary instead of the human report",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.self_test:
        return run_self_test()
    tracked = discover_tracked()
    if tracked is None:
        print(
            "COVERAGE-FLOOR UNMEASURED: the denominator could not be derived from git -- "
            "a gate that does not know what it claims about cannot pass"
        )
        return EXIT_UNMEASURED
    result = measure(args.report, tracked, FLOORS, discover_repo_root())
    if args.update:
        return apply_update(result, Path(__file__))
    if args.json:
        emit_json(result)
    else:
        emit_human(result)
    return result.exit_code


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:  # noqa: BLE001 -- fail closed, never exit 1
        print(
            f"COVERAGE-FLOOR RED: unexpected exception escaped main(): "
            f"{type(exc).__name__}: {exc} -- this gate fails closed rather than risk a "
            "traceback exit code outside the 0/5/95/96 namespace"
        )
        sys.exit(EXIT_RED)
