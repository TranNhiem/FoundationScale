"""Stage-3 advantage functions (design section 3.4): rewards to per-token weights.

This module holds the ``AdvantageFn`` protocol and its four implementations;
the batch and loss contracts live in ``interfaces.py``/``losses.py`` and the
model views in ``policy.py``. An advantage function CONSUMES rewards and does
not produce them: who turns completions into rewards is the open scoring edge
recorded in design section 4, and this module deliberately does not invent a
producer.

WHAT THIS MODULE CLAIMS: every implementation reports the denominator it
ACTUALLY used. ``AdvantageResult`` carries ``used`` and ``offered`` side by
side, and ``RewardStats`` summarises the used samples only -- design section
3.4 requires statistics over the samples actually used, not a healthy-looking
average over the set offered.

WHAT THIS MODULE DOES NOT CLAIM: any equivalence with the reference
implementation's advantage bindings. Phase 1 unknown 2 (whether its two
bindings share math) is unread, and this contract is FoundationScale's own.
GAE's zero value baseline is an assumption of THIS binding, not of GAE; the
:class:`GeneralisedAdvantageEstimation` docstring says so again where the
recursion is written down.

WHY ``None`` IS ADMITTED EXACTLY ONCE HERE. Every advantage function in this
module scores its offered rows and refuses a row it cannot score.
:class:`SessionGroupAdvantage` is the single exception, and the reason is
ownership: an agentic session can be UNMEASURED for an infrastructure
reason -- the harness died, the verifier never ran -- and the CALLER knows
that while this module only ever sees a scalar. Scoring that row 0.0 would
invent a measurement; refusing it would end a whole run because one of
eight sessions in a group was unmeasured by accident. So the reward is
``None``, the row EXITS the baseline and ``used``, and the exclusion stays
visible in ``AdvantageResult.rows``. Nowhere else in this module is ``None``
a reward: ``_coerce_reward`` keeps refusing it on every other path, and
``_checked_rows`` keeps its own contract. Admission is a DECLARED property
of one estimator's partial-group policy, never a loosening of the module's
reward contract.

No torch, no randomness, no clocks, no I/O: grouping, normalisation and the
backward recursion are pure stdlib arithmetic, and module scope stays
importable by torch-free host tooling.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

__all__ = (
    "AdvantageConfigRefusal",
    "AdvantageFn",
    "AdvantageRefusal",
    "AdvantageResult",
    "CentredAdvantage",
    "GeneralisedAdvantageEstimation",
    "GroupNormalisedAdvantage",
    "LearnedValueAdvantageEstimation",
    "LeaveOneOutAdvantage",
    "RewardStats",
    "SessionGroupAdvantage",
    "TemporalAdvantageFn",
)


# ARL-17: a compacted episode is emitted as several segment Trajectories (agentic_rl.contracts)
# whose session ids are f"{episode_session_id}{SEGMENT_SEPARATOR}{k}"; episode_id_of() recovers
# the episode, so the advantage counts each episode once and broadcasts its reward to every
# segment. Defined here, not in agentic_rl, so the RL plane never imports the agentic plane.
SEGMENT_SEPARATOR = "::seg"


def episode_id_of(session_id: str) -> str:
    """The episode a (possibly segment) session id belongs to: itself when unsegmented."""
    head, sep, tail = session_id.rpartition(SEGMENT_SEPARATOR)
    return head if sep and head and tail.isdigit() else session_id


class AdvantageRefusal(ValueError):
    # Raised when advantage inputs violate the stated contract: ragged
    # lengths, an unconvertible reward or mask entry, a sample with no
    # supervised token. Fail closed; never pad, never coerce.
    pass


class AdvantageConfigRefusal(ValueError):
    # Raised when an advantage function's OWN configuration is incoherent --
    # a group size below 2, a discount outside [0, 1], an empty method name.
    # Distinct from AdvantageRefusal because the offending value belongs to
    # the algorithm, not the data, and is knowable at construction: refusing
    # there costs nothing, while refusing at step zero costs an allocation.
    pass


@dataclass(frozen=True, slots=True)
class RewardStats:
    """Reward statistics over the samples an advantage function ACTUALLY USED.

    WHAT IS CLAIMED: ``count`` is the number of samples these four numbers
    summarise, and it is the denominator the gates price the gradient
    against. WHAT IS NOT CLAIMED: anything about the samples offered but not
    used -- the used/offered gap stays on :class:`AdvantageResult`, beside
    this object, where a reader can see it instead of finding it averaged
    away.

    There is NO zero-sample ``RewardStats``: nothing used means nothing
    measured, an UNMEASURED state that must refuse rather than report zeros
    as if they were a measurement. Construction with ``count < 1`` is refused
    here and :meth:`over` refuses an empty sequence, so the state cannot
    exist through either door.

    NOT :class:`foundationscale.gates.objective_gates.RewardStats`, which
    shares this name and is a DIFFERENT contract. The two diverge on three
    axes and the divergence is deliberate (finding #327, which is #222's
    shape):

    * DENOMINATOR SCOPE. This record summarises the samples ACTUALLY USED.
      The gate one summarises whatever the caller inspected at the gate
      point, a denominator this class cannot see.
    * ZERO-COUNT ADMISSIBILITY. This record refuses ``count < 1``. The gate
      one validates nothing on purpose, because the gate above it exists to
      catch impossible aggregates and its MUST_FIRE fixtures must be able to
      construct them. Unifying the two in EITHER direction breaks one of the
      two contracts: adopting this validation disarms that gate's fixtures,
      and dropping it lets a zeroed summary claim a denominator of nothing.
    * DIVISOR PROVENANCE. :meth:`over` computes ``std`` and so names it the
      POPULATION deviation. The gate one receives ``std`` from a caller and
      makes no such claim.

    The field vocabularies are disjoint (``count``/``minimum``/``maximum``
    here, ``n``/``min``/``max`` there) so substituting one for the other
    fails loudly at construction. That looseness is the protection, not an
    inconsistency to tidy away; the controls that pin it live at the foot of
    ``tests/rl/test_advantage.py``.
    """

    count: int
    mean: float
    std: float
    minimum: float
    maximum: float

    def __post_init__(self) -> None:
        # A zero-count RewardStats would report a healthy-looking summary
        # over a denominator of nothing; refuse rather than let the value
        # object carry a claim about samples that do not exist.
        if self.count < 1:
            raise AdvantageRefusal(
                f"count={self.count}: reward statistics over zero samples "
                f"claim a denominator of nothing; nothing used is an "
                f"UNMEASURED state, never a zeroed pass"
            )

    @classmethod
    def over(cls, values: Sequence[float]) -> RewardStats:
        """Summarise the samples ACTUALLY USED into one statistics record.

        ``std`` is the POPULATION standard deviation (divisor ``n``, not
        ``n - 1``). The two differ and a reader will assume one, so it is
        named here: these numbers describe the measured set itself, they are
        not an estimate of a wider population, and the unbiased divisor would
        be a claim about samples this record never saw.

        An EMPTY sequence is refused: nothing used means nothing measured.
        """
        cleaned: list[float] = []
        for position, raw in enumerate(values):
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise AdvantageRefusal(
                    f"value at position {position} is {raw!r}, which does "
                    f"not convert to a scalar float ({type(raw).__name__}); "
                    f"reward values must be finite scalars"
                ) from exc
            if not math.isfinite(value):
                raise AdvantageRefusal(
                    f"value at position {position} is {raw!r}, which is not "
                    f"finite; one non-finite reading would poison the mean "
                    f"and std the gate prices the gradient against"
                )
            cleaned.append(value)
        if not cleaned:
            raise AdvantageRefusal(
                "RewardStats.over got an empty sequence: nothing used means "
                "nothing measured -- a mean over zero samples is the all([]) "
                "shape, an UNMEASURED state, never a zeroed pass"
            )
        count = len(cleaned)
        mean = sum(cleaned) / count
        variance = sum((value - mean) ** 2 for value in cleaned) / count
        # Identical values have ZERO spread by definition. The two-pass formula can still leave a
        # ~1e-17 residue -- (0.1, 0.1, 0.1) averages to 0.10000000000000002 -- and a caller that
        # divides by that std turns a no-signal group into +/-1.0 z-scores. Decide it by exact
        # equality, as SessionGroupAdvantage does, never by a computed std.
        return cls(
            count=count,
            mean=mean,
            std=0.0 if min(cleaned) == max(cleaned) else math.sqrt(variance),
            minimum=min(cleaned),
            maximum=max(cleaned),
        )


@dataclass(frozen=True, slots=True)
class AdvantageResult:
    """The per-token weights plus the honest used/offered denominator.

    WHAT IS CLAIMED: exactly ``used`` samples carry weight rows, ``rows``
    names WHICH of the ``offered`` samples those are, the reward statistics
    summarise exactly those ``used`` samples, and ``method`` names the
    advantage function that produced them. WHAT IS NOT CLAIMED: that the
    advantage function used everything it was offered. An excluded sample --
    a degenerate GRPO group, a singleton RLOO group -- leaves NO row behind:
    if it left a row of zeros, that row would sit in this result reading as
    a measured 0.0 and the used/offered gap would be laundered into the
    weights. The checks below make the laundering unrepresentable: a result
    cannot claim a denominator it did not use.

    ``rows`` is what makes the exclusion actionable rather than merely
    honest. Because an excluded sample leaves no row, ``weights`` is
    COMPACTED: with ``prompt_ids = ("a", "b", "a", "b")`` and group ``b``
    degenerate, the two surviving rows are offered-rows 0 and 2, not 0 and
    1. A caller that zipped ``weights`` against its batch positionally would
    apply group ``a``'s advantages to rows 0 and 1 and never raise -- the
    gradient would land on the wrong sequence, silently. A count alone
    cannot prevent that; naming the members can. So a result reports both
    how many samples it used and which ones.
    """

    weights: tuple[tuple[float, ...], ...]
    rewards: RewardStats
    used: int
    offered: int
    method: str
    rows: tuple[int, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.method, str) or not self.method:
            raise AdvantageRefusal(
                f"method={self.method!r}: the producing method must be a "
                f"non-empty string; absence of a name is not a name"
            )
        if self.used > self.offered:
            raise AdvantageRefusal(
                f"used={self.used} but offered={self.offered}: a result "
                f"cannot report using more samples than it was offered"
            )
        if len(self.weights) != self.used:
            raise AdvantageRefusal(
                f"len(weights)={len(self.weights)} but used={self.used}: "
                f"every used sample must carry exactly one weight row, and "
                f"no excluded sample may leave one behind"
            )
        if self.rewards.count != self.used:
            raise AdvantageRefusal(
                f"rewards.count={self.rewards.count} but used={self.used}: "
                f"the reward statistics must summarise exactly the used "
                f"samples, never the offered ones"
            )
        rows = tuple(self.rows)
        if len(rows) != self.used:
            raise AdvantageRefusal(
                f"len(rows)={len(rows)} but used={self.used}: a result must "
                f"name exactly as many offered-row indices as it claims to "
                f"have used, or the weights cannot be attributed to a batch"
            )
        for position, index in enumerate(rows):
            if not isinstance(index, int) or isinstance(index, bool):
                raise AdvantageRefusal(
                    f"rows[{position}]={index!r}: an offered-row index must "
                    f"be an int, not {type(index).__name__}"
                )
            if not 0 <= index < self.offered:
                raise AdvantageRefusal(
                    f"rows[{position}]={index} is outside the offered range "
                    f"[0, {self.offered}): a result cannot name a sample it "
                    f"was never offered"
                )
            if position and index <= rows[position - 1]:
                # Strictly increasing, so `rows` is a SUBSEQUENCE of the
                # offered batch rather than a permutation of it. A caller may
                # therefore zip weights against rows without also having to
                # trust that the producer kept batch order.
                raise AdvantageRefusal(
                    f"rows[{position}]={index} does not follow "
                    f"rows[{position - 1}]={rows[position - 1]}: offered-row "
                    f"indices must be strictly increasing and distinct"
                )
        object.__setattr__(self, "rows", rows)
        object.__setattr__(self, "weights", tuple(tuple(row) for row in self.weights))


@runtime_checkable
class AdvantageFn(Protocol):
    """Maps per-sample rewards to per-token weights (design section 3.4).

    WHAT IS CLAIMED: ``compute`` receives ``prompt_ids`` (the grouping key),
    one scalar ``rewards`` entry per sample, and a per-row supervision
    ``mask``, and returns an :class:`AdvantageResult` whose ``used`` /
    ``offered`` pair reports the denominator the gradient is priced against.
    WHAT IS NOT CLAIMED: any equivalence with the reference implementation's
    advantage shape. This is a real Protocol where Phase 1 pattern 6 found
    only convention in NeMo-RL; how its two bindings relate (unknown 2) is
    unverified, and FoundationScale specifies its own signature regardless.

    The arguments are keyword-only so a caller cannot swap ``rewards`` and
    ``mask`` positionally and have the error surface three samples later as
    a fractional-mask refusal against the wrong row.
    """

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
    ) -> AdvantageResult: ...


def _require_name(field_name: str, value: Any) -> None:
    # Every name-ish config field refuses a non-name at CONSTRUCTION, with
    # the field name in the message: refusing here names the field that
    # produced it rather than the gate or manifest that saw it first.
    if not isinstance(value, str) or not value:
        raise AdvantageConfigRefusal(
            f"{field_name}={value!r}: the method name must be a non-empty "
            f"string; absence of a name is not a name"
        )


def _require_min_group_size(value: Any) -> None:
    # Below 2 there is no baseline to normalise or leave out, so the field
    # is checked at construction where the refusal costs nothing. A bool is
    # an int in Python, and True == 1 fails the size check on its own.
    if not isinstance(value, int) or value < 2:
        raise AdvantageConfigRefusal(
            f"min_group_size={value!r}: a group must contain at least 2 "
            f"samples before it yields a baseline; below that there is "
            f"nothing to compare a sample against"
        )


def _as_tuple(value: Any, name: str) -> tuple[Any, ...]:
    try:
        return tuple(value)
    except TypeError as exc:
        raise AdvantageRefusal(
            f"{name} is {value!r}, which is not iterable "
            f"({type(value).__name__}); a sequence of per-sample values is "
            f"required"
        ) from exc


def _coerce_reward(raw: Any, row: int) -> float:
    # A reward is one scalar per sample, so its only coordinates are the row
    # it belongs to: the message names row and position alike, both being
    # that row. A non-finite reading is refused outright for the same reason
    # losses.py refuses non-finite reference scores: it would poison exactly
    # one group while the run reads as healthy everywhere else.
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise AdvantageRefusal(
            f"reward at row {row}, position {row} is {raw!r}, which does "
            f"not convert to a scalar float ({type(raw).__name__}); rewards "
            f"must be one finite scalar per sample"
        ) from exc
    if not math.isfinite(value):
        raise AdvantageRefusal(
            f"reward at row {row}, position {row} is {raw!r}, which is not "
            f"finite; rewards must be one finite scalar per sample"
        )
    return value


def _mask_entry(raw: Any, row: int, position: int) -> bool:
    # The bool branch comes FIRST, because isinstance(True, int) is True in
    # Python. Everything after it is admitted by VALUE, via float(), matching
    # the losses.py discipline: a fractional entry is refused rather than
    # read as a partial weight, because admitting one would silently change
    # which positions carry gradient.
    if isinstance(raw, bool):
        return raw
    try:
        value = float(raw)
    except (TypeError, ValueError):
        pass
    else:
        if value in (0.0, 1.0):
            return value == 1.0
    raise AdvantageRefusal(
        f"mask entry at row {row}, position {position} is {raw!r}; "
        f"supervision mask entries must be 0 or 1"
    )


def _checked_rows(
    prompt_ids: Sequence[str],
    rewards: Sequence[float],
    mask: Sequence[Sequence[int]],
) -> tuple[tuple[Any, ...], tuple[float, ...], tuple[tuple[bool, ...], ...]]:
    ids = _as_tuple(prompt_ids, "prompt_ids")
    raw_rewards = _as_tuple(rewards, "rewards")
    raw_masks = _as_tuple(mask, "mask")
    if not (len(ids) == len(raw_rewards) == len(raw_masks)):
        raise AdvantageRefusal(
            f"prompt_ids, rewards and mask disagree on the sample count: "
            f"{len(ids)} prompt ids, {len(raw_rewards)} rewards, "
            f"{len(raw_masks)} mask rows; the three lengths must agree, "
            f"because sample i's reward must land on row i's tokens and a "
            f"silent mismatch would train the wrong row"
        )
    if not ids:
        raise AdvantageRefusal(
            "compute got 0 samples: advantage statistics over zero used "
            "samples claim a denominator of nothing -- the all([]) shape -- "
            "so the result is UNMEASURED, not 0.0"
        )
    cleaned_rewards = tuple(_coerce_reward(raw, row) for row, raw in enumerate(raw_rewards))
    return ids, cleaned_rewards, _checked_masks(raw_masks)


def _checked_masks(
    raw_masks: tuple[Any, ...], abstained_rows: frozenset[int] = frozenset()
) -> tuple[tuple[bool, ...], ...]:
    # The mask half of the checked-rows path, factored out because
    # SessionGroupAdvantage's None-admitting path needs exactly these checks
    # and no other. One statement of a refusal is one statement; two copies
    # of the same refusal are a countable that can drift.
    #
    # An ABSTAINED row's mask may be EMPTY, not merely all-0: a zero-turn
    # INFRA trajectory (contracts.Trajectory with prompt_turns=turns=()) has
    # no token positions to carry a mask over at all, and flatten() keeps
    # that row. Refusing an empty row outright would make SessionGroupAdvantage
    # unable to accept exactly the shape the agentic contract plane declares
    # lawful for an abstention; the row still never reaches _broadcast (see
    # _emit_used_rows: a None reward is skipped before any mask is read), so
    # admitting the empty shape here costs nothing downstream.
    cleaned_masks: list[tuple[bool, ...]] = []
    for row, raw_row in enumerate(raw_masks):
        entries = tuple(
            _mask_entry(raw, row, position)
            for position, raw in enumerate(_as_tuple(raw_row, f"mask row {row}"))
        )
        if not entries and row not in abstained_rows:
            raise AdvantageRefusal(
                f"mask row {row} is empty; a sample with no token positions "
                f"has no supervised token to land an advantage on, so it "
                f"contributes no gradient and cannot be counted as used"
            )
        if not any(entries) and row not in abstained_rows:
            # An ABSTAINED row (reward None, SessionGroupAdvantage only) may
            # supervise nothing: an infra-ended trajectory's loss mask is
            # all-0 by contract, and it leaves the result before any weight
            # is broadcast, so it is never "counted as used".
            raise AdvantageRefusal(
                f"mask row {row} supervises 0 of {len(entries)} positions; "
                f"a sample with no supervised token contributes no gradient "
                f"and must be refused, not counted as used with zero weights"
            )
        cleaned_masks.append(entries)
    return tuple(cleaned_masks)


def _group_indices(ids: tuple[Any, ...]) -> list[tuple[int, ...]]:
    # First-appearance order is preserved, so two runs over the same batch
    # produce the same grouping and the same result row order.
    groups: dict[Any, list[int]] = {}
    for row, prompt_id in enumerate(ids):
        try:
            bucket = groups.setdefault(prompt_id, [])
        except TypeError as exc:
            raise AdvantageRefusal(
                f"prompt id at row {row} is {prompt_id!r}, which is not "
                f"hashable ({type(prompt_id).__name__}); prompt ids group "
                f"samples, so each must be usable as a grouping key"
            ) from exc
        bucket.append(row)
    return [tuple(indices) for indices in groups.values()]


def _broadcast(advantage: float, mask_row: tuple[bool, ...]) -> tuple[float, ...]:
    # Masked positions get a literal 0.0: they carry no gradient by
    # construction of the mask, which is a different statement from a
    # measured zero advantage at a supervised position.
    return tuple(advantage if entry else 0.0 for entry in mask_row)


def _build_result(
    weights: list[tuple[float, ...]],
    used_rewards: list[float],
    rows: list[int],
    offered: int,
    method: str,
) -> AdvantageResult:
    # RewardStats.over([]) refuses, so an advantage function that excluded
    # EVERY offered sample fails closed here rather than returning a result
    # whose denominator is zero.
    return AdvantageResult(
        weights=tuple(weights),
        rewards=RewardStats.over(tuple(used_rewards)),
        used=len(weights),
        offered=offered,
        method=method,
        rows=tuple(rows),
    )


def _emit_used_rows(
    per_sample: list[float | None],
    cleaned_rewards: tuple[float | None, ...],
    masks: tuple[tuple[bool, ...], ...],
    method: str,
) -> AdvantageResult:
    weights: list[tuple[float, ...]] = []
    used_rewards: list[float] = []
    rows: list[int] = []
    for row, (advantage, reward) in enumerate(zip(per_sample, cleaned_rewards, strict=True)):
        if advantage is None or reward is None:
            # A row the estimator excluded -- or one whose reward ABSTAINED
            # with None -- leaves no weight row behind. The compaction is
            # this one loop, so used < offered stays the visible record.
            continue
        weights.append(_broadcast(advantage, masks[row]))
        used_rewards.append(reward)
        # The offered-row index, recorded at the one point where the
        # compaction happens. Recovering it downstream from `weights` alone
        # is impossible, which is the whole reason it is carried.
        rows.append(row)
    return _build_result(weights, used_rewards, rows, len(per_sample), method)


@dataclass(frozen=True, slots=True)
class GroupNormalisedAdvantage:
    """GRPO-style group normalisation: centre on the group, scale by its std.

    Each sample's group is the set of samples sharing its prompt id. Within
    a group of at least ``min_group_size`` samples with non-zero spread,
    ``advantage = (reward - group_mean) / group_std`` where ``group_std`` is
    the POPULATION std -- the same divisor choice as :meth:`RewardStats.over`,
    named here for the same reason.

    WHAT IS CLAIMED: used samples carry a normalised advantage broadcast
    across their unmasked positions. WHAT IS NOT CLAIMED: anything for the
    samples that leave the result. A group whose std is 0.0 has NO signal:
    its weights would be 0.0 by cancellation, and a zero row is not a
    measurement, so the group is EXCLUDED from ``used`` instead of being
    written as zeros -- the degenerate group stays visible in the
    used/offered gap rather than being laundered into the mean. A group
    smaller than ``min_group_size`` cannot be normalised at all and is
    excluded the same way.
    """

    min_group_size: int = 2
    method_name: str = "GroupNormalisedAdvantage"

    def __post_init__(self) -> None:
        _require_min_group_size(self.min_group_size)
        _require_name("method_name", self.method_name)

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
    ) -> AdvantageResult:
        ids, cleaned_rewards, masks = _checked_rows(prompt_ids, rewards, mask)
        per_sample: list[float | None] = [None] * len(ids)
        for indices in _group_indices(ids):
            if len(indices) < self.min_group_size:
                # Too few samples for a baseline. The samples leave the
                # result entirely -- no weight row -- so used < offered is
                # the visible record of the exclusion.
                continue
            group = [cleaned_rewards[i] for i in indices]
            mean = sum(group) / len(group)
            variance = sum((reward - mean) ** 2 for reward in group) / len(group)
            # Exact equality, not the computed std: identical rewards can leave a ~1e-17 residue
            # that would scale every sample of a no-signal group to +/-1.0 (see RewardStats.over).
            std = 0.0 if min(group) == max(group) else math.sqrt(variance)
            if std == 0.0:
                # Zero variance means no relative signal anywhere in the
                # group. The would-be weights are 0.0 by cancellation, which
                # is NOT a measurement, so the samples leave the result
                # entirely and the gap stays in used < offered.
                continue
            for i in indices:
                per_sample[i] = (cleaned_rewards[i] - mean) / std
        return _emit_used_rows(per_sample, cleaned_rewards, masks, self.method_name)


@dataclass(frozen=True, slots=True)
class CentredAdvantage:
    """Dr.GRPO-style centring: subtract the group mean, divide by NOTHING.

    Each sample's group is the set of samples sharing its prompt id. Within
    a group of at least ``min_group_size`` samples,
    ``advantage = reward - group_mean`` -- full stop. There is no
    standard-deviation division, because Dr.GRPO removes the std scaling as
    the difficulty-bias fix it exists for: dividing by std inflates the
    gradient of low-variance groups and deflates that of high-variance ones,
    which systematically re-weights easy-versus-hard prompts.

    THE ONE SEMANTIC DIFFERENCE FROM GroupNormalisedAdvantage, and it is the
    point of the class. :class:`GroupNormalisedAdvantage` DROPS a
    zero-variance group, because dividing by ``std == 0.0`` is undefined;
    the drop stays visible as ``used < offered``. This class performs no
    division, so a zero-variance group is perfectly well defined: every
    member is exactly equal to its group mean, so every member's weight is
    a measured 0.0, and the group is KEPT -- for such a group
    ``used == offered``. This is a deliberate divergence between two sibling
    estimators, not an oversight.

    WHY IT MATTERS: under Dr.GRPO an all-identical-reward group (every
    sample right, or every sample wrong) contributes a ZERO GRADIENT at its
    positions while still occupying its share of the batch -- it does not
    vanish from the denominator. Vanishing is what biases the aggregate
    towards groups that happened to produce mixed outcomes, which is
    precisely the length/difficulty bias Dr.GRPO's centring-only estimator
    exists to correct.

    WHAT IS CLAIMED: used samples carry a centred advantage broadcast across
    their unmasked positions; only a group smaller than ``min_group_size``
    is excluded (one sample has nothing to centre against), and that
    exclusion stays visible in the used/offered gap. WHAT IS NOT CLAIMED:
    any convergence, benchmark, or equivalence-to-the-paper result -- nothing
    here has been trained -- and any comparability of weight MAGNITUDE with
    :class:`GroupNormalisedAdvantage`: dropping the std divisor changes the
    scale of the weights, and the two estimators' outputs are not
    interchangeable.
    """

    min_group_size: int = 2
    method_name: str = "CentredAdvantage"

    def __post_init__(self) -> None:
        _require_min_group_size(self.min_group_size)
        _require_name("method_name", self.method_name)

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
    ) -> AdvantageResult:
        ids, cleaned_rewards, masks = _checked_rows(prompt_ids, rewards, mask)
        per_sample: list[float | None] = [None] * len(ids)
        for indices in _group_indices(ids):
            if len(indices) < self.min_group_size:
                # Too few samples for a baseline. The samples leave the
                # result entirely -- no weight row -- so used < offered is
                # the visible record of the exclusion.
                continue
            group = [cleaned_rewards[i] for i in indices]
            mean = sum(group) / len(group)
            # No std division and NO zero-variance branch: a zero-variance
            # group yields a measured 0.0 per member and is KEPT, so for it
            # used == offered -- the deliberate divergence from
            # GroupNormalisedAdvantage stated in the class docstring.
            for i in indices:
                per_sample[i] = cleaned_rewards[i] - mean
        return _emit_used_rows(per_sample, cleaned_rewards, masks, self.method_name)


def _episode_units(
    groups: list[tuple[int, ...]],
    episode_ids: Sequence[str],
    rewards: Sequence[float | None],
) -> tuple[list[tuple[int, ...]], dict[int, tuple[int, ...]]]:
    """ARL-17: collapse each prompt group's rows to one representative row per EPISODE.

    A compacted episode is emitted as several segment rows that share one episode
    reward; counting each as a group member would let an episode that compacted more
    weigh more in the baseline. Returns the groups re-expressed over representative
    rows (first row of each episode) and ``representative -> all rows of its episode``.
    Refuses an episode spread over two prompt groups or carrying differing rewards --
    either means the rows are not one episode's segments.
    """
    if len(episode_ids) != len(rewards):
        raise AdvantageRefusal(
            f"episode_ids has {len(episode_ids)} entries but there are {len(rewards)} rows: "
            f"every row needs its episode id"
        )
    owner: dict[str, int] = {}
    unit_groups: list[tuple[int, ...]] = []
    members: dict[int, tuple[int, ...]] = {}
    for group_index, indices in enumerate(groups):
        episodes: dict[str, list[int]] = {}
        for row in indices:
            episode = episode_ids[row]
            if not isinstance(episode, str) or not episode:
                raise AdvantageRefusal(
                    f"episode id at row {row} is {episode!r}: a non-empty str is required"
                )
            if owner.setdefault(episode, group_index) != group_index:
                raise AdvantageRefusal(
                    f"episode {episode!r} has rows in two prompt groups: one episode's "
                    f"segments answer one prompt"
                )
            episodes.setdefault(episode, []).append(row)
        for episode, rows in episodes.items():
            if len({rewards[row] for row in rows}) != 1:
                raise AdvantageRefusal(
                    f"episode {episode!r} carries differing rewards "
                    f"{[rewards[row] for row in rows]!r} over its {len(rows)} segment row(s): "
                    f"the episode reward is broadcast to every segment, never mixed"
                )
            members[rows[0]] = tuple(rows)
        unit_groups.append(tuple(rows[0] for rows in episodes.values()))
    return unit_groups, members


def _checked_session_rows(
    prompt_ids: Sequence[str],
    rewards: Sequence[float | None],
    mask: Sequence[Sequence[int]],
) -> tuple[tuple[Any, ...], tuple[float | None, ...], tuple[tuple[bool, ...], ...]]:
    # The None-admitting twin of _checked_rows, owned by
    # SessionGroupAdvantage. Same length agreement, same empty-batch
    # refusal, same mask discipline through _checked_masks; the ONE
    # difference is that a reward of None is an ABSTENTION rather than a
    # malformed value. Every non-None reward still goes through
    # _coerce_reward, so an unconvertible or non-finite reward is refused on
    # exactly the same words as every other estimator uses.
    ids = _as_tuple(prompt_ids, "prompt_ids")
    raw_rewards = _as_tuple(rewards, "rewards")
    raw_masks = _as_tuple(mask, "mask")
    if not (len(ids) == len(raw_rewards) == len(raw_masks)):
        raise AdvantageRefusal(
            f"prompt_ids, rewards and mask disagree on the sample count: "
            f"{len(ids)} prompt ids, {len(raw_rewards)} rewards, "
            f"{len(raw_masks)} mask rows; the three lengths must agree, "
            f"because sample i's reward must land on row i's tokens and a "
            f"silent mismatch would train the wrong row"
        )
    if not ids:
        raise AdvantageRefusal(
            "compute got 0 samples: advantage statistics over zero used "
            "samples claim a denominator of nothing -- the all([]) shape -- "
            "so the result is UNMEASURED, not 0.0"
        )
    cleaned_rewards = tuple(
        _coerce_reward(raw, row) if raw is not None else None for row, raw in enumerate(raw_rewards)
    )
    abstained = frozenset(row for row, reward in enumerate(cleaned_rewards) if reward is None)
    return ids, cleaned_rewards, _checked_masks(raw_masks, abstained)


@dataclass(frozen=True, slots=True)
class SessionGroupAdvantage:
    """Session-group baseline over rewards that may ABSTAIN with ``None``.

    Each sample's group is the set of SESSIONS sharing its grouping key. In
    this slice one row IS one session -- the agentic flatten emits one row
    per trajectory -- so ``prompt_ids`` carries the session identity and the
    caller chooses how coarse that identity is: ``uid`` for one baseline per
    task, ``f"{uid}::{harness}"` (the CALLER's spelling, not this module's
    separator) for one baseline per task per harness. Multi-output sessions
    -- one session emitting several scored trajectories -- arrive later
    through a SIBLING protocol, exactly as :class:`TemporalAdvantageFn` is a
    sibling of :class:`AdvantageFn`: the extra axis is a required input, so
    substitutability runs the wrong way and inheriting ``AdvantageFn`` would
    assert a relation that does not hold.

    A reward may be ``float`` or ``None``. ``None`` is ABSTAINED -- the
    harness failed, or the verifier never ran -- and such a row is EXCLUDED,
    never scored 0.0 and never refused outright. That admission is why the
    class owns :func:`_checked_session_rows`: ``_coerce_reward`` refuses
    ``None`` on every other path and is left refused there. What happens to
    a group that PARTIALLY abstained is DECLARED at construction and never
    guessed per batch:

    * ``"refuse"`` -- one abstention anywhere refuses the whole computation,
      naming the group and the row. A group with an unmeasured member has an
      unknowable baseline, and the run config asked for that to be loud.
    * ``"drop_group"`` -- a group containing ANY abstention contributes no
      rows at all. Conservative and honest: a half-measured group would
      carry a baseline over whichever members happened to survive.
    * ``"shrink"`` (default) -- the group is kept when its VALID members
      number at least ``min_valid``, and the baseline is formed over
      exactly those members.

    Independently of that policy, a group whose OFFERED size is below
    ``min_group_size`` is dropped -- one session has nothing to be compared
    against, the same drop :class:`GroupNormalisedAdvantage` performs -- and
    a group whose valid rewards have EXACTLY zero spread is dropped too. The
    second drop is a deliberate divergence from :class:`CentredAdvantage`,
    which KEEPS such a group because centred-only weighting makes zero
    spread well defined (every weight is a measured 0.0). It is dropped here
    because the agentic default is a SHORT baseline over few sessions: with
    ``min_group_size`` sessions at one shared reward there is no relative
    signal, the would-be weights are 0.0 by cancellation, and a row of
    measured zeros is indistinguishable in a ``LossOutput`` from a row that
    was never priced. The exclusion stays visible in ``used < offered``
    instead.

    WHAT IS CLAIMED: a kept row carries ``reward - mean(valid)`` broadcast
    over its unmasked positions, or that quantity divided by the POPULATION
    std of the group's valid rewards when ``normalise_by_std`` is set -- a
    REAL bool (``1`` is not ``True``) so a manifest records which of the two
    behaviours was chosen; ``RewardStats`` summarise exactly the kept rows;
    and ``used``/``offered``/``rows`` report what was kept and from where.

    WHAT IS NOT CLAIMED: that ``min_valid`` means anything outside
    ``"shrink"`` -- it is read only there and validated for RANGE only, not
    for policy consistency; that the grouping key is an "episode" beyond
    whatever the caller passed in; or any equivalence with a reference
    implementation's session handling.
    """

    # ARL-17: compute() accepts ``episode_ids`` (the trainer passes them only to an
    # estimator that declares this).
    accepts_episode_ids: ClassVar[bool] = True

    name: str = "session_group"
    min_group_size: int = 2
    normalise_by_std: bool = False
    partial_group_policy: Literal["refuse", "drop_group", "shrink"] = "shrink"
    min_valid: int = 2

    def __post_init__(self) -> None:
        _require_name("name", self.name)
        _require_min_group_size(self.min_group_size)
        if not isinstance(self.normalise_by_std, bool):
            # 1 is not True: a truthy stand-in hides which of the two
            # behaviours a manifest recorded as chosen.
            raise AdvantageConfigRefusal(
                f"normalise_by_std={self.normalise_by_std!r}: std "
                f"normalisation is a declared per-run policy choice, so it "
                f"must be a bool; a truthy stand-in hides which behaviour a "
                f"manifest recorded as chosen"
            )
        if self.partial_group_policy not in ("refuse", "drop_group", "shrink"):
            raise AdvantageConfigRefusal(
                f"partial_group_policy={self.partial_group_policy!r}: one of "
                f"'refuse', 'drop_group' or 'shrink' is required; how a "
                f"partially abstained group is handled must be DECLAred at "
                f"construction, not guessed per batch"
            )
        if (
            isinstance(self.min_valid, bool)
            or not isinstance(self.min_valid, int)
            or not 2 <= self.min_valid <= self.min_group_size
        ):
            raise AdvantageConfigRefusal(
                f"min_valid={self.min_valid!r}: the shrink threshold is an "
                f"int in [2, {self.min_group_size}] -- at least 2 because "
                f"one valid session has no baseline to form, and at most "
                f"min_group_size because a group is already dropped below "
                f"that"
            )

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float | None],
        mask: Sequence[Sequence[int]],
        episode_ids: Sequence[str] | None = None,
    ) -> AdvantageResult:
        """``episode_ids`` (ARL-17, optional): when given, a prompt group's baseline is
        formed over EPISODES -- each counted once, ``min_group_size`` included -- and an
        episode's advantage is broadcast to all of its segment rows. When omitted every
        row is its own episode, which is exactly the per-session computation."""
        ids, cleaned_rewards, masks = _checked_session_rows(prompt_ids, rewards, mask)
        per_sample: list[float | None] = [None] * len(ids)
        groups = _group_indices(ids)
        members: dict[int, tuple[int, ...]] = {}
        if episode_ids is not None:
            groups, members = _episode_units(groups, episode_ids, cleaned_rewards)
        if self.partial_group_policy == "refuse":
            # Layered AFTER the offered-size drop: a group too small for a
            # baseline leaves the result whatever its rewards say.
            abstained = [
                row
                for indices in groups
                if len(indices) >= self.min_group_size
                for row in indices
                if cleaned_rewards[row] is None
            ]
            if abstained:
                raise AdvantageRefusal(
                    f"reward at row {abstained[0]} of session group "
                    f"{ids[abstained[0]]!r} abstained with None: {len(abstained)} of "
                    f"{len(cleaned_rewards)} offered rewards are not measurements, "
                    f"and partial_group_policy='refuse' treats any abstention as "
                    f"an unmeasured batch rather than as a reason to shrink a "
                    f"group around it"
                )
        for indices in groups:
            if len(indices) < self.min_group_size:
                # Too few OFFERED sessions for a baseline: the rows leave the
                # result entirely and used < offered records the drop.
                continue
            valid_rows: list[int] = []
            group: list[float] = []
            for row in indices:
                reward = cleaned_rewards[row]
                if reward is None:
                    continue
                valid_rows.append(row)
                group.append(reward)
            if self.partial_group_policy == "drop_group" and len(valid_rows) != len(indices):
                continue
            if self.partial_group_policy == "shrink" and len(valid_rows) < self.min_valid:
                continue
            # Reaching here, `group` is non-empty on every declared policy:
            # never-abstained groups carry len(group) == len(indices) >=
            # min_group_size >= 2, `refuse` already raised on any abstention,
            # and `shrink` only passes with >= min_valid >= 2 members.
            if max(group) == min(group):
                # Zero spread: no relative signal anywhere in the group and
                # the would-be weights are 0.0 by cancellation, which is NOT
                # a measurement. The group is dropped -- the deliberate
                # divergence from CentredAdvantage stated above. Decided by
                # exact equality, never by a computed std: (0.1, 0.1, 0.1)
                # sums to 0.30000000000000004 and would leave a ~1e-17 std
                # that normalisation inflates into a full-strength +-1.
                continue
            mean = math.fsum(group) / len(group)
            std = math.sqrt(math.fsum((reward - mean) ** 2 for reward in group) / len(group))
            for row, reward in zip(valid_rows, group, strict=True):
                centred = reward - mean
                per_sample[row] = centred / std if self.normalise_by_std else centred
        for representative, rows in members.items():
            for row in rows:
                per_sample[row] = per_sample[representative]
        return _emit_used_rows(per_sample, cleaned_rewards, masks, self.name)


@dataclass(frozen=True, slots=True)
class LeaveOneOutAdvantage:
    """RLOO-style advantage: each sample's baseline is the mean of the OTHERS.

    Within a group of at least ``min_group_size`` samples sharing a prompt
    id, ``baseline_i = mean(rewards without i)`` and
    ``advantage_i = rewards_i - baseline_i``.

    WHAT IS CLAIMED: used samples carry a leave-one-out advantage broadcast
    across their unmasked positions, and a group too small to have a
    baseline leaves the result entirely (a leave-one-out mean over zero
    other samples is not a number). WHAT IS NOT CLAIMED: the GRPO exclusion.
    Unlike group normalisation, a zero-variance group is NOT excluded here:
    each sample is exactly equal to its leave-one-out baseline, so its
    advantage of 0.0 is a genuinely measured reading -- "this sample is
    exactly average among its peers" -- and measured zeros stay in the
    denominator.
    """

    min_group_size: int = 2
    method_name: str = "LeaveOneOutAdvantage"

    def __post_init__(self) -> None:
        _require_min_group_size(self.min_group_size)
        _require_name("method_name", self.method_name)

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
    ) -> AdvantageResult:
        ids, cleaned_rewards, masks = _checked_rows(prompt_ids, rewards, mask)
        per_sample: list[float | None] = [None] * len(ids)
        for indices in _group_indices(ids):
            if len(indices) < self.min_group_size:
                # One sample has no OTHERS to average into a baseline; it
                # leaves the result rather than dividing by group_size - 1.
                continue
            total = sum(cleaned_rewards[i] for i in indices)
            group_size = len(indices)
            for i in indices:
                baseline = (total - cleaned_rewards[i]) / (group_size - 1)
                per_sample[i] = cleaned_rewards[i] - baseline
        return _emit_used_rows(per_sample, cleaned_rewards, masks, self.method_name)


@dataclass(frozen=True, slots=True)
class GeneralisedAdvantageEstimation:
    """GAE over a terminal per-sample reward, with a ZERO VALUE BASELINE.

    WHAT IS CLAIMED: the mask is the token layout; the scalar ``rewards[i]``
    is a TERMINAL reward landing on the last unmasked position of row ``i``;
    deltas are computed as ``delta_t = r_t + gamma * V(t+1) - V(t)`` with
    ``V == 0`` everywhere, so ``delta_t == r_t`` and the backward recursion
    over each row's unmasked positions is
    ``A_t = r_t + gamma * lam * A_{t+1}``, with a literal 0.0 written at
    masked positions. WHAT IS NOT CLAIMED: that the zero value baseline is a
    property of GAE. It is an assumption of THIS binding: a binding with a
    learned value function would need the value estimates as input, and this
    contract does not carry them. ``prompt_ids`` participates only in the
    length check -- the recursion needs no grouping.

    Every offered sample is used: there is no grouping and no exclusion, so
    ``used == offered`` by construction, not by luck.
    """

    gamma: float = 1.0
    lam: float = 0.95
    method_name: str = "GeneralisedAdvantageEstimation"

    def __post_init__(self) -> None:
        _require_name("method_name", self.method_name)
        for field_name, value in (("gamma", self.gamma), ("lam", self.lam)):
            # Outside [0, 1] a "discount" amplifies instead of discounting
            # (or is not a number at all), and the recursion carries the
            # error into every position's weight. The range check also
            # refuses NaN, because every comparison against NaN is False.
            if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise AdvantageConfigRefusal(
                    f"{field_name}={value!r}: a discount factor must be a "
                    f"finite number in [0.0, 1.0]"
                )

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
    ) -> AdvantageResult:
        ids, cleaned_rewards, masks = _checked_rows(prompt_ids, rewards, mask)
        factor = float(self.gamma) * float(self.lam)
        weights: list[tuple[float, ...]] = []
        for row, mask_row in enumerate(masks):
            row_weights = [0.0] * len(mask_row)
            unmasked = [position for position, entry in enumerate(mask_row) if entry]
            next_advantage = 0.0
            for step, position in enumerate(reversed(unmasked)):
                # The terminal reward lands on the LAST unmasked position,
                # which reversed() visits FIRST; every earlier position sees
                # r_t == 0.0. The chain runs over unmasked positions only:
                # a masked position is skipped by the recursion AND written
                # 0.0, because it carries no gradient.
                r_t = cleaned_rewards[row] if step == 0 else 0.0
                advantage_t = r_t + factor * next_advantage
                row_weights[position] = advantage_t
                next_advantage = advantage_t
            weights.append(tuple(row_weights))
        # GAE excludes nothing: every offered row gets a weight row, so the
        # index list is the identity and used == offered. It is still stated
        # rather than defaulted, because a caller must not have to know which
        # advantage functions compact and which do not.
        return _build_result(
            weights,
            list(cleaned_rewards),
            list(range(len(ids))),
            len(ids),
            self.method_name,
        )


# ---------------------------------------------------------------------------
# PROPOSED SEAM EXTENSION (see the accompanying DESIGN NOTE). The AdvantageFn
# seam above carries prompt ids, one terminal scalar reward per sample, and
# the supervision mask -- nothing temporal. GAE with a learned value function
# needs per-token value estimates V(t) and a caller-side declaration of what
# the sequence tail is; the seam cannot express either. The extension is a
# runtime-checkable SUB-PROTOCOL: AdvantageFn itself is untouched, so every
# existing implementation above remains conformant and the gate bridge is
# unaffected. New keyword-only parameters on the existing Protocol were
# rejected because implementations that do not accept them would silently
# stop conforming, and the runtime check would never surface that.
# ---------------------------------------------------------------------------


def _coerce_value(raw: Any, row: int, position: int) -> float:
    # A value estimate is one scalar per token position, so refusal
    # coordinates are the row and the position within it. Non-finite is
    # refused outright, mirroring _coerce_reward: a single poisoned V(t)
    # enters every delta from t back to that ROW's first supervised token,
    # while the run reads as healthy on every other row.
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise AdvantageRefusal(
            f"value estimate at row {row}, position {position} is {raw!r}, "
            f"which does not convert to a scalar float "
            f"({type(raw).__name__}); value estimates must be one finite "
            f"scalar per token position"
        ) from exc
    if not math.isfinite(value):
        raise AdvantageRefusal(
            f"value estimate at row {row}, position {position} is {raw!r}, "
            f"which is not finite; V(t) enters every delta from the row's "
            f"tail back to position {position}, so one non-finite reading "
            f"would poison the whole row's recursion"
        )
    return value


def _checked_temporal(
    values: Sequence[Sequence[float]],
    terminated: Sequence[bool],
    masks: tuple[tuple[bool, ...], ...],
) -> tuple[tuple[tuple[float, ...], ...], tuple[bool, ...]]:
    # Temporal-side validation, kept parallel to _checked_rows: the data-side
    # checks stay the shared ones, and every refusal here names the offending
    # row, position, or count and says why the value cannot be USED, never a
    # generic "invalid input".
    raw_values = _as_tuple(values, "values")
    if len(raw_values) != len(masks):
        raise AdvantageRefusal(
            f"values and mask disagree on the sample count: {len(raw_values)} "
            f"value rows but {len(masks)} mask rows; every sample needs one "
            f"value estimate per token position, and a silent mismatch would "
            f"subtract one row's baseline from another row's rewards"
        )
    ends = _as_tuple(terminated, "terminated")
    if len(ends) != len(masks):
        raise AdvantageRefusal(
            f"terminated and mask disagree on the sample count: {len(ends)} "
            f"tail declarations but {len(masks)} mask rows; every sample's "
            f"tail must be declared, because an unattributed declaration "
            f"makes the bootstrap land on the wrong sequence"
        )
    cleaned_ends: list[bool] = []
    for row, raw_end in enumerate(ends):
        if not isinstance(raw_end, bool):
            raise AdvantageRefusal(
                f"terminated[{row}] is {raw_end!r} ({type(raw_end).__name__}); "
                f"each row's tail must be DECLARED -- True for a terminal "
                f"state (V(T) = 0.0), False for a truncation (bootstrap from "
                f"the last value estimate) -- and this module will not guess: "
                f"a guessed default biases every advantage in the row, "
                f"silently and in a known-to-be-wrong direction"
            )
        cleaned_ends.append(raw_end)
    cleaned_values: list[tuple[float, ...]] = []
    for row, raw_row in enumerate(raw_values):
        entries = tuple(
            _coerce_value(raw, row, position)
            for position, raw in enumerate(_as_tuple(raw_row, f"values row {row}"))
        )
        if len(entries) != len(masks[row]):
            raise AdvantageRefusal(
                f"values row {row} has {len(entries)} entries but mask row "
                f"{row} has {len(masks[row])} positions; one value estimate "
                f"per token position is required, because delta_t = r_t + "
                f"gamma * V(t+1) - V(t) cannot be formed where V(t) is "
                f"missing any more than where it is doubled"
            )
        cleaned_values.append(entries)
    return tuple(cleaned_values), tuple(cleaned_ends)


def _whitened(
    weights: list[tuple[float, ...]],
    masks: tuple[tuple[bool, ...], ...],
) -> list[tuple[float, ...]] | None:
    # Population whitening over ALL supervised-token advantages in the batch
    # (divisor n, matching RewardStats.over: this describes the measured set,
    # it is not an estimate of a wider population). A spread of exactly 0.0
    # is NEVER divided by: whitening ABSTAINS -- returns None -- and the
    # caller keeps the raw estimates. Masked positions contribute nothing to
    # either statistic and stay the literal 0.0 the mask wrote.
    supervised = [
        weight
        for row, mask_row in zip(weights, masks, strict=True)
        for weight, entry in zip(row, mask_row, strict=True)
        if entry
    ]
    if not supervised:  # pragma: no cover -- unreachable through _checked_rows
        # _checked_rows refuses any row with no supervised token and refuses
        # an empty batch, so this branch has no public path. It is kept, and
        # excluded rather than reached, because reaching it would mean
        # calling _whitened past its caller with a hand-built argument -- a
        # test that can only fire against a fake is measuring the fake. The
        # guard stands because statistics over zero elements are UNMEASURED,
        # never zero, and the next caller may not be _checked_rows.
        return None
    mean = sum(supervised) / len(supervised)
    variance = sum((weight - mean) ** 2 for weight in supervised) / len(supervised)
    std = 0.0 if min(supervised) == max(supervised) else math.sqrt(variance)
    if std == 0.0:
        return None
    return [
        tuple(
            (weight - mean) / std if entry else 0.0
            for weight, entry in zip(row, mask_row, strict=True)
        )
        for row, mask_row in zip(weights, masks, strict=True)
    ]


@runtime_checkable
class TemporalAdvantageFn(Protocol):
    """SIBLING of :class:`AdvantageFn` for estimators that need value inputs.

    WHAT IS CLAIMED: ``compute`` takes everything :class:`AdvantageFn` takes
    plus ``values`` -- one value estimate V(t) per token position, aligned
    with ``mask`` row by row and position by position -- and ``terminated``,
    one bool per sample DECLARING whether the row's last supervised token
    ends a terminal state or is a truncation. WHAT IS NOT CLAIMED: that this
    is a SUBTYPE of :class:`AdvantageFn`. It deliberately does not inherit
    from it. Both extra parameters are REQUIRED, so a caller holding an
    :class:`AdvantageFn` cannot call one of these -- substitutability runs
    the wrong way, and spelling the inheritance would have the type system
    assert a relation that does not hold. They are two seams an algorithm
    picks between, not a base and a refinement. Also NOT CLAIMED: that any
    existing :class:`AdvantageFn` implementation satisfies this seam (none
    does), nor that ``@runtime_checkable`` settles more than method
    presence -- it never checks signatures, so an :class:`AdvantageFn` will
    pass ``isinstance`` against this Protocol and then fail at the call.
    Phase 1 unknown 2 stays open: no equivalence with any reference
    binding's value plumbing is claimed or implied.
    """

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
        values: Sequence[Sequence[float]],
        terminated: Sequence[bool],
    ) -> AdvantageResult: ...


@dataclass(frozen=True, slots=True)
class LearnedValueAdvantageEstimation:
    """GAE (Schulman et al. 2015) over PER-TOKEN value estimates.

    Implements the proposed :class:`TemporalAdvantageFn` extension above. The
    recursion is ``delta_t = r_t + gamma * V(t + 1) - V(t)`` and
    ``A_t = delta_t + gamma * lambda_ * A_{t+1}``, run BACKWARD over each
    row's supervised (unmasked) token positions. The scalar ``rewards[i]``
    is a TERMINAL reward landing on the last supervised position of row
    ``i`` -- the same reward convention the rest of this module commits to.
    Masked positions are skipped by the recursion AND written a literal 0.0,
    which is a mask statement, never a measured zero advantage.

    THE EPISODE BOUNDARY IS DECLARED, NOT GUESSED. ``terminated[i]`` being
    ``True`` means the row ended at a terminal state: the tail is
    ``V(T) = 0.0``, the only honest value for a state after the episode.
    ``terminated[i]`` being ``False`` means the row was TRUNCATED: the tail
    delta then bootstraps from the last value estimate,
    ``V(T) = values[i][last]``. There is no default because there is no
    honest one: guessing terminal when the row was truncated throws away the
    last-step delta signal, and guessing truncation when the row was terminal
    invents value at a state that does not exist. Both bias every advantage
    in the row, silently, which is exactly the failure this class exists to
    refuse. A non-bool entry is refused with the row named.

    A CONSEQUENCE OF THAT CHOICE, stated because it is not obvious and the
    default configuration hits it: on a truncated row the tail delta is
    ``r + gamma * V(t_last) - V(t_last)``, so at ``gamma == 1.0`` -- this
    class's default -- the value terms cancel and the last supervised
    position carries the RAW reward with no baseline subtracted. That is
    arithmetic, not a defect, and it follows from there being no state after
    the last token to estimate a value AT. WHAT IS NOT CLAIMED: that
    ``V(t_last)`` is a good estimate of ``V(t_last + 1)``. It is a stand-in
    for a quantity this contract cannot observe, and its error enters every
    advantage in the row through the recursion.

    OPTIONAL WHITENING (``whiten=True``) centres and scales by the POPULATION
    std over ALL supervised-token advantages in the batch -- a batch-level
    transform, never a per-row one. When that spread is exactly 0.0,
    whitening ABSTAINS: :func:`_whitened` returns ``None`` and the raw
    estimates pass through; nothing is divided by nothing and no row of
    zeros is written as if it were a measurement.

    WHAT IS CLAIMED: every offered sample carries exactly one weight row --
    ``used == offered`` by construction, as with
    :class:`GeneralisedAdvantageEstimation` -- ``gamma`` and ``lambda_`` are
    each validated at construction as finite numbers in ``[0.0, 1.0]`` with
    the offending value named, a row with no supervised token is REFUSED
    with the same message and voice as every other row-level refusal in
    this module, and each refusal names the row, position, or count it
    cannot count. WHAT IS NOT CLAIMED: anything about the QUALITY of the
    value estimates -- the class consumes V, and the bias/variance trade of
    estimating V belongs to the caller, with ``lambda_`` the only dial this
    class owns; any dense per-token reward stream (token-level KL shaping,
    per-step costs) -- the seam carries one terminal scalar per sample and
    this class does not invent a richer one; and whether whitening actually
    APPLIED -- when the batch spread is zero the abstention leaves no
    footprint in :class:`AdvantageResult`, and that gap is stated here
    rather than filled with a quiet 0.0, 1.0, or sentinel. No equivalence
    with any reference implementation's GAE plumbing is claimed.
    """

    lambda_: float = 0.95
    gamma: float = 1.0
    whiten: bool = False
    method_name: str = "LearnedValueAdvantageEstimation"

    def __post_init__(self) -> None:
        _require_name("method_name", self.method_name)
        for field_name, value in (("gamma", self.gamma), ("lambda_", self.lambda_)):
            # Outside [0, 1] a "discount" amplifies instead of discounting --
            # or is not a number at all (NaN fails the comparison because
            # every comparison against NaN is False, bools admitted the same
            # way _coerce_reward admits them) -- and the recursion carries
            # the error into every position's weight in every row.
            if not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
                raise AdvantageConfigRefusal(
                    f"{field_name}={value!r}: gamma and lambda_ are discount "
                    f"factors and must be finite numbers in [0.0, 1.0]"
                )
        if not isinstance(self.whiten, bool):
            raise AdvantageConfigRefusal(
                f"whiten={self.whiten!r}: whitening is a declared per-run "
                f"policy choice, so it must be a bool; a truthy stand-in "
                f"hides which behaviour a manifest recorded as chosen"
            )

    def compute(
        self,
        *,
        prompt_ids: Sequence[str],
        rewards: Sequence[float],
        mask: Sequence[Sequence[int]],
        values: Sequence[Sequence[float]],
        terminated: Sequence[bool],
    ) -> AdvantageResult:
        ids, cleaned_rewards, masks = _checked_rows(prompt_ids, rewards, mask)
        cleaned_values, ends = _checked_temporal(values, terminated, masks)
        gamma = float(self.gamma)
        lam = float(self.lambda_)
        weights: list[tuple[float, ...]] = []
        for row, mask_row in enumerate(masks):
            row_weights = [0.0] * len(mask_row)
            unmasked = [position for position, entry in enumerate(mask_row) if entry]
            next_advantage = 0.0
            previous_position = -1
            for step, position in enumerate(reversed(unmasked)):
                # reversed() visits the LAST supervised position FIRST, so it
                # alone carries the terminal scalar reward; earlier positions
                # see r_t == 0.0. The tail is whatever the caller DECLARED:
                # terminal rows read V(T) == 0.0, truncated rows bootstrap
                # from that last position's own value estimate. Inside the
                # row, V(t + 1) is the value at the previous visited --
                # temporally NEXT -- supervised position.
                r_t = cleaned_rewards[row] if step == 0 else 0.0
                if step == 0:
                    v_next = 0.0 if ends[row] else cleaned_values[row][position]
                else:
                    v_next = cleaned_values[row][previous_position]
                delta_t = r_t + gamma * v_next - cleaned_values[row][position]
                next_advantage = delta_t + gamma * lam * next_advantage
                row_weights[position] = next_advantage
                previous_position = position
            weights.append(tuple(row_weights))
        if self.whiten:
            transformed = _whitened(weights, masks)
            if transformed is not None:
                weights = transformed
            # transformed is None exactly when the batch's supervised-token
            # spread is 0.0: whitening ABSTAINS and the raw estimates ride
            # through, recorded in this branch and in the class docstring,
            # never laundered into a fabricated 0.0 row or a 1.0 divisor.
        # GAE excludes nothing: every offered row gets a weight row, so the
        # index list is the identity and used == offered, stated rather than
        # defaulted for the same reason as in the zero-baseline sibling.
        return _build_result(
            weights,
            list(cleaned_rewards),
            list(range(len(ids))),
            len(ids),
            self.method_name,
        )
