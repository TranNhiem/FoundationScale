"""Deterministic, verifiable rewards for science question-answering tasks.

The task metadata selects one of the closed set of checkers in ``CHECKERS``.
Every call returns a :class:`ScienceScore`: malformed tasks, missing answers,
and invalid predictions receive zero rather than an exception. The one abstention is the
``smiles`` checker on a host without RDKit (value None, ``unmeasured:rdkit_unavailable``) and
the ``engine`` checker when the AI-Native Data Engine cannot be imported or its verifier raises:
an unmeasurable answer is not a wrong one. Every other score is a finite float in [0, 1].

Task metadata values are strings (``EpisodeTask`` stores no other type), so list fields
(``choices``, ``answers``) arrive JSON-encoded (``'["yes", "no", "maybe"]'``) and number fields
(``threshold``, ``rel_tol``, ``abs_tol``) as decimal strings; :func:`decode_metadata` turns them
back into their types once, before any checker reads them. Native values are accepted as-is.
"""

from __future__ import annotations

import contextlib
import json
import math
import re
import string
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from foundationscale.agentic_rl.rewards.math import extract_final_answer

CHECKERS: tuple[str, ...] = ("engine", "label", "numeric", "smiles", "span_f1")
MAX_ANSWER_CHARS = 2000

_OPTION_RE = re.compile(
    r"^\s*(?:option\s+)?\(?([A-Za-z])(?:\)|[.)])?\s*$",
    re.IGNORECASE,
)
# "(B) Paris" / "B. Paris": a letter plus option text -- accepted only when both name one option.
_LETTER_TEXT_RE = re.compile(r"^\s*\(?([A-Za-z])[.):]\s+(\S.*)$", re.DOTALL)
_COMMA_RE = re.compile(r"(?<=\d),(?=\d)")
_SURROUNDING_PAIRS = {
    "'": "'",
    '"': '"',
    "(": ")",
    "[": "]",
    "{": "}",
}
_ARTICLES = frozenset({"a", "an", "the"})
_PUNCTUATION_TABLE = str.maketrans("", "", string.punctuation)


@dataclass(frozen=True)
class ScienceScore:
    # None = UNMEASURED (abstained): only the ``smiles`` checker without RDKit installed.
    value: float | None
    note: str


def normalize_label(s: str) -> str:
    """Normalize a label without discarding meaningful internal punctuation."""
    value = s.casefold()
    while True:
        stripped = value.strip()
        if len(stripped) >= 2:
            closing = _SURROUNDING_PAIRS.get(stripped[0])
            if closing is not None and stripped[-1] == closing:
                stripped = stripped[1:-1].strip()
        stripped = stripped.rstrip(".").strip()
        if stripped == value:
            break
        value = stripped
    return " ".join(value.split())


def _normalize_span(s: str) -> list[str]:
    without_punctuation = s.lower().translate(_PUNCTUATION_TABLE)
    return [token for token in without_punctuation.split() if token not in _ARTICLES]


def token_f1(pred: str, truth: str) -> float:
    """Return SQuAD-style token F1 after normalization."""
    pred_tokens = _normalize_span(pred)
    truth_tokens = _normalize_span(truth)
    if not pred_tokens or not truth_tokens:
        return float(pred_tokens == truth_tokens)

    common = Counter(pred_tokens) & Counter(truth_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(truth_tokens)
    return 2.0 * precision * recall / (precision + recall)


_LIST_FIELDS = ("answers", "choices")
_NUMBER_FIELDS = ("abs_tol", "rel_tol", "threshold")


def decode_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """``metadata`` with JSON-encoded list fields and decimal-string number fields decoded.

    A field that does not decode keeps its raw string, so the checker refuses it by name.
    """
    decoded = dict(metadata)
    for key in _LIST_FIELDS:
        value = decoded.get(key)
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                decoded[key] = json.loads(value)
    for key in _NUMBER_FIELDS:
        value = decoded.get(key)
        if isinstance(value, str):
            with contextlib.suppress(ValueError):
                decoded[key] = float(value.strip())
    return decoded


def _bad_task(field: str, reason: str) -> ScienceScore:
    return ScienceScore(0.0, f"bad_task:{field}: {reason}")


def _as_finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except (OverflowError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _parse_prediction_number(text: str) -> float | None:
    value = text.strip().strip("$").strip()
    value = _COMMA_RE.sub("", value)
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _score_label(pred: str, metadata: Mapping[str, Any]) -> ScienceScore:
    answer = metadata.get("answer")
    if not isinstance(answer, str):
        return _bad_task("answer", "expected a string")

    if "choices" not in metadata:
        correct = normalize_label(pred) == normalize_label(answer)
        return ScienceScore(float(correct), "correct" if correct else "wrong")

    raw_choices = metadata.get("choices")
    if not isinstance(raw_choices, list) or not all(
        isinstance(choice, str) for choice in raw_choices
    ):
        return _bad_task("choices", "expected a list of strings")
    choices: list[str] = list(raw_choices)
    if answer not in choices:
        return _bad_task("answer", "must exactly equal one of the choices")

    option_match = _OPTION_RE.fullmatch(pred)
    if option_match is not None:
        index = ord(option_match.group(1).upper()) - ord("A")
        if index >= len(choices):
            return ScienceScore(0.0, "invalid_choice")
        correct = choices[index] == answer
        return ScienceScore(float(correct), "correct" if correct else "wrong")

    letter_text = _LETTER_TEXT_RE.match(pred)
    if letter_text is not None:
        index = ord(letter_text.group(1).upper()) - ord("A")
        named = normalize_label(letter_text.group(2))
        if index < len(choices) and normalize_label(choices[index]) == named:
            correct = choices[index] == answer
            return ScienceScore(float(correct), "correct" if correct else "wrong")

    normalized_pred = normalize_label(pred)
    if not any(normalized_pred == normalize_label(choice) for choice in choices):
        return ScienceScore(0.0, "invalid_choice")
    correct = normalized_pred == normalize_label(answer)
    return ScienceScore(float(correct), "correct" if correct else "wrong")


def _canonical_fragments(smiles: str) -> tuple[str, ...] | None:
    """Sorted canonical isomeric SMILES of every fragment (``.``-separated), or None when RDKit
    cannot parse it. Raises ImportError when RDKit is not installed."""
    from rdkit import Chem, RDLogger  # type: ignore[import-not-found,unused-ignore]

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    for atom in mol.GetAtoms():
        atom.SetAtomMapNum(0)  # atom-mapped references compare like unmapped answers
    canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
    return tuple(sorted(canonical.split(".")))


def _score_smiles(pred: str, metadata: Mapping[str, Any]) -> ScienceScore:
    """Exact molecule (or molecule SET) match after RDKit canonicalization, stereo-aware."""
    answer = metadata.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        return _bad_task("answer", "expected a non-empty SMILES string")
    try:
        reference = _canonical_fragments(answer)
        if reference is None:
            return _bad_task("answer", "RDKit cannot parse the reference SMILES")
        predicted = _canonical_fragments(pred)
    except ImportError:
        return ScienceScore(None, "unmeasured:rdkit_unavailable")
    if predicted is None:
        return ScienceScore(0.0, "invalid_smiles")
    correct = predicted == reference
    return ScienceScore(float(correct), "correct" if correct else "wrong")


_FINAL_ANSWER_ANYWHERE = re.compile(r"final answer\s*[:：]", re.IGNORECASE)


def _score_engine(text: str, metadata: Mapping[str, Any], *, submitted: bool) -> ScienceScore:
    """Delegate to the AI-Native Data Engine's own verifier ``metadata.verifier`` (``name@vN``).

    The engine verifier parses the model's text itself (``Final answer: ...``), so it receives the
    whole final text; a submit-tool argument gets the ``Final answer:`` prefix it expects. Engine
    ``None`` (it found no answer to score) is the policy's failure here -> 0.0 ``engine_unscored``;
    an engine that cannot be imported or a verifier that raises is UNMEASURED (value None).
    """
    name = metadata.get("verifier")
    if not isinstance(name, str) or "@" not in name:
        return _bad_task("verifier", "expected an engine verifier name like 'numeric_rel@v1'")
    gold: Any = metadata.get("gold")
    if not isinstance(gold, str):
        return _bad_task("gold", "expected a string (JSON-encoded when structured)")
    if metadata.get("gold_json") == "1":
        try:
            gold = json.loads(gold)
        except ValueError:
            return _bad_task("gold", "gold_json=1 but gold is not valid JSON")
    cfg_raw = metadata.get("verifier_cfg", "{}")
    try:
        cfg = json.loads(cfg_raw) if isinstance(cfg_raw, str) else cfg_raw
    except ValueError:
        cfg = None
    if not isinstance(cfg, dict):
        return _bad_task("verifier_cfg", "expected a JSON object")
    try:
        from aidef import plugins  # type: ignore[import-not-found,unused-ignore]
    except ImportError:
        return ScienceScore(None, "unmeasured:engine_unavailable")
    try:
        verifier = plugins.get("verifier", name)
    except Exception:  # noqa: BLE001 -- an unknown name is a task error, named below
        return _bad_task("verifier", f"the engine has no verifier {name!r}")
    # Only a BARE submission gets the prefix: when no submit call is made the loop passes the whole
    # final message here, and prefixing a message that already ends "Final answer: ..." made the
    # verifier read the prose after the injected marker instead (2026-11-29: every engine task
    # answered without submit scored 0, including exact matches of the reference).
    has_marker = _FINAL_ANSWER_ANYWHERE.search(text) is not None
    output = text if not submitted or has_marker else f"Final answer: {text}"
    try:
        value = verifier.impl(output, gold, **cfg)
    except Exception as exc:  # noqa: BLE001 -- engine/sandbox fault: unmeasured, never "wrong"
        return ScienceScore(None, f"unmeasured:engine_error:{type(exc).__name__}")
    if value is None:
        return ScienceScore(0.0, "engine_unscored")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0.0 <= value <= 1.0:
        return ScienceScore(None, f"unmeasured:engine_bad_value:{value!r}"[:120])
    value = float(value)
    note = "correct" if value == 1.0 else ("wrong" if value == 0.0 else "partial")
    return ScienceScore(value, note)


def _score_span_f1(pred: str, metadata: Mapping[str, Any]) -> ScienceScore:
    raw_answers = metadata.get("answers")
    if (
        not isinstance(raw_answers, list)
        or not raw_answers
        or not all(isinstance(item, str) and item for item in raw_answers)
    ):
        return _bad_task("answers", "expected a non-empty list of non-empty strings")
    answers: list[str] = list(raw_answers)

    threshold: float | None = None
    if "threshold" in metadata:
        threshold = _as_finite_number(metadata.get("threshold"))
        if threshold is None or not 0.0 < threshold <= 1.0:
            return _bad_task("threshold", "expected a finite number in (0, 1]")

    best_f1 = max(token_f1(pred, answer) for answer in answers)
    value = float(best_f1 >= threshold) if threshold is not None else round(best_f1, 6)

    if value == 1.0:
        note = "correct"
    elif value == 0.0:
        note = "wrong"
    else:
        note = "partial"
    return ScienceScore(value, note)


def _score_numeric(pred: str, metadata: Mapping[str, Any]) -> ScienceScore:
    raw_answer = metadata.get("answer")
    if isinstance(raw_answer, str):
        try:
            reference: float | None = float(raw_answer.strip())
        except ValueError:
            reference = None
        if reference is not None and not math.isfinite(reference):
            reference = None
    else:
        reference = _as_finite_number(raw_answer)
    if reference is None:
        return _bad_task("answer", "expected a finite number or numeric string")

    rel_tol = _as_finite_number(metadata.get("rel_tol", 1e-6))
    if rel_tol is None or rel_tol < 0.0:
        return _bad_task("rel_tol", "expected a finite number >= 0")
    abs_tol = _as_finite_number(metadata.get("abs_tol", 0.0))
    if abs_tol is None or abs_tol < 0.0:
        return _bad_task("abs_tol", "expected a finite number >= 0")

    prediction = _parse_prediction_number(pred)
    if prediction is None:
        return ScienceScore(0.0, "unparseable")
    correct = math.isclose(
        prediction,
        reference,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )
    return ScienceScore(float(correct), "correct" if correct else "wrong")


@dataclass(frozen=True)
class ScienceAnswerReward:
    """Score extracted final answers against validated science task metadata."""

    def score(
        self,
        text: str,
        metadata: Mapping[str, Any] | None,
        *,
        submitted: bool = False,
    ) -> ScienceScore:
        try:
            return self._score(text, metadata, submitted=submitted)
        except Exception as exc:  # noqa: BLE001 -- score() never raises (module docstring)
            return _bad_task("metadata", f"could not score ({type(exc).__name__})")

    def _score(
        self,
        text: str,
        metadata: Mapping[str, Any] | None,
        *,
        submitted: bool,
    ) -> ScienceScore:
        if not isinstance(metadata, Mapping):
            return _bad_task("metadata", "expected a mapping")
        metadata = decode_metadata(metadata)
        checker = metadata.get("checker")
        if not isinstance(checker, str) or checker not in CHECKERS:
            legal = ", ".join(CHECKERS)
            return _bad_task("checker", f"expected one of: {legal}")

        if checker == "engine":  # the engine verifier extracts its own answer from the text
            if len(text) > 4 * MAX_ANSWER_CHARS:
                return ScienceScore(0.0, "too_long")
            return _score_engine(text, metadata, submitted=submitted)
        answer = extract_final_answer(text)
        if answer is None and submitted:
            bare = text.strip()
            if bare and len(bare.splitlines()) == 1:
                answer = bare
        if answer is None:
            return ScienceScore(0.0, "no_answer")
        if len(answer) > MAX_ANSWER_CHARS:
            return ScienceScore(0.0, "too_long")

        if checker == "label":
            return _score_label(answer, metadata)
        if checker == "smiles":
            return _score_smiles(answer, metadata)
        if checker == "numeric":
            return _score_numeric(answer, metadata)
        return _score_span_f1(answer, metadata)
