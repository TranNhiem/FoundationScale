import math
from typing import Any

import pytest

from foundationscale.agentic_rl.rewards.science import (
    MAX_ANSWER_CHARS,
    ScienceAnswerReward,
)

REWARD = ScienceAnswerReward()


def test_label_exact_casefold_and_normalization() -> None:
    metadata = {"checker": "label", "answer": " Paris. "}
    assert REWARD.score(r"\boxed{paris}", metadata).value == 1.0
    assert REWARD.score(r"\boxed{London}", metadata).note == "wrong"


def test_mcq_letter_bracketed_letter_and_text() -> None:
    metadata = {"checker": "label", "answer": "blue", "choices": ["red", "blue"]}
    for prediction in (r"\boxed{B}", r"\boxed{(B)}", r"\boxed{ BLUE }"):
        result = REWARD.score(prediction, metadata)
        assert result.value == 1.0
        assert result.note == "correct"


def test_mcq_invalid_predictions_and_bad_answer() -> None:
    metadata = {"checker": "label", "answer": "blue", "choices": ["red", "blue"]}
    assert REWARD.score(r"\boxed{D}", metadata).note == "invalid_choice"
    assert REWARD.score(r"\boxed{green}", metadata).note == "invalid_choice"
    assert REWARD.score(r"\boxed{A}", metadata).note == "wrong"
    bad = {"checker": "label", "answer": "green", "choices": ["red", "blue"]}
    assert REWARD.score(r"\boxed{green}", bad).note.startswith("bad_task:answer:")


def test_span_f1_continuous_and_threshold() -> None:
    metadata = {"checker": "span_f1", "answers": ["quick cat"]}
    result = REWARD.score(r"\boxed{the quick brown cat}", metadata)
    assert result.value == 0.8
    assert result.note == "partial"
    assert REWARD.score(r"\boxed{the quick brown cat}", metadata | {"threshold": 0.8}).value == 1.0
    assert REWARD.score(r"\boxed{the quick brown cat}", metadata | {"threshold": 0.81}).value == 0.0


def test_span_f1_articles_punctuation_and_max_over_answers() -> None:
    metadata = {
        "checker": "span_f1",
        "answers": ["a dog", "quick brown cat"],
    }
    result = REWARD.score(r"\boxed{The quick, brown cat!}", metadata)
    assert result.value == 1.0
    assert result.note == "correct"


def test_numeric_tolerances_commas_and_unparseable() -> None:
    metadata = {
        "checker": "numeric",
        "answer": 1000,
        "rel_tol": 0,
        "abs_tol": 0.1,
    }
    assert REWARD.score(r"\boxed{$1,000.05}", metadata).value == 1.0
    assert REWARD.score(r"\boxed{1000.2}", metadata).value == 0.0
    assert REWARD.score(r"\boxed{nan}", metadata).note == "unparseable"
    assert REWARD.score(r"\boxed{10 meters}", metadata).note == "unparseable"


def test_numeric_bool_answer_is_bad_task() -> None:
    result = REWARD.score(r"\boxed{1}", {"checker": "numeric", "answer": True})
    assert result.value == 0.0
    assert result.note.startswith("bad_task:answer:")


@pytest.mark.parametrize("metadata", [{}, {"checker": "unknown"}, {"checker": 3}])
def test_missing_or_unknown_checker_names_legal_set(metadata: object) -> None:
    result = REWARD.score(r"\boxed{x}", metadata)  # type: ignore[arg-type]
    assert result.value == 0.0
    assert result.note.startswith("bad_task:checker:")
    for checker in ("label", "numeric", "span_f1"):
        assert checker in result.note


def test_no_answer_and_submitted_bare_line() -> None:
    metadata = {"checker": "label", "answer": "Paris"}
    assert REWARD.score("Paris", metadata).note == "no_answer"
    assert REWARD.score("  Paris  ", metadata, submitted=True).value == 1.0
    assert REWARD.score("one\ntwo", metadata, submitted=True).note == "no_answer"


def test_too_long() -> None:
    metadata = {"checker": "label", "answer": "x"}
    text = r"\boxed{" + "x" * (MAX_ANSWER_CHARS + 1) + "}"
    assert REWARD.score(text, metadata).note == "too_long"


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        [],
        {"checker": "span_f1", "answers": "str"},
        {"checker": "span_f1", "answers": []},
        {"checker": "span_f1", "answers": ["x"], "threshold": True},
        {"checker": "numeric", "answer": object()},
        {"checker": "numeric", "answer": 1, "rel_tol": False},
        {"checker": "label", "answer": "a", "choices": "ab"},
    ],
)
def test_score_never_raises_on_junk_metadata(metadata: object) -> None:
    result = REWARD.score(r"\boxed{1}", metadata)  # type: ignore[arg-type]
    assert isinstance(result.value, float)
    assert math.isfinite(result.value)
    assert 0.0 <= result.value <= 1.0
    assert result.note


def test_letter_plus_option_text_must_name_the_same_option() -> None:
    meta = {"checker": "label", "answer": "Paris", "choices": ["London", "Paris", "Rome"]}
    reward = ScienceAnswerReward()
    assert reward.score("Answer: (B) Paris", meta).value == 1.0
    assert reward.score("Answer: B. paris", meta).value == 1.0
    assert reward.score("Answer: (A) London", meta).note == "wrong"
    # A letter naming one option and text naming another is not an answer.
    assert reward.score("Answer: (A) Paris", meta).note == "invalid_choice"


def test_string_encoded_metadata_as_stored_by_episode_tasks() -> None:
    reward = ScienceAnswerReward()
    mcq = {"checker": "label", "answer": "no", "choices": '["yes", "no", "maybe"]'}
    assert reward.score("Answer: B", mcq).value == 1.0
    spans = {"checker": "span_f1", "answers": '["the BERT model"]', "threshold": "0.5"}
    assert reward.score("Answer: BERT", spans).value == 1.0
    num = {"checker": "numeric", "answer": "2.5", "rel_tol": "0.01"}
    assert reward.score("Answer: 2.52", num).value == 1.0
    broken = {"checker": "label", "answer": "no", "choices": "[not json"}
    assert reward.score("Answer: B", broken).note.startswith("bad_task:choices")
    assert reward.score("Answer: 1", {**num, "rel_tol": "x"}).note.startswith("bad_task:rel_tol")


def test_smiles_checker_canonical_set_and_stereo() -> None:
    # Never a skip (CI forbids skips): without RDKit the checker must ABSTAIN, which is asserted
    # here; with RDKit the real canonicalization is exercised below.
    import importlib.util

    reward = ScienceAnswerReward()
    if importlib.util.find_spec("rdkit") is None:
        score = reward.score("Answer: CCO", {"checker": "smiles", "answer": "OCC"})
        assert score.value is None and score.note == "unmeasured:rdkit_unavailable"
        return
    meta = {"checker": "smiles", "answer": "OCC.CC(=O)O"}
    assert reward.score("Answer: CC(O)=O.CCO", meta).value == 1.0  # reordered + rewritten
    assert reward.score("Answer: CCO", meta).note == "wrong"  # one fragment missing
    assert reward.score("Answer: C1CC", meta).note == "invalid_smiles"
    stereo = {"checker": "smiles", "answer": "C[C@H](N)C(=O)O"}
    assert reward.score("Answer: C[C@@H](N)C(=O)O", stereo).note == "wrong"
    mapped = {"checker": "smiles", "answer": "[CH3:1][OH:2]"}
    assert reward.score("Answer: CO", mapped).value == 1.0  # atom maps ignored
    assert reward.score("Answer: CO", {"checker": "smiles", "answer": "C1C"}).note.startswith(
        "bad_task:answer"
    )


def test_smiles_checker_abstains_without_rdkit(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    real_import = builtins.__import__

    def no_rdkit(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.startswith("rdkit"):
            raise ImportError("no rdkit")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_rdkit)
    score = ScienceAnswerReward().score("Answer: CCO", {"checker": "smiles", "answer": "CCO"})
    assert score.value is None and score.note == "unmeasured:rdkit_unavailable"


class _FakeVerifier:
    def __init__(self, fn: Any) -> None:
        self.impl = fn


def _fake_engine(monkeypatch: pytest.MonkeyPatch, verifiers: dict[str, Any]) -> list[tuple]:
    """Install a stand-in ``aidef.plugins`` whose get() serves ``verifiers``; returns the calls."""
    import sys
    import types

    calls: list[tuple] = []

    def get(kind: str, name: str) -> _FakeVerifier:
        if name not in verifiers:
            raise KeyError(name)
        fn = verifiers[name]

        def impl(output: str, gold: Any, **cfg: Any) -> Any:
            calls.append((output, gold, cfg))
            return fn(output, gold, **cfg)

        return _FakeVerifier(impl)

    plugins = types.ModuleType("aidef.plugins")
    plugins.get = get  # type: ignore[attr-defined]
    aidef = types.ModuleType("aidef")
    aidef.plugins = plugins  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "aidef", aidef)
    monkeypatch.setitem(sys.modules, "aidef.plugins", plugins)
    return calls


def test_engine_checker_delegates_to_the_data_engine_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def exact(output: str, gold: Any, **cfg: Any) -> float | None:
        if "Final answer:" not in output:
            return None
        return float(output.split("Final answer:")[-1].strip() == str(gold))

    calls = _fake_engine(monkeypatch, {"exact@v1": exact, "boom@v1": lambda o, g, **c: 1 / 0})
    reward = ScienceAnswerReward()
    meta = {"checker": "engine", "verifier": "exact@v1", "gold": "42", "verifier_cfg": '{"k": 1}'}
    assert reward.score("work...\nFinal answer: 42", meta).value == 1.0
    assert calls[-1] == ("work...\nFinal answer: 42", "42", {"k": 1})  # whole text, cfg decoded
    assert reward.score("42", meta, submitted=True).value == 1.0  # prefix added for submit
    assert calls[-1][0] == "Final answer: 42"
    assert reward.score("Final answer: 41", meta).note == "wrong"
    assert reward.score("no answer here", meta).note == "engine_unscored"  # engine None -> 0
    structured = {**meta, "gold": '{"rows": [1, 2]}', "gold_json": "1"}
    reward.score("Final answer: x", structured)
    assert calls[-1][1] == {"rows": [1, 2]}
    boom = reward.score("Final answer: 1", {**meta, "verifier": "boom@v1"})
    assert boom.value is None and boom.note == "unmeasured:engine_error:ZeroDivisionError"


def test_engine_checker_refusals_and_unavailable_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_engine(monkeypatch, {"half@v1": lambda o, g: 0.5, "odd@v1": lambda o, g: 7})
    reward = ScienceAnswerReward()
    base = {"checker": "engine", "verifier": "half@v1", "gold": "1"}
    assert reward.score("Final answer: 1", base).note == "partial"
    assert reward.score("Final answer: 1", {**base, "verifier": "odd@v1"}).value is None
    assert reward.score("x", {**base, "verifier": "nope"}).note.startswith("bad_task:verifier")
    assert reward.score("x", {**base, "verifier": "gone@v1"}).note.startswith("bad_task:verifier")
    assert reward.score("x", {**base, "verifier_cfg": "[1]"}).note.startswith(
        "bad_task:verifier_cfg"
    )
    assert reward.score("x", {**base, "gold_json": "1", "gold": "{"}).note.startswith(
        "bad_task:gold"
    )
    import sys

    monkeypatch.setitem(sys.modules, "aidef", None)  # import aidef -> ImportError
    gone = reward.score("Final answer: 1", base)
    assert gone.value is None and gone.note == "unmeasured:engine_unavailable"


def _fake_rdkit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A stand-in rdkit: lowercased, sorted fragments as the 'canonical' form; 'BAD' fails to
    parse and 'EMPTY' has no atoms -- enough to drive the smiles checker's own logic."""
    import sys
    import types

    class Atom:
        def SetAtomMapNum(self, n: int) -> None:  # noqa: N802 -- rdkit's API name
            pass

    class Mol:
        def __init__(self, text: str) -> None:
            self.text = text

        def GetNumAtoms(self) -> int:  # noqa: N802
            return 0 if self.text == "EMPTY" else len(self.text)

        def GetAtoms(self) -> list[Atom]:  # noqa: N802
            return [Atom()]

    chem = types.ModuleType("rdkit.Chem")
    chem.MolFromSmiles = lambda s: None if s == "BAD" else Mol(s)  # type: ignore[attr-defined]
    chem.MolToSmiles = lambda m, isomericSmiles=True: ".".join(  # type: ignore[attr-defined]
        sorted(p.lower() for p in m.text.split("."))
    )
    logger = types.ModuleType("rdkit.RDLogger")
    logger.DisableLog = lambda name: None  # type: ignore[attr-defined]
    rdkit = types.ModuleType("rdkit")
    rdkit.Chem = chem  # type: ignore[attr-defined]
    rdkit.RDLogger = logger  # type: ignore[attr-defined]
    for name, mod in (("rdkit", rdkit), ("rdkit.Chem", chem), ("rdkit.RDLogger", logger)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_smiles_checker_logic_with_a_stand_in_rdkit(monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_rdkit(monkeypatch)
    r = ScienceAnswerReward()
    meta = {"checker": "smiles", "answer": "OCC.CC(=O)O"}
    assert r.score("Answer: CC(=O)O.OCC", meta).value == 1.0  # fragment order is irrelevant
    assert r.score("Answer: OCC", meta).note == "wrong"
    assert r.score("Answer: BAD", meta).note == "invalid_smiles"
    assert r.score("Answer: EMPTY", meta).note == "invalid_smiles"
    assert r.score("Answer: OCC", {"checker": "smiles", "answer": "BAD"}).note.startswith(
        "bad_task:answer"
    )
    assert r.score("Answer: OCC", {"checker": "smiles", "answer": "  "}).note.startswith(
        "bad_task:answer"
    )


def test_remaining_edge_branches(monkeypatch: pytest.MonkeyPatch) -> None:
    r = ScienceAnswerReward()
    assert r.score("Answer: ((yes))", {"checker": "label", "answer": "yes"}).value == 1.0
    assert r.score("Answer: the", {"checker": "span_f1", "answers": '["a"]'}).value == 1.0
    assert r.score("Answer: 1", {"checker": "label", "answer": "1"}).value == 1.0
    assert r.score("Answer: x", {"checker": "label", "answer": 3}).note.startswith(  # type: ignore[dict-item]
        "bad_task:answer"
    )
    huge = {"checker": "numeric", "answer": 10**400}
    assert r.score("Answer: 1", huge).note.startswith("bad_task:answer")  # type: ignore[arg-type]
    for bad in ("inf", "abc"):
        assert r.score("Answer: 1", {"checker": "numeric", "answer": bad}).note.startswith(
            "bad_task:answer"
        )
    neg = {"checker": "numeric", "answer": "1", "abs_tol": "-1"}
    assert r.score("Answer: 1", neg).note.startswith("bad_task:abs_tol")
    _fake_engine(monkeypatch, {"x@v1": lambda o, g, **c: 1.0})
    eng = {"checker": "engine", "verifier": "x@v1", "gold": "1"}
    assert r.score("Final answer: 1", {**eng, "gold": 7}).note.startswith("bad_task:gold")  # type: ignore[dict-item]
    assert r.score("Final answer: 1", {**eng, "verifier_cfg": "{not"}).note.startswith(
        "bad_task:verifier_cfg"
    )
    assert r.score("x" * 9000, eng).note == "too_long"

    from collections.abc import Iterator, Mapping

    class Exploding(Mapping[str, str]):
        def __getitem__(self, key: str) -> str:
            raise RuntimeError("boom")

        def __iter__(self) -> Iterator[str]:
            raise RuntimeError("boom")

        def __len__(self) -> int:
            return 1

    assert r.score("Answer: 1", Exploding()).note == (
        "bad_task:metadata: could not score (RuntimeError)"
    )


def test_engine_checker_never_prefixes_a_message_that_already_has_a_final_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: without a submit call the whole final message arrives as submitted text; it
    must reach the verifier unchanged (the injected prefix hid the real answer)."""

    def first_marker(output: str, gold: Any, **cfg: Any) -> float | None:
        import re

        m = re.search(r"final answer\s*:\s*([^\n]*)", output, re.IGNORECASE)
        return None if m is None else float(m.group(1).strip() == str(gold))

    calls = _fake_engine(monkeypatch, {"first@v1": first_marker})
    meta = {"checker": "engine", "verifier": "first@v1", "gold": "1.02, 1.01"}
    message = "The power flow ran fine.\n\nFinal answer: 1.02, 1.01"
    assert ScienceAnswerReward().score(message, meta, submitted=True).value == 1.0
    assert calls[-1][0] == message  # unchanged
    assert ScienceAnswerReward().score("1.02, 1.01", meta, submitted=True).value == 1.0
    assert calls[-1][0] == "Final answer: 1.02, 1.01"  # a bare submission still gets the prefix
