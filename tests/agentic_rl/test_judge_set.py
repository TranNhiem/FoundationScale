from __future__ import annotations

import asyncio
import hashlib
import json
from types import SimpleNamespace

import pytest

from foundationscale.agentic_rl.rewards.judge import JudgeCalibrationRefusal, JudgeParseError
from foundationscale.agentic_rl.rewards.judge_set import (
    RubricSet,
    RubricSetRewardFn,
    require_set_calibrated,
)


def _rubric(path, rubric_id, criterion="accuracy"):
    document = {
        "rubric_id": rubric_id,
        "instructions": "Score the answer.",
        "criteria": [{"name": criterion, "description": "Quality", "weight": 1.0}],
    }
    path.write_text(json.dumps(document), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _manifest(root, entries):
    path = root / "manifest.json"
    path.write_text(json.dumps({"rubric_set_id": "physics", "rubrics": entries}), encoding="utf-8")
    return path


def _set(tmp_path):
    entries = []
    for rubric_id, criterion in (("mechanics", "accuracy"), ("circuits", "units")):
        digest = _rubric(tmp_path / f"{rubric_id}.json", rubric_id, criterion)
        entries.append({"rubric_id": rubric_id, "path": f"{rubric_id}.json", "sha256": digest})
    return RubricSet.load(_manifest(tmp_path, entries))


def _task(metadata):
    return SimpleNamespace(
        metadata=metadata, messages=[{"role": "user", "content": "Solve the problem."}]
    )


def _report(tmp_path, rubric_set, **updates):
    document = {
        "rubric_set_id": rubric_set.rubric_set_id,
        "rubric_set_digest": rubric_set.digest,
        "judge_model": "judge-v1",
        "agreement": 0.9,
        "n": 4,
        "threshold": 0.5,
    }
    document.update(updates)
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return str(path)


class FakeClient:
    def __init__(self):
        self.seen = []

    async def complete(self, messages, *, json_schema):
        names = tuple(json_schema["properties"]["criteria"]["properties"])
        self.seen.append(names)
        values = {"accuracy": 0.8, "units": 0.25}
        scores = {name: values[name] for name in names}
        return json.dumps({"criteria": scores, "rationale": "ok"})


def test_good_manifest(tmp_path):
    rubric_set = _set(tmp_path)
    assert rubric_set.rubric_set_id == "physics"
    assert rubric_set.ids == ("circuits", "mechanics")
    assert rubric_set.get("mechanics").criteria[0].name == "accuracy"
    assert len(rubric_set.digest) == 64
    assert RubricSet.load(tmp_path / "manifest.json").digest == rubric_set.digest


def test_sha_mismatch(tmp_path):
    _rubric(tmp_path / "r.json", "mechanics")
    entry = {"rubric_id": "mechanics", "path": "r.json", "sha256": "0" * 64}
    with pytest.raises(JudgeParseError, match="sha256"):
        RubricSet.load(_manifest(tmp_path, [entry]))


def test_id_mismatch(tmp_path):
    digest = _rubric(tmp_path / "r.json", "actual")
    entry = {"rubric_id": "expected", "path": "r.json", "sha256": digest}
    with pytest.raises(JudgeParseError, match="rubric_id"):
        RubricSet.load(_manifest(tmp_path, [entry]))


def test_duplicate_id(tmp_path):
    entries = []
    for filename in ("a.json", "b.json"):
        digest = _rubric(tmp_path / filename, "same")
        entries.append({"rubric_id": "same", "path": filename, "sha256": digest})
    with pytest.raises(JudgeParseError, match="unique"):
        RubricSet.load(_manifest(tmp_path, entries))


def test_path_escape(tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    digest = _rubric(tmp_path / "outside.json", "mechanics")
    entry = {"rubric_id": "mechanics", "path": "../outside.json", "sha256": digest}
    with pytest.raises(JudgeParseError, match="path"):
        RubricSet.load(_manifest(root, [entry]))


def test_dispatch_uses_each_rubrics_schema(tmp_path):
    rubric_set = _set(tmp_path)
    client = FakeClient()
    reward = RubricSetRewardFn(rubric_set, client, decode=lambda ids: "")
    outcome = SimpleNamespace(submitted_answer="candidate")

    async def run():
        first = await reward.score(_task({"rubric_id": "mechanics"}), outcome)
        second = await reward.score(_task({"rubric_id": "circuits"}), outcome)
        return first, second

    first, second = asyncio.run(run())
    assert first.value == pytest.approx(0.8)
    assert second.value == pytest.approx(0.25)
    assert client.seen == [("accuracy",), ("units",)]


def test_reward_fn_cache_is_reused(tmp_path):
    client = FakeClient()
    reward = RubricSetRewardFn(_set(tmp_path), client, decode=lambda ids: "")
    task = _task({"rubric_id": "mechanics"})
    outcome = SimpleNamespace(submitted_answer="candidate")
    asyncio.run(reward.score(task, outcome))
    cached = reward._cache["mechanics"]
    asyncio.run(reward.score(task, outcome))
    assert len(reward._cache) == 1
    assert reward._cache["mechanics"] is cached


@pytest.mark.parametrize("metadata", [{}, {"rubric_id": 7}, {"rubric_id": "unknown"}])
def test_bad_task_rubric_id_is_a_data_error(tmp_path, metadata):
    client = FakeClient()
    reward = RubricSetRewardFn(_set(tmp_path), client, decode=lambda ids: "")
    outcome = SimpleNamespace(submitted_answer="candidate")
    with pytest.raises(JudgeParseError, match=r"task\.metadata\['rubric_id'\]"):
        asyncio.run(reward.score(_task(metadata), outcome))
    assert client.seen == []


def test_set_calibration_accepts(tmp_path):
    rubric_set = _set(tmp_path)
    path = _report(tmp_path, rubric_set)
    report = require_set_calibrated(path, rubric_set, "judge-v1", min_agreement=0.75, min_n=2)
    assert report["n"] == 4


@pytest.mark.parametrize(
    ("updates", "field"),
    [
        ({"rubric_set_digest": "0" * 64}, "rubric_set_digest"),
        ({"judge_model": "other"}, "judge_model"),
        ({"agreement": 0.5}, "agreement"),
        ({"n": 1}, "n"),
    ],
)
def test_set_calibration_refuses(tmp_path, updates, field):
    rubric_set = _set(tmp_path)
    path = _report(tmp_path, rubric_set, **updates)
    with pytest.raises(JudgeCalibrationRefusal, match=field):
        require_set_calibrated(path, rubric_set, "judge-v1", min_agreement=0.75, min_n=2)


def _good_entry(tmp_path, rubric_id="mechanics"):
    digest = _rubric(tmp_path / f"{rubric_id}.json", rubric_id)
    return {"rubric_id": rubric_id, "path": f"{rubric_id}.json", "sha256": digest}


@pytest.mark.parametrize(
    ("document", "field"),
    [
        ("{not json", "manifest_path"),
        ([], "document"),
        ({"rubric_set_id": "", "rubrics": []}, "rubric_set_id"),
        ({"rubric_set_id": "s", "rubrics": []}, "rubrics"),
        ({"rubric_set_id": "s", "rubrics": ["x"]}, "rubrics[0]"),
        ({"rubric_set_id": "s", "rubrics": [{"rubric_id": "a", "path": "a", "sha256": "zz"}]},
         "rubrics[0].sha256"),
        ({"rubric_set_id": "s", "rubrics": [{"rubric_id": "a", "path": "a\x00b",
                                             "sha256": "0" * 64}]}, "rubrics[0].path"),
    ],
)  # fmt: skip
def test_malformed_manifests_are_refused_naming_the_field(tmp_path, document, field):
    path = tmp_path / "manifest.json"
    path.write_text(document if isinstance(document, str) else json.dumps(document))
    with pytest.raises(
        JudgeParseError, match=f"field '{field.replace('[', '.').replace(']', '.')}"
    ):
        RubricSet.load(path)


def test_unreadable_and_non_rubric_files_are_refused(tmp_path):
    (tmp_path / "adir").mkdir()
    entry = {"rubric_id": "a", "path": "adir", "sha256": "0" * 64}
    with pytest.raises(JudgeParseError, match="is unreadable"):
        RubricSet.load(_manifest(tmp_path, [entry]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"rubric_id": "bad"}))
    digest = hashlib.sha256(bad.read_bytes()).hexdigest()
    entry = {"rubric_id": "bad", "path": "bad.json", "sha256": digest}
    with pytest.raises(JudgeParseError, match="does not load as a Rubric"):
        RubricSet.load(_manifest(tmp_path, [entry]))
    good = RubricSet.load(_manifest(tmp_path, [_good_entry(tmp_path)]))
    assert "mechanics" in good and 3 not in good


@pytest.mark.parametrize(
    ("kwargs", "field"),
    [
        ({"rubric_set": "not-a-set"}, "rubric_set"),
        ({"judge_model": ""}, "judge_model"),
        ({"min_agreement": float("nan")}, "min_agreement"),
        ({"min_agreement": True}, "min_agreement"),
        ({"min_n": -1}, "min_n"),
    ],
)
def test_set_calibration_argument_refusals(tmp_path, kwargs, field):
    rubric_set = _set(tmp_path)
    args = {"rubric_set": rubric_set, "judge_model": "judge-v1", "min_agreement": 0.8,
            "min_n": 1, **kwargs}  # fmt: skip
    with pytest.raises(JudgeParseError, match=f"field '{field}'"):
        require_set_calibrated(
            _report(tmp_path, rubric_set), args.pop("rubric_set"), args.pop("judge_model"), **args
        )


@pytest.mark.parametrize(
    ("content", "field"),
    [
        ("[]", "report.document"),
        (json.dumps({"rubric_set_id": "physics"}), "report.rubric_set_digest"),
    ],
)
def test_set_calibration_document_refusals(tmp_path, content, field):
    rubric_set = _set(tmp_path)
    path = tmp_path / "calibration.json"
    path.write_text(content)
    with pytest.raises(JudgeCalibrationRefusal, match=f"field '{field}'"):
        require_set_calibrated(path, rubric_set, "judge-v1", min_agreement=0.8, min_n=1)


@pytest.mark.parametrize(
    ("updates", "field"),
    [({"agreement": "high"}, "report.agreement"), ({"n": True}, "report.n")],
)
def test_set_calibration_value_type_refusals(tmp_path, updates, field):
    rubric_set = _set(tmp_path)
    with pytest.raises(JudgeCalibrationRefusal, match=f"field '{field}'"):
        require_set_calibrated(
            _report(tmp_path, rubric_set, **updates), rubric_set, "judge-v1",
            min_agreement=0.8, min_n=1,
        )  # fmt: skip
