from foundationskills.core.contract import BaseSkill, SkillContext, SkillResult
from foundationskills.core.status import Status


def test_repro_unknown_budget_key(tmp_path, monkeypatch):
    class MisspelledBudgetSkill(BaseSkill):
        name = "misspelled-budget"
        version = "1.0"
        budgets = {"wall_clock_mss": 1}

        def check_inputs(self, request, ctx):
            return []

        def run(self, request, ctx):
            return SkillResult(status=Status.PASS, payload={})

        def check_handoff(self, result, ctx):
            return []

        def diagnose(self, failure):
            raise AssertionError("diagnose should not be called")

        def must_fire_fixtures(self):
            return {}

    ticks = iter((0.0, 10.0))
    monkeypatch.setattr("time.perf_counter", lambda: next(ticks))

    result = MisspelledBudgetSkill().execute({}, SkillContext(workdir=tmp_path))

    assert result.status is Status.REFUSED
    assert result.refusal is not None
    assert "wall_clock_mss" in result.refusal
