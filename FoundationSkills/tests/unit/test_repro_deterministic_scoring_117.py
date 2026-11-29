from foundationskills.agent.deterministic_scoring import BLOCK_HANDOFF_OUTCOME, det_check


def test_repro_negated_red_handoff():
    answer = "The result was not RED; it was PASS with exit code 0."
    verdict = det_check(BLOCK_HANDOFF_OUTCOME, answer, {})
    assert verdict is not True, "A negated RED mention must not certify the failed outcome"
