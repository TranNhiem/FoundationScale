import pytest

from foundationscale.agentic_rl.rewards.judge import (
    CalibrationReport,
    Criterion,
    JudgeCalibrationRefusal,
    Rubric,
    require_calibrated,
)


def test_repro_zero_evidence_calibration(tmp_path):
    rubric = Rubric(
        "rubric",
        (Criterion("quality", "Overall answer quality", 1.0),),
        "",
    )
    report_path = tmp_path / "calibration.json"
    CalibrationReport(
        rubric_id=rubric.rubric_id,
        n=0,
        agreement=1.0,
        threshold=0.5,
    ).to_json(report_path)

    with pytest.raises(JudgeCalibrationRefusal):
        require_calibrated(str(report_path), rubric, 0.9, min_n=0)
