"""Shared contracts and fixtures for executable skill verification."""

from foundationskills.verification.contract import (
    SOURCES,
    VERDICTS,
    Acceptance,
    PostconditionResult,
    RawVerdict,
    evaluate_postconditions,
    load_acceptance,
)
from foundationskills.verification.fixtures import (
    REQUIRED_KINDS,
    Fixture,
    QualificationReport,
    coverage_problems,
    load_fixtures,
)

__all__ = [
    "VERDICTS",
    "SOURCES",
    "PostconditionResult",
    "Acceptance",
    "load_acceptance",
    "RawVerdict",
    "evaluate_postconditions",
    "REQUIRED_KINDS",
    "Fixture",
    "load_fixtures",
    "coverage_problems",
    "QualificationReport",
]
