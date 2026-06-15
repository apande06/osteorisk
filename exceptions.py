"""Custom exception hierarchy for OsteoRisk.

Clinical purpose:
    In a system that informs decisions about an elite athlete's career, failure
    modes must be explicit. "We have never trained a risk model" is a different
    operational state from "this athlete has no scan on file" or "this MRI volume
    is malformed", and each demands a different response.

Technical purpose:
    A small typed hierarchy so callers (and any future API) can react precisely.
"""

from __future__ import annotations


class OsteoRiskError(Exception):
    """Base class for all OsteoRisk domain errors."""


class AthleteNotFoundError(OsteoRiskError):
    """Raised when an athlete_id has no record in the dataset."""

    def __init__(self, athlete_id: str) -> None:
        self.athlete_id = athlete_id
        super().__init__(f"No athlete found with id '{athlete_id}'.")


class InvalidScanError(OsteoRiskError):
    """Raised when an MRI volume has the wrong shape, channels, or dtype.

    Clinical note:
        Silently scoring a malformed scan could produce a falsely reassuring risk
        estimate for an athlete who actually harbours a high-grade injury.
    """

    def __init__(self, detail: str) -> None:
        super().__init__(f"Invalid MRI scan: {detail}")


class InsufficientDataError(OsteoRiskError):
    """Raised when there are too few labelled studies to train/evaluate safely."""

    def __init__(self, have: int, need: int) -> None:
        self.have = have
        self.need = need
        super().__init__(f"Have {have} studies but {need} are required.")


class ModelNotTrainedError(OsteoRiskError):
    """Raised when an inference path needs a model artifact that is missing."""

    def __init__(self, artifact: str, path: str | None = None) -> None:
        self.artifact = artifact
        self.path = path
        suffix = f" (expected at '{path}')" if path else ""
        super().__init__(f"Required model artifact '{artifact}' is not available{suffix}.")


__all__ = [
    "OsteoRiskError",
    "AthleteNotFoundError",
    "InvalidScanError",
    "InsufficientDataError",
    "ModelNotTrainedError",
]
