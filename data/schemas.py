"""Pydantic v2 data models — the typed contract across OsteoRisk.

Clinical purpose:
    These models encode what a *valid* athlete record, imaging-biomarker set, and
    risk prediction look like. Range validators reject physiologically impossible
    values (a Fredericson grade of 9, a negative cortical thickness) at the
    boundary so corrupt data never reaches the model or a clinician's screen.

Technical purpose:
    Shared schemas used by the simulator, dataset builder, biomarker extractor,
    risk model, and API.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field

import constants as C


class RiskTier(str, Enum):
    """Career-ending-injury risk escalation ladder."""

    LOW = "LOW"
    MONITOR = "MONITOR"
    ELEVATED = "ELEVATED"
    CRITICAL = "CRITICAL"


class AthleteRecord(BaseModel):
    """Clinical, training-load, and outcome record for one athlete-study.

    Clinical note:
        ``career_ending`` is the supervised target — progression of the current
        bone stress injury to a displaced fracture / non-union that ends or
        materially threatens the athlete's career. ``months_to_injury`` supports a
        time-to-event view.
    """

    model_config = ConfigDict(json_schema_extra={"example": {
        "athlete_id": "ATH0042", "sport": "distance_running", "age": 21,
        "sex_female": True, "site": "anterior_tibial_cortex", "prior_bsi_count": 2,
        "acwr": 1.7, "energy_availability_low": True, "bmd_z_score": -1.8,
        "vitamin_d_ngml": 18.0, "career_ending": True, "months_to_injury": 4.0,
    }})

    athlete_id: str = Field(..., min_length=1)
    sport: str
    age: int = Field(..., ge=14, le=45)
    sex_female: bool
    site: str = Field(..., description="Anatomic site of the index BSI")
    prior_bsi_count: int = Field(..., ge=0, le=20)
    acwr: float = Field(..., ge=0.0, le=4.0, description="Acute:chronic workload ratio")
    energy_availability_low: bool = Field(..., description="RED-S / low energy availability")
    bmd_z_score: float = Field(..., ge=-5.0, le=5.0)
    vitamin_d_ngml: float = Field(..., ge=0.0, le=120.0)
    career_ending: Optional[bool] = Field(None, description="Supervised outcome label")
    months_to_injury: Optional[float] = Field(None, ge=0.0, le=60.0)


class BoneFeatures(BaseModel):
    """Imaging biomarkers extracted from a segmented MRI study."""

    athlete_id: str
    fredericson_grade: int = Field(..., ge=0, le=4)
    edema_volume_mm3: float = Field(..., ge=0.0)
    fracture_line: bool
    cortical_thickness_mm: float = Field(..., ge=0.0, le=15.0)
    section_modulus_mm3: float = Field(..., ge=0.0, description="Bending-strength proxy")
    site_high_risk: bool


class SegmentationMetrics(BaseModel):
    """Per-study segmentation quality (vs. ground-truth masks)."""

    athlete_id: str
    dice_cortical: float = Field(..., ge=0.0, le=1.0)
    dice_marrow: float = Field(..., ge=0.0, le=1.0)
    dice_edema: float = Field(..., ge=0.0, le=1.0)
    mean_dice: float = Field(..., ge=0.0, le=1.0)


class RiskPrediction(BaseModel):
    """Career-ending-injury risk output with explanation and recommendation.

    Clinical note:
        ``top_factors`` carries the model's SHAP-ranked drivers so a clinician can
        see *why* an athlete is flagged — and which factors are modifiable
        (training load, energy availability, vitamin D) versus fixed (site).
    """

    athlete_id: str
    risk_probability: float = Field(..., ge=0.0, le=1.0)
    tier: RiskTier
    predicted_grade: Optional[int] = Field(None, ge=0, le=4)
    top_factors: list[tuple[str, float]] = Field(
        default_factory=list, description="(feature, signed SHAP contribution), ranked"
    )
    recommendation: str


def tier_for_probability(p: float) -> RiskTier:
    """Map a risk probability to its clinical tier using the cited thresholds."""
    if p >= C.RISK_CRITICAL_THRESHOLD:
        return RiskTier.CRITICAL
    if p >= C.RISK_ELEVATED_THRESHOLD:
        return RiskTier.ELEVATED
    if p >= C.RISK_MONITOR_THRESHOLD:
        return RiskTier.MONITOR
    return RiskTier.LOW


__all__ = [
    "RiskTier",
    "AthleteRecord",
    "BoneFeatures",
    "SegmentationMetrics",
    "RiskPrediction",
    "tier_for_probability",
]
