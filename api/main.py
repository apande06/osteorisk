"""OsteoRisk FastAPI service — end-to-end MRI -> risk inference.

Clinical purpose:
    Exposes the full pipeline a sports-medicine team would call: hand a study to
    ``/predict`` and get back the segmentation-derived biomarkers, the
    career-ending-risk probability, the tier, the ranked drivers, and a concrete
    recommendation — the same chain a clinician follows from scan to plan.

Technical purpose:
    Lifespan-loaded models (classical segmenter + risk model), Pydantic response
    models, and RFC 7807-style error bodies.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

import constants as C
from data.dataset import load_study
from data.schemas import BoneFeatures, RiskPrediction
from exceptions import AthleteNotFoundError, ModelNotTrainedError, OsteoRiskError
from imaging.biomarkers import extract_biomarkers
from imaging.segmentation import ClassicalSegmenter
from ml.risk_model import RiskModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("osteorisk.api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the risk model, segmenter, and clinical table on startup."""
    app.state.segmenter = ClassicalSegmenter()
    app.state.risk = RiskModel().load()
    app.state.clinical = pd.read_csv(C.CLINICAL_CSV).set_index("athlete_id")
    logger.info("OsteoRisk API ready (%d athletes)", len(app.state.clinical))
    yield


app = FastAPI(
    title="OsteoRisk API",
    description="MRI-based career-ending bone-stress-injury risk prediction for athletes",
    version="1.0.0",
    lifespan=lifespan,
)


def _feature_vector(biomarkers: BoneFeatures, clinical_row: pd.Series) -> np.ndarray:
    """Assemble the model feature vector (imaging + clinical) in canonical order."""
    bm = biomarkers.model_dump()
    values = {
        "fredericson_grade": bm["fredericson_grade"],
        "edema_volume_mm3": bm["edema_volume_mm3"],
        "fracture_line": int(bm["fracture_line"]),
        "cortical_thickness_mm": bm["cortical_thickness_mm"],
        "section_modulus_mm3": bm["section_modulus_mm3"],
        "site_high_risk": int(bm["site_high_risk"]),
        "age": float(clinical_row["age"]),
        "sex_female": int(clinical_row["sex_female"]),
        "prior_bsi_count": float(clinical_row["prior_bsi_count"]),
        "acwr": float(clinical_row["acwr"]),
        "energy_availability_low": int(clinical_row["energy_availability_low"]),
        "bmd_z_score": float(clinical_row["bmd_z_score"]),
        "vitamin_d_ngml": float(clinical_row["vitamin_d_ngml"]),
    }
    return np.array([values[f] for f in C.ALL_FEATURES], dtype=np.float32)


@app.get("/health", tags=["system"])
async def health() -> dict:
    """Liveness + model-load status."""
    return {"status": "ok", "service": "osteorisk-api", "version": "1.0.0"}


@app.get("/athletes", tags=["athletes"])
async def list_athletes(request: Request) -> list[str]:
    """List all athlete ids in the dataset."""
    return list(request.app.state.clinical.index)


@app.get("/athletes/{athlete_id}/biomarkers", response_model=BoneFeatures, tags=["athletes"])
async def get_biomarkers(athlete_id: str, request: Request) -> BoneFeatures:
    """Segment the athlete's study and return the imaging biomarkers."""
    clinical = request.app.state.clinical
    if athlete_id not in clinical.index:
        raise AthleteNotFoundError(athlete_id)
    image, _ = load_study(athlete_id)
    mask = request.app.state.segmenter.segment(image)
    return extract_biomarkers(athlete_id, image, mask, bool(clinical.loc[athlete_id, "site_high_risk"]))


@app.post("/predict/{athlete_id}", response_model=RiskPrediction, tags=["risk"])
async def predict(athlete_id: str, request: Request) -> RiskPrediction:
    """Run the full MRI -> segmentation -> biomarkers -> risk chain for an athlete."""
    clinical = request.app.state.clinical
    if athlete_id not in clinical.index:
        raise AthleteNotFoundError(athlete_id)
    row = clinical.loc[athlete_id]
    image, _ = load_study(athlete_id)
    mask = request.app.state.segmenter.segment(image)
    biomarkers = extract_biomarkers(athlete_id, image, mask, bool(row["site_high_risk"]))
    vector = _feature_vector(biomarkers, row)
    return request.app.state.risk.predict(athlete_id, vector, predicted_grade=biomarkers.fredericson_grade)


@app.exception_handler(AthleteNotFoundError)
async def _not_found(request: Request, exc: AthleteNotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, media_type="application/problem+json", content={
        "type": "https://osteorisk.health/problems/athlete-not-found",
        "title": "Athlete not found", "status": 404, "detail": str(exc),
    })


@app.exception_handler(ModelNotTrainedError)
async def _not_trained(request: Request, exc: ModelNotTrainedError) -> JSONResponse:
    return JSONResponse(status_code=503, media_type="application/problem+json", content={
        "type": "https://osteorisk.health/problems/model-not-trained",
        "title": "Model not trained", "status": 503, "detail": str(exc),
    })


@app.exception_handler(OsteoRiskError)
async def _domain(request: Request, exc: OsteoRiskError) -> JSONResponse:
    return JSONResponse(status_code=400, media_type="application/problem+json", content={
        "type": "https://osteorisk.health/problems/domain-error",
        "title": "OsteoRisk error", "status": 400, "detail": str(exc),
    })
