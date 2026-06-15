"""Career-ending-injury risk model — gradient-boosted trees on fused features.

Clinical purpose:
    This is the model that answers the question the medical team cares about:
    given this athlete's MRI and context, how likely is the current bone stress
    injury to become career-ending — and what should we do about it now? It fuses
    imaging biomarkers (grade, edema, geometry) with the systemic drivers of bone
    failure (training load, energy availability, BMD, vitamin D).

Technical purpose:
    A scikit-learn ``GradientBoostingClassifier`` trained on subject-level splits,
    persisted with metrics, and wrapped to emit a tiered, explained
    :class:`RiskPrediction`.

Usage:
    python ml/risk_model.py
"""

from __future__ import annotations

import json
import logging
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

import constants as C
from data.schemas import RiskPrediction, tier_for_probability
from exceptions import ModelNotTrainedError
from ml.explain import RiskExplainer, recommendation
from ml.features import get_split, load_feature_frame

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("osteorisk.risk_model")

_MODEL_PATH = C.MODELS_DIR / "risk_model.pkl"
_METRICS_PATH = C.MODELS_DIR / "risk_metrics.json"


class RiskModel:
    """Trainable, explainable wrapper around the gradient-boosted risk classifier."""

    def __init__(self) -> None:
        self.model: GradientBoostingClassifier | None = None
        self.explainer: RiskExplainer | None = None

    # --------------------------------------------------------------- train
    def train(self) -> dict[str, float]:
        """Fit on the train split and report validation + test metrics."""
        df = load_feature_frame()
        x_tr, y_tr, _ = get_split(df, "train")
        x_va, y_va, _ = get_split(df, "val")
        x_te, y_te, _ = get_split(df, "test")

        self.model = GradientBoostingClassifier(
            n_estimators=C.RISK_N_ESTIMATORS,
            learning_rate=C.RISK_LEARNING_RATE,
            max_depth=C.RISK_MAX_DEPTH,
            random_state=C.RANDOM_SEED,
        )
        self.model.fit(x_tr, y_tr)
        self.explainer = RiskExplainer(self.model, x_tr)

        metrics = {
            "val_auc": _safe_auc(y_va, self.predict_proba(x_va)),
            "val_ap": _safe_ap(y_va, self.predict_proba(x_va)),
            "test_auc": _safe_auc(y_te, self.predict_proba(x_te)),
            "test_ap": _safe_ap(y_te, self.predict_proba(x_te)),
            "n_train": int(len(y_tr)),
            "n_test": int(len(y_te)),
            "test_positives": int(y_te.sum()),
        }
        self._save(metrics)
        logger.info(
            "Risk model | val AUC=%.3f | test AUC=%.3f | test AP=%.3f (n_test=%d, pos=%d)",
            metrics["val_auc"], metrics["test_auc"], metrics["test_ap"],
            metrics["n_test"], metrics["test_positives"],
        )
        return metrics

    # ------------------------------------------------------------- predict
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Probability of a career-ending outcome for each row of ``x``."""
        self._require()
        return self.model.predict_proba(x)[:, 1]

    def predict(
        self, athlete_id: str, feature_row: np.ndarray, predicted_grade: int | None = None
    ) -> RiskPrediction:
        """Produce a full tiered, explained prediction for one athlete.

        Args:
            athlete_id: Subject id.
            feature_row: Feature vector in :data:`constants.ALL_FEATURES` order.
            predicted_grade: Imaging-derived Fredericson grade, if available.

        Returns:
            A :class:`RiskPrediction`.
        """
        self._require()
        p = float(self.predict_proba(feature_row[None, :])[0])
        tier = tier_for_probability(p)
        factors = self.explainer.top_factors(feature_row) if self.explainer else []
        return RiskPrediction(
            athlete_id=athlete_id,
            risk_probability=round(p, 4),
            tier=tier,
            predicted_grade=predicted_grade,
            top_factors=factors,
            recommendation=recommendation(tier, factors),
        )

    # ------------------------------------------------------------ persistence
    def _save(self, metrics: dict) -> None:
        C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        with open(_MODEL_PATH, "wb") as fh:
            pickle.dump(self.model, fh)
        _METRICS_PATH.write_text(json.dumps(metrics, indent=2))
        logger.info("Saved risk_model.pkl + risk_metrics.json")

    def load(self) -> "RiskModel":
        """Load the trained model and rebuild the explainer.

        Raises:
            ModelNotTrainedError: If the model artifact is missing.
        """
        if not _MODEL_PATH.exists():
            raise ModelNotTrainedError("risk_model", str(_MODEL_PATH))
        with open(_MODEL_PATH, "rb") as fh:
            self.model = pickle.load(fh)
        try:
            x_tr, _, _ = get_split(load_feature_frame(), "train")
            self.explainer = RiskExplainer(self.model, x_tr)
        except Exception:  # pragma: no cover - explainer is best-effort
            self.explainer = None
        return self

    def _require(self) -> None:
        if self.model is None:
            raise ModelNotTrainedError("risk_model", str(_MODEL_PATH))


def _safe_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def _safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


if __name__ == "__main__":
    RiskModel().train()
