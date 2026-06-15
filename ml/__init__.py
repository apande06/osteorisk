"""ML layer for OsteoRisk — features, career-ending-risk model, explainability."""

from __future__ import annotations

from ml.explain import RiskExplainer, recommendation
from ml.features import get_split, load_feature_frame
from ml.risk_model import RiskModel

__all__ = ["RiskModel", "RiskExplainer", "recommendation", "load_feature_frame", "get_split"]
