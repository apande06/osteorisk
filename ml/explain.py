"""Explainability for the career-ending-risk model.

Clinical purpose:
    A risk score is only actionable if the clinician can see *why* — and, crucially,
    which drivers are **modifiable**. Training-load spikes, low energy availability,
    and vitamin-D deficiency can be changed this week; a high-risk anatomic site
    cannot. Surfacing the ranked drivers turns a number into a care plan.

Technical purpose:
    SHAP TreeExplainer when available, with a transparent importance x deviation
    fallback so the system explains every prediction even without SHAP installed.

Reference: Lundberg & Lee, "A Unified Approach to Interpreting Model Predictions",
NeurIPS 2017.
"""

from __future__ import annotations

import logging

import numpy as np

import constants as C
from data.schemas import RiskTier

logger = logging.getLogger("osteorisk.explain")

try:
    import shap

    _SHAP = True
except Exception:  # pragma: no cover
    _SHAP = False

# Human-readable names + whether each driver is clinically modifiable.
FEATURE_LABELS: dict[str, str] = {
    "fredericson_grade": "MRI injury grade",
    "edema_volume_mm3": "bone-marrow edema burden",
    "fracture_line": "fracture line on MRI",
    "cortical_thickness_mm": "cortical thickness",
    "section_modulus_mm3": "bone bending strength",
    "site_high_risk": "high-risk injury site",
    "age": "age",
    "sex_female": "sex",
    "prior_bsi_count": "prior stress injuries",
    "acwr": "training-load ratio (ACWR)",
    "energy_availability_low": "low energy availability (RED-S)",
    "bmd_z_score": "bone mineral density",
    "vitamin_d_ngml": "vitamin D",
}
MODIFIABLE: dict[str, str] = {
    "acwr": "reduce acute training spikes (target ACWR 0.8-1.3)",
    "energy_availability_low": "address low energy availability / RED-S with sports nutrition",
    "vitamin_d_ngml": "correct vitamin-D deficiency",
    "bmd_z_score": "optimize bone mineral density (nutrition, endocrine work-up)",
}


class RiskExplainer:
    """Per-prediction feature attribution (SHAP or fallback)."""

    def __init__(self, model, x_background: np.ndarray) -> None:
        self.model = model
        self.mean = x_background.mean(axis=0)
        self.std = x_background.std(axis=0) + 1e-6
        self._tree = None
        if _SHAP:
            try:
                self._tree = shap.TreeExplainer(model)
            except Exception as exc:  # pragma: no cover
                logger.debug("SHAP TreeExplainer unavailable: %s", exc)

    def contributions(self, x: np.ndarray) -> np.ndarray:
        """Signed per-feature contribution for one sample."""
        if self._tree is not None:
            vals = np.asarray(self._tree.shap_values(x[None, :]))
            return _squeeze_shap(vals, len(x))
        importances = getattr(self.model, "feature_importances_", np.ones(len(x)))
        return importances * (x - self.mean) / self.std

    def top_factors(self, x: np.ndarray, k: int = 4) -> list[tuple[str, float]]:
        """Top-k drivers as ``(feature_name, signed_contribution)``."""
        c = self.contributions(x)
        order = np.argsort(-np.abs(c))[:k]
        return [(C.ALL_FEATURES[i], float(c[i])) for i in order]


def _squeeze_shap(vals: np.ndarray, n_features: int) -> np.ndarray:
    """Normalize the various SHAP return shapes to a (n_features,) vector."""
    arr = np.asarray(vals)
    arr = arr.reshape(-1) if arr.size == n_features else arr.reshape(arr.shape[-1] if arr.ndim else n_features)
    if arr.shape[-1] != n_features:
        arr = np.asarray(vals).reshape(-1)[:n_features]
    return arr[:n_features]


def recommendation(tier: RiskTier, factors: list[tuple[str, float]]) -> str:
    """Compose a clinical recommendation from the tier and the ranked drivers."""
    base = {
        RiskTier.CRITICAL: (
            "Protected weight-bearing and urgent sports-medicine referral; consider CT or "
            "repeat MRI to exclude progression to a complete fracture."
        ),
        RiskTier.ELEVATED: (
            "Off-load the limb and modify training; formal bone-health work-up (BMD, "
            "endocrine, energy availability)."
        ),
        RiskTier.MONITOR: (
            "Increase surveillance and address modifiable risk factors; repeat MRI in 4-6 weeks."
        ),
        RiskTier.LOW: "Routine monitoring; maintain load management and bone-health basics.",
    }[tier]
    tips = [MODIFIABLE[name] for name, _ in factors if name in MODIFIABLE]
    if tips:
        base += " Modifiable targets: " + "; ".join(dict.fromkeys(tips)) + "."
    return base


def humanize(factors: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """Relabel raw feature names to clinician-facing names for display."""
    return [(FEATURE_LABELS.get(name, name), round(val, 3)) for name, val in factors]


__all__ = ["RiskExplainer", "recommendation", "humanize", "FEATURE_LABELS", "MODIFIABLE"]
