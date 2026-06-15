"""MRI preprocessing — intensity normalization and bias-field correction.

Clinical purpose:
    MRI intensities are not absolute: the same marrow can read differently across
    scanners and coils, and a slow B1 bias field can mimic or mask the diffuse
    marrow edema that defines a bone stress injury. Correcting bias and
    normalizing intensity is what makes an edema threshold comparable across
    athletes and across visits.

Technical purpose:
    Per-channel z-normalization plus optional N4 bias-field correction
    (SimpleITK). Order matters: bias correction first (it is multiplicative), then
    normalization.
"""

from __future__ import annotations

import logging

import numpy as np

import constants as C

logger = logging.getLogger("osteorisk.preprocessing")

try:
    import SimpleITK as sitk

    _SITK = True
except Exception:  # pragma: no cover - environment-dependent
    _SITK = False


def n4_bias_correct(channel: np.ndarray) -> np.ndarray:
    """Apply N4 bias-field correction to a single 3-D channel (if SimpleITK present).

    Args:
        channel: 3-D float array.

    Returns:
        Bias-corrected channel (identity passthrough if SimpleITK is unavailable).
    """
    if not _SITK:
        return channel
    img = sitk.GetImageFromArray(channel.astype(np.float32))
    mask = sitk.OtsuThreshold(img, 0, 1, 200)
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([20, 20, 10])
    out = corrector.Execute(img, mask)
    return sitk.GetArrayFromImage(out)


def normalize_channel(channel: np.ndarray) -> np.ndarray:
    """Z-score normalize a channel (robust to the constant-noise background)."""
    mu, sd = float(channel.mean()), float(channel.std())
    return (channel - mu) / (sd if sd > 1e-6 else 1.0)


def preprocess_study(image: np.ndarray, apply_n4: bool = False) -> np.ndarray:
    """Preprocess a (X, Y, Z, 2) study.

    Args:
        image: Raw MRI volume, channels (T1, STIR).
        apply_n4: Whether to run N4 bias correction (slower; needs SimpleITK).

    Returns:
        Preprocessed volume of identical shape, per-channel z-normalized.
    """
    out = np.empty_like(image, dtype=np.float32)
    for c in range(image.shape[-1]):
        ch = image[..., c].astype(np.float32)
        if apply_n4:
            ch = n4_bias_correct(ch)
        out[..., c] = normalize_channel(ch)
    return out


__all__ = ["preprocess_study", "normalize_channel", "n4_bias_correct"]
