"""Imaging biomarker extraction from a segmented MRI study.

Clinical purpose:
    These are the numbers a radiologist and sports-medicine physician actually
    reason about: the Fredericson grade (how advanced the injury is), the edema
    burden (how much bone is reacting), whether a fracture line has appeared, and
    the bone's geometric strength (cortical thickness and section modulus — the
    bending-resistance that determines whether a stress reaction will progress).
    Recovering them from pixels is what turns a segmentation into a decision.

Technical purpose:
    Pure NumPy/SciPy; consumes a label volume (ground-truth or predicted) plus the
    image and returns a :class:`BoneFeatures`.
"""

from __future__ import annotations

import logging

import numpy as np

import constants as C
from data.schemas import BoneFeatures

logger = logging.getLogger("osteorisk.biomarkers")

_VOX_MM3 = C.VOXEL_SPACING_MM ** 3
_FRACTURE_T1_DARK = (C.INTENSITY["T1"]["edema"] + C.INTENSITY["T1"]["cortical_bone"]) / 2.0
_T1_VISIBLE_MARGIN = 40.0


def _annulus_geometry(mask: np.ndarray) -> tuple[float, float]:
    """Estimate outer/inner bone radii (voxels) from the largest-bone slice."""
    bone = np.isin(mask, (C.CORTEX_LABEL, C.MARROW_LABEL, C.EDEMA_LABEL))
    inner = np.isin(mask, (C.MARROW_LABEL, C.EDEMA_LABEL))
    per_slice = bone.sum(axis=(0, 1))
    if per_slice.max() == 0:
        return 0.0, 0.0
    z = int(np.argmax(per_slice))
    outer_area = float(bone[:, :, z].sum())
    inner_area = float(inner[:, :, z].sum())
    r_out = float(np.sqrt(outer_area / np.pi))
    r_in = float(np.sqrt(max(inner_area, 0.0) / np.pi))
    return r_out, min(r_in, r_out)


def _grade(image: np.ndarray, mask: np.ndarray, r_in_vox: float) -> tuple[int, bool]:
    """Infer Fredericson grade and fracture-line presence from image + mask."""
    edema = mask == C.EDEMA_LABEL
    if not edema.any():
        return 0, False

    t1 = image[..., 0]
    marrow = mask == C.MARROW_LABEL
    marrow_t1 = float(t1[marrow].mean()) if marrow.any() else C.INTENSITY["T1"]["marrow"]
    edema_t1 = float(t1[edema].mean())
    edema_t1_min = float(t1[edema].min())

    # Location: is the edema periosteal (at/outside the marrow boundary)?
    xs, ys, _zs = np.where(edema)
    cx, cy = mask.shape[0] / 2.0, mask.shape[1] / 2.0
    radius = float(np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2).mean())
    periosteal = radius >= max(r_in_vox * 0.95, 1.0)

    fracture = edema_t1_min < _FRACTURE_T1_DARK
    t1_visible = edema_t1 < (marrow_t1 - _T1_VISIBLE_MARGIN)

    if periosteal and not t1_visible:
        return 1, False           # periosteal edema only
    if fracture:
        return 4, True            # intracortical signal / fracture line
    if t1_visible:
        return 3, False           # marrow edema on T1 and STIR
    return 2, False               # marrow edema on STIR only


def extract_biomarkers(
    athlete_id: str, image: np.ndarray, mask: np.ndarray, site_high_risk: bool
) -> BoneFeatures:
    """Extract the full imaging-biomarker set for one study.

    Args:
        athlete_id: Subject id.
        image: Raw (X, Y, Z, 2) MRI volume.
        mask: Segmentation label volume (ground-truth or predicted).
        site_high_risk: Whether the scanned anatomic site is high-risk (clinical).

    Returns:
        A validated :class:`BoneFeatures`.
    """
    edema_vox = int((mask == C.EDEMA_LABEL).sum())
    r_out, r_in = _annulus_geometry(mask)
    grade, fracture = _grade(image, mask, r_in)

    ro_mm, ri_mm = r_out * C.VOXEL_SPACING_MM, r_in * C.VOXEL_SPACING_MM
    cortical_thickness_mm = max(ro_mm - ri_mm, 0.0)
    section_modulus = (np.pi / 4.0) * (ro_mm ** 4 - ri_mm ** 4) / ro_mm if ro_mm > 0 else 0.0

    return BoneFeatures(
        athlete_id=athlete_id,
        fredericson_grade=grade,
        edema_volume_mm3=float(edema_vox * _VOX_MM3),
        fracture_line=bool(fracture),
        cortical_thickness_mm=float(min(cortical_thickness_mm, 15.0)),
        section_modulus_mm3=float(section_modulus),
        site_high_risk=bool(site_high_risk),
    )


__all__ = ["extract_biomarkers"]
