"""Synthetic athlete leg-MRI generator with graded bone stress injuries.

Clinical purpose:
    Real labelled MRI of career-ending bone stress injuries (BSIs) in elite
    athletes is scarce and protected. This simulator produces physiologically
    structured 3-D MRI (T1 + STIR) of a long-bone segment (tibia/femur) with
    injuries rendered to match the Fredericson MRI grading system, paired with
    realistic training-load and bone-biology metadata and a clinically plausible
    career-ending outcome. The rendering is faithful enough that the downstream
    segmentation + biomarker pipeline genuinely *recovers* the injury grade,
    edema burden, and bone geometry from pixels — the same task the medical team
    performs by hand.

Technical purpose:
    Writes one NIfTI image (X, Y, Z, 2 channels) and one integer label volume per
    athlete, plus ``clinical.csv`` (records + ground-truth biomarkers) and
    ``manifest.csv``. Deterministic given the master seed.

Usage:
    python data/simulator.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import pandas as pd

import constants as C
from data.schemas import AthleteRecord, BoneFeatures

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("osteorisk.simulator")

# Grade -> (edema sigma in voxels, radial placement, visible_on_T1, fracture).
_GRADE_PROFILE: dict[int, dict] = {
    0: {"sigma": 0.0, "radial": "none", "t1_visible": False, "fracture": False},
    1: {"sigma": 3.0, "radial": "periosteal", "t1_visible": False, "fracture": False},
    2: {"sigma": 4.5, "radial": "marrow", "t1_visible": False, "fracture": False},
    3: {"sigma": 6.0, "radial": "marrow", "t1_visible": True, "fracture": False},
    4: {"sigma": 8.0, "radial": "marrow", "t1_visible": True, "fracture": True},
}


def _build_volume(
    grade: int, cortical_thickness_vox: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Render a 2-channel MRI volume + label mask for one study.

    Args:
        grade: Fredericson grade 0-4 of the rendered injury.
        cortical_thickness_vox: Cortical wall thickness in voxels (bone geometry).
        rng: Seeded generator.

    Returns:
        ``(image, mask, geometry)`` where ``image`` is (X, Y, Z, 2) float32
        (channels T1, STIR), ``mask`` is (X, Y, Z) int label volume, and
        ``geometry`` holds the derived ground-truth biomarkers.
    """
    nx, ny, nz = C.VOLUME_SHAPE
    xx, yy, _zz = np.indices(C.VOLUME_SHAPE).astype(np.float32)
    cx, cy = nx / 2.0, ny / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)

    r_out = min(nx, ny) * 0.28
    r_in = max(r_out - cortical_thickness_vox, r_out * 0.35)

    cortex = (r >= r_in) & (r <= r_out)
    marrow = r < r_in

    mask = np.zeros(C.VOLUME_SHAPE, dtype=np.uint8)
    mask[marrow] = C.MARROW_LABEL
    mask[cortex] = C.CORTEX_LABEL

    # --- intensities ---
    t1 = np.full(C.VOLUME_SHAPE, C.INTENSITY["T1"]["soft_tissue"], dtype=np.float32)
    stir = np.full(C.VOLUME_SHAPE, C.INTENSITY["STIR"]["soft_tissue"], dtype=np.float32)
    for region, lbl in (("cortical_bone", cortex), ("marrow", marrow)):
        t1[lbl] = C.INTENSITY["T1"][region]
        stir[lbl] = C.INTENSITY["STIR"][region]

    edema_volume_vox = 0
    fracture_line = False
    prof = _GRADE_PROFILE[grade]
    if grade >= 1:
        theta = rng.uniform(0, 2 * np.pi)
        if prof["radial"] == "periosteal":
            r_b = r_out
        else:
            r_b = rng.uniform(0, r_in * 0.6)
        bx = cx + r_b * np.cos(theta)
        by = cy + r_b * np.sin(theta)
        bz = rng.uniform(nz * 0.35, nz * 0.65)
        sigma = prof["sigma"]
        blob = np.exp(-(((xx - bx) ** 2 + (yy - by) ** 2 + (np.indices(C.VOLUME_SHAPE)[2] - bz) ** 2) / (2 * sigma ** 2)))
        edema = blob > 0.5
        # Edema only counts inside bone (marrow for grades >=2, periosteal ring for grade 1).
        region_gate = (marrow | cortex) if prof["radial"] == "marrow" else (cortex | (r <= r_out + 2))
        edema = edema & region_gate
        mask[edema] = C.EDEMA_LABEL
        edema_volume_vox = int(edema.sum())

        stir[edema] = C.INTENSITY["STIR"]["edema"]       # always bright on STIR
        if prof["t1_visible"]:
            t1[edema] = C.INTENSITY["T1"]["edema"]        # visible on T1 (grade >=3)
        # grade <=2 marrow edema stays marrow-bright on T1 (only seen on STIR)

        if prof["fracture"]:
            fracture_line = True
            # thin dark line through the cortex on the injured side (T1 signal void)
            line = (np.abs(r - (r_in + r_out) / 2) < 1.2) & (
                np.abs(np.arctan2(yy - cy, xx - cx) - theta) < 0.25
            )
            t1[line] = 20.0
            mask[line & cortex] = C.EDEMA_LABEL

    image = np.stack([t1, stir], axis=-1).astype(np.float32)
    image += rng.normal(0.0, C.MRI_NOISE_SD, image.shape).astype(np.float32)
    image = np.clip(image, 0.0, 255.0)

    # --- ground-truth geometry / biomarkers ---
    cortical_thickness_mm = (r_out - r_in) * C.VOXEL_SPACING_MM
    ro_mm, ri_mm = r_out * C.VOXEL_SPACING_MM, r_in * C.VOXEL_SPACING_MM
    section_modulus = (np.pi / 4.0) * (ro_mm ** 4 - ri_mm ** 4) / ro_mm  # I/c for an annulus
    geometry = {
        "fredericson_grade": int(grade),
        "edema_volume_mm3": float(edema_volume_vox * C.VOXEL_SPACING_MM ** 3),
        "fracture_line": bool(fracture_line),
        "cortical_thickness_mm": float(cortical_thickness_mm),
        "section_modulus_mm3": float(section_modulus),
    }
    return image, mask, geometry


def _sample_grade(risk_score: float, has_injury: bool, rng: np.random.Generator) -> int:
    """Sample a Fredericson grade; higher latent risk -> higher grade."""
    if not has_injury:
        return 0
    # Bias the grade distribution upward with risk.
    weights = np.array([0.0, 0.40, 0.30, 0.20, 0.10]) + np.array([0, -0.2, 0.0, 0.1, 0.1]) * risk_score
    weights = np.clip(weights, 0.01, None)
    weights /= weights.sum()
    return int(rng.choice([0, 1, 2, 3, 4], p=weights))


def _career_ending_logit(rec: dict, geo: dict) -> float:
    """Clinically motivated latent risk that an *active* BSI becomes career-ending.

    Only meaningful for athletes with an index injury (grade >= 1); grade-0
    athletes have no injury to progress and are handled separately.
    """
    return (
        -1.4
        + 1.10 * float(geo["site_high_risk"])
        + 0.50 * geo["fredericson_grade"]
        + 0.40 * min(rec["prior_bsi_count"], 4)
        + 1.60 * max(rec["acwr"] - C.ACWR_DANGER_THRESHOLD, 0.0)
        + 0.50 * max(-rec["bmd_z_score"], 0.0)
        + 0.90 * float(rec["energy_availability_low"])
        + 0.60 * float(geo["cortical_thickness_mm"] < 6.0)
        + 0.40 * float(rec["vitamin_d_ngml"] < C.VITAMIN_D_DEFICIENT_NGML)
    )


def generate_cohort() -> pd.DataFrame:
    """Generate the full synthetic cohort, write NIfTI + CSVs, and return the table."""
    rng = np.random.default_rng(C.RANDOM_SEED)
    C.IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    C.LABELS_DIR.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    manifest: list[dict] = []
    affine = np.diag([C.VOXEL_SPACING_MM, C.VOXEL_SPACING_MM, C.VOXEL_SPACING_MM, 1.0])

    for i in range(C.N_ATHLETES):
        aid = f"ATH{i:04d}"
        sport = rng.choice(C.SPORTS)
        sex_female = bool(rng.random() < (0.62 if sport in ("ballet", "distance_running") else 0.45))
        age = int(np.clip(rng.normal(22, 3.5), 16, 38))

        # Bone-biology / training-load risk factors.
        energy_low = bool(rng.random() < (0.45 if (sex_female and sport in ("ballet", "distance_running")) else 0.18))
        bmd_z = float(rng.normal(-1.1 if energy_low else 0.1, 0.8))
        vitamin_d = float(np.clip(rng.normal(22 if energy_low else 32, 8), 5, 80))
        prior_bsi = int(rng.poisson(1.1 if energy_low else 0.4))
        acwr = float(np.clip(rng.normal(1.15, 0.35), 0.4, 3.0))

        # Bone geometry — thinner cortex when BMD is low.
        cortical_thickness_vox = float(np.clip(rng.normal(3.0 + 0.6 * bmd_z, 0.6), 1.2, 5.5))

        # Does this athlete currently harbour a BSI? Risk-weighted prevalence.
        latent = (energy_low + (prior_bsi > 0) + (acwr > C.ACWR_DANGER_THRESHOLD) + (bmd_z < -1)) / 4.0
        has_injury = bool(rng.random() < C.INJURY_PREVALENCE + 0.35 * latent)
        site = str(rng.choice(C.ALL_SITES)) if has_injury else str(rng.choice(C.LOW_RISK_SITES))
        site_high_risk = site in C.HIGH_RISK_SITES
        grade = _sample_grade(latent, has_injury, rng)

        image, mask, geo = _build_volume(grade, cortical_thickness_vox, rng)
        geo["site_high_risk"] = site_high_risk

        # Outcome — only an *active* injury (grade >= 1) can progress to career-ending.
        if grade == 0:
            career_ending, months = False, None
        else:
            logit = _career_ending_logit(
                {"prior_bsi_count": prior_bsi, "acwr": acwr, "bmd_z_score": bmd_z,
                 "energy_availability_low": energy_low, "vitamin_d_ngml": vitamin_d}, geo,
            )
            p = 1.0 / (1.0 + np.exp(-logit))
            career_ending = bool(rng.random() < p)
            months = float(np.clip(rng.gamma(2.0, 6.0) * (1.2 - p), 0.5, 48)) if career_ending else None

        # Persist volumes.
        nib.save(nib.Nifti1Image(image, affine), C.IMAGES_DIR / f"{aid}.nii.gz")
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), C.LABELS_DIR / f"{aid}.nii.gz")

        rec = AthleteRecord(
            athlete_id=aid, sport=sport, age=age, sex_female=sex_female, site=site,
            prior_bsi_count=prior_bsi, acwr=round(acwr, 2), energy_availability_low=energy_low,
            bmd_z_score=round(bmd_z, 2), vitamin_d_ngml=round(vitamin_d, 1),
            career_ending=career_ending, months_to_injury=None if months is None else round(months, 1),
        )
        feats = BoneFeatures(athlete_id=aid, site_high_risk=site_high_risk, **{
            k: geo[k] for k in ("fredericson_grade", "edema_volume_mm3", "fracture_line",
                                "cortical_thickness_mm", "section_modulus_mm3")
        })
        rows.append({**rec.model_dump(), **feats.model_dump(exclude={"athlete_id"})})
        manifest.append({
            "athlete_id": aid,
            "image": str((C.IMAGES_DIR / f"{aid}.nii.gz").relative_to(C.DATASET_DIR)),
            "label": str((C.LABELS_DIR / f"{aid}.nii.gz").relative_to(C.DATASET_DIR)),
        })

    df = pd.DataFrame(rows)
    df.to_csv(C.CLINICAL_CSV, index=False)
    pd.DataFrame(manifest).to_csv(C.MANIFEST_CSV, index=False)

    n_pos = int(df["career_ending"].sum())
    n_inj = int((df["fredericson_grade"] > 0).sum())
    logger.info(
        "Generated %d athletes | %d with active BSI | %d career-ending (%.0f%%) | %d high-risk site",
        len(df), n_inj, n_pos, 100 * n_pos / len(df), int(df["site_high_risk"].sum()),
    )
    logger.info("Grade distribution: %s", df["fredericson_grade"].value_counts().sort_index().to_dict())
    logger.info("Dataset written to %s", C.DATASET_DIR)
    return df


if __name__ == "__main__":
    generate_cohort()
