"""Clinical thresholds, imaging parameters, and model configuration for OsteoRisk.

Clinical purpose:
    OsteoRisk predicts which athletes are at risk of a *career-ending* bone stress
    injury (BSI) from leg MRI plus training/biology context, so the medical team
    can intervene before a high-risk stress reaction progresses to a displaced
    fracture or non-union. This module is the single, cited source of truth for
    every clinically meaningful number the system uses — MRI injury grading
    thresholds, anatomic risk stratification, and training-load danger zones.

Technical purpose:
    Eliminates magic numbers from every other module. Nothing here imports project
    code, so there are no circular-import hazards.

Key references (cited inline below):
    * Fredericson M. et al. "Tibial stress reaction in runners: correlation of
      clinical symptoms with a new MRI grading system." Am J Sports Med, 1995.
    * Warden S.J., Davis I.S., Fredericson M. "Management and prevention of bone
      stress injuries in long-distance runners." J Orthop Sports Phys Ther, 2014.
    * Nattiv A. et al. "The Female Athlete Triad / RED-S." (IOC consensus,
      Br J Sports Med, 2014).
    * Gabbett T.J. "The training-injury prevention paradox" (acute:chronic
      workload ratio). Br J Sports Med, 2016.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

# ---------------------------------------------------------------------------
# Filesystem layout
# ---------------------------------------------------------------------------
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DATASET_DIR: Final[Path] = PROJECT_ROOT / "datasets" / "osteorisk-synth"
IMAGES_DIR: Final[Path] = DATASET_DIR / "images"
LABELS_DIR: Final[Path] = DATASET_DIR / "labels"
MODELS_DIR: Final[Path] = PROJECT_ROOT / "models"
REPORTS_DIR: Final[Path] = PROJECT_ROOT / "reports"
BENCHMARK_DIR: Final[Path] = PROJECT_ROOT / "benchmark"
CLINICAL_CSV: Final[Path] = DATASET_DIR / "clinical.csv"
MANIFEST_CSV: Final[Path] = DATASET_DIR / "manifest.csv"

# ---------------------------------------------------------------------------
# Fredericson MRI grading of bone stress injury (Fredericson et al., AJSM 1995)
# Grade 0  normal marrow / no edema
# Grade 1  periosteal edema only (bright on STIR/T2-FS), normal marrow
# Grade 2  marrow edema visible on STIR/T2-FS only
# Grade 3  marrow edema visible on BOTH T1 and STIR (more severe)
# Grade 4  intracortical signal / discrete fracture line (4b) -> highest severity
# ---------------------------------------------------------------------------
FREDERICSON_GRADES: Final[tuple[int, ...]] = (0, 1, 2, 3, 4)
GRADE_DESCRIPTIONS: Final[dict[int, str]] = {
    0: "Normal — no periosteal or marrow edema",
    1: "Periosteal edema only (STIR), normal marrow",
    2: "Marrow edema on STIR/T2-FS only",
    3: "Marrow edema on T1 and STIR",
    4: "Intracortical signal / fracture line (high grade)",
}
# Grade at/above which an injury is considered a true stress fracture (vs reaction).
STRESS_FRACTURE_GRADE: Final[int] = 4
HIGH_GRADE_THRESHOLD: Final[int] = 3  # grade >=3 = advanced injury, escalate

# ---------------------------------------------------------------------------
# Anatomic risk stratification (Warden et al., JOSPT 2014).
# HIGH-RISK sites sit on the tension side of bone or in watershed blood supply;
# they progress to complete fracture / non-union and are the career-ending ones.
# LOW-RISK sites are compression-side and usually heal with load management.
# ---------------------------------------------------------------------------
HIGH_RISK_SITES: Final[tuple[str, ...]] = (
    "anterior_tibial_cortex",   # the "dreaded black line"
    "femoral_neck_tension",
    "medial_malleolus",
    "navicular",
    "fifth_metatarsal_base",
    "sesamoid",
)
LOW_RISK_SITES: Final[tuple[str, ...]] = (
    "posteromedial_tibia",
    "fibula",
    "femoral_shaft",
    "metatarsal_shaft",
    "calcaneus",
)
ALL_SITES: Final[tuple[str, ...]] = HIGH_RISK_SITES + LOW_RISK_SITES

# ---------------------------------------------------------------------------
# Training load — acute:chronic workload ratio (Gabbett, BJSM 2016)
# "Sweet spot" 0.8-1.3; >1.5 ("danger zone") sharply elevates soft-tissue and
# bony overuse injury risk.
# ---------------------------------------------------------------------------
ACWR_SWEET_SPOT: Final[tuple[float, float]] = (0.8, 1.3)
ACWR_DANGER_THRESHOLD: Final[float] = 1.5

# ---------------------------------------------------------------------------
# Bone biology / RED-S (Nattiv et al., BJSM 2014; ISCD pediatric/young-adult BMD)
# ---------------------------------------------------------------------------
BMD_Z_LOW_THRESHOLD: Final[float] = -1.0   # Z <= -1.0 "low BMD" in young athletes
BMD_Z_VERY_LOW: Final[float] = -2.0        # Z <= -2.0 "below expected for age"
VITAMIN_D_DEFICIENT_NGML: Final[float] = 20.0   # 25-OH-D < 20 ng/mL = deficient
VITAMIN_D_INSUFFICIENT_NGML: Final[float] = 30.0  # < 30 ng/mL = insufficient
# Low energy availability (RED-S) is the dominant modifiable driver of BSI.

# ---------------------------------------------------------------------------
# Career-ending-risk tiers (output of the risk model, probability in [0,1])
# ---------------------------------------------------------------------------
RISK_MONITOR_THRESHOLD: Final[float] = 0.30   # increased surveillance
RISK_ELEVATED_THRESHOLD: Final[float] = 0.55  # modify load + work-up
RISK_CRITICAL_THRESHOLD: Final[float] = 0.75  # protected weight-bearing / refer

# ---------------------------------------------------------------------------
# Imaging / volume geometry
# Two co-registered MRI channels per study: T1 (anatomy, fracture line dark) and
# STIR / T2 fat-suppressed (edema bright). Isotropic voxels keep 3-D geometry
# (cortical thickness, section modulus) physically meaningful.
# ---------------------------------------------------------------------------
VOLUME_SHAPE: Final[tuple[int, int, int]] = (64, 64, 64)
VOXEL_SPACING_MM: Final[float] = 2.0
MRI_CHANNELS: Final[tuple[str, str]] = ("T1", "STIR")
N_CHANNELS: Final[int] = 2

# Segmentation label map.
LABELS: Final[dict[str, int]] = {
    "background": 0,
    "cortical_bone": 1,
    "marrow": 2,
    "edema_lesion": 3,
}
N_CLASSES: Final[int] = len(LABELS)
FOREGROUND_CLASSES: Final[tuple[int, ...]] = (1, 2, 3)
EDEMA_LABEL: Final[int] = LABELS["edema_lesion"]
CORTEX_LABEL: Final[int] = LABELS["cortical_bone"]
MARROW_LABEL: Final[int] = LABELS["marrow"]

# Nominal MRI intensities (arbitrary units) for the synthetic generator.
# STIR: edema is HYPERintense; cortical bone is signal-void (dark).
# T1:   marrow is bright (fat), edema/fracture line darker than marrow.
INTENSITY: Final[dict[str, dict[str, float]]] = {
    "T1": {"background": 30, "cortical_bone": 15, "marrow": 210, "edema": 110, "soft_tissue": 90},
    "STIR": {"background": 25, "cortical_bone": 12, "marrow": 60, "edema": 230, "soft_tissue": 70},
}
MRI_NOISE_SD: Final[float] = 6.0  # Gaussian acquisition noise (per channel)

# ---------------------------------------------------------------------------
# Synthetic dataset / cohort
# ---------------------------------------------------------------------------
N_ATHLETES: Final[int] = 160
RANDOM_SEED: Final[int] = 7
SPORTS: Final[tuple[str, ...]] = (
    "distance_running", "sprinting", "basketball", "soccer", "ballet", "rowing"
)
INJURY_PREVALENCE: Final[float] = 0.32  # fraction of cohort with an active BSI
CAREER_ENDING_BASE_RATE: Final[float] = 0.18  # base rate of career-ending outcome

# Train / val / test split (by athlete, never leaking a subject across splits).
SPLIT_FRACTIONS: Final[tuple[float, float, float]] = (0.70, 0.15, 0.15)

# ---------------------------------------------------------------------------
# 3-D U-Net (MONAI/PyTorch) configuration
# ---------------------------------------------------------------------------
UNET_FEATURES: Final[tuple[int, ...]] = (16, 32, 64, 128)
UNET_STRIDES: Final[tuple[int, ...]] = (2, 2, 2)
UNET_LR: Final[float] = 1e-3
UNET_MAX_EPOCHS: Final[int] = 40
UNET_BATCH_SIZE: Final[int] = 2
DICE_CE_LAMBDA: Final[float] = 0.5  # weight between Dice and cross-entropy loss

# ---------------------------------------------------------------------------
# Risk model (gradient-boosted trees on imaging biomarkers + clinical features)
# ---------------------------------------------------------------------------
RISK_N_ESTIMATORS: Final[int] = 300
RISK_LEARNING_RATE: Final[float] = 0.05
RISK_MAX_DEPTH: Final[int] = 3
RISK_CV_FOLDS: Final[int] = 5
CLASS_IMBALANCE_NOTE: Final[str] = "career-ending outcomes are the minority class"

# Feature columns consumed by the risk model (imaging-derived + clinical).
IMAGING_FEATURES: Final[tuple[str, ...]] = (
    "fredericson_grade",
    "edema_volume_mm3",
    "fracture_line",
    "cortical_thickness_mm",
    "section_modulus_mm3",
    "site_high_risk",
)
CLINICAL_FEATURES: Final[tuple[str, ...]] = (
    "age",
    "sex_female",
    "prior_bsi_count",
    "acwr",
    "energy_availability_low",
    "bmd_z_score",
    "vitamin_d_ngml",
)
ALL_FEATURES: Final[tuple[str, ...]] = IMAGING_FEATURES + CLINICAL_FEATURES

__all__ = [name for name in dir() if not name.startswith("_")]
