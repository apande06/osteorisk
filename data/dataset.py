"""Dataset construction, subject-level splits, and automated QA.

Clinical purpose:
    A clinical imaging dataset is only as trustworthy as its curation. This module
    builds reproducible train/val/test splits *by athlete* (never leaking a
    subject across splits), validates every image/label pair, and emits a QA
    report — the same data-management discipline a research coordinator applies
    before a dataset is used to make decisions about an athlete.

Technical purpose:
    Mirrors a BIDS-style layout (``images/``, ``labels/``, ``clinical.csv``,
    ``manifest.csv``, ``splits.csv``) with a validation harness.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import nibabel as nib
import numpy as np
import pandas as pd

import constants as C
from exceptions import AthleteNotFoundError, InsufficientDataError, InvalidScanError

logger = logging.getLogger("osteorisk.dataset")


@dataclass
class QAReport:
    """Outcome of validating the constructed dataset."""

    n_studies: int = 0
    n_passed: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.n_passed == self.n_studies and not self.errors


def make_splits() -> pd.DataFrame:
    """Assign each athlete to train/val/test by subject, deterministically.

    Returns:
        DataFrame with ``athlete_id`` and ``split`` columns (also written to disk).

    Raises:
        InsufficientDataError: If the cohort is too small to split.
    """
    clinical = pd.read_csv(C.CLINICAL_CSV)
    ids = clinical["athlete_id"].tolist()
    if len(ids) < 10:
        raise InsufficientDataError(len(ids), 10)

    rng = np.random.default_rng(C.RANDOM_SEED)
    order = rng.permutation(len(ids))
    n = len(ids)
    n_tr = int(n * C.SPLIT_FRACTIONS[0])
    n_va = int(n * C.SPLIT_FRACTIONS[1])
    split_of = {}
    for rank, idx in enumerate(order):
        split_of[ids[idx]] = "train" if rank < n_tr else ("val" if rank < n_tr + n_va else "test")

    splits = pd.DataFrame({"athlete_id": ids, "split": [split_of[a] for a in ids]})
    splits.to_csv(C.DATASET_DIR / "splits.csv", index=False)
    logger.info("Splits: %s", splits["split"].value_counts().to_dict())
    return splits


def load_study(athlete_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Load one study's image (X,Y,Z,2) and label (X,Y,Z).

    Raises:
        AthleteNotFoundError: If the study files are missing.
    """
    img_path = C.IMAGES_DIR / f"{athlete_id}.nii.gz"
    lbl_path = C.LABELS_DIR / f"{athlete_id}.nii.gz"
    if not img_path.exists() or not lbl_path.exists():
        raise AthleteNotFoundError(athlete_id)
    image = np.asarray(nib.load(img_path).dataobj, dtype=np.float32)
    label = np.asarray(nib.load(lbl_path).dataobj).astype(np.int16)
    return image, label


def validate_study(athlete_id: str, clinical_row: pd.Series) -> list[str]:
    """Validate a single image/label pair against the schema invariants.

    Returns:
        A list of problem strings (empty if the study passes QA).
    """
    problems: list[str] = []
    try:
        image, label = load_study(athlete_id)
    except AthleteNotFoundError as exc:
        return [str(exc)]

    if image.shape != (*C.VOLUME_SHAPE, C.N_CHANNELS):
        problems.append(f"{athlete_id}: image shape {image.shape} != {(*C.VOLUME_SHAPE, C.N_CHANNELS)}")
    if label.shape != C.VOLUME_SHAPE:
        problems.append(f"{athlete_id}: label shape {label.shape} != {C.VOLUME_SHAPE}")
    if not np.isfinite(image).all():
        problems.append(f"{athlete_id}: image contains non-finite voxels")
    invalid = set(np.unique(label)) - set(C.LABELS.values())
    if invalid:
        problems.append(f"{athlete_id}: invalid label values {sorted(invalid)}")

    # Cross-modal consistency: edema voxels must exist iff grade >= 1.
    has_edema = bool((label == C.EDEMA_LABEL).any())
    grade = int(clinical_row["fredericson_grade"])
    if has_edema and grade == 0:
        problems.append(f"{athlete_id}: edema present but grade 0")
    if not has_edema and grade >= 1:
        problems.append(f"{athlete_id}: grade {grade} but no edema voxels")
    return problems


def run_qa() -> QAReport:
    """Validate every study referenced by the manifest.

    Raises:
        InvalidScanError: If the dataset has not been generated.
    """
    if not C.CLINICAL_CSV.exists():
        raise InvalidScanError("clinical.csv missing — run data/simulator.py first")
    clinical = pd.read_csv(C.CLINICAL_CSV).set_index("athlete_id")
    report = QAReport(n_studies=len(clinical))
    for aid, row in clinical.iterrows():
        problems = validate_study(aid, row)
        if problems:
            report.errors.extend(problems)
        else:
            report.n_passed += 1
    if report.ok:
        logger.info("QA passed: %d/%d studies valid", report.n_passed, report.n_studies)
    else:
        logger.warning("QA found %d issue(s) across %d studies", len(report.errors), report.n_studies)
    return report


def main() -> None:
    """Build splits and run QA (console entry point)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
    make_splits()
    report = run_qa()
    for err in report.errors[:20]:
        logger.warning(err)
    print(f"QA: {report.n_passed}/{report.n_studies} studies passed.")


if __name__ == "__main__":
    main()
