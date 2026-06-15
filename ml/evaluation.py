"""Evaluation + open benchmark for OsteoRisk.

Clinical purpose:
    Before any model informs a decision about an athlete's career, its performance
    must be measured honestly: how well it separates career-ending from
    recoverable injuries (discrimination), how trustworthy its probabilities are
    (calibration), and how accurately the imaging pipeline recovers the injury
    grade. This module produces those figures and a public leaderboard.

Technical purpose:
    Generates ROC/PR/calibration/confusion + feature-importance plots for the risk
    model, runs the segmentation baseline over the held-out test set, and writes
    ``benchmark/LEADERBOARD.md`` — the open-benchmark artifact.

Usage:
    python ml/evaluation.py
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

import constants as C
from data.dataset import load_study
from imaging.biomarkers import extract_biomarkers
from imaging.segmentation import ClassicalSegmenter, dice_score
from ml.features import get_split, load_feature_frame
from ml.risk_model import RiskModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
logger = logging.getLogger("osteorisk.evaluation")


def evaluate_risk() -> dict:
    """Evaluate the risk model on the test split and save plots."""
    model = RiskModel().load()
    df = load_feature_frame()
    x_te, y_te, _ = get_split(df, "test")
    p = model.predict_proba(x_te)
    preds = (p >= 0.5).astype(int)

    metrics = {
        "auc": float(roc_auc_score(y_te, p)) if len(np.unique(y_te)) > 1 else float("nan"),
        "average_precision": float(average_precision_score(y_te, p)),
        "f1": float(f1_score(y_te, preds, zero_division=0)),
        "precision": float(precision_score(y_te, preds, zero_division=0)),
        "recall": float(recall_score(y_te, preds, zero_division=0)),
        "n_test": int(len(y_te)),
        "positives": int(y_te.sum()),
    }

    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle("Career-ending-injury risk model — evaluation", fontsize=14)

    fpr, tpr, _ = roc_curve(y_te, p)
    ax[0, 0].plot(fpr, tpr, color="#2563eb", label=f"AUC={metrics['auc']:.3f}")
    ax[0, 0].plot([0, 1], [0, 1], "--", color="#9ca3af")
    ax[0, 0].set(title="ROC", xlabel="FPR", ylabel="TPR"); ax[0, 0].legend()

    prec, rec, _ = precision_recall_curve(y_te, p)
    ax[0, 1].plot(rec, prec, color="#16a34a", label=f"AP={metrics['average_precision']:.3f}")
    ax[0, 1].set(title="Precision-Recall", xlabel="recall", ylabel="precision"); ax[0, 1].legend()

    if y_te.sum() >= 2:
        frac, mean_pred = calibration_curve(y_te, p, n_bins=5, strategy="quantile")
        ax[1, 0].plot(mean_pred, frac, "o-", color="#16a34a", label="model")
    ax[1, 0].plot([0, 1], [0, 1], "--", color="#9ca3af", label="ideal")
    ax[1, 0].set(title="Calibration", xlabel="predicted prob", ylabel="observed freq"); ax[1, 0].legend()

    importances = getattr(model.model, "feature_importances_", np.zeros(len(C.ALL_FEATURES)))
    order = np.argsort(importances)[-8:]
    ax[1, 1].barh([C.ALL_FEATURES[i] for i in order], importances[order], color="#2563eb")
    ax[1, 1].set(title="Top feature importances")
    fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "risk_evaluation.png", dpi=120)
    plt.close(fig)
    logger.info("Risk eval | AUC=%.3f AP=%.3f F1=%.3f recall=%.3f", metrics["auc"],
                metrics["average_precision"], metrics["f1"], metrics["recall"])
    return metrics


def evaluate_segmentation() -> dict:
    """Run the classical segmentation baseline over the test split."""
    df = load_feature_frame()
    test_rows = df[df["split"] == "test"]
    seg = ClassicalSegmenter()
    dices = {1: [], 2: [], 3: []}
    grade_correct = grade_within1 = total = 0

    for _, row in test_rows.iterrows():
        aid = row["athlete_id"]
        image, gt = load_study(aid)
        pred_mask = seg.segment(image)
        for lbl in (1, 2, 3):
            dices[lbl].append(dice_score(pred_mask, gt, lbl))
        bm = extract_biomarkers(aid, image, pred_mask, bool(row["site_high_risk"]))
        diff = abs(int(row["fredericson_grade"]) - bm.fredericson_grade)
        grade_correct += int(diff == 0)
        grade_within1 += int(diff <= 1)
        total += 1

    metrics = {
        "dice_cortical": float(np.mean(dices[1])),
        "dice_marrow": float(np.mean(dices[2])),
        "dice_edema": float(np.mean(dices[3])),
        "mean_dice": float(np.mean([np.mean(dices[k]) for k in dices])),
        "grade_accuracy": grade_correct / max(total, 1),
        "grade_within_1": grade_within1 / max(total, 1),
        "n_test": total,
    }
    logger.info("Seg eval | meanDice=%.3f edemaDice=%.3f gradeAcc=%.2f",
                metrics["mean_dice"], metrics["dice_edema"], metrics["grade_accuracy"])
    return metrics


def write_leaderboard(seg: dict, risk: dict) -> Path:
    """Write the open benchmark leaderboard (Markdown)."""
    C.BENCHMARK_DIR.mkdir(parents=True, exist_ok=True)
    path = C.BENCHMARK_DIR / "LEADERBOARD.md"
    path.write_text(
        "# OsteoRisk Benchmark — Leaderboard\n\n"
        "Held-out **test** split (subject-level, no leakage). Synthetic cohort "
        f"(seed {C.RANDOM_SEED}); numbers are reproducible via `python ml/evaluation.py`.\n\n"
        "## Task 1 — Bone/marrow/edema segmentation (Dice)\n\n"
        "| Model | Cortical | Marrow | Edema | Mean | Grade acc. | Grade ±1 |\n"
        "|---|---|---|---|---|---|---|\n"
        f"| Classical baseline | {seg['dice_cortical']:.3f} | {seg['dice_marrow']:.3f} | "
        f"{seg['dice_edema']:.3f} | {seg['mean_dice']:.3f} | {seg['grade_accuracy']:.2f} | "
        f"{seg['grade_within_1']:.2f} |\n"
        "| 3D U-Net (MONAI) | _train via run.sh_ | | | | | |\n\n"
        "## Task 2 — Career-ending-injury risk (binary)\n\n"
        "| Model | AUC-ROC | Avg. precision | F1 | Precision | Recall | n (pos) |\n"
        "|---|---|---|---|---|---|---|\n"
        f"| Gradient-boosted trees | {risk['auc']:.3f} | {risk['average_precision']:.3f} | "
        f"{risk['f1']:.3f} | {risk['precision']:.3f} | {risk['recall']:.3f} | "
        f"{risk['n_test']} ({risk['positives']}) |\n",
        encoding="utf-8",
    )
    logger.info("Wrote %s", path)
    return path


def generate_report() -> dict:
    """Run both evaluations, write the leaderboard, and persist a metrics JSON."""
    seg = evaluate_segmentation()
    risk = evaluate_risk()
    write_leaderboard(seg, risk)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (C.REPORTS_DIR / "benchmark_metrics.json").write_text(
        json.dumps({"segmentation": seg, "risk": risk}, indent=2)
    )
    return {"segmentation": seg, "risk": risk}


if __name__ == "__main__":
    generate_report()
