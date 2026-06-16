# OsteoRisk 🦴
> Predicting career-ending bone stress injuries in athletes from leg MRI

[![CI](https://github.com/apande06/osteorisk/actions/workflows/ci.yml/badge.svg)](https://github.com/apande06/osteorisk/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

OsteoRisk segments leg-bone MRI, grades the injury, and predicts whether an
athlete's **bone stress injury (BSI)** is likely to become **career-ending** — so
the medical team can off-load, refer, and intervene *before* a stress reaction
progresses to a displaced fracture or non-union.

It is built as an **open dataset + benchmark + reproducible models**: a synthetic
3-D MRI generator, a segmentation + biomarker pipeline, and a risk model — every
number reproducible from one command.

---

## Why this problem
Bone stress injuries are among the most common and most under-appreciated
overuse injuries in elite sport. They sit on a continuum from *stress reaction* to
*stress fracture*, and **high-risk sites** — the anterior tibial cortex (the
"dreaded black line"), the femoral neck, the navicular — can end careers when they
progress. MRI is the gold standard for detecting and grading them (**Fredericson
grading**), but reading + risk-stratifying scans is manual and subjective.
OsteoRisk turns the scan into a calibrated, explainable risk estimate.

## Pipeline
```
MRI (T1 + STIR)  ──►  3-D segmentation  ──►  imaging biomarkers  ──►  risk model  ──►  tiered, explained recommendation
                      cortex/marrow/edema     grade, edema volume,     career-ending     "off-load + refer; modifiable
                      (classical / 3-D U-Net) cortical thickness,      probability         targets: ACWR, RED-S, vit-D"
                                              section modulus
```

## What it does
1. **Segmentation** — cortical bone, marrow, and the edema lesion (a transparent
   classical baseline that runs anywhere, plus a 3-D U-Net for real-world data).
2. **Biomarkers** — recovers the **Fredericson grade**, edema burden, fracture
   line, cortical thickness, and **section modulus** (bone bending strength) from
   the segmentation.
3. **Risk** — gradient-boosted model fusing imaging biomarkers with the systemic
   drivers of bone failure (training-load **ACWR**, **RED-S** / low energy
   availability, prior BSIs, BMD, vitamin D).
4. **Explainability** — ranked, signed drivers per athlete, flagging which are
   **modifiable**, plus a tiered clinical recommendation.

## Results (held-out test split, synthetic cohort, seed 7)
| Task | Metric | Value |
|---|---|---|
| Segmentation (classical baseline) | mean Dice | **0.99** |
| Fredericson grade recovery | exact / ±1 | **0.88 / 0.92** |
| Career-ending risk | AUC-ROC | **0.93** |
| Career-ending risk | avg. precision | **0.81** |

See [`benchmark/LEADERBOARD.md`](benchmark/LEADERBOARD.md) and `reports/`. (The
classical baseline is near-ceiling on synthetic data by construction; the 3-D
U-Net is provided for real-world generalization.)

---

## How it maps to two kinds of work
- **Medical imaging / dataset construction** — 3-D MRI segmentation, a documented
  **3D Slicer / ITK-SNAP** [labeling protocol](LABELING_PROTOCOL.md), subject-level
  splits, and automated dataset QA (`data/dataset.py`).
- **Open datasets, benchmarks & models** — a modality-agnostic 3-D computer-vision
  segmentation framework with subject-level, leakage-free evaluation and
  literature-grounded methods (Fredericson 1995; Warden 2014; Gabbett 2016;
  U-Net 2015/2016; SHAP 2017) — the open, reproducible style of CV/ML research.

## Architecture
```
constants.py        Clinical thresholds (Fredericson, ACWR, RED-S, BMD) — all cited
exceptions.py       Typed domain errors
data/               Pydantic schemas, synthetic 3-D MRI generator, dataset + QA
imaging/            Preprocessing (N4/normalize), segmentation (classical + 3-D U-Net), biomarkers
ml/                 Feature assembly, gradient-boosted risk model, SHAP explainability, evaluation
api/                FastAPI service (MRI -> risk, end to end)
benchmark/          Open leaderboard
notebooks/          End-to-end walkthrough
```

## Running locally
```bash
pip install -r requirements.txt        # torch/monai optional (3-D U-Net only)
bash run.sh                            # generate -> QA -> train -> evaluate -> serve
# or, on Windows:  ./run.ps1
```
Then `POST http://localhost:8000/predict/ATH0001` for an end-to-end MRI→risk
prediction, or open `http://localhost:8000/docs`.

Each stage is also a standalone entry point:
```bash
python data/simulator.py     # synthetic athlete MRI cohort -> NIfTI + clinical.csv
python data/dataset.py       # subject-level splits + automated QA
python ml/risk_model.py      # train the career-ending-risk model
python ml/evaluation.py      # plots + benchmark/LEADERBOARD.md
```

## Clinical grounding (key references)
- Fredericson M. et al. *MRI grading of tibial stress injuries.* Am J Sports Med, 1995.
- Warden S.J., Davis I.S., Fredericson M. *Management and prevention of BSIs in runners.* JOSPT, 2014.
- Nattiv A. et al. *RED-S / Female Athlete Triad* (IOC consensus). BJSM, 2014.
- Gabbett T.J. *The training-injury prevention paradox (ACWR).* BJSM, 2016.
- Ronneberger 2015 / Çiçek 2016 (U-Net / 3-D U-Net); Lundberg & Lee 2017 (SHAP).

## Future work
- Train + benchmark the 3-D U-Net on a real public musculoskeletal MRI set.
- Longitudinal modeling (repeat MRI) and time-to-progression survival analysis.
- Conformal prediction for calibrated, athlete-specific risk intervals.

## Author
**Arnav Pande** — [GitHub](https://github.com/apande06)

> OsteoRisk is a research prototype on **synthetic data**. It is not a medical
> device and must not be used for clinical decision-making.
