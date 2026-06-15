# OsteoRisk Benchmark — Leaderboard

Held-out **test** split (subject-level, no leakage). Synthetic cohort (seed 7); numbers are reproducible via `python ml/evaluation.py`.

## Task 1 — Bone/marrow/edema segmentation (Dice)

| Model | Cortical | Marrow | Edema | Mean | Grade acc. | Grade ±1 |
|---|---|---|---|---|---|---|
| Classical baseline | 0.997 | 1.000 | 0.989 | 0.995 | 0.88 | 0.92 |
| 3D U-Net (MONAI) | _train via run.sh_ | | | | | |

## Task 2 — Career-ending-injury risk (binary)

| Model | AUC-ROC | Avg. precision | F1 | Precision | Recall | n (pos) |
|---|---|---|---|---|---|---|
| Gradient-boosted trees | 0.930 | 0.811 | 0.714 | 0.833 | 0.625 | 24 (8) |
