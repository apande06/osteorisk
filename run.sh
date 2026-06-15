#!/bin/bash
set -e

echo "🦴 OsteoRisk — MRI bone-stress-injury career-risk prediction"
echo "============================================================"

if command -v python3 >/dev/null 2>&1; then PY=python3; else PY=python; fi

echo ""
echo "📊 Step 1/4: Generating synthetic athlete MRI cohort..."
$PY data/simulator.py

echo ""
echo "🗂️  Step 2/4: Building splits + running dataset QA..."
$PY data/dataset.py

echo ""
echo "🧠 Step 3/4: Training the career-ending-risk model..."
$PY ml/risk_model.py

# Optional: train the 3-D U-Net segmenter (requires torch + monai)
# $PY -m imaging.train_unet

echo ""
echo "📈 Step 4/4: Evaluating + writing the benchmark leaderboard..."
$PY ml/evaluation.py

echo ""
echo "🚀 Starting the API at http://localhost:8000/docs ..."
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

