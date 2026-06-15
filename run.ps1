# OsteoRisk — Windows launcher (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "OsteoRisk — MRI bone-stress-injury career-risk prediction" -ForegroundColor Cyan
Write-Host "============================================================"

$py = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $py -or $py -like "*WindowsApps*") {
    if (Get-Command py -ErrorAction SilentlyContinue) { $py = "py" } else { throw "Python 3 required" }
}

Write-Host "`nStep 1/4: Generating synthetic athlete MRI cohort..." -ForegroundColor Yellow
& $py data/simulator.py
Write-Host "`nStep 2/4: Building splits + dataset QA..." -ForegroundColor Yellow
& $py data/dataset.py
Write-Host "`nStep 3/4: Training the career-ending-risk model..." -ForegroundColor Yellow
& $py ml/risk_model.py
Write-Host "`nStep 4/4: Evaluating + writing the benchmark leaderboard..." -ForegroundColor Yellow
& $py ml/evaluation.py

Write-Host "`nStarting the API at http://localhost:8000/docs ..." -ForegroundColor Green
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
