# Windows setup: environment, database, demonstration dataset and dashboard.
$ErrorActionPreference = "Stop"
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Join-Path $PSScriptRoot "..")
python -m venv .venv
.venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -e ".[dev,tuning,interchange]"
.venv\Scripts\dg init-db
.venv\Scripts\dg import digits
Push-Location frontend; npm ci; npm run build; Pop-Location
Write-Host "Ready. Start with: .venv\Scripts\dg serve"
