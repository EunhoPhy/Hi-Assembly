# One-time setup on Windows (PowerShell), run from the project root, e.g. C:\InML\Sillok
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (-not (Get-Command python -ErrorAction SilentlyContinue)) { throw "Python 3.10+ not found on PATH" }
python -c "import sys; assert sys.version_info >= (3,10), sys.version"

if (-not (Test-Path .venv)) { python -m venv .venv }
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt

# UTF-8 for Hanja in logs/JSON (persisted for the user; this session too)
[Environment]::SetEnvironmentVariable("PYTHONUTF8", "1", "User")
$env:PYTHONUTF8 = "1"

# Smoke test: quick pipeline into results_setup\, then compare with the cloud reference
python run_all.py --quick --tag setup
if ($LASTEXITCODE) { throw "quick run failed (exit $LASTEXITCODE)" }
python scripts\check_regression.py results_setup
if ($LASTEXITCODE) { throw "regression check failed: see [FAIL] lines above" }

if (Get-Command node -ErrorAction SilentlyContinue) {
    Push-Location report; npm install --no-audit --no-fund; Pop-Location
    Write-Host "Report builder ready: cd report; node gen_report.js"
} else {
    Write-Host "Node.js not found - only needed to rebuild the docx report."
}
