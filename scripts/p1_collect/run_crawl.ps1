# Runs the minutes crawler in this PowerShell window and appends output to logs\crawl.log.
# Normally started by start_crawl.bat (double-click), which opens a separate window outside VS Code.
# Extra arguments go to crawl_minutes.py, e.g.:  .\run_crawl.ps1 --limit 10
$ErrorActionPreference = "Stop"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Set-Location $Root
$env:PYTHONUTF8 = "1"

# Python: the project's conda env first, then whatever "python" is on PATH.
$Py = "C:\Anaconda3\envs\ml_1.0\python.exe"
if (-not (Test-Path $Py)) { $Py = (Get-Command python -ErrorAction Stop).Source }

New-Item -ItemType Directory -Force (Join-Path $Root "logs") | Out-Null
$Log = Join-Path $Root "logs\crawl.log"
$host.UI.RawUI.WindowTitle = "Assembly minutes crawl (close = stop; rerun resumes)"
Write-Host "Root   : $Root"
Write-Host "Python : $Py"
Write-Host "Log    : $Log"
Write-Host "Stop with Ctrl+C or by closing this window. Running start_crawl.bat again resumes.`n"

Add-Content -Path $Log -Encoding UTF8 -Value "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') start $args"
$ErrorActionPreference = "Continue"   # python stderr lines must not abort the launcher
# (not Tee-Object: Windows PowerShell 5.1 would write the log as UTF-16)
& $Py -u (Join-Path $PSScriptRoot "crawl_minutes.py") @args 2>&1 | ForEach-Object {
    $line = "$_"; Write-Host $line; Add-Content -Path $Log -Value $line -Encoding UTF8 }
$code = $LASTEXITCODE
Add-Content -Path $Log -Encoding UTF8 -Value "===== $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exit $code"
Write-Host "`nFinished (exit $code). Failed IDs, if any: logs\crawl_failed.txt"
