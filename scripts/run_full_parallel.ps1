# Full experiments on the NIKH XML, split into 3 parallel processes.
# Memory (scripts/mem_profile.py, full XML): each process peaks at ~5.1 GB private since the
# id-array/blockwise-cooc optimisation (was ~15.8 GB), so 3 processes need ~16 GB.
# Expected wall time ~1-1.3 h on 16 cores (serial ~2.4 h).
# Every stage seeds its own RNG and the synthetic trials are seeded per (band, p, seed),
# so the result is identical to one serial `python run_all.py --xml-dir ... --tag full`.
#   powershell -ExecutionPolicy Bypass -File scripts\run_full_parallel.ps1 -XmlDir C:\InML\Sillok\Sillok\dataset\xml
param(
    [Parameter(Mandatory = $true)][string]$XmlDir,
    [string]$Tag = "full"
)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
$env:PYTHONUTF8 = "1"
$py = if (Test-Path .venv\Scripts\python.exe) { ".venv\Scripts\python.exe" } else { "python" }
New-Item -ItemType Directory -Force logs | Out-Null

$groups = [ordered]@{
    "a" = "eras,gold,changepoint,vizprep,scaling,senses"   # ~50 min
    "s0" = "synth --synth-shard 0/2"                        # synth ~1.6 h serial -> ~50 min per shard
    "s1" = "synth --synth-shard 1/2"
}
$procs = foreach ($g in $groups.GetEnumerator()) {
    $argv = "-u run_all.py --xml-dir `"$XmlDir`" --tag $Tag --stages $($g.Value)"
    Start-Process -FilePath $py -ArgumentList $argv -NoNewWindow -PassThru `
        -RedirectStandardOutput "logs\${Tag}_$($g.Key).log" -RedirectStandardError "logs\${Tag}_$($g.Key).err"
}
$procs | Wait-Process
$bad = $procs | Where-Object { $_.ExitCode -ne 0 }
if ($bad) { throw "failed: $($bad.Id -join ', ') (see logs\${Tag}_*.err)" }

& $py run_all.py --xml-dir $XmlDir --tag $Tag --stages synthmerge,figures
if ($LASTEXITCODE) { throw "synthmerge/figures failed" }
Write-Host "done -> results_$Tag\, figures_$Tag\"
