# Run an experiment config as a process that outlives the Claude Code session.
# usage: powershell -File scripts/run_detached.ps1 configs/<name>.json
param([Parameter(Mandatory = $true)][string]$Config)

$root = Split-Path -Parent $PSScriptRoot
$name = [IO.Path]::GetFileNameWithoutExtension($Config)
$outDir = Join-Path $root "results\$name"
New-Item -ItemType Directory -Force $outDir | Out-Null
$env:PYTHONIOENCODING = "utf-8"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:TRANSFORMERS_VERBOSITY = "error"
$p = Start-Process -FilePath (Join-Path $root ".venv\Scripts\python.exe") `
    -ArgumentList "-u", "scripts\run_experiment.py", $Config `
    -WorkingDirectory $root -WindowStyle Hidden -PassThru `
    -RedirectStandardOutput (Join-Path $outDir "run_detached.log") `
    -RedirectStandardError (Join-Path $outDir "run_detached.err")
Write-Output "started PID $($p.Id)"
