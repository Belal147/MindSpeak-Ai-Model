# Multi-attempt simulation (imagine the same word N times). Logged to models\bci2020_multi.log
#   powershell -ExecutionPolicy Bypass -File .\Run_BCI2020_multi.ps1
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\bci2020_multi.log'
$out = Join-Path $PSScriptRoot 'models\bci2020_multiattempt_v1'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null
function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
Set-Content -LiteralPath $log -Value "MindSpeak multi-attempt run  $(Get-Date -Format s)" -Encoding UTF8

Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1: unit tests (about 10 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 1 ok"

if (Test-Path -LiteralPath (Join-Path $out 'metrics.json')) { Log "STEP 2 already finished - skipped"; Log "FINISHED"; exit 0 }
if (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Recurse -Force; Log "removed unfinished output folder" }
Log "STEP 2: multi-attempt simulation (about 15-30 min)"
& $py -B multiattempt_bci2020.py 2>&1 | ForEach-Object { "$_" } | Log
Log "STEP 2 exit code: $LASTEXITCODE"
Log "FINISHED $(Get-Date -Format s)"
