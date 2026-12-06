# Runs the full BCI 2020 check and saves everything to models\bci2020_run.log
#   powershell -ExecutionPolicy Bypass -File .\Run_BCI2020.ps1
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\bci2020_run.log'
$out = Join-Path $PSScriptRoot 'models\bci2020_v1'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null

function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
Set-Content -LiteralPath $log -Value "MindSpeak BCI 2020 run  $(Get-Date -Format s)" -Encoding UTF8

# 1. Remove leftover test folders
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1 done: leftover test folders removed"

# 2. Unit tests
Log "STEP 2: unit tests (about 5-10 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
$testsExit = $LASTEXITCODE
Log "STEP 2 exit code: $testsExit"
if ($testsExit -ne 0) { Log "TESTS FAILED - experiment not started."; exit 1 }

# 3. Clear an empty output folder from an interrupted run
if ((Test-Path -LiteralPath $out) -and -not (Test-Path -LiteralPath (Join-Path $out 'metrics.json'))) {
  Remove-Item -LiteralPath $out -Recurse -Force
  Log "STEP 3: removed empty models\bci2020_v1 from an interrupted run"
} elseif (Test-Path -LiteralPath (Join-Path $out 'metrics.json')) {
  Log "STEP 3: models\bci2020_v1\metrics.json already exists - experiment skipped."
  exit 0
} else { Log "STEP 3: nothing to clear" }

# 4. Experiment
Log "STEP 4: repro_bci2020.py (about 15-45 min)"
& $py -B repro_bci2020.py 2>&1 | ForEach-Object { "$_" } | Log
Log "STEP 4 exit code: $LASTEXITCODE"
Log "FINISHED $(Get-Date -Format s)"
