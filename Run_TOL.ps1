# Thinking Out Loud: does the MindSpeak model survive a new session? Logged to models\tol.log
#   powershell -ExecutionPolicy Bypass -File .\Run_TOL.ps1
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\tol.log'
$out = Join-Path $PSScriptRoot 'models\tol_v1'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning,ignore::RuntimeWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null
function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
Set-Content -LiteralPath $log -Value "MindSpeak Thinking Out Loud run  $(Get-Date -Format s)" -Encoding UTF8

$fif = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_eeg-epo.fif' -ErrorAction SilentlyContinue)
$dat = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_events.dat' -ErrorAction SilentlyContinue)
Log "Found $($fif.Count) EEG files and $($dat.Count) events files (expected 30 and 30)"
if ($fif.Count -lt 30 -or $dat.Count -lt 30) { Log "DOWNLOAD INCOMPLETE - finish the openneuro-py download first."; exit 1 }

Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1: unit tests (about 15 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 1 ok"

if (Test-Path -LiteralPath (Join-Path $out 'metrics.json')) { Log "STEP 2 already finished - skipped"; $skip2 = $true }
elseif (Test-Path -LiteralPath $out) { Remove-Item -LiteralPath $out -Recurse -Force; Log "removed unfinished output folder" }
if (-not $skip2) {
  Log "STEP 2: Thinking Out Loud, inner speech: mixed sessions vs new session (about 10-20 min)"
  & $py -B repro_tol.py 2>&1 | ForEach-Object { "$_" } | Log
  Log "STEP 2 exit code: $LASTEXITCODE"
}

$out2 = Join-Path $PSScriptRoot 'models\tol_pronounced_v1'
if (Test-Path -LiteralPath (Join-Path $out2 'metrics.json')) { Log "STEP 3 already finished - skipped" }
else {
  if (Test-Path -LiteralPath $out2) { Remove-Item -LiteralPath $out2 -Recurse -Force }
  Log "STEP 3: same model on PRONOUNCED speech (mouth moves) for comparison (about 10-20 min)"
  & $py -B repro_tol.py --condition pronounced --output models/tol_pronounced_v1 2>&1 | ForEach-Object { "$_" } | Log
  Log "STEP 3 exit code: $LASTEXITCODE"
}
Log "FINISHED $(Get-Date -Format s)"
