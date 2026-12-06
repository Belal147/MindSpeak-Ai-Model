# Corrected MindSpeak demo (v2) + Thinking Out Loud (inner and pronounced speech). Logged to models\next.log
#   powershell -ExecutionPolicy Bypass -File .\Run_Next.ps1
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\next.log'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning,ignore::RuntimeWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null
function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
function Run-Step($name, $folder, [string[]]$pyArgs) {
  $target = Join-Path $PSScriptRoot $folder
  if (Test-Path -LiteralPath (Join-Path $target 'metrics.json')) { Log "$name already finished ($folder) - skipped"; return }
  if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force; Log "removed unfinished $folder" }
  Log "$name started $(Get-Date -Format s)"
  & $py -B @pyArgs --output ($folder -replace '\\','/') 2>&1 | ForEach-Object { "$_" } | Log
  Log "$name exit code: $LASTEXITCODE"
}
Set-Content -LiteralPath $log -Value "MindSpeak next run  $(Get-Date -Format s)" -Encoding UTF8

Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1: unit tests (about 15 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 1 ok"

Run-Step 'STEP 2: corrected demo, 3 commands' 'models\mindspeak_demo_3words_v2' @('demo_mindspeak.py')
Run-Step 'STEP 3: corrected demo, 2 commands' 'models\mindspeak_demo_2words_v2' @('demo_mindspeak.py', '--words', 'Stop', 'Thank you')

$fif = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_eeg-epo.fif' -ErrorAction SilentlyContinue)
$dat = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_events.dat' -ErrorAction SilentlyContinue)
Log "Thinking Out Loud: $($fif.Count) EEG files, $($dat.Count) events files (expected 30 and 30)"
if ($fif.Count -lt 30 -or $dat.Count -lt 30) { Log "Thinking Out Loud skipped - download incomplete." }
else {
  Run-Step 'STEP 4: Thinking Out Loud, inner speech' 'models\tol_v1' @('repro_tol.py')
  Run-Step 'STEP 5: Thinking Out Loud, pronounced speech' 'models\tol_pronounced_v1' @('repro_tol.py', '--condition', 'pronounced')
}
Log "FINISHED $(Get-Date -Format s)"
