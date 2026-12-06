# Next BCI 2020 steps. Everything is logged to models\bci2020_next.log
#   powershell -ExecutionPolicy Bypass -File .\Run_BCI2020_next.ps1                       # tests + command subsets (about 30-45 min)
#   powershell -ExecutionPolicy Bypass -File .\Run_BCI2020_next.ps1 -With64chFilterBank   # + 64-ch filter-bank reference (adds several hours)
param([switch]$With64chFilterBank)
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\bci2020_next.log'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null

function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
function Run-Step($name, $folder, [string[]]$pyArgs) {
  $target = Join-Path $PSScriptRoot $folder
  if (Test-Path -LiteralPath (Join-Path $target 'metrics.json')) { Log "$name already finished ($folder) - skipped"; return $true }
  if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force; Log "removed unfinished $folder" }
  Log "$name started $(Get-Date -Format s)"
  & $py -B @pyArgs 2>&1 | ForEach-Object { "$_" } | Log
  $code = $LASTEXITCODE
  Log "$name exit code: $code"
  return ($code -eq 0)
}
Set-Content -LiteralPath $log -Value "MindSpeak BCI 2020 next steps  $(Get-Date -Format s)" -Encoding UTF8

Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1: unit tests (about 5-10 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 1 ok"

Log "STEP 2: which 2 / 3 / 4 commands work best (8 channels)"
if (-not (Run-Step 'STEP 2' 'models\bci2020_subsets_v1' @('subset_bci2020.py'))) { Log 'STEP 2 FAILED'; exit 1 }

if ($With64chFilterBank) {
  Log "STEP 3: 64-channel filter-bank reference (several hours)"
  if (-not (Run-Step 'STEP 3' 'models\bci2020_64ch_fbts_v1' @('repro_bci2020.py', '--fixed-config', 'fbts_three', '--montage', '64ch', '--output', 'models/bci2020_64ch_fbts_v1'))) { Log 'STEP 3 FAILED'; exit 1 }
} else { Log "STEP 3 skipped (run again with -With64chFilterBank to include it)" }
Log "FINISHED $(Get-Date -Format s)"
