# MindSpeak end-to-end replay demo (BCI 2020 trials as live attempts). Logged to models\mindspeak_demo.log
#   powershell -ExecutionPolicy Bypass -File .\Run_MindSpeak_demo.ps1
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\mindspeak_demo.log'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning'
New-Item -ItemType Directory -Force -Path (Join-Path $PSScriptRoot 'models') | Out-Null
function Log {
  param([Parameter(ValueFromPipeline = $true)] $line)
  process { Write-Host "$line"; Add-Content -LiteralPath $log -Value "$line" -Encoding UTF8 }
}
function Run-Demo($folder, [string[]]$extra) {
  $target = Join-Path $PSScriptRoot $folder
  if (Test-Path -LiteralPath (Join-Path $target 'metrics.json')) { Log "$folder already finished - skipped"; return }
  if (Test-Path -LiteralPath $target) { Remove-Item -LiteralPath $target -Recurse -Force; Log "removed unfinished $folder" }
  Log "Demo -> $folder  $(Get-Date -Format s)"
  & $py -B demo_mindspeak.py --output ($folder -replace '\\','/') @extra 2>&1 | ForEach-Object { "$_" } | Log
  Log "exit code: $LASTEXITCODE"
}
Set-Content -LiteralPath $log -Value "MindSpeak replay demo  $(Get-Date -Format s)" -Encoding UTF8

Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'tests') -Directory -Filter 'tmp*' -ErrorAction SilentlyContinue |
  Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Log "STEP 1: unit tests (about 10-15 min)"
& $py -B -m unittest discover -s tests 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 1 ok"
Log "STEP 2: 3 commands (Help me, Stop, Thank you)"
Run-Demo 'models\mindspeak_demo_3words' @()
Log "STEP 3: 2 commands (Stop, Thank you)"
Run-Demo 'models\mindspeak_demo_2words' @('--words', 'Stop', 'Thank you')
Log "FINISHED $(Get-Date -Format s)"
