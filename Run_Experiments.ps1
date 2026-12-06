# December experiments (A5 action plan). Logged to models\experiments.log. Existing pipeline files are not modified.
#   powershell -ExecutionPolicy Bypass -File .\Run_Experiments.ps1
# Steps: tests -> Exp 1+4 (Thinking Out Loud mixed training + 30-40 Hz ablation) -> Exp 2 (Elwasify leakage check)
#        -> Exp 3 (EEGNet vs MindSpeak model). A finished step is skipped on re-run; an unfinished one restarts.
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$py  = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
$log = Join-Path $PSScriptRoot 'models\experiments.log'
$env:PYTHONWARNINGS = 'ignore::DeprecationWarning,ignore::FutureWarning,ignore::RuntimeWarning,ignore::UserWarning'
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
Set-Content -LiteralPath $log -Value "MindSpeak experiments  $(Get-Date -Format s)" -Encoding UTF8
& $py -c "import torch; print('torch', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')" 2>&1 | ForEach-Object { "$_" } | Log

Log "STEP 0: unit tests for the experiment scripts (about 5 min)"
& $py -B -m unittest tests.test_experiments_dec 2>&1 | ForEach-Object { "$_" } | Log
if ($LASTEXITCODE -ne 0) { Log "TESTS FAILED - stopping."; exit 1 }
Log "STEP 0 ok"

$fif = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_eeg-epo.fif' -ErrorAction SilentlyContinue)
$dat = @(Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot 'Data\thinking_out_loud\derivatives') -Recurse -Filter '*_events.dat' -ErrorAction SilentlyContinue)
Log "Thinking Out Loud: $($fif.Count) EEG files, $($dat.Count) events files (expected 30 and 30)"
if ($fif.Count -lt 30 -or $dat.Count -lt 30) { Log "EXPERIMENT 1+4 skipped - Thinking Out Loud download incomplete." }
else { Run-Step 'EXPERIMENT 1+4: mixed training + 30-40 Hz ablation (Thinking Out Loud)' 'models\exp1_tol_mixed' @('exp_tol_mixed.py') }

Run-Step 'EXPERIMENT 2: Elwasify CNN-2-Bi-LSTM leakage check (BCI2020)' 'models\exp2_elwasify_check' @('exp_elwasify_check.py')
Run-Step 'EXPERIMENT 3: EEGNet vs MindSpeak model (BCI2020 official test)' 'models\exp3_eegnet_bci2020' @('exp_eegnet_bci2020.py')
Log "FINISHED $(Get-Date -Format s)"
