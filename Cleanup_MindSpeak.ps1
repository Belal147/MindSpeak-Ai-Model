# MindSpeak cleanup: keeps only the current pipeline (repro check + 8-ch ensemble),
# the hardware packet path, the NEMAR dataset and the paper/provenance files.
#
#   powershell -ExecutionPolicy Bypass -File .\Cleanup_MindSpeak.ps1            # move to _to_delete, run tests
#   powershell -ExecutionPolicy Bypass -File .\Cleanup_MindSpeak.ps1 -Delete    # same, then delete permanently if tests pass
#   powershell -ExecutionPolicy Bypass -File .\Cleanup_MindSpeak.ps1 -Restore   # put everything back
param([switch]$Delete, [switch]$Restore)
$ErrorActionPreference = 'Stop'
$root  = $PSScriptRoot
$trash = Join-Path $root '_to_delete'
$python = Join-Path $root 'venv\Scripts\python.exe'

if ($Restore) {
  if (-not (Test-Path -LiteralPath $trash)) { throw "Nothing to restore: $trash does not exist." }
  Get-ChildItem -LiteralPath $trash -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($trash.Length + 1)
    $dst = Join-Path $root $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Move-Item -LiteralPath $_.FullName -Destination $dst -Force
  }
  Remove-Item -LiteralPath $trash -Recurse -Force
  Write-Host 'Restored all files.'
  exit 0
}

$items = @(
  # --- caches and scratch ---
  '__pycache__', 'tests\__pycache__', 'tmp',
  # --- old pipeline (causal filter + per-window z-score), superseded by repro_check_60ch.py + train_ensemble_8ch.py ---
  'compare_nemar.py', 'within_subject_nemar.py', 'diagnose_nemar.py', 'train_nemar.py',
  'train_corrected_words.py', 'rest_gate.py', 'train_rest_gate.py', 'demo_rest_gate.py', 'Run_Rest_Gate_Demo.ps1',
  'tests\test_nemar_comparison.py', 'tests\test_nemar_diagnosis.py', 'tests\test_rest_gate.py',
  'tests\test_within_subject_nemar.py',
  # --- old Pressel / auditory tools and notebook ---
  'app.py', 'predict_eeg.py', 'inference_api.py', 'requirements-api.txt', 'MindSpeak.ipynb',
  'processed_eeg_data.pt', 'eegnet_model.pt',
  # --- reports describing the old pipeline (outdated numbers and instructions) ---
  'AI_DOCUMENTATION.md', 'MODEL_ARCHITECTURE.md', 'MODEL_IMPROVEMENT_REPORT.md', 'DIAGNOSIS_REPORT.md',
  'WITHIN_SUBJECT_REPORT.md', 'CORRECTED_AND_GATE_REPORT.md', 'DEMO_GUIDE.md', 'RUNNING.md', 'output',
  'docs\source_verification\legacy_source_snapshots',
  # --- old model runs (TP7/CP3 error or old preprocessing) and legacy checkpoints ---
  'models\nemar_8ch_v1', 'models\nemar_development_v2', 'models\nemar_diagnosis_v1',
  'models\nemar_within_subject_v1', 'models\nemar_cp3_corrected_v2', 'models\nemar_rest_gate_v1',
  'models\exports', 'models\processed_eeg_data.pt'
)
# All loose legacy files directly in models\ (auditory, motor imagery, Pressel, local inference)
Get-ChildItem -LiteralPath (Join-Path $root 'models') -File -ErrorAction SilentlyContinue |
  ForEach-Object { $items += "models\$($_.Name)" }
# Pressel (zenodo) dataset and its old scripts: not used by the 8-channel NEMAR pipeline
$items += 'Data\zenodo data'

New-Item -ItemType Directory -Force -Path $trash | Out-Null
$moved = 0
foreach ($rel in $items) {
  $src = Join-Path $root $rel
  if (Test-Path -LiteralPath $src) {
    $dst = Join-Path $trash $rel
    New-Item -ItemType Directory -Force -Path (Split-Path $dst -Parent) | Out-Null
    Move-Item -LiteralPath $src -Destination $dst -Force
    $moved++
    Write-Host "moved  $rel"
  }
}

# Keep git from tracking data, checkpoints and scratch (already-committed files stay in history)
$gi = Join-Path $root '.gitignore'
$current = @(Get-Content -LiteralPath $gi -ErrorAction SilentlyContinue)
foreach ($line in @('Data/', '*.mat', '*.edf', '*.pt', '*.pth', '*.npz', '*.joblib', 'tmp/', '_to_delete/', 'models/')) {
  if ($current -notcontains $line) { Add-Content -LiteralPath $gi $line }
}

$sizeMB = (Get-ChildItem -LiteralPath $trash -Recurse -File | Measure-Object Length -Sum).Sum / 1MB
Write-Host ("`n{0} items moved to _to_delete ({1:N0} MB). Running tests..." -f $moved, $sizeMB)
& $python -B -m unittest discover -s (Join-Path $root 'tests')
if ($LASTEXITCODE -ne 0) {
  Write-Host "`nTESTS FAILED. Nothing deleted. Undo with:  .\Cleanup_MindSpeak.ps1 -Restore" -ForegroundColor Red
  exit 1
}
if ($Delete) {
  Remove-Item -LiteralPath $trash -Recurse -Force
  Write-Host ("`nTests passed. Permanently deleted {0:N0} MB." -f $sizeMB) -ForegroundColor Green
} else {
  Write-Host "`nTests passed. Review _to_delete, then run with -Delete (or delete the folder yourself)." -ForegroundColor Green
}
