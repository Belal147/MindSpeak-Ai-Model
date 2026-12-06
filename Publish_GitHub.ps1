# Upload MindSpeak to https://github.com/Belal147/MindSpeak-Ai-Model with a clean history (no datasets).
#   powershell -ExecutionPolicy Bypass -File .\Publish_GitHub.ps1
# The old local history (.git, 4.4 GB of raw EEG inside) is renamed to .git_old_with_data, not deleted.
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$remote = 'https://github.com/Belal147/MindSpeak-Ai-Model.git'

if ((Test-Path -LiteralPath '.git') -and -not (Test-Path -LiteralPath '.git_old_with_data')) {
  $count = (git rev-list --all --count 2>$null)
  $big = git rev-list --objects --all 2>$null | Select-String -Pattern '^\w+ Data/' -Quiet
  if ($big) {
    Write-Host "Old history contains Data/ files ($count commits). Renaming .git -> .git_old_with_data"
    Rename-Item -LiteralPath '.git' -NewName '.git_old_with_data'
  }
}
if (-not (Test-Path -LiteralPath '.git')) {
  git init -b main | Out-Host
  git remote add origin $remote
}
if (-not (git config user.name)) { Write-Host 'Set your name first:  git config --global user.name "Your Name"'; exit 1 }
if (-not (git config user.email)) { Write-Host 'Set your email first: git config --global user.email "you@example.com"'; exit 1 }

git add -A
$staged = git diff --cached --name-only
$bad = $staged | Where-Object { $_ -match '^(Data/(?!jeong2022/MANIFEST\.tsv$)|venv/|\.git_old)' }
if ($bad) { Write-Host 'STOP: these should not be uploaded:'; $bad | Select-Object -First 20 | Out-Host; exit 1 }
$tooBig = $staged | Where-Object { (Test-Path -LiteralPath $_) -and ((Get-Item -LiteralPath $_).Length -gt 50MB) }
if ($tooBig) { Write-Host 'STOP: files over 50 MB:'; $tooBig | Out-Host; exit 1 }
$mb = [math]::Round((($staged | Where-Object { Test-Path -LiteralPath $_ } | ForEach-Object { (Get-Item -LiteralPath $_).Length }) | Measure-Object -Sum).Sum / 1MB, 1)
Write-Host "$($staged.Count) files, $mb MB will be uploaded."

git commit -m "MindSpeak AI model: leak-free 8-channel pipeline, December experiments, web presentation" | Out-Host
git push -u origin main
if ($LASTEXITCODE -eq 0) { Write-Host 'Done: https://github.com/Belal147/MindSpeak-Ai-Model' }
else { Write-Host 'Push failed: copy the message above to Claude.' }
