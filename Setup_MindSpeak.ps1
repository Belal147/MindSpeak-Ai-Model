# One-time setup on a new Windows PC (Python 3.11-3.13 must be installed and on PATH).
#   powershell -ExecutionPolicy Bypass -File .\Setup_MindSpeak.ps1
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.\venv\Scripts\python.exe')) {
  Write-Host 'Creating virtual environment (venv)...'
  python -m venv venv
}
$py = Join-Path $PSScriptRoot 'venv\Scripts\python.exe'
& $py -m pip install --upgrade pip
& $py -m pip install -r requirements.txt
Write-Host 'Running the unit tests (synthetic data, no dataset needed)...'
& $py -B -m unittest discover -s tests
if ($LASTEXITCODE -eq 0) { Write-Host 'Setup OK. Next: download the datasets into Data\ (see README.md).' }
else { Write-Host 'Some tests failed: send the output above to Belal.' }
