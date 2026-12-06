$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$pythonPath = Join-Path $projectRoot 'venv\Scripts\python.exe'
$demoPath = Join-Path $projectRoot 'demo_nemar.py'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw "Missing project Python: $pythonPath" }
& $pythonPath -B $demoPath @args
exit $LASTEXITCODE
