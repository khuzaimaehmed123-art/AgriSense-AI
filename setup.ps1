# AgriSense AI - Windows PowerShell setup
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host "AgriSense AI setup: $ProjectRoot" -ForegroundColor Green

$Py = Get-Command py -ErrorAction SilentlyContinue
if ($Py) {
    & py -3 -m venv .venv
} else {
    $Python = Get-Command python -ErrorAction Stop
    & python -m venv .venv
}
if ($LASTEXITCODE -ne 0) { throw 'Could not create the virtual environment.' }

$VenvPython = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
& $VenvPython -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'Could not upgrade pip.' }
& $VenvPython -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Could not install project requirements.' }

Write-Host ''
Write-Host 'Setup completed.' -ForegroundColor Green
Write-Host 'Start the app with:' -ForegroundColor Cyan
Write-Host '  .\.venv\Scripts\python.exe app.py'
Write-Host 'Then open http://127.0.0.1:5000'
