param([string]$PythonPath = "python")
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed: $Exe $($Arguments -join ' ')" }
}

Write-Host "==> Pre-flight checks"
if (-not (Test-Path "engines\qus\quantus\__init__.py")) {
    throw "engines\qus is empty. Run: git submodule update --init --recursive"
}

Write-Host "==> Fresh environment"
foreach ($d in @(".build_venv", "dist", "build")) {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
}
Invoke-Checked $PythonPath @("-m", "venv", ".build_venv")
$py = ".\.build_venv\Scripts\python.exe"
$env:PATH = "$PWD\.build_venv\Scripts;$env:PATH"   # lets saveQt.ps1 find pyuic6

Invoke-Checked $py @("-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel")
Invoke-Checked $py @("-m", "pip", "install", "-r", "requirements.txt")
Invoke-Checked $py @("-m", "pip", "install", "pyinstaller==6.10.0")

Write-Host "==> Backend dependencies (backend runs from engines\qus source; no wheel)"
Invoke-Checked $py @("-m", "pip", "install", "-r", "engines\qus\requirements.txt")
& $py -m pip check
if ($LASTEXITCODE -ne 0) { Write-Warning "dependency conflicts between frontend and backend requirements" }
$env:PYTHONPATH = "$PWD\engines\qus"
Invoke-Checked $py @("-c", "import quantus; print('quantus OK:', quantus.__file__)")

Write-Host "==> Qt UI files"
& .\saveQt.ps1
if (-not $?) { throw "saveQt.ps1 failed" }

Write-Host "==> PyInstaller (takes 15-30 min)"
Invoke-Checked $py @("-m", "PyInstaller", "quantus_qus.spec", "--clean", "--noconfirm")

if (-not (Test-Path "dist\QuantUS\QuantUS.exe")) { throw "dist\QuantUS\QuantUS.exe was not produced" }
Write-Host "Done: dist\QuantUS\QuantUS.exe"
