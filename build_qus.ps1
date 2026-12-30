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
$pyVersion = & $PythonPath -c "import sys; print('%d.%d' % sys.version_info[:2])"
if ($pyVersion -ne "3.11") {
    throw "Python 3.11 required, but '$PythonPath' is $pyVersion. Pass -PythonPath with the path to python 3.11."
}
if (Get-Process QuantUS -ErrorAction SilentlyContinue) {
    throw "QuantUS is running. Close it first (it locks dist\QuantUS\QuantUS.exe)."
}

Write-Host "==> Fresh environment"
foreach ($d in @(".build_venv", "dist", "build")) {
    if (Test-Path $d) { Remove-Item -Recurse -Force $d }
}
Invoke-Checked $PythonPath @("-m", "venv", ".build_venv")
$py = Join-Path $PSScriptRoot ".build_venv\Scripts\python.exe"           # absolute: survives directory changes
$env:PATH = "$PSScriptRoot\.build_venv\Scripts;$env:PATH"               # lets saveQt.ps1 find pyuic6

Invoke-Checked $py @("-m", "pip", "install", "--upgrade", "pip", "setuptools<81", "wheel")   # PyInstaller 6.10 needs pkg_resources
Invoke-Checked $py @("-m", "pip", "install", "-r", "requirements.txt")
Invoke-Checked $py @("-m", "pip", "install", "pyinstaller==6.10.0")

Write-Host "==> Backend dependencies (backend runs from engines\qus source; no wheel)"
Invoke-Checked $py @("-m", "pip", "install", "-r", "engines\qus\requirements.txt")
Invoke-Checked $py @("-m", "pip", "install", "setuptools<81")         # in case a requirement upgraded it
& $py -m pip check
if ($LASTEXITCODE -ne 0) { Write-Warning "dependency conflicts between frontend and backend requirements" }
$env:PYTHONPATH = "$PSScriptRoot\engines\qus"
Invoke-Checked $py @("-c", "import quantus; assert r'engines\qus' in quantus.__file__, quantus.__file__; print('quantus OK:', quantus.__file__)")

Write-Host "==> Qt UI files"
Push-Location $PSScriptRoot
try { & .\saveQt.ps1 } finally { Pop-Location }
Set-Location $PSScriptRoot                                              # saveQt.ps1 may cd into src

Write-Host "==> PyInstaller (can take over an hour; exclude this folder from antivirus scanning to speed it up)"
Invoke-Checked $py @("-m", "PyInstaller", "quantus_qus.spec", "--clean", "--noconfirm")

if (-not (Test-Path "dist\QuantUS\QuantUS.exe")) { throw "dist\QuantUS\QuantUS.exe was not produced" }
Write-Host "Done: dist\QuantUS\QuantUS.exe"