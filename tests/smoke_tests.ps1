param(
    [Parameter(Mandatory = $true)]
    [string]$ImagePath,

    [switch]$UseCpu
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$repoRoot = Resolve-Path (Join-Path $scriptDir "..")
Set-Location $repoRoot

$pythonExe = Join-Path $repoRoot "venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    throw "Python executable not found at $pythonExe"
}

$commonArgs = @(
    "inference_telugu_ocr.py",
    $ImagePath,
    "--output-dir",
    "outputs",
    "--save-preprocessed"
)

if (-not $UseCpu) {
    $env:PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK = "True"
    & $pythonExe @commonArgs "--strict-gpu"
    & $pythonExe @commonArgs "--strict-gpu" "--manuscript" "--save-overlay" "--json-output" "smoke_manuscript.json"
} else {
    & $pythonExe @commonArgs "--cpu"
    & $pythonExe @commonArgs "--cpu" "--manuscript" "--save-overlay" "--json-output" "smoke_manuscript.json"
}

Write-Host "Smoke tests completed. Check outputs/ for artifacts." -ForegroundColor Green
