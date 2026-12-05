$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING = "utf-8"

$repoRoot = Split-Path -Parent $PSScriptRoot
$localPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$sharedPython = Join-Path $repoRoot "MSST-WebUI\env\python.exe"
$pipeline = Join-Path $PSScriptRoot "voice_pipeline.py"

if (Test-Path -LiteralPath $localPython -PathType Leaf) {
    $python = $localPython
} elseif (Test-Path -LiteralPath $sharedPython -PathType Leaf) {
    $python = $sharedPython
} else {
    Write-Error "Automation Python was not found. Create automation/.venv or keep MSST-WebUI/env."
}

& $python $pipeline @args
exit $LASTEXITCODE
