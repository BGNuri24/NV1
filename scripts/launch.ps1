[CmdletBinding()]
param([switch]$Demo, [switch]$Check)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv311\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    [Console]::Error.WriteLine('Run scripts\setup.ps1 first. Use -DemoOnly for the simulated dashboard.')
    exit 1
}

Push-Location -LiteralPath $repo
try {
    if ($Check) {
        & $python -m pip check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $checkImports = 'import tkinter; tkinter.Tcl(); import interface.dashboard'
        if (!$Demo) {
            $checkImports += '; import cv2, mediapipe, onnxruntime'
            foreach ($model in @('.tools\face_landmarker.task', '.tools\silero_vad.onnx')) {
                if (!(Test-Path -LiteralPath $model -PathType Leaf)) { throw "Missing $model. Run scripts\setup.ps1." }
            }
        }
        & $python -c $checkImports
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        Write-Host 'Local launch requirements passed. Device routing and API access require a live check.'
    } else {
        $arguments = @('main.py', 'dashboard')
        if ($Demo) { $arguments += '--demo' }
        & $python @arguments
        exit $LASTEXITCODE
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    Pop-Location
}
