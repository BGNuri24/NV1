[CmdletBinding()]
param([switch]$Demo, [switch]$Offline, [switch]$Check, [switch]$AirPodsStem)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo '.venv311\Scripts\python.exe'
if (!(Test-Path -LiteralPath $python -PathType Leaf)) {
    [Console]::Error.WriteLine('Run scripts\setup.ps1 first. Use -DemoOnly for the simulated dashboard or -Offline for local models.')
    exit 1
}
if ($Demo -and $Offline) {
    [Console]::Error.WriteLine('Choose either -Demo or -Offline.')
    exit 1
}
if ($AirPodsStem -and !$Offline) {
    [Console]::Error.WriteLine('-AirPodsStem requires -Offline.')
    exit 1
}
if ($Offline) {
    # Local model files only. The libraries must never try to download anything.
    $env:HF_HUB_OFFLINE = '1'
}

Push-Location -LiteralPath $repo
try {
    if ($Check) {
        & $python -m pip check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        $checkImports = 'import tkinter; tkinter.Tcl(); import interface.dashboard'
        $models = @()
        if ($Offline) {
            $checkImports += '; import onnxruntime, faster_whisper, llama_cpp, comtypes, kokoro_onnx, sherpa_onnx, winrt.windows.media.interop'
            $models = @('.tools\silero_vad.onnx', '.tools\whisper-small.en\model.bin', '.tools\qwen2.5-1.5b-instruct-q4_k_m.gguf',
                        '.tools\voices-v1.0.bin', '.tools\speaker-campplus.onnx')
            if (!(Test-Path -LiteralPath '.tools\kokoro-v1.0.int8.onnx' -PathType Leaf)) {
                $models += '.tools\kokoro-v1.0.onnx'
            }
        } elseif (!$Demo) {
            $checkImports += '; import cv2, mediapipe, onnxruntime'
            $models = @('.tools\face_landmarker.task', '.tools\silero_vad.onnx')
        }
        foreach ($model in $models) {
            if (!(Test-Path -LiteralPath $model -PathType Leaf)) {
                throw "Missing $model. Run scripts\setup.ps1$(if ($Offline) { ' -Offline' })."
            }
        }
        & $python -c $checkImports
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        if ($Offline) { Write-Host 'Offline launch requirements passed. Device routing requires a live check.' }
        else { Write-Host 'Local launch requirements passed. Device routing and API access require a live check.' }
    } else {
        $arguments = @('main.py', 'dashboard')
        if ($Demo) { $arguments += '--demo' }
        if ($Offline) { $arguments += '--offline' }
        if ($AirPodsStem) { $arguments += '--airpods-stem' }
        & $python @arguments
        exit $LASTEXITCODE
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    Pop-Location
}
