[CmdletBinding()]
param([string]$Python, [switch]$DemoOnly)

$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $repo '.venv311'
$interpreter = Join-Path $venv 'Scripts\python.exe'

function Invoke-Python {
    param([string]$Executable, [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python failed (exit $LASTEXITCODE). See the output above." }
}

function Install-Model {
    param([string]$Path, [string]$Uri, [string]$Sha256)
    if (Test-Path -LiteralPath $Path -PathType Leaf) {
        if ((Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash -eq $Sha256) { return }
        throw "Model checksum failed for $Path. Move that file aside and rerun setup."
    }
    $download = "$Path.$([guid]::NewGuid().ToString('N')).download"
    try {
        Invoke-WebRequest -UseBasicParsing -Uri $Uri -OutFile $download
        if ((Get-FileHash -LiteralPath $download -Algorithm SHA256).Hash -ne $Sha256) {
            throw "Downloaded model checksum failed for $Path."
        }
        Move-Item -LiteralPath $download -Destination $Path
    } finally {
        if (Test-Path -LiteralPath $download) { Remove-Item -LiteralPath $download }
    }
}

Push-Location -LiteralPath $repo
try {
    $versionCheck = "import sys, struct; assert sys.version_info[:2] == (3, 11) and struct.calcsize('P') == 8, 'NV1 setup needs 64-bit Python 3.11'"
    if (!(Test-Path -LiteralPath $interpreter -PathType Leaf)) {
        $prefix = @()
        if ($Python) { $basePython = $Python }
        elseif (Get-Command py.exe -ErrorAction SilentlyContinue) { $basePython = 'py.exe'; $prefix = @('-3.11') }
        elseif (Get-Command python.exe -ErrorAction SilentlyContinue) { $basePython = 'python.exe' }
        else { throw 'Install 64-bit Python 3.11 with Tcl/Tk or supply its python.exe with -Python.' }
        Invoke-Python $basePython ($prefix + @('-c', $versionCheck))
        Invoke-Python $basePython ($prefix + @('-m', 'venv', $venv))
    }
    Invoke-Python $interpreter @('-c', $versionCheck + '; import tkinter; tkinter.Tcl()')
    $install = @('-m', 'pip', 'install', '-r', 'requirements-dashboard.txt')
    if (!$DemoOnly) { $install += @('-r', 'requirements-vision.txt', '-r', 'requirements-vad.txt') }
    Invoke-Python $interpreter $install
    Invoke-Python $interpreter @('-m', 'pip', 'check')

    if (!$DemoOnly) {
        $models = Join-Path $repo '.tools'
        New-Item -ItemType Directory -Path $models -Force | Out-Null
        Install-Model (Join-Path $models 'face_landmarker.task') `
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' `
            '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
        Install-Model (Join-Path $models 'silero_vad.onnx') `
            'https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.2/src/silero_vad/data/silero_vad.onnx' `
            '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
        $envFile = Join-Path $repo '.env'
        if (!(Test-Path -LiteralPath $envFile)) { [IO.File]::Copy((Join-Path $repo '.env.example'), $envFile, $false) }
        Write-Host 'Live setup complete. Set OPENAI_API_KEY in .env before starting a live session.'
    } else {
        Write-Host 'Demo setup complete. Run scripts\launch.ps1 -Demo.'
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    Pop-Location
}
