[CmdletBinding()]
param([string]$Python, [switch]$DemoOnly, [switch]$Offline)

$ErrorActionPreference = 'Stop'
# The progress bar slows large downloads in Windows PowerShell 5.1.
$ProgressPreference = 'SilentlyContinue'
if ($DemoOnly -and $Offline) {
    [Console]::Error.WriteLine('Choose either -DemoOnly or -Offline.')
    exit 1
}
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
    if ($Offline) { $install += @('-r', 'requirements-offline.txt') }
    Invoke-Python $interpreter $install
    Invoke-Python $interpreter @('-m', 'pip', 'check')

    if (!$DemoOnly) {
        $models = Join-Path $repo '.tools'
        New-Item -ItemType Directory -Path $models -Force | Out-Null
        if ($Offline) {
            # Pinned revisions. Whisper small.en (MIT) and Qwen2.5 1.5B Instruct Q4_K_M (Apache-2.0).
            $whisper = Join-Path $models 'whisper-small.en'
            New-Item -ItemType Directory -Path $whisper -Force | Out-Null
            $whisperUrl = 'https://huggingface.co/Systran/faster-whisper-small.en/resolve/d1d751a5f8271d482d14ca55d9e2deeebbae577f'
            $whisperFiles = [ordered]@{
                'config.json' = '666a9605530ac1f61fa8177f3702b4dacec9966749e42610839fcc32661d5fae'
                'tokenizer.json' = '929c5252409436dce1b38a75d1abbcb5e132d170d8e324e4e04ed915fa2d22df'
                'vocabulary.txt' = 'ff77588746d3a2595d32ab5b69ffd7b95ce2441ac57533cb66fc3eb575a115cf'
                'model.bin' = '62b2a45b05ee59acb4a5341b33ee35e041395d378d418a18acfe4c9e768ee37a'
            }
            foreach ($name in $whisperFiles.Keys) {
                Install-Model (Join-Path $whisper $name) "$whisperUrl/$name" $whisperFiles[$name]
            }
            Install-Model (Join-Path $models 'qwen2.5-1.5b-instruct-q4_k_m.gguf') `
                'https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf' `
                '6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e'
            $voiceRelease = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1'
            Install-Model (Join-Path $models 'kokoro-v1.0.onnx') `
                "$voiceRelease/kokoro-v1.0.onnx" 'beb0d1848dee9a49da392cc3df26958d46cfa35d321edf434f52949153f0df3a'
            Install-Model (Join-Path $models 'voices-v1.0.bin') `
                "$voiceRelease/voices-v1.0.bin" 'bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d'
            Install-Model (Join-Path $models 'speaker-campplus.onnx') `
                'https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx' `
                '98daf9bcf1c8abf3db374fec4c27a5eda7c58705bb3f180d057b085a72a88bb5'
        }
        Install-Model (Join-Path $models 'face_landmarker.task') `
            'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' `
            '64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff'
        Install-Model (Join-Path $models 'silero_vad.onnx') `
            'https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.2/src/silero_vad/data/silero_vad.onnx' `
            '1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3'
        $envFile = Join-Path $repo '.env'
        if (!(Test-Path -LiteralPath $envFile)) { [IO.File]::Copy((Join-Path $repo '.env.example'), $envFile, $false) }
        if ($Offline) { Write-Host 'Offline setup complete. Run scripts\launch.ps1 -Offline. No API key is needed.' }
        else { Write-Host 'Live setup complete. Set OPENAI_API_KEY in .env before starting a live session.' }
    } else {
        Write-Host 'Demo setup complete. Run scripts\launch.ps1 -Demo.'
    }
} catch {
    [Console]::Error.WriteLine($_.Exception.Message)
    exit 1
} finally {
    Pop-Location
}
