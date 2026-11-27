# Second Voice AI

Second Voice AI is a wearable assistive communication prototype for people with dysarthria, aphasia, and other speech difficulties, including after a stroke. Stage 1 provides a local audio diagnostic for AirPods microphone capture, AirPods private playback, and a computer speaker test.

## Run the hardware check

From the project root in PowerShell, use the workspace's Python 3.11 environment and list the audio devices.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m scripts.test_audio list
```

For a fresh checkout with Python 3.11 already installed, create that environment first. `py -3.14` also works in the creation command.

```powershell
py -3.11 -m venv .venv311
.\.venv311\Scripts\python.exe -m pip install -r requirements.txt
```

1. Pair your AirPods Pro 3 in **Settings → Bluetooth & devices → Add device → Bluetooth**. With both earbuds in the open case, double-tap the front until the light flashes white. Select the AirPods in Windows, wait for them to connect, then put them in your ears and rerun `list`. [Apple pairing instructions](https://support.apple.com/en-us/108786)
2. In the device list, use **Windows WASAPI** rows. For the AirPods microphone, copy the **Name** with an **In** count above zero. For the AirPods private playback and the built-in speakers, copy each **Name** with an **Out** count above zero. Names can contain parentheses. The **Index** column is diagnostic. Pick two distinct output names and use the name for the built-in physical speakers.
3. In the same PowerShell window, paste the names when prompted. The built-in speaker name observed on the prototype PC was `Speakers (Realtek(R) Audio)`.

```powershell
$AirPodsMic = Read-Host 'Paste the AirPods WASAPI input name'
$AirPodsOut = Read-Host 'Paste the AirPods WASAPI output name'
$ComputerOut = Read-Host 'Paste the built-in speaker WASAPI name'
& $StagePython -m scripts.test_audio private-tone --private $AirPodsOut --public $ComputerOut
& $StagePython -m scripts.test_audio public-tone --public $ComputerOut --private $AirPodsOut
```

4. Verify the first tone is audible only in the earbuds and the second only on the computer speakers. Then record a short, non-sensitive sentence. Listen for the phrase in the earbuds on each of three cycles.

```powershell
& $StagePython -m scripts.test_audio roundtrip --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --seconds 3 --repeat 3
```

5. Test disconnection with the following command. Switch Bluetooth off or put both earbuds in their case and close the lid while recording or during the longer pause before playback. Check for a diagnostic error and silence on the computer speakers. An audio diagnostic failure returns exit code `1`. Reconnect and rerun `list` and the tone checks before continuing.

```powershell
& $StagePython -m scripts.test_audio roundtrip --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --seconds 3 --settle-seconds 5
$LASTEXITCODE
```

Recordings stay in memory by default. For an optional local PCM16 WAV, add `--save .\stage1-sample.wav` to a single-cycle `roundtrip`. To replay the file in the earbuds, use the command below. Existing WAV files are preserved.

```powershell
& $StagePython -m scripts.test_audio private-wav .\stage1-sample.wav --private $AirPodsOut --public $ComputerOut
```

To reuse selections, copy `.env.example` to `.env` and set the three device names. Command arguments override process environment variables, which override `.env`. Run `& $StagePython main.py --help` for the same CLI through the project entry point.

## Bluetooth troubleshooting

- **AirPods show up only as WDM-KS or are absent.** A hands-free driver entry can appear before Windows exposes an active WASAPI endpoint. Check that the AirPods are connected in Bluetooth settings and visible under both **Input** and **Output** in **Settings → System → Sound**. Run `list` again from a fresh process. If the audio endpoints still fail to appear, remove the AirPods in Bluetooth settings, pair again, and check for updated Bluetooth and audio drivers from the PC manufacturer. [Microsoft Bluetooth audio troubleshooting](https://support.microsoft.com/en-us/windows/hardware/audio/fix-sound-or-audio-problems-in-windows)
- **Microphone missing or very quiet.** In **Settings → Privacy & security → Microphone**, enable **Microphone access** and **Let desktop apps access your microphone**. In **System → Sound → Input**, select the AirPods for Windows' microphone test and check the input meter while speaking. [Microsoft microphone troubleshooting](https://support.microsoft.com/en-us/windows/hardware/drivers/fix-microphone-problems)
- **Playback sounds telephone-like, is delayed, or drops.** Bluetooth Classic uses A2DP for stereo playback and HFP for microphone capture with mono playback. Windows 11 normally presents one input and one output for the headset and switches profiles as apps open and close the microphone. Close call apps or browser tabs that may hold the AirPods mic. The diagnostic closes the mic stream and waits 0.8 seconds. Try `--settle-seconds 2` if the transition is slow. [Microsoft Bluetooth Classic audio documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/bluetooth-classic-audio)
- **Checking for simultaneous stereo and capture.** On compatible Windows 11 24H2 or later PCs, Bluetooth LE Audio, compatible drivers, and a compatible headset may allow stereo while the microphone is active. Check Windows for **Use LE Audio when available** and **Format when microphone is active**. Stage 1 uses sequential capture and playback. [Microsoft LE Audio compatibility](https://support.microsoft.com/en-us/windows/hardware/bluetooth/configuring-bluetooth-le-audio-quality-settings-on-windows-11)
- **Use the computer microphone if headset capture is unavailable.** Keep the AirPods output selected, and pass the exact built-in mic name as `--input`. The prototype PC listed `Microphone Array (Realtek(R) Audio)`. This verifies the fallback path with the headset still used for private playback.

## Automated verification

```powershell
& $StagePython -m unittest discover -s tests -v
```

See [PROGRESS.md](PROGRESS.md) for verification status and [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries.
