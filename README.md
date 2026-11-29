# NV1 · Second Voice AI

NV1 is a Windows assistive communication prototype for people whose speech can be difficult to understand, including people with dysarthria or aphasia. Speak naturally, hear a proposed sentence privately in your AirPods, and decide whether to say it through your computer speakers.

**Listen → Transcribe → Preview privately → Confirm → Speak**

The speakers stay locked until you confirm the exact sentence you heard. A rejection advances to the next private option. In an automatic session, NV1 returns to listening after delivery, the final rejection, or a timeout.

[Quick start](#quick-start) · [AirPods setup](#set-up-airpods-and-speakers) · [Hands-free controls](#choose-hands-free) · [Troubleshooting](#troubleshooting)

**Learn more:** [Presentation video](docs/video/nv1-presentation.mp4) · [How NV1 works (diagrams)](https://claude.ai/artifact/13PkHRbCvhdPDqYwngWhNU) · [Why it matters (research brief)](https://claude.ai/artifact/WJpy5q5qEu2SfrFt62i5Vu)

## Quick start

Use a Windows PC and **64-bit Python 3.11 with Tcl/Tk and pip**. Open PowerShell in the project folder that contains `main.py`. Pair your AirPods Pro 3 and have the computer speakers available for live speech. A built-in or USB microphone can also be used.

### Use your real microphone offline

Run setup once while connected to the internet. It creates `.venv311`, installs dependencies, and verifies the local model files. After setup, offline mode uses no API key or internet connection and supports English speech.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Offline
```

If you already have NV1 installed, rerun offline setup once to get the faster Kokoro model (about 310 MiB). It uses the same Heart, Michael, and Emma voice presets.

Open the desktop app.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Offline
```

If setup needs an explicit interpreter, add `-Python "C:\path\to\python.exe"` to the setup command. The execution-policy setting applies to the PowerShell process that runs the script.

### Try the simulated demo

The demo opens the dashboard with sample speech and manual decisions. It uses no microphone, camera, speakers, cloud connection, or persistent memory. Setup is only needed if you have yet to install the app.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -DemoOnly
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Demo
```

Select **Start listening**, reject the first suggestion, then confirm the replacement. Open **Memory** to see the temporary example for that demo window.

![NV1 dashboard showing simulated speech, ranked private previews, and the locked speaker confirmation controls](docs/images/nv1-dashboard.png)

*Simulated Communication session. The raw transcript is above the ranked options, and the speakers are locked while the user reviews a private preview.*

## Set up AirPods and speakers

1. Open **Settings → Bluetooth & devices → Add device → Bluetooth** in Windows. With both AirPods Pro 3 in the open case, double-tap the front until the light flashes white, then select the AirPods in Windows. [Apple pairing instructions](https://support.apple.com/en-us/108786)
2. In NV1, open **Devices** and select **Refresh audio**. Choose three routes by their exact Windows device names.

   | Route | Typical selection |
   | --- | --- |
   | **Microphone** | AirPods microphone or the PC’s microphone array |
   | **Private output** | AirPods headphones |
   | **Public output** | Built-in PC speakers, such as `Speakers (Realtek(R) Audio)` |

3. Run **Test mic level**, **Test private tone**, and **Test speaker tone**. Listen for each tone at its selected destination. The private and public outputs must be distinct.
4. Open **Communication** and speak once it shows **Listening**. Select **Start listening** if the mic is off, or **Record once** to capture a single turn. Standard offline mode starts listening once all three routes are selected. **Stop** or **Escape** stops capture and cancels the pending turn.

For repeat launches, set `SECOND_VOICE_INPUT_DEVICE`, `SECOND_VOICE_PRIVATE_DEVICE`, and `SECOND_VOICE_PUBLIC_DEVICE` in `.env`. Use the exact **Windows WASAPI** endpoint names printed by the audio diagnostic.

## Review a sentence

1. Say a short phrase, such as “coffee… milk, please.” The raw speech-to-text appears above up to three interpretations.
2. Listen to the full private preview. Use **Replay** to hear it again. In modes that allow direct selection, use **Preview** or press **1**, **2**, or **3** to hear another option.
3. Select **Confirm and speak** to send that preview to the PC speakers. Select **Reject preview** to hear the next option privately. The default keyboard shortcuts are **Ctrl+Enter** and **Ctrl+R**.

Stop listening to switch voices with **Voice** on Communication or **Speech voice** in Accessibility. Offline mode offers **Heart**, **Michael**, and **Emma**, a British English voice. Use **Preview voice in AirPods** in Accessibility to hear a private sample. The **Speech-ending silence** setting gives the speaker more time between fragments. **Speech end to preview ready** measures from the last detected speech to when the app hands the preview to playback. Bluetooth startup can add time.

Offline speech detection uses Silero by default. Whisper transcribes during pauses, Qwen proposes sentences, and Kokoro reads the previews. In standard offline mode, the first full option can play while the other options finish.

### Reduce background speech

Stop listening and open **Accessibility → Focus on my voice → Learn my voice**. Use the microphone you plan to speak into. When prompted, speak naturally for eight seconds with other voices quiet. Then select **Start listening** in Communication. NV1 checks short speech windows against the learned voice so nearby speech is less likely to start a turn or keep it open. When two people talk at once, the microphone still captures a mixture. Very short or quiet words can be missed while voice focus is on.

Use **Clear voice match** to return to ordinary automatic listening. The match stays in local memory for the current app session, and NV1 discards the enrollment recording after processing. **Record once** uses ordinary microphone capture. If your installation is missing the local speaker model, rerun offline setup.

## Choose hands-free

| Control | Confirm | Reject |
| --- | --- | --- |
| **AirPods nod / shake** | Nod once after the preview when the app says **Ready** | Shake your head once |
| **AirPods sequential review** | Squeeze the stem twice, about one second apart | Squeeze once |

**AirPods head motion.** This offline mode uses WPods Service on Windows to read AirPods Pro 3 motion. Install and start the service if it is missing. Wear both earbuds, stop listening, and open **Devices → Calibrate AirPods**. Hold your head still in a comfortable position facing any direction. To teach the nod, dip your chin once and return to your starting position. Teach two natural shakes when prompted. Return to your starting position between the glance-down, nod, and shake checks. Start listening after the guide passes. If someone else wears the AirPods, have them run **Calibrate AirPods**. Run **Test gestures** after changing sensitivity. [WPods setup and hardware notes](PROGRESS.md#wpods-hardware-test-setup)

**Stem review.** In **Devices → Decide with**, select **AirPods sequential review** and run **Test AirPods buttons**. Windows must deliver the media command to NV1. Close another media app if it receives the squeeze. To launch directly into the stem test with the microphone off, run the following command. [Apple stem controls](https://support.apple.com/guide/airpods/use-controls-and-gestures-with-your-airpods-devb2c431317/web)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Offline -AirPodsStem
```

## Memory and privacy

- **Offline processing** keeps speech, previews, and gesture data on the PC. NV1 keeps recordings and camera frames in memory by default. The capture stream closes before playback.
- **Optional learning** uses examples only after you confirm a preview and speaker playback completes. In **Memory**, enable **Use my profile** and **Learn from confirmed speech after speaker playback**, then select **Save profile**. Use **Reload** to review learned mappings or **Delete profile** to remove the local profile. The profile also saves voice and accessibility preferences.
- **Cloud processing** requires an API key and separate consent for transcription, reconstruction, and synthesis. Those steps send audio, transcript and permitted context, and the candidate text respectively. Profile context sharing has its own permission. [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)

<details>
<summary>Set up the optional cloud and webcam mode</summary>

Run standard setup and put your `OPENAI_API_KEY` in the ignored `.env` file. Then run the launcher with its default mode and enable the three processing permissions in **Devices**.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1
```

For webcam decisions, open **Devices → Scan cameras**, select the camera, and run **Calibrate**. Face the camera in even light and hold your neutral posture during calibration. Wait for the decision prompt before nodding or shaking. Use **Camera → Off** for manual controls. Camera frames are processed locally.

</details>

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Setup opened as a text file or the command cannot find `main.py` | Run the PowerShell commands from the project folder. The launcher’s `-Offline -Check` flags validate dependencies and local model files. |
| AirPods are missing in NV1 | Check they are connected in Windows, verify they appear under **Settings → System → Sound**, then refresh audio. Reconnect or pair again if the endpoint is still missing. |
| The headset mic is quiet or unavailable | Enable desktop microphone access in Windows. Select the PC microphone in NV1 and keep the AirPods as private output if the headset mic still fails. |
| Preview audio sounds thin, clips, or drops | Classic Bluetooth uses a hands-free profile when the headset mic is open. Close call apps that hold the mic, or use the PC microphone and test both outputs again. [Microsoft Bluetooth audio overview](https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/bluetooth-classic-audio) |
| Gestures are missed during a conversation | Wait for playback to finish and for **Ready**. Run **Test gestures** again if tracking is lost. Keep WPods Service running and close a separate WPods tray app if it holds the accessory channel. |
| NV1 ends the turn during a pause | Raise **Accessibility → Speech-ending silence** and try the same phrase again. |

## Developer verification

Check the offline installation, list the available endpoints, and run the automated tests.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Offline -Check
& .\.venv311\Scripts\python.exe -m scripts.test_audio list
& .\.venv311\Scripts\python.exe -m unittest discover -s tests -v
```

<details>
<summary>Audio routing and disconnection checks</summary>

Choose exact WASAPI names from `list`. Check each tone before using a short, non-sensitive phrase in a three-cycle round trip. Recordings stay in memory unless you add `--save` to a single cycle.

```powershell
$Nv1Python = '.\.venv311\Scripts\python.exe'
$Nv1Mic = Read-Host 'Exact WASAPI microphone name'
$Nv1Private = Read-Host 'Exact WASAPI AirPods output name'
$Nv1Public = Read-Host 'Exact WASAPI computer speaker name'
& $Nv1Python -m scripts.test_audio private-tone --private $Nv1Private --public $Nv1Public
& $Nv1Python -m scripts.test_audio public-tone --public $Nv1Public --private $Nv1Private
& $Nv1Python -m scripts.test_audio roundtrip --input $Nv1Mic --private $Nv1Private --public $Nv1Public --seconds 3 --repeat 3
```

Run the round trip with `--settle-seconds 5` while checking a disconnect during capture or the pause before playback. Expect an error and silence on the computer speakers. Reconnect, refresh the device list, and check the tones again.

</details>

<details>
<summary>Motion, provider, and profile diagnostics</summary>

Start with `--help` to see the supported arguments. Provider diagnostics require the matching cloud permissions for live API requests.

```powershell
$Nv1Python = '.\.venv311\Scripts\python.exe'
& $Nv1Python -m scripts.probe_airpods_motion --help
& $Nv1Python -m scripts.test_camera --help
& $Nv1Python -m scripts.test_transcription --help
& $Nv1Python -m scripts.test_reconstruction --help
& $Nv1Python main.py communicate --help
& $Nv1Python main.py profile --help
```

For a missing gesture during offline speech review, set `$env:NV1_MOTION_TRACE = '1'` in PowerShell before launching. The notice line reports technical counts and timing after each decision window. To check the accessory feed directly, close NV1's motion test before running `scripts.probe_airpods_motion`.

</details>

NV1 is a prototype. Clinical validation is still pending. Verify routing, gesture reliability, and response time with the intended setup and speaker before relying on it.

[Architecture](ARCHITECTURE.md) · [Hardware verification and progress](PROGRESS.md) · [Development instructions](AGENTS.md) · [Environment template](.env.example)
