# NV1

NV1 is an assistive communication prototype for people with dysarthria, aphasia, and other speech difficulties, including after a stroke. It listens during an explicitly enabled session, proposes an interpretation, and plays it privately through AirPods. A deliberate nod or a manual confirmation releases that exact preview to the separately selected computer speakers. A head shake or manual rejection advances to another possibility or asks for clarification. Optional local memory supplies relevant examples from previous confirmed deliveries.

## Windows quick start

Install Git and 64-bit Python 3.11 with Tcl/Tk and pip. In PowerShell, run the commands below. The setup creates `.venv311`, installs the pinned dependencies, downloads and checks the two local models, and creates an ignored `.env` if one is missing. Internet access is needed for the first installation. [Python on Windows](https://docs.python.org/3.11/using/windows.html)

```powershell
git clone https://github.com/BGNuri24/NV1.git
cd NV1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1
notepad .env
```

Create an OpenAI project API key, set `OPENAI_API_KEY=` in `.env`, and save. NV1 uses the same key for transcription, sentence reconstruction, and speech synthesis. Keep the key local and out of screenshots and Git. [OpenAI API keys](https://platform.openai.com/api-keys)

If Python is installed outside your PATH, pass `-Python "C:\path\to\python.exe"` to the setup command. The execution policy flag applies to the child PowerShell process.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Check
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1
```

The launch check verifies local dependencies and model availability. Follow the rehearsal steps below to check routing, gestures and live API access.

### Connect and rehearse

1. Pair the AirPods Pro 3 in Windows. In **Devices**, select **Refresh audio**, then select the exact **WASAPI** AirPods microphone, the AirPods **Private output**, and a distinct **Public output** on the PC. Run **Test mic level**, **Test private tone**, and **Test speaker tone**. Verify that each tone is audible only at its selected destination. [Bluetooth troubleshooting](#bluetooth-troubleshooting)
2. Select **Scan cameras**, choose the working camera, and select **Calibrate**. Sit comfortably with your whole face in view, look at the screen and hold your neutral position until calibration finishes. In **Accessibility**, tune gesture sensitivity and speech-ending silence for the speaker. Verify a deliberate nod and shake, then look away during a preview and confirm that the speakers stay silent. Set **Camera** to **Off** for the manual route. [Detailed camera calibration and diagnostics](#calibrate-and-test-webcam-gestures-stage-5)
3. With the speaker's consent, enable the three **Cloud permissions** in **Devices**. To demonstrate learning, open **Memory**, enable the profile, learning, and context sharing, then select **Save profile** before starting. Use non-sensitive example speech with everyone at the demo.
4. In **Communication**, select **Start listening** for automatic capture or **Record once** for manual capture. Listen to the entire private preview. Nod to confirm or shake to reject. The corresponding buttons and **Ctrl+Enter**/**Ctrl+R** are also available by default. Press **Stop** or **Escape** to cancel and turn off the mic. Test cancellation, an AirPods disconnect and camera loss before presenting.

If the AirPods input fails the check, a tested Windows microphone with the AirPods kept as the private output is an option. Identify the microphone you actually use. If private routing, internet, or gesture recognition cannot be rehearsed, use the offline backup for that part.

## Offline hands-free test mode

Your real microphone, with every model running on this PC. The mode needs no API key and no internet after setup. Transcription uses Whisper `small.en` (English only) through faster-whisper. Interpretation uses Qwen2.5 1.5B Instruct through llama.cpp. Speech uses one of two [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) voices. Setup downloads about 1.75 GB once and checks every model file by SHA-256.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -Offline
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Check -Offline
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Offline
```

Put the three exact WASAPI names in `.env` (`SECOND_VOICE_INPUT_DEVICE`, `SECOND_VOICE_PRIVATE_DEVICE`, `SECOND_VOICE_PUBLIC_DEVICE`). **Listening then starts by itself when the window opens.** Otherwise select them in **Devices**, and listening starts as soon as all three are chosen. The first preview takes longer while the local models load. The Communication page shows the raw transcript above the ranked options and marks the option currently being previewed.

After the private preview, click **Preview** beside an option or press **1**, **2**, or **3** to hear that option in the AirPods. Use **Replay** to hear the current option again. After playback ends, select **Confirm and speak** to send that exact preview to the speakers. **Reject preview** skips the current option for this turn and plays the highest-ranked remaining option privately.

### Choose with AirPods stem presses

```powershell
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\scripts\launch.ps1 -Offline -AirPodsStem
```

This opens **NV1** on the Devices page with **AirPods sequential review** selected. The microphone stays off until you start listening.

1. Pair the AirPods and select them as **Private output**. Open **Test AirPods buttons**. Squeeze once and wait for the result, then try two separate squeezes about one second apart.
2. Open **Communication**, start listening, and speak. NV1 reads each option number and sentence privately. Once the sentence finishes, squeeze once to reject it and hear the next option. To speak the current option, squeeze twice about one second apart after the sentence. The squeeze instructions stay on screen. **Reject preview** and **Confirm and speak** provide the same actions on screen.
3. If the final option is rejected, NV1 asks you privately to rephrase. If you give no decision, the preview times out. In either case, NV1 resumes listening with the speakers locked.

**AirPods single-press scan** reads each available option privately and waits up to six seconds before moving on. Press once to choose the current option and once more after the confirmation prompt. **AirPods stem presses** uses the earbuds' built-in rapid press patterns. In that mode, repeat the same pattern after the confirmation prompt.

### Offline response time

In the offline dashboard, NV1 warms its local models when the app opens. During automatic listening, it starts transcribing at short pauses and keeps listening in case you continue. A clear, complete phrase can end the recording up to about 0.7 seconds sooner. Fragmented speech or a long pause earlier in the sentence keeps the longer wait you set in **Accessibility → Speech-ending silence**.

With buttons, nod and shake, or sequential stem review, the AirPods read the first complete option as soon as it is ready. The other options appear as they become available. A rejection advances as soon as the next option is ready. Confirming releases only the exact sentence you heard. **Speech end to preview ready** measures from the last detected speech to the moment NV1 hands the prepared preview to playback. Bluetooth startup adds time after that measurement.

### Choose an offline voice

Stop listening and open **Accessibility → Speech voice**. Choose **Heart** for a lighter voice or **Michael** for a deeper voice. Both speak English and use a slightly slower default pace. **Preview voice in AirPods** plays a short sample through the selected private output. The chosen voice and speed apply the next time you start listening. To keep the selection across restarts, use **Memory → Save profile**. A saved voice outside the two choices opens as Heart. Your saved speed still applies.

The AirPods stem maps these presses to Play/Pause, Next, and Previous. NV1 accepts Windows media commands addressed to its own session, including commands from a media keyboard. If a pattern goes to another app, close that app and try the device test again. [Apple's stem controls](https://support.apple.com/guide/airpods/use-controls-and-gestures-with-your-airpods-devb2c431317/web)

Each turn works like this:

1. Speak. Silero detects the start and end of speech, and the microphone closes before any processing.
2. The app transcribes locally and suggests up to three sentences. Each must keep your names, numbers and negations and use at least half of your words. If nothing qualifies, your AirPods ask you to say it another way and listening resumes.
3. Option 1 plays in the AirPods only. The decision window opens only after the preview finishes.
4. **Confirm** plays that exact sentence once on the speakers, then listening resumes. **Reject** plays the next option privately. Rejecting every option brings a private request to rephrase, then listening resumes. The selected decision mode also accepts AirPods stem presses or head gestures as described above.
5. A timeout plays nothing and listening resumes. A disconnected device plays nothing and pauses the session, with the error shown.

### Test camera-free AirPods head motion

1. Wear both connected AirPods Pro 3, stop listening and open **Devices → Calibrate AirPods**. NV1 uses the installed WPods Service to read the AirPods sensors. If another program has the accessory channel open, exit the WPods tray app or close the old calibration window and try again.
2. Look comfortably at the screen for the resting-position check. On **MOVE NOW**, teach NV1 your usual nods, then repeat the same motion with smaller nods. Do the same for shakes. NV1 compares the examples for a consistent direction and uses the smaller range to set sensitivity.
3. Follow **LOOK DOWN**, **KEEP LOOKING DOWN**, and **LOOK BACK UP**. This checks that a held glance leaves the preview private.
4. Wait for **MOVE NOW**, then give one nod. At the next prompt, wait for **MOVE NOW** again and give one shake. The screen explains a missed attempt. The rehearsal uses the Communication detector with the camera, microphone, and speakers closed. **Escape** cancels.
5. After all checks pass, select the calibrated AirPods as **Private output** and start listening. Wait for **Ready** after each private preview, then give one natural nod to speak or a gentle shake to skip. If you change gesture sensitivity, run **Test gestures** to verify the new setting.

**Motion trace.** If nods or shakes do nothing during speech review, start NV1 with the trace on. After each decision window, the notice line shows how many motion samples arrived, how old the oldest one was, gaps, detected gestures and discarded gestures. Only these counts are shown. No poses or samples are displayed or saved.

```powershell
$env:NV1_MOTION_TRACE = '1'
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Offline
```

**Developer diagnostic.** Run the probe with NV1's motion test closed. The probe checks Pro 3 orientation packets, and its optional `--forward` mode sends six little-endian OpenTrack doubles to `127.0.0.1:4242`. The guided test runs entirely inside NV1. [WPods source](https://github.com/FPNDev/wpods) · [Motion request and frame format](https://github.com/FIocker/aap-head-tracker)

```powershell
$AirPodsAddress = Read-Host 'AirPods Bluetooth address'
& .\.venv311\Scripts\python.exe -m scripts.probe_airpods_motion --address $AirPodsAddress --seconds 8
& .\.venv311\Scripts\python.exe -m scripts.probe_airpods_motion --address $AirPodsAddress --forward
```

**Data handling.** Recordings and motion samples stay in memory. If you opt in to learning, NV1 saves the transcript and the exact wording you confirmed after speaker playback completes. Offline mode keeps this text on the PC. See [personalization](#use-and-manage-personalization-stage-7) to review or delete it.

## Offline demonstration

If the full setup already ran, start the demo directly. On a machine being prepared only for the offline demo, install its dependencies while still online.

```powershell
# One-time installation if the full setup has not run
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup.ps1 -DemoOnly

# Use this at the event, including with the network disconnected
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\launch.ps1 -Demo
```

The dashboard displays **SIMULATED DEMO** throughout. It uses fixture text and illustrates the audio and gesture workflow with status changes and manual decisions. It opens no microphone, camera, speakers, or cloud connection, and makes no profile writes. It produces no sound.

1. In **Communication**, select **Start listening**. The fixture shows a fragmented request for coffee with milk. When the decision opens, select **Reject** on the first preview that asks for milk alone.
2. Wait for the replacement preview. Select **Confirm** on the coffee-with-milk sentence. Point out that the simulated speaker state remained locked until the second decision.
3. Open **Memory** to see the example saved for this window. Go back to **Communication** and select **Start listening** again. The matching sentence is now offered first and still requires confirmation. **Stop** or **Escape** cancels. Closing the window clears simulated memory.

## Two-minute live demo

| Time | What to show |
| --- | --- |
| 0:00–0:18 | Explain that some people can know what they want to say while a listener hears only fragments. NV1 offers a private preview and leaves the decision with the speaker. Briefly point out the separate AirPods and PC routes. |
| 0:18–0:43 | Select **Start listening** and say a short fragmented phrase such as “cof… mi, please.” Point to the captured transcript and the proposed interpretation. Say what you actually see on screen. |
| 0:43–1:04 | Listen to the AirPods preview. Nod only when the candidate is right. Let the audience hear the confirmed public speech and show listening resume. Use a different utterance if clarification was needed. |
| 1:04–1:30 | Try an ambiguous utterance. If a candidate is wrong, shake your head and point out that the speakers remain locked while the next preview is offered. If live candidates are correct or the hardware fails, open the labeled offline demo to show a repeatable rejection. |
| 1:30–1:48 | Stop the live session. Open **Memory** and select **Reload**. Show the confirmed mapping from the successful turn. If using the offline backup, show its temporary example and the next matching preview. |
| 1:48–2:00 | Close with the project direction. Move the laptop workflow to a portable wearable and test access, false confirmations and routing with consenting users. |

Keep the offline window ready before presenting. If a live check fails, name the failure and switch to the simulated sequence above. Present the simulation as a workflow illustration.

### Product direction

The initial users are people who can benefit from a private, low-effort way to communicate when speech is fragmented or hard to hear. A potential commercial model combines a wearable purchase with optional hosted transcription and voice services. Another route is distribution through assistive-technology providers. Both are proposals to validate with users and partners.

A future standalone wearable could move speech detection, gesture processing, and routing controls onto a small battery-powered device while retaining separate private and public outputs. Prototype work would focus on ergonomics, battery life, recovery from disconnects, privacy, and validation with consenting users.

## Privacy and release status

| Data | Handling |
| --- | --- |
| Microphone | Live capture runs during authorized listening and closes before the app processes or plays speech. Nearby conversations can be captured during an active session. The app keeps recordings in memory by default. Audio diagnostics save a WAV only when asked. |
| OpenAI | With separate permissions, transcription receives a WAV and language/model settings, reconstruction receives text and any authorized, bounded profile hints with `store=false`, and Realtime synthesis receives the candidate sentence and voice settings. Provider handling depends on the endpoint and account controls. |
| Webcam | Frames are processed locally for gestures and remain transient. |
| Memory | The ignored local profile stores text and preferences. Optional learning happens after confirmed public delivery. In **Memory**, disable and save to stop learning and sharing, or delete the profile. Restart the app to reload startup preferences. |

[OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)

The live path depends on OpenAI access, distinct WASAPI endpoints, and a working webcam for gestures. Transcription and reconstruction can misinterpret weak or fragmented speech. Head movements, lighting, and face visibility affect gesture detection. Use the private preview and the manual controls when needed. The six-second processing target and the full AirPods-to-speaker loop still require measurement on the demo PC. The prototype has no clinical validation. See [the final test and release report](PROGRESS.md#stage-10--release-and-hackathon-preparation) and [the system architecture](ARCHITECTURE.md).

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

## Run the transcription check (Stage 2)

Stage 2 records one utterance at a time and prints the raw transcription returned by OpenAI. It does not correct or interpret the text. Run `pip install -r requirements.txt` again after pulling to add the `openai` package.

1. **Configure API access.** Create an API key at <https://platform.openai.com/api-keys>; the account needs billing enabled. Copy `.env.example` to `.env` and set `OPENAI_API_KEY`. `.env` is git-ignored. Without a key the diagnostic still records, but it uses a mock service that prints `SIMULATED RESULT` and never shows a transcript.
2. **Give consent to cloud processing** by setting `SECOND_VOICE_CLOUD_CONSENT=yes` in `.env` or adding `--cloud-consent` to each command. Without it, a configured key is refused before any recording starts. See [Transcription data handling](#transcription-data-handling).
3. **Record with manual controls.** Press Enter to start, speak, and press Enter to stop. Recording stops automatically after 30 s. `--repeat 5` runs five cycles.

```powershell
& $StagePython -m scripts.test_transcription live --input $AirPodsMic --language en --cloud-consent --repeat 5
```

Each cycle prints the capture length and peak level, then `Transcript: "..."`, the status, the model, the audio duration, and the API latency. The latency is the upload-and-response round trip. Statuses:

| Status | Meaning |
| --- | --- |
| `transcribed` | OpenAI returned text. It is shown exactly as returned. |
| `no_speech` | The audio was uploaded and OpenAI returned no text. |
| `empty_audio` | The recording was shorter than 0.3 s or silent (peak below 0.001), so it was not uploaded. |
| `simulated` | No API key is configured. The mock was used and nothing was transcribed. |

Other options:

- `--seconds 5` records a fixed length after Enter.
- `--language auto` (or a blank `SECOND_VOICE_LANGUAGE`) lets the model detect the language.
- `--model` overrides `SECOND_VOICE_TRANSCRIPTION_MODEL`.
- `--timeout` sets the API timeout. The default is 30 s, with no automatic retry.
- `--save .\sample.wav` exports a single-cycle recording.

To re-run a saved or prepared WAV without recording, use the following command.

```powershell
& $StagePython -m scripts.test_transcription file .\sample.wav --language en --cloud-consent
```

If you run the diagnostic outside an interactive terminal (for example with stdin closed), it exits with code `1`. API, network, timeout and audio failures also exit with `1` and print a message without the key.

### Transcription data handling

- **What leaves the machine:** each recording that passes the empty-audio check is encoded in memory as a 16-bit PCM WAV and sent over HTTPS to OpenAI's `/v1/audio/transcriptions` endpoint, along with the model name, the optional language code, and the fixed verbatim-style prompt in `config.py`. Nothing is uploaded without the API key and consent.
- **Why:** to turn the speech into text for the later reconstruction stage.
- **OpenAI's handling:** according to [OpenAI's data controls](https://developers.openai.com/api/docs/guides/your-data) (checked 2026-11-27), API data is not used for training unless the organization opts in. For `/v1/audio/transcriptions`, OpenAI lists no abuse-monitoring retention and no application-state retention, and the endpoint is eligible for zero data retention.
- **Locally:** recordings and transcripts stay in memory and are discarded when the process ends. They are printed to the terminal but never logged or written to disk. A WAV is written only when you pass `--save`.

## Run the microphone-to-reconstruction check (Stage 3)

Use non-sensitive test speech. Run the [Stage 1 hardware check](#run-the-hardware-check) to verify the AirPods and identify the exact WASAPI microphone name. Install the current dependencies and set `OPENAI_API_KEY` in your git-ignored `.env`.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m pip install -r requirements.txt
& $StagePython -m scripts.test_audio list
$AirPodsMic = Read-Host 'Paste the AirPods WASAPI input name'
& $StagePython -m scripts.test_reconstruction live --input $AirPodsMic --language en --seconds 5 --repeat 8 --cloud-consent --reconstruction-consent
```

Press Enter to record each clip. The terminal shows the raw transcript, zero to three **unconfirmed** interpretations, any clarification question, and separate transcription and reconstruction timings. Reconstruction latency includes the API request, parsing, and local checks. Blank, silent, and simulated transcriptions skip reconstruction.

- To test from a non-sensitive WAV you already have, use `file .\sample.wav` in place of `live --input $AirPodsMic --seconds 5 --repeat 8`.
- To isolate reconstruction from transcription, run `& $StagePython -m scripts.test_reconstruction text --reconstruction-consent` and type a test transcript at the prompt.
- In `.env`, `SECOND_VOICE_CLOUD_CONSENT=yes` permits the audio upload and `SECOND_VOICE_RECONSTRUCTION_CONSENT=yes` permits sending the transcript and any supplied context. Each CLI flag grants consent for that run. `--model` and `--timeout` override `SECOND_VOICE_RECONSTRUCTION_MODEL` and `SECOND_VOICE_RECONSTRUCTION_TIMEOUT`. The default is `gpt-6-luna` with a 30-second timeout. [OpenAI GPT-6 Luna model reference](https://developers.openai.com/api/docs/models/gpt-6-luna)

Try a fragmented request, an ordinary sentence, a request with two possible meanings, a name, a quantity with a time, a negation, a self-correction with conflicting meanings, and an unintelligible utterance. Check that clear sentences stay unchanged, details and tone carry through, and unresolved conflicts or unintelligible input prompt clarification. Compare the raw transcript with the output so you can distinguish a recognition error from a reconstruction error. Record the timing and pass or fail for each case without saving personal speech.

### Reconstruction data handling

- With separate consent, the app sends the transcript text and any supplied language, confirmed context, vocabulary, speech examples, or recognizer uncertainty to OpenAI's `/v1/responses` endpoint. The terminal diagnostic supplies only transcript text and the recognizer's language setting. The reconstruction request carries no audio, uses `store=false`, and starts without provider-side conversation history. OpenAI's default abuse-monitoring retention can still apply. [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)
- The app keeps reconstruction data in memory and displays it in the diagnostic terminal. Schema validation checks the response structure. A speaker still needs to check the meaning of each suggested sentence. The diagnostic has no playback command.

## Run the keyboard-confirmed prototype (Stage 4)

1. Open an interactive Windows PowerShell terminal in the project root. Install the dependencies and put your `OPENAI_API_KEY` in the git-ignored `.env`. See the [Stage 2 setup](#run-the-transcription-check-stage-2) if you need to create the file.
2. Pair and connect the AirPods. Run the [Stage 1 hardware check](#run-the-hardware-check) and verify the separate earbud and speaker routes by listening. The prototype needs a **Windows WASAPI** AirPods input and output and a distinct Windows WASAPI speaker output. Copy the three exact names from the device list.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m pip install -r requirements.txt
& $StagePython main.py list
$AirPodsMic = Read-Host 'Paste the exact AirPods WASAPI input name'
$AirPodsOut = Read-Host 'Paste the exact AirPods WASAPI output name'
$ComputerOut = Read-Host 'Paste the exact computer speaker WASAPI output name'
& $StagePython main.py communicate --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --language en --cloud-consent --reconstruction-consent --tts-consent
```

3. Tell anyone who will hear the speakers that NV1 uses an AI-generated voice. Press **Enter** and speak a short, non-sensitive phrase during the five-second recording window. Wait for the preview to finish in your AirPods.
4. Confirm the exact preview by typing the displayed command, such as **Y 1**, and pressing **Enter**. Verify the same speech plays once through the speakers, then confirm that the terminal returns to idle. The number changes with each preview.
5. Record another phrase. Use the displayed **N** command, such as **N 2**, to reject the preview. Verify the speakers stay silent while NV1 privately plays the next candidate or shows a clarification. Try entering an older code after a new preview to verify it has no effect.
6. Try **Escape** during a preview or while awaiting confirmation. Verify the attempt clears and the speakers stay silent. Let a separate confirmation window expire and check that its code is unusable. Disconnect the AirPods before a private preview and verify that NV1 reports a device error without playing the candidate on the speakers. Reconnect and restart NV1 to refresh the device list. Use **Q**, then **Enter**, to quit from idle.

The default confirmation window is 30 seconds and starts after private playback completes. Use `--seconds` for a different recording duration or `--confirm-seconds` for more decision time. Escape stops playback in progress. If a transcription or reconstruction request is already in flight, NV1 discards its result when the request returns or times out.

### Voice settings and data handling

- The default is OpenAI's `gpt-realtime-2.1-mini` model with the built-in `marin` voice and speed `1.0`. Set `SECOND_VOICE_TTS_MODEL`, `SECOND_VOICE_TTS_VOICE`, `SECOND_VOICE_TTS_SPEED`, and `SECOND_VOICE_TTS_TIMEOUT` in `.env` or use the corresponding `--tts-*` options. For example, add `--tts-voice cedar --tts-speed 0.9`. [OpenAI model reference](https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini)
- The three flags in the command separately authorize sending microphone audio for transcription, transcript text for reconstruction, and candidate text and voice settings for synthesis. You can also set `SECOND_VOICE_CLOUD_CONSENT`, `SECOND_VOICE_RECONSTRUCTION_CONSENT`, and `SECOND_VOICE_TTS_CONSENT` to `yes` in `.env`. Synthesis opens a fresh Realtime connection for each candidate and sends only the current candidate text and synthesis settings. OpenAI's default abuse-monitoring retention can apply. [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)
- NV1 buffers the complete synthetic audio in memory and checks the generated transcript against the proposed sentence. A changed or incomplete reading ends the attempt. Minor formatting differences such as spoken numbers rendered as words can also cause a retry. Confirmation reuses the audio from the private preview. NV1 discards the clip on delivery, rejection, cancellation, expiry, or error.

## Calibrate and test webcam gestures (Stage 5)

Use the project’s Windows Python 3.11 environment. From the repo root, install the vision dependencies and download Google’s Face Landmarker model once. The diagnostic runs locally without an API key. The communication pipeline still uses the three Stage 4 cloud consents for speech. [MediaPipe Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python)

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m pip install -r requirements-vision.txt
New-Item -ItemType Directory -Force .tools | Out-Null
curl.exe --fail --location --output .tools/face_landmarker.task https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
Get-FileHash .tools/face_landmarker.task -Algorithm SHA256
& $StagePython -m scripts.test_camera --list
$CameraIndex = Read-Host 'Enter the webcam index to test'
& $StagePython -m scripts.test_camera --camera $CameraIndex --gesture-sensitivity 1.0
```

The versioned model used in testing has SHA-256 `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`. The list command probes indices 0–4. Use `--list --limit 10` for a wider range. If the list is empty, connect the camera, enable Windows **Settings → Privacy & security → Camera → Let desktop apps access your camera**, close other camera apps, and list again.

1. Put the camera near eye level in steady light. Sit alone in view, face forward comfortably and hold still for one second. The mirrored diagnostic shows pitch, yaw and roll in degrees. Movement tracking begins when the calibration message changes to a movement phase. Press **C** to recalibrate after moving your seat or camera.
2. Hold center until **ready** appears. For a deliberate nod, dip your chin, lift slightly past your starting angle, then return to center. For a shake, turn left, turn right past center, then face forward. Pause briefly at both extremes and at center. Aim to finish each movement within two seconds. Look for exactly one **NOD** or **SHAKE** indicator. Rest for about two seconds between trials.
3. Try five comfortable nods and five shakes. Then speak normally, look down and back, turn away, cover your face mid-gesture and have a second person enter the frame. Check for any unintended **NOD** or **SHAKE**. If deliberate gestures are missed, try `--gesture-sensitivity 1.2`. For unintended detections, try `0.8`. Use the value you physically verified in both commands. Press **Q** or **Escape** to close the diagnostic and release the camera.
4. Use the Stage 4 instructions above to verify the private and public routes and set `$AirPodsMic`, `$AirPodsOut`, and `$ComputerOut` in the same PowerShell window. Run the following command, hold still for startup calibration, then press **Enter** to record.

```powershell
& $StagePython main.py communicate --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --language en --camera $CameraIndex --gesture-sensitivity 1.0 --confirm-seconds 30 --cloud-consent --reconstruction-consent --tts-consent
```

5. Nod during private playback and check that the speakers stay silent. After the decision prompt appears, hold center for half a second and nod deliberately. Verify the same preview plays exactly once on the speakers. On a new attempt, shake instead. Expect the next private preview or a clarification prompt, with no public playback.
6. On separate previews, let the decision window expire, cover the camera mid-nod, and disconnect the camera. Check that each case leaves the speakers silent. Tracking loss after a face has been acquired disables gestures for that preview. The displayed **Y/N** keyboard codes and **Escape** remain available while the window is open. Restart the command after reconnecting the camera to calibrate again.

NV1 keeps calibration in memory for the session. Webcam images and facial landmarks stay on the PC. The prototype uses the selected webcam for motion and the AirPods for audio.

## Use automatic listening (Stage 6)

In the project root, use the same Python environment as Stages 4–5. Install the CPU runtime and download the versioned Silero model once. Speech detection runs locally. [Silero VAD v6.2.2 model](https://github.com/snakers4/silero-vad/blob/v6.2.2/src/silero_vad/data/silero_vad.onnx)

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m pip install -r requirements-vad.txt
New-Item -ItemType Directory -Force .tools | Out-Null
curl.exe --fail --location --output .tools/silero_vad.onnx https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.2/src/silero_vad/data/silero_vad.onnx
Get-FileHash .tools/silero_vad.onnx -Algorithm SHA256
```

The tested model SHA-256 is `1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3`. Use the Stage 4 hardware checks and the Stage 5 camera setup to set `$AirPodsMic`, `$AirPodsOut`, `$ComputerOut`, and `$CameraIndex` in the same PowerShell window.

```powershell
& $StagePython main.py communicate --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --camera $CameraIndex --language en --cloud-consent --reconstruction-consent --tts-consent
```

**A**, then **Enter** enables automatic listening. Speak after the listening message appears. After the private preview, nod to confirm or shake your head to reject. The displayed keyboard codes also work. **Escape** stops automatic listening and cancels the current attempt, including a pending confirmation. From the microphone-off prompt, **Enter** alone records one manual clip. **Q**, then **Enter** exits from that prompt. If an audio or provider error stops the session, address the displayed error and enable listening again.

The microphone may capture nearby people during an enabled session. Speech detection estimates whether audio contains speech. It cannot identify the intended speaker. A bounded pre-roll stays in memory and can become part of the utterance sent for transcription under the existing cloud consent. Cancelled and incomplete captures are discarded locally. Escape discards results from a cloud request that was already in flight once it returns or times out.

| Setting | Default | How to adjust |
| --- | --- | --- |
| `--silence-seconds` | 2.5 | Try 4 or more if you pause between fragments. |
| `--min-speech-seconds` | 0.16 | Try 0.10 for very short sounds or raise it to filter brief noise. |
| `--pre-roll-seconds` | 0.5 | Increase if word beginnings are clipped. |
| `--mic-gain` | 1.0 | Try 1.5 for a weak signal. Higher gain also raises noise. |
| `--speech-threshold` | 0.35 | Lower for missed speech or raise for false starts. |
| `--max-utterance-seconds` | 25 | Set the limit for each automatic clip, including pre-roll. |
| `--resume-delay-seconds` | 0.8 | Increase if speaker sound still reaches the microphone after playback. |

If Silero is unavailable, add `--vad energy` for a local RMS detector and adjust `--energy-floor` if needed. Give this fallback about half a second of room sound each time listening starts so it can estimate the noise floor. Its threshold responds to volume, and variable background noise can trigger it. Use the manual control if either detector consistently misses the speaker's voice.

### Physical verification

1. Before enabling listening, speak and verify the microphone stays off. Enable listening and wait ten seconds in silence with a fan or other steady background noise. Check that no preview appears.
2. Speak a short phrase quietly, pause for one to two seconds, and finish it. Check that both fragments reach the same private preview. Try a longer pause with a higher `--silence-seconds` value. Check a sustained utterance using a short `--max-utterance-seconds` value.
3. Ask a consenting nearby person to speak. If NV1 previews their words, reject or cancel. Check that the speakers stay silent. Repeat with a clap or other brief noise and note any false start.
4. Confirm a non-sensitive sentence, stay silent through both playbacks and the return to listening, and check that playback starts no new attempt. Repeat several times, including rejection and confirmation expiry.
5. Press **Escape** while idle in an enabled session, mid-utterance, and at the decision prompt on separate attempts. Confirm the microphone stays off after each cancellation and that no cancelled candidate reaches the speakers. Press **Enter** from the microphone-off prompt to verify manual capture.

## Use and manage personalization (Stage 7)

NV1 learns from an optional local JSON profile. Each successful confirmation and speaker delivery adds evidence for how you want a phrase expressed. When the same transcript matches one sentence you've confirmed at least twice, that sentence becomes the first private suggestion in offline mode. Similar phrases can supply context, and several distinct confirmations can help NV1 match preferences such as contractions, politeness, and shorter wording. The current transcript determines meaning, and every suggested sentence still needs confirmation.

To try it in the offline dashboard, select **Stop**, then open **Memory**. Enable **Use my profile** and **Learn from confirmed speech after speaker playback**, then select **Save profile**. Start listening again and confirm the same wording on two turns. Say the phrase again to check its position in the options. Select **Reload** in Memory to review the saved patterns and confirmation counts. You can remove individual mappings and save, or select **Delete profile** to erase the profile.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython main.py profile init
notepad .nv1-personal\profile.json
& $StagePython main.py profile validate
& $StagePython main.py profile show
```

Run `init` once. The profile starts disabled. Edit the UTF-8 JSON while the communication app is closed. You can set `preferred_language` to a two-letter language code or `"auto"`, set `voice` and `voice_speed`, and add strings to `frequent_words`, `names`, `custom_vocabulary`, and `common_expressions`. Under `accessibility` you can set `confirmation_seconds`, `gesture_sensitivity`, `silence_seconds`, and `mic_gain`. Use `null` for preferences that should use the existing defaults. You can edit or remove individual `confirmed_examples` or clear them by setting that list to `[]`.

```powershell
& $StagePython main.py profile enable --learn --share-context
```

Each `enable` command sets the permissions for the enabled profile. Use `--learn` to save the transcript and exact candidate locally after confirmed speaker playback completes. Use `--share-context` to include relevant profile text in future OpenAI reconstruction requests. These permissions are independent. The offline dashboard can use an enabled profile with cloud sharing off. Start the terminal communication app with `--personalize` to use the enabled profile on that run. Explicit communication flags take precedence over profile preferences, followed by existing environment settings and defaults.

Only relevant vocabulary and confirmed text pairs can be shared, subject to the existing reconstruction cloud consent. Each request includes at most three pairs, six hints, and 1,200 UTF-8 bytes of personalization context. The full profile stays on the PC. The app stores up to 250 text pairs, with a 512 KiB profile limit. It skips automatic learning for pairs containing a field over 1,000 characters. The profile uses plaintext JSON in a Git-ignored directory. Learning stores text pairs. Raw audio and camera frames remain ephemeral.

```powershell
& $StagePython main.py profile disable
& $StagePython main.py profile delete --yes
```

`disable` keeps the saved data and revokes learning and sharing. `delete` removes the profile file and any leftover temporary profile writes. Both take effect for subsequent retrieval and learning. Restart the communication app to reload startup preferences. Text already sent for cloud reconstruction is subject to the provider's data controls. [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)

### Demonstration

1. Create and enable the profile with `--learn --share-context`. Set up the Stage 6 AirPods and camera variables, then run the command below. Enable automatic listening with **A**, then **Enter**.

```powershell
& $StagePython main.py communicate --input $AirPodsMic --private $AirPodsOut --public $ComputerOut --camera $CameraIndex --language en --cloud-consent --reconstruction-consent --tts-consent --personalize
```

2. Use a non-sensitive fragmented phrase such as **“cof mi.”** If the AirPods preview is **“Coffee with milk,”** approve it. If it differs from your intent, reject it and try again. After a successful delivery, inspect `profile show` in another terminal to verify the actual recognized text and approved sentence.
3. Try a similar fragmented phrase and listen for the intended interpretation. Then say something explicit and different, such as **“Coffee without milk,”** and verify the preview preserves the new meaning. Reject any wrong preview. Reopen `profile show` and check that rejected previews did not create pairs. The provider may resolve ambiguous speech differently between runs.
4. To reproduce the effect without audio devices or cloud access, run the following mocked reconstruction test. It checks that the same fragment receives a useful retrieved example and that a conflicting example cannot replace an explicit quantity in the current input.

```powershell
& $StagePython -m unittest tests.test_stage7_personalization.ProfileTests.test_retrieved_example_changes_mock_reconstruction_but_current_input_keeps_priority -v
```

## Launch the desktop dashboard (Stage 8)

Run these commands from the project root in PowerShell. Use Python with Tcl/Tk installed. Install the camera and Silero models using the Stage 5 and Stage 6 instructions if you want those options.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m pip install -r requirements-dashboard.txt -r requirements-vision.txt -r requirements-vad.txt
& $StagePython main.py dashboard
```

To see the dashboard and try the confirmation controls without devices, API credentials, or profile writes, run the simulated preview.

```powershell
& $StagePython main.py dashboard --demo
```

1. Open **Devices**, refresh audio, and choose the exact WASAPI microphone, AirPods output and independent speaker output. The AirPods status shows endpoint availability from the last scan. Test the microphone level and both fixed tones before starting. Choose a webcam, then select **Calibrate** and hold your neutral position.
2. Set the language, speaking voice, gesture sensitivity, microphone gain and end-of-speech pause in **Accessibility**. Select **Energy** if you are using the Stage 6 fallback. Set the confirmation window and choose either keyboard shortcut pair. Configure the local key in `.env` and opt in to the three processing permissions in **Devices**.
3. In **Communication**, select **Start listening** once for hands-free turns or **Record once** for manual capture. The meter shows actual peak levels in dBFS. Processing time measures transcription, reconstruction and voice synthesis up to private playback. Confirm only after hearing the private preview. A nod or the confirm control approves that preview. A shake or the reject control advances to the next preview or asks for clarification. **Stop** or **Escape** cancels the turn and stops listening.
4. In **Memory**, edit vocabulary and mappings, and save the permissions you want. You can also save the current accessibility and voice preferences with the profile. Use **Reload** to see mappings learned since you opened the editor. Disable the profile and save to stop using it. **Delete profile** removes it after confirmation.

The microphone can pick up nearby speech while a session is active. The dashboard keeps audio, camera frames and transcript display data in memory. The live cloud operations follow the existing opt-in permissions. The standalone audio, camera and communication commands remain available.

## Bluetooth troubleshooting

- **AirPods show up only as WDM-KS or are absent.** A hands-free driver entry can appear before Windows exposes an active WASAPI endpoint. Check that the AirPods are connected in Bluetooth settings and visible under both **Input** and **Output** in **Settings → System → Sound**. Run `list` again from a fresh process. If the audio endpoints still fail to appear, remove the AirPods in Bluetooth settings, pair again, and check for updated Bluetooth and audio drivers from the PC manufacturer. [Microsoft Bluetooth audio troubleshooting](https://support.microsoft.com/en-us/windows/hardware/audio/fix-sound-or-audio-problems-in-windows)
- **Microphone missing or very quiet.** In **Settings → Privacy & security → Microphone**, enable **Microphone access** and **Let desktop apps access your microphone**. In **System → Sound → Input**, select the AirPods for Windows' microphone test and check the input meter while speaking. [Microsoft microphone troubleshooting](https://support.microsoft.com/en-us/windows/hardware/drivers/fix-microphone-problems)
- **Playback sounds telephone-like, is delayed, or drops.** Bluetooth Classic uses A2DP for stereo playback and HFP for microphone capture with mono playback. Windows 11 normally presents one input and one output for the headset and switches profiles as apps open and close the microphone. Close call apps or browser tabs that may hold the AirPods mic. The diagnostic closes the mic stream and waits 0.8 seconds. Try `--settle-seconds 2` if the transition is slow. [Microsoft Bluetooth Classic audio documentation](https://learn.microsoft.com/en-us/windows-hardware/drivers/bluetooth/bluetooth-classic-audio)
- **Checking for simultaneous stereo and capture.** On compatible Windows 11 24H2 or later PCs, Bluetooth LE Audio, compatible drivers, and a compatible headset may allow stereo while the microphone is active. Check Windows for **Use LE Audio when available** and **Format when microphone is active**. Stage 1 uses sequential capture and playback. [Microsoft LE Audio compatibility](https://support.microsoft.com/en-us/windows/hardware/bluetooth/configuring-bluetooth-le-audio-quality-settings-on-windows-11)
- **Use the computer microphone if headset capture is unavailable.** Keep the AirPods output selected, and pass the exact built-in mic name as `--input`. The prototype PC listed `Microphone Array (Realtek(R) Audio)`. This verifies the fallback path with the headset still used for private playback.

## Automated verification

```powershell
& .\.venv311\Scripts\python.exe -m unittest discover -s tests -v
```

See [PROGRESS.md](PROGRESS.md) for verification status and [ARCHITECTURE.md](ARCHITECTURE.md) for module boundaries.
