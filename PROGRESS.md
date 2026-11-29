# NV1 progress

## Stage 1

Implemented device listing, explicit WASAPI microphone and output selection, stream format negotiation, short mono recordings, private playback, opt-in WAV export/import, and an independent non-speech speaker tone. Diagnostics support repeated record/play cycles, detect missing endpoints and incomplete streams, and provide an explicitly selectable computer microphone fallback. Capture closes before playback.

## Verification on 2026-11-27

- Windows 11 25H2 x64, build 26200.9711. The workspace-local Python 3.11.18 environment is `.venv311`. The preinstalled Python 3.14.3 was also exercised via `.venv`.
- All 17 tests passed on Python 3.11.18 and 3.14.3 with `python -m unittest discover -s tests -v`. The suite covers selection, format negotiation, PCM16 WAV I/O, repeated stream ordering, timeout and disconnect signals, configuration, and private/public route isolation. `pip check` passed in both environments.
- Native WASAPI format probes accepted 48 kHz mono on `Microphone Array (Realtek(R) Audio)` and 48 kHz stereo on `Speakers (Realtek(R) Audio)`. The checks queried formats without capturing or playing audio.
- The initial AirPods listing showed only WDM-KS driver rows. A CLI smoke check with a missing private device returned exit code 1.
- The user confirmed the AirPods worked in the Windows Sound test. With the AirPods connected, the project listed `Headset (AirPods Pro)` and `Headphones (AirPods Pro)` through WASAPI. Native format probes accepted 16 kHz mono capture and 48 kHz stereo playback.
- Audible capture and playback through the project, PC speaker playback, repeated Bluetooth transitions, and physical disconnection still require the user-run hardware check in [README.md](README.md).

## Stage 1 hardware gate status

As of 2026-11-27, the Stage 1 physical check (audible capture and private playback, the speaker tone, repeated Bluetooth transitions, disconnection) is **not yet documented as passed**. Stage 2 was developed in parallel against mocks and the built-in PC microphone, so its AirPods verification depends on this check. Run the README Stage 1 steps first and record the result here.

## Stage 2: speech recognition

Branch `feature/stage-2-transcription`, developed on a second Windows 11 PC (build 26300, Python 3.11.9 in `.venv311`).

### Implemented

- **Manual recording:** press Enter to start, press Enter to stop, with an automatic stop at the 30 s limit. `AudioSession.record_until(stop, max_seconds)` captures until a `threading.Event` is set and reuses the Stage 1 stream lock, format negotiation, overflow and timeout detection, and the close-before-settle ordering.
- **In-memory WAV:** `encode_wav(clip)` encodes PCM16 bytes for upload, so no temporary file is written.
- **Transcription:** an OpenAI Transcriptions API adapter behind a `Transcriber` protocol. Every request has a timeout with no automatic retry, and latency is measured around the request.
- **Settings and API key:** the model, language, timeout and prompt are configurable. The API key is read from `.env` or the environment and is excluded from `repr` and from error messages.
- **Consent:** a configured key is refused unless cloud consent is given (`SECOND_VOICE_CLOUD_CONSENT=yes` or `--cloud-consent`).
- **Empty audio:** a clip shorter than 0.3 s or with a peak below 0.001 is returned as `empty_audio` and is not uploaded. A blank API response becomes `no_speech`.
- **Disfluencies:** a default verbatim prompt asks the model to keep fillers, repetitions, false starts and cut-off words. The output is not post-processed beyond stripping outer whitespace.
- **Mock service:** `MockTranscriber` is used automatically when no key is set. Every result is marked `simulated` with empty text. It never invents a transcript, and the CLI prints setup instructions.
- **Diagnostic:** `python -m scripts.test_transcription live|file` prints the returned transcript, status, model, language, audio length and latency.

### Files

- **Created:**
  - `ai/__init__.py`
  - `ai/transcription.py`
  - `scripts/test_transcription.py`
  - `tests/test_stage2_transcription.py`
- **Modified (all additions; no existing signature changed):**
  - `audio/session.py`: `record_until`, `_capture_until`
  - `audio/wav.py`: `encode_wav`
  - `config.py`: `TranscriptionSettings`, defaults
  - `requirements.txt`, `.env.example`, `README.md`, `ARCHITECTURE.md`, `PROGRESS.md`

### New dependency

`openai==3.51.0`, released 2026-11-13. It is the newest release at least two weeks old, requires Python 3.10 or later, and brings in `httpx2`, `pydantic` and `anyio`. `pip check` passes.

### Model choice, verified 2026-11-27

The sources were OpenAI's [speech-to-text guide](https://developers.openai.com/api/docs/guides/speech-to-text) and [API reference](https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create).

- The default is **`gpt-transcribe`**, which OpenAI recommends. It takes `languages=[code]` instead of `language`; the adapter sends the right field for each model.
- `whisper-1`, `gpt-4o-transcribe`, `gpt-4o-mini-transcribe` and `gpt-4o-transcribe-diarize` are deprecated and shut down on **2027-02-26**. They still work through `SECOND_VOICE_TRANSCRIPTION_MODEL`.
- The upload limit is 25 MB. The diagnostic records at most 30 s of mono audio, which is about 2.9 MB at 48 kHz.

### Public interfaces

```python
# audio/session.py
AudioSession.record_until(self, stop: threading.Event, max_seconds: float = 30) -> AudioClip
# audio/wav.py
encode_wav(clip: AudioClip) -> bytes
# config.py
TranscriptionSettings(api_key=None, model="gpt-transcribe", language=None, prompt=DEFAULT_TRANSCRIPTION_PROMPT,
                      timeout_seconds=30.0, cloud_consent=False)
TranscriptionSettings.load(*, model=None, language=None, timeout_seconds=None, cloud_consent=None,
                           env_file=ENV_FILE) -> TranscriptionSettings
# ai/transcription.py
class Transcript: text, status, provider, model, language, audio_seconds, latency_seconds, simulated, detail; has_text
    # status: "transcribed" | "no_speech" | "empty_audio" | "simulated"
class Transcriber(Protocol): provider: str; def transcribe(self, clip: AudioClip) -> Transcript
OpenAITranscriber(settings: TranscriptionSettings, client=None)   # raises TranscriptionConfigError without key/consent
MockTranscriber(text: str = "", language: str | None = None)
create_transcriber(settings: TranscriptionSettings) -> Transcriber   # mock when no key
empty_audio_reason(clip: AudioClip) -> str | None
TranscriptionError > TranscriptionConfigError | TranscriptionTimeoutError | TranscriptionServiceError
```

Environment variables:

- `OPENAI_API_KEY`
- `SECOND_VOICE_CLOUD_CONSENT`
- `SECOND_VOICE_TRANSCRIPTION_MODEL`
- `SECOND_VOICE_LANGUAGE`
- `SECOND_VOICE_TRANSCRIPTION_TIMEOUT`
- `SECOND_VOICE_TRANSCRIPTION_PROMPT`

### Integration

```python
from threading import Event
from ai.transcription import create_transcriber
from audio.session import AudioSession
from config import AudioSettings, TranscriptionSettings

transcriber = create_transcriber(TranscriptionSettings.load())   # fail early on missing consent
session = AudioSession(AudioSettings.load())
clip = session.record(4.0)            # or session.record_until(stop_event) on the MAIN thread
transcript = transcriber.transcribe(clip)
if transcript.status == "transcribed" and not transcript.simulated:
    ...  # hand transcript.text to Stage 3
```

- Open capture streams only on the main thread; see ARCHITECTURE.md.
- Catch `TranscriptionError` and `AudioError` in the workflow. Treat `empty_audio`, `no_speech` and `simulated` as "nothing to reconstruct" and resume listening.

### Automated tests

`& .\.venv311\Scripts\python.exe -m unittest discover -s tests -v` ran **39 tests, all passing**: 17 from Stage 1, unchanged, and 22 new.

The new tests cover:
- in-memory PCM16 encoding
- manual stop, automatic stop at the limit, stop before any audio, input overflow, and a device that never calls back
- settings precedence, normalization and validation, and the API key's absence from `repr`
- key and consent enforcement
- verbatim disfluent text with no correction, WAV upload and latency
- the language field for each model and the diarize model's lack of prompt support
- empty audio not being uploaded, and a blank response becoming `no_speech`
- seven provider error types mapped to messages without the key
- the mock never fabricating text
- the CLI: the mock banner, a manual cycle on the main thread, refusal before recording without consent, a timeout exit code, and a non-interactive terminal

Recording, provider and terminal boundaries are mocked. No test calls the OpenAI API.

### Hardware and API verification on this PC (2026-11-27)

- The AirPods were **not connected** to this PC. Only `Speakers (Realtek(R) Audio)` and `Microphone Array (Realtek(R) Audio)` were listed.
- **Built-in microphone, real streams, mock transcriber** (with Enter presses sent by a script):
  - A fixed 2 s recording, a manual stop after about 2.4 s, and the 1 s automatic stop all captured the expected duration at 48 kHz. All three closed cleanly and exited with code 0.
  - Stopping instantly produced a 0.01 s clip, reported as `empty_audio` (too short).
  - The mic delivered pure digital silence (peak 0.000), which was correctly reported as `empty_audio` (silent). Check Windows **Privacy & security → Microphone → Let desktop apps access your microphone**, and the mic mute.
- **Found and fixed:** WASAPI capture started from a worker thread failed with `PaErrorCode -9999` on this PC. That affected both `record` and `record_until`, while the main thread worked. Recording now stays on the main thread, and a regression test asserts it.
- **Not yet verified:** a real OpenAI call (no key on this PC) and AirPods capture. No transcription quality results exist yet.

### Physical verification protocol (user)

Set the key and consent in `.env`, then run the following.

```powershell
$StagePython = '.\.venv311\Scripts\python.exe'
& $StagePython -m scripts.test_audio list
$AirPodsMic = Read-Host 'Paste the AirPods WASAPI input name'
& $StagePython -m scripts.test_transcription live --input $AirPodsMic --language en --repeat 5
```

Speak one scenario per cycle and record what was said, what was printed, the status and the latency. **These are simulated speech difficulties by an unimpaired speaker.** They test the pipeline's behavior and are not evidence of accuracy for people with dysarthria, aphasia or post-stroke speech. Genuine impaired-speech testing requires consenting participants and has not been done.

| # | Scenario (simulated) | Suggested utterance | Expected behavior | Result |
| --- | --- | --- | --- | --- |
| 1 | Ordinary speech | "Can I have a glass of water, please?" | `transcribed`, close to verbatim | pending |
| 2 | Fragmented speech | "I want... the... go... shop" | Fragments kept, not completed into a full sentence | pending |
| 3 | Repeated syllables | "I w- w- want the c- c- cup" | Repetitions or cut-offs kept where the model supports them | pending |
| 4 | Long pauses | "Water" (pause 3 s) "please" (pause 3 s) "cold" | All words kept, no truncation at the pause | pending |
| 5 | Empty recording | Press Enter twice quickly, then record about 3 s in silence | `empty_audio` (not uploaded) or `no_speech`; no invented text | pending |

Also check the following:
- Set `OPENAI_API_KEY=invalid` to see the 401 message.
- Disconnect the network to see the connection or timeout message, and use `--timeout 1` to see a timeout.
- Remove the consent setting to confirm the key is refused before recording.

### Known limitations

- **Peak-only silence check:** background noise without speech passes it and is uploaded. The model may then return no text or, rarely, hallucinated text. The prompt can also leak into the output on near-silent audio. Watch for this in scenario 5.
- **Disfluencies:** preserving them depends on the model and isn't guaranteed. `gpt-transcribe` may still smooth repetitions; compare with `--model gpt-4o-transcribe` while it is available.
- **No streaming and no voice-activity detection:** a whole utterance is uploaded after the stop, so latency includes the upload. `chunking_strategy` and `include=["logprobs"]` (supported only on gpt-4o models) are unused.
- **Stop key:** after the automatic stop at 30 s, the user must still press Enter to continue, because console input cannot be cancelled.
- **Bluetooth headset profile:** AirPods capture uses the headset profile, which may have lower fidelity than the built-in mic.

### For Stage 3 (intent reconstruction)

- **Input:** `Transcript.text` is raw ASR output and may contain fillers, repetitions and fragments by design. Keep it alongside, never overwritten by, the proposed sentence.
- **Statuses:** reconstruct only when `status == "transcribed"` and `simulated is False`. Use `latency_seconds` and `audio_seconds` for the latency budget.
- **Uploads:** recordings are uploaded only after consent. Sending transcripts to an LLM is a separate cloud operation, and its consent and data handling must be documented likewise.
- **Logging:** do not log transcripts or proposed sentences, only technical metadata such as status, model and timings.

## Stage 3 — intelligent speech reconstruction

- `ai/reconstruction.py` adds a consent-gated OpenAI Responses adapter with Pydantic validation. It keeps the source transcript intact and returns up to three unconfirmed interpretations with local UUIDs or a clarification question. It accepts optional confirmed conversation, vocabulary, confirmed patterns, and ASR uncertainty supplied by the caller. Stage 2 currently supplies text and language.
- The adapter handles malformed, refused, and incomplete responses, and requests clarification if a suggestion changes explicit numeric literals or adds or removes a recognized English negation marker. The model handles meaning and context. Its interpretation quality still needs live evaluation.
- `scripts/test_reconstruction.py` provides microphone, WAV, and typed transcript modes. Microphone capture runs on the main thread using the existing Stage 1 session. The CLI reports transcription time and reconstruction time separately. See the [Stage 3 testing steps](README.md#run-the-microphone-to-reconstruction-check-stage-3).
- On 2026-11-27, all 52 tests passed on Windows with Python 3.11.18. The 13 Stage 3 tests cover fragmented, ordinary, ambiguous and conflicting input, names, numbers, times, negation, unintelligible input, request isolation, consent, error handling, and CLI timing. The tests use the real OpenAI SDK with simulated responses or mock the hardware and provider boundaries.
- A local benchmark of 25 warm reconstructions using the SDK's mocked HTTP transport measured a 1.97 ms median (1.52–3.10 ms). Live API latency and reconstruction quality remain unmeasured. The endpoint listing found a WASAPI USB microphone, with AirPods visible only as listed-only entries. Live microphone-to-OpenAI verification remains pending because the session had no API key or selectable AirPods microphone.

## Stage 4 — voice synthesis and keyboard-confirmed playback

- Added `python main.py communicate` with explicit microphone, AirPods, and speaker selections. The workflow keeps capture on the main thread and handles recording, transcription, reconstruction, synthesis, private preview, confirmation, public delivery, clarification, and errors. Existing audio diagnostics and Stage 2 and Stage 3 adapters remain available.
- Added consent-gated OpenAI Realtime synthesis. The default model is `gpt-realtime-2.1-mini` with the `marin` voice. Each candidate uses one text-only request. Before preview, NV1 verifies response completion and compares the provider's generated transcript with the candidate. Conservative transcript matching can require a retry when the provider formats the same speech differently. [OpenAI Realtime model reference](https://developers.openai.com/api/docs/models/gpt-realtime-2.1-mini)
- The gate opens only after private playback completes. Each decision is bound to the active attempt and candidate and expires after a configurable window. Confirmed delivery uses the same read-only audio clip. Rejection, cancellation, expiry, and route failure remove the preview. A live transcription or reconstruction call already in flight can finish or time out before a cancelled attempt returns to idle.
- On 2026-11-27, all 73 tests passed with Python 3.11.18 on Windows, including 21 new Stage 4 tests. Coverage includes the full workflow with mocked providers and hardware, out-of-order and repeated confirmations, rejected candidates, expiry, cancellation, private and public playback failures, and unavailable or changed endpoints. `pip check` passed.
- Live endpoint discovery found separate WASAPI AirPods headphones and USB speakers. Both accepted 48 kHz stereo in native format probes without playing audio. The AirPods microphone appeared only as WDM-KS, and the application had no OpenAI API key. Live synthesis, audible routing, and the end-to-end AirPods microphone loop remain unverified. See the [Stage 4 hardware test](README.md#run-the-keyboard-confirmed-prototype-stage-4).

## Stage 5 — hands-free gesture recognition

- Implemented explicit webcam selection, local MediaPipe landmarks, pitch/yaw/roll estimation, neutral calibration, adjustable gesture sensitivity, temporal nod/shake recognition, debouncing and cooldown. The standalone diagnostic shows head angles, movement phase and gesture indicators.
- Added webcam decisions to the Stage 4 terminal. Only a fresh gesture after private playback can use the current attempt and candidate token. Missing or ambiguous faces, stalled frames, camera disconnection and expired or stale events fail closed. Keyboard controls remain available.
- Verified local CPU inference with the versioned model on a blank image and Google's public MediaPipe portrait. The blank produced no pose. The portrait produced approximately 3.9° pitch, 1.9° yaw and 0.8° roll. No webcam footage was uploaded or saved.
- On 2026-11-27, all 87 automated tests passed on Windows with Python 3.11.18, including 14 Stage 5 tests. Synthetic traces covered nods, shakes, conversation-sized movements, off-axis motion, face loss, cooldown and timeout. The workflow test rejected the first private preview by shake and delivered only the second preview after a nod. Frozen frames, disconnection, stale tokens and keyboard fallback were also exercised. `pip check` passed with the vision dependencies installed.
- The Windows DirectShow probe found no available camera at indices 0–4. Physical gesture accuracy, false confirmations during conversation, and the live AirPods/webcam loop remain unverified. The [calibration and physical test procedure](README.md#calibrate-and-test-webcam-gestures-stage-5) includes rejection, expiry and camera loss.

## Stage 6 — automatic speech detection

- Added explicit automatic-session activation and a stop control. Local Silero ONNX detection and an adaptive RMS fallback support configurable onset, ending silence, pre-roll, microphone gain and maximum utterance duration. Manual capture remains available from the microphone-off prompt.
- Automatic listening opens the selected WASAPI microphone for one utterance at a time. It closes before transcription and stays closed through playback and confirmation. After a completed turn it resets detector state and waits through a configurable guard interval before listening again. Escape discards the attempt and stops the session. Errors stop the session so the operator can address the cause.
- On 2026-11-28, all 97 tests passed on Windows with Python 3.11.18, including 10 Stage 6 tests. Coverage includes silence, brief noise, weak input with gain, long pauses, pre-roll, duration limits, stream cancellation and overflow, and multiple gesture-controlled turns without opening the microphone during playback. `pip check` passed.
- The versioned Silero model scored 100 silent frames at each of 16 kHz and 48 kHz without triggering. The local offline check produced an utterance for the upstream speech fixture, the fixture attenuated by 20 dB, and overlapping speech at 48 kHz. Stationary noise produced no utterance. Speech detected in the overlap still requires the same candidate-scoped confirmation.
- Windows exposed an AirPods WASAPI output and a USB microphone. The AirPods microphone appeared only in WDM-KS, so the physical AirPods-to-gesture loop, detection quality with impaired speech, and acoustic feedback suppression remain unverified. Follow the [Stage 6 physical checks](README.md#use-automatic-listening-stage-6).

## Stage 7 — retrieval-based personalization

- Added a versioned local JSON profile for language, frequent words, names, custom vocabulary, common expressions, confirmed transcript-to-sentence pairs, voice and accessibility settings. The ignored profile directory contains application-managed atomic writes and supports inspection, validation, disablement and deletion.
- Communication requires an enabled profile and `--personalize`. Learning and context sharing have separate permissions. Learning saves text only after the exact confirmed candidate completes public playback. Rejection, expiry, cancellation and playback failures do not create entries.
- Retrieval ranks matching fragments and vocabulary ahead of cloud reconstruction. It filters incompatible literal details and adds at most three pairs, six hints and 1,200 UTF-8 bytes. The current input retains priority. This feature uses saved text as context without changing model weights.
- On 2026-11-28, all 105 tests passed on Windows, including eight Stage 7 tests. The mocked demonstration checked that an authorized example changes the reconstruction context, differing quantities and English negation remain protected, and rejected or incomplete turns leave the profile untouched. The profile lifecycle and interrupted atomic replacement were also exercised. `pip check` passed.
- Git ignored the profile and its temporary files. Live OpenAI reconstruction quality and the hands-free hardware demonstration remain unverified. The [Stage 7 procedure](README.md#use-and-manage-personalization-stage-7) includes a repeatable offline check.

## Stage 8 — desktop dashboard

- Added a CustomTkinter dashboard for communication, device setup, accessibility and memory. The live view shows WASAPI endpoint availability, measured microphone peaks, workflow state, raw transcript, interpretations, confirmation status and measured processing time.
- The dashboard communicates with a spawned process so WASAPI capture runs on that process's main thread. Desktop decisions use the existing candidate-scoped confirmation gate. Device tests and calibration run in the worker. The demo is labeled as simulated and uses no live inputs, speakers or cloud services.
- All 112 tests passed on Windows against Python 3.11.18, including seven dashboard tests. `pip check` passed. The Windows demo check exercised all four pages, rejection, stale confirmation and confirmation of the replacement. The live window received four WASAPI endpoints from its worker.
- Windows exposed AirPods output with no selectable AirPods input during the desktop check. Physical microphone-to-speaker verification with AirPods and gestures remains pending. See the [dashboard launch and setup instructions](README.md#launch-the-desktop-dashboard-stage-8).

## Stage 9 — pre-release engineering audit

**Release status.** Offline verification passed. Hold a live release until the AirPods and camera checks pass and a credentialed run measures the six-second processing target.

### Fixed defects

- Manual capture could open the microphone after cancellation or accept a partial clip after an unexpected stream stop. It now checks cancellation before opening and starting the stream and rejects early termination without an explicit stop.
- Rearming a camera cleared the frame buffer but used the camera's original startup time for the first-frame deadline. A fresh decision window could therefore disable gestures before its first frame arrived. Each rearm now starts a fresh deadline. Disconnect and stale-frame checks still fail closed.
- Reconstruction compared numeric sets and a single negation flag. It now retains the order and multiplicity of explicit numeric literals and checks the number of English negation markers. These checks are conservative safeguards for literal details.
- Transcription could surface a server-controlled error body, and the HTTP adapters inherited `OPENAI_BASE_URL` even when the user authorized OpenAI specifically. Errors now suppress reflected provider content, and default HTTP clients target the OpenAI host.
- The Python 3.12+ NumPy pin conflicted with the vision extra's OpenCV pin. The vision extra now selects a compatible OpenCV wheel on Python 3.12+. The Windows Python 3.14 dependency graph resolved successfully. The running suite used Python 3.11.18. [OpenCV 4.13 release notes](https://github.com/opencv/opencv-python/releases/tag/92)
- The dashboard records the first transcription, reconstruction and synthesis durations on a high-resolution clock. It avoids repeated idle meter messages and clears the live level display when capture ends. The audit verified that accepted playback reuses the private clip and that failed or empty capture skips downstream requests.

### Verification

- On 2026-11-28, **123 automated tests passed**, including 11 new audit regressions. `pip check` found no broken requirements. The suite covers normal and fragmented speech, ambiguity, quantities and negation, long pauses, empty clips, rejection, duplicate or invalid confirmations, stale gestures, camera and audio failures, route isolation, network/API failures, feedback guards, cancellation, and invalid transitions.
- The Windows host enumerated AirPods output at 44.1 kHz stereo, USB speaker output at 48 kHz stereo and USB microphone input at 32 kHz mono. Format probes passed with no recording or playback. AirPods capture appeared only as WDM-KS. DirectShow found no webcam at indices 0–4.
- A Windows dashboard smoke test rendered the per-stage timing breakdown and confirmed that its simulated private-playback state kept the public confirmation button disabled.
- Ignore checks passed for local environment files, WAVs, the recording directory and profiles. Reachable Git refs showed only `.env.example` among the scanned private artifact paths. The credential-shape scan returned zero file matches. Raw audio remains in memory unless a diagnostic is explicitly asked to save a WAV. Camera frames stay local and transient.

### Measured latency

Windows Python 3.11.18. The pipeline benchmark used real WAV encoding, SDK request handling, synthesis event parsing and audio resampling with mocked network transports and WASAPI callbacks. It used a four-second capture fixture and one-second PCM playback fixture, with no wall-clock playback, Bluetooth delay, or service time. Results are local overhead measured over 40 runs after five warm-ups.

| Stage | Median | P95 |
| --- | ---: | ---: |
| Capture callbacks and clip assembly | 1.26 ms | 1.68 ms |
| Transcription adapter | 1.46 ms | 1.88 ms |
| Reconstruction adapter | 2.23 ms | 2.93 ms |
| Synthesis adapter | 0.55 ms | 0.86 ms |
| Private playback resampling and callbacks | 0.72 ms | 1.11 ms |
| Confirmed public playback resampling and callbacks | 0.66 ms | 0.93 ms |
| Total local processing to preview readiness | **4.33 ms** | **5.09 ms** |

Real local inference over 100 frames measured **0.35 ms median / 0.50 ms P95** for Silero on 32 ms frames from a 48 kHz speech fixture. MediaPipe pose inference on a 640 px public portrait measured **10.77 ms median / 11.74 ms P95**. Run `python -m tests.benchmark_pipeline --runs 40` to repeat the offline pipeline benchmark. The live dashboard can show the three provider stage timings. The six-second end-to-end AI target remains unverified.

### External data flows and release blockers

- Transcription sends one consented, in-memory WAV and settings to OpenAI's `/v1/audio/transcriptions`. Reconstruction sends transcript text and any separately authorized bounded profile hints to `/v1/responses` with `store=false`. Synthesis sends only the candidate text and voice settings to OpenAI's Realtime endpoint. OpenAI applies account and endpoint retention rules. [OpenAI API data controls](https://developers.openai.com/api/docs/guides/your-data)
- On the target PC, verify the exact AirPods WASAPI input and private output, independent speakers, and audible routing through repeated Bluetooth profile changes and AirPods disconnection. Confirm the microphone closes while previews and speaker playback run. Test for acoustic feedback after listening resumes.
- With a working webcam, verify calibration and deliberate gestures over repeated previews and after camera unplug, replug, face loss or passersby. A driver blocked in a native read can delay physical handle release. Restart the app after camera replacement before recalibrating.
- With an authorized API key, run representative speech through the live workflow and record per-stage and total AI latency before release. Validate fragmented and weak speech, false gesture confirmations and wrong-meaning previews with consenting users. The current host had no API credentials and exposed no selectable AirPods input or webcam for these checks.

## Stage 10 — release and hackathon preparation

**Status on 2026-11-28.** The Windows setup, dashboard startup, and offline demo passed verification. The full live AirPods and gesture demonstration still requires a rehearsal on the target hardware with authorized API access.

- Added Windows setup and launch scripts for Python 3.11 x64. In a fresh isolated Windows copy, demo-only setup installed the desktop dependencies without creating a model directory or `.env`. Full setup downloaded both models and verified their hashes. Repeating setup preserved a modified test `.env`. Both `launch.ps1 -Check` modes passed, including `pip check`.
- Exercised both launch commands with an automated Windows desktop probe. Demo startup ran through a rejected preview and a confirmed replacement before closing. Live startup populated its device list and closed without enabling capture or contacting OpenAI.
- The labeled, silent offline demo shows a simulated fragment, two private previews, candidate-scoped decisions, simulated speaker delivery, and a temporary confirmed mapping. It requires a new decision when the mapping is suggested again. Demo mode opens no hardware, calls no provider, and saves no profile.
- **125 automated tests passed** on Windows with Python 3.11.18 in 12.3 seconds. The two new native Tk tests cover the simulated private decision window, replacement preview, stale confirmation, memory reuse, and cancellation. The existing suite covers the live gate with mocked service and hardware boundaries. Git ignore checks passed for credentials, models, profiles, and recordings.
- A repeat of the 40-run offline pipeline benchmark measured **4.43 ms median and 5.05 ms P95** local processing overhead. The benchmark mocks API transport and audio callbacks. It excludes provider wait, Bluetooth delay, and audible playback. The six-second live AI processing target remains unmeasured.
- This PC exposed selectable WASAPI AirPods output and independent USB speaker and microphone endpoints. AirPods capture appeared only as WDM-KS. DirectShow found no webcam at indices 0–4 and there was no configured OpenAI credential. Endpoint enumeration does not establish actual routing. Before a live demo, verify microphone capture and closure, private and public routes, nod and shake behavior, camera and headset loss, recovery and feedback, and time the credentialed workflow. Clinical effectiveness remains unevaluated.
- See the [Windows quick start](README.md#windows-quick-start), [two-minute live demo](README.md#two-minute-live-demo), and [offline backup](README.md#offline-demonstration).

## Offline hands-free test mode

**Status on 2026-11-28.** Implemented and passing with mocks. Not yet physically verified with AirPods, because the AirPods were not paired with this PC. AirPods head-motion gestures are blocked; see below.

### AirPods Pro 3 head motion on Windows (hardware question)

- **Finding:** Windows exposes no user-mode API for the AirPods AAP channel that carries head motion. Standard Bluetooth audio working is evidence for the audio routes only.
- **Bridges found (2026-11-28):** `FIocker/aap-head-tracker` needs the third-party MagicAAP kernel driver and lists AirPods Max 2 as tested. `raab-ing/librepods-windows` describes its head-tracking decode as experimental. None lists AirPods Pro 3 as tested.
- **This PC:** Windows listed no paired AirPods or Apple Bluetooth device, and no AirPods driver or bridge was installed. No driver was installed and no Windows security setting was changed.
- **Exact blocker:** the AirPods are not paired, and receiving motion requires a third-party kernel driver whose installation needs the user's approval. Motion during capture/playback profile switches is therefore unverified.
- **Ready when unblocked:** the app accepts any bridge that sends OpenTrack UDP to `127.0.0.1:4242`. Until motion streams, the mode is labeled as button-decided.

### Implemented

- Local Whisper `small.en` transcription (int8, CPU). Local Qwen2.5 1.5B Instruct Q4_K_M reconstruction through llama.cpp. Windows SAPI preview voice. All models are pinned by revision and SHA-256 in `scripts/setup.ps1 -Offline`.
- The `requirements-offline.txt` pins were each released at least 14 days before 2026-11-28: `faster-whisper==1.2.1`, `ctranslate2==4.9.0`, `av==18.0.0`, `tokenizers==0.23.3`, `huggingface-hub==2.4.0`, `llama-cpp-python==0.3.36` (CPU wheel), `comtypes==1.5.0`. `pip check` passed.
- Licences: Whisper small.en MIT, Qwen2.5 1.5B Instruct Apache-2.0. The 3B variant was not used because its licence is restrictive.
- `launch.ps1 -Offline` sets `HF_HUB_OFFLINE=1` and starts `dashboard --offline`, which listens automatically. `launch.ps1 -Check -Offline` verifies the imports and model files.

### Passed with mocks (automated)

`.venv311\Scripts\python.exe -m unittest discover -s tests` ran **153 tests, all passing**: the 125 existing tests unchanged, plus 28 in `tests/test_offline_mode.py`. The session tests run the real `_session` loop, workflow and decision path with fake audio and models:
- reject → next option privately
- confirm → that exact sentence once on the speakers, then listen again
- a stale confirmation for a rejected option → nothing
- reject all → private rephrase prompt, then listen again
- timeout → silence, then listen again
- AirPods disconnect during the preview → silence, error and stop
- mic closed during every playback
- a silent motion bridge → button label
- no cloud client even with a key set
- automatic start without a click

Real localhost UDP packets drove nod → confirm and shake → reject, ignored motion before arming, and disabled gestures after a gap.

### Verified on this PC (real models, no AirPods)

- With the network blocked at the socket layer and no API key, Windows speech of test phrases was transcribed and reconstructed locally:
  - "call Mary at 5" → "I need to call Mary at 5." plus two variants
  - "I don't want the tea" kept its negation
  - "blah mm gah" → a request to say it another way
- Measured after warm-up on an AMD Ryzen 3 7320U (4 cores, 13.8 GB): transcription 3.4–4.9 s for short phrases, reconstruction 1.6–2.8 s, SAPI synthesis under 1 s.
- WASAPI listed only `Speakers (Realtek(R) Audio)` and `Microphone Array (Realtek(R) Audio)`. A 2 s recording from that mic returned pure digital silence (peak 0.0). Check **Settings → Privacy & security → Microphone → Let desktop apps access your microphone**.

### Not yet verified (needs the user at the hardware)

- the AirPods capture → preview → speaker loop
- latency from the end of speech to the first preview with real speech
- false nods during conversation
- motion through Bluetooth profile switches
- behavior with impaired speech, which needs consenting participants

### Offline playback follow-up

- The user reported inaudible playback after real offline recognition and reconstruction. Windows listed distinct WASAPI endpoints for the AirPods headphones and Realtek speakers. The Realtek endpoint was unmuted at 8% (−38 dB) and was raised to 25% for the test.
- The playback path now adds 350 ms before private speech and 250 ms after output samples to give the endpoint time to start and finish. The same speech frames go to the two explicitly selected endpoints. The dashboard clears delivery status when the next turn begins.
- A native endpoint loopback check received the start, middle, and end of a fixed local voice clip on the AirPods and of a fixed test tone on the Realtek speakers. Audible speech on both routes still needs confirmation in the restarted dashboard.

### Ranked options and listening startup

- The dashboard shows raw speech-to-text followed by Best option, Second best, and Third best. The active private preview is marked and the original ranks stay visible through rejection. Unavailable options appear as a dash.
- Offline capture starts before the transcription and reconstruction models load. The model adapters load once when first used. AirPods motion calibration runs alongside listening and a silent bridge leaves the buttons available.
- On this PC, the previous cold model preparation took 6.02 s and the silent bridge check took another 5.10 s. The updated worker reached the capture call in 0.38 s with a silent bridge and a local Silero setup. The capture call was replaced with a timing probe.
- Set the Realtek speaker endpoint from 25% to 100% at the user's request. Windows reported the endpoint unmuted.

### Desktop interface refresh

- The dashboard uses a charcoal and mint palette, a compact session strip, and a microphone peak meter marked in dBFS. Raw speech-to-text and ranked options share the main column. The confirmation panel shows the speaker state beside its actions, with processing timings in a separate card.
- The active preview is identified by text and color. Existing confirmation, keyboard shortcuts, device controls, and offline session behavior use the same workflow.
- All 155 automated tests passed. Demo checks verified all four pages and that the transcript, three options, meter, and decision controls fit at 1150 × 820 and 970 × 670.

### Learning from confirmed speech in offline mode

- An enabled profile supplies local context in offline sessions. The learning switch records the transcript and exact confirmed wording only after speaker playback completes. Repeated confirmations increase the saved count. Older profiles load with one confirmation per existing example.
- A repeated exact transcript with one consistently confirmed interpretation can rank that wording first. Related examples help guide reconstruction. Across distinct confirmed phrases, local style cues can capture preferences for concise wording, contractions, and politeness.
- Memory shows pattern and confirmation totals and preserves the counts of unchanged mappings when saving edits. Cloud context sharing stays under its own permission.
- All 158 automated tests passed. The installed local Qwen model ranked the remembered phrase first among three choices in a synthetic test with network access blocked and a temporary profile. Real speech personalization still needs a live user check.

### Direct option selection

- Each available ranked option has a Preview button and a matching number key. Choosing the current option replays its existing clip. Reject skips the current option for the rest of the turn and previews the highest-ranked option still available.
- Selecting or replaying an option invalidates the old approval. A fresh confirmation is issued only after the new private playback completes. The public route still receives the exact confirmed clip.
- All 161 automated tests passed, including direct selection of the third option, replay with a fixed clock, stale confirmation, and the desktop demo controls. All three buttons fit at the minimum window size.

### AirPods stem presses in offline mode

- **AirPods stem presses** is an optional decision mode. One, two, or three presses privately preview the corresponding ranked option. NV1 reads the option number, exact sentence, and repeat instruction through the AirPods. Repeating the same pattern after playback confirms only that sentence. A different pattern switches the private preview and requires its own confirmation.
- **Test AirPods buttons** in Devices reports which Windows media commands reached NV1. The diagnostic opens no recording or playback stream. NV1 enables its Windows media session during the diagnostic and while a private preview is awaiting a decision. The on-screen controls remain available.
- On 2026-11-28, all 165 automated tests and the offline launch check passed on Windows. The dashboard diagnostic recognized native Play, Next, and Previous commands from Windows and closed its media session after the third pattern. Automated workflow tests verify that the first press stays private, switching invalidates the previous choice, and only the confirmed sentence reaches the configured speakers.
- Physical confirmation is pending. Pair the AirPods Pro 3 and run **Devices → Test AirPods buttons**, then complete a spoken turn using the stem. This checks whether Windows delivers all three press patterns from the earbuds and whether the private and public playback are audible on their respective devices.
- Added `launch.ps1 -Offline -AirPodsStem` to open Devices with stem controls selected and the microphone idle. The device test shows the received patterns by the controls. The updated window opened on the user's Windows desktop, Windows listed the AirPods WASAPI endpoints, and a native media probe selected NV1 while it was armed. A dashboard test delivered all three commands through Windows. All 166 automated tests passed. The physical press result is pending.

### AirPods single-press scan

- The user reported that the AirPods button diagnostic recognized one press but missed two and three presses. Windows delivered all three when sent directly to the app in a software test. The cause of the physical multi-press failure remains unverified.
- **AirPods single-press scan** reads the available options privately in order. NV1 allows up to six seconds per option. One press selects the current preview and opens a separate confirmation after the sentence is read back. One more press confirms the selected sentence. Skipped options and expired confirmations produce no public playback.
- The dedicated AirPods launch now preselects scanning. A diagnostic that receives a single press and misses another pattern selects scanning automatically. A native Windows Play command exercised this fallback. All 169 automated tests passed, including timed advancement, exact second-option playback, stale confirmation rejection, and timeout after selection. Physical verification of a complete single-press turn is pending.

### AirPods counted presses experiment

- This version used one, two, or three separate Play/Pause commands to select a numbered option privately. The test established that NV1 can group separate Windows media commands and clear them when a preview changes.
- All 173 automated tests passed. Native Windows Play commands sent in groups of one, two, and three completed the dashboard diagnostic. The updated dashboard opened on the user's desktop. Physical verification that spaced AirPods squeezes produce the required individual commands is pending.

### AirPods sequential review

- The AirPods test launcher opens with **AirPods sequential review** selected. NV1 plays option 1 privately and waits. One squeeze rejects the current option and plays the next available option. Two squeezes about one second apart confirm the exact preview. The on-screen confirmation and rejection actions work at each step.
- Input remains scoped to the finished private preview. Closely spaced duplicate commands and groups over two presses are ignored. Timeout or rejection of every option leaves public playback locked and returns to listening.
- All 175 automated tests passed, including ordered rejection through the third option, timeout without advancement, and rejection of every option. The Windows dashboard diagnostic recognized both groups from simulated Windows Play commands. The updated dashboard opened on the user's desktop. Physical verification with the AirPods is pending.

### Quiet previews and offline voice selection

- **AirPods sequential review** speaks the option number and sentence privately. The squeeze instructions appear on screen. NV1 reuses option-number clips within the same session.
- **Accessibility → Speech voice** offers 28 local English Kokoro voices and the Windows voices available on the PC. **Preview voice in AirPods** follows the existing private route. The chosen voice and speed apply at the next session start, and **Memory → Save profile** can retain them. The initial default uses the configured offline voice or Windows default.
- Installed the pinned Kokoro engine and checksum-verified assets. All 28 neural voices rendered audio in memory. Two Windows voices were discovered. A short Kokoro sentence took roughly seven to eight seconds on this CPU at six ONNX threads, so Windows voices remain available for faster feedback.
- The offline launch check and all 177 automated tests passed. Tests cover the private sample route, the selected voice reaching the session, and sequential previews omitting spoken squeeze instructions. NV1 opened on Windows. Listening to the sample on the physical AirPods is still pending.

### Camera-free AirPods motion diagnostic

- **Devices → Test AirPods motion** calibrates the existing OpenTrack receiver and verifies both gestures with the normal detector. The test has no audio session and uses no camera. Successful detection selects **AirPods nod / shake** for the next session. The offline Devices page now exposes AirPods motion controls in place of the camera diagnostics.
- Windows 11 25H2 build `26200.9711` enumerates an Apple AAP Server for the paired AirPods with product ID `0x2027`. Windows reports no attached driver on that service node. A read-only check found the WPods service absent. The WPods probe reports that dependency cleanly.
- The experimental WPods probe checks the named-pipe server identity, opens the specified paired accessory channel, and counts Pro 3 sensor frames. No raw sensor data, Bluetooth address, or audio is logged by the probe. A live bridge still needs to read actual earbuds and produce calibrated orientation samples. The hardware test requires approval to let WPods take over the Bluetooth adapter. [WPods source](https://github.com/FPNDev/wpods) · [Auricle Pro 3 protocol observations](https://github.com/AlexAli29/auricle/blob/main/docs/PROTOCOL.md#correction-the-sensor-stream-is-not-under-our-control)
- All 181 tests passed. A native Windows message-pipe simulation completed the probe handshake and returned a synthetic sensor frame. A separate loopback stream passed calibration and triggered both gestures through NV1's real detector. The updated dashboard opened on the user's desktop. The Pro 3 Bluetooth motion feed is still unverified on this PC.

### WPods hardware test setup

- After the user authorized the adapter test, installed WPods `0.4.4` from the official release and verified the published installer SHA-256. Setup exited successfully and registered `WPodsService` with automatic start. Auto-updates are off for this test. [WPods release](https://github.com/FPNDev/wpods/releases/tag/v0.4.4)
- Setup requires Windows to restart before the WPods Bluetooth driver can load. The service was stopped and the original `BTHUSB` driver reported no problem while the restart was pending. One paired AirPods Pro endpoint was available. No live motion packets have been captured yet.

### Live AirPods Pro 3 motion on Windows

- After the restart, `WPodsService` was running and Windows exposed the paired AirPods. The passive accessory handshake returned 34 packets. A DEVMOTION6 service-16 request produced 341 motion-sized frames in seven seconds, including both 80- and 81-byte envelopes.
- The decoder accepted 197 real orientation frames in a four-second probe after requesting the service. The experimental `--forward` mode calibrates three live poses and streams neutral-relative pitch, yaw, and roll to the existing loopback receiver. The probe stores no samples and opens no audio or camera streams. [RTBuddy request and layout reference](https://github.com/FIocker/aap-head-tracker)
- The NV1 diagnostic now verifies the nod and shake in order before selecting motion as an input. The interactive calibration window and NV1 dashboard were opened for the user. Physical calibration and correct recognition of both gestures are still pending.
- All 182 automated tests passed, including both live-observed packet envelope lengths, channel startup and cleanup, and calibration of separate pitch and yaw axes with synthetic rotations.

### Calibration recovery

- The user reached the first pose after the accessory channel had been open for about 22 minutes. The previous decoder recognized only 80- and 81-byte packets, although the sequence field can grow to more bytes. The decoder now validates the sequence field and payload independently of that growth.
- Calibration retries a sparse or unstable capture in the same window. A fresh four-second hardware probe accepted 195 live frames after the change. Regression tests cover three-byte sequence values, a malformed sequence terminator, and a sparse capture followed by a stable one. Physical completion of all three poses and recognition of the user's gestures remain pending.

### Motion tracking dropout

- The user completed all three calibration poses. During the nod test, the bridge stopped forwarding. Inspection showed the AirPods still streaming service-16 motion at about 50 Hz, with log type 1 in place of log type 3. The decoder now accepts both observed formats and skips the zeroed orientation frames observed on this hardware.
- The last three-second live probe accepted 141 usable frames from 148 accessory messages. The bridge requests a renewed sensor stream after a gap and forwards only new valid poses. The diagnostic retries after a short gap. Actual preview confirmation still disarms when tracking is lost.
- All 13 targeted tests passed. A separate loopback diagnostic survived a simulated 430 ms gap and recognized both gestures in order. The updated dashboard and calibration window were reopened. Physical nod and shake verification is pending.

### Guided AirPods calibration inside NV1

- The offline Devices page now finds the paired AirPods through WPods Service, guides three pose captures, and tests nod and shake inside NV1. The calibrated feed stays in memory and is reused for listening until NV1 closes or the user recalibrates. The guided test keeps the camera, microphone, and speakers closed.
- The detector waits for the wearer to return to the original straight-ahead position before testing, so the left-turned pose cannot become neutral. A failed or cancelled guided test leaves manual decisions available. Tracking loss during speech review still disarms gesture decisions for that preview.
- All 188 automated tests passed on Windows, including the dashboard tests. Regression coverage checks pose retries, stale pose selections, neutral calibration, and reuse of the verified motion source.
- A Windows hardware probe decoded 142 valid frames in three seconds. The first capture in the new guided flow read live AirPods data, reached the second pose, and cancelled cleanly. The updated NV1 window opened on Devices. The wearer still needs to complete all three poses and verify both gestures through the dashboard.

### Clearer AirPods calibration steps

- A focused calibration window shows the current step out of five, one large instruction, and progress through the pose and gesture checks. It keeps the step visible while saving a pose and offers **Start listening** after both gesture checks pass.
- A sparse, unstable, or out-of-range pose gets a retry at the same step with a specific correction. Nod and shake instructions follow the detector's current movement. Calibrated AirPods allow up to four seconds for the full movement in both practice and speech review while keeping the centered holds and tracking-loss checks.
- All 191 automated tests passed on Windows, including the calibration window and retry behavior. A live AirPods capture advanced to **Step 2 of 5**, and NV1 reopened on Devices. Physical completion of the nod and shake checks remains pending.

### AirPods gesture recovery in Communication

- The wearer reported that the physical nod and shake both passed the Devices test, while gestures had no response in Communication. The session previously disarmed for the rest of the preview after a short motion gap. The calibrated AirPods path now discards the partial movement and waits for a fresh centered gesture for that exact pending preview. It reconnects the same accessory channel after a transport failure. The confirmation panel shows waiting, ready, next movement, or unavailable.
- In the offline session regression, a gap interrupts a partial nod without releasing speech. A fresh shake skips the first preview and a fresh nod delivers only the second one. The dashboard test also verifies that **Start listening** from a successful calibration requests AirPods gestures.
- All 193 automated tests passed on the Windows rerun. The earlier run hit a timing failure in the simulated dashboard demo.
- A live check with the AirPods microphone and a silent private preview received 28 motion frames before capture, 32 during capture, and 77 after private playback. No microphone audio was saved and the public output was idle. NV1 reopened on Devices. Physical gestures through Communication still need the wearer's check.

### Calibration handoff when the private output is selected later

- The screenshot showed the worker's buttons-only fallback before the first decision. With no private output selected at calibration time, NV1 used the only paired set and stored the empty output label. Comparing that label to the subsequently selected output incorrectly disabled motion. NV1 now verifies that the private endpoint belongs to the same paired AirPods and restarts their motion reader if necessary.
- Verified on Windows that the actual AirPods endpoint resolves to the same device as single-pair discovery and that the Realtek endpoint is refused as an AirPods identity. Regression tests cover selection after calibration, a different pair, and restarting the reader without retaining old samples.
- All 195 Windows tests passed. The updated dashboard reopened on Devices. A fresh physical Communication turn remains to be verified.

### Batched AirPods firmware motion during Communication

- Real hardware emitted several orientations in one accessory packet, including the 657-byte, ten-record format. The old single-record decoder accepted zero samples during a Realtek-capture and silent-preview check. Batch timestamps advanced by about 19.93 ms per sample.
- NV1 now decodes the batches and reads fresh samples in timestamp order. The first steady resting pose after a preview establishes that preview's reference. A dropout clears partial gestures, and confirmation still requires two deliberate opposite movements and a return to rest.
- The corrected decoder accepted 230 usable motion samples in five seconds on the paired AirPods. The conversation regression passed with grouped samples, different resting positions for each preview, and an interrupted nod. The first preview stayed private, and only the second preview was delivered after a fresh nod.
- All 203 Windows tests passed. The updated dashboard reopened on Devices. Physical gestures during a speaking turn still require the wearer.

### Smaller AirPods gestures

- The guided calibration measures comfortable pitch and yaw range and uses it to set the motion threshold, with a minimum threshold to filter ordinary fidgeting. The same thresholds apply in the test and during conversation.
- Two small chin dips with a return after each can confirm; a gentle side-to-side shake skips. Stable resting position, recent continuous motion and a complete gesture still apply to the exact preview.
- The Windows app reopened on Devices. The conversation regression confirmed the second preview with two 8-degree chin dips after a 9-degree side-to-side shake skipped the first. A single tilt and return alone cannot confirm. The wearer's comfort and recognition with physical gestures remain to be checked.
- All 203 Windows tests passed.

### Calibration by demonstrating natural gestures

- Replaced the held calibration poses with three automatic steps. The wearer rests briefly, gives two comfortable nods, and gives one side-to-side shake. A missed demonstration retries the same step.
- NV1 learns the direction and range of the movements. Both examples must pass the Communication detector with the learned calibration before the motion mode is enabled. The wizard discards the captured orientations when it finishes and keeps only the calibrated reference and thresholds in memory.
- The calibration flow test verified a retry after an incomplete nod and a successful capture of a 9-degree double nod and 10-degree shake. The Windows UI test covers continuing directly to listening once calibration succeeds.
- All 202 Windows tests passed. A live AirPods check automatically captured the resting position and advanced to **Nod twice**. The updated app reopened on Devices. The full physical demonstration remains to be verified by the wearer.

### Continuous AirPods calibration

- **Calibrate AirPods** now gives two prompts. Repeat comfortable nods, then repeat comfortable shakes. Both steps use a rolling motion window and advance automatically after several consistent reversals. The calibration takes an automatic reference from the arriving stream and asks for no still pose.
- The estimator checks sample continuity and measures the dominant movement direction and typical range. It requires separate nod and shake axes. Communication still requires a fresh gesture for the exact preview, with a shorter resting-position check.
- All 204 Windows tests passed. The live AirPods check went directly to **Keep nodding**, and the updated dashboard reopened on Devices. The wearer still needs to complete both physical steps.

### Natural AirPods decisions in Communication

- A single smooth nod can confirm the current private preview. The detector accepts either learned direction and different nod speeds. It rejects a held tilt, mixed movement, and interrupted tracking before confirming.
- A gentle shake can start on either side and needs only a clear reversal. Its two sides can be uneven. Skipping starts the next private preview without requiring an exact return angle.
- Tests cover faster and slower nods, unequal side-to-side movements, and a full conversation turn with a tracking gap followed by a held glance, a shake, and one nod. The camera and external-bridge trackers keep their own existing gesture behavior.
- All 206 Windows tests passed on the final run, including a single smooth nod with a simulated 350 ms Bluetooth delay. NV1 reopened on Devices. The wearer's physical test of the relaxed gestures is pending.

### Delayed AirPods gestures during speech review

- **Report:** after calibration passed, neither a nod nor a shake decided a real speech-review preview.
- **Cause found in code:**
  - When the gesture controls detected a movement, they disarmed themselves and stamped the event with the time of the last AirPods sample. The session loop then discarded any event older than 0.25 s.
  - AirPods records carry sensor timestamps and arrive in Bluetooth batches, so a real gesture can already be that old when it arrives. The discarded event left the controls disarmed, so no later gesture counted for that preview.
  - The Devices test had no age check, which explains why it passed.
- **Simulation:** the real `_decide` loop, `GestureControls`, `AirPodsGestureTracker` and `CalibratedAirPodsMotion` were driven with 50 Hz batches. A nod confirmed with sample delays of 0, 0.05 and 0.10 s. At 0.15 s it produced no decision, and the preview could no longer be decided by gesture.
- **Fix:**
  - AirPods samples may be up to 0.5 s old (`SAMPLE_MAX_AGE`). Webcams keep 0.25 s, and gaps between consecutive samples still use 0.25 s.
  - A detected gesture is stamped with the time it was decided.
  - Any event that the session loop rejects re-arms the controls for the same preview, so the next fresh gesture still counts.
  - Unchanged: only motion after the private preview ends counts, decisions stay bound to that preview's token, and tracking loss releases nothing.
- **Trace:** set `NV1_MOTION_TRACE=1` to show counts per decision window. The counts are samples, oldest sample age, gaps, gestures detected and gestures discarded. No poses are kept.
- **Tests:** all 203 automated tests passed on Windows, including 5 new tests in `tests/test_airpods_decisions.py`:
  - a nod delayed 0 to 0.35 s confirms
  - a shake delayed 0.2 s rejects
  - a rejected gesture leaves the preview open for the next one
  - motion from before the preview ended is ignored
  - the trace shows counts only

  The gesture-related suites passed three repeated runs.
- **Physical check pending, on the PC with WPods and the AirPods.** Calibrate in Devices, start the session with the trace on, and run one turn per row. Record each result and the trace line here.

| # | Action during review | Expected |
| --- | --- | --- |
| 1 | Nod after option 1 finishes | Option 1 plays once on the speakers, then listening resumes |
| 2 | Shake after option 1 | Option 2 plays in the AirPods, speakers silent |
| 3 | Shake after every option | Private request to rephrase, speakers silent, listening resumes |
| 4 | No movement | Timeout, speakers silent |
| 5 | Nod while option 1 is still playing, then hold still | Ignored, no decision |
| 6 | Put the AirPods in the case during review | Speakers silent, error or button fallback shown |

### AirPods calibration with live verification

- Calibration learns usual and smaller repetitions for both nod and shake. It checks that the two examples agree on direction and uses the smaller measured range. A direction mismatch asks for another example.
- The app then requires three fresh nods and three fresh shakes through the Communication detector. It shows the accepted count, prompts for a smaller final example, and shows when a movement is missed or misread. A failed check leaves gesture confirmation disabled. A retry can reuse the learned directions and range.
- After changing gesture sensitivity, the app requires another gesture check before enabling that setting for Communication.
- The paired AirPods reached the first screen in a live check, and the updated Windows dashboard reopened on Devices. The wearer's full calibration and conversation test remain pending.
- All 209 Windows tests passed. Coverage includes smaller movements recognized with the learned range, mismatched gestures during verification, and keeping AirPods decisions disabled when a live check fails.

### Guided AirPods rehearsal and accidental-motion check

- The wizard captures a steady starting position, then guides regular and smaller demonstrations of both gestures. It uses distinct movement and waiting cues and explains mixed, small, slow, or held motions when the detector rejects an attempt.
- The five-step wizard requires an actual held look down and return that triggers no decision. Then it checks three individual nods and three individual shakes through the same detector used in Communication. The rehearsal has no speech output.
- A held glance read as a decision or a shake read as a nod invalidates the calibration. Retrying starts with fresh motion examples. Automated coverage checks the instructions, a successful held glance, a missing demonstration, and a wrongly recognized gesture.
- All 212 Windows tests passed on the final run. Live AirPods advanced from the resting-position cue to **MOVE NOW**, and the updated app reopened on Devices. The wearer's full rehearsal remains pending.

- Verification now advances after one successful nod and one successful shake. The held-glance check and separate gesture teaching steps still apply.
- All 24 targeted tests passed, including the desktop guide and the checks for wrong gestures. NV1 reopened on Devices.

### Light desktop redesign

- Communication, Devices, Accessibility, and Memory now use top navigation. The dashboard removes its sidebar logo and offline-test label. The title remains **NV1**, and simulated demo sessions are still labeled.
- White surfaces, black text, and mint accents apply to the dashboard and calibration window. A Windows visual check used synthetic speech and verified the top tabs, key contrast pairs, and all three previews at the minimum window size.
- The five targeted Windows dashboard tests passed. The full suite had one intermittent AirPods timing failure. That test passed on rerun by itself. NV1 reopened on Devices with the light theme.

### Light and dark appearance with a centered microphone meter

- The top bar switches between Light and Dark without leaving the current page. Both appearances share the mint accents and apply to the calibration window as well.
- Communication centers an animated meter that follows recent microphone level readings and clears as soon as capture ends. Windows visual checks inspected both palettes and verified contrast and that all three previews fit at 970 × 670.
- All 13 targeted dashboard tests passed. NV1 reopened on Devices with the appearance switch available.

### Voice panel and dashboard motion

- Communication now has a dedicated mint voice panel. A centered mic indicator pulses with real level readings, mirrored bars and traces show the recent signal, and rotating dots indicate speech processing. The level display clears when capture stops.
- The active tab indicator travels between tabs. The confirmation bar tracks time remaining on the current preview and clears when that preview is submitted, changed, or expires.
- Windows visual checks used synthetic microphone readings in both themes and verified contrast, tab alignment, and all three speech previews at 970 × 670.
- All 15 targeted Windows dashboard tests passed, including the confirmation timer and AirPods scan selection. NV1 reopened on Devices.

### Faster offline conversation turns

- The first complete ranked option can play privately while later options are generated in the background. Rejecting can wait for the next option alone, and confirming cancels outstanding generation. A confirmation is valid for one exact, fully played preview. Modes that announce all available stem patterns still prepare that list together.
- The offline dashboard warms Whisper and Qwen in the background during startup. Whisper begins bounded decoding at short pauses during automatic capture. It reuses a result only if it covers the final audio, and a confident, complete phrase can use a shorter endpointing wait. Earlier long gaps in a turn delay early endpointing.
- In two software benchmarks using installed local models, synthetic speech, and simulated audio endpoints, time from speech end to preview readiness fell from 15.19 s to 12.58 s and from 15.03 s to 11.51 s. Kokoro synthesis still took roughly 9 s in those turns. The dashboard exposes the readiness metric so future checks can distinguish speech processing from Bluetooth startup.
- The Windows test suite ran 222 tests. 214 passed, including seven new regression tests. Eight graphical tests were skipped because Tk could not initialize Tcl in the test process.
- The offline dashboard opened and responded in the regular Windows desktop session. A follow-up run of 36 targeted tests passed.
- Physical AirPods playback and the adaptive pause behavior with the wearer remain to be tested on the updated build.

### Two offline voices

- Accessibility offers Heart and Michael from the installed Kokoro model. The offline default pace is 0.95×. Saved speeds still apply, and retired voice selections open as Heart.
- Both presets rendered a complete 24 kHz sample offline. In two renders each, synthesis took 7.8–9.6 s on this PC. Physical AirPods playback and the wearer's preference remain to be checked.
- All 223 tests passed in the Windows desktop session, including the two-choice picker, saved preferences, and private voice preview routing.

### Layered dashboard and scrolling

- Communication uses a wider animated microphone panel and three staggered, independently scrollable speech options. The current preview lifts above the other layers, and confirmation remains alongside the transcript.
- Devices, Accessibility, and Memory group their controls into two columns with the same light and dark mint palette. All four pages have smooth scrolling and retain their scroll position between tabs.
- Windows layout checks with simulated speech verified all four pages in both themes at 970 × 670. All three candidate sentences fit alongside the confirmation controls at that size. A wider window keeps the content centered.
- All 225 Windows tests passed, including page scrolling and preserving an option's scroll position while its preview is active.
- Removed the decorative wave from all four page headers. All 10 Windows dashboard tests passed after the change.

### Single glass theme

- NV1 uses one graphite and silver palette across Communication, Devices, Accessibility, Memory, and AirPods calibration. The floating navigation, voice panel, and layered speech options share rounded surfaces and a reflective edge. The appearance selector was removed.
- Windows checks with simulated speech verified all four pages at 970 × 670, including all three candidates and the confirmation controls. The transcript, preview, session labels, and action buttons were checked for text contrast.
- All 225 Windows tests passed, and the updated offline dashboard reopened and responded on the desktop.

### Smoked charcoal glass

- Dark surfaces and controls use one neutral charcoal palette. The panels and microphone lens render curved bevels, directional reflections, and edge refraction from an app-generated light field.
- Windows visual checks covered all four pages at 970 × 670 and Communication at 1250 × 820. The three speech options and the confirmation controls fit at both sizes. The sampled text and button color pairs all exceeded 6:1 contrast.
- All 17 dashboard and workflow tests passed after the material and color changes.

### Simpler AirPods calibration and live recovery

- Teaching takes two natural nods and two natural shakes. The app learns from both movements in each direction and uses the smaller observed range. The glance check and the final one-nod and one-shake verification remain in the guide.
- Calibration advances as soon as the resting position is steady. Missing sensor data calls out the AirPods connection, and teaching gives a specific retry prompt if the movement is incomplete. After a missed gesture in Communication, the detector can settle at a slightly shifted resting position and wait for a new movement.
- Synthetic checks covered a slower nod, a held glance, a changed resting position, and a missing motion stream. Testing with the wearer, AirPods and microphone remains pending.
- The Windows suite passed all 227 tests. The slower-nod and held-glance regression also passed separately. NV1 reopened on Devices with automatic microphone capture disabled for the hardware check.

### Emma and the Communication voice picker

- Added Emma from the installed Kokoro voice bank, with British English pronunciation. Heart and Michael remain available. Emma rendered a 2.36 s sample at 24 kHz with no clipping.
- Communication and Accessibility share the selected offline voice. The selected voice is fixed for an active session, and the Accessibility sample plays through the explicit private output.
- All 15 targeted Windows tests passed, including switching to Emma, keeping both pickers in sync, and checking the private sample route with a mock.

### Faster offline voice rendering

- NV1 now prefers the full-precision Kokoro model on the CPU and still supports installations with only the previous INT8 model. Offline setup verifies the new model checksum. Heart, Michael, and Emma use the same voice bank and settings.
- On this Windows PC, Emma rendered the same warm sample in 0.79 s with the full-precision model versus 8.74 s with INT8 at six ONNX threads. Through NV1's voice adapter, three short options rendered in 1.03 s, 0.77 s, and 0.82 s after a one-time 1.33 s model load.
- All 229 tests and the offline launch check passed in the normal Windows session. Dashboard tests emitted Tcl callback warnings during teardown. Render benchmarks used synthetic text and in-memory audio. Live microphone and Bluetooth playback timing still need a hardware check.

### AirPods calibration from a comfortable position

- Removed the wearer-switch changes. Use **Devices → Calibrate AirPods** when the AirPods change wearers.
- AirPods calibration guides the wearer to choose a comfortable resting position. The screen is only a reference for reading instructions. The glance, nod, and shake checks arm near that chosen position so a held turn after teaching cannot become the starting pose.
- All 230 Windows tests passed, including a synthetic test of a wearer facing sideways and slightly down during setup. The updated NV1 application reopened and responded. Live calibration and confirmation with the wearer and AirPods remain pending.

### Teach the nod with one movement

- The AirPods guide learns pitch from one chin dip and return to the wearer’s starting position. The sample must include both ends of the nod and continuous tracking.
- The separate nod verification and held-glance check still use the live gesture detector. A synthetic 7.5° nod passed teaching and verification, and a held glance generated no decision. Live verification with the AirPods remains pending.
- All 53 targeted tests passed, including the Windows calibration guide and preview decision tests. The updated offline dashboard reopened and responded.

### Local voice focus

- **Accessibility → Focus on my voice** records an eight-second enrollment clip from the selected microphone. NV1 discards the clip after creating a voice match stored in memory. **Clear voice match** removes it, and a different microphone requires a new sample or clearing the match.
- Automatic listening uses the selected speech detector and the local CAMPPlus model to check up to 640 ms at a time. Unmatched windows become silence before segmentation and transcription. The manual recorder uses the selected microphone directly. [Model asset and checksum](https://github.com/k2-fsa/sherpa-onnx/releases/expanded_assets/speaker-recongition-models)
- In a test with synthetic speech in memory and a 1.2 s silence setting, capture ended 1.34 s after the enrolled voice stopped while a second voice continued. Ordinary listening stayed open through the remaining test audio. Median speaker inference took 13 ms per checked window on this PC.
- All 235 Windows tests and the offline launch dependency check passed. The updated app reopened and responded. Live AirPods verification and performance on overlapping voices, weak speech and very short words remain pending.
