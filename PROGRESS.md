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

## Pending verification

Physical verification of the integrated prototype remains pending.
