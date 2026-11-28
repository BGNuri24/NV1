# NV1 architecture

## Stage 1 audio paths

```mermaid
flowchart LR
    Mic["AirPods microphone or explicitly selected PC mic"] --> Capture["WASAPI capture"]
    Capture --> Clip["Mono Float32 clip in memory"]
    Capture --> Close["Close input stream and wait for profile switch"]
    Clip --> Private["WASAPI private playback"]
    Close --> Private
    Private --> AirPods["AirPods output"]
    Clip -. explicit export .-> WAV["Local PCM16 WAV"]
    Tone["Fixed speaker test tone"] --> Public["WASAPI public playback"]
    Public --> Speakers["Computer speakers"]
```

- `audio/devices.py` enumerates PortAudio devices and resolves exact names by direction. Stage 1 selects Windows WASAPI endpoints by numeric index internally after resolving the name in the current process. Legacy backends remain visible for diagnostics. Missing names, ambiguous matches, and shared private and public selections raise errors.
- `audio/session.py` serializes streams within the process. It probes capture and playback settings independently, preferring the configured capture rate and the clip's playback rate, then the endpoint's default rate and common fallback rates. The reported rate is the opened stream's rate. Windows may resample internally for the active Bluetooth profile.
- Capture produces a mono NumPy buffer. The input stream closes before the configured profile delay starts. Playback adapts the clip to the selected endpoint with polyphase resampling where needed. SoundDevice callbacks signal completion. Open errors, buffer faults, premature stops, and callback timeouts end the operation. Reconnect and restart the diagnostic to refresh PortAudio's endpoint list.
- `audio/wav.py` handles mono and stereo in-memory clips and PCM16 WAV export. Each recording stays in memory unless explicitly exported. The public diagnostic accepts only the fixed tone.

## Stage 2 transcription path

```mermaid
flowchart LR
    Enter["Enter to start / stop"] --> Stop["stop Event"]
    Stop --> Capture["AudioSession.record_until (main thread)"]
    Capture --> Clip["Mono AudioClip in memory"]
    Clip --> Gate{"Empty audio check"}
    Gate -- "too short or silent" --> Empty["Transcript empty_audio, not uploaded"]
    Gate -- speech --> Encode["encode_wav: PCM16 bytes in memory"]
    Encode --> Adapter["ai.transcription Transcriber"]
    Adapter -- "key + consent" --> OpenAI["OpenAI /v1/audio/transcriptions"]
    Adapter -- "no key" --> Mock["MockTranscriber: simulated, no text"]
    OpenAI --> Transcript["Transcript: verbatim text, status, latency"]
```

- `ai/transcription.py` defines the `Transcriber` protocol (`transcribe(clip) -> Transcript`), `OpenAITranscriber`, `MockTranscriber`, and `create_transcriber(settings)`. Callers depend on the protocol, so the provider can be replaced and tests can inject a fake client.
- `Transcript.text` is the provider's raw output with only the outer whitespace stripped. It is never the user's confirmed intent. Reconstruction must keep it separate from any proposed sentence.
- Errors are `TranscriptionError` subclasses: config errors (key, consent, model access), timeout errors, and service errors (network, rate limit, HTTP). Messages never include the API key.
- `TranscriptionSettings` in `config.py` follows the `AudioSettings` precedence: arguments, then the process environment, then `.env`.
- Capture streams must be opened on the main thread. On the test PC, WASAPI input streams started from a worker thread failed with PortAudio host error -9999. Background threads may only wait for input and set the stop `Event`.

## Stage 3 intent reconstruction

- `ai/reconstruction.py` accepts `ReconstructionInput` with the original transcript, optional language, recent confirmed conversation, personal vocabulary, confirmed fragment-to-sentence examples, and optional ASR spans or token log probabilities. The caller selects relevant, permitted context. The current Stage 2 adapter supplies text and language.
- `OpenAIReconstructor.reconstruct(input) -> ReconstructionResult` sends one stateless Responses API request with separate reconstruction consent. It puts the rules in the API instructions and supplies every input field as untrusted JSON data. OpenAI Structured Outputs and Pydantic validate the provider's response. NV1 attaches the unchanged source transcript and generates a UUID for each suggestion.
- The result has `original_transcript`, zero to three distinct `suggestions` with `id` and `proposed_sentence`, `clarification_required`, and `clarification_question`. The adapter requests clarification locally if an output changes explicit numeric literals or adds or removes a recognized negation marker when the input language is English. It discards refused, incomplete, and invalid responses. IDs identify unconfirmed suggestions.
- `scripts/test_reconstruction.py` records through the existing `AudioSession.record` on the main thread, accepts a WAV, or reads a typed transcript. The diagnostic forwards only successful, non-simulated transcripts with text and displays both stage timings when available. It prints suggestions and clarification questions only in the terminal.

## Stage 4 keyboard-confirmed playback

- `core/workflow.py` owns the attempt UUID, the active Stage 3 candidate UUID, and the confirmation deadline. Recording, transcription, reconstruction, synthesis and playback run sequentially. The microphone stream closes before synthesis or playback starts.
- `ai/synthesis.py` makes one text-only Realtime request per preview. It checks the completed response and generated transcript and returns 24 kHz mono audio in memory. The workflow makes one read-only clip and uses the same object for private playback and public delivery.
- `audio/session.py` pins both explicit outputs to the attempt. Before each playback it checks the routes still resolve to the original distinct endpoint pair. It also probes the private output before speaker playback. Missing routes, callback errors, and cancellation stop the operation.
- `interface/terminal.py` only accepts the current preview's code after playback completes. It discards other keys during processing and handles Escape as cancellation. The gate consumes the confirmation before opening the speakers. After rejection it previews the next candidate or shows a clarification. Expiry, dismissal, and failures clear the cache before returning to idle.

```mermaid
stateDiagram-v2
    [*] --> IDLE
    IDLE --> RECORDING
    RECORDING --> TRANSCRIBING
    TRANSCRIBING --> RECONSTRUCTING
    RECONSTRUCTING --> GENERATING_AUDIO
    GENERATING_AUDIO --> PRIVATE_PLAYBACK
    PRIVATE_PLAYBACK --> AWAITING_CONFIRMATION
    AWAITING_CONFIRMATION --> PUBLIC_PLAYBACK: confirmation for active candidate
    AWAITING_CONFIRMATION --> GENERATING_AUDIO: reject with another suggestion
    AWAITING_CONFIRMATION --> CLARIFICATION_REQUIRED: reject last suggestion
    AWAITING_CONFIRMATION --> IDLE: cancel or expire
    TRANSCRIBING --> CLARIFICATION_REQUIRED: no usable speech
    RECONSTRUCTING --> CLARIFICATION_REQUIRED: no candidate
    PUBLIC_PLAYBACK --> IDLE
    CLARIFICATION_REQUIRED --> IDLE
    ERROR --> IDLE: clear error
```

A cancellation during processing returns to idle once the current operation closes. Errors go through `ERROR` with an empty candidate cache.

## Stage 5 webcam decisions

OpenCV drains the explicitly selected DirectShow camera on a reader thread. During calibration or an active decision window, MediaPipe Face Landmarker estimates a facial transformation matrix locally from the latest fresh frame. The vision layer derives pitch, yaw and roll only when one face is visible. The standalone diagnostic displays the local image and recognition state.

After private playback, the terminal arms a fresh movement tracker for the existing `Confirmation`. The tracker requires a centered dwell, two sustained opposite excursions on one axis and a centered finish. A cooldown persists across candidates. The terminal checks the observation time and passes the original attempt and candidate token to the existing single-use gate. Face loss, ambiguous faces, a tracking gap or an excessive head turn after acquisition disable gestures for that preview. Keyboard decisions remain available through the same gate.

## Stage 6 automatic listening

The terminal enables automatic listening on an explicit command and keeps it enabled across completed interactions. Each turn enters `LISTENING` from `IDLE`. The selected WASAPI microphone opens on the main thread under the shared stream lock. A bounded queue feeds 32 ms frames to the local Silero classifier or the explicitly selected adaptive RMS fallback. On sustained speech evidence, the workflow moves to `RECORDING` and retains a bounded pre-roll. A silence duration or clip limit ends capture.

Capture closes before transcription. The microphone stays closed throughout reconstruction, synthesis, playback and the decision window. Before a new turn, the terminal waits through a playback guard interval and the capture path resets the detector, queue and pre-roll. Escape cancels the attempt and disables automatic listening. Playback still requires the existing candidate-scoped decision.

## Stage 7 local personalization

`main.py profile` manages a Git-ignored versioned JSON profile. The communication app loads startup preferences only when the user opts in and the profile is enabled. Learning and cloud context sharing have independent permissions. Runtime reads recheck these permissions, so disablement or deletion affects subsequent operations. A lock and atomic replace protect application-managed profile updates.

Before reconstruction, local retrieval compares the current transcript with saved examples and vocabulary. It filters conflicting literal details, ranks matches, and applies a small UTF-8 byte budget. It attaches selected text to the existing reconstruction context fields. The transcript and current-language evidence keep priority. The cloud adapter still requires reconstruction consent.

After a candidate passes the existing confirmation gate and public playback completes, learning can save the raw transcript text and the exact selected sentence. Rejection, expiry, cancellation and delivery failures leave learning untouched. The storage layer receives transcript and sentence strings. Audio and camera frames follow the existing ephemeral paths.

## Stage 8 desktop dashboard

CustomTkinter renders the dashboard in the UI process. A spawned audio process runs the existing workflow, providers, audio diagnostics and camera calibration on its main thread. It sends snapshots and in-memory peak levels through queues. A shared stop event cancels capture and blocks a pending decision even while the audio process is waiting for a service. Dashboard buttons send the same attempt and candidate token used by gesture confirmation. Simulated previews run inside the UI process and use no devices or providers.

## Stage 10 setup and offline demonstration

`scripts/setup.ps1` provisions a Windows x64 Python 3.11 environment, installs the existing pinned requirements and checks the downloaded MediaPipe and Silero artifacts by SHA-256. It copies the environment template only when `.env` is absent. `-DemoOnly` installs the desktop requirements and skips live assets and environment configuration. `scripts/launch.ps1` selects the dashboard entry point, with `-Check` for local dependency and file checks.

`dashboard --demo` builds only the UI process. It uses one simulated transcript and two candidates. Simulated decisions use the dashboard's token checks and receive fresh candidate IDs after a private preview and a fresh attempt ID on restart. A completed simulated delivery updates one mapping in memory for the current window. Demo mode opens no device, provider, or profile store. The confirmed playback gate in the live workflow retains responsibility for all real speaker delivery.

## Offline hands-free test mode

`dashboard --offline` keeps the Stage 4 workflow, the Stage 6 listening loop and the dashboard decision path unchanged. Only the providers and the decision source change.

- `ai/local_transcription.py` (`LocalWhisperTranscriber`), `ai/local_reconstruction.py` (`LocalLlamaReconstructor`) and `ai/local_synthesis.py` (`WindowsSapiSynthesizer`) implement the existing `Transcriber`, `Reconstructor` and `Synthesizer` protocols. `interface/dashboard_runtime._providers` builds them instead of the OpenAI adapters when `SessionOptions.offline` is set. The worker process loads the models once and warms the reconstruction prompt.
- The local model answers with a numbered list, because a JSON-schema grammar made replies 5 to 25 s on the test CPU. `parse_reply` keeps at most three distinct sentences. Each sentence must pass the existing `preserves_literal_details` check for numbers and English negation, plus a grounding check that requires at least half of the transcript's content words. Otherwise the result is a clarification.
- `vision/airpods_motion.AirPodsMotion` receives OpenTrack UDP on `127.0.0.1` and has the same `collect`/`read` interface as `LocalCamera`. The existing `calibrate`, `GestureTracker` and `GestureControls` therefore apply unchanged, including the per-preview arming, the freshness limits and fail-closed tracking loss. `MotionError` subclasses `CameraError`.
- After a clarification with recognized words, the runtime synthesizes the question and plays it with `play_preview` on the private route. It creates no `Confirmation`, so it cannot reach the speakers.
- The dashboard starts listening once on launch when all three routes are selected. A stopped or failed session stays stopped.
