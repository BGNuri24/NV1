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

## Phase 1 flow

The later workflow will move through listening, transcription, reconstruction, private preview, and an explicit user decision. A deliberate confirmation tied to the active candidate permits one public delivery. Rejection, timeout, endpoint failure, and cancellation clear the candidate without delivery. The workflow returns to listening. Consented personalization uses confirmed speech only.

Implement the gate in `core/` and keep the capture and playback layer independent of AI or gesture decisions. `ai/` holds transcription and reconstruction. `core/`, `vision/`, `personalization/`, and `interface/` are reserved for later stages.
