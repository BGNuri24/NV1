# Second Voice AI architecture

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

## Phase 1 flow

The later workflow will move through listening, transcription, reconstruction, private preview, and an explicit user decision. A deliberate confirmation tied to the active candidate permits one public delivery. Rejection, timeout, endpoint failure, and cancellation clear the candidate without delivery. The workflow returns to listening. Consented personalization uses confirmed speech only.

Implement the gate in `core/` and keep the capture and playback layer independent of AI or gesture decisions. `ai/`, `core/`, `vision/`, `personalization/`, and `interface/` are reserved for later stages.
