# Second Voice AI engineering instructions

## Mission and prototype constraints

Build an assistive communication wearable for people with speech impairments, including dysarthria, aphasia, and difficulties after a stroke. The Phase 1 loop captures fragmented speech through AirPods Pro 3, transcribes it, reconstructs a plausible intended sentence, and plays the candidate privately in the user's earbuds. A webcam detects a deliberate nod to confirm or a head shake to reject. Only a confirmed candidate plays through the computer speakers. After delivery or rejection, the system resumes listening. It learns from previously confirmed speech patterns.

Target a 48-hour prototype using a Windows PC, AirPods Pro 3, PC speakers, a webcam, and internet access. Keep setup PC-only with consumer hardware, Python, off-the-shelf APIs, and pretrained models.

## Development roadmap

1. **Audio foundation.** Discover endpoints, require explicit capture and playback selections, negotiate stream formats, record clips, handle WAV files, detect device and stream failures, and exercise the three routes with mock tests and hardware diagnostics. The user must verify the physical hardware and confirm that it works before Stage 2 begins.
2. **Transcription.** Submit a bounded utterance to a speech-to-text provider through an adapter. Document consent and data handling, and handle empty, fragmented, or failed transcription.
3. **Intent reconstruction.** Produce a plausible sentence from the transcript and permitted context. Treat it as provisional and retain the distinction between the transcript and proposed intent.
4. **Private speech preview.** Generate or synthesize candidate speech and play it through the explicitly selected AirPods endpoint. Keep public output locked.
5. **Explicit confirmation.** Process webcam input locally for deliberate nod and head shake. Scope a confirmation to the candidate the user heard and its active decision window. Reject stale, ambiguous, or missing gestures and clear candidates on cancellation or timeout.
6. **Confirmed public delivery.** Add an orchestration gate that consumes one valid confirmation for the same candidate it releases to the independently selected computer speakers. Resume listening after delivery, rejection, timeout, or a recovered error.
7. **Personalization.** With consent, use only confirmed examples and provide review, deletion, and reset. Use local storage by default and keep incomplete and rejected candidates out of the learned history.
8. **Prototype integration.** Validate the full hardware loop and recovery paths with a user. Check false confirmations, routing, latency, and accessibility before a demo.

## Module boundaries

- `main.py` is the application entry point and `config.py` owns configuration. Keep libraries importable without starting the application.
- `audio/` owns device selection, formats, clip I/O, and streams. It must use explicit endpoints, report failures, and close the capture stream before playback.
- `ai/` owns provider adapters and inference. `vision/` owns local gesture detection. Neither can trigger public playback.
- `core/` owns workflow state, candidate identity, and the confirmation gate. `personalization/` owns confirmed-example storage and retrieval. `interface/` presents workflow and recovery state.
- `scripts/` contains operator diagnostics. `tests/` contains automated coverage with replaceable hardware and provider boundaries. Document work, tests, hardware observations, and blockers in `PROGRESS.md`.

## Privacy and public output

**No AI-generated speech may be broadcast publicly without explicit user confirmation of that exact candidate.** Keep public speech locked on rejected, uncertain, expired, or missing confirmation and on routing or device failure. Never silently route private audio to the default output, computer speakers, or another endpoint. A developer speaker diagnostic may emit a fixed non-speech tone.

Use the minimum voice and camera data needed for the current operation. Keep microphone clips and webcam frames ephemeral by default and log technical metadata, omitting recordings, frames, transcripts, and proposed sentences. Require user consent for cloud processing or saved personalization, and document what leaves the machine and why. Keep local recordings and secrets out of version control. Support user-controlled deletion of any saved personalization.
