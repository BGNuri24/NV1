# Second Voice AI progress

## Stage 1

Implemented device listing, explicit WASAPI microphone and output selection, stream format negotiation, short mono recordings, private playback, opt-in WAV export/import, and an independent non-speech speaker tone. Diagnostics support repeated record/play cycles, detect missing endpoints and incomplete streams, and provide an explicitly selectable computer microphone fallback. Capture closes before playback.

## Verification on 2026-11-27

- Windows 11 25H2 x64, build 26200.9711. The workspace-local Python 3.11.18 environment is `.venv311`. The preinstalled Python 3.14.3 was also exercised via `.venv`.
- All 17 tests passed on Python 3.11.18 and 3.14.3 with `python -m unittest discover -s tests -v`. The suite covers selection, format negotiation, PCM16 WAV I/O, repeated stream ordering, timeout and disconnect signals, configuration, and private/public route isolation. `pip check` passed in both environments.
- Native WASAPI format probes accepted 48 kHz mono on `Microphone Array (Realtek(R) Audio)` and 48 kHz stereo on `Speakers (Realtek(R) Audio)`. The checks queried formats without capturing or playing audio.
- The initial AirPods listing showed only WDM-KS driver rows. A CLI smoke check with a missing private device returned exit code 1.
- The user confirmed the AirPods worked in the Windows Sound test. With the AirPods connected, the project listed `Headset (AirPods Pro)` and `Headphones (AirPods Pro)` through WASAPI. Native format probes accepted 16 kHz mono capture and 48 kHz stereo playback.
- Audible capture and playback through the project, PC speaker playback, repeated Bluetooth transitions, and physical disconnection still require the user-run hardware check in [README.md](README.md).

## Pending stages and blocker

Stage 2 transcription and all later stages are pending. The gate is the user's confirmation that the three audio routes and the disconnection behavior work through the project on the physical setup.
