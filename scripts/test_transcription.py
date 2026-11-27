"""Stage 2 diagnostic: record through the selected microphone and print the returned transcription."""

import argparse
import sys
from pathlib import Path
from threading import Event, Thread

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.transcription import SETUP_INSTRUCTIONS, Transcriber, Transcript, TranscriptionError, create_transcriber
from audio.errors import AudioError, AudioFormatError
from audio.session import MAX_RECORD_SECONDS, AudioSession, validate_record_seconds
from audio.wav import AudioClip, read_wav, write_wav
from config import AudioSettings, TranscriptionSettings


def _add_transcription_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--language", help="ISO-639-1 code such as en, or auto (default: SECOND_VOICE_LANGUAGE).")
    parser.add_argument("--model", help="Transcription model (default: SECOND_VOICE_TRANSCRIPTION_MODEL).")
    parser.add_argument("--timeout", type=float, help="API timeout in seconds (default 30).")
    parser.add_argument(
        "--cloud-consent", action="store_true", default=None,
        help="Consent to uploading this session's recordings to OpenAI for transcription.",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Second Voice AI Stage 2 transcription diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)

    live = sub.add_parser("live", help="Record with Enter to start and stop, then show the transcription.")
    live.add_argument("--input", help="Exact microphone name from the Stage 1 list command.")
    live.add_argument(
        "--seconds", type=float,
        help="Record a fixed duration instead of using Enter to stop (start still waits for Enter).",
    )
    live.add_argument(
        "--max-seconds", type=float, default=MAX_RECORD_SECONDS,
        help=f"Automatic stop for manual recordings (default {MAX_RECORD_SECONDS}).",
    )
    live.add_argument("--repeat", type=int, default=1, help="Record/transcribe cycles (default 1).")
    live.add_argument("--sample-rate", type=int, help="Preferred capture rate in Hz (default 16000).")
    live.add_argument("--settle-seconds", type=float, help="Delay after closing the microphone (default 0.8).")
    live.add_argument("--save", type=Path, help="Optionally export a single recording as a new WAV.")
    _add_transcription_options(live)

    file = sub.add_parser("file", help="Transcribe an existing mono or stereo WAV file.")
    file.add_argument("path", type=Path)
    _add_transcription_options(file)
    return parser


def _record_manually(session: AudioSession, max_seconds: float) -> AudioClip:
    # The stream must stay on the main thread: on the test PC, WASAPI streams opened from a
    # worker thread failed to start (PortAudio host error -9999). Only the Enter wait runs in the background.
    stop = Event()

    def wait_for_enter() -> None:
        try:
            input()
        except (EOFError, OSError):
            pass
        finally:
            stop.set()

    waiter = Thread(target=wait_for_enter, name="stop-key", daemon=True)
    waiter.start()
    print(f"Recording. Speak now, then press Enter to stop (automatic stop after {max_seconds:g} s).", flush=True)
    clip = session.record_until(stop, max_seconds)
    if not stop.is_set():
        print(f"Reached the {max_seconds:g} s limit. Press Enter to continue.", flush=True)
        waiter.join()  # Consume the pending Enter so it does not start the next cycle.
    return clip


def _show(transcript: Transcript) -> None:
    if transcript.simulated:
        print("SIMULATED RESULT: no API key is configured, so nothing was transcribed.")
    if transcript.status == "transcribed":
        print(f'Transcript: "{transcript.text}"')
    else:
        print(f"Transcript: (none) [{transcript.status}] {transcript.detail}".rstrip())
    latency = "not requested" if transcript.latency_seconds is None else f"{transcript.latency_seconds:.2f} s"
    print(
        f"Status: {transcript.status} | provider {transcript.provider} ({transcript.model}) | "
        f"language {transcript.language or 'auto'} | audio {transcript.audio_seconds:.2f} s | "
        f"API latency {latency}",
        flush=True,
    )


def _describe(clip: AudioClip) -> None:
    peak = float(np.max(np.abs(clip.samples)))
    print(f"Captured {clip.duration:.2f} s at {clip.sample_rate} Hz (peak {peak:.3f}).", flush=True)


def _live(session: AudioSession, transcriber: Transcriber, args: argparse.Namespace) -> None:
    validate_record_seconds(args.max_seconds)
    if args.seconds is not None:
        validate_record_seconds(args.seconds)
    if args.repeat < 1 or (args.save is not None and args.repeat != 1):
        raise ValueError("Use a positive repeat count. --save requires a single cycle.")
    if args.save is not None and args.save.suffix.casefold() != ".wav":
        raise AudioFormatError("Use a .wav extension for recording export.")
    print(f"Microphone: {session.microphone().label}")
    for cycle in range(1, args.repeat + 1):
        input(f"Cycle {cycle}/{args.repeat}. Press Enter to start recording (Ctrl+C quits). ")
        if args.seconds is not None:
            print(f"Recording for {args.seconds:g} s. Speak now.", flush=True)
            clip = session.record(args.seconds)
        else:
            clip = _record_manually(session, args.max_seconds)
        _describe(clip)
        if args.save is not None:
            write_wav(args.save, clip)
            print(f"Saved {args.save}")
        print("Transcribing...", flush=True)
        _show(transcriber.transcribe(clip))


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        transcriber = create_transcriber(
            TranscriptionSettings.load(
                model=args.model, language=args.language,
                timeout_seconds=args.timeout, cloud_consent=args.cloud_consent,
            )
        )
        if transcriber.provider == "mock":
            print("No OPENAI_API_KEY found. Using the mock service; results are simulated.")
            print(SETUP_INSTRUCTIONS, flush=True)
        if args.command == "file":
            clip = read_wav(args.path)
            _describe(clip)
            _show(transcriber.transcribe(clip))
            return 0

        session = AudioSession(
            AudioSettings.load(
                microphone=args.input, sample_rate=args.sample_rate, settle_seconds=args.settle_seconds,
            )
        )
        _live(session, transcriber, args)
        return 0
    except EOFError:
        print("Transcription diagnostic needs an interactive terminal for Enter controls.", file=sys.stderr)
        return 1
    except (AudioError, TranscriptionError, ValueError) as exc:
        print(f"Transcription diagnostic failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Transcription diagnostic interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
