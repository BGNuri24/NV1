"""Run Stage 3 diagnostics with microphone, WAV, or typed input."""

import argparse
import sys
from pathlib import Path
from time import perf_counter

from pydantic import ValidationError

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.reconstruction import OpenAIReconstructor, ReconstructionError, ReconstructionInput
from ai.transcription import Transcript, TranscriptionError, create_transcriber
from audio.errors import AudioError
from audio.session import AudioSession, validate_record_seconds
from audio.wav import read_wav
from config import AudioSettings, ReconstructionSettings, TranscriptionSettings


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="NV1 Stage 3 speech reconstruction diagnostics")
    commands = parser.add_subparsers(dest="command", required=True)

    reconstruction = argparse.ArgumentParser(add_help=False)
    reconstruction.add_argument("--model", help="OpenAI reconstruction model with Structured Outputs.")
    reconstruction.add_argument("--timeout", type=float, help="Reconstruction timeout in seconds.")
    reconstruction.add_argument(
        "--reconstruction-consent", action="store_true", default=None,
        help="Consent to sending transcripts and any supplied context to OpenAI for reconstruction.",
    )

    audio = argparse.ArgumentParser(add_help=False)
    audio.add_argument("--language", help="Transcription language code such as en, or auto.")
    audio.add_argument("--transcription-model", help="Override the configured speech-to-text model.")
    audio.add_argument("--transcription-timeout", type=float, help="Transcription timeout in seconds.")
    audio.add_argument(
        "--cloud-consent", action="store_true", default=None,
        help="Consent to uploading recordings to OpenAI for transcription.",
    )

    live = commands.add_parser("live", parents=[reconstruction, audio], help="Record from a selected microphone.")
    live.add_argument("--input", help="Exact WASAPI microphone name from the Stage 1 list command.")
    live.add_argument("--seconds", type=float, default=5.0, help="Seconds to record after Enter (default 5).")
    live.add_argument("--repeat", type=int, default=1, help="Number of recording cycles (default 1).")

    file = commands.add_parser("file", parents=[reconstruction, audio], help="Use an existing mono or stereo WAV.")
    file.add_argument("path", type=Path)

    commands.add_parser("text", parents=[reconstruction], help="Type one transcript without capturing audio.")
    return parser.parse_args(argv)


def _show_reconstruction(reconstructor: OpenAIReconstructor, utterance: ReconstructionInput) -> None:
    print(f"Original transcript: {utterance.original_transcript!r}", flush=True)
    started = perf_counter()
    result = reconstructor.reconstruct(utterance)
    latency = perf_counter() - started
    print(f"Reconstruction latency: {latency:.3f} s", flush=True)
    for suggestion in result.suggestions:
        print(f"Possible interpretation (unconfirmed) [{suggestion.id}]: {suggestion.proposed_sentence!r}")
    if result.clarification_required:
        print(f"Clarification needed: {result.clarification_question!r}")


def _handle_transcript(reconstructor: OpenAIReconstructor, transcript: Transcript) -> None:
    latency = transcript.latency_seconds
    timing = f"{latency:.3f} s" if latency is not None else "no request"
    print(f"Transcription status: {transcript.status} (transcription latency: {timing})")
    if transcript.status != "transcribed" or transcript.simulated or not transcript.has_text:
        print("No recognized speech to reconstruct.")
        return
    _show_reconstruction(
        reconstructor, ReconstructionInput(original_transcript=transcript.text, language=transcript.language)
    )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        reconstructor = OpenAIReconstructor(
            ReconstructionSettings.load(
                model=args.model, timeout_seconds=args.timeout, cloud_consent=args.reconstruction_consent
            )
        )
        if args.command == "text":
            _show_reconstruction(reconstructor, ReconstructionInput(original_transcript=input("Transcript: ")))
            return 0

        transcriber = create_transcriber(
            TranscriptionSettings.load(
                model=args.transcription_model, language=args.language,
                timeout_seconds=args.transcription_timeout, cloud_consent=args.cloud_consent,
            )
        )
        if args.command == "file":
            _handle_transcript(reconstructor, transcriber.transcribe(read_wav(args.path)))
            return 0

        validate_record_seconds(args.seconds)
        if args.repeat < 1:
            raise ValueError("Use a positive repeat count.")
        session = AudioSession(AudioSettings.load(microphone=args.input))
        print(f"Microphone: {session.microphone().label}")
        for cycle in range(1, args.repeat + 1):
            input(f"Cycle {cycle}/{args.repeat}. Press Enter to record (Ctrl+C quits). ")
            print(f"Recording for {args.seconds:g} s. Speak now.", flush=True)
            clip = session.record(args.seconds)
            _handle_transcript(reconstructor, transcriber.transcribe(clip))
        return 0
    except EOFError:
        print("Reconstruction diagnostic needs a terminal for keyboard input.", file=sys.stderr)
        return 1
    except ValidationError:
        print("Reconstruction input did not meet the expected format or length.", file=sys.stderr)
        return 1
    except (AudioError, TranscriptionError, ReconstructionError, ValueError) as exc:
        print(f"Reconstruction diagnostic failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Reconstruction diagnostic interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
