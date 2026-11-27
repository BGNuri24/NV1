"""Run Stage 1 hardware diagnostics with explicit audio routes."""

import argparse
import sys
from pathlib import Path
from time import sleep

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audio.devices import list_devices
from audio.errors import AudioError, AudioFormatError
from audio.session import AudioSession, validate_record_seconds
from audio.wav import read_wav, write_wav
from config import AudioSettings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Second Voice AI Stage 1 audio diagnostics")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List detected devices and supported directions.")

    private_tone = sub.add_parser("private-tone", help="Play a short tone through the private output.")
    private_tone.add_argument("--private", help="Exact private output name from list.")
    private_tone.add_argument("--public", help="Public output name for the distinct-endpoint check.")

    public_tone = sub.add_parser("public-tone", help="Play a short tone through the public output.")
    public_tone.add_argument("--public", help="Exact public output name from list.")
    public_tone.add_argument("--private", help="Private output name for the distinct-endpoint check.")

    wav = sub.add_parser("private-wav", help="Play a local mono or stereo WAV through the private output.")
    wav.add_argument("file", type=Path)
    wav.add_argument("--private", help="Exact private output name from list.")
    wav.add_argument("--public", help="Public output name for the distinct-endpoint check.")

    roundtrip = sub.add_parser("roundtrip", help="Record a phrase, release the mic and play it privately.")
    roundtrip.add_argument("--input", help="Exact microphone name from list.")
    roundtrip.add_argument("--private", help="Exact private output name from list.")
    roundtrip.add_argument("--public", help="Public output name for the distinct-endpoint check.")
    roundtrip.add_argument("--seconds", type=float, default=3.0, help="Seconds to record (default 3).")
    roundtrip.add_argument("--repeat", type=int, default=1, help="Record/play cycles (default 1).")
    roundtrip.add_argument("--sample-rate", type=int, help="Preferred capture rate in Hz (default 16000).")
    roundtrip.add_argument(
        "--settle-seconds", type=float, help="Delay after closing the microphone (default 0.8)."
    )
    roundtrip.add_argument("--save", type=Path, help="Optionally export a single recording as a new WAV.")
    return parser


def _show_devices() -> None:
    devices = list_devices()
    if not devices:
        print("PortAudio found no audio devices. Run this from an interactive Windows session.")
        return
    print("Copy the exact Name from a selectable row.")
    print(f"{'Index':>5}  {'In':>3}  {'Out':>3}  {'Rate (Hz)':>9}  {'Host API':<24}  Name")
    for device in devices:
        marker = "" if device.selectable else " [listed only]"
        name = device.name.replace("\r", "\\r").replace("\n", "\\n")
        print(
            f"{device.index:>5}  {device.input_channels:>3}  {device.output_channels:>3}  "
            f"{device.default_sample_rate:>9}  {device.host_api:<24}  {name}{marker}"
        )


def _roundtrip(session: AudioSession, args: argparse.Namespace) -> None:
    validate_record_seconds(args.seconds)
    if args.repeat < 1 or (args.save is not None and args.repeat != 1):
        raise ValueError("Use a positive repeat count. --save requires a single cycle.")
    if args.save is not None and args.save.suffix.casefold() != ".wav":
        raise AudioFormatError("Use a .wav extension for recording export.")
    print(f"Microphone: {session.microphone().label}")
    print(f"Private output: {session.private_output().label}")
    for cycle in range(1, args.repeat + 1):
        print(f"Cycle {cycle}/{args.repeat}. Speak in one second.", flush=True)
        sleep(1)
        print(f"Recording for {args.seconds:g} s. Speak now.", flush=True)
        clip = session.record(args.seconds)
        peak = float(np.max(np.abs(clip.samples)))
        print(f"Captured {len(clip.samples)} mono frames at {clip.sample_rate} Hz (peak {peak:.3f}).")
        if peak < 0.001:
            print("Signal is very quiet. Check the selected microphone, mute and input level.")
        print("Playing to the selected private endpoint.", flush=True)
        session.play_private(clip)
        if args.save is not None:
            write_wav(args.save, clip)
            print(f"Saved {args.save}")
    print("Streams completed. Verify the playback location and audibility by listening.")


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "list":
            _show_devices()
            return 0

        session = AudioSession(
            AudioSettings.load(
                microphone=getattr(args, "input", None),
                private_output=getattr(args, "private", None),
                public_output=getattr(args, "public", None),
                sample_rate=getattr(args, "sample_rate", None),
                settle_seconds=getattr(args, "settle_seconds", None),
            )
        )
        if args.command == "roundtrip":
            _roundtrip(session, args)
            return 0

        if args.command == "public-tone":
            print(f"Testing public output: {session.public_output().label}", flush=True)
            session.test_public_output()
        else:
            print(f"Testing private output: {session.private_output().label}", flush=True)
            if args.command == "private-tone":
                session.test_private_output()
            else:
                session.play_private(read_wav(args.file))
        print("Playback stream completed. Verify location and audibility by listening.")
        return 0
    except (AudioError, ValueError) as exc:
        print(f"Audio diagnostic failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Audio diagnostic interrupted.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
