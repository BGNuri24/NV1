"""Windows keyboard interface for the confirmed-speech prototype."""

import argparse
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from itertools import count
from threading import Event, Thread
from time import monotonic, sleep

from ai.reconstruction import OpenAIReconstructor, ReconstructionError
from ai.synthesis import OpenAISynthesizer, SynthesisError
from ai.transcription import OpenAITranscriber, TranscriptionError
from audio.errors import AudioError
from audio.session import AudioSession, validate_record_seconds
from config import AudioSettings, GestureSettings, ReconstructionSettings, SynthesisSettings, TranscriptionSettings
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State
from interface.gesture_controls import GestureControls, GestureDecision, calibrate
from vision.camera import CameraError, LocalCamera, add_camera_options
from vision.gestures import MAX_GAP

_ESCAPE = "\x1b"
_KEY_POLL_SECONDS = 0.03


class WindowsKeyboard:
    def __init__(self) -> None:
        if sys.platform != "win32" or not sys.stdin.isatty() or not sys.stdout.isatty():
            raise ValueError("Run the prototype in an interactive Windows terminal.")
        import msvcrt

        self._console = msvcrt

    def _key(self) -> str | None:
        if not self._console.kbhit():
            return None
        key = self._console.getwch()
        if key in ("\x00", "\xe0"):
            self._console.getwch()  # Consume the scan code of a function or navigation key.
            return ""
        return key

    def _drain(self, stop: Event) -> None:
        while (key := self._key()) is not None:
            if key == _ESCAPE:
                stop.set()

    @contextmanager
    def during_operation(self, stop: Event):
        """Drop buffered commands during work. Only Escape can affect the active attempt."""
        done = Event()

        def poll() -> None:
            while not done.is_set():
                self._drain(stop)
                done.wait(_KEY_POLL_SECONDS)

        self._drain(stop)
        reader = Thread(target=poll, name="cancel-key")
        reader.start()
        try:
            yield
        finally:
            done.set()
            reader.join()
            self._drain(stop)

    def read_command(
        self, prompt: str, *, expires_at: float | None = None,
        poll_gesture: Callable[[], GestureDecision | None] | None = None,
    ) -> str | GestureDecision | None:
        print(prompt, end="", flush=True)
        command: list[str] = []
        while expires_at is None or monotonic() < expires_at:
            key = self._key()
            if key is None:
                if poll_gesture is not None and not command:
                    event = poll_gesture()
                    if event is not None:
                        print()
                        return event
                sleep(_KEY_POLL_SECONDS)
            elif key in ("\r", "\n", _ESCAPE):
                print()
                return _ESCAPE if key == _ESCAPE else "".join(command).strip().casefold()
            elif key == "\b" and command:
                command.pop()
                print("\b \b", end="", flush=True)
            elif key and key.isascii() and key.isprintable() and len(command) < 24:
                command.append(key)
                print(key, end="", flush=True)
        print()
        return None


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NV1 speech with keyboard or webcam confirmation")
    add_camera_options(parser)
    parser.add_argument("--input", help="Exact WASAPI microphone name.")
    parser.add_argument("--private", help="Exact WASAPI AirPods output name.")
    parser.add_argument("--public", help="Exact WASAPI computer speaker name.")
    parser.add_argument("--seconds", type=float, default=5, help="Recording duration in seconds (default 5).")
    parser.add_argument("--confirm-seconds", type=float, default=30, help="Decision window in seconds (default 30).")
    parser.add_argument("--language", help="Transcription language, such as en or auto.")
    parser.add_argument("--tts-model", help="OpenAI Realtime model for speech synthesis.")
    parser.add_argument("--tts-voice", help="Built-in OpenAI synthetic voice.")
    parser.add_argument("--tts-speed", type=float, help="Synthetic voice speed from 0.25 to 1.5.")
    parser.add_argument("--tts-timeout", type=float, help="Synthesis timeout in seconds.")
    parser.add_argument(
        "--cloud-consent", action="store_true", default=None, help="Consent to uploading recordings for transcription."
    )
    parser.add_argument(
        "--reconstruction-consent", action="store_true", default=None, help="Consent to sending transcripts for reconstruction."
    )
    parser.add_argument(
        "--tts-consent", action="store_true", default=None, help="Consent to sending candidate sentences for synthesis."
    )
    return parser


def _read_choice(keyboard: WindowsKeyboard, confirmation: Confirmation, challenge: int,
                 gestures: GestureControls | None) -> str | GestureDecision | None:
    prompt = f"Private preview finished. Y {challenge} to speak, N {challenge} to reject, then Enter: "
    if gestures is not None and not gestures.failed:
        gestures.arm(confirmation)
        print("Face forward briefly, then nod to speak or shake your head to reject.")
    try:
        while True:
            choice = keyboard.read_command(prompt, expires_at=confirmation.expires_at,
                                           poll_gesture=gestures.poll if gestures is not None else None)
            if isinstance(choice, GestureDecision):
                if choice.confirmation == confirmation and 0 <= monotonic() - choice.observed_at <= MAX_GAP:
                    return choice
            elif choice in (None, _ESCAPE, f"y {challenge}", f"n {challenge}"):
                return choice
            else:
                print("Use the code shown for this preview, or press Escape to cancel.")
    finally:
        if gestures is not None:
            gestures.disarm()


def _run(workflow: CommunicationWorkflow, keyboard: WindowsKeyboard, seconds: float,
         gestures: GestureControls | None = None) -> int:
    challenges = count(1)
    print("NV1 uses an AI-generated voice. Tell anyone who will hear the computer speakers.")
    print("Press Escape to cancel an attempt. Use Ctrl+C to exit at any time.")
    while True:
        command = keyboard.read_command("Enter to record, or Q then Enter to quit: ")
        if command == "q":
            return 0
        if command != "":
            continue
        stop = Event()
        print(f"Recording for {seconds:g} s, then preparing a private preview.", flush=True)
        with keyboard.during_operation(stop):
            workflow.start(seconds, stop)

        while (confirmation := workflow.pending_confirmation) is not None:
            challenge = next(challenges)
            choice = _read_choice(keyboard, confirmation, challenge, gestures)
            if choice is None:
                continue  # The gate expires the candidate on the next pending_confirmation check.
            if choice == _ESCAPE:
                workflow.cancel(confirmation.attempt_id)
            else:
                with keyboard.during_operation(stop):
                    if isinstance(choice, GestureDecision):
                        if 0 <= monotonic() - choice.observed_at <= MAX_GAP:
                            workflow.decide(choice.confirmation, choice.decision)
                    else:
                        decision = Decision.CONFIRM if choice.startswith("y ") else Decision.REJECT
                        workflow.decide(confirmation, decision)

        if workflow.state is State.CLARIFICATION_REQUIRED:
            print(f"Clarification needed: {workflow.message!r}")
        elif workflow.message:
            print(workflow.message)
        workflow.acknowledge()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        validate_record_seconds(args.seconds)
        transcriber = OpenAITranscriber(TranscriptionSettings.load(
            language=args.language, cloud_consent=args.cloud_consent,
        ))
        reconstructor = OpenAIReconstructor(ReconstructionSettings.load(cloud_consent=args.reconstruction_consent))
        synthesizer = OpenAISynthesizer(SynthesisSettings.load(
            model=args.tts_model, voice=args.tts_voice, speed=args.tts_speed,
            timeout_seconds=args.tts_timeout, cloud_consent=args.tts_consent,
        ))
        audio = AudioSession(AudioSettings.load(
            microphone=args.input, private_output=args.private, public_output=args.public,
        ))
        workflow = CommunicationWorkflow(
            audio, transcriber, reconstructor, synthesizer, confirmation_seconds=args.confirm_seconds,
        )
        keyboard = WindowsKeyboard()
        print(f"Microphone: {audio.microphone().label}")
        routes = audio.output_routes()
        print(f"Private AirPods output: {routes.private.label}")
        print(f"Public speaker output: {routes.public.label}")
        with ExitStack() as resources:
            controls = None
            if args.camera is not None:
                settings = GestureSettings(args.camera, args.face_model, args.gesture_sensitivity)
                try:
                    camera = resources.enter_context(LocalCamera(settings))
                    controls = GestureControls(camera, calibrate(camera))
                    controls.disarm()
                except CameraError as exc:
                    resources.close()
                    print(f"{exc} Continuing with keyboard controls.")
            return _run(workflow, keyboard, args.seconds, controls)
    except (AudioError, TranscriptionError, ReconstructionError, SynthesisError, ValueError) as exc:
        print(f"NV1 could not start: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nNV1 exited.")
        return 130
