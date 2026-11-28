"""Windows keyboard interface for the confirmed-speech prototype."""

import argparse
import sys
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from itertools import count
from pathlib import Path
from threading import Event, Thread
from time import monotonic, sleep

from ai.reconstruction import OpenAIReconstructor, ReconstructionError
from ai.synthesis import OpenAISynthesizer, SynthesisError
from ai.transcription import OpenAITranscriber, TranscriptionError
from audio.errors import AudioError
from audio.session import AudioSession, validate_record_seconds
from audio.vad import EnergyVad, SileroVad, VoiceDetector
from config import (
    VAD_MODEL, AudioSettings, GestureSettings, ListeningSettings, ReconstructionSettings,
    SynthesisSettings, TranscriptionSettings,
)
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State
from interface.gesture_controls import GestureControls, GestureDecision, calibrate
from personalization.profile import Profile, ProfileError, ProfileStore
from personalization.retrieval import Personalization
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
    parser.set_defaults(gesture_sensitivity=None)
    parser.add_argument("--personalize", action="store_true", help="Use the enabled local profile for this run.")
    parser.add_argument("--input", help="Exact WASAPI microphone name.")
    parser.add_argument("--private", help="Exact WASAPI AirPods output name.")
    parser.add_argument("--public", help="Exact WASAPI computer speaker name.")
    parser.add_argument("--seconds", type=float, default=5, help="Recording duration in seconds (default 5).")
    defaults = ListeningSettings()
    parser.add_argument("--vad", choices=("silero", "energy"), default="silero", help="Local speech detector.")
    parser.add_argument("--vad-model", type=Path, default=VAD_MODEL, help="Path to the local Silero ONNX model.")
    parser.add_argument("--silence-seconds", type=float, help="Pause that ends speech (default 2.5 s).")
    parser.add_argument("--min-speech-seconds", type=float, default=defaults.min_speech_seconds, help="Speech to trigger recording.")
    parser.add_argument("--pre-roll-seconds", type=float, default=defaults.pre_roll_seconds, help="Audio to keep before speech.")
    parser.add_argument("--mic-gain", type=float, help="Capture gain for automatic listening (default 1.0).")
    parser.add_argument("--max-utterance-seconds", type=float, default=defaults.max_seconds, help="Automatic clip duration limit.")
    parser.add_argument("--speech-threshold", type=float, default=defaults.threshold, help="Silero score threshold.")
    parser.add_argument("--energy-floor", type=float, default=defaults.energy_floor, help="Minimum RMS for the energy detector.")
    parser.add_argument("--resume-delay-seconds", type=float, default=defaults.resume_delay_seconds, help="Pause before reopening the mic.")
    parser.add_argument("--confirm-seconds", type=float, help="Decision window in seconds (default 30).")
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


def _run(
    workflow: CommunicationWorkflow, keyboard: WindowsKeyboard, seconds: float,
    gestures: GestureControls | None = None, *,
    listening: ListeningSettings = ListeningSettings(),
    make_detector: Callable[[], VoiceDetector] | None = None,
) -> int:
    challenges = count(1)
    detector = None
    resume = False
    print("NV1 uses an AI-generated voice. Tell anyone who will hear the computer speakers.")
    print("Press Escape to cancel an attempt. Use Ctrl+C to exit at any time.")
    while True:
        if detector is None:
            prompt = "Enter to record, or Q then Enter to quit: "
            if make_detector is not None:
                prompt = "Microphone off. A then Enter to start listening, Enter to record manually, or Q then Enter to quit: "
            command = keyboard.read_command(prompt)
            if command == "q":
                return 0
            if command == "a" and make_detector is not None:
                try:
                    detector = make_detector()
                except AudioError as exc:
                    print(exc)
                    continue
                resume = False
                print("Listening session enabled. The microphone may capture nearby people. Press Escape to stop.")
            elif command != "":
                continue
        stop = Event()
        with keyboard.during_operation(stop):
            if detector is None:
                print(f"Recording for {seconds:g} s, then preparing a private preview.", flush=True)
                workflow.start(seconds, stop)
            else:
                if resume:
                    stop.wait(listening.resume_delay_seconds)
                if not stop.is_set():
                    print("Listening for speech. Escape stops listening.", flush=True)
                    workflow.start_listening(detector, listening, stop)

        while (confirmation := workflow.pending_confirmation) is not None:
            challenge = next(challenges)
            choice = _read_choice(keyboard, confirmation, challenge, gestures)
            if choice is None:
                continue  # The gate expires the candidate on the next pending_confirmation check.
            if choice == _ESCAPE:
                stop.set()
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
        if detector is not None and (stop.is_set() or workflow.state is State.ERROR):
            detector.reset()
            detector = None
            print("Listening stopped. Microphone off.")
        resume = detector is not None
        workflow.acknowledge()


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        personalization = None
        preferences = Profile()
        if args.personalize:
            store = ProfileStore()
            try:
                profile = store.read()
            except ProfileError as exc:
                print(exc, file=sys.stderr)
                profile = None
            if profile is not None and profile.enabled:
                preferences = profile
                personalization = Personalization(store)
                print("Personalization active for this run. Local profile permissions govern learning and sharing.")
            else:
                print("Personalization off. Use profile init and profile enable to configure it.")

        accessibility = preferences.accessibility
        silence = args.silence_seconds if args.silence_seconds is not None else accessibility.silence_seconds
        gain = args.mic_gain if args.mic_gain is not None else accessibility.mic_gain
        confirmation = args.confirm_seconds if args.confirm_seconds is not None else accessibility.confirmation_seconds
        sensitivity = args.gesture_sensitivity if args.gesture_sensitivity is not None else accessibility.gesture_sensitivity
        defaults = ListeningSettings()
        validate_record_seconds(args.seconds)
        listening = ListeningSettings(
            silence_seconds=silence if silence is not None else defaults.silence_seconds,
            min_speech_seconds=args.min_speech_seconds, pre_roll_seconds=args.pre_roll_seconds,
            gain=gain if gain is not None else defaults.gain, max_seconds=args.max_utterance_seconds,
            threshold=args.speech_threshold, energy_floor=args.energy_floor, resume_delay_seconds=args.resume_delay_seconds,
        )

        def make_detector() -> VoiceDetector:
            if args.vad == "energy":
                return EnergyVad(listening.energy_floor)
            return SileroVad(args.vad_model, listening.threshold)

        transcriber = OpenAITranscriber(TranscriptionSettings.load(
            language=args.language if args.language is not None else preferences.preferred_language,
            cloud_consent=args.cloud_consent,
        ))
        reconstructor = OpenAIReconstructor(ReconstructionSettings.load(cloud_consent=args.reconstruction_consent))
        synthesizer = OpenAISynthesizer(SynthesisSettings.load(
            model=args.tts_model, voice=args.tts_voice if args.tts_voice is not None else preferences.voice,
            speed=args.tts_speed if args.tts_speed is not None else preferences.voice_speed,
            timeout_seconds=args.tts_timeout, cloud_consent=args.tts_consent,
        ))
        audio = AudioSession(AudioSettings.load(
            microphone=args.input, private_output=args.private, public_output=args.public,
        ))
        workflow = CommunicationWorkflow(
            audio, transcriber, reconstructor, synthesizer,
            confirmation_seconds=confirmation if confirmation is not None else 30, personalization=personalization,
        )
        keyboard = WindowsKeyboard()
        print(f"Microphone: {audio.microphone().label}")
        routes = audio.output_routes()
        print(f"Private AirPods output: {routes.private.label}")
        print(f"Public speaker output: {routes.public.label}")
        with ExitStack() as resources:
            controls = None
            if args.camera is not None:
                settings = GestureSettings(args.camera, args.face_model, sensitivity if sensitivity is not None else 1.0)
                try:
                    camera = resources.enter_context(LocalCamera(settings))
                    controls = GestureControls(camera, calibrate(camera))
                    controls.disarm()
                except CameraError as exc:
                    resources.close()
                    print(f"{exc} Continuing with keyboard controls.")
            return _run(workflow, keyboard, args.seconds, controls, listening=listening, make_detector=make_detector)
    except (AudioError, TranscriptionError, ReconstructionError, SynthesisError, ValueError) as exc:
        print(f"NV1 could not start: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nNV1 exited.")
        return 130
