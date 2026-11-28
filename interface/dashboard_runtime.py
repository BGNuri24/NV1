"""Dashboard commands executed on the main thread of a separate process."""

from contextlib import ExitStack
from dataclasses import dataclass
from math import isfinite, log10
from queue import Empty
from threading import Event, Thread
from time import monotonic

from ai.reconstruction import OpenAIReconstructor, ReconstructionError
from ai.synthesis import OpenAISynthesizer, SynthesisError
from ai.transcription import OpenAITranscriber, TranscriptionError
from audio.devices import Device, list_devices
from audio.errors import AudioError
from audio.session import AudioSession, validate_record_seconds
from audio.vad import EnergyVad, SileroVad
from config import (
    VAD_MODEL, AudioSettings, GestureSettings, ListeningSettings, ReconstructionSettings, SynthesisSettings,
    TranscriptionSettings,
)
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State
from interface.gesture_controls import GestureControls, calibrate
from personalization.profile import ProfileError, ProfileStore
from personalization.retrieval import Personalization
from vision.camera import CameraError, LocalCamera
from vision.gestures import MAX_GAP, GestureTracker, Pose


@dataclass(frozen=True, slots=True)
class SessionOptions:
    audio: AudioSettings
    listening: ListeningSettings
    gestures: GestureSettings | None
    confirmation_seconds: float
    manual_seconds: float
    detector: str
    language: str | None
    voice: str | None
    voice_speed: float | None
    consent: tuple[bool, bool, bool]
    personalize: bool


def airpods_status(devices: list[Device]) -> str:
    earbuds = [device for device in devices if device.selectable and "airpods" in device.name.casefold()]
    if any(device.output_channels for device in earbuds):
        if any(device.input_channels for device in earbuds):
            return "AirPods input and output available"
        return "AirPods output available · input unavailable"
    if any(device.input_channels for device in earbuds):
        return "AirPods input available · output unavailable"
    return "AirPods unavailable in WASAPI"


def _cameras(stop) -> list[int]:
    try:
        import cv2
    except ImportError:
        raise CameraError("Install requirements-vision.txt to scan webcams.") from None
    cameras = []
    for index in range(5):
        if stop.is_set():
            break
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if capture.isOpened():
                cameras.append(index)
        finally:
            capture.release()
    return cameras


def _decide(workflow, controls, decisions, stop) -> None:
    """Resolve only commands attached to the currently pending preview."""
    while (token := workflow.pending_confirmation) is not None:
        if controls is not None:
            controls.arm(token)
        try:
            while not stop.is_set() and workflow.pending_confirmation == token:
                try:
                    requested, decision = decisions.get(timeout=0.025)
                except Empty:
                    event = controls.poll() if controls is not None else None
                    if event is None or not 0 <= monotonic() - event.observed_at <= MAX_GAP:
                        continue
                    requested, decision = event.confirmation, event.decision
                if requested == token:
                    if controls is not None:
                        controls.disarm()
                    if not stop.is_set():
                        workflow.decide(requested, decision)
                    break
        finally:
            if controls is not None:
                controls.disarm()


def _session(options: SessionOptions, manual: bool, decisions, events, stop, neutral: Pose | None) -> None:
    def notify(message: str) -> None:
        events.put(("notice", message))

    if not all(options.consent):
        raise ValueError("Enable all three cloud processing permissions in Devices to start.")
    asr, reconstruction, synthesis = options.consent
    asr_settings = TranscriptionSettings.load(language=options.language, cloud_consent=asr)
    if not asr_settings.api_key:
        raise ValueError("Set OPENAI_API_KEY in the local .env file to start a live session.")
    transcriber = OpenAITranscriber(asr_settings)
    reconstructor = OpenAIReconstructor(ReconstructionSettings.load(cloud_consent=reconstruction))
    synthesizer = OpenAISynthesizer(SynthesisSettings.load(
        voice=options.voice, speed=options.voice_speed, cloud_consent=synthesis,
    ))
    detector = None
    if not manual:
        if options.detector == "Silero":
            detector = SileroVad(VAD_MODEL, options.listening.threshold)
        else:
            detector = EnergyVad(options.listening.energy_floor)
    validate_record_seconds(options.manual_seconds)
    peak = 0.0
    peak_at = 0.0

    def meter(value: float) -> None:
        nonlocal peak, peak_at
        if isfinite(value):
            peak, peak_at = value, monotonic()

    audio = AudioSession(options.audio, meter=meter)
    audio.microphone()
    audio.output_routes()
    personal = Personalization(ProfileStore()) if options.personalize else None
    workflow = CommunicationWorkflow(
        audio, transcriber, reconstructor, synthesizer, confirmation_seconds=options.confirmation_seconds,
        personalization=personal, expose_details=True,
    )
    finished = Event()

    def observe() -> None:
        previous = None
        metering = False
        while not finished.is_set():
            view = workflow.view()
            if view != previous:
                events.put(("view", view))
                previous = view
            capturing = view.state in (State.LISTENING, State.RECORDING)
            if capturing or metering:
                level = peak if capturing and monotonic() - peak_at < 0.25 else 0.0
                events.put(("meter", level))
            metering = capturing
            finished.wait(0.05)

    with ExitStack() as stack:
        controls = None
        if options.gestures is not None and not stop.is_set():
            try:
                camera = stack.enter_context(LocalCamera(options.gestures))
                tracker = (calibrate(camera, stop=stop, notice=notify) if neutral is None
                           else GestureTracker(neutral, options.gestures.sensitivity))
                controls = GestureControls(camera, tracker, notice=notify)
                controls.disarm()
            except CameraError as exc:
                stack.close()
                notify(f"{exc} Manual confirmation is available.")
        observer = Thread(target=observe, name="dashboard-telemetry", daemon=True)
        observer.start()
        try:
            while not stop.is_set():
                if detector is None:
                    workflow.start(options.manual_seconds, stop)
                else:
                    workflow.start_listening(detector, options.listening, stop)
                _decide(workflow, controls, decisions, stop)
                view = workflow.view()
                events.put(("view", view))
                if view.message:
                    notify(view.message)
                if manual or view.state is State.ERROR or stop.wait(options.listening.resume_delay_seconds):
                    break
                workflow.acknowledge()
        finally:
            finished.set()
            observer.join()
            events.put(("view", workflow.view()))
            events.put(("meter", 0.0))


def worker(requests, decisions, events, stop) -> None:
    """Windowless process entry point. Audio and camera commands are serialized here."""
    calibrated: dict[GestureSettings, Pose] = {}
    while True:
        command, data = requests.get()
        if command == "quit":
            return
        try:
            if command == "devices":
                devices = [device for device in list_devices() if device.selectable]
                events.put(("devices", (devices, AudioSettings.load())))
            elif command == "cameras":
                events.put(("cameras", _cameras(stop)))
            elif command == "calibrate":
                events.put(("notice", "Opening camera for calibration…"))
                with LocalCamera(data) as camera:
                    tracker = calibrate(camera, stop=stop, notice=lambda message: events.put(("notice", message)))
                    calibrated[data] = tracker.neutral
            elif command == "tone":
                settings, route = data
                if not stop.is_set():
                    session = AudioSession(settings)
                    session.output_routes()
                    if route == "private":
                        session.test_private_output()
                    elif route == "public":
                        session.test_public_output()
                    events.put(("notice", "Test tone finished."))
            elif command == "mic_test":
                if not stop.is_set():
                    events.put(("notice", "Speak into the selected microphone for three seconds."))
                    clip = AudioSession(data).record_until(stop, 3)
                    if not stop.is_set():
                        peak = float(abs(clip.samples).max())
                        text = f"Microphone peak {20 * log10(peak):.0f} dBFS." if peak > 0 else "No signal in the test clip."
                        events.put(("notice", text))
            elif command in ("start", "manual"):
                _session(data, command == "manual", decisions, events, stop, calibrated.get(data.gestures))
            elif command == "profile_load":
                events.put(("profile", ProfileStore().read(detailed=True)))
            elif command == "profile_save":
                profile, expected = data
                ProfileStore().save(profile, expected=expected)
                events.put(("profile", profile))
                events.put(("notice", "Profile saved locally."))
            elif command == "profile_delete":
                ProfileStore().delete()
                events.put(("profile", None))
                events.put(("notice", "Local profile deleted."))
        except (AudioError, CameraError, ProfileError, ReconstructionError, SynthesisError, TranscriptionError, ValueError) as exc:
            events.put(("error", str(exc)))
        except Exception:
            events.put(("error", "The device or service stopped unexpectedly. Check the selected devices and retry."))
        finally:
            events.put(("finished", command))
