"""Dashboard commands executed on the main thread of a separate process."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass, replace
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
    VAD_MODEL, AudioSettings, GestureSettings, ListeningSettings, MotionSettings, OfflineSettings,
    ReconstructionSettings, SynthesisSettings, TranscriptionSettings,
)
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State, StemMode
from interface.gesture_controls import GestureControls, calibrate
from interface.stem_controls import StemPress
from personalization.profile import ProfileError, ProfileStore
from personalization.retrieval import Personalization
from vision.airpods_motion import AirPodsMotion
from vision.camera import CameraError, LocalCamera
from vision.gestures import MAX_GAP, GestureTracker, Pose

BUTTONS_LABEL = "Offline test · decide with the Confirm and Reject buttons"
MOTION_LABEL = "Offline test · decide with an AirPods nod or shake"
STEM_LABEL = "Offline test · AirPods stem presses or buttons"
STEM_SCAN_LABEL = "Offline test · AirPods single-press scan or buttons"
STEM_REVIEW_LABEL = "Offline test · AirPods sequential review or buttons"
STEM_SCAN_SECONDS = 6.0
# Keep the recognition and reconstruction models across voice changes.
_local_providers: dict[OfflineSettings, tuple] = {}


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
    offline: bool = False
    motion: MotionSettings | None = None
    stem: StemMode | None = None


def _local(settings: OfflineSettings) -> tuple:
    """Build the offline transcriber, reconstructor and synthesizer. Imports stay lazy for cloud users."""
    from ai.local_synthesis import offline_synthesizer

    model_settings = replace(settings, voice=None, voice_speed=1.0)
    if model_settings not in _local_providers:
        from ai.local_reconstruction import LocalLlamaReconstructor
        from ai.local_transcription import LocalWhisperTranscriber

        transcriber = LocalWhisperTranscriber(model_settings)
        reconstructor = LocalLlamaReconstructor(model_settings)
        # The microphone can open before the models are needed for the first utterance.
        _local_providers[model_settings] = transcriber, reconstructor
    return (*_local_providers[model_settings], offline_synthesizer(settings.voice, settings.voice_speed))


def _providers(options: "SessionOptions") -> tuple:
    if options.offline:
        settings = OfflineSettings.load()
        speed = options.voice_speed if options.voice_speed is not None else 1.0
        return _local(replace(settings, voice=options.voice or settings.voice, voice_speed=speed))
    if not all(options.consent):
        raise ValueError("Enable all three cloud processing permissions in Devices to start.")
    asr, reconstruction, synthesis = options.consent
    asr_settings = TranscriptionSettings.load(language=options.language, cloud_consent=asr)
    if not asr_settings.api_key:
        raise ValueError("Set OPENAI_API_KEY in the local .env file to start a live session.")
    return (
        OpenAITranscriber(asr_settings),
        OpenAIReconstructor(ReconstructionSettings.load(cloud_consent=reconstruction)),
        OpenAISynthesizer(SynthesisSettings.load(
            voice=options.voice, speed=options.voice_speed, cloud_consent=synthesis,
        )),
    )


def _speak_privately(audio: AudioSession, synthesizer, text: str, stop) -> None:
    """Read a prompt in the earbuds only. It never creates a confirmation, so it can never reach the speakers."""
    if stop.is_set() or not text:
        return
    clip = synthesizer.synthesize(text, stop)
    audio.play_preview(audio.output_routes(), clip, stop)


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


def _decide(workflow, controls, decisions, stop, *, stem_mode: StemMode | None = None) -> None:
    """Resolve only commands attached to the currently pending preview."""
    while (token := workflow.pending_confirmation) is not None:
        scan_unselected = stem_mode is StemMode.SCAN and workflow.view().stem_confirmation_option is None
        if scan_unselected:
            scan_until = min(monotonic() + STEM_SCAN_SECONDS, token.expires_at - 0.05)
        if controls is not None:
            controls.arm(token)
        try:
            while not stop.is_set() and workflow.pending_confirmation == token:
                if scan_unselected and monotonic() >= scan_until:
                    workflow.advance_scan(token)
                    break
                try:
                    requested, decision = decisions.get(timeout=0.025)
                except Empty:
                    event = controls.poll() if controls is not None else None
                    if event is None or not 0 <= monotonic() - event.observed_at <= MAX_GAP:
                        continue
                    requested, decision = event.confirmation, event.decision
                if requested == token:
                    by_stem = isinstance(decision, StemPress)
                    if by_stem and stem_mode is StemMode.REVIEW:
                        if decision.option not in (0, 1):
                            continue
                        decision = (Decision.REJECT, Decision.CONFIRM)[decision.option]
                    elif by_stem:
                        view = workflow.view()
                        if stem_mode is None:
                            continue
                        selected = view.stem_confirmation_option
                        if stem_mode is StemMode.SCAN and decision.option != 0:
                            continue
                        option = view.active_option if stem_mode is StemMode.SCAN else decision.option
                        if option not in view.available_options:
                            continue
                        decision = Decision.CONFIRM if option == selected else option
                    elif stem_mode is StemMode.REVIEW and type(decision) is int:
                        continue
                    if controls is not None:
                        controls.disarm()
                    if not stop.is_set():
                        if type(decision) is int:
                            workflow.select_option(requested, decision, by_stem=by_stem)
                        else:
                            workflow.decide(requested, decision)
                    break
        finally:
            if controls is not None:
                controls.disarm()


def _calibrate_motion(motion, stop, notify) -> GestureControls | None:
    try:
        tracker = calibrate(motion, stop=stop, notice=notify,
                            prompt="Look straight ahead and hold your head still for one second.")
    except CameraError as exc:
        motion.collect(False)
        if not stop.is_set():
            notify(f"{exc} Use the Confirm and Reject buttons.")
        return None
    controls = GestureControls(motion, tracker, notice=notify)
    controls.disarm()
    return controls


def _session(options: SessionOptions, manual: bool, decisions, events, stop, neutral: Pose | None) -> None:
    def notify(message: str) -> None:
        events.put(("notice", message))

    transcriber, reconstructor, synthesizer = _providers(options)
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
    personal = Personalization(ProfileStore(), local=options.offline) if options.offline or options.personalize else None
    stem_mode = options.stem if options.offline else None
    workflow = CommunicationWorkflow(
        audio, transcriber, reconstructor, synthesizer, confirmation_seconds=options.confirmation_seconds,
        personalization=personal, expose_details=True, stem_mode=stem_mode,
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
        calibration = None
        if options.motion is not None and stem_mode is None and not stop.is_set():
            try:
                motion = stack.enter_context(AirPodsMotion(options.motion))
            except CameraError as exc:
                notify(f"{exc} Use the Confirm and Reject buttons.")
            else:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="motion-calibration"))
                calibration_stop = Event()
                stack.callback(calibration_stop.set)
                calibration = pool.submit(_calibrate_motion, motion, calibration_stop, notify)
        elif options.gestures is not None and not stop.is_set():
            try:
                camera = stack.enter_context(LocalCamera(options.gestures))
                tracker = (calibrate(camera, stop=stop, notice=notify) if neutral is None
                           else GestureTracker(neutral, options.gestures.sensitivity))
                controls = GestureControls(camera, tracker, notice=notify)
                controls.disarm()
            except CameraError as exc:
                stack.close()
                notify(f"{exc} Manual confirmation is available.")
        if options.offline:
            mode = {StemMode.PATTERNS: STEM_LABEL, StemMode.SCAN: STEM_SCAN_LABEL,
                    StemMode.REVIEW: STEM_REVIEW_LABEL}.get(stem_mode, BUTTONS_LABEL)
            events.put(("mode", mode))
        observer = Thread(target=observe, name="dashboard-telemetry", daemon=True)
        observer.start()
        try:
            while not stop.is_set():
                if detector is None:
                    workflow.start(options.manual_seconds, stop)
                else:
                    workflow.start_listening(detector, options.listening, stop)
                if calibration is not None and calibration.done():
                    controls = calibration.result()
                    calibration = None
                    if options.offline and controls is not None:
                        events.put(("mode", MOTION_LABEL))
                _decide(workflow, controls, decisions, stop, stem_mode=stem_mode)
                view = workflow.view()
                events.put(("view", view))
                if view.message:
                    notify(view.message)
                if options.offline and controls is not None and controls.failed:
                    controls = None
                    events.put(("mode", BUTTONS_LABEL))
                if options.offline and view.state is State.CLARIFICATION_REQUIRED and view.transcript:
                    # Ask to rephrase in the earbuds. Noise with no recognized words stays silent.
                    _speak_privately(audio, synthesizer, view.message, stop)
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
                if data:
                    from ai.local_synthesis import offline_voice_choices

                    try:
                        profile = ProfileStore().read()
                    except ProfileError as exc:
                        profile = None
                        events.put(("error", str(exc)))
                    events.put(("offline_voices", (offline_voice_choices(), profile.offline_voice if profile else None,
                                                    profile.voice_speed if profile else None)))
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
            elif command == "voice_preview":
                from ai.local_synthesis import offline_synthesizer

                settings, voice, speed = data
                if not stop.is_set():
                    synthesizer = offline_synthesizer(voice or OfflineSettings.load().voice, speed)
                    _speak_privately(AudioSession(settings), synthesizer, "This is how my voice sounds.", stop)
                    if not stop.is_set():
                        events.put(("notice", "Voice sample finished."))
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
