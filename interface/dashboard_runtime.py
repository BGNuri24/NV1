"""Dashboard commands executed on the main thread of a separate process."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass, replace
from math import isfinite, log10
from os import environ
from queue import Empty
from threading import Event, Thread
from time import monotonic
from uuid import uuid4

from ai.reconstruction import OpenAIReconstructor, ReconstructionError
from ai.synthesis import OpenAISynthesizer, SynthesisError
from ai.transcription import OpenAITranscriber, TranscriptionError
from audio.devices import Device, list_devices
from audio.errors import AudioError
from audio.session import AudioSession, validate_record_seconds
from audio.speaker import ENROLL_SECONDS, SpeakerEmbedding, SpeakerFilter, enroll_voice
from audio.vad import EnergyVad, SileroVad
from config import (
    SPEAKER_MODEL, VAD_MODEL, AudioSettings, GestureSettings, ListeningSettings, MotionSettings, OfflineSettings,
    ReconstructionSettings, SynthesisSettings, TranscriptionSettings,
)
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State, StemMode
from interface.airpods_calibration import CALIBRATION_STEPS, MotionCalibrationRejected, MotionStep, guided_motion
from interface.gesture_controls import GestureControls, MotionTrace, calibrate
from interface.stem_controls import StemPress
from personalization.profile import ProfileError, ProfileStore
from personalization.retrieval import Personalization
from vision.airpods_bridge import paired_airpods_address
from vision.airpods_motion import AirPodsMotion
from vision.camera import CameraError, LocalCamera
from vision.gestures import MAX_GAP, Gesture, GestureMiss, GestureTracker, Phase, Pose

BUTTONS_LABEL = "Use the Confirm and Reject buttons"
MOTION_LABEL = "Decide with an AirPods nod or shake"
STEM_LABEL = "AirPods stem presses or buttons"
STEM_SCAN_LABEL = "AirPods single-press scan or buttons"
STEM_REVIEW_LABEL = "AirPods sequential review or buttons"
STEM_SCAN_SECONDS = 6.0
# Keep the recognition and reconstruction models across voice changes.
_local_providers: dict[OfflineSettings, tuple] = {}
_warming_models: set[OfflineSettings] = set()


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


def _local_models(settings: OfflineSettings) -> tuple:
    if settings not in _local_providers:
        from ai.local_reconstruction import LocalLlamaReconstructor
        from ai.local_transcription import LocalWhisperTranscriber

        _local_providers[settings] = LocalWhisperTranscriber(settings), LocalLlamaReconstructor(settings)
    return _local_providers[settings]


def _warm_offline_models(settings: OfflineSettings) -> None:
    models = _local_models(settings)
    if settings in _warming_models:
        return
    _warming_models.add(settings)

    def warm() -> None:
        for model in models:
            try:
                model.warm_up()
            except Exception:
                # Normal inference can still retry model loading and report its precise error.
                pass

    Thread(target=warm, name="offline-model-warm-up", daemon=True).start()


def _local(settings: OfflineSettings) -> tuple:
    """Build the offline providers. Native Windows voice objects belong to this thread."""
    from ai.local_synthesis import offline_synthesizer

    model_settings = replace(settings, voice=None, voice_speed=1.0)
    return (*_local_models(model_settings), offline_synthesizer(settings.voice, settings.voice_speed))


def _providers(options: "SessionOptions") -> tuple:
    if options.offline:
        settings = OfflineSettings.load()
        speed = options.voice_speed if options.voice_speed is not None else settings.voice_speed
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


def _decide(workflow, controls, decisions, stop, *, stem_mode: StemMode | None = None,
            gesture_feedback=None, trace=None) -> None:
    """Resolve only commands attached to the currently pending preview."""
    while (token := workflow.pending_confirmation) is not None:
        scan_unselected = stem_mode is StemMode.SCAN and workflow.view().stem_confirmation_option is None
        if scan_unselected:
            scan_until = min(monotonic() + STEM_SCAN_SECONDS, token.expires_at - 0.05)
        if controls is not None:
            controls.arm(token)
            controls.trace = MotionTrace()
        last_prompt = None
        try:
            while not stop.is_set() and workflow.pending_confirmation == token:
                if scan_unselected and monotonic() >= scan_until:
                    workflow.advance_scan(token)
                    break
                try:
                    requested, decision = decisions.get(timeout=0.025)
                except Empty:
                    event = controls.poll() if controls is not None else None
                    if gesture_feedback is not None and controls is not None and event is None:
                        prompt = _motion_prompt(controls)
                        if prompt != last_prompt:
                            gesture_feedback(token, prompt)
                            last_prompt = prompt
                    if event is not None and (event.confirmation != token
                                              or not 0 <= monotonic() - event.observed_at <= MAX_GAP):
                        # Never drop a gesture silently: the controls disarmed when they detected it,
                        # so re-arm them for this same preview and wait for a fresh movement.
                        controls.trace.discarded += 1
                        controls.arm(token)
                        event = None
                    if event is None:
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
                if trace is not None:
                    trace(controls.trace.summary())


def motion_trace_enabled() -> bool:
    """Set NV1_MOTION_TRACE=1 to show per-preview motion counts. Nothing is written to disk."""
    return environ.get("NV1_MOTION_TRACE") == "1"


def _calibrate_motion(motion, stop, notify, *, max_neutral=20.0) -> GestureControls | None:
    motion.collect(True)
    try:
        tracker = calibrate(motion, stop=stop, notice=notify,
                            prompt="Look straight ahead and hold your head still for one second.",
                            timeout_help="Wear both AirPods and face straight ahead. If needed, retry in Devices.",
                            max_neutral=max_neutral)
    except CameraError as exc:
        motion.collect(False)
        if not stop.is_set():
            notify(f"{exc} Use the Confirm and Reject buttons.")
        return None
    controls = GestureControls(motion, tracker, notice=notify)
    controls.disarm()
    return controls


def _gesture_step(expected: Decision, phase: Phase, axis: Gesture, sign: int, *, gentle=False) -> MotionStep:
    nod = expected is Decision.CONFIRM
    number, title = (1, "Try a nod") if nod else (2, "Try a shake")
    if gentle:
        instruction = "Give one natural nod." if nod else "Shake gently from one side toward the other."
        return MotionStep(number, title, "Let your head rest briefly." if phase is Phase.CENTER else instruction)
    detail = "Down → Up → Straight ahead" if nod else "Left → Right → Straight ahead"
    if phase is Phase.CENTER:
        instruction = "Look straight ahead and hold still."
    elif phase in (Phase.READY, Phase.FIRST):
        instruction = "Tilt your head down." if nod else "Turn your head left."
    elif axis is not (Gesture.NOD if nod else Gesture.SHAKE) or phase is Phase.RETURN:
        instruction = "Look straight ahead."
    elif nod:
        instruction = "Now tilt your head up." if sign > 0 else "Now tilt your head down."
    else:
        instruction = "Now turn right." if sign > 0 else "Now turn left."
    return MotionStep(number, title, instruction, detail)


def _motion_prompt(controls: GestureControls) -> str:
    tracker = controls.tracker
    if controls.failed:
        return "AirPods motion unavailable. Use the buttons."
    if not controls.seen_face:
        if controls.trace.samples:
            return "Let your head rest briefly."
        if monotonic() - controls.after >= 2:
            return "Waiting for AirPods motion. Reseat both earbuds or use the buttons."
        return "Waiting for AirPods motion."
    if tracker.phase is Phase.CENTER:
        return "Let your head rest briefly."
    if tracker.phase is Phase.READY:
        return "Ready · Nod to speak, shake to skip"
    return "Reading your head movement…"


def _check_ordinary_motion(controls, stop, notify, show_step) -> bool:
    """Require a real held glance to finish without either decision firing."""
    started = monotonic()
    deadline = started + 18.0
    controls.arm(Confirmation(uuid4(), uuid4(), deadline))
    status = MotionStep(3, "Check a glance down", "Return to your starting head position and pause.",
                        "We’ll check that an everyday glance keeps the preview private.",
                        CALIBRATION_STEPS, "HOLD STILL")
    shown = None
    origin = held_since = returned_since = last_at = None
    returning = False
    try:
        while not stop.is_set() and monotonic() < deadline:
            if controls.poll() is not None:
                raise MotionCalibrationRejected("NV1 read the held glance as a decision. Choose Try again to reteach both gestures.")
            if controls.failed:
                return False
            sample = controls.last_pose
            if sample is None:
                origin = held_since = returned_since = last_at = None
                returning = False
            elif sample[0] != last_at:
                last_at, pose = sample
                if origin is None and controls.tracker.phase is Phase.READY:
                    origin = controls.tracker.resting_pose
                if origin is not None:
                    pitch = abs(pose.pitch - origin.pitch)
                    yaw = abs(pose.yaw - origin.yaw)
                    if returning:
                        if pitch <= max(2.7, controls.tracker.pitch_threshold * 0.55) and yaw <= 4.5:
                            if returned_since is None:
                                returned_since = last_at
                            elif last_at - returned_since >= 0.25:
                                return True
                        else:
                            returned_since = None
                    elif pitch >= controls.tracker.pitch_threshold and yaw <= 7:
                        if held_since is None:
                            held_since = last_at
                        elif last_at - held_since >= 0.65:
                            returning = True
                    else:
                        held_since = None
            step = status
            if returning:
                step = replace(status, cue="LOOK BACK UP", instruction="Return to your starting position and pause.")
            elif held_since is not None:
                step = replace(status, cue="KEEP LOOKING DOWN", instruction="Stay there for a moment.")
            elif origin is not None:
                step = replace(status, cue="LOOK DOWN",
                               instruction="Look down and stay there until you see Look back up.")
            elif not controls.seen_face and monotonic() - controls.after >= 2:
                step = replace(status, cue="WAITING FOR AIRPODS",
                               instruction="Check that both AirPods are in your ears and connected.")
            if step != shown:
                show_step(step)
                shown = step
            stop.wait(0.025)
    finally:
        controls.disarm()
    if not stop.is_set():
        if origin is None and controls.seen_face:
            notify("Return to your starting head position and pause before the glance. Then choose Try again.")
        elif returning:
            notify("The glance check is waiting for you to look back up. Choose Try again and follow each cue.")
        else:
            notify("The glance check needs one look down and back up. Choose Try again to repeat the check.")
    return False


_GESTURE_HINTS = {
    GestureMiss.SMALL: "Try a slightly clearer movement at a comfortable size.",
    GestureMiss.MIXED: "For a nod, move up and down. For a shake, turn left and right with your chin level.",
    GestureMiss.SLOW: "Try one smooth movement at a comfortable pace.",
    GestureMiss.HELD: "Bring your chin back up in one smooth motion.",
}


def _test_airpods_motion(settings: MotionSettings, stop, notify, *, source=None, show_step=None,
                        thorough=False) -> bool:
    """Exercise the real gesture detector with a test token and no audio session."""
    if stop.is_set():
        return False
    with (AirPodsMotion(settings) if source is None else nullcontext(source)) as motion:
        controls = (_calibrate_motion(motion, stop, notify) if source is None else
                    GestureControls(source, source.gesture_tracker(settings.sensitivity, verifying=thorough),
                                    notice=notify, recover_tracking=True))
        if controls is None:
            return False
        if thorough and not _check_ordinary_motion(controls, stop, notify, show_step):
            return False
        missing = {Decision.CONFIRM: "nod", Decision.REJECT: "shake"}
        feedback = ""
        attempt_started = monotonic()
        deadline = attempt_started + 22
        token = Confirmation(uuid4(), uuid4(), deadline)
        last_step = None
        last_phase = Phase.CENTER
        notify("Give one natural nod." if source is not None else
               "Nod now. Tilt your head down, tilt up past straight ahead, then return to center.")
        controls.arm(token)
        try:
            while not stop.is_set() and monotonic() < deadline:
                event = controls.poll()
                if event is not None:
                    expected = next(iter(missing))
                    if event.decision is not expected:
                        if thorough and expected is Decision.REJECT:
                            raise MotionCalibrationRejected("NV1 read that movement as a nod during the shake check. "
                                                            "Choose Try again to reteach both gestures.")
                        if show_step is not None:
                            feedback = f"Detected a different movement. Try a {missing[expected]} again."
                            controls.arm(token)
                            continue
                        notify(f"Detected {('nod' if event.decision is Decision.CONFIRM else 'shake')} while expecting "
                               f"a {missing[expected]}. Face forward and retry the test. "
                               "Use Calibrate AirPods if the directions are still mixed up.")
                        return False
                    missing.pop(expected)
                    if not missing:
                        notify("Nod and shake detected. AirPods nod / shake is selected for your next session.")
                        return True
                    notify("Nod detected. Give one gentle shake." if source is not None else
                           "Nod detected. Pause facing forward, then turn left, turn right and face forward again.")
                    feedback = ""
                    last_phase = Phase.CENTER
                    attempt_started = monotonic()
                    deadline = attempt_started + 22
                    token = Confirmation(uuid4(), uuid4(), deadline)
                    controls.arm(token)
                elif controls.failed:
                    return False
                elif controls.confirmation is None:
                    if show_step is None:
                        notify(f"Tracking paused during the test. Face forward and hold still briefly, "
                               f"then try the {next(iter(missing.values()))} again.")
                    controls.arm(token)
                if show_step is not None:
                    tracker = controls.tracker
                    expected = next(iter(missing))
                    step = _gesture_step(expected, tracker.phase, tracker.axis, tracker.sign,
                                         gentle=source is not None)
                    if thorough:
                        name = missing[expected]
                        if tracker.phase is Phase.CENTER:
                            cue, instruction = "HOLD STILL", "Return to your starting head position and pause."
                            if not controls.seen_face and monotonic() - controls.after >= 2:
                                cue = "WAITING FOR AIRPODS"
                                instruction = "Check that both AirPods are in your ears and connected."
                        elif tracker.phase is Phase.READY:
                            cue = "MOVE NOW"
                            instruction = ("Dip your chin once and bring it back up." if name == "nod"
                                           else "Shake no once, side to side.")
                        else:
                            cue, instruction = "READING MOTION", "Finish the movement and return to your starting position."
                        if tracker.phase is Phase.CENTER and last_phase in (Phase.FIRST, Phase.OPPOSITE, Phase.RETURN):
                            feedback = _GESTURE_HINTS.get(tracker.miss, "Movement missed. Rest briefly and try again.")
                        hint = feedback or (f"Waiting for a clear {name}." if monotonic() - attempt_started >= 5 else "")
                        step = replace(step, number=step.number + 3, total=CALIBRATION_STEPS,
                                       title=f"Check your {name}", instruction=instruction, cue=cue,
                                       detail=hint or f"One {name} to complete this step.")
                    elif feedback:
                        step = replace(step, detail=feedback)
                    last_phase = tracker.phase
                    if step != last_step:
                        show_step(step)
                        last_step = step
                stop.wait(0.025)
            if not stop.is_set():
                name = next(iter(missing.values()))
                notify(f"The {name} check timed out. Use Try again to recheck your gestures.")
        finally:
            controls.disarm()
    return False


def _session(options: SessionOptions, manual: bool, decisions, events, stop, neutral: Pose | None,
             *, motion_source=None, speaker_filter: SpeakerFilter | None = None) -> None:
    def notify(message: str) -> None:
        events.put(("notice", message))

    def gesture_feedback(token, prompt) -> None:
        events.put(("gesture_feedback", (token, prompt)))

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

    audio = AudioSession(options.audio, meter=meter, speaker_filter=speaker_filter)
    audio.microphone()
    audio.output_routes()
    personal = Personalization(ProfileStore(), local=options.offline) if options.offline or options.personalize else None
    stem_mode = options.stem if options.offline else None
    workflow = CommunicationWorkflow(
        audio, transcriber, reconstructor, synthesizer, confirmation_seconds=options.confirmation_seconds,
        personalization=personal, expose_details=True, stem_mode=stem_mode,
        stream_options=getattr(reconstructor, "stream_options", None) if options.offline else None,
        begin_pause_transcription=getattr(transcriber, "begin_pause_transcription", None) if options.offline else None,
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
            if motion_source is not None:
                tracker = motion_source.gesture_tracker(options.motion.sensitivity)
                controls = GestureControls(motion_source, tracker, notice=notify, recover_tracking=True)
                stack.callback(controls.disarm)
            else:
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
            events.put(("mode", MOTION_LABEL if motion_source is not None and controls is not None else mode))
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
                _decide(workflow, controls, decisions, stop, stem_mode=stem_mode,
                        gesture_feedback=gesture_feedback if options.motion is not None else None,
                        trace=notify if motion_trace_enabled() else None)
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
    motion_context = ExitStack()
    motion_bridge = None
    motion_setup_attempted = False
    motion_verified = False
    speaker_filter = None
    voice_microphone = None
    while True:
        command, data = requests.get()
        if command == "quit":
            motion_context.close()
            return
        try:
            if command == "devices":
                configured_voice = None
                if data:
                    try:
                        settings = OfflineSettings.load()
                        configured_voice = settings.voice
                        _warm_offline_models(replace(settings, voice=None, voice_speed=1.0))
                    except (TranscriptionError, ReconstructionError, ValueError):
                        # Device discovery remains usable if the offline models have not been installed.
                        pass
                devices = [device for device in list_devices() if device.selectable]
                if data:
                    try:
                        profile = ProfileStore().read()
                    except ProfileError as exc:
                        profile = None
                        events.put(("error", str(exc)))
                    saved_voice = profile.offline_voice if profile else None
                    saved_speed = profile.voice_speed if profile else None
                    events.put(("offline_voice_preferences", (saved_voice or configured_voice, saved_speed)))
                events.put(("devices", (devices, AudioSettings.load())))
            elif command == "cameras":
                events.put(("cameras", _cameras(stop)))
            elif command == "calibrate":
                events.put(("notice", "Opening camera for calibration…"))
                with LocalCamera(data) as camera:
                    tracker = calibrate(camera, stop=stop, notice=lambda message: events.put(("notice", message)))
                    calibrated[data] = tracker.neutral
            elif command == "motion_setup":
                settings, private_output, recalibrate = data
                motion_setup_attempted = True

                def motion_status(message):
                    events.put(("motion_status", message))

                previously_verified = motion_verified
                motion_verified = False
                try:
                    address = paired_airpods_address(private_output)
                    new_calibration = recalibrate or motion_bridge is None or motion_bridge.address != address
                    if new_calibration:
                        motion_context.close()
                        motion_bridge = None
                        motion_bridge = motion_context.enter_context(
                            guided_motion(settings, address, stop, events)
                        )
                    else:
                        motion_bridge.start()
                    passed = _test_airpods_motion(
                        settings, stop, motion_status, source=motion_bridge.source,
                        show_step=lambda step: events.put(("motion_step", step)),
                        thorough=(new_calibration or not previously_verified
                                  or motion_bridge.source.settings.sensitivity != settings.sensitivity),
                    )
                    motion_verified = passed and not stop.is_set()
                    if motion_verified:
                        motion_bridge.source.settings = settings
                        events.put(("airpods_motion_ready", None))
                except MotionCalibrationRejected as exc:
                    motion_context.close()
                    motion_bridge = None
                    if not stop.is_set():
                        motion_status(str(exc))
                except (OSError, RuntimeError, ValueError) as exc:
                    if not stop.is_set():
                        motion_status(str(exc))
            elif command == "motion_test":
                if _test_airpods_motion(data, stop, lambda message: events.put(("notice", message))):
                    events.put(("airpods_motion_ready", None))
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
            elif command == "voice_enroll":
                embed = SpeakerEmbedding(SPEAKER_MODEL)
                vad = SileroVad(VAD_MODEL, ListeningSettings().threshold)
                if stop.is_set():
                    continue
                events.put(("notice", "Speak naturally for eight seconds. Keep other voices quiet."))
                clip = AudioSession(data).record_until(stop, ENROLL_SECONDS)
                if not stop.is_set():
                    try:
                        reference = enroll_voice(clip, vad, embed)
                    finally:
                        del clip
                    if not stop.is_set():
                        speaker_filter = SpeakerFilter(reference, embed)
                        voice_microphone = data.microphone
                        events.put(("voice_focus", True))
                    del reference
                else:
                    del clip
            elif command == "voice_clear":
                speaker_filter = voice_microphone = None
                events.put(("voice_focus", False))
            elif command in ("start", "manual"):
                session_options = {}
                if data.offline and command == "start" and speaker_filter is not None:
                    if data.audio.microphone != voice_microphone:
                        raise AudioError("The microphone changed. Learn your voice again or clear voice focus in Accessibility.")
                    session_options["speaker_filter"] = speaker_filter
                if data.motion is not None and motion_setup_attempted:
                    try:
                        if not motion_verified or motion_bridge is None:
                            raise RuntimeError("Finish Calibrate AirPods in Devices to enable gestures.")
                        if paired_airpods_address(data.audio.private_output) != motion_bridge.address:
                            raise RuntimeError("Select the calibrated AirPods as Private output in Devices.")
                        if data.motion.sensitivity != motion_bridge.source.settings.sensitivity:
                            raise RuntimeError("Gesture sensitivity changed. Run Test gestures in Devices to check it.")
                        motion_bridge.start()
                    except (OSError, RuntimeError) as exc:
                        events.put(("notice", f"{exc} The buttons are available for this session."))
                        data = replace(data, motion=None)
                    else:
                        session_options["motion_source"] = motion_bridge.source
                try:
                    _session(data, command == "manual", decisions, events, stop, calibrated.get(data.gestures),
                             **session_options)
                finally:
                    session_options.clear()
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
