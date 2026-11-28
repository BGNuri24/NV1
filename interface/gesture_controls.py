"""Translate fresh, candidate-scoped head motion into decision events."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from time import monotonic, sleep

from core.workflow import Confirmation, Decision
from vision.camera import CameraError, LocalCamera
from vision.gestures import MAX_GAP, Calibration, Gesture, GestureTracker


@dataclass(frozen=True, slots=True)
class GestureDecision:
    confirmation: Confirmation
    decision: Decision
    observed_at: float


def calibrate(camera: LocalCamera, *, stop: Event | None = None,
              notice: Callable[[str], None] = print,
              prompt: str = "Face the camera alone and hold your head still for one second.",
              timeout_help: str = "Check camera position, lighting and visibility.",
              max_neutral: float = 20.0) -> GestureTracker:
    """Calibrate neutral from any source with ``read(after)``, ``settings.sensitivity`` and samples with ``at`` and ``pose``."""
    notice(prompt)
    calibration = Calibration(max_neutral)
    after = monotonic()
    deadline = after + 15
    while monotonic() < deadline:
        if stop is not None and stop.is_set():
            raise CameraError("Head tracking calibration cancelled.")
        observation = camera.read(after)
        if observation is None:
            sleep(0.02)
            continue
        after = observation.at
        neutral = calibration.update(after, observation.pose)
        if neutral is not None:
            notice("Neutral head position calibrated.")
            return GestureTracker(neutral, camera.settings.sensitivity)
    raise CameraError(f"Calibration timed out. {timeout_help}")


@dataclass(slots=True)
class MotionTrace:
    """Counts for one decision window. Technical metadata only: no poses or samples are kept."""

    samples: int = 0
    max_age_ms: float = 0.0
    gaps: int = 0
    gestures: int = 0
    discarded: int = 0

    def summary(self) -> str:
        return (f"Motion trace · {self.samples} samples · oldest {self.max_age_ms:.0f} ms · "
                f"{self.gaps} gaps · {self.gestures} gestures · {self.discarded} discarded")


class GestureControls:
    def __init__(self, camera: LocalCamera, tracker: GestureTracker, *,
                 notice: Callable[[str], None] = print, recover_tracking: bool = False):
        self.camera = camera
        self.tracker = tracker
        self.notice = notice
        self.recover_tracking = recover_tracking
        self.failed = False
        self.confirmation: Confirmation | None = None
        self.trace = MotionTrace()

    def arm(self, confirmation: Confirmation) -> None:
        self.tracker.reset()
        self.camera.collect(True)
        self.confirmation = confirmation
        self.after = monotonic()
        self.seen_face = False
        self.last_pose = None

    def disarm(self) -> None:
        self.confirmation = None
        self.last_pose = None
        self.tracker.reset()
        self.camera.collect(False)

    def poll(self) -> GestureDecision | None:
        token = self.confirmation
        if self.failed or token is None or monotonic() >= token.expires_at:
            return None
        # AirPods samples carry sensor timestamps and arrive in Bluetooth batches, so they are
        # older on arrival than webcam frames. Sources may allow a longer age; webcams keep MAX_GAP.
        max_age = getattr(self.camera, "max_age", MAX_GAP)
        if not isinstance(max_age, (int, float)):
            max_age = MAX_GAP
        for _ in range(32):
            try:
                sample = self.camera.read(self.after)
            except CameraError as exc:
                self.failed = True
                self.camera.stop.set()
                self.tracker.reset()
                self.notice(f"{exc} Manual decisions are available.")
                return None
            now = monotonic()
            if now >= token.expires_at:
                return None
            if sample is None or sample.at <= self.after:
                if not self.seen_face or now - self.after <= max_age:
                    return None
            elif (0 <= now - sample.at <= max_age
                  and (not self.seen_face or sample.at - self.after <= MAX_GAP)):
                self.after = sample.at
                self.trace.samples += 1
                self.trace.max_age_ms = max(self.trace.max_age_ms, 1000 * (now - sample.at))
                pose = sample.pose
                if pose is not None and self.tracker.accepts_pose(pose):
                    self.seen_face = True
                    self.last_pose = (sample.at, pose)
                    gesture = self.tracker.update(sample.at, pose)
                    if gesture is not None:
                        self.trace.gestures += 1
                        self.confirmation = None
                        decision = Decision.CONFIRM if gesture is Gesture.NOD else Decision.REJECT
                        # The sample's own age was checked above. Record when the decision was made.
                        return GestureDecision(token, decision, now)
                    continue
                if not self.seen_face:
                    return None
            self.trace.gaps += 1
            if self.recover_tracking:
                # A gap invalidates the movement so far. Start again from fresh samples.
                self.arm(token)
            else:
                self.disarm()
                self.notice("Tracking lost for this preview. Use the manual confirmation controls or Escape.")
            return None
        return None
