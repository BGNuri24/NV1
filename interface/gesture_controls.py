"""Translate fresh, candidate-scoped webcam observations into terminal decision events."""

from dataclasses import dataclass
from time import monotonic, sleep

from core.workflow import Confirmation, Decision
from vision.camera import CameraError, LocalCamera
from vision.gestures import MAX_GAP, Calibration, Gesture, GestureTracker


@dataclass(frozen=True, slots=True)
class GestureDecision:
    confirmation: Confirmation
    decision: Decision
    observed_at: float


def calibrate(camera: LocalCamera) -> GestureTracker:
    print("Calibration: face the camera alone, look straight ahead and hold still for one second.", flush=True)
    calibration = Calibration()
    after = monotonic()
    deadline = after + 15
    while monotonic() < deadline:
        observation = camera.read(after)
        if observation is None:
            sleep(0.02)
            continue
        after = observation.at
        neutral = calibration.update(after, observation.pose)
        if neutral is not None:
            print("Neutral head position calibrated.")
            return GestureTracker(neutral, camera.settings.sensitivity)
    raise CameraError("Calibration timed out. Check camera position, lighting and visibility.")


class GestureControls:
    def __init__(self, camera: LocalCamera, tracker: GestureTracker):
        self.camera = camera
        self.tracker = tracker
        self.failed = False
        self.confirmation: Confirmation | None = None

    def arm(self, confirmation: Confirmation) -> None:
        self.tracker.reset()
        self.camera.collect(True)
        self.confirmation = confirmation
        self.after = monotonic()
        self.seen_face = False

    def disarm(self) -> None:
        self.confirmation = None
        self.tracker.reset()
        self.camera.collect(False)

    def poll(self) -> GestureDecision | None:
        token = self.confirmation
        if self.failed or token is None or monotonic() >= token.expires_at:
            return None
        try:
            sample = self.camera.read(self.after)
        except CameraError as exc:
            self.failed = True
            self.camera.stop.set()
            self.tracker.reset()
            print(f"\n{exc} Keyboard decisions are available.")
            return None
        now = monotonic()
        if sample is None:
            if not self.seen_face or now - self.after <= MAX_GAP:
                return None
        elif (sample.at > self.after and 0 <= now - sample.at <= MAX_GAP and now < token.expires_at
              and (not self.seen_face or sample.at - self.after <= MAX_GAP)):
            self.after = sample.at
            pose = sample.pose
            if pose is not None and pose.facing_camera():
                self.seen_face = True
                gesture = self.tracker.update(sample.at, pose)
                if gesture is not None:
                    self.confirmation = None
                    decision = Decision.CONFIRM if gesture is Gesture.NOD else Decision.REJECT
                    return GestureDecision(token, decision, sample.at)
                return None
            if not self.seen_face:
                return None
        # Once continuous tracking is lost, only the keyboard can decide this preview.
        self.disarm()
        print("\nTracking lost for this preview. Use the displayed keyboard code or Escape.")
        return None
