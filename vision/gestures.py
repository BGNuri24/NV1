"""Calibrated temporal head movements. All timestamps are monotonic seconds."""

from collections import deque
from dataclasses import dataclass
from enum import Enum, auto
from math import isfinite
from statistics import median


MAX_GAP = 0.25


@dataclass(frozen=True, slots=True)
class Pose:
    pitch: float
    yaw: float
    roll: float

    def facing_camera(self) -> bool:
        return abs(self.pitch) <= 38 and abs(self.yaw) <= 38 and abs(self.roll) <= 25


class Calibration:
    """Estimate neutral from a continuous second of stable, frontal observations."""

    def __init__(self, max_neutral: float = 20.0, *, hold_seconds: float = 1.0) -> None:
        self.samples: list[tuple[float, Pose]] = []
        self.max_neutral = max_neutral
        self.hold_seconds = hold_seconds

    def update(self, at: float, pose: Pose | None) -> Pose | None:
        if (pose is None or not pose.facing_camera()
                or max(abs(pose.pitch), abs(pose.yaw), abs(pose.roll)) > self.max_neutral):
            self.samples.clear()
            return None
        if self.samples and not 0 < at - self.samples[-1][0] <= MAX_GAP:
            self.samples.clear()
        self.samples.append((at, pose))
        axes = [(p.pitch, p.yaw, p.roll) for _, p in self.samples]
        if any(max(axis) - min(axis) > 4 for axis in zip(*axes)):
            self.samples = [(at, pose)]
        elif len(axes) >= 8 and at - self.samples[0][0] >= self.hold_seconds:
            return Pose(*(median(axis) for axis in zip(*axes)))
        return None


class Gesture(Enum):
    NOD = auto()
    SHAKE = auto()


class GestureMiss(Enum):
    SMALL = auto()
    MIXED = auto()
    SLOW = auto()
    HELD = auto()


class Phase(Enum):
    CENTER = auto()
    READY = auto()
    FIRST = auto()
    OPPOSITE = auto()
    RETURN = auto()


class GestureTracker:
    """Require neutral dwell, sustained opposite excursions on one axis, then neutral dwell."""

    def __init__(self, neutral: Pose, sensitivity: float, *, movement_seconds: float = 2.2) -> None:
        if not 0.65 <= sensitivity <= 1.5:
            raise ValueError("Gesture sensitivity must be between 0.65 and 1.5.")
        self.neutral = neutral
        self.pitch_threshold = 12 / sensitivity
        self.yaw_threshold = 15 / sensitivity
        self.movement_seconds = movement_seconds
        self.cooldown_until = 0.0
        self.reset()

    def reset(self) -> None:
        self.phase = Phase.CENTER
        self.last: float | None = None
        self.held_since: float | None = None
        self.started = 0.0
        self.axis = Gesture.NOD
        self.sign = 1

    def accepts_pose(self, pose: Pose) -> bool:
        return pose.facing_camera()

    def _held(self, condition: bool, at: float, duration: float) -> bool:
        if not condition:
            self.held_since = None
            return False
        if self.held_since is None:
            self.held_since = at
        return at - self.held_since >= duration

    def update(self, at: float, pose: Pose | None) -> Gesture | None:
        if pose is None or not pose.facing_camera() or not isfinite(at) or at < self.cooldown_until:
            self.reset()
            return None
        if self.last is not None and not 0 < at - self.last <= MAX_GAP:
            self.reset()
        self.last = at
        pitch = (pose.pitch - self.neutral.pitch) / self.pitch_threshold
        yaw = (pose.yaw - self.neutral.yaw) / self.yaw_threshold
        centered = max(abs(pitch), abs(yaw)) <= 0.32
        if abs(pose.roll - self.neutral.roll) > 13 or min(abs(pitch), abs(yaw)) > 0.55:
            self.reset()
            return None
        if self.phase is Phase.CENTER:
            if self._held(centered, at, 0.35):
                self.phase = Phase.READY
                self.held_since = None
            return None
        if self.phase is Phase.READY:
            if max(abs(pitch), abs(yaw)) < 1:
                return None
            self.axis = Gesture.NOD if abs(pitch) > abs(yaw) else Gesture.SHAKE
            dominant = pitch if self.axis is Gesture.NOD else yaw
            self.sign = 1 if dominant > 0 else -1
            self.started = at
            self.phase = Phase.FIRST

        movement, cross = (pitch, yaw) if self.axis is Gesture.NOD else (yaw, pitch)
        movement *= self.sign
        if abs(cross) > 0.55 or at - self.started > self.movement_seconds:
            self.reset()
        elif self.phase is Phase.FIRST:
            if movement < 0.7:
                self.reset()
            elif self._held(movement >= 1, at, 0.08):
                self.phase = Phase.OPPOSITE
                self.held_since = None
        elif self.phase is Phase.OPPOSITE:
            if self._held(movement <= -0.75, at, 0.08):
                self.phase = Phase.RETURN
                self.held_since = None
        elif self._held(centered, at, 0.18):
            detected = self.axis
            self.cooldown_until = at + 1.2
            self.reset()
            return detected
        return None


class AirPodsGestureTracker(GestureTracker):
    """Recognize a smooth nod or a side-to-side shake in the calibrated AirPods axes."""

    def __init__(self, sensitivity: float, *, pitch_range: float = 16.0, yaw_range: float = 18.0,
                 max_rest_offset: float = 30.0) -> None:
        self.rest = Calibration(max_neutral=max_rest_offset, hold_seconds=0.30)
        super().__init__(Pose(0, 0, 0), sensitivity, movement_seconds=4.0)
        self.pitch_threshold = max(5.5, min(9.5, pitch_range * 0.55) / sensitivity)
        self.yaw_threshold = max(6.5, min(11.0, yaw_range * 0.60) / sensitivity)

    def reset(self) -> None:
        super().reset()
        self.rest.samples.clear()
        self.resting_pose: Pose | None = None
        self._discard_movement()

    def _discard_movement(self, miss: GestureMiss | None = None) -> None:
        self.phase = Phase.CENTER
        self.miss = miss
        self.rest.samples.clear()
        self.held_since = None
        self.peak = 0.0
        self.nod_samples: deque[tuple[float, float]] = deque()
        self.center_again_since: float | None = None

    def _paused_nod(self, at: float, movement: float) -> bool:
        if movement < 0.70:
            self.nod_samples.clear()
            return False
        self.nod_samples.append((at, movement))
        cutoff = at - 0.24
        while len(self.nod_samples) > 1 and self.nod_samples[1][0] <= cutoff:
            self.nod_samples.popleft()
        if self.nod_samples[0][0] > cutoff:
            return False
        angles = [angle for _, angle in self.nod_samples]
        return (max(angles) - min(angles)) * self.pitch_threshold < 0.60

    def _relative(self, pose: Pose) -> Pose:
        center = self.resting_pose
        if center is None:
            return pose
        return Pose(pose.pitch - center.pitch, pose.yaw - center.yaw, pose.roll - center.roll)

    def accepts_pose(self, pose: Pose) -> bool:
        return self._relative(pose).facing_camera()

    def update(self, at: float, pose: Pose | None) -> Gesture | None:
        if pose is None or not isfinite(at) or at < self.cooldown_until:
            self.reset()
            return None
        if self.last is not None and not 0 < at - self.last <= MAX_GAP:
            self.reset()
        if self.resting_pose is None:
            self.last = at
            self.resting_pose = self.rest.update(at, pose)
            if self.resting_pose is not None:
                self.phase = Phase.READY
            return None
        self.last = at
        relative = self._relative(pose)
        pitch = relative.pitch / self.pitch_threshold
        yaw = relative.yaw / self.yaw_threshold
        centered = abs(pitch) <= 0.43 and abs(yaw) <= 0.49
        if not relative.facing_camera() or abs(relative.roll) > 13:
            self._discard_movement(GestureMiss.MIXED)
            return None
        if self.phase is Phase.CENTER:
            if self._held(centered, at, 0.14):
                self.phase = Phase.READY
                self.held_since = None
                self.rest.samples.clear()
            elif abs(pitch) <= 0.70 and abs(yaw) <= 0.72:
                # Accept a small, steady change in posture after a miss. Its return to the
                # old center is still below the threshold for a fresh intentional gesture.
                adjusted = self.rest.update(at, pose)
                if adjusted is not None:
                    self.resting_pose = adjusted
                    self.phase = Phase.READY
                    self.held_since = None
            else:
                self.rest.samples.clear()
            return None
        if self.phase is Phase.READY:
            if max(abs(pitch), abs(yaw)) < 0.60:
                return None
            self.axis = Gesture.NOD if abs(pitch) > abs(yaw) else Gesture.SHAKE
            dominant = pitch if self.axis is Gesture.NOD else yaw
            self.sign = 1 if dominant > 0 else -1
            self.started = at
            self.phase = Phase.FIRST
            self.miss = None

        movement, cross = (pitch, yaw) if self.axis is Gesture.NOD else (yaw, pitch)
        movement *= self.sign
        elapsed = at - self.started
        if abs(cross) > max(0.52, abs(movement) * 0.65):
            self._discard_movement(GestureMiss.MIXED)
            return None
        if elapsed > (1.8 if self.axis is Gesture.NOD else 2.5):
            self._discard_movement(GestureMiss.SLOW)
            return None
        self.peak = max(self.peak, movement)
        paused_nod = self.axis is Gesture.NOD and self._paused_nod(at, movement)
        if self.phase is Phase.RETURN and paused_nod:
            # A held tilt cannot be a single nod. A clear opposite movement can still complete it.
            self.phase = Phase.OPPOSITE
            self.held_since = None
        if self.phase is Phase.FIRST:
            if self._held(movement >= 1.0, at, 0.04):
                self.phase = Phase.RETURN if self.axis is Gesture.NOD else Phase.OPPOSITE
                self.held_since = None
            elif movement < 0.45:
                self._discard_movement(GestureMiss.SMALL)
        elif self.phase is Phase.OPPOSITE:
            if self.axis is Gesture.SHAKE:
                if self._held(movement <= -0.42 and self.peak - movement >= 1.55, at, 0.04):
                    return self._finish(at)
            elif self._held(movement <= -0.75, at, 0.06):
                self.phase = Phase.RETURN
                self.held_since = None
            elif not centered:
                self.center_again_since = None
            elif self.center_again_since is None:
                self.center_again_since = at
            elif at - self.center_again_since >= 0.14:
                self._discard_movement(GestureMiss.HELD)
        elif self._held(centered, at, 0.10) and elapsed >= 0.18:
            return self._finish(at)
        return None

    def _finish(self, at: float) -> Gesture:
        detected = self.axis
        self.cooldown_until = at + 1.2
        self.reset()
        return detected
