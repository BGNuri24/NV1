"""Calibrated temporal head movements. All timestamps are monotonic seconds."""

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
    """Set a stable reference for the current preview in the calibrated AirPods axes."""

    def __init__(self, sensitivity: float) -> None:
        self.rest = Calibration(max_neutral=30.0, hold_seconds=0.5)
        super().__init__(Pose(0, 0, 0), sensitivity, movement_seconds=4.0)

    def reset(self) -> None:
        super().reset()
        self.rest.samples.clear()
        self.resting_pose: Pose | None = None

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
        return super().update(at, self._relative(pose))
