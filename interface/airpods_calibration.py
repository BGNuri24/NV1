"""Guide the wearer through an in-app WPods calibration."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from threading import Event, Thread
from time import monotonic

import numpy as np

from vision.airpods_bridge import motion_pipe, read_frames, read_pose, stream_motion
from vision.airpods_motion import CalibratedAirPodsMotion
from vision.airpods_pose import WearerAxes, motion_samples, repeated_direction

CALIBRATION_STEPS = 5


class MotionCalibrationRejected(RuntimeError):
    """The learned motions must be retaught before gestures can be enabled."""


@dataclass(frozen=True, slots=True)
class MotionStep:
    number: int
    title: str
    instruction: str
    detail: str = ""
    total: int = 2
    cue: str = ""

_NOD = MotionStep(1, "Learn your nod", "Look ahead. Dip your chin down, then lift it back to where you started.",
                  "Repeat at a comfortable pace until the screen changes.", CALIBRATION_STEPS, "MOVE NOW")
_SHAKE = MotionStep(2, "Learn your shake", "Turn toward one shoulder, then the other. Keep your chin level.",
                    "Repeat at a comfortable pace until the screen changes.", CALIBRATION_STEPS, "MOVE NOW")


def _read_samples(pipe, stop, until, samples, *, check=None):
    while monotonic() < until:
        if stop.is_set():
            raise InterruptedError("Calibration cancelled.")
        for frame in read_frames(pipe, min(until, monotonic() + 0.12)):
            for sample in motion_samples(frame):
                if not samples or sample.timestamp_ns > samples[-1].timestamp_ns:
                    samples.append(sample)
        if check is not None and (result := check(samples)) is not None:
            return result
    return None


def _demonstrate(pipe, stop, events, step, check):
    events.put(("motion_step", step))
    shown = step

    def recognize(samples):
        nonlocal shown
        if not samples:
            return None
        newest = samples[-1].timestamp_ns
        samples[:] = [sample for sample in samples if newest - sample.timestamp_ns <= 5_000_000_000]
        # Check the shorter tail first so a change of direction between steps clears quickly.
        recent = [sample for sample in samples if newest - sample.timestamp_ns <= 2_500_000_000]
        for window in (recent, samples):
            try:
                learned = check(window)
            except ValueError as exc:
                hint = replace(step, detail=str(exc))
                if hint != shown:
                    events.put(("motion_step", hint))
                    shown = hint
                continue
            if learned is not None:
                return learned
        return None

    result = _read_samples(pipe, stop, monotonic() + 25.0, [], check=recognize)
    if result is None:
        raise RuntimeError(f"{step.title} timed out. Try a clear, comfortable movement and keep repeating it.")
    return result


def _learn_direction(pipe, stop, events, step, estimate):
    typical = _demonstrate(pipe, stop, events, step, estimate)
    gentle_step = replace(step, instruction="Repeat the same motion with a smaller, comfortable movement.",
                          cue="SMALLER MOVEMENTS")

    def match(samples):
        gentle = estimate(samples)
        if gentle is None:
            return None
        return _combine_examples(typical, gentle)

    return _demonstrate(pipe, stop, events, gentle_step, match)


def _combine_examples(typical, gentle):
    usual_range, small_range = np.linalg.norm(typical), np.linalg.norm(gentle)
    first, second = typical / usual_range, gentle / small_range
    alignment = float(first @ second)
    if abs(alignment) < 0.90:
        raise ValueError("Repeat the same gesture. NV1 is seeing movement in a different direction.")
    direction = first + (second if alignment >= 0 else -second)
    return min(usual_range, small_range) * direction / np.linalg.norm(direction)


def _forward_motion(address, pipe, connection, axes, finished, source, events):
    attempts = 0

    def notify(message):
        events.put(("motion_status", message))

    def publish(samples):
        nonlocal attempts
        attempts = 0
        source.publish_batch(samples)

    with connection:
        while not finished.is_set():
            try:
                if pipe is None:
                    pipe = connection.enter_context(motion_pipe(address, cancelled=finished.is_set))
                stream_motion(pipe, axes, finished.is_set, publish, notify=notify)
                return
            except InterruptedError:
                return
            except (OSError, RuntimeError) as exc:
                source.interrupt()
                connection.close()
                pipe = None
                if finished.is_set():
                    return
                if attempts >= 2:
                    message = f"AirPods motion stopped. {exc}"
                    source.fail(message)
                    notify(message)
                    return
                attempts += 1
                notify("Reconnecting AirPods motion. Face straight ahead when it returns.")
                finished.wait(0.5)


class CalibratedMotionBridge:
    """Retain the verified pair and its calibration across motion-stream restarts."""

    def __init__(self, address, axes, settings, events):
        self.address = address
        self.axes = axes
        self.events = events
        self.source = CalibratedAirPodsMotion(settings, pitch_range=axes.pitch_range, yaw_range=axes.yaw_range)
        self.source.collect(False)
        self.finished = Event()
        self.reader = None

    def start(self, connection=None, pipe=None):
        if self.reader is not None and self.reader.is_alive():
            return
        self.source.reset_stream()
        self.finished.clear()
        connection = connection if connection is not None else ExitStack()
        self.reader = Thread(target=_forward_motion,
                             args=(self.address, pipe, connection, self.axes, self.finished, self.source, self.events),
                             name="nv1-airpods-motion", daemon=True)
        try:
            self.reader.start()
        except RuntimeError:
            connection.close()
            raise

    def close(self):
        self.finished.set()
        if self.reader is not None and self.reader.ident is not None:
            self.reader.join(timeout=2.0)


@contextmanager
def guided_motion(settings, address, stop, events):
    """Keep the calibrated stream alive while the dashboard owns this context."""
    with ExitStack() as setup:
        pipe = setup.enter_context(motion_pipe(address, cancelled=stop.is_set))
        events.put(("motion_step", MotionStep(0, "Find your resting position",
                                             "Sit comfortably and look at the screen. Keep your head still for a moment.",
                                             "Wear both AirPods. The next step will appear automatically.",
                                             CALIBRATION_STEPS, "HOLD STILL")))
        neutral, error = read_pose(pipe, stop.is_set)
        if neutral is None:
            raise RuntimeError(error)

        pitch = _learn_direction(pipe, stop, events, _NOD,
                                 lambda samples: repeated_direction(neutral, samples, side_to_side=False, explain=True))

        def estimate_shake(samples):
            yaw = repeated_direction(neutral, samples, side_to_side=True, explain=True)
            if yaw is not None:
                WearerAxes.from_directions(neutral, pitch, yaw)
            return yaw

        yaw = _learn_direction(pipe, stop, events, _SHAKE, estimate_shake)
        axes = WearerAxes.from_directions(neutral, pitch, yaw)
        if stop.is_set():
            raise InterruptedError("Motion test cancelled.")
        bridge = CalibratedMotionBridge(address, axes, settings, events)
        try:
            bridge.start(setup.pop_all(), pipe)
            yield bridge
        finally:
            bridge.close()
