"""Guide the wearer through an in-app WPods calibration."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from threading import Event, Thread
from time import monotonic

from vision.airpods_bridge import motion_pipe, read_frames, read_pose, stream_motion
from vision.airpods_motion import CalibratedAirPodsMotion
from vision.airpods_pose import WearerAxes, motion_samples, nod_direction, shake_direction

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

_NOD = MotionStep(1, "Teach a nod", "Dip your chin once, then return to your starting position.",
                  "Use the same small, smooth nod you’d give to say yes.", CALIBRATION_STEPS, "NOD ONCE")
_SHAKE = MotionStep(2, "Teach a shake", "Shake no twice, side to side.",
                    "Keep your chin level. Either side can go first.", CALIBRATION_STEPS, "SHAKE TWICE")


def _read_samples(pipe, stop, until, samples, *, check=None):
    last_motion = monotonic()
    while monotonic() < until:
        if stop.is_set():
            raise InterruptedError("Calibration cancelled.")
        for frame in read_frames(pipe, min(until, monotonic() + 0.12)):
            for sample in motion_samples(frame):
                if sample.quaternion is not None and (not samples or sample.timestamp_ns > samples[-1].timestamp_ns):
                    samples.append(sample)
                    last_motion = monotonic()
        if check is not None and (result := check(samples)) is not None:
            return result
        if monotonic() - last_motion >= 3:
            raise RuntimeError("AirPods motion stopped. Reseat both AirPods, then choose Try again.")
    return None


def _demonstrate(pipe, stop, events, step, check):
    events.put(("motion_step", step))
    shown = step

    started = monotonic()

    def recognize(samples):
        nonlocal shown
        if not samples:
            return None
        newest = samples[-1].timestamp_ns
        samples[:] = [sample for sample in samples if newest - sample.timestamp_ns <= 7_000_000_000]
        # Check the shorter tail first so a change of direction between steps clears quickly.
        recent = [sample for sample in samples if newest - sample.timestamp_ns <= 2_500_000_000]
        hint = ""
        for window in (recent, samples):
            try:
                learned = check(window)
            except ValueError as exc:
                hint = str(exc)
                continue
            if learned is not None:
                return learned
        detail = hint or step.detail
        if not hint and monotonic() - started >= 5:
            detail = ("Start at rest, dip a little farther if comfortable, then bring your chin back up."
                      if step is _NOD else "Try two more smooth movements, with a brief pause between them.")
        update = replace(step, detail=detail)
        if update != shown:
            events.put(("motion_step", update))
            shown = update
        return None

    result = _read_samples(pipe, stop, started + 18.0, [], check=recognize)
    if result is None:
        raise RuntimeError(f"{step.title} timed out. Try a clear, comfortable movement and keep repeating it.")
    return result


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
                notify("Reconnecting AirPods motion. Let your head rest when it returns.")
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
                                             "Hold your head still in a comfortable position.",
                                             "Face any direction. Keep both AirPods in.",
                                             CALIBRATION_STEPS, "HOLD STILL")))
        neutral, error = read_pose(pipe, stop.is_set)
        if neutral is None:
            raise RuntimeError(error)

        pitch = _demonstrate(pipe, stop, events, _NOD, lambda samples: nod_direction(neutral, samples))

        def estimate_shake(samples):
            yaw = shake_direction(neutral, samples, explain=True)
            if yaw is not None:
                WearerAxes.from_directions(neutral, pitch, yaw)
            return yaw

        yaw = _demonstrate(pipe, stop, events, _SHAKE, estimate_shake)
        axes = WearerAxes.from_directions(neutral, pitch, yaw)
        if stop.is_set():
            raise InterruptedError("Motion test cancelled.")
        bridge = CalibratedMotionBridge(address, axes, settings, events)
        try:
            bridge.start(setup.pop_all(), pipe)
            yield bridge
        finally:
            bridge.close()
