"""Guide the wearer through an in-app WPods calibration."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from queue import Empty
from threading import Event, Thread
from time import monotonic
from uuid import UUID, uuid4

from vision.airpods_bridge import motion_pipe, read_frames, read_pose, stream_motion
from vision.airpods_motion import CalibratedAirPodsMotion
from vision.airpods_pose import WearerAxes


@dataclass(frozen=True, slots=True)
class MotionStep:
    number: int
    title: str
    instruction: str
    detail: str = ""
    capture: UUID | None = None


_CENTER = MotionStep(1, "Straight ahead", "Look straight ahead, then click Capture pose.")
_DOWN = MotionStep(2, "Chin down", "Tilt your head down a little, then click Capture pose.")
_LEFT = MotionStep(3, "Turn left", "Lift your chin back to normal. Turn left a little, then click Capture pose.")


def _capture(pipe, step, decisions, stop, events, *, accept=None):
    detail = ""
    while not stop.is_set():
        request = uuid4()
        events.put(("motion_step", replace(step, detail=detail, capture=request)))
        deadline = monotonic() + 60.0
        while not stop.is_set() and monotonic() < deadline:
            try:
                message = decisions.get_nowait()
            except Empty:
                message = None
            if message == ("capture_motion_pose", request):
                break
            for _ in read_frames(pipe, monotonic() + 0.1):
                pass
        else:
            if stop.is_set():
                raise InterruptedError("Motion test cancelled.")
            raise RuntimeError("This pose timed out. Click Try again to restart calibration.")
        events.put(("motion_step", replace(step, instruction="Hold still. Saving this pose…")))
        orientation, error = read_pose(pipe, stop.is_set)
        if orientation is None:
            detail = error
        else:
            try:
                return orientation if accept is None else accept(orientation)
            except ValueError as exc:
                detail = str(exc)
    raise InterruptedError("Motion test cancelled.")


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
        self.source = CalibratedAirPodsMotion(settings)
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
def guided_motion(settings, address, decisions, stop, events):
    """Keep the calibrated stream alive while the dashboard owns this context."""
    with ExitStack() as setup:
        pipe = setup.enter_context(motion_pipe(address, cancelled=stop.is_set))
        neutral = _capture(pipe, _CENTER, decisions, stop, events)

        def check_tilt(orientation):
            WearerAxes.chin_direction(neutral, orientation)
            return orientation

        lowered = _capture(pipe, _DOWN, decisions, stop, events, accept=check_tilt)
        axes = _capture(pipe, _LEFT, decisions, stop, events,
                        accept=lambda orientation: WearerAxes.calibrate(neutral, lowered, orientation))
        if stop.is_set():
            raise InterruptedError("Motion test cancelled.")
        bridge = CalibratedMotionBridge(address, axes, settings, events)
        try:
            bridge.start(setup.pop_all(), pipe)
            yield bridge
        finally:
            bridge.close()
