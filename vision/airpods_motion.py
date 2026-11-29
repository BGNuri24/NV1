"""Head motion from a local OpenTrack UDP bridge, for example an AirPods head tracker.

Windows exposes no user-mode API for AirPods motion. A separate bridge program must stream
OpenTrack packets (six little-endian doubles: x, y, z, yaw, pitch, roll in degrees) to
localhost. This class has the same read interface as ``vision.camera.LocalCamera`` so the
existing calibration, gesture tracker and decision controls work unchanged. Motion samples
stay in memory and are never logged.
"""

import socket
import struct
from collections import deque
from dataclasses import dataclass
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic

from config import MotionSettings
from vision.camera import CameraError
from vision.gestures import MAX_GAP, AirPodsGestureTracker, Pose

_PACKET = struct.Struct("<6d")
FIRST_SAMPLE_SECONDS = 5.0
STALL_SECONDS = 1.0
SAMPLE_MAX_AGE = 0.5


class MotionError(CameraError):
    """The head-motion bridge is missing, silent, or stopped streaming."""


@dataclass(frozen=True, slots=True)
class MotionSample:
    at: float
    pose: Pose | None


def parse_packet(data: bytes) -> Pose | None:
    if len(data) != _PACKET.size:
        return None
    _x, _y, _z, yaw, pitch, roll = _PACKET.unpack(data)
    if not all(isfinite(value) for value in (yaw, pitch, roll)):
        return None
    return Pose(pitch, yaw, roll)


class AirPodsMotion:
    """Listen on 127.0.0.1 only. The latest sample is kept only while a decision is armed."""

    def __init__(self, settings: MotionSettings, *, sock: socket.socket | None = None) -> None:
        self.settings = settings
        self.stop = Event()
        self.lock = Lock()
        self.collecting = True
        self.waiting_since: float | None = None
        self.latest: MotionSample | None = None
        self.failure = ""
        self._sock = sock
        self._reader: Thread | None = None

    def __enter__(self):
        if self._sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.bind(("127.0.0.1", self.settings.port))
            except OSError as exc:
                sock.close()
                raise MotionError(
                    f"Cannot listen for head motion on 127.0.0.1:{self.settings.port}. Close other trackers using it."
                ) from exc
            self._sock = sock
        self._sock.settimeout(0.1)
        self.waiting_since = monotonic()
        self._reader = Thread(target=self._receive, name="airpods-motion", daemon=True)
        self._reader.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop.set()
        if self._reader is not None:
            self._reader.join(timeout=1)
        if self._sock is not None:
            self._sock.close()
        with self.lock:
            self.latest = None

    def _receive(self) -> None:
        while not self.stop.is_set():
            try:
                data = self._sock.recv(256)
            except TimeoutError:
                continue
            except OSError:
                if not self.stop.is_set():
                    with self.lock:
                        self.failure = "The head-motion bridge connection closed."
                return
            if (pose := parse_packet(data)) is not None:
                self.publish(pose)

    def publish(self, pose: Pose) -> None:
        with self.lock:
            if self.collecting:
                self.latest = MotionSample(monotonic(), pose)

    def collect(self, enabled: bool) -> None:
        with self.lock:
            self.collecting = enabled
            self._discard_samples()
            self.waiting_since = monotonic() if enabled else None

    def _discard_samples(self):
        self.latest = None

    def read(self, after: float) -> MotionSample | None:
        """Return the latest sample received strictly after ``after``, or None if none is fresh."""
        with self.lock:
            if self.failure:
                raise MotionError(self.failure)
            latest = self.latest
            waiting_since = self.waiting_since
        now = monotonic()
        if latest is None:
            if waiting_since is not None and now - waiting_since > FIRST_SAMPLE_SECONDS:
                raise MotionError(self._missing_samples_message())
            return None
        if now - latest.at > STALL_SECONDS:
            raise MotionError("AirPods head motion stopped streaming.")
        if latest.at <= after or now - latest.at > MAX_GAP:
            return None
        return latest

    def _missing_samples_message(self) -> str:
        return ("No head motion from the AirPods bridge. Start the bridge and check that it sends "
                f"OpenTrack UDP to 127.0.0.1:{self.settings.port}.")


class CalibratedAirPodsMotion(AirPodsMotion):
    """Receive poses directly from the dashboard's WPods reader."""

    # Sensor-stamped records arrive in Bluetooth batches, so the oldest record in a batch can be
    # a few hundred milliseconds old on arrival. Gaps between samples still use MAX_GAP.
    max_age = SAMPLE_MAX_AGE

    def __init__(self, settings: MotionSettings, *, pitch_range: float = 16.0, yaw_range: float = 18.0):
        super().__init__(settings)
        self.pitch_range = pitch_range
        self.yaw_range = yaw_range
        self.samples: deque[MotionSample] = deque(maxlen=32)

    def gesture_tracker(self, sensitivity: float, *, verifying: bool = False) -> AirPodsGestureTracker:
        # During setup the wearer just taught a resting pose. Keep the check near that reference
        # so pausing at the end of a teaching movement cannot arm the next step.
        return AirPodsGestureTracker(sensitivity, pitch_range=self.pitch_range, yaw_range=self.yaw_range,
                                     max_rest_offset=6.0 if verifying else 30.0)

    def _discard_samples(self):
        super()._discard_samples()
        self.samples.clear()

    def publish(self, pose: Pose) -> None:
        self.publish_batch((MotionSample(monotonic(), pose),))

    def publish_batch(self, samples: tuple[MotionSample, ...]) -> None:
        with self.lock:
            if not self.collecting or self.waiting_since is None:
                return
            for sample in samples:
                # Batches can straddle the start of a decision or overlap by a few ms.
                if sample.at > self.waiting_since and (self.latest is None or sample.at > self.latest.at):
                    self.latest = sample
                    self.samples.append(sample)

    def read(self, after: float) -> MotionSample | None:
        with self.lock:
            if self.failure:
                raise MotionError(self.failure)
            threshold = max(after, monotonic() - self.max_age)
            while self.samples and self.samples[0].at <= threshold:
                self.samples.popleft()
            return self.samples.popleft() if self.samples else None

    def fail(self, message: str) -> None:
        with self.lock:
            self.failure = message
            self._discard_samples()

    def interrupt(self) -> None:
        with self.lock:
            self._discard_samples()

    def reset_stream(self) -> None:
        with self.lock:
            self.failure = ""
            self._discard_samples()
        self.stop.clear()
