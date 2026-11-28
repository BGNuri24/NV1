"""Head motion from a local OpenTrack UDP bridge, for example an AirPods head tracker.

Windows exposes no user-mode API for AirPods motion. A separate bridge program must stream
OpenTrack packets (six little-endian doubles: x, y, z, yaw, pitch, roll in degrees) to
localhost. This class has the same read interface as ``vision.camera.LocalCamera`` so the
existing calibration, gesture tracker and decision controls work unchanged. Motion samples
stay in memory and are never logged.
"""

import socket
import struct
from dataclasses import dataclass
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic

from config import MotionSettings
from vision.camera import CameraError
from vision.gestures import MAX_GAP, Pose

_PACKET = struct.Struct("<6d")
FIRST_SAMPLE_SECONDS = 5.0
STALL_SECONDS = 1.0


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
            pose = parse_packet(data)
            at = monotonic()
            with self.lock:
                if self.collecting and pose is not None:
                    self.latest = MotionSample(at, pose)

    def collect(self, enabled: bool) -> None:
        with self.lock:
            self.collecting = enabled
            self.latest = None
            self.waiting_since = monotonic() if enabled else None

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
                raise MotionError(
                    "No head motion from the AirPods bridge. Start the bridge and check that it sends "
                    f"OpenTrack UDP to 127.0.0.1:{self.settings.port}."
                )
            return None
        if now - latest.at > STALL_SECONDS:
            raise MotionError("AirPods head motion stopped streaming.")
        if latest.at <= after or now - latest.at > MAX_GAP:
            return None
        return latest
