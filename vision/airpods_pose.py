"""Decode Pro 3 DEVMOTION6 orientation and map it to a wearer-calibrated frame."""

from dataclasses import dataclass
from math import atan2, degrees, sqrt
from struct import unpack_from

import numpy as np

from vision.gestures import Pose


SENSOR_HEADER = bytes.fromhex("04 00 04 00 17 00 00 00 10 00")
_MOTION_PAYLOAD_TAG = bytes.fromhex("3a 3e 08 10 1a 3a")
_RECORD_SIZE = 64


@dataclass(frozen=True, slots=True)
class OrientationSample:
    timestamp_ns: int
    quaternion: np.ndarray | None


def motion_samples(packet: bytes) -> tuple[OrientationSample, ...]:
    """Read the ordered sensor records in a service-16 reply."""
    if (len(packet) < 80 or not packet.startswith(SENSOR_HEADER)
            or int.from_bytes(packet[10:12], "little") != len(packet) - 12 or packet[12] != 0x08):
        return ()
    # The first protobuf field is a variable-width sequence counter.
    for index in range(13, 23):
        if packet[index] < 0x80:
            break
    else:
        return ()
    if packet[index + 1:index + 3] not in (b"\x10\x01", b"\x10\x03"):
        return ()
    records = packet[index + 3:]
    if not records or len(records) % _RECORD_SIZE:
        return ()
    batches = [records[offset:offset + _RECORD_SIZE] for offset in range(0, len(records), _RECORD_SIZE)]
    if any(not record.startswith(_MOTION_PAYLOAD_TAG) for record in batches):
        return ()
    payloads = (record[len(_MOTION_PAYLOAD_TAG):] for record in batches)
    samples = tuple(OrientationSample(unpack_from("<Q", payload, 1)[0], _quaternion(payload)) for payload in payloads)
    if any(previous.timestamp_ns >= current.timestamp_ns for previous, current in zip(samples, samples[1:])):
        return ()
    return samples


def motion_quaternion(packet: bytes) -> np.ndarray | None:
    """Return the latest valid orientation from a reply."""
    return next((sample.quaternion for sample in reversed(motion_samples(packet)) if sample.quaternion is not None), None)


def _quaternion(payload: bytes) -> np.ndarray | None:
    if payload[0] != 1 or payload[9] != 3:
        return None
    vector = np.asarray(unpack_from("<3h", payload, 20), dtype=float) / 32768.0
    squared = float(vector @ vector)
    # The live stream can interleave zeroed orientation samples with valid ones.
    if not 0.0 < squared <= 1.01:
        return None
    q = np.append(vector, sqrt(max(0.0, 1.0 - squared)))
    return q / np.linalg.norm(q)


def _rotation(neutral: np.ndarray, current: np.ndarray) -> np.ndarray:
    """Return the shortest neutral-relative rotation vector in degrees."""
    nv, nw = neutral[:3], neutral[3]
    cv, cw = current[:3], current[3]
    relative = nw * cv - cw * nv - np.cross(nv, cv)
    scalar = float(nw * cw + nv @ cv)
    if scalar < 0.0:
        relative, scalar = -relative, -scalar
    size = float(np.linalg.norm(relative))
    if size < 1e-12:
        return relative
    return relative * (degrees(2.0 * atan2(size, scalar)) / size)


def stable_orientation(samples: list[np.ndarray]) -> np.ndarray:
    if len(samples) < 20:
        raise ValueError("Check that both AirPods are in your ears, then try this pose again.")
    first = samples[0]
    aligned = np.array([sample if sample @ first >= 0.0 else -sample for sample in samples])
    center = aligned.mean(axis=0)
    center /= np.linalg.norm(center)
    spread = np.linalg.norm([_rotation(center, sample) for sample in samples], axis=1)
    if np.percentile(spread, 90) > 5.0:
        raise ValueError("Try this pose again and hold still while it saves.")
    return center


@dataclass(frozen=True)
class WearerAxes:
    neutral: np.ndarray
    axes: np.ndarray

    @staticmethod
    def chin_direction(neutral: np.ndarray, lowered_chin: np.ndarray) -> np.ndarray:
        pitch = _rotation(neutral, lowered_chin)
        size = float(np.linalg.norm(pitch))
        if size < 8.0:
            raise ValueError("Tilt your chin a little farther down and try again.")
        if size > 65.0:
            raise ValueError("Use a smaller tilt and try again.")
        return pitch / size

    @classmethod
    def calibrate(cls, neutral: np.ndarray, lowered_chin: np.ndarray, turned_left: np.ndarray):
        pitch = cls.chin_direction(neutral, lowered_chin)
        yaw = _rotation(neutral, turned_left)
        yaw_size = float(np.linalg.norm(yaw))
        if yaw_size < 8.0:
            raise ValueError("Turn your head a little farther left and try again.")
        if yaw_size > 65.0:
            raise ValueError("Use a smaller turn and try again.")
        yaw /= yaw_size
        overlap = float(pitch @ yaw)
        if abs(overlap) > 0.5:
            raise ValueError("Lift your chin back to normal and turn only to the left. Use separate motions.")
        yaw -= overlap * pitch
        yaw /= np.linalg.norm(yaw)
        return cls(neutral, np.stack((pitch, yaw, np.cross(pitch, yaw))))

    def pose(self, quaternion: np.ndarray) -> Pose:
        pitch, yaw, roll = self.axes @ _rotation(self.neutral, quaternion)
        return Pose(float(pitch), float(yaw), float(roll))
