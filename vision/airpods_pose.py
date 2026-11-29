"""Decode Pro 3 DEVMOTION6 orientation and map it to a wearer-calibrated frame."""

from dataclasses import dataclass
from math import atan2, degrees, sqrt
from struct import unpack_from

import numpy as np

from vision.gestures import MAX_GAP, Pose


SENSOR_HEADER = bytes.fromhex("04 00 04 00 17 00 00 00 10 00")
_MOTION_PAYLOAD_TAG = bytes.fromhex("3a 3e 08 10 1a 3a")
_RECORD_SIZE = 64
_MIN_NOD_RANGE = 6.0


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
    pitch_range: float = 16.0
    yaw_range: float = 18.0

    @classmethod
    def calibrate(cls, neutral: np.ndarray, lowered_chin: np.ndarray, turned_left: np.ndarray):
        return cls.from_directions(neutral, _rotation(neutral, lowered_chin), _rotation(neutral, turned_left))

    @classmethod
    def from_directions(cls, neutral: np.ndarray, pitch: np.ndarray, yaw: np.ndarray):
        pitch_size = float(np.linalg.norm(pitch))
        if not _MIN_NOD_RANGE <= pitch_size <= 65.0:
            raise ValueError("Try one comfortable nod with a slightly clearer chin dip.")
        pitch = pitch / pitch_size
        yaw_size = float(np.linalg.norm(yaw))
        if yaw_size < 7.0:
            raise ValueError("Turn your head a little farther left and try again.")
        if yaw_size > 65.0:
            raise ValueError("Use a smaller turn and try again.")
        yaw = yaw / yaw_size
        overlap = float(pitch @ yaw)
        if abs(overlap) > 0.5:
            raise ValueError("Lift your chin back to normal and turn only to the left. Use separate motions.")
        yaw -= overlap * pitch
        yaw /= np.linalg.norm(yaw)
        return cls(neutral, np.stack((pitch, yaw, np.cross(pitch, yaw))), pitch_size, yaw_size)

    def pose(self, quaternion: np.ndarray) -> Pose:
        pitch, yaw, roll = self.axes @ _rotation(self.neutral, quaternion)
        return Pose(float(pitch), float(yaw), float(roll))


def _continuous_samples(samples: list[OrientationSample]) -> list[OrientationSample]:
    valid = [sample for sample in samples if sample.quaternion is not None]
    for index in range(len(valid) - 1, 0, -1):
        if valid[index].timestamp_ns - valid[index - 1].timestamp_ns > MAX_GAP * 1e9:
            return valid[index:]
    return valid


def nod_direction(neutral: np.ndarray, samples: list[OrientationSample]) -> np.ndarray | None:
    """Learn the pitch direction from one dip that starts and ends near the saved rest."""
    valid = _continuous_samples(samples)
    if len(valid) < 9:
        return None
    vectors = np.array([_rotation(neutral, sample.quaternion) for sample in valid])
    at_rest = np.linalg.norm(vectors, axis=1) <= 3.0
    if not at_rest[-1]:
        return None
    departures = np.flatnonzero(at_rest[:-1] & ~at_rest[1:]) + 1
    for start in reversed(departures):
        end = start + int(np.argmax(at_rest[start:]))
        if end - start < 5 or valid[end].timestamp_ns - valid[start].timestamp_ns < 120_000_000:
            continue
        excursion = vectors[start:end]
        peak = int(np.argmax(np.linalg.norm(excursion, axis=1)))
        direction = excursion[max(0, peak - 1):peak + 2].mean(axis=0)
        if _MIN_NOD_RANGE <= np.linalg.norm(direction) <= 65:
            return direction
    return None


def shake_direction(
    neutral: np.ndarray, samples: list[OrientationSample], *, explain: bool = False,
) -> np.ndarray | None:
    """Estimate the axis and typical range from two side-to-side shakes."""
    valid = _continuous_samples(samples)
    if len(valid) < 25 or valid[-1].timestamp_ns - valid[0].timestamp_ns < 750_000_000:
        return None
    vectors = np.array([_rotation(neutral, sample.quaternion) for sample in valid])
    centered = vectors - np.mean(vectors, axis=0)
    _, spreads, directions = np.linalg.svd(centered, full_matrices=False)
    if spreads[0] ** 2 < 0.90 * float(spreads @ spreads):
        if explain:
            raise ValueError("Use one direction. Nod up and down or shake left and right, as shown above.")
        return None
    axis = directions[0]
    projected = vectors @ axis
    low, high = np.percentile(projected, (8, 92))
    span = high - low
    amplitude = span / 2
    if amplitude < 7.0:
        if explain:
            raise ValueError("Move a little farther if comfortable, and keep repeating.")
        return None
    if amplitude > 65.0:
        if explain:
            raise ValueError("Use a smaller movement and keep repeating.")
        return None

    low_band, high_band = low + span * 0.30, high - span * 0.30
    previous, pending, since = 0, 0, 0
    peaks = []
    for sample, angle in zip(valid, projected):
        side = -1 if angle <= low_band else 1 if angle >= high_band else 0
        if side != pending:
            pending, since = side, sample.timestamp_ns
        if side and side != previous and sample.timestamp_ns - since >= 40_000_000:
            peaks.append(angle)
            previous = side
        elif side and side == previous:
            peaks[-1] = side * max(side * peaks[-1], side * angle)
    if len(peaks) < 4:
        return None
    smaller_span = min(abs(second - first) for first, second in zip(peaks, peaks[1:]))
    learned_range = max(7.0, min(amplitude, smaller_span / 2))
    return learned_range * (axis if abs(high) >= abs(low) else -axis)
