"""Probe and calibrate the local AirPods Pro 3 motion bridge."""

import argparse
import re
import socket
import sys
from time import monotonic

from vision.airpods_bridge import _MOTION_START, read_frames, motion_pipe, read_pose, stream_poses
from vision.airpods_pose import WearerAxes, motion_samples


def _address(value: str) -> int:
    value = value.replace(":", "").replace("-", "")
    if not re.fullmatch(r"[0-9a-fA-F]{12}", value):
        raise argparse.ArgumentTypeError("Enter the AirPods' 12-digit Bluetooth address.")
    return int(value, 16)


def _probe(address: int, seconds: float) -> tuple[int, int]:
    with motion_pipe(address) as pipe:
        packets = samples = 0
        for frame in read_frames(pipe, monotonic() + seconds):
            packets += 1
            samples += sum(sample.quaternion is not None for sample in motion_samples(frame))
        return packets, samples


def _capture_pose(pipe, prompt):
    import msvcrt

    while True:
        print(f"{prompt} Press Enter and hold still until the next prompt.", flush=True)
        while True:
            if msvcrt.kbhit():
                key = msvcrt.getwch()
                if key == "\x1b":
                    raise KeyboardInterrupt
                if key == "\r":
                    break
            for _ in read_frames(pipe, monotonic() + 0.1):
                pass
        print("Reading this pose…", flush=True)
        orientation, error = read_pose(pipe)
        if orientation is not None:
            return orientation
        print(error, flush=True)
        pipe.send(_MOTION_START)


def _forward(address: int) -> int:
    import msvcrt

    print("Connecting to the AirPods motion service. Wear both AirPods. Esc stops the bridge.", flush=True)
    with motion_pipe(address) as pipe, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
        while True:
            neutral = _capture_pose(pipe, "1. Look straight ahead.")
            pitch = _capture_pose(pipe, "2. Lower your chin about 20 degrees without turning.")
            yaw = _capture_pose(pipe, "3. Face forward again, then turn left about 20 degrees.")
            try:
                axes = WearerAxes.calibrate(neutral, pitch, yaw)
                break
            except ValueError as exc:
                print(exc, flush=True)
        print("Forwarding motion on 127.0.0.1:4242. Press Escape to stop.", flush=True)
        stream_poses(pipe, sender, axes, lambda: msvcrt.kbhit() and msvcrt.getwch() == "\x1b")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--address", type=_address, required=True, help="Bluetooth address of the paired AirPods")
    parser.add_argument("--seconds", type=float, default=8.0, help="Capture window after opening the channel")
    parser.add_argument("--forward", action="store_true", help="Calibrate, then send motion to the local NV1 dashboard")
    args = parser.parse_args(argv)
    if not 1.0 <= args.seconds <= 30.0:
        parser.error("--seconds must be between 1 and 30")
    if sys.platform != "win32":
        parser.error("This WPods probe runs on Windows")
    try:
        if args.forward:
            return _forward(args.address)
        packets, samples = _probe(args.address, args.seconds)
    except KeyboardInterrupt:
        return 0
    except (RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Received {packets} accessory packets and {samples} usable Pro 3 motion samples.")
    if not samples:
        print("Reconnect the AirPods and retry soon after they connect.")
        return 1
    print("Valid motion reached Windows. For guided calibration, open Devices > Test AirPods motion in NV1.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
