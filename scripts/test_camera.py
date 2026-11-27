"""Display local head orientation and gesture decisions without starting the speech pipeline."""

import argparse
import sys
from time import monotonic

from config import GestureSettings
from vision.camera import CameraError, LocalCamera, add_camera_options
from vision.gestures import Calibration, GestureTracker


def _list(limit: int) -> None:
    import cv2

    found = []
    for index in range(limit):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        try:
            if capture.isOpened():
                found.append(str(index))
        finally:
            capture.release()
    print("Available webcam indices: " + (", ".join(found) if found else "none in the probed range"))


def _preview(settings: GestureSettings) -> None:
    with LocalCamera(settings) as camera:
        cv = camera.estimator.cv
        title = "NV1 camera diagnostic"
        cv.namedWindow(title)
        calibration = Calibration()
        tracker = None
        last = monotonic()
        gesture_label = ""
        visible_until = 0.0
        try:
            while cv.getWindowProperty(title, cv.WND_PROP_VISIBLE) >= 1:
                sample = camera.read(last)
                if sample is not None:
                    last = sample.at
                    pose = sample.pose
                    image = cv.flip(sample.frame, 1)
                    lines = [f"Camera {settings.camera_index}   C: recalibrate   Q/Esc: close"]
                    if pose is None:
                        lines.append("Need one visible face")
                    else:
                        lines.append(f"Pitch {pose.pitch:+.1f}   Yaw {pose.yaw:+.1f}   Roll {pose.roll:+.1f} deg")
                    if tracker is None:
                        lines.append("Calibrating: face forward alone and hold still")
                        neutral = calibration.update(last, pose)
                        if neutral is not None:
                            tracker = GestureTracker(neutral, settings.sensitivity)
                    else:
                        gesture = tracker.update(last, pose)
                        lines.append(f"Movement phase: {tracker.phase.name.lower()}")
                        if gesture is not None:
                            gesture_label = gesture.name
                            visible_until = last + 1.2
                        if last < visible_until:
                            lines.append(gesture_label)
                    for row, line in enumerate(lines):
                        cv.putText(image, line, (10, 25 + row * 28), cv.FONT_HERSHEY_SIMPLEX,
                                   0.55, (0, 0, 0), 4, cv.LINE_AA)
                        cv.putText(image, line, (10, 25 + row * 28), cv.FONT_HERSHEY_SIMPLEX,
                                   0.55, (220, 255, 220), 1, cv.LINE_AA)
                    cv.imshow(title, image)
                key = cv.waitKey(10) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if key in (ord("c"), ord("C")):
                    calibration = Calibration()
                    tracker = None
                    visible_until = 0.0
        finally:
            cv.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_camera_options(parser)
    parser.add_argument("--list", action="store_true", help="Probe local Windows camera indices.")
    parser.add_argument("--limit", type=int, default=5, help="Probe indices 0 through this number minus one.")
    args = parser.parse_args(argv)
    try:
        if args.list:
            if not 1 <= args.limit <= 32:
                raise ValueError("Choose a camera probe limit between 1 and 32.")
            _list(args.limit)
        elif args.camera is None:
            parser.error("Select an explicit --camera INDEX or use --list.")
        else:
            _preview(GestureSettings(args.camera, args.face_model, args.gesture_sensitivity))
        return 0
    except (CameraError, ImportError, OSError, ValueError) as exc:
        print(f"Camera diagnostic failed: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
