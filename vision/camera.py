"""Local camera capture and MediaPipe facial orientation estimation."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass
from math import atan2, degrees, hypot
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic

import numpy as np

from config import FACE_MODEL, GestureSettings
from vision.gestures import MAX_GAP, Pose


class CameraError(RuntimeError):
    pass


def add_camera_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--camera", type=int, metavar="INDEX", help="Enable gestures with this local webcam index.")
    parser.add_argument("--face-model", type=Path, default=FACE_MODEL, help="Path to the local Face Landmarker task.")
    parser.add_argument("--gesture-sensitivity", type=float, default=1.0, help="0.65 to 1.5. Higher needs less motion.")


def orientation(result) -> Pose | None:
    matrices = result.facial_transformation_matrixes
    if len(result.face_landmarks) != 1 or len(matrices) != 1:
        return None
    matrix = np.asarray(matrices[0])
    if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
        return None
    # The canonical face-to-camera transform contains rotation and a uniform scale.
    rotation = matrix[:3, :3]
    scales = np.linalg.norm(rotation, axis=0)
    if np.min(scales) < 1e-6:
        return None
    rotation = rotation / scales
    if np.linalg.det(rotation) < 0.95 or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.03):
        return None
    return Pose(
        degrees(atan2(rotation[2, 1], rotation[2, 2])),
        degrees(atan2(-rotation[2, 0], hypot(rotation[0, 0], rotation[1, 0]))),
        degrees(atan2(rotation[1, 0], rotation[0, 0])),
    )


class FaceEstimator:
    def __init__(self, model: Path) -> None:
        if not model.is_file():
            raise CameraError("Face Landmarker model is missing. Follow the Stage 5 setup in README.md.")
        try:
            import cv2
            import mediapipe as mp

            self.cv = cv2
            self.mp = mp
            vision = mp.tasks.vision
            self.detector = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_buffer=model.read_bytes()),
                num_faces=2,
                min_face_detection_confidence=0.7,
                min_face_presence_confidence=0.7,
                output_facial_transformation_matrixes=True,
            ))
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise CameraError("Cannot load local vision dependencies or model. Check the Stage 5 installation.") from exc

    def estimate(self, frame) -> Pose | None:
        rgb = self.cv.cvtColor(frame, self.cv.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        return orientation(self.detector.detect(image))

    def close(self) -> None:
        self.detector.close()


@dataclass(frozen=True, slots=True)
class Observation:
    at: float
    frame: np.ndarray
    pose: Pose | None


class LocalCamera:
    """Drain the selected camera continuously. Only the latest frame can reach inference."""

    def __init__(self, settings: GestureSettings):
        self.settings = settings
        self.stop = Event()
        self.lock = Lock()
        self.collecting = True
        self.waiting_since: float | None = None
        self.latest: tuple[float, np.ndarray] | None = None
        self.failure = ""
        self.resources = ExitStack()

    def __enter__(self):
        try:
            self.estimator = FaceEstimator(self.settings.model)
            self.resources.callback(self.estimator.close)
            self.waiting_since = monotonic()
            self.reader = Thread(target=self._capture, name="local-webcam", daemon=True)
            self.reader.start()
            self.resources.callback(self._stop_reader)
            return self
        except BaseException:
            self.resources.close()
            raise

    def __exit__(self, *args):
        self.resources.close()

    def _stop_reader(self) -> None:
        self.stop.set()
        self.reader.join(timeout=1)
        with self.lock:
            self.latest = None

    def collect(self, enabled: bool) -> None:
        with self.lock:
            self.collecting = enabled
            self.latest = None
            self.waiting_since = monotonic() if enabled else None

    def _capture(self) -> None:
        cv = self.estimator.cv
        capture = None
        try:
            capture = cv.VideoCapture(self.settings.camera_index, cv.CAP_DSHOW)
            if not capture.isOpened():
                raise CameraError(f"Cannot open webcam {self.settings.camera_index}. Check the index and camera access.")
            while not self.stop.is_set():
                at = monotonic()
                ok, frame = capture.read()
                if not ok or frame is None or not frame.size:
                    raise CameraError("The webcam stopped delivering frames.")
                with self.lock:
                    if self.collecting and not self.stop.is_set():
                        if self.latest is None or not np.array_equal(frame, self.latest[1]):
                            self.latest = at, frame
                del frame
        except Exception as exc:
            with self.lock:
                self.failure = str(exc) if isinstance(exc, CameraError) else "Webcam capture failed."
                self.latest = None
        finally:
            if capture is not None:
                capture.release()

    def read(self, after: float) -> Observation | None:
        """Process at most one fresh frame captured strictly after the supplied boundary."""
        with self.lock:
            if self.failure:
                raise CameraError(self.failure)
            latest = self.latest
            waiting_since = self.waiting_since
        now = monotonic()
        if latest is None:
            if waiting_since is not None and now - waiting_since > 5:
                raise CameraError("Timed out waiting for webcam frames.")
            return None
        at, frame = latest
        if now - at > 1:
            raise CameraError("Webcam frames stalled.")
        if at <= after or now - at > MAX_GAP:
            return None
        try:
            pose = self.estimator.estimate(frame)
        except Exception as exc:
            raise CameraError("Local face landmark detection failed.") from exc
        with self.lock:
            if self.failure:
                raise CameraError(self.failure)
        if monotonic() - at > MAX_GAP:
            pose = None
        return Observation(at, frame, pose)
