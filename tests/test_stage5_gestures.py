import io
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from math import cos, pi, radians, sin
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from ai.reconstruction import ReconstructionResult, Suggestion
from ai.transcription import Transcript
from audio.wav import AudioClip
from config import GestureSettings
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State
from interface.gesture_controls import GestureControls, GestureDecision
from interface.terminal import WindowsKeyboard, _read_choice, _run
from vision.camera import CameraError, LocalCamera, Observation, orientation
from vision.gestures import AirPodsGestureTracker, Calibration, Gesture, GestureTracker, Pose


CENTER = Pose(0, 0, 0)
FRAME = np.zeros((8, 8, 3), dtype=np.uint8)


def movement(axis, amplitude=18):
    values = [0] * 10 + [4, 9] + [amplitude] * 4 + [8, 0, -8] + [-amplitude] * 4 + [-8] + [0] * 6
    return [replace(CENTER, **{axis: angle}) for angle in values]


def detect(poses, sensitivity=1.0):
    tracker = GestureTracker(CENTER, sensitivity)
    return [event for i, pose in enumerate(poses) if (event := tracker.update(i * 0.05, pose)) is not None]


class GestureTests(unittest.TestCase):
    def test_gentler_calibration_recognizes_smaller_deliberate_movements(self):
        nod = [Pose(7.5 * sin(pi * i / 20), 0, 0) for i in range(21)]
        shake = [Pose(0, 8 * sin(2 * pi * i / 24), 0) for i in range(25)]
        for motion, expected in ((nod, Gesture.NOD), (shake, Gesture.SHAKE)):
            trace = [CENTER] * 12 + motion + [CENTER] * 12
            for ranges, result in (({}, []), ({"pitch_range": 9, "yaw_range": 10}, [expected])):
                with self.subTest(expected=expected, ranges=ranges):
                    tracker = AirPodsGestureTracker(1.0, **ranges)
                    detections = [event for i, pose in enumerate(trace)
                                  if (event := tracker.update(i * 0.04, pose)) is not None]
                    self.assertEqual(detections, result)

    def test_airpods_single_smooth_nod_allows_either_axis_sign_and_different_paces(self):
        for direction, steps in [(-1, 13), (1, 24)]:
            with self.subTest(direction=direction, steps=steps):
                tracker = AirPodsGestureTracker(1.0)
                nod = [Pose(12 * direction * sin(pi * i / steps), 2 * sin(pi * i / steps), 0)
                       for i in range(steps + 1)]
                trace = [CENTER] * 12 + nod + [CENTER] * 12
                decisions = [event for i, pose in enumerate(trace)
                             if (event := tracker.update(i * 0.04, pose)) is not None]
                self.assertEqual(decisions, [Gesture.NOD])

    def test_airpods_shake_allows_either_side_and_an_uneven_sweep(self):
        for direction in (-1, 1):
            with self.subTest(direction=direction):
                tracker = AirPodsGestureTracker(1.0)
                motion = [0, 4, 8, 13, 15, 16, 14, 12, 8, 5, 0, -4, -6, -7, -7]
                trace = [CENTER] * 12 + [Pose(0, direction * yaw, 0) for yaw in motion]
                decisions = [event for i, pose in enumerate(trace)
                             if (event := tracker.update(i * 0.04, pose)) is not None]
                self.assertEqual(decisions, [Gesture.SHAKE])

    def test_airpods_resting_offset_and_single_tilt_cannot_confirm(self):
        tracker = AirPodsGestureTracker(1.0)
        rest = Pose(16, -9, 4)
        trace = [rest] * 16 + [replace(rest, pitch=33)] * 8 + [rest] * 20
        self.assertTrue(all(tracker.update(i * 0.04, pose) is None for i, pose in enumerate(trace)))

    def test_airpods_recover_from_a_miss_at_a_slightly_shifted_resting_position(self):
        tracker = AirPodsGestureTracker(1.0)
        shifted = Pose(5, 0, 0)
        mixed = [Pose(10, 10, 0)] * 4
        nod = [replace(shifted, pitch=shifted.pitch + 13 * sin(pi * i / 20)) for i in range(21)]
        trace = [CENTER] * 16 + mixed + [shifted] * 14 + nod + [shifted] * 12
        detected = [(i, event) for i, pose in enumerate(trace)
                    if (event := tracker.update(i * 0.04, pose)) is not None]
        self.assertEqual([event for _, event in detected], [Gesture.NOD])
        self.assertGreaterEqual(detected[0][0], 16 + len(mixed) + 14)

    def test_airpods_tell_a_slow_nod_from_a_held_glance(self):
        down = [14 * i / 12 for i in range(13)]
        up = [14 * (1 - i / 29) for i in range(1, 30)]
        for pause, expected in (([], [Gesture.NOD]), ([14, 14.1, 14.2, 13.95] * 4, [])):
            tracker = AirPodsGestureTracker(1.0, pitch_range=11, yaw_range=12)
            trace = [0] * 15 + down + pause + up + [0] * 12
            detected = [event for i, angle in enumerate(trace)
                        if (event := tracker.update(i * 0.04, Pose(angle, 0, 0))) is not None]
            self.assertEqual(detected, expected)

    def test_nod_and_shake_require_two_excursions_and_a_return(self):
        self.assertEqual(detect(movement("pitch")), [Gesture.NOD])
        self.assertEqual(detect(movement("yaw", -20)), [Gesture.SHAKE])
        self.assertEqual(detect(movement("pitch")[:-6]), [])
        self.assertEqual(detect([CENTER] * 10 + [Pose(17, 0, 0)] * 15 + [CENTER] * 15), [])

    def test_normal_speech_jitter_looking_away_diagonal_and_single_frame_spikes(self):
        for trace in (
            [Pose(4 * sin(i), 5 * cos(i), 2) for i in range(100)],
            movement("yaw", 48),
            [Pose(p.pitch, p.pitch, 0) for p in movement("pitch")],
            [CENTER] * 12 + [Pose(16, 0, 0), Pose(-15, 0, 0)] + [CENTER] * 12,
        ):
            self.assertEqual(detect(trace), [])

    def test_missing_face_interrupts_motion_and_cooldown_suppresses_repetition(self):
        trace = movement("pitch")
        self.assertEqual(detect(trace[:16] + [None] + trace[16:]), [])
        self.assertEqual(detect(trace * 2), [Gesture.NOD])
        self.assertEqual(detect(trace + [CENTER] * 32 + trace), [Gesture.NOD, Gesture.NOD])

    def test_sensitivity_changes_amplitude_threshold(self):
        self.assertEqual(detect(movement("pitch", 9)), [])
        self.assertEqual(detect(movement("pitch", 9), sensitivity=1.5), [Gesture.NOD])
        with self.assertRaises(ValueError):
            GestureSettings(0, sensitivity=float("nan"))

    def test_calibration_requires_contiguous_stable_frontal_samples(self):
        calibration = Calibration()
        for i in range(12):
            self.assertIsNone(calibration.update(i * 0.06, CENTER))
        self.assertIsNone(calibration.update(0.8, None))
        for i in range(25):
            self.assertIsNone(calibration.update(1 + i * 0.05, Pose(10 * (-1)**i, 0, 0)))
        self.assertIsNone(calibration.update(2.4, Pose(0, 45, 0)))
        neutral = Pose(5, -4, 2)
        for i in range(21):
            result = calibration.update(3 + i * 0.05, neutral)
        self.assertEqual(result, neutral)

    def test_orientation_from_scaled_rotation_and_ambiguous_faces(self):
        pitch, yaw = radians(13), radians(-9)
        rx = np.array([[1, 0, 0], [0, cos(pitch), -sin(pitch)], [0, sin(pitch), cos(pitch)]])
        ry = np.array([[cos(yaw), 0, sin(yaw)], [0, 1, 0], [-sin(yaw), 0, cos(yaw)]])
        matrix = np.eye(4)
        matrix[:3, :3] = 2 * ry @ rx
        result = SimpleNamespace(face_landmarks=[[object()]], facial_transformation_matrixes=[matrix])
        pose = orientation(result)
        self.assertAlmostEqual(pose.pitch, 13)
        self.assertAlmostEqual(pose.yaw, -9)
        matrix[0, 0] = float("nan")
        self.assertIsNone(orientation(result))
        result.face_landmarks.append([object()])
        self.assertIsNone(orientation(result))


class DecisionTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.
        self.camera = Mock()
        self.controls = GestureControls(self.camera, GestureTracker(CENTER, 1))
        self.token = Confirmation(uuid4(), uuid4(), 130.)
        clock = patch("interface.gesture_controls.monotonic", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def feed(self, poses):
        events = []
        for pose in poses:
            self.now += 0.05
            self.camera.read.return_value = Observation(self.now, FRAME, pose)
            event = self.controls.poll()
            if event:
                events.append(event)
        return events

    def test_candidate_switch_drops_partial_pattern_and_events_are_one_shot(self):
        trace = movement("pitch")
        self.assertEqual(self.feed(trace), [])
        self.camera.read.assert_not_called()
        self.controls.arm(self.token)
        self.assertEqual(self.feed(trace[:16]), [])
        next_token = replace(self.token, candidate_id=uuid4())
        self.controls.arm(next_token)
        self.assertEqual(self.feed(trace[16:]), [])
        events = self.feed(trace + trace)
        self.assertEqual([(e.confirmation, e.decision) for e in events], [(next_token, Decision.CONFIRM)])

    def test_lost_face_stale_frames_and_disconnect_fail_closed(self):
        with redirect_stdout(io.StringIO()):
            for lost in (None, Pose(0, 55, 0)):
                self.controls.arm(self.token)
                self.assertEqual(self.feed(movement("pitch")[:16] + [lost] + movement("pitch")), [])
            self.controls.arm(self.token)
            self.feed([CENTER] * 10)
            self.now += 1
            self.assertEqual(self.feed(movement("pitch")), [])
            self.controls.arm(self.token)
            self.camera.read.side_effect = CameraError("Disconnected.")
            self.assertIsNone(self.controls.poll())
            self.assertTrue(self.controls.failed)

    def test_camera_read_skips_pre_preview_frame_and_detects_stall(self):
        camera = LocalCamera(GestureSettings(1))
        camera.estimator = Mock()
        camera.latest = (100., FRAME)
        with patch("vision.camera.monotonic", return_value=100.1):
            self.assertIsNone(camera.read(100.05))
        camera.estimator.estimate.assert_not_called()
        with patch("vision.camera.monotonic", return_value=102), self.assertRaises(CameraError):
            camera.read(99)

    def test_frozen_frames_do_not_refresh_timestamp_and_capture_is_released(self):
        camera = LocalCamera(GestureSettings(3))
        camera.estimator = Mock()
        capture = camera.estimator.cv.VideoCapture.return_value
        timestamps = []

        def read():
            if camera.latest:
                timestamps.append(camera.latest[0])
            if len(timestamps) == 2:
                return False, None
            return True, FRAME.copy()

        capture.read.side_effect = read
        with patch("vision.camera.monotonic", side_effect=[1., 2., 3.]):
            camera._capture()
        self.assertEqual(timestamps, [1., 1.])
        capture.release.assert_called_once()
        with self.assertRaises(CameraError):
            camera.read(0)

    def test_keyboard_accepts_current_code_after_stale_gesture_events(self):
        keyboard = Mock()
        keyboard.read_command.side_effect = [
            GestureDecision(replace(self.token, candidate_id=uuid4()), Decision.CONFIRM, self.now),
            GestureDecision(self.token, Decision.CONFIRM, self.now - 1),
            "n 7",
        ]
        with patch("interface.terminal.monotonic", return_value=self.now):
            self.assertEqual(_read_choice(keyboard, self.token, 7, None), "n 7")

    def test_expired_candidate_discards_full_gesture(self):
        self.controls.arm(replace(self.token, expires_at=self.now + 0.7))
        self.assertEqual(self.feed(movement("pitch")), [])

    def test_terminal_reads_gesture_without_a_keystroke_and_prioritizes_escape(self):
        keyboard = object.__new__(WindowsKeyboard)
        event = GestureDecision(self.token, Decision.CONFIRM, self.now)
        poll = Mock(return_value=event)
        with redirect_stdout(io.StringIO()), patch.object(keyboard, "_key", side_effect=[None, "\x1b"]):
            self.assertIs(keyboard.read_command("", poll_gesture=poll), event)
            self.assertEqual(keyboard.read_command("", poll_gesture=poll), "\x1b")
        poll.assert_called_once()

    def test_workflow_shake_then_nod_delivers_only_the_second_preview(self):
        audio, asr, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        synthesis.synthesize.return_value = AudioClip(np.ones((64, 1), dtype=np.float32), 24000)
        asr.transcribe.return_value = Transcript("test", "transcribed", "test", "test", "en", 1, 0.1)
        reconstruction.reconstruct.return_value = ReconstructionResult(
            original_transcript="test",
            suggestions=tuple(Suggestion(id=uuid4(), proposed_sentence=t) for t in ("One.", "Two.")),
            clarification_required=False, clarification_question=None,
        )
        workflow = CommunicationWorkflow(audio, asr, reconstruction, synthesis, clock=lambda: self.now)
        keyboard = Mock()
        keyboard.during_operation.side_effect = lambda stop: nullcontext()
        commands = iter(["", "shake", "nod", "q"])

        def command(prompt, **options):
            action = next(commands)
            if action in ("", "q"):
                return action
            self.assertIs(workflow.state, State.AWAITING_CONFIRMATION)
            audio._play_confirmed.assert_not_called()
            poses = [CENTER] * 30 + movement("yaw" if action == "shake" else "pitch")
            for pose in poses:
                self.now += 0.05
                self.camera.read.return_value = Observation(self.now, FRAME, pose)
                event = options["poll_gesture"]()
                if event is not None:
                    return event
            self.fail("Expected a deliberate gesture")

        keyboard.read_command.side_effect = command
        with redirect_stdout(io.StringIO()), patch("interface.terminal.monotonic", side_effect=lambda: self.now):
            self.assertEqual(_run(workflow, keyboard, 1, self.controls), 0)
        audio._play_confirmed.assert_called_once()
        self.assertEqual(audio.play_preview.call_count, 2)
        self.assertIs(audio._play_confirmed.call_args.args[1], audio.play_preview.call_args.args[1])
        self.assertIs(workflow.state, State.IDLE)
