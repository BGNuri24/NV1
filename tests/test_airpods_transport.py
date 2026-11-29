import struct
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import replace
from math import cos, pi, radians, sin
from queue import Queue
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial.transform import Rotation

from config import AudioSettings, ListeningSettings, MotionSettings
from core.workflow import Decision
from interface.airpods_calibration import CalibratedMotionBridge, MotionCalibrationRejected, _forward_motion, guided_motion
from interface.dashboard_runtime import SessionOptions, _gesture_step, worker
from scripts import probe_airpods_motion as probe
from vision import airpods_bridge as bridge
from vision.gestures import Calibration, Gesture, Phase, Pose
from vision.airpods_motion import MotionSample
from vision.airpods_pose import (
    SENSOR_HEADER, OrientationSample, WearerAxes, motion_quaternion, motion_samples, nod_direction,
    shake_direction, stable_orientation,
)


PAYLOAD = b"\x01" + bytes(8) + b"\x03" + bytes(10) + struct.pack("<3h", 1000, 0, 0) + bytes(32)
INNER = bytes.fromhex("10 03 3a 3e 08 10 1a 3a") + PAYLOAD
SENSOR = SENSOR_HEADER + struct.pack("<H", 69) + bytes.fromhex("08 f5 0f") + INNER
SHORT_SENSOR = SENSOR_HEADER + struct.pack("<H", 68) + bytes.fromhex("08 23") + INNER
LONG_SENSOR = SENSOR_HEADER + struct.pack("<H", 70) + bytes.fromhex("08 80 80 01") + INNER
ALTERNATE_LOG_SENSOR = SENSOR[:-65] + b"\x01" + SENSOR[-64:]


def batch_frame(ticks):
    records = b"".join(INNER[-64:-58] + PAYLOAD[:1] + struct.pack("<Q", tick) + PAYLOAD[9:] for tick in ticks)
    envelope = b"\x08\xf5\x0f\x10\x01" + records
    return SENSOR_HEADER + struct.pack("<H", len(envelope)) + envelope


class AirPodsTransportTests(unittest.TestCase):
    def test_single_pair_matches_its_windows_endpoint_and_rejects_unrelated_output(self):
        result = Mock(stdout="0123456789AB|Pat’s AirPods Pro\n")
        with patch.object(bridge.sys, "platform", "win32"), \
                patch.object(bridge.subprocess, "CREATE_NO_WINDOW", 0, create=True), \
                patch.object(bridge.subprocess, "run", return_value=result):
            self.assertEqual(bridge.paired_airpods_address(None),
                             bridge.paired_airpods_address("Headphones (Pat's AirPods Pro)"))
            with self.assertRaisesRegex(RuntimeError, "select their private output"):
                bridge.paired_airpods_address("Speakers (Realtek(R) Audio)")

    def test_sensor_frames_require_the_expected_header_and_length(self):
        self.assertIsNotNone(motion_quaternion(SENSOR))
        self.assertIsNotNone(motion_quaternion(SHORT_SENSOR))
        self.assertIsNotNone(motion_quaternion(LONG_SENSOR))
        np.testing.assert_array_equal(motion_quaternion(ALTERNATE_LOG_SENSOR), motion_quaternion(SENSOR))
        self.assertIsNone(motion_quaternion(SENSOR[:43] + bytes(6) + SENSOR[49:]))
        self.assertIsNone(motion_quaternion(LONG_SENSOR[:15] + b"\x80" + LONG_SENSOR[16:]))
        self.assertIsNone(motion_quaternion(SENSOR[:-1]))
        self.assertIsNone(motion_quaternion(SENSOR_HEADER + b"\x09\x00" + bytes(9)))
        self.assertIsNone(motion_quaternion(b"\x00" + SENSOR[1:]))

    def test_live_batch_layout_preserves_samples_and_rejects_reversed_ticks(self):
        ticks = [20_000_000 * index for index in range(10)]
        packet = batch_frame(ticks)
        self.assertEqual(len(packet), 657)
        self.assertEqual([sample.timestamp_ns for sample in motion_samples(packet)], ticks)
        self.assertTrue(all(sample.quaternion is not None for sample in motion_samples(packet)))
        self.assertEqual(motion_samples(batch_frame(ticks[::-1])), ())
        self.assertEqual(motion_samples(packet[:-1]), ())

    def test_stream_uses_device_spacing_for_samples_arriving_in_one_packet(self):
        axes, publish = Mock(), Mock()
        axes.pose.return_value = Pose(0, 0, 0)
        cancelled = Mock(side_effect=(False, True))
        with patch.object(bridge, "read_frames", return_value=[batch_frame((40_000_000, 60_000_000))]), \
                patch.object(bridge, "monotonic", return_value=20.0):
            bridge.stream_motion(Mock(), axes, cancelled, publish)
        publish.assert_called_once_with((MotionSample(19.98, Pose(0, 0, 0)), MotionSample(20.0, Pose(0, 0, 0))))

    def test_probe_opens_the_selected_device_and_counts_motion_only(self):
        with patch.object(bridge, "_WPodsPipe") as pipe:
            attachment = pipe.return_value.__enter__.return_value
            attachment.receive.side_effect = [b"\x02\0\0\0\0", b"\x00\x01\0\x04\0", None,
                                              b"\x00" + SENSOR, b"\x00" + SHORT_SENSOR, None]
            address = probe._address("01:23:45:67:89:AB")
            self.assertEqual(probe._probe(address, 8), (2, 2))
        self.assertEqual([call.args[0] for call in attachment.send.call_args_list],
                         [struct.pack("<2sQ", b"AP", address), bridge._HANDSHAKE, bridge._MOTION_START, bridge._MOTION_STOP])

    def test_busy_channel_has_an_actionable_error(self):
        with patch.object(bridge, "_WPodsPipe") as pipe:
            attachment = pipe.return_value.__enter__.return_value
            attachment.receive.return_value = struct.pack("<Bi", 2, 170)
            with self.assertRaisesRegex(RuntimeError, "Exit the WPods tray app"):
                probe._probe(0x0123456789AB, 8)
        attachment.send.assert_called_once()

    def test_a_sparse_first_capture_does_not_abort_calibration(self):
        quaternion = motion_quaternion(LONG_SENSOR)
        stamps = iter(range(30))
        with patch.object(bridge, "read_frames", side_effect=([LONG_SENSOR] * 3, [LONG_SENSOR] * 27)) as frames, \
                patch.object(bridge, "motion_samples",
                             side_effect=lambda _: [OrientationSample(next(stamps) * 20_000_000, quaternion)]):
            orientation, error = bridge.read_pose(object())
        self.assertIsNone(error)
        np.testing.assert_allclose(orientation, motion_quaternion(LONG_SENSOR))
        self.assertEqual(frames.call_count, 2)

    def test_resting_position_reports_missing_motion_without_waiting_for_full_timeout(self):
        now = 0.0

        def empty(_pipe, deadline):
            nonlocal now
            now = deadline
            return ()

        with patch.object(bridge, "monotonic", side_effect=lambda: now), \
                patch.object(bridge, "read_frames", side_effect=empty):
            orientation, error = bridge.read_pose(object())
        self.assertIsNone(orientation)
        self.assertIn("Reseat both AirPods", error)
        self.assertLess(now, 3.25)

    def test_bridge_retries_a_stall_and_only_forwards_new_samples(self):
        pipe, sender = Mock(), Mock()
        axes = Mock()
        axes.pose.return_value = Mock(yaw=2, pitch=1, roll=3)
        cancelled = Mock(side_effect=(False, False, True))
        with patch.object(bridge, "monotonic", side_effect=(0, 0, 1.1, 1.1, 1.2, 1.2)), \
                patch.object(bridge, "read_frames", side_effect=([], [LONG_SENSOR])):
            bridge.stream_poses(pipe, sender, axes, cancelled, notify=Mock())
        pipe.send.assert_called_once_with(bridge._MOTION_START[:13] + b"\x96" + bridge._MOTION_START[14:])
        sender.sendto.assert_called_once_with(struct.pack("<6d", 0, 0, 0, 2, 1, 3), ("127.0.0.1", 4242))

    def test_calibrated_axes_distinguish_nod_and_shake(self):
        delta = radians(10)
        neutral = stable_orientation([np.array([0.0, 0.0, 0.0, 1.0])] * 30)
        pitch = np.array([0.0, 0.0, sin(delta), cos(delta)])
        yaw = np.array([sin(delta), 0.0, 0.0, cos(delta)])
        axes = WearerAxes.calibrate(neutral, pitch, yaw)
        self.assertAlmostEqual(axes.pose(pitch).pitch, 20.0)
        self.assertAlmostEqual(axes.pose(pitch).yaw, 0.0)
        self.assertAlmostEqual(axes.pose(yaw).pitch, 0.0)
        self.assertAlmostEqual(axes.pose(yaw).yaw, 20.0)
        with self.assertRaisesRegex(ValueError, "separate motions"):
            WearerAxes.calibrate(neutral, pitch, pitch)


class InAppCalibrationTests(unittest.TestCase):
    def test_verification_uses_the_chosen_rest_and_ignores_a_held_turn(self):
        # The wearer begins calibration turned to the side and looking slightly down.
        starting_orientation = Rotation.from_euler("xz", [70, 15], degrees=True)
        nod = starting_orientation * Rotation.from_euler("z", 18, degrees=True)
        turn = starting_orientation * Rotation.from_euler("x", 16, degrees=True)
        axes = WearerAxes.calibrate(starting_orientation.as_quat(), nod.as_quat(), turn.as_quat())
        motion = CalibratedMotionBridge(1234, axes, MotionSettings(), Queue())
        tracker = motion.source.gesture_tracker(1.0, verifying=True)

        for tick in range(25):
            tracker.update(tick / 50, axes.pose(turn.as_quat()))
        self.assertIs(tracker.phase, Phase.CENTER)
        self.assertIsNone(tracker.resting_pose)

        rest = axes.pose(starting_orientation.as_quat())
        for tick in range(25, 50):
            tracker.update(tick / 50, rest)
        self.assertIs(tracker.phase, Phase.READY)
        self.assertEqual(tracker.resting_pose, rest)

    def test_calibrated_bridge_restarts_a_stopped_reader_and_discards_old_motion(self):
        axes = Mock(pitch_range=9.0, yaw_range=11.0)
        motion = CalibratedMotionBridge(0x0123456789AB, axes, MotionSettings(), Queue())
        tracker = motion.source.gesture_tracker(1.0)
        self.assertAlmostEqual(tracker.pitch_threshold, 5.5)
        self.assertAlmostEqual(tracker.yaw_threshold, 6.6)
        with patch("interface.airpods_calibration._forward_motion") as forward:
            motion.start()
            motion.reader.join(timeout=2)
            motion.source.collect(True)
            motion.source.publish(Pose(4, 0, 0))
            motion.source.fail("Disconnected.")
            motion.start()
            motion.close()
        self.assertEqual(forward.call_count, 2)
        for args, _ in forward.call_args_list:
            self.assertEqual(args[0], motion.address)
            self.assertIs(args[3], motion.axes)
        self.assertIsNone(motion.source.read(0))

    def test_disconnected_motion_reopens_the_same_airpods_channel(self):
        address = 0x0123456789AB
        connection = ExitStack()
        closed = []
        source, events, finished = Mock(), Mock(), Mock()
        finished.is_set.return_value = False
        pose = Pose(0, 0, 0)

        @contextmanager
        def channel(device, **kwargs):
            try:
                yield f"pipe {device:x}"
            finally:
                closed.append(device)

        def stream(pipe, axes, cancelled, publish, **kwargs):
            if pipe == "initial":
                raise RuntimeError("Channel closed.")
            publish((MotionSample(123.0, pose),))

        connection.callback(closed.append, "initial")
        with patch("interface.airpods_calibration.motion_pipe", side_effect=channel) as connect, \
                patch("interface.airpods_calibration.stream_motion", side_effect=stream):
            _forward_motion(address, "initial", connection, object(), finished, source, events)
        connect.assert_called_once_with(address, cancelled=finished.is_set)
        source.interrupt.assert_called_once()
        source.publish_batch.assert_called_once_with((MotionSample(123.0, pose),))
        source.fail.assert_not_called()
        self.assertEqual(closed, ["initial", address])

    def test_calibration_learns_from_one_small_nod_and_two_shakes(self):
        stop, events = Event(), Queue()
        neutral = np.array([0., 0., 0., 1.])
        nod = [7.5 * sin(pi * index / 22) for index in range(23)]
        shake = [amplitude * sin(2 * pi * index / 40)
                 for amplitude in (18, 13) for index in range(41)]
        captures = iter([(0, nod), (1, shake)])

        def samples(_pipe, _stop, _until, trace, *, check=None):
            axis, angles = next(captures)
            for index, degrees in enumerate(angles):
                angle = radians(degrees) / 2
                quaternion = np.zeros(4)
                quaternion[axis] = sin(angle)
                quaternion[-1] = cos(angle)
                trace.append(OrientationSample(index * 20_000_000, quaternion))
                if (result := check(trace)) is not None:
                    return result
            return None

        with patch("interface.airpods_calibration.motion_pipe", return_value=nullcontext()), \
                patch("interface.airpods_calibration.read_pose", return_value=(neutral, None)), \
                patch("interface.airpods_calibration._read_samples", side_effect=samples), \
                patch("interface.airpods_calibration.CalibratedMotionBridge") as bridge_class:
            with guided_motion(MotionSettings(), 1234, stop, events) as calibrated:
                self.assertIs(calibrated, bridge_class.return_value)
        steps = [step for _, step in events.queue]
        self.assertEqual(list(dict.fromkeys((step.number, step.cue) for step in steps)),
                         [(0, "HOLD STILL"), (1, "NOD ONCE"), (2, "SHAKE TWICE")])
        self.assertTrue(all(step.total == 5 for step in steps))
        axes = bridge_class.call_args.args[1]
        self.assertTrue(7.0 <= axes.pitch_range <= 7.5)
        self.assertTrue(7.0 <= axes.yaw_range <= 14.0)
        self.assertTrue(np.allclose(axes.neutral, neutral))
        source = CalibratedMotionBridge(1234, axes, MotionSettings(), Queue()).source
        bottom = len(nod) // 2
        held_glance = nod[:bottom] + [nod[bottom]] * 32 + nod[bottom:]
        for angles, expected in ((nod, [Gesture.NOD]), (held_glance, [])):
            tracker = source.gesture_tracker(1.0, verifying=True)
            trace = [0.0] * 22 + angles + [0.0] * 16
            detected = [gesture for tick, angle in enumerate(trace)
                        if (gesture := tracker.update(tick * 0.02, Pose(angle, 0, 0))) is not None]
            self.assertEqual(detected, expected)

    def test_a_nod_needs_a_return_and_continuous_tracking(self):
        neutral = Rotation.identity()
        samples = [
            OrientationSample(index * 20_000_000,
                              Rotation.from_euler("x", 7.5 * sin(pi * index / 30), degrees=True).as_quat())
            for index in range(31)
        ]
        gap = samples[:15] + [replace(sample, timestamp_ns=sample.timestamp_ns + 500_000_000)
                              for sample in samples[15:]]
        for trace in (samples[:15], gap):
            self.assertIsNone(nod_direction(neutral.as_quat(), trace))
        self.assertIsNotNone(nod_direction(neutral.as_quat(), samples))

    def test_a_single_shake_and_repetitions_split_by_a_gap_do_not_teach_an_axis(self):
        neutral = np.array([0., 0., 0., 1.])
        cycle = [radians(12 * sin(2 * pi * index / 40)) / 2 for index in range(41)]
        samples = [OrientationSample(index * 20_000_000, np.array([sin(angle), 0., 0., cos(angle)]))
                   for index, angle in enumerate(cycle)]
        with_gap = samples + [replace(sample, timestamp_ns=sample.timestamp_ns + 1_500_000_000) for sample in samples]
        self.assertIsNone(shake_direction(neutral, samples))
        self.assertIsNone(shake_direction(neutral, with_gap))

    def test_gesture_instruction_tracks_current_direction(self):
        nod = _gesture_step(Decision.CONFIRM, Phase.OPPOSITE, Gesture.NOD, 1)
        shake = _gesture_step(Decision.REJECT, Phase.OPPOSITE, Gesture.SHAKE, 1)
        self.assertEqual((nod.number, nod.instruction), (1, "Now tilt your head up."))
        self.assertEqual((shake.number, shake.instruction), (2, "Now turn right."))
        centered = _gesture_step(Decision.REJECT, Phase.RETURN, Gesture.SHAKE, 1)
        self.assertEqual((centered.number, centered.instruction), (2, "Look straight ahead."))

    def test_final_left_turned_pose_cannot_become_center(self):
        calibration = Calibration(max_neutral=6.0)
        for index in range(35):
            self.assertIsNone(calibration.update(index * 0.04, Pose(0, 18, 0)))
        for index in range(35, 66):
            result = calibration.update(index * 0.04, Pose(0, 0, 0))
        self.assertEqual(result, Pose(0, 0, 0))

    def test_native_diagnostic_carries_to_a_later_output_selection_for_the_same_pair(self):
        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        settings = MotionSettings()
        route = "Headphones (AirPods Pro)"
        options = SessionOptions(
            AudioSettings("mic", route, "speakers"), ListeningSettings(), None, 20, 5, "Energy",
            None, None, None, (False, False, False), False, offline=True, motion=settings,
        )
        other = replace(options, audio=AudioSettings("mic", "More AirPods", "speakers"))
        address = 0x0123456789AB
        requests.put(("motion_setup", (settings, None, False)))
        requests.put(("start", options))
        requests.put(("motion_setup", (settings, route, False)))
        requests.put(("start", other))
        requests.put(("quit", None))
        lifetime = []
        motion = Mock(address=address)

        @contextmanager
        def guided(*args):
            lifetime.append("open")
            try:
                yield motion
            finally:
                lifetime.append("close")

        with patch("interface.dashboard_runtime.paired_airpods_address",
                   side_effect=(address, address, address, address + 1)), \
                patch("interface.dashboard_runtime.guided_motion", side_effect=guided) as guide, \
                patch("interface.dashboard_runtime._test_airpods_motion", return_value=True) as retest, \
                patch("interface.dashboard_runtime.AirPodsMotion") as external, \
                patch("interface.dashboard_runtime.AudioSession") as audio, \
                patch("interface.dashboard_runtime.LocalCamera") as camera, \
                patch("interface.dashboard_runtime._session") as session:
            worker(requests, decisions, events, stop)
        guide.assert_called_once_with(settings, address, stop, events)
        self.assertEqual(lifetime, ["open", "close"])
        self.assertEqual([call.kwargs["thorough"] for call in retest.call_args_list], [True, False])
        self.assertEqual(motion.start.call_count, 2)
        self.assertEqual(session.call_args_list[0].args, (options, False, decisions, events, stop, None))
        self.assertEqual(session.call_args_list[0].kwargs, {"motion_source": motion.source})
        self.assertEqual(session.call_args_list[1].args[0], replace(other, motion=None))
        self.assertFalse(session.call_args_list[1].kwargs)
        self.assertEqual(list(events.queue).count(("airpods_motion_ready", None)), 2)
        audio.assert_not_called()
        camera.assert_not_called()
        external.assert_not_called()

    def test_learning_axes_does_not_enable_motion_if_the_live_check_fails(self):
        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        settings = MotionSettings()
        route = "Headphones (AirPods Pro)"
        options = SessionOptions(
            AudioSettings("mic", route, "speakers"), ListeningSettings(), None, 20, 5, "Energy",
            None, None, None, (False, False, False), False, offline=True, motion=settings,
        )
        motion = Mock(address=1234)
        for request in (("motion_setup", (settings, route, True)), ("start", options),
                        ("motion_setup", (settings, route, False)), ("start", options), ("quit", None)):
            requests.put(request)
        with patch("interface.dashboard_runtime.paired_airpods_address", return_value=1234), \
                patch("interface.dashboard_runtime.guided_motion", return_value=nullcontext(motion)), \
                patch("interface.dashboard_runtime._test_airpods_motion", side_effect=(False, True)) as verify, \
                patch("interface.dashboard_runtime._session") as session:
            worker(requests, decisions, events, stop)
        self.assertEqual([call.kwargs["thorough"] for call in verify.call_args_list], [True, True])
        self.assertIsNone(session.call_args_list[0].args[0].motion)
        self.assertIs(session.call_args_list[1].kwargs["motion_source"], motion.source)
        self.assertEqual(list(events.queue).count(("airpods_motion_ready", None)), 1)

    def test_rejected_calibration_requires_fresh_teaching_on_retry(self):
        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        settings = MotionSettings()
        address = 1234
        for request in (("motion_setup", (settings, None, True)), ("motion_setup", (settings, None, False)),
                        ("quit", None)):
            requests.put(request)
        closed, sources = [], []

        @contextmanager
        def guided(*_args):
            bridge = Mock(address=address)
            sources.append(bridge.source)
            try:
                yield bridge
            finally:
                closed.append(bridge.source)

        with patch("interface.dashboard_runtime.paired_airpods_address", return_value=address), \
                patch("interface.dashboard_runtime.guided_motion", side_effect=guided), \
                patch("interface.dashboard_runtime._test_airpods_motion",
                      side_effect=(MotionCalibrationRejected("Glance read as a decision."), True)) as verify:
            worker(requests, decisions, events, stop)
        self.assertEqual(len(sources), 2)
        self.assertEqual(closed, sources)
        self.assertEqual([call.kwargs["source"] for call in verify.call_args_list], sources)
        self.assertEqual(list(events.queue).count(("airpods_motion_ready", None)), 1)
