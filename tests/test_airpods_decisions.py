"""AirPods gestures during speech review: realistic Bluetooth delays must still decide the pending preview."""

import unittest
from queue import Queue
from threading import Event, Thread
from time import monotonic, sleep
from uuid import uuid4

from config import MotionSettings
from core.workflow import Confirmation, Decision
from interface.dashboard_runtime import _decide
from interface.gesture_controls import GestureControls, GestureDecision
from vision.airpods_motion import CalibratedAirPodsMotion, MotionSample
from vision.gestures import AirPodsGestureTracker, Pose

NOD = ((0.8, 0, 0), (0.3, 16, 0), (0.3, -12, 0), (0.8, 0, 0))
NATURAL_NOD = ((0.8, 0, 0), (0.1, 4, 0), (0.1, 10, 0), (0.1, 14, 0),
               (0.1, 10, 0), (0.1, 4, 0), (0.35, 0, 0))
SHAKE = ((0.8, 0, 0), (0.3, 0, 20), (0.3, 0, -16), (0.8, 0, 0))


class PendingPreview:
    """The workflow surface _decide uses. A decision or a stopped session clears the pending token."""

    def __init__(self, stop):
        self.token = Confirmation(uuid4(), uuid4(), monotonic() + 10)
        self.stop = stop
        self.decisions = []

    @property
    def pending_confirmation(self):
        return None if self.stop.is_set() or self.decisions else self.token

    def view(self):
        return None

    def decide(self, token, decision):
        self.decisions.append((token, decision))
        return True


def stream(source, trace, latency, *, start_after=0.2, batch=5, interval=0.1):
    """Publish batches like the WPods bridge: 50 Hz records, the newest one ``latency`` seconds old."""
    sleep(start_after)
    for seconds, pitch, yaw in trace:
        end = monotonic() + seconds
        while monotonic() < end:
            now = monotonic()
            source.publish_batch(tuple(
                MotionSample(now - latency - (batch - 1 - index) * 0.02, Pose(pitch, yaw, 0))
                for index in range(batch)
            ))
            sleep(interval)


def review(trace, latency, *, controls_type=GestureControls, extra=None):
    source = CalibratedAirPodsMotion(MotionSettings())
    controls = controls_type(source, AirPodsGestureTracker(1.0), notice=lambda message: None, recover_tracking=True)
    stop = Event()
    preview = PendingPreview(stop)

    def run():
        stream(source, trace, latency)
        if extra is not None:
            extra(source)
        sleep(1.0)
        stop.set()

    Thread(target=run, daemon=True).start()
    _decide(preview, controls, Queue(), stop)
    return preview


class DelayedAirPodsDecisionTests(unittest.TestCase):
    def test_delayed_nod_confirms_the_pending_preview(self):
        for latency in (0.0, 0.15, 0.22, 0.35):
            with self.subTest(latency=latency):
                preview = review(NOD, latency)
                self.assertEqual(preview.decisions, [(preview.token, Decision.CONFIRM)])

    def test_delayed_shake_rejects_the_pending_preview(self):
        preview = review(SHAKE, 0.2)
        self.assertEqual(preview.decisions, [(preview.token, Decision.REJECT)])

    def test_delayed_single_nod_confirms_without_an_overshoot(self):
        preview = review(NATURAL_NOD, 0.35)
        self.assertEqual(preview.decisions, [(preview.token, Decision.CONFIRM)])

    def test_a_discarded_gesture_leaves_the_preview_open_for_the_next_one(self):
        class FirstEventStale(GestureControls):
            """Report the first detection as observed long ago, as a slow decision loop would see it."""

            stale_sent = False

            def poll(self):
                event = super().poll()
                if event is not None and not self.stale_sent:
                    self.stale_sent = True
                    return GestureDecision(event.confirmation, event.decision, monotonic() - 5)
                return event

        preview = review(NOD, 0.0, controls_type=FirstEventStale,
                         extra=lambda source: stream(source, SHAKE, 0.0, start_after=1.4))
        self.assertEqual(preview.decisions, [(preview.token, Decision.REJECT)])

    def test_trace_reports_counts_only_and_is_off_by_default(self):
        from unittest.mock import patch

        from interface.dashboard_runtime import motion_trace_enabled

        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(motion_trace_enabled())
        with patch.dict("os.environ", {"NV1_MOTION_TRACE": "1"}):
            self.assertTrue(motion_trace_enabled())
        lines = []
        source = CalibratedAirPodsMotion(MotionSettings())
        controls = GestureControls(source, AirPodsGestureTracker(1.0), notice=lambda message: None,
                                   recover_tracking=True)
        stop = Event()
        preview = PendingPreview(stop)

        def run():
            stream(source, NOD, 0.2)
            sleep(0.5)
            stop.set()

        Thread(target=run, daemon=True).start()
        _decide(preview, controls, Queue(), stop, trace=lines.append)
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"^Motion trace · \d+ samples · oldest \d+ ms · \d+ gaps · 1 gestures · 0 discarded$")

    def test_motion_published_before_the_preview_finished_is_ignored(self):
        source = CalibratedAirPodsMotion(MotionSettings())
        controls = GestureControls(source, AirPodsGestureTracker(1.0), notice=lambda message: None,
                                   recover_tracking=True)
        stop = Event()
        preview = PendingPreview(stop)
        finished_at = monotonic()

        def run():
            # A whole nod whose samples all predate the end of private playback.
            sleep(0.3)
            for seconds, pitch, yaw in NOD:
                for _ in range(int(seconds * 50)):
                    source.publish_batch((MotionSample(finished_at - 0.01, Pose(pitch, yaw, 0)),))
            sleep(0.8)
            stop.set()

        Thread(target=run, daemon=True).start()
        _decide(preview, controls, Queue(), stop)
        self.assertEqual(preview.decisions, [])


if __name__ == "__main__":
    unittest.main()
