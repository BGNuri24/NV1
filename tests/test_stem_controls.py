import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from interface.stem_controls import StemPress, StemPressCounter, WindowsStemControls


class StemInputTests(unittest.TestCase):
    def setUp(self):
        self.controls = WindowsStemControls(0)
        self.controls._controls = Mock()
        self.controls._status = SimpleNamespace(PAUSED=1, CLOSED=0)
        self.time = self.enterContext(patch("interface.stem_controls.monotonic", return_value=10.0))

    def button(self, name):
        self.controls._receive(None, SimpleNamespace(button=SimpleNamespace(name=name)))

    def test_maps_media_commands_only_when_armed(self):
        self.button("PLAY")
        self.assertIsNone(self.controls.poll())
        self.controls.arm()
        for command, option in (("PLAY", 0), ("PAUSE", 0), ("NEXT", 1), ("PREVIOUS", 2)):
            with self.subTest(command=command):
                self.button(command)
                self.assertEqual(self.controls.poll().option, option)
        self.button("STOP")
        self.assertIsNone(self.controls.poll())

    def test_queued_or_expired_presses_cannot_leak_into_the_next_preview(self):
        self.controls.arm()
        self.button("NEXT")
        self.controls.disarm()
        self.controls.arm()
        self.assertIsNone(self.controls.poll())
        self.button("PREVIOUS")
        self.time.return_value += 1
        self.assertIsNone(self.controls.poll())


class StemPressCounterTests(unittest.TestCase):
    def test_groups_spaced_single_presses_until_pause(self):
        for expected in (1, 2, 3, 4):
            with self.subTest(expected=expected):
                counter = StemPressCounter()
                for i in range(expected):
                    at = 10.0 + i * 0.9
                    self.assertIsNone(counter.poll(StemPress(0, at), at))
                self.assertIsNone(counter.poll(None, at + 1.0))
                self.assertEqual(counter.poll(None, at + 1.4), expected)
                self.assertEqual(counter.count, 0)

    def test_ignores_track_skip_commands_and_resets_with_the_preview(self):
        counter = StemPressCounter()
        counter.poll(StemPress(0, 10.0), 10.0)
        counter.poll(StemPress(2, 10.5), 10.5)
        self.assertEqual(counter.poll(None, 11.4), 1)
        counter.poll(StemPress(0, 12.0), 12.0)
        counter.reset()
        self.assertIsNone(counter.poll(None, 15.0))

    def test_close_duplicate_commands_do_not_count_as_two_squeezes(self):
        counter = StemPressCounter()
        counter.poll(StemPress(0, 10.0), 10.0)
        counter.poll(StemPress(0, 10.1), 10.1)
        self.assertEqual(counter.poll(None, 12.0), 0)


@unittest.skipUnless(importlib.util.find_spec("customtkinter"), "dashboard extra is unavailable")
class StemLaunchTests(unittest.TestCase):
    def test_launch_passes_offline_and_stem_mode_to_dashboard(self):
        from interface.dashboard import main

        with patch("interface.dashboard.Dashboard") as dashboard:
            self.assertEqual(main(["--offline", "--airpods-stem"]), 0)
        dashboard.assert_called_once_with(demo=False, offline=True, airpods_stem=True)
        dashboard.return_value.mainloop.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
