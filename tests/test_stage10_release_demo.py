import importlib.util
import unittest
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch

from core.workflow import Decision, State


@unittest.skipUnless(importlib.util.find_spec("customtkinter"), "dashboard extra is unavailable")
class ReleaseDemoTests(unittest.TestCase):
    def setUp(self):
        from tkinter import TclError

        from interface.dashboard import Dashboard

        with patch("interface.dashboard.mp.get_context") as worker_context:
            try:
                self.app = Dashboard(demo=True)
            except TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")
            self.addCleanup(self.close_window)
            worker_context.assert_not_called()

    def close_window(self):
        self.app._cancel_demo_callbacks()
        # Widget-owned callbacks must leave their Tcl commands for widget destruction.
        for handle in self.app.tk.call("after", "info"):
            self.app.tk.call("after", "cancel", handle)
        self.app.close()

    def wait_for(self, expected):
        deadline = monotonic() + 5
        while self.app.view.state is not expected and monotonic() < deadline:
            self.app.update()
            sleep(0.005)
        self.assertIs(self.app.view.state, expected)

    def test_offline_demo_rejects_then_confirms_and_reuses_only_the_delivered_fixture(self):
        from interface.dashboard import DEMO_COFFEE, DEMO_MILK, DEMO_TRANSCRIPT

        app = self.app
        self.assertEqual(app.title(), "NV1")
        self.assertIs(app.view.state, State.IDLE)
        app._start_demo()
        self.wait_for(State.PRIVATE_PLAYBACK)
        self.assertIsNone(app.view.confirmation)
        self.assertEqual(app.confirm.cget("state"), "disabled")
        self.wait_for(State.AWAITING_CONFIRMATION)
        first = app.view.confirmation
        self.assertEqual(app.view.candidate, DEMO_MILK)
        app._submit(first, Decision.REJECT)
        self.assertIs(app.view.state, State.PRIVATE_PLAYBACK)
        self.assertEqual(app.demo_memory, "")
        self.wait_for(State.AWAITING_CONFIRMATION)
        next_token = app.view.confirmation
        self.assertEqual(first.attempt_id, next_token.attempt_id)
        self.assertNotEqual(first.candidate_id, next_token.candidate_id)
        app._submit(first, Decision.CONFIRM)
        self.assertIs(app.view.state, State.AWAITING_CONFIRMATION)

        app._submit(next_token, Decision.CONFIRM)
        self.assertIs(app.view.state, State.PUBLIC_PLAYBACK)
        self.assertEqual(app.demo_memory, "")
        self.wait_for(State.IDLE)
        self.assertEqual(app.demo_memory, DEMO_COFFEE)
        self.assertIn(f"{DEMO_TRANSCRIPT} → {DEMO_COFFEE}", app.examples.get("1.0", "end"))
        app._start_demo()
        self.wait_for(State.AWAITING_CONFIRMATION)
        self.assertEqual(app.view.candidate, DEMO_COFFEE)
        self.assertNotEqual(app.view.confirmation.attempt_id, next_token.attempt_id)

    def test_cancelled_delivery_does_not_learn(self):
        app = self.app
        app._start_demo()
        self.wait_for(State.AWAITING_CONFIRMATION)
        app._submit(app.view.confirmation, Decision.CONFIRM)
        app.stop_session()
        self.assertIs(app.view.state, State.IDLE)
        self.assertIsNone(app.view.confirmation)
        self.assertFalse(app.demo_callbacks)
        self.assertEqual(app.demo_memory, "")

    def test_number_key_and_preview_button_change_the_active_choice(self):
        from interface.dashboard import DEMO_ALTERNATE, DEMO_COFFEE

        app = self.app
        app._start_demo()
        self.wait_for(State.AWAITING_CONFIRMATION)
        first = app.view.confirmation
        app._key_down(SimpleNamespace(keysym="3", state=0))
        self.assertIs(app.view.state, State.PRIVATE_PLAYBACK)
        self.assertEqual(app.view.candidate, DEMO_ALTERNATE)
        self.assertEqual(app.confirm.cget("state"), "disabled")
        self.wait_for(State.AWAITING_CONFIRMATION)
        app.option_buttons[1].invoke()
        self.assertIs(app.view.state, State.PRIVATE_PLAYBACK)
        self.assertEqual(app.view.candidate, DEMO_COFFEE)
        self.wait_for(State.AWAITING_CONFIRMATION)
        app._submit(first, Decision.CONFIRM)
        self.assertIs(app.view.state, State.AWAITING_CONFIRMATION)
        self.assertEqual(app.option_buttons[1].cget("text"), "Replay · 2")
