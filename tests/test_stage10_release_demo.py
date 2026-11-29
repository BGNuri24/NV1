import importlib.util
import unittest
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from core.workflow import Confirmation, Decision, State, WorkflowView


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

    def test_glass_theme_and_microphone_meter_follow_the_current_view(self):
        from customtkinter import get_appearance_mode

        from interface.dashboard import VOICE_SURFACE

        app = self.app
        app._apply_view(WorkflowView(state=State.LISTENING))
        app.update()
        app._meter(0.25)
        deadline = monotonic() + 2
        while app.meter.level == 0 and monotonic() < deadline:
            app.update()
            sleep(0.005)
        self.assertGreater(app.meter.level, 0)

        self.assertEqual(get_appearance_mode(), "Dark")
        self.assertEqual(app.meter.cget("background"), VOICE_SURFACE)
        self.assertEqual(app.visible_page, "Communication")
        self.assertIs(app.view.state, State.LISTENING)

        app._apply_view(WorkflowView(state=State.TRANSCRIBING))
        app._meter(0.25)
        self.assertTrue(all(app.meter.itemcget(dot, "state") == "normal" for dot in app.meter.orbit))
        self.assertFalse(any(app.meter.history))
        app._apply_view(WorkflowView(state=State.AWAITING_CONFIRMATION))
        app._meter(0.25)
        self.assertIsNone(app.meter.animation)
        self.assertFalse(any(app.meter.history))
        self.assertEqual(app.peak_label.cget("text"), "— dBFS")

    def test_pages_keep_their_scroll_position_when_switching_tabs(self):
        from customtkinter import CTkFrame

        app = self.app
        app.geometry("970x670")
        for name, page in app.pages.items():
            app._show(name)
            app.update()
            self.assertLessEqual(page.content.winfo_width(), page.winfo_width())
        page = app.pages["Memory"]
        CTkFrame(page.content, height=400).pack(fill="x")
        app.update()
        page._mouse_wheel_all(SimpleNamespace(widget=page.content, delta=-120))
        deadline = monotonic() + 1
        while page.motion and monotonic() < deadline:
            app.update()
            sleep(0.01)
        self.assertGreater(page._parent_canvas.yview()[0], 0)
        app._show("Devices")
        app.update()
        self.assertIsNone(page.motion)
        app._show("Memory")
        app.update()
        self.assertGreater(page._parent_canvas.yview()[0], 0)

    def test_current_option_raises_while_other_options_stay_scrollable(self):
        app = self.app
        long_option = " ".join(["Please bring me a coffee with milk."] * 16)
        view = WorkflowView(state=State.PRIVATE_PLAYBACK, ranked_options=(long_option, "Coffee, please."),
                            active_option=1)
        app.update()
        app._apply_view(view)
        first, current, _ = app.option_layers
        self.assertFalse(first.active)
        self.assertTrue(current.active)
        widget = app.option_rows[0][2]
        app.update()
        widget.yview_moveto(1)
        app.update()
        scroll_position = widget.yview()
        self.assertGreater(scroll_position[0], 0)
        app._apply_view(view)
        app.update()
        self.assertEqual(widget.yview(), scroll_position)
        self.assertEqual(app.confirm.cget("state"), "disabled")

    def test_confirmation_timer_tracks_only_the_active_preview(self):
        from interface.dashboard import PRIMARY

        app = self.app
        app.busy = "start"
        token = Confirmation(uuid4(), uuid4(), 130)
        with patch("interface.dashboard.monotonic", return_value=100):
            app._apply_view(WorkflowView(state=State.AWAITING_CONFIRMATION, confirmation=token))
        self.assertAlmostEqual(app.gate_timer.get(), 1)
        self.assertEqual(app.confirm.cget("fg_color"), PRIMARY)
        with patch("interface.dashboard.monotonic", return_value=115):
            app._update_gate()
        self.assertAlmostEqual(app.gate_timer.get(), 0.5)
        with patch("interface.dashboard.monotonic", return_value=130):
            app._update_gate()
        self.assertEqual(app.gate_timer.get(), 0)
        self.assertEqual(app.confirm.cget("state"), "disabled")

    def test_confirmation_timer_waits_for_the_stem_scan_selection(self):
        from interface.dashboard import AIRPODS_STEM_SCAN

        app = self.app
        app.busy = "start"
        app.decide_with.set(AIRPODS_STEM_SCAN)
        app.stem_controls = Mock()
        with patch("interface.dashboard.monotonic", return_value=100):
            app._apply_view(WorkflowView(state=State.AWAITING_CONFIRMATION,
                                         confirmation=Confirmation(uuid4(), uuid4(), 110)))
            self.assertEqual(app.gate_timer.get(), 0)
            app._apply_view(WorkflowView(state=State.AWAITING_CONFIRMATION, stem_confirmation_option=0,
                                         confirmation=Confirmation(uuid4(), uuid4(), 130)))
            self.assertAlmostEqual(app.gate_timer.get(), 1)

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
