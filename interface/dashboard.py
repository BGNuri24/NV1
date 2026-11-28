"""NV1 desktop interface. Tk objects live only in the UI process."""

import argparse
import json
import multiprocessing as mp
import re
from dataclasses import replace
from math import log10, sin
from queue import Empty
from time import monotonic
from tkinter import BooleanVar, Canvas, StringVar, TclError, messagebox
from uuid import uuid4

import customtkinter as ctk
from pydantic import ValidationError

from config import SYNTHESIS_VOICES, AudioSettings, GestureSettings, ListeningSettings, MotionSettings
from core.workflow import Confirmation, Decision, State, WorkflowView
from interface.dashboard_runtime import BUTTONS_LABEL, SessionOptions, airpods_status, worker
from personalization.profile import Profile


BG = "#0B111C"
NAV = "#101826"
CARD = "#151F2F"
FIELD = "#101927"
EDGE = "#293B53"
TEXT = "#F1F6FF"
MUTED = "#ADBED3"
CYAN = "#76E0F0"
BLUE = "#244777"
ORANGE = "#FFD088"
DEMO_TRANSCRIPT = "cof… mi, please"
DEMO_MILK = "Could I have some milk, please?"
DEMO_COFFEE = "Could I have coffee with milk, please?"

STATE_LABEL = {
    State.IDLE: "Microphone off",
    State.LISTENING: "Listening",
    State.RECORDING: "Recording",
    State.TRANSCRIBING: "Transcribing",
    State.RECONSTRUCTING: "Interpreting",
    State.GENERATING_AUDIO: "Preparing preview",
    State.PRIVATE_PLAYBACK: "Playing in AirPods",
    State.AWAITING_CONFIRMATION: "Awaiting confirmation",
    State.PUBLIC_PLAYBACK: "Playing on speakers",
    State.CLARIFICATION_REQUIRED: "Clarification needed",
    State.ERROR: "Session paused",
}
PLACEHOLDER = "Choose a device"
AIRPODS_MOTION = "AirPods nod / shake"
BUTTONS_ONLY = "Buttons only"
_ESCAPES = {"\\": "\\", "r": "\r", "n": "\n", "u2192": "→", "u007c": "|"}


def _encode_mapping(text):
    return text.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("→", "\\u2192").replace("|", "\\u007c")


def _decode_mapping(text):
    return re.sub(r"\\(\\|r|n|u2192|u007c)", lambda match: _ESCAPES[match[1]], text.strip())


def mapping_lines(profile):
    return "\n".join(
        f"{_encode_mapping(item.transcript)} → {_encode_mapping(item.sentence)}"
        + (f" | {item.language}" if item.language else "")
        for item in profile.confirmed_examples
    )


def parse_mappings(text):
    mappings = []
    for line in text.splitlines():
        if not line.strip():
            continue
        transcript, arrow, sentence = line.partition("→")
        if not arrow:
            raise ValueError("Use transcript → sentence | language for each mapping.")
        sentence, divider, language = sentence.partition("|")
        mappings.append({
            "transcript": _decode_mapping(transcript), "sentence": _decode_mapping(sentence),
            "language": language.strip() or None if divider else None,
        })
    return mappings


def label(parent, text="", *, size=14, bold=False, color=TEXT, **kwargs):
    font = ("Segoe UI", size, "bold" if bold else "normal")
    return ctk.CTkLabel(parent, text=text, font=font, text_color=color, anchor="w", justify="left", **kwargs)


def card(parent):
    return ctk.CTkFrame(parent, fg_color=CARD, corner_radius=18, border_width=1, border_color=EDGE)


def button(parent, text, command, *, primary=False, width=132):
    return ctk.CTkButton(
        parent, text=text, command=command, width=width, height=42, corner_radius=10,
        fg_color=CYAN if primary else BLUE, hover_color="#AEEEF5" if primary else "#355B8E",
        text_color=BG if primary else TEXT, text_color_disabled="#AAB9CA",
        font=("Segoe UI", 14, "bold"),
    )


def set_enabled(control, enabled, *, primary=False):
    control.configure(state="normal" if enabled else "disabled",
                      fg_color=(CYAN if primary else BLUE) if enabled else EDGE)


def text_box(parent, height, *, size=15):
    return ctk.CTkTextbox(parent, height=height, fg_color=FIELD, text_color=TEXT,
                          border_width=1, border_color=EDGE, corner_radius=10,
                          font=("Segoe UI", size), wrap="word", padx=12, pady=8)


def render_text(widget, value):
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", value)
    widget.configure(state="disabled")


class AudioMeter(Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=72, highlightthickness=0, bg=CARD)
        self.history = [0.0] * 64
        self.level = 0.0
        self.bind("<Configure>", lambda _: self.draw())

    def sample(self, peak):
        self.level = max(0.0, min(1.0, peak))
        self.history = self.history[1:] + [self.level]
        self.draw()

    def draw(self):
        self.delete("all")
        width, height = self.winfo_width(), self.winfo_height()
        spacing = width / len(self.history)
        for index, sample in enumerate(self.history):
            visible = max(0.0, (20 * log10(max(sample, 1e-4)) + 65) / 65)
            half = 2 + visible * (height / 2 - 5)
            x = (index + 0.5) * spacing
            shade = CYAN if visible > 0.28 else EDGE
            self.create_line(x, height / 2 - half, x, height / 2 + half, fill=shade,
                             width=max(2, spacing * 0.47), capstyle="round")


class Dashboard(ctk.CTk):
    def __init__(self, *, demo=False, offline=False):
        super().__init__(fg_color=BG)
        self.title("NV1 · offline test" if offline else "NV1")
        self.geometry("1150x820")
        self.minsize(970, 670)
        self.demo = demo
        self.offline = offline and not demo
        # Offline mode starts listening by itself once all three audio routes are selected.
        self.auto_listen = self.offline
        self.mode = StringVar(value=BUTTONS_LABEL if self.offline else "")
        self.busy = ""
        self.view = WorkflowView()
        self.sent = None
        self.closing = False
        self.devices = []
        self.audio_defaults = AudioSettings()
        self.profile = None
        self.profile_loaded = False
        self.held_keys = set()
        self.audio_controls = []
        self.profile_controls = []
        self.session_settings = []
        self.visible_page = ""
        self.gate_controls = None
        self.demo_callbacks = []
        self.demo_memory = ""
        self.poll_handle = None
        self.public_value = "Locked"
        self.notice = StringVar(value="")
        self.airpods = StringVar(value="Simulated AirPods" if demo else "Checking audio endpoints…")
        self._build()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind("<KeyPress>", self._key_down, add="+")
        self.bind("<KeyRelease>", lambda event: self.held_keys.discard(event.keysym.lower()), add="+")
        self.bind("<Escape>", self.stop_session, add="+")
        if not demo:
            context = mp.get_context("spawn")
            self.requests, self.decisions, self.events = (context.Queue() for _ in range(3))
            self.stop_event = context.Event()
            self.process = context.Process(target=worker, args=(self.requests, self.decisions, self.events, self.stop_event),
                                           name="nv1-audio", daemon=True)
            self.process.start()
            self._request("devices")
            self.poll_handle = self.after(35, self._poll)
        else:
            self.notice.set("Choose Start listening to begin. This demo uses simulated data, with no live devices or cloud services.")
            render_text(self.examples, "Simulated memory appears here after a confirmed delivery.")
            self._sync_buttons()

    def _build(self):
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        sidebar = ctk.CTkFrame(self, fg_color=NAV, corner_radius=0, width=214)
        sidebar.grid(row=0, column=0, sticky="ns")
        sidebar.pack_propagate(False)
        brand = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand.pack(fill="x", padx=21, pady=(28, 28))
        logo = Canvas(brand, width=37, height=37, bg=NAV, highlightthickness=0)
        logo.pack(side="left", padx=(0, 9))
        logo.create_oval(2, 2, 35, 35, fill=BLUE, outline="")
        for x, height in [(11, 8), (16, 15), (21, 19), (26, 10)]:
            logo.create_line(x, 18 - height / 2, x, 18 + height / 2, fill=CYAN, width=2.4, capstyle="round")
        label(brand, "NV1", size=18, bold=True).pack(side="left")
        self.main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.main.grid(row=0, column=1, sticky="nsew")
        self.pages = {}
        self.tabs = {}
        for name, build in (
            ("Communication", self._build_session),
            ("Devices", self._build_devices),
            ("Accessibility", self._build_access),
            ("Memory", self._build_memory),
        ):
            nav = button(sidebar, name, lambda page=name: self._show(page), width=167)
            nav.configure(anchor="w")
            nav.pack(padx=20, pady=(0, 8))
            self.tabs[name] = nav
            page = ctk.CTkScrollableFrame(self.main, fg_color=BG, corner_radius=0,
                                          scrollbar_button_color=EDGE, scrollbar_button_hover_color=BLUE)
            self.pages[name] = page
            build(page)
        if self.demo or self.offline:
            label(sidebar, "SIMULATED DEMO" if self.demo else "OFFLINE TEST", size=12, bold=True, color=ORANGE).pack(
                side="bottom", anchor="w", padx=25, pady=(0, 23),
            )
        self._show("Communication")

    def _show(self, name):
        self.visible_page = name
        for key, page in self.pages.items():
            page.pack_forget()
            self.tabs[key].configure(fg_color=BLUE if name == key else NAV)
        self.pages[name].pack(fill="both", expand=True, padx=(18, 14), pady=(8, 9))
        if name == "Memory" and not self.profile_loaded and not self.demo and not self.busy:
            self._request("profile_load")

    def _heading(self, parent, title, description=None):
        label(parent, title, size=31, bold=True).pack(anchor="w", padx=13, pady=(12, 2))
        if description:
            label(parent, description, size=14, color=MUTED, wraplength=630).pack(anchor="w", padx=14, pady=(0, 10))

    def _build_session(self, page):
        self._heading(page, "Communication")
        hero = card(page)
        hero.pack(fill="x", padx=12, pady=(5, 15))
        header = ctk.CTkFrame(hero, fg_color="transparent")
        header.pack(fill="x", padx=20, pady=(14, 1))
        label(header, size=13, color=CYAN, textvariable=self.airpods).pack(side="left")
        if self.offline:
            label(hero, size=13, bold=True, color=ORANGE, textvariable=self.mode).pack(anchor="w", padx=20)
        self.state_label = label(hero, "Microphone off", size=28, bold=True)
        self.state_label.pack(anchor="w", padx=20, pady=(2, 0))
        self.meter = AudioMeter(hero)
        self.meter.pack(fill="x", padx=20, pady=(3, 1))
        meter_row = ctk.CTkFrame(hero, fg_color="transparent")
        meter_row.pack(fill="x", padx=20)
        label(meter_row, "Microphone level", size=12, color=MUTED).pack(side="left")
        self.peak_label = label(meter_row, "— dBFS", size=12, color=MUTED)
        self.peak_label.pack(side="right")
        actions = ctk.CTkFrame(hero, fg_color="transparent")
        actions.pack(fill="x", padx=20, pady=(10, 15))
        self.start_button = button(actions, "Start listening", lambda: self._start(False), primary=True)
        self.start_button.pack(side="left", padx=(0, 8))
        self.manual_button = button(actions, "Record once", lambda: self._start(True))
        self.manual_button.pack(side="left", padx=(0, 8))
        self.stop_button = button(actions, "Stop · Esc", self.stop_session)
        self.stop_button.pack(side="left")
        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 8))
        row.grid_columnconfigure(0, weight=3)
        row.grid_columnconfigure(1, weight=2)
        speech = card(row)
        speech.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        gate = card(row)
        gate.grid(row=0, column=1, sticky="nsew")
        label(speech, "Raw speech-to-text", size=17, bold=True).pack(fill="x", padx=16, pady=(11, 1))
        self.transcript = text_box(speech, 45)
        self.transcript.pack(fill="x", padx=16, pady=(0, 5))
        self.option_rows = []
        for title in ("Best option", "Second best", "Third best"):
            heading = label(speech, title, color=MUTED, size=13, bold=True)
            heading.pack(fill="x", padx=16, pady=(2, 1))
            option = text_box(speech, 52)
            option.pack(fill="x", padx=16, pady=(0, 6))
            self.option_rows.append((title, heading, option))
        label(gate, "Confirmation", size=17, bold=True).pack(fill="x", padx=16, pady=(11, 1))
        self.gate_label = label(gate, "Waiting for a private preview", size=13, color=MUTED, wraplength=240)
        self.gate_label.pack(fill="x", padx=16)
        self.confirm = button(gate, "Confirm and speak", lambda: None, primary=True)
        self.confirm.pack(fill="x", padx=16, pady=(7, 5))
        self.reject = button(gate, "Reject preview", lambda: None)
        self.reject.pack(fill="x", padx=16)
        self.key_label = label(gate, "Ctrl+Enter confirms · Ctrl+R rejects", size=11, color=MUTED)
        self.key_label.pack(fill="x", padx=16, pady=(1, 3))
        self.public_label = label(gate, "Speakers · Locked", size=14, bold=True)
        self.public_label.pack(fill="x", padx=16)
        self.latency_label = label(gate, "Processing · —", size=13, color=MUTED)
        self.latency_label.pack(fill="x", padx=16, pady=(0, 9))
        self.stage_latency = label(gate, size=12, color=MUTED, wraplength=270)
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=710).pack(
            fill="x", padx=15, pady=(0, 7),
        )
        self._apply_view(self.view)

    def _field(self, parent, title, variable, values=None, *, editable=False):
        label(parent, title, bold=True, size=13).pack(fill="x", padx=16, pady=(9, 1))
        if values is None:
            widget = ctk.CTkEntry(parent, textvariable=variable, height=38, fg_color=FIELD, border_color=EDGE,
                                  text_color=TEXT, font=("Segoe UI", 14))
        elif editable:
            widget = ctk.CTkComboBox(parent, variable=variable, values=values, height=38,
                                    fg_color=FIELD, button_color=BLUE, dropdown_fg_color=NAV,
                                    border_color=EDGE, font=("Segoe UI", 14))
        else:
            widget = ctk.CTkOptionMenu(parent, variable=variable, values=values, height=38,
                                       fg_color=FIELD, button_color=BLUE, button_hover_color="#355B8E",
                                       dropdown_fg_color=NAV, font=("Segoe UI", 14))
        widget.pack(fill="x", padx=16, pady=(0, 2))
        return widget

    def _switch(self, parent, text, variable, command=None):
        switch = ctk.CTkCheckBox(parent, text=text, variable=variable, command=command,
                                 text_color=TEXT, font=("Segoe UI", 14), border_color=MUTED,
                                 fg_color=CYAN, hover_color="#AEEEF5", checkmark_color=BG)
        switch.pack(fill="x", padx=16, pady=7)
        return switch

    def _build_devices(self, page):
        self._heading(page, "Devices", "Choose the microphone and the two playback routes for NV1.")
        routes = card(page)
        routes.pack(fill="x", padx=12, pady=8)
        self.mic, self.private, self.public = (StringVar(value=PLACEHOLDER) for _ in range(3))
        self.mic_menu = self._field(routes, "Microphone · WASAPI", self.mic, [PLACEHOLDER])
        self.private_menu = self._field(routes, "Private output · AirPods", self.private, [PLACEHOLDER])
        self.public_menu = self._field(routes, "Public output · Speakers", self.public, [PLACEHOLDER])
        self.camera = StringVar(value="Off")
        self.camera_menu = self._field(routes, "Camera", self.camera, ["Off", *(f"Camera {index}" for index in range(5))])
        self.session_settings.extend((self.mic_menu, self.private_menu, self.public_menu, self.camera_menu))
        self.decide_with = StringVar(value=AIRPODS_MOTION)
        if self.offline:
            self.camera_menu.configure(state="disabled")
            self.session_settings.append(self._field(
                routes, "Decide with · offline test", self.decide_with, [AIRPODS_MOTION, BUTTONS_ONLY],
            ))
            label(routes, "AirPods gestures need a head-motion bridge that sends OpenTrack UDP to 127.0.0.1:4242. "
                  "Without it, the Confirm and Reject buttons decide, and the Communication page says so.",
                  size=12, color=MUTED, wraplength=600).pack(fill="x", padx=16, pady=(2, 0))
        for variable in (self.mic, self.private, self.public):
            variable.trace_add("write", lambda *_: self.after_idle(self._maybe_auto_start))
        actions = ctk.CTkFrame(routes, fg_color="transparent")
        actions.pack(fill="x", padx=16, pady=12)
        for title, action in (
            ("Refresh audio", lambda: self._request("devices")),
            ("Scan cameras", lambda: self._request("cameras")),
            ("Calibrate", self._calibrate),
        ):
            control = button(actions, title, action)
            control.pack(side="left", padx=(0, 7))
            self.audio_controls.append(control)
        tones = ctk.CTkFrame(routes, fg_color="transparent")
        tones.pack(fill="x", padx=16, pady=(0, 14))
        for route, title in (("private", "Test private tone"), ("public", "Test speaker tone")):
            control = button(tones, title, lambda value=route: self._test_tone(value), width=158)
            control.pack(side="left", padx=(0, 7))
            self.audio_controls.append(control)
        mic_test = button(tones, "Test mic level", self._test_mic)
        mic_test.pack(side="left", padx=(0, 7))
        self.audio_controls.append(mic_test)
        self.cancel_device = button(routes, "Cancel test · Esc", self.stop_session, width=158)
        self.cancel_device.pack(anchor="w", padx=16, pady=(0, 12))
        consent = card(page)
        consent.pack(fill="x", padx=12, pady=8)
        self.consent = tuple(BooleanVar(value=False) for _ in range(3))
        if self.offline:
            label(consent, "Offline processing", size=17, bold=True).pack(fill="x", padx=16, pady=(10, 0))
            label(consent, "Transcription, interpretation and the preview voice run on this PC. "
                  "Audio and text are not sent to any service, and no API key is used.",
                  size=13, color=MUTED, wraplength=600).pack(fill="x", padx=16, pady=(0, 12))
        else:
            label(consent, "Cloud permissions", size=17, bold=True).pack(fill="x", padx=16, pady=(10, 0))
            for text, variable in zip(("Send recorded audio for transcription", "Send text for reconstruction",
                                       "Send the candidate sentence for voice synthesis"), self.consent):
                self.session_settings.append(self._switch(consent, text, variable))
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=680).pack(fill="x", padx=16, pady=8)

    def _build_access(self, page):
        self._heading(page, "Accessibility", "Adjust speech capture, gesture thresholds, and manual controls.")
        settings = card(page)
        settings.pack(fill="x", padx=12, pady=8)
        self.access = {}
        for key, title, value, choices in (
            ("language", "Speech language · two-letter code", "auto", ["auto", "en", "bg", "es", "fr", "de", "it"]),
            ("voice", "Synthetic voice", "marin", list(SYNTHESIS_VOICES)),
            ("speed", "Voice speed · 0.25–1.5", "1.0", None),
            ("sensitivity", "Gesture sensitivity · 0.65–1.5", "1.0", None),
            ("silence", "Speech-ending silence · seconds", "2.5", None),
            ("gain", "Microphone sensitivity · gain", "1.0", None),
            ("deadline", "Confirmation window · seconds", "30", None),
            ("detector", "Automatic speech detector", "Silero", ["Silero", "Energy"]),
            ("shortcut", "Manual keyboard confirmation", "Ctrl+Enter / Ctrl+R", ["Ctrl+Enter / Ctrl+R", "F8 / F9"]),
        ):
            variable = StringVar(value=value)
            self.access[key] = variable
            control = self._field(settings, title, variable, choices, editable=key == "language")
            if key != "shortcut":
                self.session_settings.append(control)
        self.access["shortcut"].trace_add("write", self._shortcut_changed)
        label(settings, "Set the camera to Off in Devices to use manual confirmation exclusively.",
              size=13, color=MUTED, wraplength=590).pack(fill="x", padx=16, pady=12)
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=680).pack(fill="x", padx=16, pady=8)

    def _build_memory(self, page):
        self._heading(page, "Memory", "Manage the local profile and permissions for saved speech.")
        permissions = card(page)
        permissions.pack(fill="x", padx=12, pady=(5, 10))
        self.profile_switches = tuple(BooleanVar(value=False) for _ in range(3))
        for title, variable in zip(("Enable profile for dashboard sessions", "Learn from confirmed and delivered speech",
                                    "Share relevant examples during cloud reconstruction"), self.profile_switches):
            self._switch(permissions, title, variable)
        data = card(page)
        data.pack(fill="x", padx=12, pady=(0, 9))
        self.hints = {}
        for key, title in (("frequent_words", "Frequent words"), ("names", "Names"),
                           ("custom_vocabulary", "Custom vocabulary"), ("common_expressions", "Common expressions")):
            label(data, title, size=13, bold=True).pack(fill="x", padx=16, pady=(8, 0))
            entry = text_box(data, 42, size=13)
            entry.pack(fill="x", padx=16)
            self.hints[key] = entry
        label(data, "Confirmed speech mappings", size=14, bold=True).pack(fill="x", padx=16, pady=(8, 0))
        label(data, "One mapping per line in the form transcript → sentence | language",
              size=12, color=MUTED).pack(fill="x", padx=16)
        self.examples = text_box(data, 90, size=13)
        self.examples.pack(fill="x", padx=16, pady=(0, 11))
        actions = ctk.CTkFrame(page, fg_color="transparent")
        actions.pack(fill="x", padx=13)
        for title, action in (("Reload", lambda: self._request("profile_load")),
                              ("Save profile", self._save_profile), ("Delete profile", self._delete_profile)):
            control = button(actions, title, action, primary=title == "Save profile")
            control.pack(side="left", padx=(0, 7))
            self.profile_controls.append(control)
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=680).pack(fill="x", padx=16, pady=8)

    def _request(self, command, data=None):
        if self.demo or self.busy or self.closing:
            return
        self.busy = command
        self.stop_event.clear()
        self._sync_buttons()
        self.requests.put((command, data))

    def _sync_buttons(self):
        active = self.busy in ("start", "manual")
        idle = not self.busy and not self.closing
        set_enabled(self.start_button, idle, primary=True)
        set_enabled(self.manual_button, idle)
        set_enabled(self.stop_button, active)
        cancellable = self.busy in ("calibrate", "cameras", "mic_test")
        set_enabled(self.cancel_device, cancellable)
        for control in self.session_settings:
            control.configure(state="disabled" if active else "normal")
        for control in self.audio_controls:
            set_enabled(control, idle and not self.demo)
        for index, control in enumerate(self.profile_controls):
            enabled = idle and not self.demo and (index == 0 or self.profile_loaded)
            set_enabled(control, enabled, primary=index == 1)

    def _selected_audio(self):
        return replace(self.audio_defaults, microphone=self._selection(self.mic),
                       private_output=self._selection(self.private), public_output=self._selection(self.public))

    @staticmethod
    def _selection(variable):
        value = variable.get()
        return value if value != PLACEHOLDER else None

    def _selected_camera(self):
        choice = self.camera.get()
        return None if choice == "Off" else GestureSettings(int(choice.split()[-1]), sensitivity=float(self.access["sensitivity"].get()))

    def _start(self, manual):
        if self.busy or self.closing:
            return
        if self.demo:
            self._start_demo()
            return
        try:
            audio = self._selected_audio()
            if not all((audio.microphone, audio.private_output, audio.public_output)):
                raise ValueError("Select a microphone, private output, and public output in Devices.")
            sensitivity = float(self.access["sensitivity"].get())
            motion = (MotionSettings(sensitivity=sensitivity)
                      if self.offline and self.decide_with.get() == AIRPODS_MOTION else None)
            options = SessionOptions(
                audio=audio,
                listening=ListeningSettings(silence_seconds=float(self.access["silence"].get()),
                                            gain=float(self.access["gain"].get())),
                gestures=None if self.offline else self._selected_camera(),
                offline=self.offline, motion=motion,
                confirmation_seconds=float(self.access["deadline"].get()), manual_seconds=5,
                detector=self.access["detector"].get(), language=self.access["language"].get().strip() or None,
                voice=self.access["voice"].get(), voice_speed=float(self.access["speed"].get()),
                consent=tuple(variable.get() for variable in self.consent),
                personalize=bool(self.profile and self.profile.enabled),
            )
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._apply_view(WorkflowView())
        self.notice.set("Opening the session. The microphone can pick up nearby speech.")
        if self.offline:
            self.mode.set(BUTTONS_LABEL)
            self.notice.set("Preparing the local audio session…")
        self._request("manual" if manual else "start", options)

    def _maybe_auto_start(self):
        """Start listening once, without a click, as soon as offline mode has all three routes."""
        if not self.auto_listen or self.busy or self.closing:
            return
        audio = self._selected_audio()
        if not all((audio.microphone, audio.private_output, audio.public_output)):
            self.notice.set("Select the microphone, AirPods output and speakers in Devices. Listening then starts by itself.")
            return
        self.auto_listen = False
        self._start(False)

    def _calibrate(self):
        try:
            settings = self._selected_camera()
            if settings is None:
                raise ValueError("Select a camera before calibration.")
            self._request("calibrate", settings)
        except ValueError as exc:
            self.notice.set(str(exc))

    def _test_tone(self, route):
        try:
            self._request("tone", (self._selected_audio(), route))
        except ValueError as exc:
            self.notice.set(str(exc))

    def _test_mic(self):
        try:
            settings = self._selected_audio()
            if settings.microphone is None:
                raise ValueError("Select the microphone to test.")
            self._request("mic_test", settings)
        except ValueError as exc:
            self.notice.set(str(exc))

    def _new_devices(self, data):
        self.devices, self.audio_defaults = data
        self.airpods.set(airpods_status(self.devices))
        for menu, variable, direction, default in (
            (self.mic_menu, self.mic, "input", self.audio_defaults.microphone),
            (self.private_menu, self.private, "output", self.audio_defaults.private_output),
            (self.public_menu, self.public, "output", self.audio_defaults.public_output),
        ):
            names = list(dict.fromkeys(device.name for device in self.devices if device.channels(direction)))
            menu.configure(values=[PLACEHOLDER, *names])
            if variable.get() not in names:
                selection = next((name for name in names if name.casefold() == (default or "").casefold()), PLACEHOLDER)
                variable.set(selection)

    def _load_profile(self, profile):
        self.profile = profile
        self.profile_loaded = True
        data = profile or Profile()
        for variable, value in zip(self.profile_switches, (data.enabled, data.learn_confirmed, data.share_context)):
            variable.set(value)
        for name, widget in self.hints.items():
            widget.delete("1.0", "end")
            widget.insert("1.0", "\n".join(_encode_mapping(value) for value in getattr(data, name)))
        self.examples.delete("1.0", "end")
        self.examples.insert("1.0", mapping_lines(data))
        if profile is not None:
            for name, value in (
                ("language", data.preferred_language), ("voice", data.voice), ("speed", data.voice_speed),
                ("sensitivity", data.accessibility.gesture_sensitivity), ("silence", data.accessibility.silence_seconds),
                ("gain", data.accessibility.mic_gain), ("deadline", data.accessibility.confirmation_seconds),
            ):
                if value is not None:
                    self.access[name].set(str(value))

    def _save_profile(self):
        try:
            enabled, learn, share = (variable.get() for variable in self.profile_switches)
            values = {
                "enabled": enabled, "learn_confirmed": enabled and learn, "share_context": enabled and share,
                "preferred_language": self.access["language"].get().strip().lower() or None,
                "voice": self.access["voice"].get(), "voice_speed": float(self.access["speed"].get()),
                "accessibility": {
                    "confirmation_seconds": float(self.access["deadline"].get()),
                    "gesture_sensitivity": float(self.access["sensitivity"].get()),
                    "silence_seconds": float(self.access["silence"].get()), "mic_gain": float(self.access["gain"].get()),
                },
                "confirmed_examples": parse_mappings(self.examples.get("1.0", "end-1c")),
            }
            for name, widget in self.hints.items():
                values[name] = [_decode_mapping(line) for line in widget.get("1.0", "end-1c").splitlines() if line.strip()]
            profile = Profile.model_validate_json(json.dumps(values))
        except ValidationError as exc:
            field = ".".join(map(str, exc.errors(include_input=False)[0]["loc"]))
            self.notice.set(f"Check the settings or text limits for {field}.")
            return
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self._request("profile_save", (profile, self.profile))

    def _delete_profile(self):
        if messagebox.askyesno("Delete local profile", "Delete saved vocabulary, speech mappings, and preferences?", parent=self):
            self._request("profile_delete")

    def _apply_view(self, view):
        if view.confirmation != self.view.confirmation:
            self.sent = None
        self.view = view
        self.state_label.configure(text=STATE_LABEL[view.state])
        render_text(self.transcript, view.transcript or "Waiting for speech…")
        current = len(view.ranked_options) - len(view.alternatives) - 1 if view.candidate else -1
        for index, (title, heading, option) in enumerate(self.option_rows):
            active = index == current
            heading.configure(text=f"{title} · Current preview" if active else title,
                              text_color=CYAN if active else MUTED)
            option.configure(border_color=CYAN if active else EDGE)
            render_text(option, view.ranked_options[index] if index < len(view.ranked_options) else "—")
        new_turn = view.state in (
            State.LISTENING, State.RECORDING, State.TRANSCRIBING, State.RECONSTRUCTING,
            State.GENERATING_AUDIO, State.PRIVATE_PLAYBACK, State.AWAITING_CONFIRMATION,
        )
        if view.state is State.PUBLIC_PLAYBACK:
            self.public_value = "Playing"
        elif view.message.startswith("Delivered"):
            self.public_value = "Delivered"
        elif new_turn or view.state is State.ERROR:
            self.public_value = "Locked"
        self.public_label.configure(text=f"{'Simulated speakers' if self.demo else 'Speakers'} · {self.public_value}")
        latency = "—" if view.processing_seconds is None else f"{view.processing_seconds:.2f} s"
        self.latency_label.configure(text=f"Processing · {latency}")
        stages = dict(view.stage_seconds)
        detail = "  ·  ".join(
            f"{title} {stages[key]:.2f} s"
            for key, title in (("transcription", "ASR"), ("reconstruction", "Intent"), ("synthesis", "Voice"))
            if key in stages
        )
        if detail:
            self.stage_latency.configure(text=detail)
            self.stage_latency.pack(fill="x", padx=16, pady=(0, 9))
        else:
            self.stage_latency.pack_forget()
        if view.message:
            self.notice.set(view.message)
        elif new_turn and self.notice.get().startswith(("Delivered.", "Preparing the local audio session")):
            self.notice.set("")
        self._update_gate()

    def _update_gate(self):
        token = self.view.confirmation
        seconds = max(0.0, token.expires_at - monotonic()) if token is not None else 0.0
        enabled = token is not None and token != self.sent and seconds > 0 and self.busy in ("manual", "start")
        if self.gate_controls != (token, enabled):
            self.gate_controls = token, enabled
            set_enabled(self.confirm, enabled, primary=True)
            set_enabled(self.reject, enabled)
            self.confirm.configure(command=lambda captured=token: self._submit(captured, Decision.CONFIRM))
            self.reject.configure(command=lambda captured=token: self._submit(captured, Decision.REJECT))
        if enabled:
            gate = f"Your decision · {seconds:.0f} s"
        elif token is not None and token == self.sent:
            gate = "Decision sent"
        else:
            gate = "Waiting for a private preview"
        if gate != self.gate_label.cget("text"):
            self.gate_label.configure(text=gate)

    def _submit(self, token, decision):
        if (token is None or token == self.sent or token != self.view.confirmation
                or monotonic() >= token.expires_at or self.busy not in ("start", "manual")):
            return
        self.sent = token
        if self.demo:
            self._demo_decision(decision)
        else:
            if not self.stop_event.is_set():
                self.decisions.put((token, decision))
        self._update_gate()

    def _shortcut_changed(self, *_):
        text = ("F8 confirms · F9 rejects" if self.access["shortcut"].get() == "F8 / F9"
                else "Ctrl+Enter confirms · Ctrl+R rejects")
        self.key_label.configure(text=text)

    def _key_down(self, event):
        key = event.keysym.lower()
        if self.access["shortcut"].get() == "F8 / F9":
            keys = ("f8", "f9")
        elif event.state & 4:
            keys = ("return", "r")
        else:
            return None
        if key in keys:
            if key not in self.held_keys:
                self.held_keys.add(key)
                self._submit(self.view.confirmation, Decision.CONFIRM if key == keys[0] else Decision.REJECT)
            return "break"
        return None

    def _poll(self):
        self.poll_handle = None
        if self.closing:
            return
        for _ in range(60):
            try:
                name, value = self.events.get_nowait()
            except Empty:
                break
            if name == "meter":
                self._meter(value)
            elif name == "view":
                self._apply_view(value)
            elif name == "devices":
                self._new_devices(value)
            elif name == "cameras":
                values = ["Off", *(f"Camera {index}" for index in value)]
                self.camera_menu.configure(values=values)
                if self.camera.get() not in values:
                    self.camera.set("Off")
                self.notice.set("Camera scan complete." if value else "Windows found no webcam at indices 0–4.")
            elif name == "profile":
                self._load_profile(value)
            elif name == "mode":
                self.mode.set(value)
            elif name in ("notice", "error"):
                self.notice.set(value)
            elif name == "finished":
                self.busy = ""
                self._sync_buttons()
                if value in ("start", "manual"):
                    if self.stop_event.is_set():
                        self.public_value = "Locked"
                        self._apply_view(WorkflowView())
                        self.notice.set("Session stopped. Microphone off.")
                if value in ("devices", "cameras") and self.visible_page == "Memory" and not self.profile_loaded:
                    self._request("profile_load")
                if value == "devices":
                    self._maybe_auto_start()
        self._update_gate()
        if not self.process.is_alive():
            self.busy = "offline"
            self._sync_buttons()
            self.notice.set("The audio process exited. Restart the dashboard to reconnect.")
            self._apply_view(WorkflowView())
            return
        self.poll_handle = self.after(35, self._poll)

    def _meter(self, value):
        if not self.demo and not value and self.view.state not in (State.LISTENING, State.RECORDING):
            self.meter.history = [0.0] * len(self.meter.history)
        self.meter.sample(value)
        self.peak_label.configure(text=f"{20 * log10(value):.0f} dBFS" if value > 0 else "— dBFS")

    def stop_session(self, *_):
        if not self.demo and self.busy in ("calibrate", "cameras", "mic_test"):
            self.stop_event.set()
            self.notice.set("Cancelling the device check…")
            return
        if self.busy not in ("start", "manual"):
            return
        if self.demo:
            self._cancel_demo_callbacks()
            self.busy = ""
            self.public_value = "Locked"
            self._apply_view(WorkflowView())
            self._sync_buttons()
            self.notice.set("Simulated session stopped.")
        else:
            self.stop_event.set()
            self.sent = self.view.confirmation
            self.notice.set("Stopping. An in-flight service request may take a moment to finish.")
            self._update_gate()
        self._meter(0)

    def _start_demo(self):
        if self.busy or self.closing:
            return
        self.busy = "start"
        self.demo_attempt = uuid4()
        self.public_value = "Locked"
        self._sync_buttons()
        self.notice.set("Simulated session. Use the confirmation controls to try the workflow.")
        self._apply_view(WorkflowView(state=State.RECORDING))
        self.meter.history = [0.018 + 0.26 * abs(sin(index * 0.44)) ** 2 for index in range(64)]
        self._meter(0.08)
        self.demo_callbacks.append(self.after(450, self._demo_transcribe))

    def _demo_transcribe(self):
        self._meter(0)
        self._apply_view(WorkflowView(state=State.TRANSCRIBING))
        self.demo_callbacks.append(self.after(400, self._demo_reconstruct))

    def _demo_reconstruct(self):
        self._apply_view(WorkflowView(state=State.RECONSTRUCTING, transcript=DEMO_TRANSCRIPT))
        if self.demo_memory:
            candidates = self.demo_memory, DEMO_MILK if self.demo_memory == DEMO_COFFEE else DEMO_COFFEE
        else:
            candidates = DEMO_MILK, DEMO_COFFEE
        self.demo_callbacks.append(self.after(450, lambda: self._demo_preview(*candidates)))

    def _demo_preview(self, sentence, *alternatives):
        self._apply_view(WorkflowView(
            state=State.PRIVATE_PLAYBACK, transcript=DEMO_TRANSCRIPT,
            candidate=sentence, alternatives=alternatives,
            ranked_options=self.view.ranked_options or (sentence, *alternatives),
        ))
        self.demo_callbacks.append(self.after(650, self._demo_enable_confirmation))

    def _demo_enable_confirmation(self):
        self._apply_view(replace(
            self.view, state=State.AWAITING_CONFIRMATION,
            confirmation=Confirmation(self.demo_attempt, uuid4(), monotonic() + 30),
        ))
        self._demo_countdown(self.view.confirmation)

    def _demo_countdown(self, token):
        if token is None or token != self.view.confirmation:
            return
        if monotonic() >= token.expires_at:
            self._finish_demo("Simulated confirmation expired.")
        else:
            self._update_gate()
            self.demo_callbacks.append(self.after(250, lambda: self._demo_countdown(token)))

    def _demo_decision(self, decision):
        if decision is Decision.CONFIRM:
            self._apply_view(replace(self.view, state=State.PUBLIC_PLAYBACK, confirmation=None))
            self.demo_callbacks.append(self.after(900, lambda: self._finish_demo(
                "Simulated speaker delivery complete.", delivered=True,
            )))
        elif self.view.alternatives:
            self._demo_preview(*self.view.alternatives)
        else:
            self._finish_demo("Simulated clarification requested.")

    def _finish_demo(self, message, *, delivered=False):
        self.busy = ""
        self.public_value = "Delivered" if delivered else "Locked"
        self._cancel_demo_callbacks()
        self.meter.history = [0.0] * 64
        self._meter(0)
        if delivered:
            self.demo_memory = self.view.candidate
            render_text(
                self.examples,
                f"{DEMO_TRANSCRIPT} → {self.demo_memory}\n\nSimulated memory clears when the demo closes.",
            )
        self._apply_view(replace(self.view, state=State.IDLE, confirmation=None))
        self._sync_buttons()
        self.notice.set(message)

    def _cancel_demo_callbacks(self):
        for handle in self.demo_callbacks:
            self.after_cancel(handle)
        self.demo_callbacks.clear()

    def close(self):
        if self.closing:
            return
        self.closing = True
        if self.demo:
            self._cancel_demo_callbacks()
            self.destroy()
            return
        if self.poll_handle is not None:
            self.after_cancel(self.poll_handle)
        self.stop_event.set()
        self.requests.put(("quit", None))
        self.withdraw()
        deadline = monotonic() + 3

        def finish():
            if self.process.is_alive() and monotonic() < deadline:
                self.after(50, finish)
                return
            if self.process.is_alive():
                self.process.terminate()
            for channel in (self.requests, self.decisions, self.events):
                channel.cancel_join_thread()
                channel.close()
            self.destroy()

        finish()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="main.py dashboard", description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="Show clearly labeled simulated speech and device state.")
    modes.add_argument("--offline", action="store_true",
                       help="Real microphone with local models only. Listening starts automatically.")
    args = parser.parse_args(argv)
    ctk.set_appearance_mode("dark")
    try:
        Dashboard(demo=args.demo, offline=args.offline).mainloop()
    except TclError as exc:
        parser.exit(1, f"Dashboard could not open Tk. Use Windows Python with Tcl/Tk available. {exc}\n")
    return 0
