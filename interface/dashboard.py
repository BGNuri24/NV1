"""NV1 desktop interface. Tk objects live only in the UI process."""

import argparse
import json
import multiprocessing as mp
import re
import sys
from collections import deque
from dataclasses import replace
from math import cos, log10, pi, sin
from queue import Empty
from time import monotonic
from tkinter import BooleanVar, Canvas, StringVar, TclError, Text, messagebox
from uuid import uuid4

import customtkinter as ctk
from PIL import ImageTk
from pydantic import ValidationError

from config import (
    DEFAULT_OFFLINE_VOICE, DEFAULT_OFFLINE_VOICE_LABEL, DEFAULT_OFFLINE_VOICE_SPEED, OFFLINE_VOICES, SYNTHESIS_VOICES,
    AudioSettings, GestureSettings, ListeningSettings, MotionSettings, resolve_offline_voice,
)
from core.workflow import Confirmation, Decision, State, StemMode, WorkflowView
from interface.airpods_calibration import MotionStep
from interface.dashboard_runtime import BUTTONS_LABEL, SessionOptions, airpods_status, worker
from interface.glass import glass_surface, voice_backdrop
from interface.stem_controls import StemControlsError, StemPress, StemPressCounter, WindowsStemControls
from personalization.profile import Profile


BG = "#121212"
CARD = "#232324"
FIELD = "#1B1B1C"
EDGE = "#545454"
TEXT = "#EEECEA"
MUTED = "#BDBAB7"
ACCENT = "#C5C1BC"
ACCENT_INK = "#DDD9D4"
ACTIVE_FIELD = "#30302F"
VOICE_SURFACE = "#232323"
VOICE_GRID = "#494847"
VOICE_GLOW = "#43413F"
VOICE_CORE = "#3C3A38"
VOICE_ICON = "#ECE7E1"
CONTROL = "#2A2928"
CONTROL_HOVER = "#3A3938"
PRIMARY = "#4A4743"
PRIMARY_HOVER = "#5A554F"
PRIMARY_EDGE = "#948C81"
NAV_SELECTED = "#363532"
DISABLED = "#222223"
DISABLED_TEXT = "#A4A09C"
LAYER_DEPTH = "#191919"
ORANGE = "#F2CF97"
RED = "#FFAEAD"
DEMO_TRANSCRIPT = "cof… mi, please"
DEMO_MILK = "Could I have some milk, please?"
DEMO_COFFEE = "Could I have coffee with milk, please?"
DEMO_ALTERNATE = "I'd like a coffee and some milk, please."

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
STATE_ACCENT = {
    State.LISTENING: ACCENT_INK,
    State.RECORDING: RED,
    State.PRIVATE_PLAYBACK: ACCENT_INK,
    State.AWAITING_CONFIRMATION: ORANGE,
    State.PUBLIC_PLAYBACK: ACCENT_INK,
    State.CLARIFICATION_REQUIRED: ORANGE,
    State.ERROR: RED,
}
CAPTURING = (State.LISTENING, State.RECORDING)
VOICE_PROCESSING = (State.TRANSCRIBING, State.RECONSTRUCTING, State.GENERATING_AUDIO)
PLACEHOLDER = "Choose a device"
AIRPODS_MOTION = "AirPods nod / shake"
AIRPODS_STEM = "AirPods stem presses"
AIRPODS_STEM_SCAN = "AirPods single-press scan"
AIRPODS_STEM_REVIEW = "AirPods sequential review"
STEM_MODES = {AIRPODS_STEM_REVIEW: StemMode.REVIEW, AIRPODS_STEM_SCAN: StemMode.SCAN,
              AIRPODS_STEM: StemMode.PATTERNS}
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
            "confirmations": 1,
        })
    return mappings


def label(parent, text="", *, size=14, bold=False, color=TEXT, **kwargs):
    font = ("Segoe UI", size, "bold" if bold else "normal")
    return ctk.CTkLabel(parent, text=text, font=font, text_color=color, anchor="w", justify="left", **kwargs)


def button(parent, text, command, *, primary=False, width=132):
    return ctk.CTkButton(
        parent, text=text, command=command, width=width, height=40, corner_radius=19, border_width=1,
        fg_color=PRIMARY if primary else CONTROL, hover_color=PRIMARY_HOVER if primary else CONTROL_HOVER,
        border_color=PRIMARY_EDGE if primary else EDGE,
        text_color=TEXT, text_color_disabled=DISABLED_TEXT,
        font=("Segoe UI", 14, "bold"),
    )


def set_enabled(control, enabled, *, primary=False):
    control.configure(state="normal" if enabled else "disabled",
                      fg_color=(PRIMARY if primary else CONTROL) if enabled else DISABLED,
                      border_color=(PRIMARY_EDGE if primary else EDGE) if enabled else DISABLED)


def option_menu(parent, variable, values, *, width=140, height=38, corner_radius=10):
    return ctk.CTkOptionMenu(
        parent, variable=variable, values=values, width=width, height=height,
        fg_color=FIELD, button_color=CONTROL, button_hover_color=CONTROL_HOVER,
        dropdown_fg_color=CARD, dropdown_hover_color=ACTIVE_FIELD, dropdown_text_color=TEXT,
        text_color=TEXT, text_color_disabled=MUTED, corner_radius=corner_radius, font=("Segoe UI", 14),
    )


def text_box(parent, height, *, size=15, surface=FIELD, text_padding=8):
    return ctk.CTkTextbox(parent, height=height, fg_color=surface, text_color=TEXT,
                          border_width=0, corner_radius=11,
                          scrollbar_button_color=EDGE, scrollbar_button_hover_color=MUTED,
                          font=("Segoe UI", size), wrap="word", padx=12, pady=text_padding)


def render_text(widget, value):
    if widget.get("1.0", "end-1c") == value:
        return
    widget.configure(state="normal")
    widget.delete("1.0", "end")
    widget.insert("1.0", value)
    widget.configure(state="disabled")


class GlassPanel(ctk.CTkFrame):
    def __init__(self, parent, *, fg_color=CARD, corner_radius=22, **kwargs):
        self.glass_size = None
        self.glass_image = None
        super().__init__(parent, fg_color=fg_color, corner_radius=corner_radius, **kwargs)

    def _draw(self, no_color_updates=False):
        super()._draw(no_color_updates)
        canvas = self._canvas
        if not canvas.winfo_exists():
            return
        width = round(self._apply_widget_scaling(self._current_width))
        height = round(self._apply_widget_scaling(self._current_height))
        if min(width, height) < 4:
            return
        radius = min(round(self._apply_widget_scaling(self._corner_radius)), width // 2, height // 2)
        shape = width, height, radius, self._fg_color
        if shape != self.glass_size:
            self.glass_size = shape
            self.glass_image = ImageTk.PhotoImage(glass_surface(*shape), master=canvas)
            canvas.delete("glass")
            canvas.create_image(0, 0, image=self.glass_image, anchor="nw", tags="glass")
        canvas.tag_raise("glass")


def section(parent, title, *, glass=True):
    group = GlassPanel(parent, corner_radius=21) if glass else ctk.CTkFrame(parent, fg_color="transparent")
    heading = ctk.CTkFrame(group, fg_color="transparent")
    heading.pack(fill="x", padx=14, pady=(9, 4) if glass else (4, 2))
    label(heading, title, size=18, bold=True).pack(side="left")
    ctk.CTkFrame(heading, width=1, height=1, corner_radius=0, fg_color=EDGE).pack(
        side="left", fill="x", expand=True, padx=(13, 0),
    )
    return group


def columns(parent):
    row = ctk.CTkFrame(parent, fg_color="transparent")
    row.pack(fill="x", pady=(1, 10))
    row.grid_columnconfigure((0, 1), weight=1, uniform="page")
    left, right = (ctk.CTkFrame(row, fg_color="transparent") for _ in range(2))
    left.grid(row=0, column=0, sticky="new", padx=(0, 9))
    right.grid(row=0, column=1, sticky="new", padx=(9, 0))
    return left, right


class PageScroll(ctk.CTkScrollableFrame):
    """Keep a readable center column and ease vertical wheel movement."""

    def __init__(self, parent):
        super().__init__(parent, fg_color=BG, corner_radius=0, scrollbar_button_color=EDGE,
                         scrollbar_button_hover_color=PRIMARY_EDGE)
        self.target = None
        self.motion = None
        self.grid_columnconfigure((0, 2), weight=1, uniform="margin")
        self.content = ctk.CTkFrame(self, fg_color="transparent")
        self.content.grid(row=0, column=1, sticky="ew", pady=(0, 24))
        self.bind("<Configure>", self._center, add="+")
        self.bind("<Unmap>", lambda _: self._stop_scroll(), add="+")
        self._scrollbar.configure(command=self._drag, width=12)

    def _center(self, event):
        self.grid_columnconfigure(1, minsize=max(0, min(event.width - 16, round(self._apply_widget_scaling(1250)))))

    def _drag(self, *arguments):
        self._stop_scroll()
        self._parent_canvas.yview(*arguments)

    def _mouse_wheel_all(self, event):
        if not self.winfo_viewable() or not self.check_if_master_is_canvas(event.widget) or not event.delta:
            return
        if self._shift_pressed:
            return
        if isinstance(event.widget, Text):
            start, end = event.widget.yview()
            if (event.delta > 0 and start > 0) or (event.delta < 0 and end < 1):
                return
        start, end = self._parent_canvas.yview()
        region = self._parent_canvas.bbox("all")
        if region is None or end - start >= 1:
            return
        distance = event.delta / 120 if sys.platform == "win32" else event.delta
        origin = self.target if self.target is not None else start
        self.target = max(0, min(1 - (end - start), origin - distance * 74 / max(1, region[3] - region[1])))
        if self.motion is None:
            self._scroll()

    def _scroll(self):
        self.motion = None
        current, end = self._parent_canvas.yview()
        self.target = max(0, min(self.target, 1 - (end - current)))
        remaining = self.target - current
        extent = self._parent_canvas.bbox("all")
        if extent is None or abs(remaining) * max(1, extent[3] - extent[1]) <= 3:
            self._parent_canvas.yview_moveto(self.target)
            self.target = None
            return
        self._parent_canvas.yview_moveto(current + remaining * 0.33)
        self.motion = self.after(16, self._scroll)

    def _stop_scroll(self):
        if self.motion is not None:
            self.after_cancel(self.motion)
        self.motion = self.target = None

    def pack_forget(self):
        self._stop_scroll()
        super().pack_forget()

    def destroy(self):
        self._stop_scroll()
        super().destroy()


class OptionLayer(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=LAYER_DEPTH, corner_radius=19)
        self.surface = GlassPanel(self, bg_color=BG, corner_radius=19)
        self.surface.pack(fill="x", padx=(0, 4), pady=(0, 3))
        self.active = False
        self.depth = 4
        self.motion = None
        self.bind("<Unmap>", lambda _: self._finish_motion(), add="+")

    def show_active(self, active):
        if active == self.active:
            return
        self.active = active
        self.surface.configure(fg_color=ACTIVE_FIELD if active else CARD)
        self.configure(fg_color=NAV_SELECTED if active else LAYER_DEPTH)
        self.surface.configure(bg_color=BG)
        if self.motion is None and self.winfo_viewable():
            self._step()
        elif not self.winfo_viewable():
            self._finish_motion()

    def _step(self):
        self.motion = None
        if not self.winfo_viewable():
            self._finish_motion()
            return
        goal = 13 if self.active else 4
        self.depth += (goal - self.depth) * 0.37
        if abs(goal - self.depth) < 0.5:
            self.depth = goal
        self.surface.pack_configure(padx=(0, round(self.depth)))
        if self.depth != goal:
            self.motion = self.after(16, self._step)

    def _finish_motion(self):
        if self.motion is not None:
            self.after_cancel(self.motion)
            self.motion = None
        self.depth = 13 if self.active else 4
        self.surface.pack_configure(padx=(0, self.depth))

    def destroy(self):
        self._finish_motion()
        super().destroy()


class AudioMeter(Canvas):
    """Show recent mic levels or the current processing state."""

    BAR_COUNT = 24

    def __init__(self, parent):
        super().__init__(parent, height=106, width=1, highlightthickness=0, bg=VOICE_SURFACE)
        self.level = self.target = 0.0
        self.state = State.IDLE
        self.history = deque([0.0] * self.BAR_COUNT, maxlen=self.BAR_COUNT)
        self.animation = None
        self.reflection = self.create_image(0, 0, anchor="nw")
        self.reflection_image = None
        self.reflection_size = None
        self.guides = [self.create_line(0, 0, 0, 0, dash=(2, 5)) for _ in range(3)]
        self.trace = [self.create_line(0, 0, 0, 0, smooth=True, width=2, state="hidden") for _ in range(4)]
        self.bars = [self.create_line(0, 0, 0, 0, capstyle="round") for _ in range(self.BAR_COUNT * 2)]
        self.rings = [self.create_oval(0, 0, 0, 0) for _ in range(3)]
        self.orbit = [self.create_oval(0, 0, 0, 0, outline="", state="hidden") for _ in range(3)]
        self.core = self.create_image(0, 0)
        self.core_image = None
        self.core_diameter = None
        self.glyph = [self.create_line(0, 0, 0, 0, capstyle="round") for _ in range(4)]
        self.bind("<Configure>", lambda _: self.draw())
        self.bind("<Map>", lambda _: self._start_animation())
        self.bind("<Unmap>", lambda _: self.clear())

    def show_state(self, state):
        if state != self.state:
            self.state = state
            if state not in CAPTURING:
                self.clear()
            self._start_animation()

    def sample(self, peak):
        self.target = max(0.0, min(1.0, (20 * log10(max(peak, 0.001)) + 60) / 60))
        self._start_animation()

    def _start_animation(self):
        animated = (
            self.state in (*CAPTURING, *VOICE_PROCESSING, State.PRIVATE_PLAYBACK, State.PUBLIC_PLAYBACK)
            or self.target or any(self.history)
        )
        if self.animation is None and self.winfo_viewable() and animated:
            self.animation = self.after(27, self._animate)

    def _animate(self):
        self.animation = None
        if not self.winfo_viewable():
            self.clear()
            return
        response = 0.58 if self.target > self.level else 0.24
        self.level += (self.target - self.level) * response
        if abs(self.target - self.level) < 0.006:
            self.level = self.target
        self.history.appendleft(self.level)
        self.draw()
        self._start_animation()

    def clear(self):
        if self.animation is not None:
            self.after_cancel(self.animation)
            self.animation = None
        self.level = self.target = 0.0
        self.history.extend([0.0] * self.history.maxlen)
        self.draw()

    def destroy(self):
        if self.animation is not None:
            self.after_cancel(self.animation)
        super().destroy()

    def draw(self):
        width, height = self.winfo_width(), self.winfo_height()
        if width < 42:
            return
        center, middle = width / 2, height / 2
        reach = min(center - 18, 555)
        gap = min(48, height * 0.61, reach * 0.4)
        step = (reach - gap) / (self.BAR_COUNT - 1)
        if (width, height) != self.reflection_size:
            self.reflection_size = width, height
            self.reflection_image = ImageTk.PhotoImage(voice_backdrop(width, height, VOICE_SURFACE), master=self)
            self.itemconfigure(self.reflection, image=self.reflection_image)
        for index, guide in enumerate(self.guides, start=-1):
            y = middle + index * height * 0.29
            self.coords(guide, center - reach, y, center + reach, y)
            self.itemconfigure(guide, fill=VOICE_GRID)
        active = any(self.history)
        for wing, direction in enumerate((-1, 1)):
            top, lower = [], []
            for distance, strength in enumerate(self.history):
                x = center + direction * (gap + distance * step)
                taper = 1 - 0.78 * distance / (self.BAR_COUNT - 1)
                radius = 1 + height * 0.38 * strength ** 1.3 * taper
                bar = self.bars[wing * self.BAR_COUNT + distance]
                self.coords(bar, x, middle - radius, x, middle + radius)
                fill = VOICE_GRID if strength < 0.02 else ACCENT_INK if distance < 9 else ACCENT
                self.itemconfigure(bar, fill=fill, width=min(5, max(2, int(step * 0.40))))
                top.extend((x, middle - radius - 2))
                lower.extend((x, middle + radius + 2))
            for item, points in zip(self.trace[wing * 2:wing * 2 + 2], (top, lower)):
                self.coords(item, *points)
                self.itemconfigure(item, fill=VOICE_GLOW, state="normal" if active else "hidden")
        self._draw_core(center, middle, min(22, height * 0.26))

    def _draw_core(self, x, y, radius):
        working = self.state in VOICE_PROCESSING
        previewing = self.state in (State.PRIVATE_PLAYBACK, State.PUBLIC_PLAYBACK)
        for index, ring in enumerate(self.rings, start=1):
            pulse = (0.11 * sin(monotonic() * 3 - index) if self.state is not State.IDLE else 0)
            spread = radius * (1 + 0.19 * index + self.level * (index + 2) * 0.064 + pulse)
            self.coords(ring, x - spread, y - spread, x + spread, y + spread)
            self.itemconfigure(ring, outline=VOICE_GLOW if index == 1 else VOICE_GRID, width=1)
        for index, dot in enumerate(self.orbit):
            angle = monotonic() * 3.8 + index * 2 * pi / 3
            distance = radius * 1.47
            dx = x + distance * cos(angle)
            dy = y + distance * sin(angle)
            self.coords(dot, dx - 2, dy - 2, dx + 2, dy + 2)
            self.itemconfigure(dot, fill=ACCENT_INK, state="normal" if working or previewing else "hidden")
        diameter = max(4, round(2 * radius))
        if diameter != self.core_diameter:
            self.core_diameter = diameter
            self.core_image = ImageTk.PhotoImage(glass_surface(diameter, diameter, diameter // 2, VOICE_CORE), master=self)
            self.itemconfigure(self.core, image=self.core_image)
        self.coords(self.core, x, y)
        glyph = (
            (x, y - 6, x, y + 1),
            (x - 7, y, x - 7, y + 3, x - 4, y + 6, x + 4, y + 6, x + 7, y + 3, x + 7, y),
            (x, y + 6, x, y + 10),
            (x - 3, y + 10, x + 3, y + 10),
        )
        for index, (line, points) in enumerate(zip(self.glyph, glyph)):
            self.coords(line, *points)
            self.itemconfigure(line, fill=VOICE_ICON, width=6 if index == 0 else 1.5, smooth=index == 1)


class NavigationRail(Canvas):
    def __init__(self, parent):
        super().__init__(parent, height=2, width=1, highlightthickness=0, bg=CARD)
        self.indicator = self.create_rectangle(0, 0, 0, 0, outline="")
        self.position = None
        self.animation = None

    def point_to(self, tab, *, animate=False):
        if self.winfo_width() <= 1 or tab.winfo_width() <= 1:
            return
        left = tab.master.winfo_x() + tab.winfo_x() - self.winfo_x() + 10
        end = (left, left + tab.winfo_width() - 20)
        if self.animation is not None:
            self.after_cancel(self.animation)
            self.animation = None
        if self.position is None or not animate or self.position == end:
            self._draw(end)
            return
        start = self.position
        began = monotonic()

        def move():
            self.animation = None
            fraction = min(1.0, (monotonic() - began) / 0.18)
            eased = 1 - (1 - fraction) ** 3
            self._draw(tuple(a + (b - a) * eased for a, b in zip(start, end)))
            if fraction < 1:
                self.animation = self.after(16, move)

        move()

    def _draw(self, position):
        self.position = position
        self.itemconfigure(self.indicator, fill=ACCENT_INK)
        self.coords(self.indicator, position[0], 0, position[1], self.winfo_height())

    def destroy(self):
        if self.animation is not None:
            self.after_cancel(self.animation)
        super().destroy()


class MotionGuide(ctk.CTkToplevel):
    def __init__(self, parent, close):
        super().__init__(parent, fg_color=BG)
        self.title("AirPods calibration")
        self.transient(parent)
        self.geometry(f"536x386+{parent.winfo_rootx() + 85}+{parent.winfo_rooty() + 55}")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", close)
        self.bind("<Escape>", lambda _: close())
        self.bind("<Return>", lambda _: self.primary.invoke() if self.primary.winfo_manager() else None)
        surface = GlassPanel(self)
        surface.pack(fill="both", expand=True, padx=8, pady=8)
        self.step = label(surface, size=15, bold=True, color=ACCENT_INK)
        self.step.pack(fill="x", padx=26, pady=(22, 4))
        self.progress = ctk.CTkProgressBar(surface, height=7, fg_color=EDGE, progress_color=ACCENT)
        self.progress.pack(fill="x", padx=26, pady=(0, 16))
        self.heading = label(surface, size=29, bold=True)
        self.heading.pack(fill="x", padx=26)
        self.cue = label(surface, size=15, bold=True, color=ACCENT_INK)
        self.cue.pack(fill="x", padx=26, pady=(7, 0))
        self.instruction = label(surface, size=18, wraplength=465)
        self.instruction.pack(fill="x", padx=26, pady=(5, 3))
        self.detail = label(surface, size=14, color=MUTED, wraplength=465)
        self.detail.pack(fill="x", padx=26)
        actions = ctk.CTkFrame(surface, fg_color="transparent")
        actions.pack(side="bottom", fill="x", padx=26, pady=22)
        self.primary = button(actions, "", None, primary=True, width=150)
        self.secondary = button(actions, "Cancel", close, width=100)
        self.secondary.pack(side="right")
        self.grab_set()
        self.focus_set()

    def _action(self, text="", command=None):
        if command is None:
            self.primary.pack_forget()
            return
        self.primary.configure(text=text, command=command)
        self.primary.pack(side="left")
        self.primary.focus_set()

    def show(self, step: MotionStep):
        self.step.configure(text=f"Step {step.number} of {step.total}" if step.number else "AirPods calibration")
        self.progress.set(max(0, step.number - 1) / step.total)
        self.heading.configure(text=step.title)
        self.cue.configure(text=step.cue, text_color=ORANGE if step.cue in ("HOLD STILL", "KEEP LOOKING DOWN",
                                                                           "READING MOTION") else ACCENT_INK)
        self.instruction.configure(text=step.instruction)
        self.detail.configure(text=step.detail)
        self.secondary.configure(text="Cancel")
        self._action()

    def finish(self, title, message, action="", command=None):
        self.heading.configure(text=title)
        self.cue.configure(text="")
        self.instruction.configure(text=message)
        self.detail.configure(text="")
        self.secondary.configure(text="Close")
        self._action(action, command)

    def wait(self, message):
        self._action()
        self.cue.configure(text="")
        self.instruction.configure(text=message)
        self.detail.configure(text="")


class Dashboard(ctk.CTk):
    def __init__(self, *, demo=False, offline=False, airpods_stem=False):
        ctk.set_appearance_mode("dark")
        super().__init__(fg_color=BG)
        self.geometry("1150x820")
        self.minsize(970, 670)
        self.demo = demo
        self.offline = offline and not demo
        self.airpods_stem = self.offline and airpods_stem
        self.title("NV1")
        self.auto_listen = self.offline and not self.airpods_stem
        self.mode = StringVar(value=BUTTONS_LABEL if self.offline else "")
        self.decide_with = StringVar(value=AIRPODS_STEM_REVIEW if self.airpods_stem else AIRPODS_MOTION)
        self.busy = ""
        self.motion_guide: MotionGuide | None = None
        self.motion_ready = False
        self.gesture_feedback = (None, "")
        self.view = WorkflowView()
        self.sent = None
        self.closing = False
        self.devices = []
        self.audio_defaults = AudioSettings()
        self.offline_voice_preferences_loaded = False
        self.profile = None
        self.profile_loaded = False
        self.held_keys = set()
        self.audio_controls = []
        self.profile_controls = []
        self.session_settings = []
        self.access = {"voice": StringVar(value=DEFAULT_OFFLINE_VOICE_LABEL if self.offline else "marin")}
        self.visible_page = ""
        self.gate_controls = None
        self.gate_duration = 0.0
        self.demo_callbacks = []
        self.demo_memory = ""
        self.poll_handle = None
        self.stem_controls: WindowsStemControls | None = None
        self.stem_token: Confirmation | None = None
        self.stem_counter = StemPressCounter()
        self.stem_test_counted = False
        self.stem_test_missing: set[int] = set()
        self.stem_test_deadline = 0.0
        self.public_value = "Locked"
        self.notice = StringVar(value="")
        self.airpods = StringVar(value="Simulated AirPods" if demo else "Checking audio endpoints…")
        self._build()
        self.bind("<Configure>", self._fit_voice_panel, add="+")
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
            self._request("devices", self.offline)
            self.poll_handle = self.after(35, self._poll)
        else:
            self.notice.set("Choose Start listening to begin. This demo uses simulated data, with no live devices or cloud services.")
            render_text(self.examples, "Simulated memory appears here after a confirmed delivery.")
            self._sync_buttons()

    def _build(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)
        self.navigation = GlassPanel(self, corner_radius=22)
        self.navigation.grid(row=0, column=0, pady=(6, 0))
        links = ctk.CTkFrame(self.navigation, fg_color="transparent")
        links.pack(fill="x", padx=10, pady=(6, 2))
        self.navigation_rail = NavigationRail(self.navigation)
        self.navigation_rail.pack(fill="x", padx=12, pady=(0, 5))
        self.navigation_rail.bind("<Configure>", lambda _: self.navigation_rail.point_to(self.tabs[self.visible_page])
                                  if self.visible_page else None)
        self.main = ctk.CTkFrame(self, fg_color=BG, corner_radius=0)
        self.main.grid(row=1, column=0, sticky="nsew")
        self.pages = {}
        self.tabs = {}
        for name, build, width in (
            ("Communication", self._build_session, 150),
            ("Devices", self._build_devices, 96),
            ("Accessibility", self._build_access, 126),
            ("Memory", self._build_memory, 96),
        ):
            nav = button(links, name, lambda page=name: self._show(page), width=width)
            nav.configure(height=32)
            nav.pack(side="left", padx=(0, 4))
            self.tabs[name] = nav
            page = PageScroll(self.main)
            self.pages[name] = page
            build(page.content)
        if self.demo:
            label(links, "Simulated demo", size=12, bold=True, color=ORANGE).pack(side="right", padx=(12, 0))
        self._show("Devices" if self.airpods_stem else "Communication")

    def _fit_voice_panel(self, event):
        if event.widget is self:
            compact = event.height < 745
            height = 48 if compact else 106
            if int(self.meter.cget("height")) != height:
                self.meter.configure(height=height)
                self.voice_panel.grid_configure(pady=(1, 2 if compact else 8))
                self.meter_caption.pack_configure(pady=(0 if compact else 3, 0))
                self.meter.pack_configure(pady=(0, 1 if compact else 5))

    def _show(self, name):
        animate = bool(self.visible_page and self.visible_page != name)
        self.visible_page = name
        for key, page in self.pages.items():
            page.pack_forget()
            self.tabs[key].configure(fg_color=NAV_SELECTED if name == key else CARD,
                                     hover_color=CONTROL_HOVER if name == key else CONTROL,
                                     border_color=EDGE if name == key else CARD,
                                     text_color=ACCENT_INK if name == key else MUTED)
        self.pages[name].pack(fill="both", expand=True, padx=(15, 11), pady=(4, 7))
        if name == "Communication":
            self.after_idle(self.meter._start_animation)
        self.navigation_rail.point_to(self.tabs[name], animate=animate)
        if name == "Memory" and not self.profile_loaded and not self.demo and not self.busy:
            self._request("profile_load")

    def _heading(self, parent, title, description=None):
        header = ctk.CTkFrame(parent, fg_color="transparent")
        header.pack(fill="x", padx=13, pady=(5, 6))
        label(header, title, size=35, bold=True).pack(anchor="w", pady=(3, 0))
        if description:
            label(header, description, size=14, color=MUTED, wraplength=570).pack(anchor="w")

    def _build_session(self, page):
        self._heading(page, "Communication")
        hero = GlassPanel(page, fg_color=VOICE_SURFACE, corner_radius=27)
        hero.pack(fill="x", padx=12, pady=(0, 6))
        hero.grid_columnconfigure(0, weight=1)
        session = ctk.CTkFrame(hero, fg_color="transparent")
        session.grid(row=0, column=0, sticky="w", padx=(16, 8), pady=(7, 1))
        status = ctk.CTkFrame(session, fg_color="transparent")
        status.pack(fill="x")
        self.state_indicator = ctk.CTkFrame(status, width=9, height=9, corner_radius=4, fg_color=MUTED)
        self.state_indicator.pack(side="left", padx=(0, 8))
        self.state_label = label(status, "Microphone off", size=22, bold=True)
        self.state_label.pack(side="left")
        label(session, size=12, color=MUTED, textvariable=self.airpods).pack(anchor="w")
        actions = ctk.CTkFrame(hero, fg_color="transparent")
        actions.grid(row=0, column=1, sticky="e", padx=(8, 16), pady=(7, 1))
        if self.offline:
            label(actions, "Voice", size=12, color=MUTED).pack(side="left", padx=(0, 7))
            voice = option_menu(actions, self.access["voice"], list(OFFLINE_VOICES),
                                width=104, height=34, corner_radius=16)
            voice.pack(side="left", padx=(0, 12))
            self.session_settings.append(voice)
        self.start_button = button(actions, "Start listening", lambda: self._start(False), primary=True, width=125)
        self.start_button.pack(side="left", padx=(0, 8))
        self.manual_button = button(actions, "Record once", lambda: self._start(True), width=113)
        self.manual_button.pack(side="left", padx=(0, 8))
        self.stop_button = button(actions, "Stop · Esc", self.stop_session, width=88)
        self.stop_button.pack(side="left")
        for action in (self.start_button, self.manual_button, self.stop_button):
            action.configure(height=36)

        self.voice_panel = ctk.CTkFrame(hero, fg_color=VOICE_SURFACE, corner_radius=16)
        self.voice_panel.grid(row=1, column=0, columnspan=2, sticky="ew", padx=20, pady=(1, 8))
        self.meter_caption = ctk.CTkFrame(self.voice_panel, fg_color="transparent")
        self.meter_caption.pack(anchor="center", pady=(3, 0))
        label(self.meter_caption, "Microphone level", size=13, bold=True, color=ACCENT_INK).pack(side="left")
        self.peak_label = label(self.meter_caption, "— dBFS", size=12, color=ACCENT_INK, fg_color=VOICE_GLOW,
                                corner_radius=7, padx=8)
        self.peak_label.pack(side="left", padx=(9, 0))
        self.meter = AudioMeter(self.voice_panel)
        self.meter.pack(fill="x", padx=8, pady=(0, 5))

        row = ctk.CTkFrame(page, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 8))
        row.grid_columnconfigure(0, weight=1)
        row.grid_columnconfigure(1, minsize=278)

        speech = ctk.CTkFrame(row, fg_color="transparent")
        speech.grid(row=0, column=0, sticky="new", padx=(0, 14))
        transcript_group = section(speech, "Raw speech-to-text", glass=False)
        transcript_group.pack(fill="x", pady=(0, 3))
        self.transcript = text_box(transcript_group, 40, size=17, surface=BG, text_padding=4)
        self.transcript.pack(fill="x", padx=4)
        self.option_rows = []
        self.option_buttons = []
        self.option_layers = []
        for index, title in enumerate(("Best option", "Second best", "Third best")):
            layer = OptionLayer(speech)
            layer.pack(fill="x", padx=(index * 13, 0), pady=(0, 5))
            self.option_layers.append(layer)
            option_header = ctk.CTkFrame(layer.surface, fg_color="transparent")
            option_header.pack(fill="x", padx=(14, 10), pady=(4, 0))
            heading = label(option_header, title, color=MUTED, size=13, bold=True)
            heading.pack(side="left")
            select = button(option_header, f"Preview · {index + 1}", lambda: None, width=108)
            select.configure(height=29, corner_radius=14)
            select.pack(side="right")
            self.option_buttons.append(select)
            option = text_box(layer.surface, 33, size=17, surface=CARD, text_padding=4)
            option.pack(fill="x", padx=(11, 12), pady=(0, 5))
            self.option_rows.append((title, heading, option))

        side = ctk.CTkFrame(row, fg_color="transparent")
        side.grid(row=0, column=1, sticky="new")
        gate = GlassPanel(side)
        gate.pack(fill="x")
        label(gate, "Confirmation", size=17, bold=True).pack(fill="x", padx=16, pady=(12, 2))
        self.public_label = label(gate, "Speakers · Locked", size=14, bold=True, fg_color=FIELD, corner_radius=11, padx=11)
        self.public_label.pack(fill="x", padx=16, pady=(3, 9))
        self.gate_label = label(gate, "Waiting for a private preview", size=13, color=MUTED, wraplength=230)
        self.gate_label.pack(fill="x", padx=16, pady=(0, 4))
        self.gate_timer = ctk.CTkProgressBar(gate, height=5, fg_color=CARD, progress_color=CARD)
        self.gate_timer.set(0)
        self.gate_timer.pack(fill="x", padx=16, pady=(0, 7))
        self.confirm = button(gate, "Confirm and speak", lambda: None, primary=True)
        self.confirm.pack(fill="x", padx=16, pady=(0, 6))
        self.reject = button(gate, "Reject preview", lambda: None)
        self.reject.pack(fill="x", padx=16)
        self.key_label = label(gate, "Ctrl+Enter confirms · Ctrl+R rejects", size=12, color=MUTED)
        self.key_label.pack(fill="x", padx=16, pady=(6, 10))
        if self.offline:
            label(gate, size=12, color=MUTED, wraplength=230, textvariable=self.mode).pack(
                fill="x", padx=16, pady=(0, 12),
            )

        timing = ctk.CTkFrame(side, fg_color="transparent")
        timing.pack(fill="x", pady=(9, 0))
        ctk.CTkFrame(timing, height=1, corner_radius=0, fg_color=EDGE).pack(fill="x", padx=16)
        self.latency_label = label(timing, "Processing · —", size=14, bold=True, wraplength=230)
        self.latency_label.pack(fill="x", padx=16, pady=(8, 8))
        self.stage_latency = label(timing, size=12, color=MUTED, wraplength=230)
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=710).pack(
            fill="x", padx=13, pady=(0, 8),
        )
        self._apply_view(self.view)

    def _field(self, parent, title, variable, values=None, *, editable=False):
        label(parent, title, bold=True, size=13).pack(fill="x", padx=16, pady=(9, 1))
        if values is None:
            widget = ctk.CTkEntry(parent, textvariable=variable, height=38, fg_color=FIELD, border_width=0,
                                  corner_radius=10,
                                  text_color=TEXT, font=("Segoe UI", 14))
        elif editable:
            widget = ctk.CTkComboBox(parent, variable=variable, values=values, height=38,
                                    fg_color=FIELD, button_color=CONTROL, button_hover_color=CONTROL_HOVER,
                                    dropdown_fg_color=CARD, dropdown_hover_color=ACTIVE_FIELD,
                                    dropdown_text_color=TEXT, text_color=TEXT, text_color_disabled=MUTED,
                                    border_width=0, corner_radius=10, font=("Segoe UI", 14))
        else:
            widget = option_menu(parent, variable, values)
        widget.pack(fill="x", padx=16, pady=(0, 7))
        return widget

    def _switch(self, parent, text, variable, command=None):
        switch = ctk.CTkCheckBox(parent, text=text, variable=variable, command=command,
                                 text_color=TEXT, font=("Segoe UI", 14), border_color=MUTED,
                                 fg_color=PRIMARY, hover_color=PRIMARY_HOVER, checkmark_color=TEXT)
        switch.pack(fill="x", padx=16, pady=7)
        return switch

    def _build_devices(self, page):
        self._heading(page, "Devices", "Choose the microphone and the two playback routes for NV1.")
        left, right = columns(page)
        routes = section(left, "Audio routing")
        routes.pack(fill="x")
        self.mic, self.private, self.public = (StringVar(value=PLACEHOLDER) for _ in range(3))
        self.mic_menu = self._field(routes, "Microphone · WASAPI", self.mic, [PLACEHOLDER])
        self.private_menu = self._field(routes, "Private output · AirPods", self.private, [PLACEHOLDER])
        self.public_menu = self._field(routes, "Public output · Speakers", self.public, [PLACEHOLDER])
        self.camera = StringVar(value="Off")
        self.session_settings.extend((self.mic_menu, self.private_menu, self.public_menu))
        self.stem_test_status = StringVar(value="Test AirPods buttons checks the selected press mode.")
        if self.offline:
            self.session_settings.append(self._field(
                routes, "Decide with", self.decide_with, [*STEM_MODES, AIRPODS_MOTION, BUTTONS_ONLY],
            ))
            label(routes, textvariable=self.stem_test_status, size=13, color=MUTED,
                  wraplength=600).pack(fill="x", padx=16, pady=(2, 10))
        else:
            self.camera_menu = self._field(routes, "Camera", self.camera, ["Off", *(f"Camera {index}" for index in range(5))])
            self.session_settings.append(self.camera_menu)
        for variable in (self.mic, self.private, self.public):
            variable.trace_add("write", lambda *_: self.after_idle(self._maybe_auto_start))
        diagnostics = section(right, "Device checks")
        diagnostics.pack(fill="x")
        actions = ctk.CTkFrame(diagnostics, fg_color="transparent")
        actions.pack(fill="x", padx=16, pady=(8, 4))
        actions.grid_columnconfigure((0, 1), weight=1, uniform="diagnostics")
        checks = [("Refresh audio", lambda: self._request("devices", self.offline))]
        if self.offline:
            checks.extend((("Calibrate AirPods", lambda: self._test_airpods_motion(recalibrate=True)),
                           ("Test gestures", self._test_airpods_motion)))
        else:
            checks.extend((("Scan cameras", lambda: self._request("cameras")), ("Calibrate", self._calibrate)))
        checks.extend((("Test private tone", lambda: self._test_tone("private")),
                       ("Test speaker tone", lambda: self._test_tone("public")), ("Test mic level", self._test_mic)))
        if self.offline:
            checks.append(("Test AirPods buttons", self._test_stems))
        for index, (title, action) in enumerate(checks):
            control = button(actions, title, action, width=168)
            control.grid(row=index // 2, column=index % 2, sticky="ew", padx=(0, 7), pady=(0, 7))
            self.audio_controls.append(control)
        if self.offline:
            self.motion_status = StringVar(value="Wear both AirPods, then click Calibrate AirPods.")
            label(diagnostics, textvariable=self.motion_status, size=13, color=MUTED,
                  wraplength=365).pack(fill="x", padx=16, pady=(0, 10))
        self.cancel_device = button(diagnostics, "Cancel test · Esc", self.stop_session, width=158)
        self.cancel_device.pack(anchor="w", padx=16, pady=(0, 12))
        consent = section(page, "Local processing" if self.offline else "Cloud permissions")
        consent.pack(fill="x", pady=(0, 10))
        self.consent = tuple(BooleanVar(value=False) for _ in range(3))
        if self.offline:
            label(consent, "Transcription, interpretation and the preview voice run on this PC. "
                  "Audio and text are not sent to any service, and no API key is used.",
                  size=13, color=MUTED, wraplength=600).pack(fill="x", padx=16, pady=(0, 12))
        else:
            for text, variable in zip(("Send recorded audio for transcription", "Send text for reconstruction",
                                       "Send the candidate sentence for voice synthesis"), self.consent):
                self.session_settings.append(self._switch(consent, text, variable))
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=680).pack(fill="x", padx=16, pady=8)

    def _build_access(self, page):
        self._heading(page, "Accessibility", "Adjust speech capture, gesture thresholds, and manual controls.")
        left, right = columns(page)
        speech = section(left, "Speech and voice")
        controls = section(right, "Confirmation")
        capture = section(right, "Microphone")
        speech.pack(fill="x")
        controls.pack(fill="x")
        capture.pack(fill="x", pady=(17, 0))
        for key, title, value, choices in (
            ("language", "Speech language · two-letter code", "auto", ["auto", "en", "bg", "es", "fr", "de", "it"]),
            ("voice", "Speech voice", DEFAULT_OFFLINE_VOICE_LABEL if self.offline else "marin",
             list(OFFLINE_VOICES) if self.offline else list(SYNTHESIS_VOICES)),
            ("speed", "Voice speed · 0.25–1.5", str(DEFAULT_OFFLINE_VOICE_SPEED) if self.offline else "1.0", None),
            ("sensitivity", "Gesture sensitivity · 0.65–1.5", "1.0", None),
            ("silence", "Speech-ending silence · seconds", "2.5", None),
            ("gain", "Microphone sensitivity · gain", "1.0", None),
            ("deadline", "Confirmation window · seconds", "30", None),
            ("detector", "Automatic speech detector", "Silero", ["Silero", "Energy"]),
            ("shortcut", "Manual keyboard confirmation", "Ctrl+Enter / Ctrl+R", ["Ctrl+Enter / Ctrl+R", "F8 / F9"]),
        ):
            if key not in self.access:
                self.access[key] = StringVar(value=value)
            variable = self.access[key]
            settings = {"sensitivity": controls, "deadline": controls, "shortcut": controls,
                        "gain": capture, "detector": capture}.get(key, speech)
            control = self._field(settings, title, variable, choices, editable=key == "language")
            if key != "shortcut":
                self.session_settings.append(control)
            if key == "voice" and self.offline:
                preview = button(settings, "Preview voice in AirPods", self._preview_voice, width=205)
                preview.pack(anchor="w", padx=16, pady=(4, 0))
                self.audio_controls.append(preview)
                self.voice_status = StringVar(value="Stop listening to change or preview a voice.")
                label(settings, textvariable=self.voice_status, size=12, color=MUTED,
                      wraplength=360).pack(fill="x", padx=16, pady=(3, 8))
        if self.offline:
            focus = section(right, "Focus on my voice")
            focus.pack(fill="x", pady=(17, 0))
            label(focus, "Learn your voice to reduce background speech during automatic listening. "
                  "Your voice match stays in memory until you clear it or close NV1.",
                  size=13, color=MUTED, wraplength=360).pack(fill="x", padx=16, pady=(4, 9))
            actions = ctk.CTkFrame(focus, fg_color="transparent")
            actions.pack(fill="x", padx=16)
            learn = button(actions, "Learn my voice", self._learn_my_voice, width=145)
            learn.pack(side="left", padx=(0, 7))
            clear = button(actions, "Clear voice match", lambda: self._request("voice_clear"), width=145)
            clear.pack(side="left")
            self.audio_controls.extend((learn, clear))
            self.voice_focus_status = StringVar(value="Voice focus is off.")
            label(focus, textvariable=self.voice_focus_status, size=12, color=MUTED, wraplength=360).pack(
                fill="x", padx=16, pady=(7, 12),
            )
        self.access["shortcut"].trace_add("write", self._shortcut_changed)
        if not self.offline:
            label(controls, "Set the camera to Off in Devices to use manual confirmation exclusively.",
                  size=13, color=MUTED, wraplength=360).pack(fill="x", padx=16, pady=12)
        label(page, textvariable=self.notice, size=13, color=MUTED, wraplength=680).pack(fill="x", padx=16, pady=8)

    def _build_memory(self, page):
        self._heading(page, "Memory", "Stop listening to review or edit how NV1 learns from your speech.")
        left, right = columns(page)
        permissions = section(left, "Profile permissions")
        permissions.pack(fill="x")
        self.profile_switches = tuple(BooleanVar(value=False) for _ in range(3))
        permissions_text = ("Use my profile", "Learn from confirmed speech after speaker playback",
                            "Share relevant examples during cloud reconstruction")
        for title, variable in zip(permissions_text[:2] if self.offline else permissions_text, self.profile_switches):
            self._switch(permissions, title, variable)
        self.memory_summary = label(permissions, "No saved speech patterns", size=13, color=MUTED)
        self.memory_summary.pack(fill="x", padx=16, pady=(0, 10))
        vocabulary = section(right, "Vocabulary")
        vocabulary.pack(fill="x")
        self.hints = {}
        for key, title in (("frequent_words", "Frequent words"), ("names", "Names"),
                           ("custom_vocabulary", "Custom vocabulary"), ("common_expressions", "Common expressions")):
            label(vocabulary, title, size=13, bold=True).pack(fill="x", padx=16, pady=(8, 0))
            entry = text_box(vocabulary, 42, size=13)
            entry.pack(fill="x", padx=16, pady=(0, 7))
            self.hints[key] = entry
        data = section(left, "Confirmed speech mappings")
        data.pack(fill="x", pady=(13, 0))
        label(data, "One mapping per line in the form transcript → sentence | language",
              size=12, color=MUTED, wraplength=365).pack(fill="x", padx=16)
        self.examples = text_box(data, 136, size=14)
        self.examples.pack(fill="x", padx=16, pady=(0, 11))
        actions = ctk.CTkFrame(left, fg_color="transparent")
        actions.pack(fill="x", padx=16)
        for title, action in (("Reload", lambda: self._request("profile_load")),
                              ("Save profile", self._save_profile), ("Delete profile", self._delete_profile)):
            control = button(actions, title, action, primary=title == "Save profile", width=120)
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
        cancellable = self.busy in ("calibrate", "cameras", "mic_test", "stem_test", "voice_preview", "motion_setup",
                                    "voice_enroll")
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
                voice=self._selected_voice(), voice_speed=float(self.access["speed"].get()),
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
            stem_mode = STEM_MODES.get(self.decide_with.get())
            if stem_mode is not None:
                try:
                    self.stem_controls = WindowsStemControls(self.winfo_id()).__enter__()
                except StemControlsError as exc:
                    self.notice.set(f"{exc} Use the on-screen controls.")
                else:
                    options = replace(options, stem=stem_mode)
        self._request("manual" if manual else "start", options)

    def _selected_voice(self):
        label = self.access["voice"].get()
        return OFFLINE_VOICES.get(label, DEFAULT_OFFLINE_VOICE) if self.offline else label

    def _load_offline_voice_preferences(self, data):
        if self.offline_voice_preferences_loaded:
            return
        saved_voice, saved_speed = data
        voice = resolve_offline_voice(saved_voice)
        self.access["voice"].set(next(label for label, preset in OFFLINE_VOICES.items() if preset == voice))
        if saved_speed is not None:
            self.access["speed"].set(str(saved_speed))
        self.offline_voice_preferences_loaded = True

    def _preview_voice(self):
        try:
            settings = self._selected_audio()
            speed = float(self.access["speed"].get())
        except ValueError as exc:
            self.voice_status.set(str(exc))
            return
        self.voice_status.set("Preparing private voice sample…")
        self._request("voice_preview", (settings, self._selected_voice(), speed))

    def _learn_my_voice(self):
        if self.busy or self.closing:
            return
        settings = self._selected_audio()
        if settings.microphone is None:
            self.voice_focus_status.set("Select the microphone you want to use in Devices.")
            return
        self.voice_focus_status.set("Preparing the microphone. Press Esc to cancel.")
        self._request("voice_enroll", settings)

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

    def _test_airpods_motion(self, *, recalibrate=False):
        if self.busy or self.closing:
            return
        try:
            settings = MotionSettings(sensitivity=float(self.access["sensitivity"].get()))
        except ValueError as exc:
            self.motion_status.set(str(exc))
            return
        if self.motion_guide is None:
            self.motion_guide = MotionGuide(self, self._close_motion_guide)
        self.motion_ready = False
        self.motion_guide.show(MotionStep(0, "Connecting to AirPods", "Put both AirPods in your ears."))
        self.motion_status.set("Checking the AirPods connection…")
        self._request("motion_setup", (settings, self._selection(self.private), recalibrate))

    def _close_motion_guide(self):
        if self.busy == "motion_setup":
            self.stop_session()
        elif self.motion_guide is not None:
            self.motion_guide.destroy()
            self.motion_guide = None

    def _start_after_motion_test(self):
        self._close_motion_guide()
        self._show("Communication")
        self._start(False)

    def _test_tone(self, route):
        try:
            self._request("tone", (self._selected_audio(), route))
        except ValueError as exc:
            self.notice.set(str(exc))

    def _close_stem_controls(self):
        if self.stem_controls is not None:
            self.stem_controls.close()
            self.stem_controls = None
        self.stem_token = None
        self.stem_counter.reset()

    def _test_stems(self):
        if self.busy or self.closing:
            return
        try:
            self.stem_controls = WindowsStemControls(self.winfo_id()).__enter__()
            self.stem_controls.arm()
        except StemControlsError as exc:
            self._close_stem_controls()
            self.stem_test_status.set(str(exc))
            return
        self.busy = "stem_test"
        self.stem_test_counted = self.decide_with.get() == AIRPODS_STEM_REVIEW
        self.stem_test_missing = {1, 2} if self.stem_test_counted else {1, 2, 3}
        self.stem_test_deadline = monotonic() + 25
        self._sync_buttons()
        if self.stem_test_counted:
            self.stem_test_status.set("Squeeze once and wait for the result. Then try two squeezes about one second apart.")
        else:
            self.stem_test_status.set("Press the AirPods stem once, twice, and three times in separate bursts.")

    def _finish_stem_test(self, message):
        self._close_stem_controls()
        self.busy = ""
        self._sync_buttons()
        self.stem_test_status.set(message)

    def _poll_stems(self):
        if self.stem_controls is None:
            return
        press = self.stem_controls.poll()
        testing = self.busy == "stem_test"
        counted = (self.stem_test_counted if testing else self.stem_token is not None
                   and self.decide_with.get() == AIRPODS_STEM_REVIEW)
        if counted:
            now = monotonic()
            count = self.stem_counter.poll(press, now)
            if count is not None and count not in (1, 2):
                status = self.stem_test_status if testing else self.notice
                status.set("Use one squeeze or two squeezes about one second apart.")
            press = StemPress(count - 1, now) if count in (1, 2) else None
        if testing:
            if press is not None:
                count = press.option + 1
                self.stem_test_missing.discard(count)
                if not self.stem_test_missing:
                    mode = AIRPODS_STEM_REVIEW if counted else AIRPODS_STEM
                    self.decide_with.set(mode)
                    self._finish_stem_test(f"Received all test patterns. {mode} is selected. "
                                           "Go to Communication and start listening.")
                    return
                remaining = ", ".join(str(value) for value in sorted(self.stem_test_missing))
                self.stem_test_status.set(f"Received pattern {count}. Still waiting for {remaining}.")
            if monotonic() >= self.stem_test_deadline:
                if counted and 1 not in self.stem_test_missing:
                    self._finish_stem_test("One squeeze works. You can reject with the AirPods and confirm on screen. "
                                           "Run the test again to check two squeezes about one second apart.")
                elif 1 not in self.stem_test_missing:
                    self.decide_with.set(AIRPODS_STEM_SCAN)
                    self._finish_stem_test("Single press works. AirPods single-press scan is selected. "
                                           "Go to Communication and start listening.")
                else:
                    self._finish_stem_test("NV1 did not receive a single press. "
                                           "Close other media apps, reconnect the AirPods, and try again.")
        elif press is not None and self.stem_token is not None:
            self._submit(self.stem_token, press)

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
        count = len(data.confirmed_examples)
        confirmations = sum(example.confirmations for example in data.confirmed_examples)
        self.memory_summary.configure(text=(
            f"Saved patterns: {count}  ·  Confirmations: {confirmations}" if count else "No saved speech patterns"
        ))
        for name, widget in self.hints.items():
            widget.delete("1.0", "end")
            widget.insert("1.0", "\n".join(_encode_mapping(value) for value in getattr(data, name)))
        self.examples.delete("1.0", "end")
        self.examples.insert("1.0", mapping_lines(data))
        if profile is not None:
            for name, value in (
                ("language", data.preferred_language), ("speed", data.voice_speed),
                ("sensitivity", data.accessibility.gesture_sensitivity), ("silence", data.accessibility.silence_seconds),
                ("gain", data.accessibility.mic_gain), ("deadline", data.accessibility.confirmation_seconds),
            ):
                if value is not None:
                    self.access[name].set(str(value))
            if not self.offline and data.voice is not None:
                self.access["voice"].set(data.voice)

    def _save_profile(self):
        try:
            enabled, learn, share = (variable.get() for variable in self.profile_switches)
            examples = parse_mappings(self.examples.get("1.0", "end-1c"))
            previous_counts = {
                (example.transcript, example.sentence, example.language): example.confirmations
                for example in (self.profile.confirmed_examples if self.profile else ())
            }
            for mapping in examples:
                key = (mapping["transcript"], mapping["sentence"], mapping["language"])
                mapping["confirmations"] = previous_counts.get(key, 1)
            previous = self.profile or Profile()
            voice = self._selected_voice()
            values = {
                "enabled": enabled, "learn_confirmed": enabled and learn, "share_context": enabled and share,
                "preferred_language": self.access["language"].get().strip().lower() or None,
                "voice": previous.voice if self.offline else voice,
                "offline_voice": voice if self.offline else previous.offline_voice,
                "voice_speed": float(self.access["speed"].get()),
                "accessibility": {
                    "confirmation_seconds": float(self.access["deadline"].get()),
                    "gesture_sensitivity": float(self.access["sensitivity"].get()),
                    "silence_seconds": float(self.access["silence"].get()), "mic_gain": float(self.access["gain"].get()),
                },
                "confirmed_examples": examples,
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
        if self.view.state in CAPTURING and view.state not in CAPTURING:
            self.peak_label.configure(text="— dBFS")
        self.meter.show_state(view.state)
        if view.confirmation != self.view.confirmation:
            self.sent = None
        self.view = view
        self.state_label.configure(text=STATE_LABEL[view.state])
        self.state_indicator.configure(fg_color=STATE_ACCENT.get(view.state, MUTED))
        render_text(self.transcript, view.transcript or "Waiting for speech…")
        current = view.active_option
        for index, (title, heading, option) in enumerate(self.option_rows):
            active = index == current
            self.option_layers[index].show_active(active)
            heading.configure(text=f"{title} · Current preview" if active else title,
                              text_color=ACCENT_INK if active else MUTED)
            option.configure(fg_color=ACTIVE_FIELD if active else CARD)
            render_text(option, view.ranked_options[index] if index < len(view.ranked_options) else "—")
            action = "Replay" if active else "Preview"
            self.option_buttons[index].configure(text=f"{action} · {index + 1}")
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
        self.public_label.configure(
            text=f"{'Simulated speakers' if self.demo else 'Speakers'} · {self.public_value}",
            text_color={"Playing": ORANGE, "Delivered": ACCENT_INK, "Locked": TEXT}.get(self.public_value, MUTED),
        )
        latency = "—" if view.processing_seconds is None else f"{view.processing_seconds:.2f} s"
        if view.speech_to_preview_seconds is None:
            self.latency_label.configure(text=f"Processing · {latency}")
        else:
            self.latency_label.configure(text=f"Speech end to preview ready · {view.speech_to_preview_seconds:.2f} s")
        stages = dict(view.stage_seconds)
        asr_label = "ASR wait" if view.speech_to_preview_seconds is not None else "ASR"
        detail = "  ·  ".join(
            f"{title} {stages[key]:.2f} s"
            for key, title in (("transcription", asr_label), ("reconstruction", "Intent"), ("synthesis", "Voice"))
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
        sequential = self.decide_with.get() == AIRPODS_STEM_REVIEW
        gate = (token, enabled, self.view.available_options)
        if self.gate_controls != gate:
            if self.gate_controls is None or self.gate_controls[:2] != gate[:2]:
                self.gate_duration = seconds if enabled else 0.0
            self.gate_controls = gate
            set_enabled(self.confirm, enabled, primary=True)
            set_enabled(self.reject, enabled)
            self.confirm.configure(command=lambda captured=token: self._submit(captured, Decision.CONFIRM))
            self.reject.configure(command=lambda captured=token: self._submit(captured, Decision.REJECT))
            for index, control in enumerate(self.option_buttons):
                set_enabled(control, enabled and not sequential and index in self.view.available_options)
                control.configure(command=lambda captured=token, choice=index: self._submit(captured, choice))
        arm_token = token if enabled else None
        if (self.stem_controls is not None and self.busy != "stem_test"
                and self.stem_token != arm_token):
            self.stem_controls.disarm()
            self.stem_counter.reset()
            self.stem_token = None
            if arm_token is not None:
                try:
                    self.stem_controls.arm()
                except StemControlsError as exc:
                    self._close_stem_controls()
                    self.mode.set(BUTTONS_LABEL)
                    self.notice.set(f"{exc} Use the on-screen controls.")
                else:
                    self.stem_token = arm_token
        scan_pending = (self.stem_token is not None and self.decide_with.get() == AIRPODS_STEM_SCAN
                        and self.view.stem_confirmation_option is None)
        showing_time = enabled and self.gate_duration > 0 and not scan_pending
        track = CONTROL if showing_time else CARD
        fill = (ORANGE if seconds <= 5 else ACCENT_INK) if showing_time else CARD
        if self.gate_timer.cget("fg_color") != track or self.gate_timer.cget("progress_color") != fill:
            self.gate_timer.configure(fg_color=track, progress_color=fill)
        if showing_time:
            self.gate_timer.set(seconds / self.gate_duration)
        elif self.gate_timer.get():
            self.gate_timer.set(0)
        if enabled:
            stem_option = self.view.stem_confirmation_option
            if self.stem_token is not None and sequential:
                if self.stem_counter.count:
                    gate = f"Presses received: {self.stem_counter.count} · {seconds:.0f} s"
                else:
                    gate = f"1 squeeze to reject · 2 spaced squeezes to speak · {seconds:.0f} s"
            elif self.stem_token is not None and self.decide_with.get() == AIRPODS_STEM_SCAN:
                gate = ("Press once to choose · options advance automatically" if stem_option is None
                        else f"Press once again to speak · {seconds:.0f} s")
            elif self.stem_token is not None and stem_option is not None:
                gate = f"Repeat press pattern {stem_option + 1} to speak · {seconds:.0f} s"
            elif token == self.gesture_feedback[0]:
                gate = f"{self.gesture_feedback[1]} · {seconds:.0f} s"
            else:
                gate = f"Your decision · {seconds:.0f} s"
        elif token is not None and token == self.sent:
            gate = "Decision sent"
        elif self.view.state is State.IDLE:
            gate = "Start listening to get a private preview"
        else:
            gate = "Waiting for a private preview"
        if gate != self.gate_label.cget("text"):
            self.gate_label.configure(text=gate)

    def _submit(self, token, decision: Decision | int | StemPress):
        if (token is None or token == self.sent or token != self.view.confirmation
                or monotonic() >= token.expires_at or self.busy not in ("start", "manual")):
            return
        mode = self.decide_with.get()
        if type(decision) is int and (mode == AIRPODS_STEM_REVIEW or decision not in self.view.available_options):
            return
        if isinstance(decision, StemPress):
            if token != self.stem_token:
                return
            if mode == AIRPODS_STEM_SCAN and decision.option != 0:
                return
            if mode == AIRPODS_STEM_REVIEW and decision.option not in (0, 1):
                return
            if mode == AIRPODS_STEM and decision.option not in self.view.available_options:
                self.notice.set(f"Option {decision.option + 1} is unavailable for this turn.")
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
        digit = key.removeprefix("kp_")
        if self.visible_page == "Communication" and digit in ("1", "2", "3") and not event.state & 0x0C:
            if key not in self.held_keys:
                self.held_keys.add(key)
                self._submit(self.view.confirmation, int(digit) - 1)
            return "break"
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
            elif name == "offline_voice_preferences":
                self._load_offline_voice_preferences(value)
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
            elif name == "gesture_feedback":
                self.gesture_feedback = value
            elif name == "airpods_motion_ready":
                if not self.stop_event.is_set():
                    self.motion_ready = True
                    self.decide_with.set(AIRPODS_MOTION)
            elif name == "motion_status":
                self.motion_status.set(value)
            elif name == "voice_focus":
                self.voice_focus_status.set("Voice focus is on for Start listening." if value else "Voice focus is off.")
            elif name == "motion_step":
                if self.motion_guide is not None and not self.stop_event.is_set():
                    self.motion_guide.show(value)
            elif name in ("notice", "error"):
                status = {"voice_preview": getattr(self, "voice_status", self.notice),
                          "voice_enroll": getattr(self, "voice_focus_status", self.notice),
                          "motion_setup": getattr(self, "motion_status", self.notice)}.get(self.busy, self.notice)
                status.set(value)
            elif name == "finished":
                self.busy = ""
                if value == "motion_setup" and self.motion_guide is not None:
                    if self.stop_event.is_set():
                        self.motion_status.set("Motion test cancelled.")
                        self.motion_guide.finish("Calibration cancelled", "You can try again when you’re ready.",
                                                 "Try again", self._test_airpods_motion)
                    elif self.motion_ready:
                        self.motion_status.set("After the preview, wait for Ready. Nod to speak or shake to skip.")
                        self.motion_guide.progress.set(1)
                        self.motion_guide.finish("AirPods gestures ready",
                                                 "After each preview, wait for Ready. Nod to speak or shake to skip.",
                                                 "Start listening", self._start_after_motion_test)
                    else:
                        self.motion_guide.finish("Let’s try again", self.motion_status.get(),
                                                 "Try again", self._test_airpods_motion)
                self._sync_buttons()
                if value == "voice_preview" and self.stop_event.is_set():
                    self.voice_status.set("Voice sample cancelled.")
                if value == "voice_enroll" and self.stop_event.is_set():
                    self.voice_focus_status.set("Voice enrollment cancelled.")
                if value in ("start", "manual"):
                    self._close_stem_controls()
                    if self.stop_event.is_set():
                        self.public_value = "Locked"
                        self._apply_view(WorkflowView())
                        self.notice.set("Session stopped. Microphone off.")
                if value in ("devices", "cameras") and self.visible_page == "Memory" and not self.profile_loaded:
                    self._request("profile_load")
                if value == "devices":
                    self._maybe_auto_start()
        self._update_gate()
        self._poll_stems()
        if not self.process.is_alive():
            self._close_stem_controls()
            self.busy = "offline"
            if self.motion_guide is not None:
                self.motion_guide.finish("Motion test stopped", "Restart NV1 to reconnect the AirPods.")
            self._sync_buttons()
            self.notice.set("The audio process exited. Restart the dashboard to reconnect.")
            self._apply_view(WorkflowView())
            return
        self.poll_handle = self.after(35, self._poll)

    def _meter(self, value):
        if self.view.state in CAPTURING:
            self.meter.sample(value)
        else:
            value = 0.0
        self.peak_label.configure(text=f"{20 * log10(value):.0f} dBFS" if value > 0 else "— dBFS")

    def stop_session(self, *_):
        if self.busy == "stem_test":
            self._finish_stem_test("AirPods button test cancelled.")
            return
        if not self.demo and self.busy in ("calibrate", "cameras", "mic_test", "voice_preview", "motion_setup",
                                          "voice_enroll"):
            self.stop_event.set()
            if self.busy == "voice_preview":
                self.voice_status.set("Cancelling the voice sample…")
            elif self.busy == "voice_enroll":
                self.voice_focus_status.set("Cancelling voice enrollment…")
            elif self.busy == "motion_setup":
                self.motion_status.set("Cancelling the motion test…")
                if self.motion_guide is not None:
                    self.motion_guide.wait("Cancelling…")
            else:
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
        self._meter(0.08)
        self.demo_callbacks.append(self.after(450, self._demo_transcribe))

    def _demo_transcribe(self):
        self._meter(0)
        self._apply_view(WorkflowView(state=State.TRANSCRIBING))
        self.demo_callbacks.append(self.after(400, self._demo_reconstruct))

    def _demo_reconstruct(self):
        candidates = (DEMO_MILK, DEMO_COFFEE, DEMO_ALTERNATE)
        if self.demo_memory:
            candidates = (self.demo_memory, *(item for item in candidates if item != self.demo_memory))
        self._apply_view(WorkflowView(state=State.RECONSTRUCTING, transcript=DEMO_TRANSCRIPT,
                                     ranked_options=candidates, available_options=(0, 1, 2)))
        self.demo_callbacks.append(self.after(450, lambda: self._demo_preview(0, (0, 1, 2))))

    def _demo_preview(self, index, available):
        options = self.view.ranked_options
        self._apply_view(replace(
            self.view, state=State.PRIVATE_PLAYBACK, confirmation=None, candidate=options[index],
            alternatives=tuple(options[other] for other in available if other != index),
            available_options=available, active_option=index,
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
        if type(decision) is int:
            self._demo_preview(decision, self.view.available_options)
        elif decision is Decision.CONFIRM:
            self._apply_view(replace(self.view, state=State.PUBLIC_PLAYBACK, confirmation=None))
            self.demo_callbacks.append(self.after(900, lambda: self._finish_demo(
                "Simulated speaker delivery complete.", delivered=True,
            )))
        else:
            available = tuple(index for index in self.view.available_options if index != self.view.active_option)
            if available:
                self._demo_preview(available[0], available)
            else:
                self._finish_demo("Simulated clarification requested.")

    def _finish_demo(self, message, *, delivered=False):
        self.busy = ""
        self.public_value = "Delivered" if delivered else "Locked"
        self._cancel_demo_callbacks()
        self._meter(0)
        if delivered:
            self.demo_memory = self.view.candidate
            self.memory_summary.configure(text="1 simulated speech pattern")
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
        self._close_stem_controls()
        if self.motion_guide is not None:
            self.motion_guide.destroy()
            self.motion_guide = None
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
    parser.add_argument("--airpods-stem", action="store_true",
                        help="Open the AirPods button test in offline mode and wait to start listening.")
    args = parser.parse_args(argv)
    if args.airpods_stem and not args.offline:
        parser.error("--airpods-stem requires --offline")
    try:
        Dashboard(demo=args.demo, offline=args.offline, airpods_stem=args.airpods_stem).mainloop()
    except TclError as exc:
        parser.exit(1, f"Dashboard could not open Tk. Use Windows Python with Tcl/Tk available. {exc}\n")
    return 0
