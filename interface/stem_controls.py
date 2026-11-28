"""Receive media commands addressed to NV1's Windows media session."""

from dataclasses import dataclass
from threading import Lock
from time import monotonic


MEDIA_SESSION_TITLE = "NV1 AirPods stem controls"
PRESS_PATTERNS = {"PLAY": 0, "PAUSE": 0, "NEXT": 1, "PREVIOUS": 2}
MAX_PRESS_AGE = 0.35
PRESS_GROUP_GAP = 1.35
MIN_PRESS_SEPARATION = 0.45


class StemControlsError(RuntimeError):
    """Windows media input could not be enabled."""


@dataclass(frozen=True, slots=True)
class StemPress:
    option: int
    observed_at: float


@dataclass(slots=True)
class StemPressCounter:
    """Group separate Play/Pause commands within one selection window."""

    count: int = 0
    last_at: float = 0.0
    ambiguous: bool = False

    def reset(self) -> None:
        self.count = 0
        self.last_at = 0.0
        self.ambiguous = False

    def poll(self, press: StemPress | None, now: float) -> int | None:
        deadline = self.last_at + PRESS_GROUP_GAP
        if press is not None and press.option == 0 and (not self.count or press.observed_at < deadline):
            if self.count and press.observed_at - self.last_at < MIN_PRESS_SEPARATION:
                self.ambiguous = True
            self.count += 1
            self.last_at = press.observed_at
            return None
        if self.count and now >= deadline:
            count = 0 if self.ambiguous else self.count
            self.reset()
            return count
        return None


class WindowsStemControls:
    """Publish a control-only media session while NV1 is ready for a press."""

    def __init__(self, window_handle: int) -> None:
        self._window_handle = window_handle
        self._lock = Lock()
        self._armed_since: float | None = None
        self._pending: StemPress | None = None
        self._controls = None
        self._handler = None

    def __enter__(self):
        try:
            from ctypes import WinDLL, c_uint, c_void_p
            from winrt.windows.media import MediaPlaybackStatus, MediaPlaybackType
            from winrt.windows.media.interop import get_for_window
        except ImportError as exc:
            raise StemControlsError("Run the offline setup again to install Windows media controls.") from exc

        try:
            self._status = MediaPlaybackStatus
            get_ancestor = WinDLL("user32").GetAncestor
            get_ancestor.argtypes = (c_void_p, c_uint)
            get_ancestor.restype = c_void_p
            root = get_ancestor(self._window_handle, 2)  # GA_ROOT
            if not root:
                raise OSError("NV1's window is unavailable.")
            self._controls = get_for_window(root)
            self._controls.is_play_enabled = True
            self._controls.is_pause_enabled = True
            self._controls.is_next_enabled = True
            self._controls.is_previous_enabled = True
            self.disarm()
            display = self._controls.display_updater
            display.type = MediaPlaybackType.MUSIC
            display.music_properties.title = MEDIA_SESSION_TITLE
            display.update()
            self._handler = self._controls.add_button_pressed(self._receive)
        except OSError as exc:
            self.close()
            raise StemControlsError("Windows could not start the NV1 media controls.") from exc
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    def arm(self) -> None:
        try:
            self._controls.is_enabled = True
            self._controls.playback_status = self._status.PAUSED
        except OSError as exc:
            self.disarm()
            raise StemControlsError("Windows could not enable the NV1 media controls.") from exc
        with self._lock:
            self._pending = None
            self._armed_since = monotonic()

    def disarm(self) -> None:
        with self._lock:
            self._armed_since = None
            self._pending = None
        if self._controls is not None:
            try:
                self._controls.is_enabled = False
                self._controls.playback_status = self._status.CLOSED
            except OSError:
                pass  # Events remain disarmed even if Windows has removed the session.

    def _receive(self, _sender, args) -> None:
        now = monotonic()
        option = PRESS_PATTERNS.get(args.button.name)
        if option is not None:
            with self._lock:
                if self._armed_since is not None and now >= self._armed_since and self._pending is None:
                    self._pending = StemPress(option, now)

    def poll(self) -> StemPress | None:
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is not None and 0 <= monotonic() - pending.observed_at <= MAX_PRESS_AGE:
            return pending
        return None

    def close(self) -> None:
        self.disarm()
        try:
            if self._handler is not None:
                self._controls.remove_button_pressed(self._handler)
        except OSError:
            pass
        finally:
            self._handler = self._controls = None
