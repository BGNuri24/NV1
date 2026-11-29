"""Windows WPods transport and live AirPods pose forwarding."""

from collections import deque
from contextlib import contextmanager
import ctypes
from ctypes import wintypes
from itertools import cycle
import re
import struct
import subprocess
import sys
from time import monotonic, sleep

from vision.airpods_motion import MotionSample
from vision.airpods_pose import motion_samples, stable_orientation
from vision.gestures import MAX_GAP


_PIPE_NAME = r"\\.\pipe\WPods.Aap"
_HANDSHAKE = bytes.fromhex("00 00 04 00 01 00 02 00 00 00 00 00 00 00 00 00")
# RTBuddy service 16, 50 Hz. These requests were verified on this Pro 3 pair.
_MOTION_START = bytes.fromhex("04 00 04 00 17 00 00 00 10 00 10 00 08 93 01 42 0b 08 10 10 02 1a 05 01 20 4e 00 00")
_MOTION_STOP = bytes.fromhex("04 00 04 00 17 00 00 00 10 00 10 00 08 95 01 42 0b 08 10 10 02 1a 05 01 00 00 00 00")
_RETRY_SECONDS = 2.0
_RECOVERY_LIMIT = 10.0
_OPEN_ERRORS = {
    170: "Exit the WPods tray app to free the accessory channel. Leave the WPods service running.",
    1167: "Connect the AirPods in Windows Bluetooth settings, wear both, and retry.",
    1225: "The AirPods refused the accessory channel. Reconnect them in Windows and retry.",
}


def paired_airpods_address(private_output: str | None) -> int:
    if sys.platform != "win32":
        raise RuntimeError("The WPods motion bridge runs on Windows.")
    command = r'''
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
Get-PnpDevice -Class Bluetooth -PresentOnly | ForEach-Object {
    if ($_.FriendlyName -like '*AirPods Pro*' -and $_.InstanceId -match '^BTHENUM\\DEV_([0-9A-Fa-f]{12})\\') {
        $Matches[1] + '|' + $_.FriendlyName
    }
}
'''
    try:
        result = subprocess.run(("powershell.exe", "-NoProfile", "-NonInteractive", "-Command", command),
                                capture_output=True, encoding="utf-8", errors="replace", timeout=8, check=True,
                                creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("Windows could not list the paired AirPods. Refresh audio and try again.") from exc
    devices = {}
    for line in result.stdout.splitlines():
        address, _, name = line.partition("|")
        if re.fullmatch(r"[0-9a-fA-F]{12}", address) and name:
            devices[address] = name.strip()
    if not private_output and len(devices) == 1:
        return int(next(iter(devices)), 16)
    selected = (private_output or "").strip().replace("’", "'").casefold()
    prefix, wrapped, endpoint = selected.partition(" (")
    if wrapped and prefix in ("headphones", "headset", "speakers") and endpoint.endswith(")"):
        selected = endpoint[:-1]
    selected = selected.removesuffix(" hands-free ag audio").removesuffix(" stereo")
    matches = [address for address, name in devices.items() if name.replace("’", "'").casefold() == selected]
    if len(matches) == 1:
        return int(matches[0], 16)
    raise RuntimeError("Connect your AirPods Pro and select their private output in Devices.")


class _WPodsPipe:
    def __init__(self):
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        handle = wintypes.HANDLE
        dword = wintypes.DWORD
        dword_ptr = ctypes.POINTER(dword)
        pointer = ctypes.c_void_p
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, dword, dword, pointer, dword, dword, handle]
        kernel.CreateFileW.restype = handle
        kernel.GetNamedPipeServerProcessId.argtypes = [handle, dword_ptr]
        kernel.SetNamedPipeHandleState.argtypes = [handle, dword_ptr, pointer, pointer]
        kernel.PeekNamedPipe.argtypes = [handle, pointer, dword, dword_ptr, dword_ptr, dword_ptr]
        kernel.ReadFile.argtypes = kernel.WriteFile.argtypes = [handle, pointer, dword, dword_ptr, pointer]
        kernel.CloseHandle.argtypes = [handle]
        self.kernel = kernel
        self.handle = None
        self.buffer = ctypes.create_string_buffer(65536)

    def __enter__(self):
        # Request only the rights the WPods pipe grants interactive users.
        handle = self.kernel.CreateFileW(_PIPE_NAME, 0x00100183, 0, None, 3, 0x00110000, None)
        if handle == ctypes.c_void_p(-1).value:
            raise RuntimeError("Cannot open the WPods accessory pipe. Check that WPods Service is installed and running.")
        self.handle = handle
        try:
            server_pid = wintypes.DWORD()
            if (not self.kernel.GetNamedPipeServerProcessId(handle, ctypes.byref(server_pid))
                    or not self._is_wpods_service(server_pid.value)):
                raise RuntimeError("The accessory pipe does not belong to the registered WPods service.")
            mode = wintypes.DWORD(2)  # PIPE_READMODE_MESSAGE
            if not self.kernel.SetNamedPipeHandleState(handle, ctypes.byref(mode), None, None):
                raise ctypes.WinError(ctypes.get_last_error())
        except BaseException:
            self.kernel.CloseHandle(handle)
            self.handle = None
            raise
        return self

    def __exit__(self, *_args):
        self.kernel.CloseHandle(self.handle)
        self.handle = None

    @staticmethod
    def _is_wpods_service(server_pid: int) -> bool:
        advapi = ctypes.WinDLL("advapi32", use_last_error=True)
        handle = wintypes.HANDLE
        dword = wintypes.DWORD
        advapi.OpenSCManagerW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, dword]
        advapi.OpenSCManagerW.restype = handle
        advapi.OpenServiceW.argtypes = [handle, wintypes.LPCWSTR, dword]
        advapi.OpenServiceW.restype = handle
        advapi.CloseServiceHandle.argtypes = [handle]
        advapi.QueryServiceStatusEx.argtypes = [handle, dword, ctypes.c_void_p, dword, ctypes.POINTER(dword)]
        manager = advapi.OpenSCManagerW(None, None, 1)
        if not manager:
            return False
        try:
            service = advapi.OpenServiceW(manager, "WPodsService", 4)
            if not service:
                return False
            try:
                status = (dword * 9)()
                needed = dword()
                return bool(advapi.QueryServiceStatusEx(service, 0, status, ctypes.sizeof(status), ctypes.byref(needed))
                            and status[7] == server_pid)
            finally:
                advapi.CloseServiceHandle(service)
        finally:
            advapi.CloseServiceHandle(manager)

    def send(self, message: bytes) -> None:
        written = wintypes.DWORD()
        if not self.kernel.WriteFile(self.handle, message, len(message), ctypes.byref(written), None):
            raise ctypes.WinError(ctypes.get_last_error())
        if written.value != len(message):
            raise RuntimeError("WPods received an incomplete message.")

    def receive(self, deadline: float) -> bytes | None:
        available = wintypes.DWORD()
        received = wintypes.DWORD()
        while monotonic() < deadline:
            if not self.kernel.PeekNamedPipe(self.handle, None, 0, None, ctypes.byref(available), None):
                raise ctypes.WinError(ctypes.get_last_error())
            if available.value:
                if not self.kernel.ReadFile(self.handle, self.buffer, len(self.buffer), ctypes.byref(received), None):
                    raise ctypes.WinError(ctypes.get_last_error())
                return self.buffer.raw[:received.value]
            sleep(0.01)
        return None


@contextmanager
def motion_pipe(address: int, *, cancelled=None):
    with _WPodsPipe() as pipe:
        pipe.send(struct.pack("<2sQ", b"AP", address))
        deadline = monotonic() + 15.0
        if cancelled is None:
            reply = pipe.receive(deadline)
        else:
            reply = None
            while reply is None and monotonic() < deadline:
                if cancelled():
                    raise InterruptedError("Motion test cancelled.")
                reply = pipe.receive(min(monotonic() + 0.1, deadline))
        if reply is None or len(reply) != 5 or reply[0] != 2:
            raise RuntimeError("WPods did not report a valid accessory channel result.")
        error = int.from_bytes(reply[1:], "little", signed=True)
        if error:
            raise RuntimeError(_OPEN_ERRORS.get(error, f"WPods could not open the accessory channel (error {error})."))
        pipe.send(_HANDSHAKE)
        for _ in read_frames(pipe, monotonic() + 1.0):
            pass
        pipe.send(_MOTION_START)
        try:
            yield pipe
        finally:
            try:
                pipe.send(_MOTION_STOP)
            except (OSError, RuntimeError):
                pass  # A disconnected pipe has already closed its accessory channel.


def read_frames(pipe, deadline):
    while (message := pipe.receive(deadline)) is not None:
        if message[:1] == b"\x01":
            raise RuntimeError("The AirPods accessory channel closed during the motion check.")
        if message[:1] == b"\x00":
            yield message[1:]


def read_pose(pipe, cancelled=lambda: False):
    error = "Still waiting for motion. Reseat both AirPods and try again."
    deadline = monotonic() + 8.0
    last_motion = monotonic()
    recent = deque(maxlen=28)
    while monotonic() < deadline:
        if cancelled():
            raise InterruptedError("Motion test cancelled.")
        for frame in read_frames(pipe, min(deadline, monotonic() + 0.12)):
            for sample in motion_samples(frame):
                if sample.quaternion is None or (recent and sample.timestamp_ns <= recent[-1].timestamp_ns):
                    continue
                if recent and sample.timestamp_ns - recent[-1].timestamp_ns > MAX_GAP * 1e9:
                    recent.clear()
                recent.append(sample)
                last_motion = monotonic()
            if len(recent) >= 20 and recent[-1].timestamp_ns - recent[0].timestamp_ns >= 350_000_000:
                try:
                    return stable_orientation([sample.quaternion for sample in recent]), None
                except ValueError:
                    error = "Let your head rest briefly in a comfortable position, then choose Try again."
        if monotonic() - last_motion >= 3:
            return None, "No AirPods motion. Reseat both AirPods, then choose Try again."
    return None, error


def stream_motion(pipe, axes, cancelled, publish, *, notify=print):
    last_sample = monotonic()
    retry_at = last_sample + 1.0
    request_ids = cycle(range(0x96, 0x100))
    paused = False
    while not cancelled():
        for frame in read_frames(pipe, monotonic() + 0.1):
            records = motion_samples(frame)
            if not records:
                continue
            received_at = monotonic()
            latest_ns = records[-1].timestamp_ns
            poses = tuple(
                MotionSample(received_at - age, axes.pose(record.quaternion))
                for record in records
                if record.quaternion is not None and (age := (latest_ns - record.timestamp_ns) / 1e9) < MAX_GAP
            )
            if not poses:
                continue
            last_sample = received_at
            retry_at = last_sample + 1.0
            if paused:
                notify("Motion resumed. Let your head rest before trying the gesture again.")
                paused = False
            publish(poses)
        now = monotonic()
        if now - last_sample >= _RECOVERY_LIMIT:
            raise RuntimeError("Motion did not resume. Reseat the AirPods and run calibration again.")
        if now >= retry_at:
            if not paused:
                notify("Motion paused. Keep both AirPods in while NV1 requests a fresh stream.")
                paused = True
            # Keep the same service and sample interval, with a fresh RTBuddy request ID.
            pipe.send(_MOTION_START[:13] + bytes((next(request_ids),)) + _MOTION_START[14:])
            retry_at = now + _RETRY_SECONDS


def stream_poses(pipe, sender, axes, cancelled, *, notify=print):
    def send(samples):
        pose = samples[-1].pose
        message = struct.pack("<6d", 0, 0, 0, pose.yaw, pose.pitch, pose.roll)
        sender.sendto(message, ("127.0.0.1", 4242))

    stream_motion(pipe, axes, cancelled, send, notify=notify)


