"""Resolve explicitly named endpoints and probe their stream formats."""

from dataclasses import dataclass
from typing import Literal

import sounddevice as sd

from audio.errors import AudioDeviceError, AudioFormatError

Direction = Literal["input", "output"]
WASAPI = "Windows WASAPI"


@dataclass(frozen=True, slots=True)
class Device:
    index: int
    name: str
    host_api: str
    input_channels: int
    output_channels: int
    default_sample_rate: int

    def channels(self, direction: Direction) -> int:
        return self.input_channels if direction == "input" else self.output_channels

    @property
    def selectable(self) -> bool:
        # Windows legacy APIs can expose aliases that follow the system default.
        return self.host_api == WASAPI

    @property
    def label(self) -> str:
        return f"{self.name} ({self.host_api}, device #{self.index})"


@dataclass(frozen=True, slots=True)
class StreamFormat:
    sample_rate: int
    channels: int


def list_devices() -> list[Device]:
    try:
        host_apis = sd.query_hostapis()
        return [
            Device(
                index=index,
                name=str(info["name"]),
                host_api=host_apis[info["hostapi"]]["name"],
                input_channels=int(info["max_input_channels"]),
                output_channels=int(info["max_output_channels"]),
                default_sample_rate=round(info["default_samplerate"]),
            )
            for index, info in enumerate(sd.query_devices())
        ]
    except sd.PortAudioError as exc:
        raise AudioDeviceError(f"Could not enumerate audio devices. PortAudio reported {exc}") from exc


def resolve_device(name: str | None, direction: Direction, role: str) -> Device:
    if not name or not name.strip():
        raise AudioDeviceError(f"Select an explicit {role} using its exact name from the list command.")

    matches = [
        device
        for device in list_devices()
        if device.name.casefold() == name.strip().casefold()
        and device.channels(direction)
        and device.selectable
    ]
    if not matches:
        raise AudioDeviceError(
            f"No selectable {role} named {name!r}. Use a Windows WASAPI row. "
            "Connect or enable the endpoint, then rerun the list command."
        )
    if len(matches) != 1:
        labels = ", ".join(device.label for device in matches)
        raise AudioDeviceError(
            f"The {role} name {name!r} is ambiguous ({labels}). "
            "Give the intended endpoint a unique name in system sound settings and rerun list."
        )
    return matches[0]


def negotiate_format(device: Device, direction: Direction, preferred_rate: int) -> StreamFormat:
    checker = sd.check_input_settings if direction == "input" else sd.check_output_settings
    rates = dict.fromkeys((preferred_rate, device.default_sample_rate, 48000, 44100, 32000, 16000, 8000))
    channel_order = (1, 2) if direction == "input" else (2, 1)
    last_error = None
    for rate in rates:
        if not 8_000 <= rate <= 192_000:
            continue
        for channels in channel_order:
            if channels > device.channels(direction):
                continue
            try:
                checker(device=device.index, channels=channels, dtype="float32", samplerate=rate)
            except sd.PortAudioError as exc:
                last_error = exc
            else:
                return StreamFormat(rate, channels)
    raise AudioFormatError(
        f"No usable {direction} format for {device.label}. "
        f"Tried {', '.join(str(rate) for rate in rates if 8_000 <= rate <= 192_000)} Hz. "
        "Check the connection, Windows sound format and microphone permissions. "
        f"Last PortAudio error: {last_error}"
    ) from last_error
