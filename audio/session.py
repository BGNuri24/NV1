"""Sequential audio operations on independently selected endpoints."""

from collections.abc import Callable
from contextlib import closing
from dataclasses import dataclass
from math import isfinite
from queue import Empty, Full, Queue
from threading import Event, Lock
from time import monotonic, sleep

import numpy as np
import sounddevice as sd
from numpy.typing import NDArray

from audio.devices import Device, StreamFormat, negotiate_format, resolve_device
from audio.errors import AudioCancelled, AudioDeviceError, AudioStreamError
from audio.speaker import SpeakerFilter
from audio.vad import FRAME_SECONDS, PauseCallback, Utterance, VoiceDetector
from audio.wav import AudioClip
from config import MAX_RECORD_SECONDS, AudioSettings, ListeningSettings

_PRIVATE_PREVIEW_LEAD_IN_SECONDS = 0.35
_OUTPUT_TAIL_SECONDS = 0.25

# Serialize sessions so both microphone capture and playback own the audio stack in turn.
_stream_lock = Lock()


def validate_record_seconds(seconds: float) -> float:
    if not isfinite(seconds) or not 0.1 <= seconds <= MAX_RECORD_SECONDS:
        raise ValueError(f"Recording duration must be between 0.1 and {MAX_RECORD_SECONDS} seconds.")
    return seconds


def _exchange_frames(
    device: Device, stream_format: StreamFormat, samples: NDArray[np.float32], *,
    recording: bool, stop: Event | None = None,
) -> None:
    finished = Event()
    position = 0
    status_error = ""
    operation = "recording" if recording else "playback"
    stream_type = sd.InputStream if recording else sd.OutputStream

    def callback(data, frames, _time, status):
        nonlocal position, status_error
        # PortAudio can present a partial final buffer or prime the output with a full one.
        if not recording:
            data.fill(0)
        if stop is not None and stop.is_set():
            raise sd.CallbackAbort
        if (recording and status.input_overflow) or (not recording and status.output_underflow):
            status_error = str(status)
            raise sd.CallbackAbort
        count = min(frames, len(samples) - position)
        block = samples[position : position + count]
        if recording:
            block[:] = data[:count]
        else:
            data[:count] = block
        position += count
        if position == len(samples):
            raise sd.CallbackStop

    try:
        stream = stream_type(
            device=device.index,
            samplerate=stream_format.sample_rate,
            channels=stream_format.channels,
            dtype="float32",
            latency="high",
            callback=callback,
            finished_callback=finished.set,
        )
        with closing(stream):
            if stop is not None and stop.is_set():
                raise AudioCancelled("Playback cancelled.")
            stream.start()
            # A completed output callback can leave buffered frames for PortAudio to drain.
            timeout = len(samples) / stream_format.sample_rate + max(3.0, 2 * stream.latency)
            if not _wait_for_completion(stream, finished, timeout, stop):
                stream.abort()
                status_error = "timed out waiting for the device"
    except sd.PortAudioError as exc:
        raise AudioStreamError(
            f"{operation.capitalize()} failed on {device.label}. PortAudio reported {exc}. "
            "Check the connection, close any apps using the headset and rerun the list command."
        ) from exc

    if status_error or position != len(samples):
        detail = status_error or "the stream stopped before all frames were transferred"
        raise AudioStreamError(
            f"{operation.capitalize()} incomplete on {device.label} ({detail}). "
            "Check whether the device disconnected, reconnect it and rerun the list command."
        )


def _wait_for_completion(stream, finished: Event, timeout: float, stop: Event | None) -> bool:
    if stop is None:
        return finished.wait(timeout)
    deadline = monotonic() + timeout
    while not stop.is_set():
        remaining = deadline - monotonic()
        if remaining <= 0:
            return finished.is_set()
        if finished.wait(min(0.05, remaining)):
            break
    if stop.is_set():
        if not finished.is_set():
            stream.abort()
        raise AudioCancelled("Playback cancelled.")
    return True


def _capture_until(
    device: Device, stream_format: StreamFormat, samples: NDArray[np.float32], stop: Event,
    meter: Callable[[float], None] | None = None,
) -> int:
    """Capture into ``samples`` until ``stop`` is set or the buffer is full. Returns the frame count."""
    if stop.is_set():
        raise AudioStreamError("Recording stopped before any audio was captured. Record for longer.")
    finished = Event()
    position = 0
    status_error = ""

    def callback(data, frames, _time, status):
        nonlocal position, status_error
        if status.input_overflow:
            status_error = str(status)
            raise sd.CallbackAbort
        count = min(frames, len(samples) - position)
        samples[position : position + count] = data[:count]
        if meter is not None and count:
            meter(float(np.max(np.abs(data[:count]))))
        position += count
        if position == len(samples) or stop.is_set():
            raise sd.CallbackStop

    try:
        stream = sd.InputStream(
            device=device.index,
            samplerate=stream_format.sample_rate,
            channels=stream_format.channels,
            dtype="float32",
            latency="high",
            callback=callback,
            finished_callback=finished.set,
        )
        with closing(stream):
            if stop.is_set():
                raise AudioStreamError("Recording stopped before any audio was captured. Record for longer.")
            stream.start()
            grace = max(3.0, 2 * stream.latency)
            deadline = monotonic() + len(samples) / stream_format.sample_rate + grace
            while not finished.wait(0.05):
                if stop.is_set():
                    # Callbacks stop the stream on their next block; a silent device never calls back.
                    deadline = min(deadline, monotonic() + grace)
                if monotonic() > deadline:
                    stream.abort()
                    status_error = "timed out waiting for the device"
                    break
    except sd.PortAudioError as exc:
        raise AudioStreamError(
            f"Recording failed on {device.label}. PortAudio reported {exc}. "
            "Check the connection, close any apps using the headset and rerun the list command."
        ) from exc

    if status_error:
        raise AudioStreamError(
            f"Recording incomplete on {device.label} ({status_error}). "
            "Check whether the device disconnected, reconnect it and rerun the list command."
        )
    if position < len(samples) and not stop.is_set():
        raise AudioStreamError(f"Recording on {device.label} ended before all frames arrived. Check the connection.")
    return position


def _tone(frequency: int) -> AudioClip:
    rate = 48_000
    samples = 0.12 * np.sin(2 * np.pi * frequency * np.arange(rate * 2 // 5) / rate)
    ramp = np.linspace(0, 1, rate // 50)
    samples[: len(ramp)] *= ramp
    samples[-len(ramp) :] *= ramp[::-1]
    return AudioClip(samples[:, None], rate)


def _capture_speech(
    device: Device, stream_format: StreamFormat, detector: VoiceDetector, settings: ListeningSettings,
    stop: Event, on_speech: Callable[[], None], meter: Callable[[float], None] | None = None,
    on_pause: PauseCallback | None = None,
    on_voiced: Callable[[], None] | None = None,
    *, speaker_filter: SpeakerFilter | None = None,
) -> AudioClip:
    rate = stream_format.sample_rate
    block_size = round(rate * FRAME_SECONDS)
    blocks: Queue[NDArray[np.float32]] = Queue(maxsize=16)
    finished = Event()
    failure = ""
    utterance = Utterance(settings, rate, block_size)
    detector.reset()

    def callback(data, frames, _time, status):
        nonlocal failure
        if stop.is_set():
            raise sd.CallbackAbort
        if status.input_overflow or frames != block_size:
            failure = "dropped or incomplete microphone frames"
            raise sd.CallbackAbort
        try:
            blocks.put_nowait(data.copy())
        except Full:
            failure = "speech detection fell behind microphone capture"
            raise sd.CallbackAbort from None

    clip = None
    try:
        if stop.is_set():
            raise AudioCancelled("Automatic listening stopped.")
        stream = sd.InputStream(
            device=device.index, samplerate=rate, channels=stream_format.channels,
            dtype="float32", latency="high", blocksize=block_size, callback=callback,
            finished_callback=finished.set,
        )
        with closing(stream):
            if stop.is_set():
                raise AudioCancelled("Automatic listening stopped.")
            stream.start()
            deadline = monotonic() + 3
            while not stop.is_set() and not finished.is_set() and not failure:
                try:
                    data = blocks.get(timeout=0.05)
                except Empty:
                    if monotonic() >= deadline:
                        failure = "the microphone stopped delivering frames"
                    continue
                deadline = monotonic() + 3
                mono = data.mean(axis=1) * settings.gain
                if not np.isfinite(mono).all():
                    failure = "invalid microphone samples"
                    break
                np.clip(mono, -1, 1, out=mono)
                if meter is not None:
                    meter(float(np.max(np.abs(mono))))
                was_recording = utterance.recording
                speech = detector.is_speech(mono, rate, recording=was_recording)
                if stop.is_set():
                    break
                frames = speaker_filter.push(mono, speech, rate) if speaker_filter else [(mono, speech)]
                for samples, matched_speech in frames:
                    if stop.is_set():
                        break
                    clip = utterance.push(samples, matched_speech, on_pause)
                    if not was_recording and utterance.recording:
                        on_speech()
                        was_recording = True
                    if matched_speech and utterance.recording and on_voiced is not None:
                        on_voiced()
                    if clip is not None:
                        break
                if clip is not None:
                    if finished.is_set():
                        failure = failure or "the microphone stopped unexpectedly"
                    break
            if not finished.is_set():
                stream.abort()
    except sd.PortAudioError as exc:
        raise AudioStreamError(f"Automatic capture failed on {device.label}. Check the connection.") from exc
    if stop.is_set():
        raise AudioCancelled("Automatic listening stopped.")
    if failure or clip is None:
        raise AudioStreamError(f"Automatic capture ended on {device.label} ({failure or 'microphone stopped'}).")
    return clip


@dataclass(frozen=True, slots=True)
class PlaybackRoutes:
    private: Device
    public: Device


class AudioSession:
    def __init__(self, settings: AudioSettings, *, meter: Callable[[float], None] | None = None,
                 speaker_filter: SpeakerFilter | None = None) -> None:
        self.settings = settings
        self._meter = meter
        self._speaker_filter = speaker_filter

    def microphone(self) -> Device:
        return resolve_device(self.settings.microphone, "input", "microphone")

    def private_output(self) -> Device:
        return resolve_device(self.settings.private_output, "output", "private output")

    def public_output(self) -> Device:
        return resolve_device(self.settings.public_output, "output", "public output")

    def record(self, seconds: float) -> AudioClip:
        validate_record_seconds(seconds)
        with _stream_lock:
            device = self.microphone()
            stream_format = negotiate_format(device, "input", self.settings.sample_rate)
            samples = np.empty(
                (round(seconds * stream_format.sample_rate), stream_format.channels), dtype=np.float32
            )
            _exchange_frames(device, stream_format, samples, recording=True)
            # Hold the lock during the profile transition, after the stream has closed.
            sleep(self.settings.settle_seconds)
        return AudioClip(samples.mean(axis=1, keepdims=True), stream_format.sample_rate)

    def record_until(self, stop: Event, max_seconds: float = MAX_RECORD_SECONDS) -> AudioClip:
        """Record until another thread sets ``stop`` or ``max_seconds`` elapse (manual start/stop)."""
        validate_record_seconds(max_seconds)
        with _stream_lock:
            device = self.microphone()
            stream_format = negotiate_format(device, "input", self.settings.sample_rate)
            samples = np.empty(
                (round(max_seconds * stream_format.sample_rate), stream_format.channels), dtype=np.float32
            )
            frames = _capture_until(device, stream_format, samples, stop, self._meter)
            # Hold the lock during the profile transition, after the stream has closed.
            sleep(self.settings.settle_seconds)
        if not frames:
            raise AudioStreamError("The recording stopped before any audio was captured. Record for longer.")
        return AudioClip(samples[:frames].mean(axis=1, keepdims=True), stream_format.sample_rate)

    def listen_for_speech(
        self, stop: Event, detector: VoiceDetector, settings: ListeningSettings, on_speech: Callable[[], None],
        *, on_pause: PauseCallback | None = None, on_voiced: Callable[[], None] | None = None,
    ) -> AudioClip:
        """Keep the selected input open until one utterance ends or the session stops."""
        with _stream_lock:
            if stop.is_set():
                raise AudioCancelled("Automatic listening stopped.")
            device = self.microphone()
            stream_format = negotiate_format(device, "input", self.settings.sample_rate)
            try:
                clip = _capture_speech(
                    device, stream_format, detector, settings, stop, on_speech, self._meter, on_pause, on_voiced,
                    speaker_filter=self._speaker_filter,
                )
            finally:
                if self._speaker_filter is not None:
                    self._speaker_filter.reset()
                # Allow the Bluetooth profile change after the input has closed.
                stop.wait(self.settings.settle_seconds)
        if stop.is_set():
            raise AudioCancelled("Automatic listening stopped.")
        return clip

    def play_private(self, clip: AudioClip) -> None:
        with _stream_lock:
            self._play(self.private_output(), clip)

    def test_private_output(self) -> None:
        self.play_private(_tone(440))

    def test_public_output(self) -> None:
        with _stream_lock:
            self._play(self.public_output(), _tone(660))

    def output_routes(self) -> PlaybackRoutes:
        private = self.private_output()
        public = self.public_output()
        if private.index == public.index:
            raise AudioDeviceError("Private and public output must use different endpoints.")
        return PlaybackRoutes(private, public)

    def play_preview(self, routes: PlaybackRoutes, clip: AudioClip, stop: Event) -> None:
        self._play_candidate(routes, routes.private, clip, stop)

    def _play_confirmed(self, routes: PlaybackRoutes, clip: AudioClip, stop: Event) -> None:
        """Hardware boundary called by the workflow's confirmation gate."""
        self._play_candidate(routes, routes.public, clip, stop)

    def _play_candidate(self, routes: PlaybackRoutes, device: Device, clip: AudioClip, stop: Event) -> None:
        with _stream_lock:
            if stop.is_set():
                raise AudioCancelled("Playback cancelled.")
            if self.output_routes() != routes:
                raise AudioDeviceError("The selected output routes changed. Reconnect and rerun the device list.")
            if device == routes.public:
                negotiate_format(routes.private, "output", clip.sample_rate)
                self._play(device, clip, stop=stop)
            else:
                self._play(device, clip, stop=stop, lead_in_seconds=_PRIVATE_PREVIEW_LEAD_IN_SECONDS)

    @staticmethod
    def _play(
        device: Device, clip: AudioClip, *, stop: Event | None = None, lead_in_seconds: float = 0
    ) -> None:
        stream_format = negotiate_format(device, "output", clip.sample_rate)
        samples = clip.for_playback(stream_format.sample_rate, stream_format.channels)
        # Let Bluetooth start before speech and let the render endpoint finish the last word
        # before closing the stream. The preview and confirmed speech samples stay intact.
        lead_in_frames = round(lead_in_seconds * stream_format.sample_rate)
        tail_frames = round(_OUTPUT_TAIL_SECONDS * stream_format.sample_rate)
        samples = np.pad(samples, ((lead_in_frames, tail_frames), (0, 0)))
        if stop is None:
            _exchange_frames(device, stream_format, samples, recording=False)
        else:
            _exchange_frames(device, stream_format, samples, recording=False, stop=stop)
