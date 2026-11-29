"""Local speech scoring and bounded utterance segmentation."""

from collections import deque
from collections.abc import Callable
from math import ceil, gcd
from pathlib import Path
from typing import Protocol

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample_poly

from audio.errors import AudioStreamError
from audio.wav import AudioClip
from config import ListeningSettings

FRAME_SECONDS = 0.032
MODEL_RATE = 16000
MODEL_FRAME = 512
Samples = NDArray[np.float32]
PauseCallback = Callable[[int, Callable[[], AudioClip]], bool]


class VoiceDetector(Protocol):
    def reset(self) -> None: ...
    def is_speech(self, samples: Samples, rate: int, *, recording: bool) -> bool: ...


class SileroVad:
    def __init__(self, model: Path, threshold: float) -> None:
        self.threshold = threshold
        try:
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self.session = ort.InferenceSession(model.read_bytes(), options, providers=["CPUExecutionProvider"])
            self.reset()
            self.is_speech(np.zeros(MODEL_FRAME, dtype=np.float32), MODEL_RATE, recording=False)
        except Exception as exc:
            raise AudioStreamError("Silero could not load. Check the Stage 6 setup or select --vad energy.") from exc

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros((1, 64), dtype=np.float32)

    def is_speech(self, samples: Samples, rate: int, *, recording: bool) -> bool:
        if rate != MODEL_RATE:
            divisor = gcd(rate, MODEL_RATE)
            samples = resample_poly(samples, MODEL_RATE // divisor, rate // divisor, padtype="line")
        frame = np.zeros(MODEL_FRAME, dtype=np.float32)
        count = min(len(samples), MODEL_FRAME)
        frame[:count] = samples[:count]
        inputs = np.concatenate((self.context, frame[None, :]), axis=1)
        try:
            output, self.state = self.session.run(None, {
                "input": inputs, "state": self.state, "sr": np.array(MODEL_RATE, dtype=np.int64),
            })
            probability = float(output.item())
        except Exception as exc:
            raise AudioStreamError("Silero inference failed. Automatic listening stopped.") from exc
        if not 0 <= probability <= 1:
            raise AudioStreamError("Silero returned an invalid speech score.")
        self.context = inputs[:, -64:]
        threshold = max(0.05, self.threshold - 0.12) if recording else self.threshold
        return probability >= threshold


class EnergyVad:
    """Use an adaptive RMS gate when the operator selects the simpler fallback."""

    def __init__(self, floor: float) -> None:
        self.floor = floor
        self.reset()

    def reset(self) -> None:
        self.noise = 0.0
        self.calibration: list[float] = []

    def is_speech(self, samples: Samples, rate: int, *, recording: bool) -> bool:
        rms = float(np.sqrt(np.mean(np.square(samples))))
        if len(self.calibration) < 13:
            self.calibration.append(rms)
            if len(self.calibration) == 13:
                self.noise = float(np.median(self.calibration))
            return False
        threshold = max(self.floor, self.noise * (1.8 if recording else 2.5))
        if rms >= threshold:
            return True
        if not recording:
            self.noise = 0.98 * self.noise + 0.02 * rms
        return False


class Utterance:
    """Retain a rolling lead-in until onset, then keep gaps inside the utterance."""

    def __init__(self, settings: ListeningSettings, rate: int, block_size: int) -> None:
        block_seconds = block_size / rate
        self.minimum = ceil(settings.min_speech_seconds / block_seconds)
        self.onset_window = max(self.minimum, ceil(max(0.35, 1.5 * settings.min_speech_seconds) / block_seconds))
        self.pre_roll = round(settings.pre_roll_seconds / block_seconds)
        self.silence = ceil(settings.silence_seconds / block_seconds)
        self.tail = round(0.20 / block_seconds)
        self.early_silence = ceil(max(1.8, settings.silence_seconds - 0.7) / block_seconds)
        self.pause_guard = ceil(0.45 / block_seconds)
        self.max_frames = round(settings.max_seconds * rate)
        self.rate = rate
        self.block_size = block_size
        self.history: deque[tuple[Samples, bool]] = deque(maxlen=self.pre_roll + self.onset_window)
        self.blocks: list[Samples] = []
        self.quiet = 0
        self.longest_pause = 0

    @property
    def recording(self) -> bool:
        return bool(self.blocks)

    def push(self, block: Samples, speech: bool, on_pause: PauseCallback | None = None) -> AudioClip | None:
        if self.recording:
            self.blocks.append(block)
            if speech:
                self.longest_pause = max(self.longest_pause, self.quiet)
                self.quiet = 0
            else:
                self.quiet += 1
        else:
            self.history.append((block, speech))
            if not speech:
                return None
            recent = list(self.history)
            voiced = [i for i in range(max(0, len(recent) - self.onset_window), len(recent)) if recent[i][1]]
            if len(voiced) < self.minimum:
                return None
            self.blocks = [samples for samples, _ in recent[max(0, voiced[-self.minimum] - self.pre_roll):]]
            self.history.clear()
        if self.quiet >= self.silence:
            return self._clip(len(self.blocks) - max(0, self.quiet - self.tail))
        if len(self.blocks) * self.block_size >= self.max_frames:
            return self._clip(len(self.blocks))
        if on_pause is None or self.quiet < self.tail:
            return None
        count = len(self.blocks) - (self.quiet - self.tail)
        ready = on_pause(count * self.block_size, lambda: self._clip(count))
        if ready and self.quiet >= max(self.early_silence, self.longest_pause + self.pause_guard):
            return self._clip(count)
        return None

    def _clip(self, count: int) -> AudioClip:
        return AudioClip(np.concatenate(self.blocks[:count])[:self.max_frames, None], self.rate)
