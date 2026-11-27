"""In-memory audio and explicit local WAV import/export."""

import io
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

from audio.errors import AudioFormatError


@dataclass(frozen=True, slots=True)
class AudioClip:
    """Float32 samples in frames-by-channels order."""

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        samples = np.asarray(self.samples, dtype=np.float32)
        if samples.ndim != 2 or samples.shape[1] not in (1, 2) or not len(samples):
            raise AudioFormatError("Audio must contain at least one frame and one or two channels.")
        if not np.isfinite(samples).all() or not 8_000 <= self.sample_rate <= 192_000:
            raise AudioFormatError("Audio requires finite samples and a rate of 8000 to 192000 Hz.")
        object.__setattr__(self, "samples", samples)

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sample_rate

    def for_playback(self, sample_rate: int, channels: int) -> NDArray[np.float32]:
        samples = self.samples
        if channels == 1 and samples.shape[1] == 2:
            samples = samples.mean(axis=1, keepdims=True)
        if sample_rate != self.sample_rate:
            factor = gcd(self.sample_rate, sample_rate)
            samples = resample_poly(samples, sample_rate // factor, self.sample_rate // factor, axis=0)
        if channels == 2 and samples.shape[1] == 1:
            samples = np.repeat(samples, 2, axis=1)
        return np.clip(samples, -1, 1)


def read_wav(path: Path) -> AudioClip:
    try:
        with sf.SoundFile(path) as source:
            if source.format not in {"WAV", "WAVEX"} or source.channels not in (1, 2):
                raise AudioFormatError(f"Choose a mono or stereo WAV file. Received {path}.")
            return AudioClip(source.read(dtype="float32", always_2d=True), source.samplerate)
    except (OSError, sf.SoundFileError) as exc:
        raise AudioFormatError(f"Could not read WAV file {path}: {exc}") from exc


def write_wav(path: Path, clip: AudioClip) -> None:
    if path.suffix.casefold() != ".wav":
        raise AudioFormatError("Use a .wav extension for recording export.")
    try:
        with path.open("xb") as target:
            sf.write(target, clip.samples, clip.sample_rate, format="WAV", subtype="PCM_16")
    except FileExistsError as exc:
        raise AudioFormatError(f"WAV export already exists. Choose another filename: {path}") from exc
    except (OSError, sf.SoundFileError) as exc:
        raise AudioFormatError(f"Could not write WAV file {path}: {exc}") from exc


def encode_wav(clip: AudioClip) -> bytes:
    """Encode a clip as PCM16 WAV bytes in memory, for upload without touching the disk."""
    buffer = io.BytesIO()
    try:
        sf.write(buffer, clip.samples, clip.sample_rate, format="WAV", subtype="PCM_16")
    except sf.SoundFileError as exc:
        raise AudioFormatError(f"Could not encode the recording as WAV: {exc}") from exc
    return buffer.getvalue()
