"""Ephemeral speaker enrollment and short-window filtering for automatic capture."""

from collections.abc import Callable
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from audio.errors import AudioStreamError
from audio.vad import FRAME_SECONDS, MODEL_RATE, Samples, VoiceDetector
from audio.wav import AudioClip

ENROLL_SECONDS = 8
WINDOW_BLOCKS = 20
MIN_VOICED_BLOCKS = 8
END_PAUSE_BLOCKS = 5
MATCH_THRESHOLD = 0.43
Embed = Callable[[Samples, int], Samples]


def _unit_vector(vector: Samples) -> Samples:
    length = float(np.linalg.norm(vector))
    if not np.isfinite(length) or length <= 0:
        raise AudioStreamError("Voice matching returned an invalid result. Try learning your voice again.")
    return vector / length


class SpeakerEmbedding:
    def __init__(self, model: Path) -> None:
        if not model.is_file():
            raise AudioStreamError(r"The voice matching model is missing. Run scripts\setup.ps1 -Offline.")
        try:
            import sherpa_onnx

            settings = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(model), num_threads=1, provider="cpu",
            )
            if not settings.validate():
                raise ValueError("Invalid speaker embedding settings.")
            self.extractor = sherpa_onnx.SpeakerEmbeddingExtractor(settings)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            raise AudioStreamError(r"Voice matching could not load. Run scripts\setup.ps1 -Offline.") from exc

    def __call__(self, samples: Samples, rate: int) -> Samples:
        if rate != MODEL_RATE:
            divisor = gcd(rate, MODEL_RATE)
            samples = resample_poly(samples, MODEL_RATE // divisor, rate // divisor)
        try:
            stream = self.extractor.create_stream()
            stream.accept_waveform(MODEL_RATE, np.ascontiguousarray(samples))
            stream.input_finished()
            if not self.extractor.is_ready(stream):
                raise ValueError("Too little audio for a speaker embedding.")
            vector = np.asarray(self.extractor.compute(stream), dtype=np.float32)
        except (RuntimeError, ValueError) as exc:
            raise AudioStreamError("Voice matching failed. Clear the voice match or learn your voice again.") from exc
        return _unit_vector(vector)


def enroll_voice(clip: AudioClip, vad: VoiceDetector, embed: Embed) -> Samples:
    vad.reset()
    rate = clip.sample_rate
    frame_size = round(rate * FRAME_SECONDS)
    mono = clip.samples[:, 0]
    voiced = []
    for start in range(0, len(mono) - frame_size + 1, frame_size):
        frame = mono[start:start + frame_size]
        if vad.is_speech(frame, rate, recording=False):
            voiced.append(frame)
    if len(voiced) * frame_size < 2 * rate:
        raise AudioStreamError("Too little speech to learn your voice. Speak naturally for most of the recording.")
    halves = np.array_split(np.concatenate(voiced), 2)
    return _unit_vector(np.mean([embed(half, rate) for half in halves], axis=0))


class SpeakerFilter:
    """Buffer speech briefly, releasing only windows that match the enrolled speaker."""

    def __init__(self, reference: Samples, embed: Embed) -> None:
        self.reference = reference
        self.embed = embed
        self.reset()

    def reset(self) -> None:
        self.pending: list[tuple[Samples, bool]] = []
        self.quiet = 0

    def push(self, block: Samples, speech: bool, rate: int) -> list[tuple[Samples, bool]]:
        if not speech and not self.pending:
            return [(block, False)]
        self.pending.append((block, speech))
        self.quiet = 0 if speech else self.quiet + 1
        if len(self.pending) < WINDOW_BLOCKS and self.quiet < END_PAUSE_BLOCKS:
            return []
        frames = self.pending
        self.reset()
        voiced = [samples for samples, active in frames if active]
        if len(voiced) >= MIN_VOICED_BLOCKS:
            embedding = self.embed(np.concatenate(voiced), rate)
            if float(embedding @ self.reference) >= MATCH_THRESHOLD:
                return frames
        return [(np.zeros_like(samples), False) for samples, _ in frames]
