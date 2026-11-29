"""Offline speech-to-text with a local Whisper model. Audio and text never leave the process."""

import re
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from threading import Event, Lock, Thread
from time import perf_counter

import numpy as np

from ai.transcription import Transcript, TranscriptionConfigError, TranscriptionError, empty_audio_reason
from audio.wav import AudioClip
from config import DEFAULT_TRANSCRIPTION_PROMPT, OfflineSettings

WHISPER_RATE = 16_000
SETUP_HINT = r"Run scripts\setup.ps1 -Offline to install the local models."
_INCOMPLETE_ENDINGS = frozenset(
    "and or but because if when while so although that than to from in at of with for on a an the my your "
    "his her our their is are was were uh um er".split()
)


class LocalWhisperTranscriber:
    """faster-whisper on the CPU. The model loads once, from local files only."""

    provider = "local-whisper"

    def __init__(self, settings: OfflineSettings, model=None) -> None:
        self.settings = settings
        self._model = model
        self._lock = Lock()
        if model is None and not (settings.whisper_model / "model.bin").is_file():
            raise TranscriptionConfigError(f"The local Whisper model is missing. {SETUP_HINT}")

    def _load(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    str(self.settings.whisper_model), device="cpu", compute_type="int8",
                    cpu_threads=self.settings.threads, local_files_only=True,
                )
            except Exception as exc:
                raise TranscriptionConfigError(f"The local Whisper model could not load. {SETUP_HINT}") from exc
        return self._model

    def _decode(self, audio, *, stop: Event | None = None, warm: bool = False) -> list:
        with self._lock:
            if stop is not None and stop.is_set():
                return []
            model = self._load()
            if stop is not None and stop.is_set():
                return []
            options = {"max_new_tokens": 1} if warm else {}
            try:
                # The capture VAD already segmented this audio.
                segments, _info = model.transcribe(
                    audio, language=self.settings.language, beam_size=1, vad_filter=False,
                    condition_on_previous_text=False, initial_prompt=DEFAULT_TRANSCRIPTION_PROMPT, **options,
                )
                result = []
                for segment in segments:
                    if stop is not None and stop.is_set():
                        break
                    result.append(segment)
                return result
            except Exception as exc:
                raise TranscriptionError("Local transcription failed.") from exc

    def warm_up(self) -> None:
        self._decode(np.zeros(WHISPER_RATE, dtype=np.float32), warm=True)

    def begin_pause_transcription(self, stop: Event) -> "PauseTranscription":
        return PauseTranscription(self._transcribe, stop)

    def transcribe(self, clip: AudioClip) -> Transcript:
        transcript, _complete = self._transcribe(clip)
        return transcript

    def _transcribe(self, clip: AudioClip, stop: Event | None = None) -> tuple[Transcript, bool]:
        model_name = self.settings.whisper_model.name
        language = self.settings.language
        reason = empty_audio_reason(clip)
        if reason:
            return (Transcript("", "empty_audio", self.provider, model_name, language, clip.duration, None,
                               detail=f"Not transcribed: {reason}."), False)
        audio = clip.for_playback(WHISPER_RATE, 1)[:, 0]
        started = perf_counter()
        segments = [segment for segment in self._decode(audio, stop=stop) if segment.text.strip()]
        text = " ".join(segment.text.strip() for segment in segments)
        latency = perf_counter() - started
        if not text:
            return (Transcript("", "no_speech", self.provider, model_name, language, clip.duration, latency,
                               detail="The local model heard no words."), False)
        transcript = Transcript(text, "transcribed", self.provider, model_name, language, clip.duration, latency)
        words = re.findall(r"[a-z]+(?:['’][a-z]+)?", text.casefold())
        complete = (len(words) >= 4 and text.endswith((".", "?", "!")) and not text.endswith("...")
                    and words[-1] not in _INCOMPLETE_ENDINGS
                    and all(getattr(part, "avg_logprob", -1.0) >= -0.55
                            and getattr(part, "no_speech_prob", 1.0) <= 0.35 for part in segments))
        return transcript, complete


@dataclass(slots=True)
class _PauseDecode:
    frames: int
    stop: Event
    result: Future[tuple[Transcript, bool]]


class PauseTranscription:
    """Decode exact capture prefixes at pauses, with bounded work for talkers who resume."""

    def __init__(self, decode: Callable[[AudioClip, Event], tuple[Transcript, bool]], stop: Event) -> None:
        self._decode = decode
        self._stop = stop
        self._job: _PauseDecode | None = None
        self._remaining = 3

    def offer(self, frames: int, snapshot: Callable[[], AudioClip]) -> bool:
        job = self._job
        if self._stop.is_set():
            return False
        if job is not None and frames == job.frames:
            return job.result.done() and job.result.exception() is None and job.result.result()[1]
        if job is not None:
            job.stop.set()
            if not job.result.done():
                return False
        if self._remaining:
            clip = snapshot()
            job = _PauseDecode(frames, Event(), Future())
            self._job = job
            self._remaining -= 1

            def run() -> None:
                try:
                    job.result.set_result(self._decode(clip, job.stop))
                except Exception as exc:
                    job.result.set_exception(exc)

            Thread(target=run, name="offline-pause-transcription", daemon=True).start()
        return False

    def reuse(self, clip: AudioClip) -> Transcript | None:
        job = self._job
        if job is None or job.frames != len(clip.samples):
            return None
        while not self._stop.is_set():
            if job.result.done():
                if job.result.exception() is None:
                    return job.result.result()[0]
                return None
            self._stop.wait(0.025)
        return None

    def cancel(self) -> None:
        if self._job is not None:
            self._job.stop.set()
