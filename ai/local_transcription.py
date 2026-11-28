"""Offline speech-to-text with a local Whisper model. Audio and text never leave the process."""

from time import perf_counter

from ai.transcription import Transcript, TranscriptionConfigError, TranscriptionError, empty_audio_reason
from audio.wav import AudioClip
from config import DEFAULT_TRANSCRIPTION_PROMPT, OfflineSettings

WHISPER_RATE = 16_000
SETUP_HINT = r"Run scripts\setup.ps1 -Offline to install the local models."


class LocalWhisperTranscriber:
    """faster-whisper on the CPU. The model loads once, from local files only."""

    provider = "local-whisper"

    def __init__(self, settings: OfflineSettings, model=None) -> None:
        self.settings = settings
        self._model = model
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

    def transcribe(self, clip: AudioClip) -> Transcript:
        model_name = self.settings.whisper_model.name
        language = self.settings.language
        reason = empty_audio_reason(clip)
        if reason:
            return Transcript("", "empty_audio", self.provider, model_name, language, clip.duration, None,
                              detail=f"Not transcribed: {reason}.")
        audio = clip.for_playback(WHISPER_RATE, 1)[:, 0]
        model = self._load()
        started = perf_counter()
        try:
            # The VAD already segmented this utterance, so Whisper's own VAD stays off.
            segments, _info = model.transcribe(
                audio, language=language, beam_size=1, vad_filter=False,
                condition_on_previous_text=False, initial_prompt=DEFAULT_TRANSCRIPTION_PROMPT,
            )
            text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        except Exception as exc:
            raise TranscriptionError("Local transcription failed.") from exc
        latency = perf_counter() - started
        if not text:
            return Transcript("", "no_speech", self.provider, model_name, language, clip.duration, latency,
                              detail="The local model heard no words.")
        return Transcript(text, "transcribed", self.provider, model_name, language, clip.duration, latency)
