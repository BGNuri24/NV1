"""Local configuration. CLI arguments override process environment variables, which override `.env`."""

import os
import re
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().with_name(".env")
OPENAI_API_BASE_URL = "https://api.openai.com/v1"
FACE_MODEL = ENV_FILE.parent / ".tools" / "face_landmarker.task"
VAD_MODEL = ENV_FILE.parent / ".tools" / "silero_vad.onnx"
SPEAKER_MODEL = ENV_FILE.parent / ".tools" / "speaker-campplus.onnx"
PROFILE_PATH = ENV_FILE.parent / ".nv1-personal" / "profile.json"
MAX_RECORD_SECONDS = 30


@dataclass(frozen=True, slots=True)
class ListeningSettings:
    silence_seconds: float = 2.5
    min_speech_seconds: float = 0.16
    pre_roll_seconds: float = 0.5
    gain: float = 1.0
    max_seconds: float = 25.0
    threshold: float = 0.35
    energy_floor: float = 0.003
    resume_delay_seconds: float = 0.8

    def __post_init__(self) -> None:
        limits = (
            ("Silence duration", self.silence_seconds, 0.4, 10),
            ("Minimum speech duration", self.min_speech_seconds, 0.064, 2),
            ("Pre-roll duration", self.pre_roll_seconds, 0, 2),
            ("Microphone gain", self.gain, 0.25, 8),
            ("Maximum utterance duration", self.max_seconds, 1, MAX_RECORD_SECONDS),
            ("Silero speech threshold", self.threshold, 0.1, 0.95),
            ("Minimum RMS", self.energy_floor, 0.0005, 0.1),
            ("Playback guard interval", self.resume_delay_seconds, 0.25, 3),
        )
        for name, value, low, high in limits:
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low:g} and {high:g}.")
        onset_window = max(0.35, 1.5 * self.min_speech_seconds)
        if self.max_seconds < self.pre_roll_seconds + onset_window + 0.1:
            raise ValueError("Maximum utterance duration must leave room for pre-roll and minimum speech.")


@dataclass(frozen=True, slots=True)
class GestureSettings:
    camera_index: int
    model: Path = FACE_MODEL
    sensitivity: float = 1.0

    def __post_init__(self) -> None:
        if self.camera_index < 0:
            raise ValueError("Select a non-negative webcam index.")
        if not 0.65 <= self.sensitivity <= 1.5:
            raise ValueError("Gesture sensitivity must be between 0.65 and 1.5.")


def validate_sample_rate(rate: int) -> int:
    if not 8_000 <= rate <= 192_000:
        raise ValueError("Sample rate must be between 8000 and 192000 Hz.")
    return rate


def validate_settle_seconds(seconds: float) -> float:
    if not isfinite(seconds) or not 0 <= seconds <= 10:
        raise ValueError("Bluetooth settle time must be between 0 and 10 seconds.")
    return seconds


@dataclass(frozen=True, slots=True)
class AudioSettings:
    microphone: str | None = None
    private_output: str | None = None
    public_output: str | None = None
    sample_rate: int = 16_000
    settle_seconds: float = 0.8

    def __post_init__(self) -> None:
        validate_sample_rate(self.sample_rate)
        validate_settle_seconds(self.settle_seconds)
        if (
            self.private_output
            and self.public_output
            and self.private_output.strip().casefold() == self.public_output.strip().casefold()
        ):
            raise ValueError("Private and public output must use different endpoints.")

    @classmethod
    def load(
        cls,
        *,
        microphone: str | None = None,
        private_output: str | None = None,
        public_output: str | None = None,
        sample_rate: int | None = None,
        settle_seconds: float | None = None,
        env_file: Path = ENV_FILE,
    ) -> "AudioSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        return cls(
            microphone=microphone if microphone is not None else values.get("SECOND_VOICE_INPUT_DEVICE"),
            private_output=(
                private_output if private_output is not None else values.get("SECOND_VOICE_PRIVATE_DEVICE")
            ),
            public_output=public_output if public_output is not None else values.get("SECOND_VOICE_PUBLIC_DEVICE"),
            sample_rate=(
                sample_rate if sample_rate is not None else int(values.get("SECOND_VOICE_SAMPLE_RATE") or "16000")
            ),
            settle_seconds=(
                settle_seconds if settle_seconds is not None
                else float(values.get("SECOND_VOICE_SETTLE_SECONDS") or "0.8")
            ),
        )


DEFAULT_TRANSCRIPTION_MODEL = "gpt-transcribe"
# Steers the model toward a verbatim transcript instead of a cleaned-up one. Fragments, fillers and
# repetitions carry meaning for impaired speech; interpretation belongs to the reconstruction stage.
DEFAULT_TRANSCRIPTION_PROMPT = (
    "Verbatim transcript of a speaker who may have a speech impairment. Keep every word exactly as "
    "spoken, including fillers, repeated words and syllables, false starts and cut-off words. "
    "Do not correct grammar or complete unfinished sentences. Um, I- I w- want, uh... the, the cup."
)
_LANGUAGE_CODE = re.compile(r"[a-z]{2}")
_TRUE = {"1", "true", "yes", "y", "on"}


def validate_timeout_seconds(seconds: float) -> float:
    if not isfinite(seconds) or not 1 <= seconds <= 300:
        raise ValueError("Transcription timeout must be between 1 and 300 seconds.")
    return seconds


@dataclass(frozen=True, slots=True)
class TranscriptionSettings:
    """Speech-to-text settings. The API key is excluded from repr so it never reaches logs or tracebacks."""

    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_TRANSCRIPTION_MODEL
    language: str | None = None
    prompt: str = DEFAULT_TRANSCRIPTION_PROMPT
    timeout_seconds: float = 30.0
    cloud_consent: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", (self.api_key or "").strip() or None)
        object.__setattr__(self, "model", self.model.strip())
        if not self.model:
            raise ValueError("Set a transcription model, for example gpt-transcribe.")
        language = (self.language or "").strip().casefold()
        language = None if language in ("", "auto") else language
        if language is not None and not _LANGUAGE_CODE.fullmatch(language):
            raise ValueError("Language must be a two-letter ISO-639-1 code such as en, or auto for detection.")
        object.__setattr__(self, "language", language)
        validate_timeout_seconds(self.timeout_seconds)

    @classmethod
    def load(
        cls,
        *,
        model: str | None = None,
        language: str | None = None,
        timeout_seconds: float | None = None,
        cloud_consent: bool | None = None,
        env_file: Path = ENV_FILE,
    ) -> "TranscriptionSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        return cls(
            api_key=values.get("OPENAI_API_KEY"),
            model=model or values.get("SECOND_VOICE_TRANSCRIPTION_MODEL") or DEFAULT_TRANSCRIPTION_MODEL,
            language=language if language is not None else values.get("SECOND_VOICE_LANGUAGE"),
            prompt=(values.get("SECOND_VOICE_TRANSCRIPTION_PROMPT") or "").strip() or DEFAULT_TRANSCRIPTION_PROMPT,
            timeout_seconds=(
                timeout_seconds if timeout_seconds is not None
                else float(values.get("SECOND_VOICE_TRANSCRIPTION_TIMEOUT") or "30")
            ),
            cloud_consent=(
                cloud_consent if cloud_consent is not None
                else (values.get("SECOND_VOICE_CLOUD_CONSENT") or "").strip().casefold() in _TRUE
            ),
        )


DEFAULT_RECONSTRUCTION_MODEL = "gpt-6-luna"


@dataclass(frozen=True, slots=True)
class ReconstructionSettings:
    """Independent cloud consent and configuration for sending text to reconstruction."""

    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_RECONSTRUCTION_MODEL
    timeout_seconds: float = 30.0
    cloud_consent: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", (self.api_key or "").strip() or None)
        object.__setattr__(self, "model", self.model.strip())
        if not self.model:
            raise ValueError("Set a reconstruction model that supports Structured Outputs.")
        if not isfinite(self.timeout_seconds) or not 1 <= self.timeout_seconds <= 300:
            raise ValueError("Reconstruction timeout must be between 1 and 300 seconds.")

    @classmethod
    def load(
        cls,
        *,
        model: str | None = None,
        timeout_seconds: float | None = None,
        cloud_consent: bool | None = None,
        env_file: Path = ENV_FILE,
    ) -> "ReconstructionSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        configured_model = values.get("SECOND_VOICE_RECONSTRUCTION_MODEL") or DEFAULT_RECONSTRUCTION_MODEL
        return cls(
            api_key=values.get("OPENAI_API_KEY"),
            model=model if model is not None else configured_model,
            timeout_seconds=(
                timeout_seconds if timeout_seconds is not None
                else float(values.get("SECOND_VOICE_RECONSTRUCTION_TIMEOUT") or "30")
            ),
            cloud_consent=(
                cloud_consent if cloud_consent is not None
                else (values.get("SECOND_VOICE_RECONSTRUCTION_CONSENT") or "").strip().casefold() in _TRUE
            ),
        )


DEFAULT_SYNTHESIS_MODEL = "gpt-realtime-2.1-mini"
DEFAULT_SYNTHESIS_VOICE = "marin"
SYNTHESIS_VOICES = ("alloy", "ash", "ballad", "coral", "echo", "sage", "shimmer", "verse", "marin", "cedar")


@dataclass(frozen=True, slots=True)
class SynthesisSettings:
    api_key: str | None = field(default=None, repr=False)
    model: str = DEFAULT_SYNTHESIS_MODEL
    voice: str = DEFAULT_SYNTHESIS_VOICE
    speed: float = 1.0
    timeout_seconds: float = 30.0
    cloud_consent: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "api_key", (self.api_key or "").strip() or None)
        object.__setattr__(self, "model", self.model.strip())
        object.__setattr__(self, "voice", self.voice.strip().casefold())
        if not self.model:
            raise ValueError("Select an OpenAI Realtime model for speech synthesis.")
        if self.voice not in SYNTHESIS_VOICES:
            raise ValueError(f"Select a built-in synthetic voice: {', '.join(SYNTHESIS_VOICES)}.")
        if not isfinite(self.speed) or not 0.25 <= self.speed <= 1.5:
            raise ValueError("Synthetic voice speed must be between 0.25 and 1.5.")
        if not isfinite(self.timeout_seconds) or not 1 <= self.timeout_seconds <= 300:
            raise ValueError("Synthesis timeout must be between 1 and 300 seconds.")

    @classmethod
    def load(
        cls,
        *,
        model: str | None = None,
        voice: str | None = None,
        speed: float | None = None,
        timeout_seconds: float | None = None,
        cloud_consent: bool | None = None,
        env_file: Path = ENV_FILE,
    ) -> "SynthesisSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        configured_model = values.get("SECOND_VOICE_TTS_MODEL") or DEFAULT_SYNTHESIS_MODEL
        configured_voice = values.get("SECOND_VOICE_TTS_VOICE") or DEFAULT_SYNTHESIS_VOICE
        return cls(
            api_key=values.get("OPENAI_API_KEY"),
            model=model if model is not None else configured_model,
            voice=voice if voice is not None else configured_voice,
            speed=speed if speed is not None else float(values.get("SECOND_VOICE_TTS_SPEED") or "1.0"),
            timeout_seconds=(
                timeout_seconds if timeout_seconds is not None
                else float(values.get("SECOND_VOICE_TTS_TIMEOUT") or "30")
            ),
            cloud_consent=(
                cloud_consent if cloud_consent is not None
                else (values.get("SECOND_VOICE_TTS_CONSENT") or "").strip().casefold() in _TRUE
            ),
        )


WHISPER_MODEL = ENV_FILE.parent / ".tools" / "whisper-small.en"
LLM_MODEL = ENV_FILE.parent / ".tools" / "qwen2.5-1.5b-instruct-q4_k_m.gguf"
KOKORO_MODEL = ENV_FILE.parent / ".tools" / "kokoro-v1.0.onnx"
KOKORO_INT8_MODEL = ENV_FILE.parent / ".tools" / "kokoro-v1.0.int8.onnx"
KOKORO_VOICES = ENV_FILE.parent / ".tools" / "voices-v1.0.bin"
OFFLINE_VOICES = {"Heart": "kokoro:af_heart", "Michael": "kokoro:am_michael", "Emma": "kokoro:bf_emma"}
DEFAULT_OFFLINE_VOICE_LABEL = "Heart"
DEFAULT_OFFLINE_VOICE = OFFLINE_VOICES[DEFAULT_OFFLINE_VOICE_LABEL]
DEFAULT_OFFLINE_VOICE_SPEED = 0.95


def resolve_offline_voice(voice: str | None) -> str:
    return voice if voice in OFFLINE_VOICES.values() else DEFAULT_OFFLINE_VOICE


@dataclass(frozen=True, slots=True)
class OfflineSettings:
    """Local models for the offline test mode. Nothing here reaches a network service."""

    whisper_model: Path = WHISPER_MODEL
    llm_model: Path = LLM_MODEL
    voice: str | None = None
    language: str = "en"
    threads: int = field(default_factory=lambda: max(1, min(8, (os.cpu_count() or 4) // 2)))
    voice_speed: float = DEFAULT_OFFLINE_VOICE_SPEED

    def __post_init__(self) -> None:
        object.__setattr__(self, "voice", (self.voice or "").strip() or None)
        if self.language != "en":
            raise ValueError("The offline Whisper model is English only. Set the language to en or auto.")
        if not 1 <= self.threads <= 64:
            raise ValueError("Offline model threads must be between 1 and 64.")
        if not 0.25 <= self.voice_speed <= 1.5:
            raise ValueError("Voice speed must be between 0.25 and 1.5.")

    @classmethod
    def load(cls, *, env_file: Path = ENV_FILE) -> "OfflineSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        return cls(
            whisper_model=Path(values.get("SECOND_VOICE_OFFLINE_WHISPER") or WHISPER_MODEL),
            llm_model=Path(values.get("SECOND_VOICE_OFFLINE_LLM") or LLM_MODEL),
            voice=values.get("SECOND_VOICE_OFFLINE_VOICE"),
        )


@dataclass(frozen=True, slots=True)
class MotionSettings:
    """Head motion from a local OpenTrack UDP bridge, such as an AirPods head tracker."""

    port: int = 4242
    sensitivity: float = 1.0

    def __post_init__(self) -> None:
        if not 1024 <= self.port <= 65535:
            raise ValueError("The head-motion bridge port must be between 1024 and 65535.")
        if not 0.65 <= self.sensitivity <= 1.5:
            raise ValueError("Gesture sensitivity must be between 0.65 and 1.5.")
