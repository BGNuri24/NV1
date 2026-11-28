"""In-memory offline speech using Kokoro or a local Windows voice."""

from functools import lru_cache
from importlib.util import find_spec
from math import log2
from os import cpu_count
from threading import Event
from zipfile import BadZipFile

import numpy as np

from ai.synthesis import SynthesisError
from audio.wav import AudioClip
from config import KOKORO_MODEL, KOKORO_VOICES

SAPI_RATE = 24_000
_SAFT_24KHZ_16BIT_MONO = 26
_SVSF_ASYNC = 1
_SVSF_PURGE = 2
_SVSF_IS_NOT_XML = 16
_KOKORO_PREFIX = "kokoro:"
_ENGLISH_ACCENTS = {"a": "US", "b": "UK"}
_PHONEMIZER_LANGUAGES = {"a": "en-us", "b": "en-gb"}


def offline_voice_choices() -> dict[str, str]:
    """List selectable voices without loading the neural model."""
    choices = {}
    if KOKORO_MODEL.is_file() and KOKORO_VOICES.is_file() and find_spec("kokoro_onnx"):
        try:
            with np.load(KOKORO_VOICES, allow_pickle=False) as bank:
                for voice in bank.files:
                    accent = _ENGLISH_ACCENTS.get(voice[:1])
                    if accent is not None:
                        name = voice.partition("_")[2].replace("_", " ").title()
                        choices[f"{name} · {accent} English · Kokoro"] = _KOKORO_PREFIX + voice
        except (OSError, ValueError, TypeError, BadZipFile):
            pass  # Keep the Windows choices available if the optional voice bank is unreadable.
    try:
        choices.update((name, name) for name in WindowsSapiSynthesizer().voices())
    except SynthesisError:
        pass
    return choices


def offline_synthesizer(voice: str | None, speed: float = 1.0):
    if not 0.25 <= speed <= 1.5:
        raise SynthesisError("Voice speed must be between 0.25 and 1.5.")
    if voice and voice.startswith(_KOKORO_PREFIX):
        return KokoroSynthesizer(voice.removeprefix(_KOKORO_PREFIX), speed)
    return WindowsSapiSynthesizer(voice, speed=speed)


@lru_cache(maxsize=1)
def _kokoro_engine():
    try:
        from kokoro_onnx import Kokoro
        from onnxruntime import InferenceSession, SessionOptions

        options = SessionOptions()
        options.intra_op_num_threads = min(6, cpu_count() or 4)
        session = InferenceSession(KOKORO_MODEL, sess_options=options, providers=["CPUExecutionProvider"])
        return Kokoro.from_session(session, str(KOKORO_VOICES))
    except Exception as exc:
        raise SynthesisError("Kokoro could not load. Rerun offline setup or select a Windows voice.") from exc


class KokoroSynthesizer:
    provider = "kokoro"

    def __init__(self, voice: str, speed: float) -> None:
        language = _PHONEMIZER_LANGUAGES.get(voice[:1])
        if language is None:
            raise SynthesisError("Select an English Kokoro voice in Accessibility.")
        self._voice = voice
        self._speed = speed
        self._language = language

    def synthesize(self, sentence: str, stop: Event) -> AudioClip:
        if stop.is_set():
            raise SynthesisError("Speech synthesis was cancelled.")
        if not sentence.strip():
            raise SynthesisError("There is no sentence to read.")
        engine = _kokoro_engine()
        try:
            samples, rate = engine.create(sentence, voice=self._voice, speed=self._speed, lang=self._language)
        except Exception as exc:
            raise SynthesisError("Kokoro could not read this sentence. Check the selected voice.") from exc
        if stop.is_set():
            raise SynthesisError("Speech synthesis was cancelled.")
        if not len(samples) or not np.any(samples):
            raise SynthesisError("Kokoro produced no audio.")
        return AudioClip(np.asarray(samples, dtype=np.float32)[:, None], rate)


class _SapiEngine:
    """Render text to 24 kHz mono PCM16 through SAPI on the calling thread."""

    def __init__(self, voice: str | None, speed: float) -> None:
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            self._client = comtypes.client
            self._voice = comtypes.client.CreateObject("SAPI.SpVoice")
            self._voice.Rate = max(-10, min(10, round(10 * log2(speed))))
        except Exception as exc:
            raise SynthesisError("Windows speech (SAPI) is unavailable. Install requirements-offline.txt.") from exc
        if voice:
            tokens = {token.GetDescription(): token for token in self._voice.GetVoices()}
            match = next((token for name, token in tokens.items() if name.casefold() == voice.casefold()), None)
            if match is None:
                raise SynthesisError(f"Windows voice {voice!r} is not installed. Available: {', '.join(tokens)}.")
            self._voice.Voice = match

    def voices(self) -> list[str]:
        return [token.GetDescription() for token in self._voice.GetVoices()]

    def render(self, text: str, stop: Event) -> bytes:
        stream = self._client.CreateObject("SAPI.SpMemoryStream")
        audio_format = self._client.CreateObject("SAPI.SpAudioFormat")
        audio_format.Type = _SAFT_24KHZ_16BIT_MONO
        stream.Format = audio_format
        self._voice.AudioOutputStream = stream
        self._voice.Speak(text, _SVSF_ASYNC | _SVSF_IS_NOT_XML)
        while not self._voice.WaitUntilDone(50):
            if stop.is_set():
                self._voice.Speak("", _SVSF_ASYNC | _SVSF_PURGE)
                raise SynthesisError("Speech synthesis was cancelled.")
        data = stream.GetData()
        return bytes(data) if data is not None else b""


class WindowsSapiSynthesizer:
    provider = "windows-sapi"

    def __init__(self, voice: str | None = None, engine=None, *, speed: float = 1.0) -> None:
        self._engine = engine if engine is not None else _SapiEngine(voice, speed)

    def voices(self) -> list[str]:
        return self._engine.voices()

    def synthesize(self, sentence: str, stop: Event) -> AudioClip:
        if stop.is_set():
            raise SynthesisError("Speech synthesis was cancelled.")
        if not sentence.strip():
            raise SynthesisError("There is no sentence to read.")
        try:
            pcm = self._engine.render(sentence, stop)
        except SynthesisError:
            raise
        except Exception as exc:
            raise SynthesisError("Windows speech synthesis failed.") from exc
        if stop.is_set():
            raise SynthesisError("Speech synthesis was cancelled.")
        usable = len(pcm) - len(pcm) % 2
        samples = np.frombuffer(pcm[:usable], dtype="<i2").astype(np.float32) / 32768
        if not len(samples) or not np.any(samples):
            raise SynthesisError("Windows speech produced no audio.")
        return AudioClip(samples[:, None], SAPI_RATE)
