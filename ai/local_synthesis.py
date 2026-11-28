"""Offline speech with the Windows SAPI voices that ship with the system. Rendered in memory only."""

from threading import Event

import numpy as np

from ai.synthesis import SynthesisError
from audio.wav import AudioClip

SAPI_RATE = 24_000
_SAFT_24KHZ_16BIT_MONO = 26
_SVSF_ASYNC = 1
_SVSF_PURGE = 2
_SVSF_IS_NOT_XML = 16


class _SapiEngine:
    """Render text to 24 kHz mono PCM16 through SAPI on the calling thread."""

    def __init__(self, voice: str | None) -> None:
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
            self._client = comtypes.client
            self._voice = comtypes.client.CreateObject("SAPI.SpVoice")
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

    def __init__(self, voice: str | None = None, engine=None) -> None:
        self._engine = engine if engine is not None else _SapiEngine(voice)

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
