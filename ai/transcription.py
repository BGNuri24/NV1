"""Speech-to-text adapters.

A transcript is returned to the caller only. This module never logs or stores audio or text.
The text is the provider's verbatim output (outer whitespace stripped) and is not corrected here;
interpreting fragments and disfluencies belongs to the reconstruction stage.
"""

from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Protocol

import numpy as np
import openai

from audio.wav import AudioClip, encode_wav
from config import OPENAI_API_BASE_URL, TranscriptionSettings

# Below these limits the clip is treated as empty and never uploaded.
MIN_SPEECH_SECONDS = 0.3
SILENCE_PEAK = 0.001
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # OpenAI's documented upload limit.

Status = Literal["transcribed", "no_speech", "empty_audio", "simulated"]

SETUP_INSTRUCTIONS = """\
To enable real transcription:
  1. Create an API key at https://platform.openai.com/api-keys (the account needs billing enabled).
  2. Copy .env.example to .env in the project root and set OPENAI_API_KEY=<your key>.
     .env is git-ignored. Never paste the key into code, commits or chat.
  3. Consent to cloud processing: set SECOND_VOICE_CLOUD_CONSENT=yes in .env or pass --cloud-consent.
     Each recording is then uploaded to OpenAI for transcription. See README.md, "Transcription data handling"."""


class TranscriptionError(RuntimeError):
    """Transcription could not be completed."""


class TranscriptionConfigError(TranscriptionError):
    """Missing key, missing consent, or a key or model the provider rejected."""


class TranscriptionTimeoutError(TranscriptionError):
    """The provider did not answer within the configured timeout."""


class TranscriptionServiceError(TranscriptionError):
    """Network failure, rate limit, or provider error."""


@dataclass(frozen=True, slots=True)
class Transcript:
    """One utterance's recognition result. ``text`` is raw ASR output, not the user's confirmed intent."""

    text: str
    status: Status
    provider: str
    model: str
    language: str | None
    audio_seconds: float
    latency_seconds: float | None  # Request round trip; None when no request was made.
    simulated: bool = False
    detail: str = ""

    @property
    def has_text(self) -> bool:
        return bool(self.text.strip())


class Transcriber(Protocol):
    provider: str

    def transcribe(self, clip: AudioClip) -> Transcript: ...


def empty_audio_reason(clip: AudioClip) -> str | None:
    """Explain why a clip holds no usable speech, or return None if it should be transcribed."""
    if clip.duration < MIN_SPEECH_SECONDS:
        return f"the recording is shorter than {MIN_SPEECH_SECONDS:g} s"
    peak = float(np.max(np.abs(clip.samples)))
    if peak < SILENCE_PEAK:
        return f"the recording is silent (peak {peak:.4f}); check the microphone selection and mute"
    return None


class OpenAITranscriber:
    """OpenAI Transcriptions API adapter. Requires an API key and explicit cloud-processing consent."""

    provider = "openai"

    def __init__(self, settings: TranscriptionSettings, client=None) -> None:
        if not settings.api_key:
            raise TranscriptionConfigError("OPENAI_API_KEY is not set.\n" + SETUP_INSTRUCTIONS)
        if not settings.cloud_consent:
            raise TranscriptionConfigError(
                "Cloud transcription needs consent because each recording is uploaded to OpenAI. "
                "Set SECOND_VOICE_CLOUD_CONSENT=yes in .env or pass --cloud-consent."
            )
        self.settings = settings
        # No automatic retries, so timeout_seconds bounds the wait the user experiences.
        self._client = client or openai.OpenAI(
            api_key=settings.api_key, base_url=OPENAI_API_BASE_URL,
            timeout=settings.timeout_seconds, max_retries=0,
        )

    def request_options(self) -> dict:
        settings = self.settings
        options: dict = {"model": settings.model}
        if settings.prompt and "diarize" not in settings.model:
            options["prompt"] = settings.prompt
        if settings.language:
            # gpt-transcribe takes a languages list and rejects requests that also send language.
            if settings.model.startswith("gpt-transcribe"):
                options["languages"] = [settings.language]
            else:
                options["language"] = settings.language
        return options

    def _result(self, clip: AudioClip, text: str, status: Status, latency: float | None, detail="") -> Transcript:
        return Transcript(
            text, status, self.provider, self.settings.model, self.settings.language,
            clip.duration, latency, detail=detail,
        )

    def transcribe(self, clip: AudioClip) -> Transcript:
        reason = empty_audio_reason(clip)
        if reason:
            return self._result(clip, "", "empty_audio", None, f"Not uploaded: {reason}.")
        payload = encode_wav(clip)
        if len(payload) > MAX_UPLOAD_BYTES:
            raise TranscriptionError("The recording exceeds OpenAI's 25 MB upload limit. Use a shorter clip.")

        model = self.settings.model
        started = perf_counter()
        try:
            response = self._client.audio.transcriptions.create(
                file=("utterance.wav", payload, "audio/wav"), **self.request_options()
            )
        except openai.APITimeoutError:
            raise TranscriptionTimeoutError(
                f"OpenAI did not respond within {self.settings.timeout_seconds:g} s. "
                "Check the connection or raise SECOND_VOICE_TRANSCRIPTION_TIMEOUT."
            ) from None
        except openai.APIConnectionError:
            raise TranscriptionServiceError("Could not reach OpenAI. Check the internet connection.") from None
        except openai.AuthenticationError:
            raise TranscriptionConfigError("OpenAI rejected the API key (HTTP 401). Check OPENAI_API_KEY.") from None
        except (openai.PermissionDeniedError, openai.NotFoundError) as exc:
            raise TranscriptionConfigError(
                f"The API key cannot use model {model!r} (HTTP {exc.status_code}). "
                "Check SECOND_VOICE_TRANSCRIPTION_MODEL and the project's model access."
            ) from None
        except openai.RateLimitError:
            raise TranscriptionServiceError(
                "OpenAI rate limit or quota reached (HTTP 429). Wait, or check billing and usage limits."
            ) from None
        except openai.BadRequestError:
            raise TranscriptionServiceError("OpenAI rejected the transcription request (HTTP 400). Check the model and settings.") from None
        except openai.APIStatusError as exc:
            raise TranscriptionServiceError(f"OpenAI returned HTTP {exc.status_code}. Try again shortly.") from None
        except openai.APIResponseValidationError:
            raise TranscriptionServiceError("OpenAI returned invalid transcription data.") from None
        latency = perf_counter() - started

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            return self._result(clip, "", "no_speech", latency, "OpenAI returned no text for this recording.")
        return self._result(clip, text, "transcribed", latency)


class MockTranscriber:
    """Offline stand-in used when no API key is configured.

    It never contacts a service and never invents a transcript. Results are marked ``simulated``,
    and the text is empty unless a test supplies scripted text explicitly.
    """

    provider = "mock"

    def __init__(self, text: str = "", language: str | None = None) -> None:
        self.text = text
        self.language = language

    def transcribe(self, clip: AudioClip) -> Transcript:
        reason = empty_audio_reason(clip)
        if reason:
            return Transcript("", "empty_audio", self.provider, "mock", self.language, clip.duration, None,
                              simulated=True, detail=f"Not transcribed: {reason}.")
        return Transcript(self.text, "simulated", self.provider, "mock", self.language, clip.duration, None,
                          simulated=True, detail="Simulated result. No transcription service was called.")


def create_transcriber(settings: TranscriptionSettings) -> Transcriber:
    """Use OpenAI when a key is configured, otherwise the clearly labelled mock."""
    if not settings.api_key:
        return MockTranscriber(language=settings.language)
    return OpenAITranscriber(settings)
