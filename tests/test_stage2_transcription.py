import io
import os
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

import httpx2
import numpy as np
import openai
import sounddevice as sd
import soundfile as sf

from ai.transcription import (
    MockTranscriber,
    OpenAITranscriber,
    TranscriptionConfigError,
    TranscriptionServiceError,
    TranscriptionTimeoutError,
    create_transcriber,
)
from audio.devices import WASAPI, Device
from audio.errors import AudioStreamError
from audio.session import AudioSession
from audio.wav import AudioClip, encode_wav
from config import DEFAULT_TRANSCRIPTION_PROMPT, AudioSettings, TranscriptionSettings
from scripts.test_transcription import main

MIC = Device(2, "AirPods Microphone", WASAPI, 1, 0, 16_000)
KEY_SETTINGS = TranscriptionSettings(api_key="sk-test-secret", cloud_consent=True)
REQUEST = httpx2.Request("POST", "https://api.openai.com/v1/audio/transcriptions")


def speech_clip(seconds=1.0, amplitude=0.2, rate=16_000) -> AudioClip:
    wave = amplitude * np.sin(2 * np.pi * 220 * np.arange(round(rate * seconds)) / rate)
    return AudioClip(wave[:, None], rate)


def fake_client(text="hello", error=None) -> Mock:
    client = Mock()
    create = client.audio.transcriptions.create
    if error is not None:
        create.side_effect = error
    else:
        create.return_value = Mock(text=text)
    return client


def status_error(cls, code):
    return cls("rejected", response=httpx2.Response(code, request=REQUEST), body=None)


class EncodeWavTests(unittest.TestCase):
    def test_encodes_pcm16_in_memory(self):
        clip = speech_clip(0.1)
        payload = encode_wav(clip)
        samples, rate = sf.read(io.BytesIO(payload), dtype="float32", always_2d=True)
        self.assertEqual(payload[:4], b"RIFF")
        self.assertEqual(sf.info(io.BytesIO(payload)).subtype, "PCM_16")
        self.assertEqual(rate, 16_000)
        np.testing.assert_allclose(samples, clip.samples, atol=1 / 32768)


class ManualRecordingTests(unittest.TestCase):
    """record_until: Enter-controlled capture built on the Stage 1 stream rules."""

    def setUp(self):
        self.enterContext(patch("audio.devices.list_devices", return_value=[MIC]))
        self.enterContext(patch.object(sd, "check_input_settings"))
        self.session = AudioSession(AudioSettings(microphone="AirPods Microphone", settle_seconds=0))

    def _stream(self, blocks_before_stop, stop, events, block=1600):
        def factory(**kwargs):
            stream = Mock(latency=0.1)

            def start():
                events.append("start")
                data = np.full((block, kwargs["channels"]), 0.25, dtype=np.float32)
                for index in range(1000):
                    if index == blocks_before_stop:
                        stop.set()
                    try:
                        kwargs["callback"](data, block, None, sd.CallbackFlags())
                    except sd.CallbackStop:
                        break
                kwargs["finished_callback"]()

            stream.start.side_effect = start
            stream.close.side_effect = lambda: events.append("close")
            return stream

        return factory

    def test_stops_on_request_and_closes_capture_before_settle(self):
        stop, events = Event(), []
        with patch.object(sd, "InputStream", side_effect=self._stream(3, stop, events)), patch(
            "audio.session.sleep", side_effect=lambda _: events.append("settle")
        ):
            clip = self.session.record_until(stop, max_seconds=10)
        # Three blocks were captured, then the block during which stop was set.
        self.assertEqual(clip.samples.shape, (4 * 1600, 1))
        np.testing.assert_allclose(clip.samples, 0.25)
        self.assertEqual(events, ["start", "close", "settle"])

    def test_automatic_stop_at_max_duration(self):
        stop = Event()
        with patch.object(sd, "InputStream", side_effect=self._stream(10_000, stop, [])):
            clip = self.session.record_until(stop, max_seconds=0.5)
        self.assertEqual(len(clip.samples), 8000)
        self.assertFalse(stop.is_set())

    def test_stop_before_any_audio_reports_empty_recording(self):
        stop = Event()
        stop.set()

        def no_frames(**kwargs):
            stream = Mock(latency=0.1)
            stream.start.side_effect = kwargs["finished_callback"]
            return stream

        with patch.object(sd, "InputStream", side_effect=no_frames):
            with self.assertRaisesRegex(AudioStreamError, "before any audio"):
                self.session.record_until(stop, max_seconds=5)

    def test_overflow_and_silent_device_fail(self):
        def overflow(**kwargs):
            stream = Mock(latency=0.1)

            def start():
                flags = Mock(input_overflow=True)
                with self.assertRaises(sd.CallbackAbort):
                    kwargs["callback"](np.zeros((10, 1), np.float32), 10, None, flags)
                kwargs["finished_callback"]()

            stream.start.side_effect = start
            return stream

        with patch.object(sd, "InputStream", side_effect=overflow):
            with self.assertRaisesRegex(AudioStreamError, "incomplete"):
                self.session.record_until(Event(), max_seconds=1)

        stop = Event()
        with patch.object(sd, "InputStream") as silent, patch("audio.session.monotonic", side_effect=[0, 100, 200]):
            silent.return_value.start.side_effect = stop.set
            silent.return_value.latency = 0.1
            with self.assertRaisesRegex(AudioStreamError, "timed out"):
                self.session.record_until(stop, max_seconds=1)
        silent.return_value.abort.assert_called_once()
        silent.return_value.close.assert_called_once()


class SettingsTests(unittest.TestCase):
    def test_defaults_precedence_and_normalisation(self):
        with TemporaryDirectory() as folder, patch.dict(
            os.environ, {"SECOND_VOICE_LANGUAGE": "EN", "SECOND_VOICE_CLOUD_CONSENT": "Yes"}, clear=True
        ):
            env = Path(folder) / ".env"
            env.write_text(
                "OPENAI_API_KEY=sk-from-file\nSECOND_VOICE_TRANSCRIPTION_MODEL=whisper-1\n"
                "SECOND_VOICE_LANGUAGE=de\n",
                encoding="utf-8",
            )
            loaded = TranscriptionSettings.load(env_file=env)
            overridden = TranscriptionSettings.load(env_file=env, model="gpt-transcribe", language="auto")
        self.assertEqual(loaded.api_key, "sk-from-file")
        self.assertEqual((loaded.model, loaded.language, loaded.cloud_consent), ("whisper-1", "en", True))
        self.assertEqual(loaded.prompt, DEFAULT_TRANSCRIPTION_PROMPT)
        self.assertEqual((overridden.model, overridden.language), ("gpt-transcribe", None))

    def test_missing_values_and_validation(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {}, clear=True):
            env = Path(folder) / ".env"
            env.write_text("OPENAI_API_KEY=\nSECOND_VOICE_TRANSCRIPTION_MODEL=\n", encoding="utf-8")
            settings = TranscriptionSettings.load(env_file=env)
        self.assertIsNone(settings.api_key)
        self.assertEqual(settings.model, "gpt-transcribe")
        self.assertFalse(settings.cloud_consent)
        for bad in ({"language": "english"}, {"timeout_seconds": 0}, {"model": " "}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                TranscriptionSettings(**bad)

    def test_api_key_is_not_in_repr(self):
        self.assertNotIn("sk-test-secret", repr(KEY_SETTINGS))


class OpenAITranscriberTests(unittest.TestCase):
    def test_requires_key_and_cloud_consent(self):
        with self.assertRaisesRegex(TranscriptionConfigError, "OPENAI_API_KEY"):
            OpenAITranscriber(TranscriptionSettings(cloud_consent=True), client=fake_client())
        with self.assertRaisesRegex(TranscriptionConfigError, "consent"):
            OpenAITranscriber(TranscriptionSettings(api_key="sk-x"), client=fake_client())

    def test_uploads_wav_and_returns_verbatim_disfluent_text_with_latency(self):
        raw = "I- I w- want, uh... the, the cup"
        client = fake_client(f"  {raw}\n")
        transcriber = OpenAITranscriber(KEY_SETTINGS, client=client)
        with patch("ai.transcription.perf_counter", side_effect=[10.0, 11.25]):
            result = transcriber.transcribe(speech_clip(1.0))
        self.assertEqual(result.text, raw)
        self.assertEqual((result.status, result.provider, result.simulated), ("transcribed", "openai", False))
        self.assertAlmostEqual(result.latency_seconds, 1.25)
        self.assertAlmostEqual(result.audio_seconds, 1.0)
        kwargs = client.audio.transcriptions.create.call_args.kwargs
        name, payload, mime = kwargs["file"]
        self.assertEqual((name, mime, payload[:4]), ("utterance.wav", "audio/wav", b"RIFF"))
        self.assertEqual(kwargs["model"], "gpt-transcribe")
        self.assertEqual(kwargs["prompt"], DEFAULT_TRANSCRIPTION_PROMPT)
        self.assertNotIn("language", kwargs)
        self.assertNotIn("languages", kwargs)

    def test_language_parameter_matches_the_model(self):
        cases = {
            "gpt-transcribe": ("languages", ["en"]),
            "gpt-4o-mini-transcribe": ("language", "en"),
            "whisper-1": ("language", "en"),
        }
        for model, (field, value) in cases.items():
            with self.subTest(model=model):
                settings = TranscriptionSettings(api_key="k", cloud_consent=True, model=model, language="en")
                options = OpenAITranscriber(settings, client=fake_client()).request_options()
                self.assertEqual(options[field], value)
                self.assertEqual(len({"language", "languages"} & options.keys()), 1)
        diarize = TranscriptionSettings(api_key="k", cloud_consent=True, model="gpt-4o-transcribe-diarize")
        self.assertNotIn("prompt", OpenAITranscriber(diarize, client=fake_client()).request_options())

    def test_empty_audio_is_not_uploaded(self):
        client = fake_client()
        transcriber = OpenAITranscriber(KEY_SETTINGS, client=client)
        silent = AudioClip(np.zeros((16_000, 1), np.float32), 16_000)
        for clip in (silent, speech_clip(0.1)):
            with self.subTest(seconds=clip.duration):
                result = transcriber.transcribe(clip)
                self.assertEqual((result.status, result.text, result.latency_seconds), ("empty_audio", "", None))
        client.audio.transcriptions.create.assert_not_called()

    def test_blank_response_is_no_speech(self):
        result = OpenAITranscriber(KEY_SETTINGS, client=fake_client("   ")).transcribe(speech_clip())
        self.assertEqual((result.status, result.text, result.has_text), ("no_speech", "", False))

    def test_provider_errors_map_to_friendly_errors_without_the_key(self):
        cases = [
            (openai.APITimeoutError(request=REQUEST), TranscriptionTimeoutError, "30 s"),
            (openai.APIConnectionError(request=REQUEST), TranscriptionServiceError, "internet"),
            (status_error(openai.AuthenticationError, 401), TranscriptionConfigError, "API key"),
            (status_error(openai.NotFoundError, 404), TranscriptionConfigError, "gpt-transcribe"),
            (status_error(openai.RateLimitError, 429), TranscriptionServiceError, "rate limit"),
            (status_error(openai.BadRequestError, 400), TranscriptionServiceError, "HTTP 400"),
            (status_error(openai.InternalServerError, 503), TranscriptionServiceError, "HTTP 503"),
        ]
        for error, expected, message in cases:
            with self.subTest(error=type(error).__name__):
                transcriber = OpenAITranscriber(KEY_SETTINGS, client=fake_client(error=error))
                with self.assertRaisesRegex(expected, message) as raised:
                    transcriber.transcribe(speech_clip())
                self.assertNotIn("sk-test-secret", str(raised.exception))


class MockTranscriberTests(unittest.TestCase):
    def test_factory_uses_mock_without_key_and_never_fabricates_text(self):
        transcriber = create_transcriber(TranscriptionSettings())
        self.assertIsInstance(transcriber, MockTranscriber)
        result = transcriber.transcribe(speech_clip())
        self.assertEqual((result.status, result.text, result.simulated), ("simulated", "", True))
        self.assertIsNone(result.latency_seconds)

    def test_factory_with_key_requires_consent(self):
        with self.assertRaisesRegex(TranscriptionConfigError, "consent"):
            create_transcriber(TranscriptionSettings(api_key="sk-x"))

    def test_scripted_mock_still_reports_empty_audio(self):
        silent = AudioClip(np.zeros((16_000, 1), np.float32), 16_000)
        result = MockTranscriber("scripted").transcribe(silent)
        self.assertEqual((result.status, result.simulated), ("empty_audio", True))


class CliTests(unittest.TestCase):
    def run_cli(self, argv, inputs=("",), env=None):
        out, err = io.StringIO(), io.StringIO()
        with patch.dict(os.environ, env or {}, clear=True), patch(
            "config.dotenv_values", return_value={}
        ), patch("builtins.input", side_effect=list(inputs)), redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_live_without_key_labels_mock_result_and_shows_setup(self):
        with patch("scripts.test_transcription.AudioSession") as session:
            session.return_value.record.return_value = speech_clip()
            code, out, _ = self.run_cli(["live", "--input", "AirPods Microphone", "--seconds", "2"])
        self.assertEqual(code, 0)
        self.assertIn("SIMULATED RESULT", out)
        self.assertIn("OPENAI_API_KEY=", out)
        self.assertIn("[simulated]", out)

    def test_manual_live_cycle_prints_real_transcript(self):
        env = {"OPENAI_API_KEY": "sk-test-secret", "SECOND_VOICE_CLOUD_CONSENT": "yes"}
        with patch("scripts.test_transcription.AudioSession") as session, patch(
            "openai.OpenAI", return_value=fake_client("the, the cup")
        ):
            recording_threads = []

            def record_until(stop, max_seconds):
                # WASAPI streams failed to start from worker threads on the test PC.
                recording_threads.append(threading.current_thread())
                return speech_clip()

            session.return_value.record_until.side_effect = record_until
            code, out, _ = self.run_cli(["live", "--input", "AirPods Microphone"], inputs=("", ""), env=env)
        self.assertEqual(code, 0)
        self.assertEqual(recording_threads, [threading.main_thread()])
        self.assertIn('Transcript: "the, the cup"', out)
        self.assertIn("API latency", out)
        self.assertNotIn("SIMULATED", out)
        stop = session.return_value.record_until.call_args.args[0]
        self.assertTrue(stop.is_set())

    def test_key_without_consent_fails_before_recording(self):
        with patch("scripts.test_transcription.AudioSession") as session:
            code, _, err = self.run_cli(["live", "--input", "mic"], env={"OPENAI_API_KEY": "sk-x"})
        self.assertEqual(code, 1)
        self.assertIn("consent", err)
        session.assert_not_called()

    def test_timeout_is_reported_with_exit_code_1(self):
        env = {"OPENAI_API_KEY": "sk-test-secret"}
        error = openai.APITimeoutError(request=REQUEST)
        with TemporaryDirectory() as folder, patch("openai.OpenAI", return_value=fake_client(error=error)):
            path = Path(folder) / "clip.wav"
            sf.write(path, speech_clip().samples, 16_000, subtype="PCM_16")
            code, _, err = self.run_cli(["file", str(path), "--cloud-consent", "--timeout", "5"], env=env)
        self.assertEqual(code, 1)
        self.assertIn("within 5 s", err)

    def test_non_interactive_terminal_is_explained(self):
        with patch("scripts.test_transcription.AudioSession"):
            code, _, err = self.run_cli(["live", "--input", "mic"], inputs=[EOFError()])
        self.assertEqual(code, 1)
        self.assertIn("interactive terminal", err)
