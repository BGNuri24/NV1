import os
import traceback
import unittest
from threading import Event
from unittest.mock import Mock, patch

import httpx2
import numpy as np
import openai
import sounddevice as sd

from ai.reconstruction import OpenAIReconstructor, preserves_literal_details
from ai.transcription import OpenAITranscriber, TranscriptionServiceError
from audio.devices import WASAPI, Device, StreamFormat
from audio.errors import AudioStreamError
from audio.session import _capture_until
from audio.wav import AudioClip
from config import GestureSettings, ListeningSettings, ReconstructionSettings, TranscriptionSettings
from core.workflow import CommunicationWorkflow, State
from vision.camera import CameraError, LocalCamera


class CameraLifecycleAuditTests(unittest.TestCase):
    def test_rearm_long_running_camera_gets_a_fresh_first_frame_deadline(self):
        camera = LocalCamera(GestureSettings(0))
        camera.started = 1  # Camera was opened well before the second preview.
        with patch("vision.camera.monotonic", side_effect=[10.0, 30.0, 30.03, 35.01]):
            camera.collect(True)
            camera.collect(False)
            camera.collect(True)
            self.assertIsNone(camera.read(30.0))
            with self.assertRaisesRegex(CameraError, "webcam frames"):
                camera.read(30.0)

    def test_camera_disconnection_overrides_any_stale_frame(self):
        camera = LocalCamera(GestureSettings(0))
        camera.latest = (20.0, np.zeros((2, 2, 3), dtype=np.uint8))
        camera.failure = "The webcam stopped delivering frames."
        with self.assertRaisesRegex(CameraError, "stopped"):
            camera.read(19.9)


class CaptureAuditTests(unittest.TestCase):
    device = Device(1, "AirPods Microphone", WASAPI, 1, 0, 16000)
    stream_format = StreamFormat(16000, 1)

    def test_pre_cancel_does_not_construct_an_input_stream(self):
        stop = Event()
        stop.set()
        with patch("audio.session.sd.InputStream") as create:
            with self.assertRaisesRegex(AudioStreamError, "before any audio"):
                _capture_until(self.device, self.stream_format, np.empty((4, 1), np.float32), stop)
        create.assert_not_called()

    def test_disconnection_after_some_frames_never_returns_a_partial_recording(self):
        with patch("audio.session.sd.InputStream") as create:
            stream = create.return_value
            stream.latency = 0

            def disconnect():
                callbacks = create.call_args.kwargs
                callbacks["callback"](np.zeros((2, 1), np.float32), 2, None, sd.CallbackFlags())
                callbacks["finished_callback"]()

            stream.start.side_effect = disconnect
            with self.assertRaisesRegex(AudioStreamError, "before all frames"):
                _capture_until(self.device, self.stream_format, np.empty((4, 1), np.float32), Event())
            stream.close.assert_called_once()

    def test_missing_speech_onset_transition_blocks_transcription_and_playback(self):
        audio, asr, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        audio.listen_for_speech.return_value = AudioClip(np.ones((512, 1), np.float32), 16000)
        workflow = CommunicationWorkflow(audio, asr, reconstruction, synthesis)
        workflow.start_listening(Mock(), ListeningSettings(), Event())
        self.assertIs(workflow.state, State.ERROR)
        self.assertIsNone(workflow.pending_confirmation)
        asr.transcribe.assert_not_called()
        audio._play_confirmed.assert_not_called()


class InterpretationAuditTests(unittest.TestCase):
    def test_swapped_and_dropped_repeated_quantities_are_detected(self):
        self.assertFalse(preserves_literal_details("Bring 2 cups and 3 plates.", "Bring 3 cups and 2 plates.", "en"))
        self.assertFalse(preserves_literal_details("Bring 2 cups and 2 plates.", "Bring 2 cups and plates.", "en"))
        self.assertTrue(preserves_literal_details("bring 2 cups at 3", "Please bring 2 cups at 3.", "en"))

    def test_loss_of_one_of_two_negations_is_detected(self):
        self.assertFalse(preserves_literal_details(
            "I don't want tea and I don't want coffee.", "I don't want tea and I want coffee.", "en",
        ))


class ProviderAuditTests(unittest.TestCase):
    def test_default_cloud_adapters_ignore_environment_base_url_override(self):
        with patch.dict(os.environ, {"OPENAI_BASE_URL": "https://example.invalid/v1"}):
            asr = OpenAITranscriber(TranscriptionSettings(api_key="test", cloud_consent=True))
            reconstruction = OpenAIReconstructor(ReconstructionSettings(api_key="test", cloud_consent=True))
        for adapter in (asr, reconstruction):
            try:
                self.assertEqual(adapter._client.base_url.host, "api.openai.com")
            finally:
                adapter._client.close()

    def test_reflected_bad_request_response_is_removed_from_error_and_traceback(self):
        marker = "PRIVATE_TRANSCRIPT_OR_KEY_VALUE"
        with openai.OpenAI(
            api_key="test", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(
                lambda request: httpx2.Response(400, json={"error": {"message": marker}}),
            )),
        ) as client:
            adapter = OpenAITranscriber(TranscriptionSettings(api_key="test", cloud_consent=True), client=client)
            try:
                adapter.transcribe(AudioClip(np.full((8000, 1), 0.1, np.float32), 16000))
            except TranscriptionServiceError as exc:
                self.assertIn("HTTP 400", str(exc))
                self.assertNotIn(marker, traceback.format_exc())
            else:
                self.fail("Bad request was unexpectedly accepted")

    def test_network_failure_stays_locked_and_recovery_requires_a_new_preview(self):
        audio = Mock()
        reconstruction, synthesis = Mock(), Mock()
        clip = AudioClip(np.full((8000, 1), 0.1, np.float32), 16000)
        audio.record_until.return_value = clip

        def unreachable(request):
            raise httpx2.ConnectError("server unreachable", request=request)

        with openai.OpenAI(
            api_key="test", max_retries=0,
            http_client=httpx2.Client(transport=httpx2.MockTransport(unreachable)),
        ) as client:
            workflow = CommunicationWorkflow(
                audio, OpenAITranscriber(TranscriptionSettings(api_key="test", cloud_consent=True), client=client),
                reconstruction, synthesis,
            )
            self.assertTrue(workflow.start(1))
            self.assertIs(workflow.state, State.ERROR)
            self.assertIsNone(workflow.pending_confirmation)
            self.assertFalse(workflow.start(1))
            workflow.acknowledge()
        self.assertIs(workflow.state, State.IDLE)
        reconstruction.reconstruct.assert_not_called()
        synthesis.synthesize.assert_not_called()
        audio._play_confirmed.assert_not_called()

    def test_empty_recording_and_cancelled_start_make_no_cloud_requests(self):
        audio, client, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        audio.record_until.return_value = AudioClip(np.zeros((8000, 1), np.float32), 16000)
        workflow = CommunicationWorkflow(
            audio, OpenAITranscriber(TranscriptionSettings(api_key="test", cloud_consent=True), client),
            reconstruction, synthesis,
        )
        stop = Event()
        stop.set()
        workflow.start(1, stop)
        audio.record_until.assert_not_called()
        workflow.start(1)
        self.assertIs(workflow.state, State.CLARIFICATION_REQUIRED)
        client.audio.transcriptions.create.assert_not_called()
        audio._play_confirmed.assert_not_called()
