import importlib.util
import unittest
from dataclasses import replace
from queue import Queue
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import sounddevice as sd

from ai.reconstruction import ReconstructionResult, Suggestion
from ai.transcription import Transcript
from audio.devices import Device, StreamFormat, WASAPI
from audio.session import _capture_until
from audio.wav import AudioClip
from core.workflow import CommunicationWorkflow, Decision, State
from interface.dashboard_runtime import _decide, airpods_status
from personalization.profile import Profile, ProfileError, ProfileStore, SpeechExample


class DashboardWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.audio, self.asr, self.reconstruction, self.synthesis = Mock(), Mock(), Mock(), Mock()
        self.now = 10
        clip = AudioClip(np.zeros((512, 1), dtype=np.float32), 16000)
        self.audio.record_until.return_value = clip
        self.asr.transcribe.return_value = Transcript("cof mi", "transcribed", "mock", "mock", "en", 1.0, 0.1)
        self.reconstruction.reconstruct.return_value = ReconstructionResult(
            original_transcript="cof mi", clarification_required=False, clarification_question=None,
            suggestions=tuple(Suggestion(id=uuid4(), proposed_sentence=text) for text in
                              ("Coffee with milk.", "Milk, please.")),
        )

        def synthesize(*args):
            self.now += 1.25
            return clip

        self.synthesis.synthesize.side_effect = synthesize
        self.workflow = CommunicationWorkflow(
            self.audio, self.asr, self.reconstruction, self.synthesis, clock=lambda: self.now,
            expose_details=True, timing_clock=lambda: self.now,
        )

    def test_snapshot_shows_real_text_and_processing_time_but_no_token_during_private_audio(self):
        during_preview = []
        self.audio.play_preview.side_effect = lambda *args: during_preview.append(self.workflow.view())
        self.assertTrue(self.workflow.start(1))
        self.assertEqual(during_preview[0].state, State.PRIVATE_PLAYBACK)
        self.assertIsNone(during_preview[0].confirmation)
        view = self.workflow.view()
        self.assertIs(view.state, State.AWAITING_CONFIRMATION)
        self.assertEqual(view.transcript, "cof mi")
        self.assertEqual(view.candidate, "Coffee with milk.")
        self.assertEqual(view.alternatives, ("Milk, please.",))
        self.assertEqual(view.processing_seconds, 1.25)
        self.audio._play_confirmed.assert_not_called()

    def test_dashboard_decisions_skip_stale_tokens_across_rejection_and_consume_only_once(self):
        self.workflow.start(1)
        first = self.workflow.pending_confirmation
        requests = Queue()
        requests.put((replace(first, attempt_id=uuid4()), Decision.CONFIRM))
        requests.put((first, Decision.REJECT))

        def second_preview(*args):
            self.audio._play_confirmed.assert_not_called()
            requests.put((first, Decision.CONFIRM))

        self.audio.play_preview.side_effect = second_preview
        original_decide = self.workflow.decide

        def submit(token, decision):
            accepted = original_decide(token, decision)
            if decision is Decision.REJECT:
                second = self.workflow.pending_confirmation
                requests.put((second, Decision.CONFIRM))
                requests.put((second, Decision.CONFIRM))
            return accepted

        self.workflow.decide = submit
        _decide(self.workflow, None, requests, Event())
        _decide(self.workflow, None, requests, Event())
        self.audio._play_confirmed.assert_called_once()
        self.assertEqual(self.workflow.view().candidate, "Milk, please.")

    def test_dashboard_stop_invalidates_pending_confirmation(self):
        stop = Event()
        self.workflow.start(1, stop)
        token = self.workflow.pending_confirmation
        requests = Queue()
        requests.put((token, Decision.CONFIRM))
        stop.set()
        _decide(self.workflow, None, requests, stop)
        self.audio._play_confirmed.assert_not_called()
        self.assertIsNone(self.workflow.view().confirmation)


class DeviceStatusTests(unittest.TestCase):
    def test_airpods_label_distinguishes_capture_and_output_routes(self):
        output = Device(1, "Headphones (AirPods Pro)", WASAPI, 0, 2, 48000)
        input_ = Device(2, "Headset (AirPods Pro)", WASAPI, 1, 0, 16000)
        legacy = replace(input_, host_api="MME")
        self.assertIn("input unavailable", airpods_status([output, legacy]))
        self.assertIn("input and output available", airpods_status([input_, output]))
        self.assertIn("unavailable", airpods_status([]))

    def test_manual_meter_reports_peak_from_microphone_samples(self):
        device = Device(1, "Microphone", WASAPI, 1, 0, 16000)
        destination = np.empty((4, 1), dtype=np.float32)
        samples = np.array([[0.1], [-0.45], [0.3], [0.0]], dtype=np.float32)
        levels = []
        with patch("audio.session.sd.InputStream") as make_stream:
            stream = make_stream.return_value
            stream.latency = 0

            def start():
                callbacks = make_stream.call_args.kwargs
                with self.assertRaises(sd.CallbackStop):
                    callbacks["callback"](samples, len(samples), None, Mock(input_overflow=False))
                callbacks["finished_callback"]()

            stream.start.side_effect = start
            self.assertEqual(_capture_until(device, StreamFormat(16000, 1), destination, Event(), levels.append), 4)
        self.assertEqual(len(levels), 1)
        self.assertAlmostEqual(levels[0], 0.45)
        np.testing.assert_array_equal(destination, samples)


class ProfileSaveTests(unittest.TestCase):
    def test_dashboard_save_refuses_to_overwrite_new_learning(self):
        with TemporaryDirectory() as directory:
            store = ProfileStore(Path(directory) / "profile.json")
            store.initialize()
            store.authorize(True, learn=True)
            loaded = store.read()
            store.remember("cof mi", "Coffee with milk.", "en")
            with self.assertRaisesRegex(ProfileError, "Reload"):
                store.save(loaded.model_copy(update={"names": ("Mira",)}), expected=loaded)
            self.assertEqual(len(store.read().confirmed_examples), 1)


@unittest.skipUnless(importlib.util.find_spec("customtkinter"), "Dashboard extra is optional.")
class ProfileEditorTests(unittest.TestCase):
    def test_mapping_editor_round_trips_multiline_text_delimiters_and_language(self):
        from interface.dashboard import mapping_lines, parse_mappings

        entry = SpeechExample(transcript="cof\nmi → cafe", sentence="Coffee | tea\\milk", language="en")
        profile = Profile(confirmed_examples=(entry,))
        self.assertEqual(parse_mappings(mapping_lines(profile)), [entry.model_dump()])
