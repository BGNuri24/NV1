import io
import unittest
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
import sounddevice as sd

from ai.reconstruction import ReconstructionResult, Suggestion
from ai.transcription import Transcript
from audio.devices import WASAPI, Device, StreamFormat
from audio.errors import AudioCancelled, AudioStreamError
from audio.session import AudioSession
from audio.speaker import WINDOW_BLOCKS, SpeakerFilter, enroll_voice
from audio.vad import MODEL_FRAME, MODEL_RATE, EnergyVad, Utterance
from audio.wav import AudioClip
from config import AudioSettings, ListeningSettings
from core.workflow import CommunicationWorkflow, Decision, State
from interface.gesture_controls import GestureDecision
from interface.terminal import _run


QUIET = np.zeros(MODEL_FRAME, dtype=np.float32)
VOICE = np.full(MODEL_FRAME, 0.01, dtype=np.float32)


class SegmentationTests(unittest.TestCase):
    def setUp(self):
        self.settings = ListeningSettings()
        self.utterance = Utterance(self.settings, MODEL_RATE, MODEL_FRAME)

    def push(self, block, speech, count):
        result = None
        for _ in range(count):
            result = self.utterance.push(block, speech)
        return result

    def test_steady_silence_and_short_spikes_keep_only_bounded_history(self):
        for _ in range(10):
            self.push(QUIET, False, 100)
            self.push(VOICE, True, 1)
        self.assertFalse(self.utterance.recording)
        self.assertLessEqual(len(self.utterance.history) * MODEL_FRAME / MODEL_RATE, 1)

    def test_preserves_pre_roll_and_gap_inside_fragmented_sentence(self):
        self.push(QUIET, False, 20)
        self.push(VOICE, True, 3)
        self.assertFalse(self.utterance.recording)
        self.push(QUIET, False, 3)
        self.push(VOICE, True, 3)
        self.assertTrue(self.utterance.recording)
        self.assertIsNone(self.push(QUIET, False, 58))  # Almost two seconds within the sentence.
        self.push(VOICE, True, 6)
        clip = self.push(QUIET, False, self.utterance.silence)
        expected = np.concatenate([QUIET] * self.utterance.pre_roll + [VOICE] * 3 +
                                  [QUIET] * 3 + [VOICE] * 3 + [QUIET] * 58 +
                                  [VOICE] * 6 + [QUIET] * self.utterance.tail)
        np.testing.assert_array_equal(clip.samples[:, 0], expected)

    def test_continuous_speech_stops_at_exact_limit(self):
        self.utterance = Utterance(replace(self.settings, max_seconds=1), MODEL_RATE, MODEL_FRAME)
        self.push(QUIET, False, 18)
        for _ in range(40):
            clip = self.utterance.push(VOICE, True)
            if clip:
                break
        self.assertEqual(clip.duration, 1)

    def test_early_phrase_uses_the_exact_same_samples_as_its_pause_snapshot(self):
        self.push(VOICE, True, 30)
        captured = {}
        clip = None

        def ready(frames, snapshot):
            if frames not in captured:
                captured[frames] = snapshot()
            return True

        for _ in range(self.utterance.early_silence - 1):
            self.assertIsNone(self.utterance.push(QUIET, False, ready))
        clip = self.utterance.push(QUIET, False, ready)
        self.assertLess(self.utterance.quiet, self.utterance.silence)
        np.testing.assert_array_equal(clip.samples, captured[len(clip.samples)].samples)

    def test_slow_talker_keeps_the_full_pause_after_a_long_internal_gap(self):
        self.push(VOICE, True, 24)
        self.push(QUIET, False, self.utterance.silence - 2)
        self.push(VOICE, True, 24)
        for _ in range(self.utterance.silence - 1):
            self.assertIsNone(self.utterance.push(QUIET, False, lambda *_: True))
        self.assertIsNotNone(self.utterance.push(QUIET, False, lambda *_: True))

    def test_fallback_calibrates_to_steady_noise_and_gain_can_help_weak_speech(self):
        detector = EnergyVad(0.003)
        fan = np.full_like(QUIET, 0.005)
        self.assertFalse(any(detector.is_speech(fan, MODEL_RATE, recording=False) for _ in range(30)))
        detector.reset()
        for _ in range(13):
            detector.is_speech(QUIET, MODEL_RATE, recording=False)
        weak = VOICE * 0.2
        self.assertFalse(detector.is_speech(weak, MODEL_RATE, recording=False))
        self.assertTrue(detector.is_speech(weak * 2, MODEL_RATE, recording=False))

    def test_invalid_automatic_settings_are_rejected(self):
        for options in ({"gain": 0}, {"silence_seconds": float("nan")}, {"max_seconds": 31},
                        {"max_seconds": 1, "pre_roll_seconds": 2}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                ListeningSettings(**options)


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.audio = AudioSession(AudioSettings(microphone="AirPods mic", settle_seconds=0))
        self.mic = Device(4, "AirPods mic", WASAPI, 1, 0, MODEL_RATE)
        self.detector = Mock()
        self.settings = ListeningSettings(silence_seconds=0.4)

    def test_one_capture_returns_the_lead_in_and_closes_before_processing(self):
        audio_blocks = iter([QUIET] * 6 + [VOICE] * 6 + [QUIET] * 14)
        onset = Mock()
        with patch.object(self.audio, "microphone", return_value=self.mic), patch(
            "audio.session.negotiate_format", return_value=StreamFormat(MODEL_RATE, 1),
        ), patch("audio.session.sd.InputStream") as stream:
            def send_block():
                block = next(audio_blocks, None)
                if block is not None:
                    callback = stream.call_args.kwargs["callback"]
                    callback(block[:, None], MODEL_FRAME, None, Mock(input_overflow=False))

            def classify(samples, rate, *, recording):
                send_block()
                return bool(samples.any())

            stream.return_value.start.side_effect = send_block
            self.detector.is_speech.side_effect = classify
            clip = self.audio.listen_for_speech(Event(), self.detector, self.settings, onset)
        self.detector.reset.assert_called_once()
        onset.assert_called_once()
        stream.return_value.abort.assert_called_once()
        stream.return_value.close.assert_called_once()
        np.testing.assert_array_equal(clip.samples[:, 0], np.concatenate([QUIET] * 6 + [VOICE] * 6 + [QUIET] * 6))

    def test_stream_closes_and_discards_data_when_capture_is_cancelled(self):
        stop = Event()
        with patch.object(self.audio, "microphone", return_value=self.mic), patch(
            "audio.session.negotiate_format", return_value=StreamFormat(MODEL_RATE, 1),
        ), patch("audio.session.sd.InputStream") as stream:
            stream.return_value.start.side_effect = stop.set
            with self.assertRaises(AudioCancelled):
                self.audio.listen_for_speech(stop, self.detector, self.settings, Mock())
        self.detector.is_speech.assert_not_called()
        stream.return_value.abort.assert_called_once()
        stream.return_value.close.assert_called_once()

    def test_background_speech_does_not_start_or_extend_a_focused_capture(self):
        background = np.full_like(VOICE, 0.04)
        audio_blocks = iter([background] * WINDOW_BLOCKS + [VOICE] * WINDOW_BLOCKS + [background] * WINDOW_BLOCKS)
        reference = np.array([1.0, 0.0], dtype=np.float32)
        embed = Mock(side_effect=lambda samples, rate: reference if samples.mean() < 0.02 else reference[::-1])
        focus = SpeakerFilter(reference, embed)
        audio = AudioSession(self.audio.settings, speaker_filter=focus)
        onset, heard = Mock(), Mock()
        with patch.object(audio, "microphone", return_value=self.mic), patch(
            "audio.session.negotiate_format", return_value=StreamFormat(MODEL_RATE, 1),
        ), patch("audio.session.sd.InputStream") as stream:
            def send_block():
                block = next(audio_blocks, None)
                if block is not None:
                    stream.call_args.kwargs["callback"](
                        block[:, None], MODEL_FRAME, None, Mock(input_overflow=False),
                    )

            def classify(samples, rate, *, recording):
                send_block()
                return True  # Both speakers register as speech in the ordinary detector.

            stream.return_value.start.side_effect = send_block
            self.detector.is_speech.side_effect = classify
            clip = audio.listen_for_speech(Event(), self.detector, self.settings, onset, on_voiced=heard)
        onset.assert_called_once()
        self.assertEqual(heard.call_count, WINDOW_BLOCKS - 4)
        self.assertEqual(embed.call_count, 3)
        self.assertFalse(focus.pending)
        self.assertFalse(np.any(clip.samples > VOICE[0]))
        self.assertEqual(np.count_nonzero(clip.samples), WINDOW_BLOCKS * MODEL_FRAME)
        stream.return_value.close.assert_called_once()

    def test_enrolling_in_silence_leaves_no_reference(self):
        clip = AudioClip(np.tile(QUIET, 100)[:, None], MODEL_RATE)
        self.detector.is_speech.return_value = False
        embed = Mock()
        with self.assertRaisesRegex(AudioStreamError, "Too little speech"):
            enroll_voice(clip, self.detector, embed)
        embed.assert_not_called()

    def test_overflow_reports_device_failure_without_emitting_a_clip(self):
        stop = Event()
        onset = Mock()
        with patch.object(self.audio, "microphone", return_value=self.mic), patch(
            "audio.session.negotiate_format", return_value=StreamFormat(MODEL_RATE, 1),
        ), patch("audio.session.sd.InputStream") as stream:
            def overflow():
                callback = stream.call_args.kwargs["callback"]
                with self.assertRaises(sd.CallbackAbort):
                    callback(QUIET[:, None], MODEL_FRAME, None, Mock(input_overflow=True))
                stream.call_args.kwargs["finished_callback"]()

            stream.return_value.start.side_effect = overflow
            with self.assertRaisesRegex(AudioStreamError, "dropped"):
                self.audio.listen_for_speech(stop, self.detector, self.settings, onset)
        onset.assert_not_called()
        stream.return_value.close.assert_called_once()


class AutomaticWorkflowTests(unittest.TestCase):
    def test_activated_session_runs_multiple_gesture_turns_without_listening_during_playback(self):
        audio, asr, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        synthesis.synthesize.return_value = AudioClip(VOICE[:, None], MODEL_RATE)
        asr.transcribe.return_value = Transcript("test", "transcribed", "test", "test", "en", 1, 0.1)
        reconstruction.reconstruct.side_effect = lambda request: ReconstructionResult(
            original_transcript=request.original_transcript, clarification_required=False,
            clarification_question=None, suggestions=(Suggestion(id=uuid4(), proposed_sentence="One."),),
        )
        workflow = CommunicationWorkflow(audio, asr, reconstruction, synthesis)
        keyboard = Mock()
        keyboard.during_operation.side_effect = lambda stop: nullcontext()
        detector = Mock()
        stages = []

        def listen(stop, _detector, _settings, onset):
            self.assertIs(workflow.state, State.LISTENING)
            stages.append("open mic")
            if audio.listen_for_speech.call_count == 3:
                stop.set()
                raise AudioCancelled("Stopped")
            onset()
            self.assertIs(workflow.state, State.RECORDING)
            stages.append("close mic")
            return AudioClip(VOICE[:, None], MODEL_RATE)

        audio.listen_for_speech.side_effect = listen
        audio.play_preview.side_effect = lambda *args: stages.append("private")
        audio._play_confirmed.side_effect = lambda *args: stages.append("public")
        commands = iter(("a", Decision.CONFIRM, Decision.REJECT, "q"))

        def command(*args, **kwargs):
            choice = next(commands)
            if choice in ("a", "q"):
                if choice == "a":
                    audio.listen_for_speech.assert_not_called()
                return choice
            self.assertIs(workflow.state, State.AWAITING_CONFIRMATION)
            stages.append("decision")
            return GestureDecision(workflow.pending_confirmation, choice, monotonic())

        keyboard.read_command.side_effect = command
        with redirect_stdout(io.StringIO()) as display:
            self.assertEqual(_run(
                workflow, keyboard, 1, listening=ListeningSettings(resume_delay_seconds=0.25),
                make_detector=lambda: detector,
            ), 0)
        self.assertEqual(stages, [
            "open mic", "close mic", "private", "decision", "public",
            "open mic", "close mic", "private", "decision", "open mic",
        ])
        self.assertEqual(asr.transcribe.call_count, 2)
        audio.record_until.assert_not_called()
        self.assertIs(workflow.state, State.IDLE)
        self.assertIn("Listening stopped. Microphone off.", display.getvalue())

    def test_stopping_at_decision_discards_candidate_and_prevents_reopen(self):
        audio, asr, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        clip = AudioClip(VOICE[:, None], MODEL_RATE)
        asr.transcribe.return_value = Transcript("test", "transcribed", "test", "test", "en", 1, 0.1)
        reconstruction.reconstruct.return_value = ReconstructionResult(
            original_transcript="test", clarification_required=False, clarification_question=None,
            suggestions=(Suggestion(id=uuid4(), proposed_sentence="One."),),
        )
        synthesis.synthesize.return_value = clip

        def listen(stop, detector, settings, onset):
            onset()
            return clip

        audio.listen_for_speech.side_effect = listen
        workflow = CommunicationWorkflow(audio, asr, reconstruction, synthesis)
        keyboard = Mock()
        keyboard.during_operation.side_effect = lambda stop: nullcontext()
        keyboard.read_command.side_effect = ("a", "\x1b", "q")
        with redirect_stdout(io.StringIO()):
            self.assertEqual(_run(workflow, keyboard, 1, make_detector=Mock()), 0)
        self.assertIsNone(workflow.pending_confirmation)
        audio.listen_for_speech.assert_called_once()
        audio._play_confirmed.assert_not_called()
