import io
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from ai.reconstruction import ReconstructionResult, Suggestion
from ai.synthesis import SynthesisError
from ai.transcription import Transcript
from audio.devices import WASAPI, Device, StreamFormat
from audio.errors import AudioCancelled, AudioDeviceError, AudioFormatError, AudioStreamError
from audio.session import AudioSession, PlaybackRoutes
from audio.wav import AudioClip
from config import AudioSettings
from core.workflow import CommunicationWorkflow, Confirmation, Decision, State
from interface.terminal import _run


AIRPODS = Device(3, "AirPods Headphones", WASAPI, 0, 2, 48000)
SPEAKERS = Device(4, "Computer Speakers", WASAPI, 0, 2, 48000)
ROUTES = PlaybackRoutes(AIRPODS, SPEAKERS)
CLIP = AudioClip(np.full((100, 1), 0.1, dtype=np.float32), 24000)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.audio = Mock(spec=AudioSession)
        self.audio.output_routes.return_value = ROUTES
        self.audio.record_until.return_value = CLIP
        self.transcriber = Mock()
        self.transcriber.transcribe.return_value = Transcript(
            "bring tha", "transcribed", "openai", "asr", "en", 1, 0.1,
        )
        self.reconstructor = Mock()
        self.suggestions = tuple(Suggestion(id=uuid4(), proposed_sentence=text) for text in (
            "Bring the bag.", "Bring the box.",
        ))
        self.reconstructor.reconstruct.return_value = ReconstructionResult(
            original_transcript="bring tha",
            suggestions=self.suggestions,
            clarification_required=True,
            clarification_question="Which item did you mean?",
        )
        self.synthesizer = Mock()
        self.synthesizer.synthesize.return_value = CLIP
        self.now = 100.0
        self.workflow = CommunicationWorkflow(
            self.audio, self.transcriber, self.reconstructor, self.synthesizer, clock=lambda: self.now,
        )

    def test_first_streamed_option_can_be_confirmed_while_alternatives_are_pending(self):
        stopped = Event()
        result = self.reconstructor.reconstruct.return_value

        def stream(_utterance, stop):
            yield result.model_copy(update={"suggestions": self.suggestions[:1]})
            if stop.wait(2):
                stopped.set()

        workflow = CommunicationWorkflow(
            self.audio, self.transcriber, self.reconstructor, self.synthesizer, stream_options=stream,
        )
        self.assertTrue(workflow.start(1))
        token = workflow.pending_confirmation
        self.assertEqual(token.candidate_id, self.suggestions[0].id)
        self.audio._play_confirmed.assert_not_called()
        self.assertTrue(workflow.decide(token, Decision.CONFIRM))
        self.assertTrue(stopped.wait(1))
        self.assertIs(self.audio._play_confirmed.call_args.args[1], self.audio.play_preview.call_args.args[1])
        self.reconstructor.reconstruct.assert_not_called()

    def test_shake_waits_for_next_streamed_option_without_waiting_for_last_option(self):
        second = Event()
        result = self.reconstructor.reconstruct.return_value

        def stream(_utterance, stop):
            yield result.model_copy(update={"suggestions": self.suggestions[:1]})
            if second.wait(2):
                # Adapters may assign fresh IDs to their ranked snapshots.
                changed = self.suggestions[0].model_copy(update={"id": uuid4()})
                yield result.model_copy(update={"suggestions": (changed, self.suggestions[1])})
            stop.wait(3)

        workflow = CommunicationWorkflow(
            self.audio, self.transcriber, self.reconstructor, self.synthesizer, stream_options=stream,
        )
        self.assertTrue(workflow.start(1))
        first_token = workflow.pending_confirmation
        with ThreadPoolExecutor(max_workers=1) as pool:
            rejecting = pool.submit(workflow.decide, first_token, Decision.REJECT)
            second.set()
            self.assertTrue(rejecting.result(timeout=1))
        new_token = workflow.pending_confirmation
        self.assertEqual(new_token.candidate_id, self.suggestions[1].id)
        self.assertFalse(workflow.decide(first_token, Decision.CONFIRM))
        self.audio._play_confirmed.assert_not_called()
        self.assertTrue(workflow.decide(new_token, Decision.CONFIRM))
        self.audio._play_confirmed.assert_called_once()

    def test_full_pipeline_requires_valid_confirmation_and_reuses_preview_audio(self):
        states = []
        invalid_confirmation = Confirmation(uuid4(), self.suggestions[0].id, 130)

        def observe(state_value, return_value=None):
            def operation(*args):
                self.assertIs(self.workflow.state, state_value)
                states.append(state_value)
                self.assertIsNone(self.workflow.pending_confirmation)
                self.assertFalse(self.workflow.decide(invalid_confirmation, Decision.CONFIRM))
                self.assertFalse(self.workflow.start(1))
                return return_value
            return operation

        self.audio.record_until.side_effect = observe(State.RECORDING, CLIP)
        self.transcriber.transcribe.side_effect = observe(State.TRANSCRIBING, self.transcriber.transcribe.return_value)
        self.reconstructor.reconstruct.side_effect = observe(
            State.RECONSTRUCTING, self.reconstructor.reconstruct.return_value,
        )
        self.synthesizer.synthesize.side_effect = observe(State.GENERATING_AUDIO, CLIP)
        self.audio.play_preview.side_effect = observe(State.PRIVATE_PLAYBACK)
        self.assertFalse(self.workflow.decide(invalid_confirmation, Decision.CONFIRM))
        self.assertTrue(self.workflow.start(1))
        self.assertEqual(states, [
            State.RECORDING, State.TRANSCRIBING, State.RECONSTRUCTING, State.GENERATING_AUDIO, State.PRIVATE_PLAYBACK,
        ])
        self.assertIs(self.workflow.state, State.AWAITING_CONFIRMATION)
        pending = self.workflow.pending_confirmation
        self.assertEqual(pending.candidate_id, self.suggestions[0].id)
        self.assertFalse(self.workflow.decide(replace(pending, candidate_id=uuid4()), Decision.CONFIRM))
        self.assertFalse(self.workflow.decide(replace(pending, attempt_id=uuid4()), Decision.CONFIRM))
        self.assertFalse(self.workflow.decide(pending, "confirm"))
        self.audio._play_confirmed.assert_not_called()
        self.assertFalse(self.workflow.start(1))

        def public_play(routes, clip, stop):
            self.assertIs(self.workflow.state, State.PUBLIC_PLAYBACK)
            self.assertFalse(self.workflow.decide(pending, Decision.CONFIRM))
            self.assertFalse(self.workflow.start(1))
            self.assertIs(clip, self.audio.play_preview.call_args.args[1])
            self.assertFalse(clip.samples.flags.writeable)
            self.assertIs(routes, ROUTES)
            self.assertFalse(stop.is_set())

        self.audio._play_confirmed.side_effect = public_play
        self.assertTrue(self.workflow.decide(pending, Decision.CONFIRM))
        self.assertFalse(self.workflow.decide(pending, Decision.CONFIRM))
        self.assertIs(self.workflow.state, State.IDLE)
        self.audio._play_confirmed.assert_called_once()
        self.synthesizer.synthesize.assert_called_once()
        self.audio.record_until.assert_called_once()

    def test_rejection_replaces_preview_and_invalidates_old_confirmation(self):
        self.workflow.start(1)
        first = self.workflow.pending_confirmation
        self.assertTrue(self.workflow.decide(first, Decision.REJECT))
        second = self.workflow.pending_confirmation
        self.assertEqual(first.attempt_id, second.attempt_id)
        self.assertNotEqual(first.candidate_id, second.candidate_id)
        self.assertFalse(self.workflow.decide(first, Decision.CONFIRM))
        self.audio._play_confirmed.assert_not_called()
        self.assertEqual(
            [call.args[0] for call in self.synthesizer.synthesize.call_args_list],
            [suggestion.proposed_sentence for suggestion in self.suggestions],
        )
        self.assertTrue(self.workflow.decide(second, Decision.CONFIRM))
        self.assertIs(self.audio._play_confirmed.call_args.args[1], self.audio.play_preview.call_args.args[1])

    def test_rejecting_all_suggestions_requests_clarification_and_returns_idle(self):
        self.workflow.start(1)
        for _ in self.suggestions:
            self.workflow.decide(self.workflow.pending_confirmation, Decision.REJECT)
        self.assertIs(self.workflow.state, State.CLARIFICATION_REQUIRED)
        self.assertEqual(self.workflow.message, "Which item did you mean?")
        self.assertIsNone(self.workflow.pending_confirmation)
        self.audio._play_confirmed.assert_not_called()
        self.workflow.acknowledge()
        self.assertIs(self.workflow.state, State.IDLE)

    def test_replay_issues_new_confirmation_even_when_candidate_and_clock_are_unchanged(self):
        self.workflow.start(1)
        first = self.workflow.pending_confirmation
        original_clip = self.audio.play_preview.call_args.args[1]
        self.assertFalse(self.workflow.select_option(first, 2))
        self.assertTrue(self.workflow.select_option(first, 0))
        second = self.workflow.pending_confirmation
        self.assertEqual(first.candidate_id, second.candidate_id)
        self.assertEqual(first.expires_at, second.expires_at)
        self.assertNotEqual(first.preview_id, second.preview_id)
        self.assertFalse(self.workflow.decide(first, Decision.CONFIRM))
        self.assertIs(self.audio.play_preview.call_args.args[1], original_clip)
        self.synthesizer.synthesize.assert_called_once()
        self.audio._play_confirmed.assert_not_called()
        self.assertTrue(self.workflow.decide(second, Decision.CONFIRM))
        self.audio._play_confirmed.assert_called_once()

    def test_expired_and_cancelled_confirmation_cannot_be_reused_for_later_attempt(self):
        self.workflow.start(1)
        expired = self.workflow.pending_confirmation
        self.now = expired.expires_at
        self.assertFalse(self.workflow.decide(expired, Decision.CONFIRM))
        self.assertIs(self.workflow.state, State.IDLE)
        self.workflow.start(1)
        next_pending = self.workflow.pending_confirmation
        self.assertFalse(self.workflow.cancel(expired.attempt_id))
        self.assertFalse(self.workflow.decide(expired, Decision.CONFIRM))
        self.assertTrue(self.workflow.cancel(next_pending.attempt_id))
        self.assertFalse(self.workflow.decide(next_pending, Decision.CONFIRM))
        self.assertIs(self.workflow.state, State.IDLE)
        self.audio._play_confirmed.assert_not_called()

    def test_private_error_and_missing_device_keep_public_output_locked(self):
        failures = (
            (self.audio.output_routes, AudioDeviceError("Private endpoint missing.")),
            (self.audio.record_until, AudioDeviceError("Microphone missing.")),
            (self.audio.play_preview, AudioStreamError("AirPods disconnected mid-preview.")),
        )
        for operation, failure in failures:
            with self.subTest(failure=failure):
                operation.side_effect = failure
                self.workflow.start(1)
                self.assertIs(self.workflow.state, State.ERROR)
                self.assertEqual(self.workflow.message, str(failure))
                self.assertIsNone(self.workflow.pending_confirmation)
                self.assertFalse(self.workflow.decide(Confirmation(uuid4(), uuid4(), 130), Decision.CONFIRM))
                self.audio._play_confirmed.assert_not_called()
                operation.side_effect = None
                self.workflow.acknowledge()

    def test_public_playback_error_consumes_confirmation_and_allows_new_attempt(self):
        self.audio._play_confirmed.side_effect = AudioStreamError("Speaker disconnected.")
        self.workflow.start(1)
        pending = self.workflow.pending_confirmation
        self.assertTrue(self.workflow.decide(pending, Decision.CONFIRM))
        self.assertIs(self.workflow.state, State.ERROR)
        self.assertFalse(self.workflow.decide(pending, Decision.CONFIRM))
        self.audio._play_confirmed.assert_called_once()
        self.workflow.acknowledge()
        self.assertTrue(self.workflow.start(1))
        self.assertNotEqual(self.workflow.pending_confirmation.attempt_id, pending.attempt_id)

    def test_cancel_public_playback_during_delivery_and_discard_the_confirmation(self):
        self.workflow.start(1)
        pending = self.workflow.pending_confirmation

        def cancel_delivery(routes, clip, stop):
            self.assertTrue(self.workflow.cancel(pending.attempt_id))
            self.assertTrue(stop.is_set())
            raise AudioCancelled("Playback cancelled.")

        self.audio._play_confirmed.side_effect = cancel_delivery
        self.assertTrue(self.workflow.decide(pending, Decision.CONFIRM))
        self.assertEqual(self.workflow.message, "Cancelled.")
        self.assertIs(self.workflow.state, State.IDLE)
        self.assertFalse(self.workflow.decide(pending, Decision.CONFIRM))
        self.audio._play_confirmed.assert_called_once()

    def test_cancelled_recording_never_uploads_audio(self):
        stop = Event()

        def record(cancel, seconds):
            cancel.set()
            return CLIP

        self.audio.record_until.side_effect = record
        self.workflow.start(1, stop)
        self.assertIs(self.workflow.state, State.IDLE)
        self.transcriber.transcribe.assert_not_called()
        self.audio._play_confirmed.assert_not_called()

    def test_cancellation_discards_results_from_each_busy_stage(self):
        stages = (self.transcriber.transcribe, self.reconstructor.reconstruct,
                  self.synthesizer.synthesize, self.audio.play_preview)
        for operation in stages:
            with self.subTest(operation=operation):
                stop = Event()

                def cancel_then_return(*args):
                    stop.set()
                    return operation.return_value

                operation.side_effect = cancel_then_return
                self.workflow.start(1, stop)
                operation.side_effect = None
                self.assertIs(self.workflow.state, State.IDLE)
                self.assertIsNone(self.workflow.pending_confirmation)
                self.audio._play_confirmed.assert_not_called()

    def test_synthesis_error_and_missing_transcript_never_play(self):
        self.synthesizer.synthesize.side_effect = SynthesisError("No complete clip.")
        self.workflow.start(1)
        self.assertIs(self.workflow.state, State.ERROR)
        self.audio.play_preview.assert_not_called()
        self.workflow.acknowledge()
        self.reconstructor.reset_mock()
        self.transcriber.transcribe.return_value = replace(
            self.transcriber.transcribe.return_value, text="", status="empty_audio",
        )
        self.workflow.start(1)
        self.assertIs(self.workflow.state, State.CLARIFICATION_REQUIRED)
        self.reconstructor.reconstruct.assert_not_called()
        self.audio._play_confirmed.assert_not_called()

    def test_keyboard_rejects_stale_commands_and_applies_current_code_only(self):
        keyboard = Mock()
        keyboard.read_command.side_effect = ["", "y 2", "n 1", "y 1", "y 2", "q"]
        keyboard.during_operation.side_effect = lambda event: nullcontext()
        with redirect_stdout(io.StringIO()) as output:
            self.assertEqual(_run(self.workflow, keyboard, 1), 0)
        self.audio._play_confirmed.assert_called_once()
        self.assertEqual(self.audio.play_preview.call_count, 2)
        self.assertEqual(output.getvalue().count("Use the code shown for this preview"), 2)


class PlaybackTests(unittest.TestCase):
    def setUp(self):
        self.audio = AudioSession(AudioSettings(private_output=AIRPODS.name, public_output=SPEAKERS.name))

    def test_each_route_is_explicit_and_a_changed_private_route_blocks_delivery(self):
        stop = Event()
        with patch.object(self.audio, "output_routes", return_value=ROUTES) as resolve, \
                patch("audio.session.negotiate_format") as probe, \
                patch.object(self.audio, "_play") as play:
            self.audio.play_preview(ROUTES, CLIP, stop)
            self.audio._play_confirmed(ROUTES, CLIP, stop)
            self.assertEqual([call.args[0] for call in play.call_args_list], [AIRPODS, SPEAKERS])
            probe.assert_called_once_with(AIRPODS, "output", CLIP.sample_rate)
            play.reset_mock()
            resolve.return_value = replace(ROUTES, private=replace(AIRPODS, index=9))
            with self.assertRaises(AudioDeviceError):
                self.audio._play_confirmed(ROUTES, CLIP, stop)
            play.assert_not_called()

    def test_private_lead_in_preserves_every_frame_of_the_confirmed_clip(self):
        stop = Event()
        stream_format = StreamFormat(48000, 2)
        with patch.object(self.audio, "output_routes", return_value=ROUTES), \
                patch("audio.session.negotiate_format", return_value=stream_format), \
                patch("audio.session._exchange_frames") as exchange:
            self.audio.play_preview(ROUTES, CLIP, stop)
            self.audio._play_confirmed(ROUTES, CLIP, stop)

        private, public = [call.args[2] for call in exchange.call_args_list]
        speech = CLIP.for_playback(48000, 2)
        tail = round(0.25 * stream_format.sample_rate)
        for frames, seconds in ((private, 0.35), (public, 0)):
            lead_in = round(seconds * stream_format.sample_rate)
            self.assertEqual(len(frames), lead_in + len(speech) + tail)
            np.testing.assert_array_equal(frames[:lead_in], 0)
            np.testing.assert_array_equal(frames[lead_in:lead_in + len(speech)], speech)
            np.testing.assert_array_equal(frames[-tail:], 0)

    def test_unusable_private_format_blocks_public_output_even_if_device_still_listed(self):
        with patch.object(self.audio, "output_routes", return_value=ROUTES), \
                patch("audio.session.negotiate_format", side_effect=AudioFormatError("AirPods unavailable.")), \
                patch.object(self.audio, "_play") as play:
            with self.assertRaises(AudioFormatError):
                self.audio._play_confirmed(ROUTES, CLIP, Event())
            play.assert_not_called()

    def test_shared_endpoint_index_is_rejected(self):
        with patch.object(self.audio, "private_output", return_value=AIRPODS), \
                patch.object(self.audio, "public_output", return_value=replace(SPEAKERS, index=AIRPODS.index)):
            with self.assertRaises(AudioDeviceError):
                self.audio.output_routes()

    def test_cancellation_aborts_and_closes_an_open_playback_stream(self):
        stop = Event()
        with patch.object(self.audio, "output_routes", return_value=ROUTES), \
                patch("audio.session.negotiate_format", return_value=StreamFormat(24000, 1)), \
                patch("audio.session.sd.OutputStream") as create:
            stream = create.return_value
            stream.start.side_effect = stop.set
            stream.latency = 0.01
            with self.assertRaises(AudioCancelled):
                self.audio.play_preview(ROUTES, CLIP, stop)
        self.assertEqual(create.call_args.kwargs["device"], AIRPODS.index)
        stream.abort.assert_called_once()
        stream.close.assert_called_once()


if __name__ == "__main__":
    unittest.main()
