"""Offline hands-free test mode: local adapters, AirPods motion source and the full session loop."""

import importlib.util
import os
import socket
import struct
import unittest
from contextlib import nullcontext
from dataclasses import dataclass, replace
from math import pi, sin
from pathlib import Path
from queue import Empty, Queue
from tempfile import TemporaryDirectory
from threading import Event, Thread, Timer
from time import monotonic, sleep
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from ai.local_reconstruction import LocalLlamaReconstructor, grounded, parse_reply
from ai.local_synthesis import WindowsSapiSynthesizer
from ai.local_transcription import LocalWhisperTranscriber, PauseTranscription
from ai.reconstruction import ReconstructionConfigError, ReconstructionInput, ReconstructionResult, Suggestion
from ai.synthesis import SynthesisError
from ai.transcription import Transcript, TranscriptionConfigError
from audio.errors import AudioCancelled, AudioStreamError
from audio.speaker import ENROLL_SECONDS
from audio.wav import AudioClip
from config import OFFLINE_VOICES, AudioSettings, ListeningSettings, MotionSettings, OfflineSettings
from core.workflow import Decision, State, StemMode, WorkflowView
from interface.dashboard_runtime import BUTTONS_LABEL, MOTION_LABEL, SessionOptions, _providers, _session, _warm_offline_models
from interface.gesture_controls import GestureControls
from interface.stem_controls import StemPress
from personalization.profile import Profile, ProfileStore, SpeechExample
from vision.airpods_motion import AirPodsMotion, CalibratedAirPodsMotion, MotionError, MotionSample, parse_packet
from vision.gestures import GestureTracker, Pose


def _clip(seconds=1.0, rate=48_000, value=0.2):
    return AudioClip(np.full((int(seconds * rate), 1), value, dtype=np.float32), rate)


class LocalTranscriptionTests(unittest.TestCase):
    def setUp(self):
        self.calls = []

        @dataclass
        class Segment:
            text: str

        class FakeWhisper:
            def transcribe(fake, audio, **options):
                self.calls.append((audio, options))
                return iter([Segment("I w- want"), Segment(" the cup ")]), None

        self.model = FakeWhisper()
        self.asr = LocalWhisperTranscriber(OfflineSettings(), model=self.model)

    def test_resamples_to_16k_mono_and_keeps_disfluent_text(self):
        transcript = self.asr.transcribe(_clip(seconds=2.0))
        audio, options = self.calls[0]
        self.assertEqual(audio.ndim, 1)
        self.assertEqual(len(audio), 32_000)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(options["language"], "en")
        self.assertFalse(options["vad_filter"])
        self.assertEqual(transcript.text, "I w- want the cup")
        self.assertEqual(transcript.status, "transcribed")
        self.assertFalse(transcript.simulated)
        self.assertEqual(transcript.provider, "local-whisper")

    def test_empty_audio_is_not_transcribed(self):
        transcript = self.asr.transcribe(_clip(value=0.0))
        self.assertEqual(transcript.status, "empty_audio")
        self.assertEqual(self.calls, [])

    def test_blank_result_is_no_speech(self):
        self.model.transcribe = lambda audio, **options: (iter([]), None)
        self.assertEqual(self.asr.transcribe(_clip()).status, "no_speech")

    def test_missing_model_reports_setup_step(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(TranscriptionConfigError, r"setup\.ps1 -Offline"):
                LocalWhisperTranscriber(OfflineSettings(whisper_model=Path(folder)))

    def test_pause_transcription_reuses_exact_audio_and_discards_a_stale_prefix(self):
        pause_clip, final_clip = _clip(seconds=0.5), _clip(seconds=1.0)
        decoded = []

        def decode(clip, _stop):
            decoded.append(clip.duration)
            return Transcript("Please bring me tea.", "transcribed", "local-whisper", "test", "en",
                              clip.duration, 0.1), True

        pause = PauseTranscription(decode, Event())
        frames = len(pause_clip.samples)
        pause.offer(frames, lambda: pause_clip)
        self.assertEqual(pause.reuse(pause_clip).audio_seconds, 0.5)
        self.assertIsNone(pause.reuse(final_clip))
        self.assertTrue(pause.offer(frames, lambda: self.fail("The same prefix should never be copied again.")))
        pause.offer(len(final_clip.samples), lambda: final_clip)
        self.assertEqual(pause.reuse(final_clip).audio_seconds, 1.0)
        self.assertEqual(decoded, [0.5, 1.0])
        pause.cancel()

    def test_model_warmup_is_background_and_runs_once_per_configuration(self):
        settings = OfflineSettings()
        started, release, finished = Event(), Event(), Event()
        whisper, llama = Mock(), Mock()

        def wait_for_release():
            started.set()
            release.wait(2)

        whisper.warm_up.side_effect = wait_for_release
        llama.warm_up.side_effect = finished.set
        with patch("interface.dashboard_runtime._local_models", return_value=(whisper, llama)), \
                patch("interface.dashboard_runtime._warming_models", set()):
            _warm_offline_models(settings)
            self.assertTrue(started.wait(1))
            _warm_offline_models(settings)
            llama.warm_up.assert_not_called()
            release.set()
            self.assertTrue(finished.wait(1))
        whisper.warm_up.assert_called_once()
        llama.warm_up.assert_called_once()


class LocalReconstructionTests(unittest.TestCase):
    def reconstruct(self, transcript, reply):
        class FakeLlama:
            def create_chat_completion(fake, **request):
                self.request = request
                return {"choices": [{"message": {"content": reply}}]}

        return LocalLlamaReconstructor(OfflineSettings(), llm=FakeLlama()).reconstruct(
            ReconstructionInput(original_transcript=transcript, language="en"),
        )

    def test_three_distinct_options_keep_names_and_numbers(self):
        result = self.reconstruct("call Mary at 5", "1. I need to call Mary at 5.\n2. Please call Mary at 5.\n"
                                  "3. Can you call Mary at 5?")
        self.assertEqual(len(result.suggestions), 3)
        self.assertEqual(len({item.id for item in result.suggestions}), 3)
        self.assertEqual(result.original_transcript, "call Mary at 5")
        self.assertTrue(all("Mary" in item.proposed_sentence and "5" in item.proposed_sentence
                            for item in result.suggestions))
        self.assertFalse(result.clarification_required)

    def test_stream_publishes_complete_lines_and_drops_a_truncated_last_line(self):
        received = []

        def chunks():
            for text, finish in (
                ("1. Please call", None), (" Mary at 5.\n", None),
                ("2. I need to call Mary at 5", None), ("", "length"),
            ):
                received.append(text)
                yield {"choices": [{"delta": {"content": text}, "finish_reason": finish}]}

        llama = Mock()
        llama.create_chat_completion.return_value = chunks()
        reconstructor = LocalLlamaReconstructor(OfflineSettings(), llm=llama)
        utterance = ReconstructionInput(original_transcript="call Mary at 5", language="en")
        stream = reconstructor.stream_options(utterance, Event())
        first = next(stream)
        self.assertEqual(len(received), 2)
        self.assertEqual([item.proposed_sentence for item in first.suggestions], ["Please call Mary at 5."])
        final, = stream
        self.assertEqual([item.proposed_sentence for item in final.suggestions], ["Please call Mary at 5."])

    def test_duplicates_changed_numbers_and_lost_negation_are_dropped(self):
        result = self.reconstruct("no tea 2 cups", "1. I don't want tea, 2 cups.\n2. I don't want tea, 2 cups\n"
                                  "3. I want tea, 2 cups.\n4. I don't want tea, 3 cups.")
        self.assertEqual([item.proposed_sentence for item in result.suggestions], ["I don't want tea, 2 cups."])

    def test_invented_topic_is_rejected_and_asks_to_rephrase(self):
        result = self.reconstruct("Blahmmga.", "1. I'm having trouble speaking clearly.")
        self.assertEqual(result.suggestions, ())
        self.assertTrue(result.clarification_required)
        self.assertEqual(result.clarification_question, "Could you say that another way?")

    def test_model_question_is_used_when_meaning_is_unclear(self):
        result = self.reconstruct("shop no", "ASK: Do you want to go to the shop?")
        self.assertEqual(result.clarification_question, "Do you want to go to the shop?")
        self.assertEqual(result.suggestions, ())

    def test_unparseable_reply_asks_to_rephrase(self):
        self.assertEqual(self.reconstruct("water cold", "I cannot help.").suggestions, ())

    def test_request_is_local_list_format_capped_and_carries_only_the_transcript(self):
        self.reconstruct("water cold", "1. Cold water, please.")
        messages = self.request["messages"]
        self.assertEqual(messages[-1], {"role": "user", "content": "Transcript: water cold"})
        self.assertNotIn("response_format", self.request)
        self.assertLessEqual(self.request["temperature"], 0.4)
        words = ("cold", "warm", "fresh", "still", "sparkling")
        result = parse_reply("water", "en", "\n".join(f"{n}. Some {word} water." for n, word in enumerate(words, 1)))
        self.assertEqual(len(result.suggestions), 3)

    def test_truncated_words_count_when_completed(self):
        self.assertTrue(grounded("cof- milk", "Coffee with milk, please."))
        self.assertFalse(grounded("um uh", "Coffee with milk, please."))

    def test_missing_model_reports_setup_step(self):
        with self.assertRaisesRegex(ReconstructionConfigError, r"setup\.ps1 -Offline"):
            LocalLlamaReconstructor(OfflineSettings(llm_model=Path("missing.gguf")))


class LocalSynthesisTests(unittest.TestCase):
    def test_kokoro_prefers_fp32_and_supports_int8_only_installations(self):
        from ai.local_synthesis import _kokoro_engine

        onnx = Mock()
        kokoro = Mock()
        self.addCleanup(_kokoro_engine.cache_clear)
        with TemporaryDirectory() as directory:
            fp32 = Path(directory) / "kokoro-v1.0.onnx"
            int8 = Path(directory) / "kokoro-v1.0.int8.onnx"
            int8.touch()
            with patch.dict("sys.modules", {"onnxruntime": onnx, "kokoro_onnx": kokoro}), \
                    patch("ai.local_synthesis.KOKORO_MODEL", fp32), \
                    patch("ai.local_synthesis.KOKORO_INT8_MODEL", int8):
                _kokoro_engine.cache_clear()
                self.assertIs(_kokoro_engine(), kokoro.Kokoro.from_session.return_value)
                self.assertEqual(onnx.InferenceSession.call_args.args[0], int8)

                fp32.touch()
                _kokoro_engine.cache_clear()
                self.assertIs(_kokoro_engine(), kokoro.Kokoro.from_session.return_value)
                self.assertEqual(onnx.InferenceSession.call_args.args[0], fp32)

    class Engine:
        def __init__(self, pcm):
            self.pcm = pcm

        def render(self, text, stop):
            return self.pcm

        def voices(self):
            return ["Test voice"]

    def test_returns_24k_mono_clip_from_pcm16(self):
        pcm = (np.ones(12_000, dtype="<i2") * 1000).tobytes()
        clip = WindowsSapiSynthesizer(engine=self.Engine(pcm)).synthesize("Water, please.", Event())
        self.assertEqual(clip.sample_rate, 24_000)
        self.assertEqual(clip.samples.shape, (12_000, 1))
        self.assertAlmostEqual(float(clip.samples[0, 0]), 1000 / 32768)

    def test_cancel_and_silence_raise(self):
        synthesizer = WindowsSapiSynthesizer(engine=self.Engine(bytes(2000)))
        stop = Event()
        stop.set()
        with self.assertRaisesRegex(SynthesisError, "cancelled"):
            synthesizer.synthesize("Water.", stop)
        with self.assertRaisesRegex(SynthesisError, "no audio"):
            synthesizer.synthesize("Water.", Event())

    def test_kokoro_uses_the_selected_preset_and_custom_speed(self):
        from ai.local_synthesis import offline_synthesizer

        self.assertEqual(OFFLINE_VOICES, {
            "Heart": "kokoro:af_heart", "Michael": "kokoro:am_michael", "Emma": "kokoro:bf_emma",
        })
        for voice, language in (("af_heart", "en-us"), ("am_michael", "en-us"), ("bf_emma", "en-gb")):
            with self.subTest(voice=voice), patch("ai.local_synthesis._kokoro_engine") as get_engine:
                get_engine.return_value.create.return_value = np.full(400, 0.1, dtype=np.float32), 24_000
                clip = offline_synthesizer(f"kokoro:{voice}", 0.85).synthesize("Water, please.", Event())
                get_engine.return_value.create.assert_called_once_with(
                    "Water, please.", voice=voice, speed=0.85, lang=language,
                )
                self.assertEqual(clip.samples.shape, (400, 1))

    def test_default_and_retired_voices_use_heart_at_the_gentler_default_speed(self):
        from ai.local_synthesis import offline_synthesizer

        for previous in (None, "kokoro:bm_george", "Microsoft Zira Desktop"):
            with self.subTest(previous=previous), patch("ai.local_synthesis._kokoro_engine") as get_engine:
                get_engine.return_value.create.return_value = np.full(400, 0.1, dtype=np.float32), 24_000
                offline_synthesizer(previous).synthesize("Water, please.", Event())
                get_engine.return_value.create.assert_called_once_with(
                    "Water, please.", voice="af_heart", speed=0.95, lang="en-us",
                )

    def test_offline_voice_sample_only_plays_through_private_route(self):
        from interface.dashboard_runtime import worker

        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        settings = AudioSettings("mic", "airpods", "speakers")
        requests.put(("voice_preview", (settings, "kokoro:bf_emma", 1.0)))
        requests.put(("quit", None))
        with patch("ai.local_synthesis.offline_synthesizer") as synthesizer, \
                patch("interface.dashboard_runtime.AudioSession") as audio:
            worker(requests, decisions, events, stop)
        synthesizer.assert_called_once_with("kokoro:bf_emma", 1.0)
        session = audio.return_value
        session.play_preview.assert_called_once_with(session.output_routes.return_value,
                                                     synthesizer.return_value.synthesize.return_value, stop)
        session._play_confirmed.assert_not_called()


def _packet(pitch=0.0, yaw=0.0, roll=0.0):
    return struct.pack("<6d", 0, 0, 0, yaw, pitch, roll)


class AirPodsMotionDiagnosticTests(unittest.TestCase):
    def test_glance_check_requires_hold_and_return_without_a_decision(self):
        from interface.airpods_calibration import MotionCalibrationRejected
        from interface.dashboard_runtime import _check_ordinary_motion
        from vision.gestures import Phase

        rest, down = Pose(2, -1, 0), Pose(13, -1, 0)
        for case in ("held glance", "only rest", "unwanted decision"):
            with self.subTest(case=case):
                now = 100.0
                stop = Mock()
                stop.is_set.return_value = False
                controls = Mock(failed=False, tracker=Mock(phase=Phase.READY, resting_pose=rest, pitch_threshold=8))
                steps, notices = [], []

                def tick(_period):
                    nonlocal now
                    now += 0.05 if case != "only rest" else 4

                def poll():
                    pose = down if case != "only rest" and 100.2 <= now < 101.15 else rest
                    controls.last_pose = (now, pose)
                    if case == "unwanted decision" and now >= 100.6:
                        return Mock(decision=Decision.CONFIRM)
                    return None

                stop.wait.side_effect = tick
                controls.poll.side_effect = poll
                with patch("interface.dashboard_runtime.monotonic", side_effect=lambda: now):
                    if case == "unwanted decision":
                        with self.assertRaisesRegex(MotionCalibrationRejected, "held glance"):
                            _check_ordinary_motion(controls, stop, notices.append, steps.append)
                        controls.disarm.assert_called_once()
                        continue
                    result = _check_ordinary_motion(controls, stop, notices.append, steps.append)
                self.assertEqual(result, case == "held glance")
                controls.disarm.assert_called_once()
                if result:
                    self.assertEqual([step.cue for step in steps],
                                     ["LOOK DOWN", "KEEP LOOKING DOWN", "LOOK BACK UP"])
                else:
                    self.assertTrue(notices)

    def test_thorough_check_advances_after_one_matching_nod_and_one_matching_shake(self):
        from interface.dashboard_runtime import _test_airpods_motion
        from vision.gestures import Gesture, Phase

        stop = Event()
        tracker = Mock(phase=Phase.READY, axis=Gesture.NOD, sign=1)
        controls = Mock(failed=False, tracker=tracker)
        controls.poll.side_effect = [
            None, Mock(decision=Decision.REJECT), None,
            Mock(decision=Decision.CONFIRM), Mock(decision=Decision.REJECT),
        ]
        steps = []
        with patch("interface.dashboard_runtime.GestureControls", return_value=controls), \
                patch("interface.dashboard_runtime._check_ordinary_motion", return_value=True):
            self.assertTrue(_test_airpods_motion(MotionSettings(), stop, Mock(), source=Mock(),
                                                show_step=steps.append, thorough=True))
        self.assertEqual(controls.arm.call_count, 3)
        self.assertTrue(all(step.total == 5 for step in steps))
        self.assertEqual([step.number for step in steps], [4, 4, 5])
        self.assertIn("different movement", steps[1].detail)
        self.assertEqual(steps[-1].detail, "One shake to complete this step.")
        self.assertTrue(all(step.cue == "MOVE NOW" for step in steps))

    def test_thorough_check_fails_if_a_shake_could_speak(self):
        from interface.airpods_calibration import MotionCalibrationRejected
        from interface.dashboard_runtime import _test_airpods_motion
        from vision.gestures import Gesture, Phase

        tracker = Mock(phase=Phase.READY, axis=Gesture.NOD, sign=1)
        controls = Mock(failed=False, tracker=tracker)
        controls.poll.side_effect = [Mock(decision=Decision.CONFIRM)] * 2
        with patch("interface.dashboard_runtime.GestureControls", return_value=controls), \
                patch("interface.dashboard_runtime._check_ordinary_motion", return_value=True):
            with self.assertRaisesRegex(MotionCalibrationRejected, "during the shake check"):
                _test_airpods_motion(MotionSettings(), Event(), Mock(), source=Mock(), show_step=Mock(), thorough=True)

    def test_diagnostic_rearms_after_tracking_loss(self):
        from interface.dashboard_runtime import _test_airpods_motion

        stop = Event()
        controls = Mock(failed=False, confirmation=None)
        controls.poll.side_effect = (None, Mock(decision=Decision.CONFIRM), Mock(decision=Decision.REJECT))
        notices = []
        with patch("interface.dashboard_runtime.AirPodsMotion"), \
                patch("interface.dashboard_runtime._calibrate_motion", return_value=controls):
            self.assertTrue(_test_airpods_motion(MotionSettings(), stop, notices.append))
        self.assertEqual(controls.arm.call_count, 3)
        self.assertTrue(any("try the nod again" in notice for notice in notices))

    def test_worker_detects_both_gestures_without_opening_audio_or_camera(self):
        from interface.dashboard_runtime import worker

        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        requests.put(("motion_test", MotionSettings()))
        requests.put(("quit", None))
        with patch("interface.dashboard_runtime.AirPodsMotion"), \
                patch("interface.dashboard_runtime._calibrate_motion") as calibrate, \
                patch("interface.dashboard_runtime.AudioSession") as audio, \
                patch("interface.dashboard_runtime.LocalCamera") as camera:
            controls = calibrate.return_value
            controls.poll.side_effect = (Mock(decision=Decision.CONFIRM), Mock(decision=Decision.REJECT))
            worker(requests, decisions, events, stop)
        results = [events.get_nowait() for _ in range(events.qsize())]
        self.assertIn(("airpods_motion_ready", None), results)
        self.assertIn(("finished", "motion_test"), results)
        self.assertEqual(controls.arm.call_count, 2)
        controls.disarm.assert_called_once()
        audio.assert_not_called()
        camera.assert_not_called()


class AirPodsMotionTests(unittest.TestCase):
    def setUp(self):
        self.receiver_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.receiver_socket.bind(("127.0.0.1", 0))
        self.address = self.receiver_socket.getsockname()
        self.sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.addCleanup(self.sender.close)
        self.motion = AirPodsMotion(MotionSettings(), sock=self.receiver_socket).__enter__()
        self.addCleanup(self.motion.__exit__)
        self.notices = []

    def stream(self, trace, rate=60):
        """Send (seconds, pitch, yaw) segments as real UDP packets at ``rate`` Hz."""
        for seconds, pitch, yaw in trace:
            for _ in range(max(1, int(seconds * rate))):
                self.sender.sendto(_packet(pitch, yaw), self.address)
                sleep(1 / rate)

    def run_gesture(self, trace):
        from core.workflow import Confirmation

        controls = GestureControls(self.motion, GestureTracker(Pose(0, 0, 0), 1.0), notice=self.notices.append)
        token = Confirmation(uuid4(), uuid4(), monotonic() + 10)
        controls.arm(token)
        sender = Thread(target=self.stream, args=(trace,), daemon=True)
        sender.start()
        decision = None
        deadline = monotonic() + 6
        while decision is None and monotonic() < deadline and (sender.is_alive() or controls.confirmation):
            decision = controls.poll()
            sleep(0.005)
        sender.join()
        return token, decision, controls

    def test_parse_packet_maps_opentrack_axes_and_rejects_bad_data(self):
        self.assertEqual(parse_packet(_packet(pitch=10, yaw=-20, roll=3)), Pose(10, -20, 3))
        self.assertIsNone(parse_packet(b"short"))
        self.assertIsNone(parse_packet(struct.pack("<6d", 0, 0, 0, float("nan"), 0, 0)))

    def test_nod_confirms_and_shake_rejects_the_armed_candidate(self):
        nod = [(0.5, 0, 0), (0.15, 16, 0), (0.15, -12, 0), (0.4, 0, 0)]
        token, decision, _ = self.run_gesture(nod)
        self.assertIsNotNone(decision)
        self.assertIs(decision.decision, Decision.CONFIRM)
        self.assertEqual(decision.confirmation, token)
        sleep(1.3)  # tracker cooldown between gestures
        shake = [(0.5, 0, 0), (0.15, 0, 20), (0.15, 0, -15), (0.4, 0, 0)]
        token, decision, _ = self.run_gesture(shake)
        self.assertIs(decision.decision, Decision.REJECT)
        self.assertEqual(decision.confirmation, token)

    def test_motion_before_arm_is_ignored(self):
        self.motion.collect(False)
        self.stream([(0.5, 0, 0), (0.15, 16, 0), (0.15, -12, 0), (0.4, 0, 0)])
        self.assertIsNone(self.motion.latest)

    def test_motion_gap_disables_gestures_for_that_preview(self):
        token, decision, controls = self.run_gesture([(0.5, 0, 0)])
        sleep(0.4)
        self.assertIsNone(controls.poll())
        self.assertIsNone(decision)
        self.assertIsNone(controls.confirmation)
        self.assertTrue(any("Tracking lost" in notice for notice in self.notices))

    def test_silent_bridge_raises_motion_error(self):
        self.motion.waiting_since = monotonic() - 6
        with self.assertRaisesRegex(MotionError, "No head motion"):
            self.motion.read(0)


# ---------------------------------------------------------------- full offline session loop

class FakeAudio:
    """Records the order of microphone and playback operations. Clips carry a marker value."""

    def __init__(self, test, listens=2, fail_preview=False):
        self.test = test
        self.events = []
        self.listens = listens
        self.fail_preview = fail_preview
        self.mic_open = False

    def microphone(self):
        return "mic"

    def output_routes(self):
        return ("airpods", "speakers")

    def listen_for_speech(self, stop, detector, settings, on_speech):
        if len([event for event in self.events if event[0] == "listen"]) >= self.listens or stop.is_set():
            stop.set()
            raise AudioCancelled("Automatic listening stopped.")
        self.events.append(("listen",))
        self.mic_open = True
        on_speech()
        self.mic_open = False
        return _clip(seconds=1.0, rate=16_000)

    def play_preview(self, routes, clip, stop):
        self.test.assertFalse(self.mic_open, "the microphone must be closed during private playback")
        if self.fail_preview:
            raise AudioStreamError("Playback incomplete on Headphones (AirPods Pro) (device disconnected).")
        # Stem previews add a fixed-size cue ahead of the candidate in this fixture.
        offset = 2400 if len(clip.samples) > 2400 else 0
        self.events.append(("private", round(float(clip.samples[offset, 0]), 2)))

    def _play_confirmed(self, routes, clip, stop):
        self.test.assertFalse(self.mic_open)
        self.events.append(("public", round(float(clip.samples[0, 0]), 2)))


class FakeSynth:
    """Each sentence gets a distinct clip marker, so playback events identify the exact sentence."""

    def __init__(self, sentences):
        self.markers = {text: round(0.1 * (index + 1), 2) for index, text in enumerate(sentences)}

    def synthesize(self, sentence, stop):
        marker = self.markers.setdefault(sentence, 0.9)
        return AudioClip(np.full((2400, 1), marker, dtype=np.float32), 24_000)


class FakeAsr:
    provider = "local-whisper"

    def transcribe(self, clip):
        return Transcript("call mary 5", "transcribed", "local-whisper", "small.en", "en", 1.0, 0.1)


class FakeLlm:
    def __init__(self, sentences):
        self.sentences = sentences

    def reconstruct(self, utterance):
        return ReconstructionResult(
            original_transcript=utterance.original_transcript, clarification_required=False,
            clarification_question=None,
            suggestions=tuple(Suggestion(id=uuid4(), proposed_sentence=text) for text in self.sentences),
        )


OPTIONS = ("Call Mary at 5.", "Please call Mary at 5.", "Can you call Mary at 5?")


class OfflineSessionTests(unittest.TestCase):
    def run_session(
        self, script, *, listens=2, fail_preview=False, confirmation_seconds=1, motion=None, profile=None, stem=None,
        motion_source=None,
    ):
        """Run the real ``_session`` loop. ``script`` lists the decisions sent for successive previews."""
        audio = FakeAudio(self, listens=listens, fail_preview=fail_preview)
        synth = FakeSynth(OPTIONS)
        providers = (FakeAsr(), FakeLlm(OPTIONS), synth)
        options = SessionOptions(
            audio=AudioSettings("mic", "airpods", "speakers"),
            listening=ListeningSettings(resume_delay_seconds=0.25), gestures=None,
            confirmation_seconds=confirmation_seconds, manual_seconds=5, detector="Energy", language=None,
            voice=None, voice_speed=None, consent=(False, False, False), personalize=False,
            offline=True, motion=motion, stem=stem,
        )
        decisions, events, stop = Queue(), Queue(), Event()
        pending = list(script)
        seen = []

        def decide():
            # Acts like the dashboard: answers each new confirmation it sees in a view snapshot.
            while not stop.is_set():
                try:
                    name, value = events.get(timeout=0.05)
                except Empty:
                    continue
                self.events.append((name, value))
                if name == "view" and value.confirmation is not None and value.confirmation not in seen:
                    seen.append(value.confirmation)
                    if pending:
                        decision = pending.pop(0)
                        if decision == "stale":
                            # Replay a confirmation for the option that was already rejected.
                            decisions.put((seen[0], Decision.CONFIRM))
                        elif callable(decision):
                            decision()
                        elif decision is not None:
                            decisions.put((value.confirmation, decision))

        self.events = []
        watcher = Thread(target=decide, daemon=True)
        watcher.start()
        guard = Timer(20, stop.set)
        guard.start()
        try:
            with patch("interface.dashboard_runtime.AudioSession", lambda *args, **kwargs: audio), \
                    patch("interface.dashboard_runtime._local", lambda settings: providers), \
                    patch("interface.dashboard_runtime.ProfileStore",
                          return_value=profile or Mock(spec=ProfileStore, **{"read.return_value": None})), \
                    patch("interface.dashboard_runtime.EnergyVad"):
                _session(options, False, decisions, events, stop, None, motion_source=motion_source)
        finally:
            guard.cancel()
            stop.set()
            watcher.join()
        while True:
            try:
                self.events.append(events.get_nowait())
            except Empty:
                break
        return audio.events, synth.markers

    def test_airpods_gestures_decide_private_previews_after_tracking_resumes(self):
        settings = MotionSettings()
        source = CalibratedAirPodsMotion(settings, pitch_range=11.0, yaw_range=12.0)
        source.collect(False)
        pitch_rest, yaw_rest = 14, -9
        batch = []

        def sample(pitch, yaw):
            batch.append(MotionSample(monotonic(), Pose(pitch_rest + pitch, yaw_rest + yaw, 4)))
            if len(batch) == 8:
                source.publish_batch(tuple(batch))
                batch.clear()

        def hold(pitch=0, yaw=0, seconds=0.22):
            until = monotonic() + seconds
            while monotonic() < until:
                sample(pitch, yaw)
                sleep(0.02)

        def flush():
            source.publish_batch(tuple(batch))
            batch.clear()

        def shake_after_interruption():
            hold(seconds=0.8)
            hold(pitch=19)
            flush()
            # The continuation of this nod is unsafe because tracking went silent.
            sleep(0.38)
            hold(pitch=-19)
            hold(seconds=0.8)
            # A held glance with normal sensor jitter also leaves this preview private.
            for pitch in (14, 14.2, 13.9, 14.1):
                hold(pitch=pitch, seconds=0.12)
            hold(seconds=0.45)
            hold(yaw=10)
            hold(yaw=-5)
            hold(seconds=0.4)
            flush()

        def nod():
            nonlocal pitch_rest, yaw_rest
            pitch_rest, yaw_rest = -12, 8
            hold(seconds=1.95)
            start = monotonic()
            while (elapsed := monotonic() - start) < 0.60:
                sample(12 * sin(pi * elapsed / 0.60), 0)
                sleep(0.02)
            hold(seconds=0.55)
            flush()

        played, markers = self.run_session(
            [shake_after_interruption, nod], listens=1, confirmation_seconds=6,
            motion=settings, motion_source=source,
        )
        self.assertEqual(played, [("listen",), ("private", markers[OPTIONS[0]]),
                                  ("private", markers[OPTIONS[1]]), ("public", markers[OPTIONS[1]])])
        prompts = [value for name, value in self.events if name == "gesture_feedback"]
        self.assertTrue(any("Waiting for AirPods motion" in message for _, message in prompts))
        self.assertEqual(len({token for token, message in prompts if message.startswith("Ready")}), 2)

    def test_reject_plays_next_option_privately_and_speakers_stay_locked(self):
        played, markers = self.run_session([Decision.REJECT, None], listens=1)
        self.assertEqual(played[:3], [("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]])])
        self.assertNotIn("public", [event[0] for event in played])
        views = [value for name, value in self.events if name == "view" and value.confirmation]
        self.assertEqual({view.ranked_options for view in views}, {OPTIONS})
        self.assertEqual({view.candidate for view in views}, set(OPTIONS[:2]))

    def test_offline_listening_does_not_wait_for_motion_calibration(self):
        listening = Event()
        heard_before_calibration = []
        capture = FakeAudio.listen_for_speech

        def listen(audio, *args, **kwargs):
            listening.set()
            return capture(audio, *args, **kwargs)

        def calibrate_motion(_motion, _stop, _notify):
            heard_before_calibration.append(listening.wait(timeout=1))
            return None

        with patch.object(FakeAudio, "listen_for_speech", listen), \
                patch("interface.dashboard_runtime.AirPodsMotion", return_value=nullcontext()), \
                patch("interface.dashboard_runtime._calibrate_motion", side_effect=calibrate_motion):
            self.run_session([Decision.CONFIRM], listens=1, motion=MotionSettings())
        self.assertEqual(heard_before_calibration, [True])

    def test_confirm_plays_that_exact_sentence_once_then_listens_again(self):
        played, markers = self.run_session([Decision.REJECT, Decision.CONFIRM])
        self.assertEqual(played, [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]]),
            ("public", markers[OPTIONS[1]]), ("listen",), ("private", markers[OPTIONS[0]]),
        ])

    def test_direct_choice_skips_to_third_option_privately_then_confirms_it(self):
        played, markers = self.run_session([2, Decision.CONFIRM])
        self.assertEqual(played[:5], [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[2]]),
            ("public", markers[OPTIONS[2]]), ("listen",),
        ])

    def test_stem_requires_a_repeat_and_publishes_only_the_chosen_sentence(self):
        played, markers = self.run_session(
            [StemPress(0, 0), StemPress(1, 0), StemPress(1, 0)], listens=1, stem=StemMode.PATTERNS,
        )
        self.assertEqual(played, [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[0]]),
            ("private", markers[OPTIONS[1]]), ("public", markers[OPTIONS[1]]),
        ])
        views = [value for name, value in self.events if name == "view" and value.confirmation]
        self.assertEqual({view.stem_confirmation_option for view in views}, {None, 0, 1})
        self.assertIn("Option 2.", markers)
        self.assertIn("Press twice again to speak.", markers)

    def test_stem_events_do_not_control_a_buttons_only_session(self):
        played, _ = self.run_session([StemPress(0, 0)], listens=1)
        self.assertEqual([event[0] for event in played], ["listen", "private"])

    def test_sequential_review_rejects_two_options_then_confirms_the_third(self):
        played, markers = self.run_session(
            [StemPress(0, 0), StemPress(0, 0), StemPress(1, 0)], listens=1, stem=StemMode.REVIEW,
        )
        self.assertEqual(played, [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]]),
            ("private", markers[OPTIONS[2]]), ("public", markers[OPTIONS[2]]),
        ])
        self.assertEqual(set(markers), {*OPTIONS, "Option 1.", "Option 2.", "Option 3."})

    def test_sequential_review_has_no_automatic_advance_or_direct_jump(self):
        played, markers = self.run_session([2], listens=1, stem=StemMode.REVIEW)
        self.assertEqual(played, [("listen",), ("private", markers[OPTIONS[0]])])

    def test_sequential_review_rejecting_all_options_keeps_public_output_locked(self):
        played, markers = self.run_session([StemPress(0, 0)] * 3, listens=1, stem=StemMode.REVIEW)
        self.assertEqual(played, [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]]),
            ("private", markers[OPTIONS[2]]), ("private", markers["Please say that another way."]),
        ])

    def test_single_press_scan_selects_and_confirms_the_second_option(self):
        with patch("interface.dashboard_runtime.STEM_SCAN_SECONDS", 0.3):
            played, markers = self.run_session(
                [None, StemPress(0, 0), StemPress(0, 0)], listens=1, stem=StemMode.SCAN,
            )
        self.assertEqual(played, [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]]),
            ("private", markers[OPTIONS[1]]), ("public", markers[OPTIONS[1]]),
        ])
        self.assertIn("Press once to choose this option.", markers)
        self.assertIn("Press once again to speak.", markers)

    def test_scan_ignores_other_patterns_and_stale_confirmation(self):
        with patch("interface.dashboard_runtime.STEM_SCAN_SECONDS", 0.3):
            played, markers = self.run_session([StemPress(1, 0), "stale"], listens=1, stem=StemMode.SCAN)
        self.assertEqual(played, [("listen",), *(("private", markers[option]) for option in OPTIONS)])

    def test_scan_does_not_speak_or_advance_after_unconfirmed_selection(self):
        with patch("interface.dashboard_runtime.STEM_SCAN_SECONDS", 0.3):
            played, markers = self.run_session([StemPress(0, 0)], listens=1, stem=StemMode.SCAN)
        self.assertEqual(played, [("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[0]])])

    def test_enabled_offline_profile_learns_only_delivered_choice_without_cloud_sharing(self):
        with TemporaryDirectory() as directory:
            store = ProfileStore(Path(directory) / "profile.json")
            store.initialize()
            store.authorize(True, learn=True)
            for _ in range(2):
                self.run_session([Decision.REJECT, Decision.CONFIRM], listens=1, profile=store)
            profile = store.read()
        self.assertFalse(profile.share_context)
        self.assertEqual([(entry.sentence, entry.confirmations) for entry in profile.confirmed_examples],
                         [(OPTIONS[1], 2)])

    def test_stale_confirmation_for_a_rejected_option_plays_nothing(self):
        played, markers = self.run_session([Decision.REJECT, "stale", None], listens=1)
        self.assertNotIn("public", [event[0] for event in played])

    def test_reject_all_asks_privately_to_rephrase_and_listens_again(self):
        played, markers = self.run_session([Decision.REJECT] * 3)
        question = markers["Please say that another way."]
        self.assertEqual(played[:6], [
            ("listen",), ("private", markers[OPTIONS[0]]), ("private", markers[OPTIONS[1]]),
            ("private", markers[OPTIONS[2]]), ("private", question), ("listen",),
        ])
        self.assertNotIn("public", [event[0] for event in played])

    def test_timeout_keeps_silence_and_listens_again(self):
        played, _ = self.run_session([None, None])
        self.assertEqual([event[0] for event in played], ["listen", "private", "listen", "private"])
        notices = [value for name, value in self.events if name == "notice"]
        self.assertIn("Confirmation expired.", notices)

    def test_disconnected_airpods_keep_silence_and_stop_the_session(self):
        played, _ = self.run_session([Decision.CONFIRM], fail_preview=True)
        self.assertEqual(played, [("listen",)])
        views = [value for name, value in self.events if name == "view"]
        self.assertIs(views[-1].state, State.ERROR)
        self.assertIn("disconnected", views[-1].message)

    def test_mode_label_is_buttons_when_the_motion_bridge_is_silent(self):
        def silent_bridge(settings):
            raise MotionError("No head motion from the AirPods bridge.")

        with patch("interface.dashboard_runtime.AirPodsMotion", silent_bridge):
            self.run_session([None], listens=1, motion=MotionSettings())
        modes = [value for name, value in self.events if name == "mode"]
        self.assertEqual(modes, [BUTTONS_LABEL])
        self.assertNotEqual(BUTTONS_LABEL, MOTION_LABEL)

    def test_offline_session_never_builds_cloud_clients(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("offline mode built a cloud client")

        options = SessionOptions(
            audio=AudioSettings(), listening=ListeningSettings(), gestures=None, confirmation_seconds=30,
            manual_seconds=5, detector="Energy", language=None, voice=None, voice_speed=None,
            consent=(True, True, True), personalize=False, offline=True,
        )
        with patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}), \
                patch("interface.dashboard_runtime.OpenAITranscriber", forbidden), \
                patch("interface.dashboard_runtime.OpenAIReconstructor", forbidden), \
                patch("interface.dashboard_runtime.OpenAISynthesizer", forbidden), \
                patch("interface.dashboard_runtime._local", lambda settings: ("asr", "llm", "tts")):
            self.assertEqual(_providers(options), ("asr", "llm", "tts"))


class VoiceFocusWorkerTests(unittest.TestCase):
    def test_enrollment_applies_to_automatic_capture_until_cleared(self):
        from interface.dashboard_runtime import worker

        requests, decisions, events, stop = Queue(), Queue(), Queue(), Event()
        microphone = AudioSettings("AirPods mic", "AirPods", "Speakers")
        options = SessionOptions(
            microphone, ListeningSettings(), None, 20, 5, "Silero", None, None, None,
            (False, False, False), False, offline=True,
        )
        switched = replace(options, audio=replace(microphone, microphone="PC microphone"))
        for request in (("voice_enroll", microphone), ("start", options), ("start", switched),
                        ("manual", switched), ("voice_clear", None), ("start", switched), ("quit", None)):
            requests.put(request)
        with patch("interface.dashboard_runtime.SpeakerEmbedding"), patch("interface.dashboard_runtime.SileroVad"), \
                patch("interface.dashboard_runtime.AudioSession") as audio, \
                patch("interface.dashboard_runtime.enroll_voice", return_value=np.ones(2, dtype=np.float32)), \
                patch("interface.dashboard_runtime._session") as session:
            worker(requests, decisions, events, stop)
        audio.assert_called_once_with(microphone)
        audio.return_value.record_until.assert_called_once_with(stop, ENROLL_SECONDS)
        focused, manual, cleared = session.call_args_list
        self.assertIn("speaker_filter", focused.kwargs)
        self.assertTrue(manual.args[1])
        self.assertNotIn("speaker_filter", manual.kwargs)
        self.assertNotIn("speaker_filter", cleared.kwargs)
        self.assertTrue(any(name == "error" and "microphone changed" in message for name, message in events.queue))
        self.assertEqual([value for name, value in events.queue if name == "voice_focus"], [True, False])


@unittest.skipUnless(importlib.util.find_spec("customtkinter"), "dashboard extra is unavailable")
class OfflineDashboardTests(unittest.TestCase):
    def test_voice_focus_enrolls_using_selected_microphone(self):
        from tkinter import TclError

        from interface.dashboard import Dashboard

        with patch("interface.dashboard.mp.get_context") as context:
            context.return_value.Queue.side_effect = Queue
            context.return_value.Event.side_effect = Event
            try:
                app = Dashboard(offline=True, airpods_stem=True)
            except TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")

        def cleanup():
            app.after_cancel(app.poll_handle)
            app.destroy()

        def poll():
            app.after_cancel(app.poll_handle)
            app._poll()

        self.addCleanup(cleanup)
        app.requests.get_nowait()
        app.events.put(("finished", "devices"))
        poll()
        app.mic.set("AirPods mic")
        app._learn_my_voice()
        command, settings = app.requests.get_nowait()
        self.assertEqual(command, "voice_enroll")
        self.assertEqual(settings.microphone, "AirPods mic")
        app.events.put(("voice_focus", True))
        app.events.put(("finished", "voice_enroll"))
        poll()
        self.assertIn("on for Start listening", app.voice_focus_status.get())

    def test_calibration_window_guides_demo_without_capture_clicks(self):
        from tkinter import TclError

        from interface.airpods_calibration import MotionStep
        from interface.dashboard import Dashboard

        with patch("interface.dashboard.mp.get_context") as context:
            context.return_value.Queue.side_effect = Queue
            context.return_value.Event.side_effect = Event
            try:
                app = Dashboard(offline=True, airpods_stem=True)
            except TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")

        def cleanup():
            if app.poll_handle is not None:
                app.after_cancel(app.poll_handle)
            app.destroy()

        def poll():
            app.after_cancel(app.poll_handle)
            app._poll()
            app.update_idletasks()

        self.addCleanup(cleanup)
        app.events.put(("finished", "devices"))
        poll()
        app._test_airpods_motion()
        app.events.put(("motion_step", MotionStep(1, "Teach a nod",
                                                "Dip your chin once, then return to your starting position.",
                                                total=5, cue="NOD ONCE")))
        poll()
        guide = app.motion_guide
        self.assertEqual(guide.step.cget("text"), "Step 1 of 5")
        self.assertEqual(guide.cue.cget("text"), "NOD ONCE")
        self.assertIn("Dip your chin once", guide.instruction.cget("text"))
        self.assertEqual(guide.progress.get(), 0)
        self.assertTrue(app.decisions.empty())
        self.assertEqual(guide.primary.winfo_manager(), "")

        app.events.put(("motion_step", MotionStep(5, "Check your shake", "Give a gentle shake.", "One shake to complete this step.",
                                                total=5)))
        app.events.put(("airpods_motion_ready", None))
        app.events.put(("finished", "motion_setup"))
        poll()
        self.assertEqual(guide.step.cget("text"), "Step 5 of 5")
        self.assertEqual(guide.heading.cget("text"), "AirPods gestures ready")
        self.assertEqual(guide.progress.get(), 1)
        self.assertEqual(guide.primary.cget("text"), "Start listening")
        app.mic.set("Microphone Array")
        app.private.set("Headphones (AirPods Pro)")
        app.public.set("Speakers (Realtek)")
        guide.primary.invoke()
        self.assertIsNone(app.motion_guide)
        self.assertIsNone(app.grab_current())
        command, options = list(app.requests.queue)[-1]
        self.assertEqual(command, "start")
        self.assertIsNotNone(options.motion)
        self.assertIsNone(options.stem)

    def test_listening_starts_without_a_click_once_devices_are_known(self):
        from tkinter import TclError

        from customtkinter import CTkOptionMenu

        from audio.devices import WASAPI, Device
        from interface.dashboard import Dashboard

        with patch("interface.dashboard.mp.get_context") as context:
            context.return_value.Queue.return_value.get_nowait.side_effect = Empty
            try:
                app = Dashboard(offline=True)
            except TclError as exc:
                self.skipTest(f"Tk display unavailable: {exc}")
        self.addCleanup(app.destroy)
        requests = context.return_value.Queue.return_value
        self.assertEqual(app.title(), "NV1")
        self.assertEqual(app.mode.get(), BUTTONS_LABEL)
        menus = [widget for widget in app.session_settings if isinstance(widget, CTkOptionMenu)
                 and widget.cget("variable") is app.access["voice"]]
        self.assertEqual(len(menus), 2)
        self.assertTrue(all(menu.cget("values") == ["Heart", "Michael", "Emma"] for menu in menus))
        self.assertEqual(app.access["voice"].get(), "Heart")
        self.assertEqual(app.access["speed"].get(), "0.95")
        app._load_offline_voice_preferences(("kokoro:am_michael", 0.9))
        self.assertEqual(app.access["voice"].get(), "Michael")
        menus[0].set("Emma")
        self.assertEqual(menus[1].get(), "Emma")
        devices = [Device(1, "Headset (AirPods Pro)", WASAPI, 1, 0, 16000),
                   Device(2, "Headphones (AirPods Pro)", WASAPI, 0, 2, 48000),
                   Device(3, "Speakers (Realtek(R) Audio)", WASAPI, 0, 2, 48000)]
        app.busy = ""
        app._new_devices((devices, AudioSettings("Headset (AirPods Pro)", "Headphones (AirPods Pro)",
                                                 "Speakers (Realtek(R) Audio)")))
        app.update()
        app._maybe_auto_start()
        command, options = requests.put.call_args.args[0]
        self.assertEqual(command, "start")
        self.assertTrue(options.offline)
        self.assertEqual((options.voice, options.voice_speed), ("kokoro:bf_emma", 0.9))
        self.assertTrue(all(menu.cget("state") == "disabled" for menu in menus))
        self.assertIsNotNone(options.motion)
        self.assertIsNone(options.gestures)
        app._apply_view(WorkflowView(message="Delivered."))
        self.assertEqual(app.notice.get(), "Delivered.")
        app._apply_view(WorkflowView(state=State.AWAITING_CONFIRMATION))
        self.assertEqual(app.public_value, "Locked")
        self.assertEqual(app.notice.get(), "")
        app._apply_view(WorkflowView(state=State.PRIVATE_PLAYBACK, transcript="call Mary at 5",
                                     candidate=OPTIONS[1], alternatives=OPTIONS[2:], ranked_options=OPTIONS,
                                     active_option=1, available_options=(1, 2)))
        self.assertEqual(app.transcript.get("1.0", "end-1c"), "call Mary at 5")
        self.assertEqual(tuple(option.get("1.0", "end-1c") for _, _, option in app.option_rows), OPTIONS)
        self.assertEqual(app.option_rows[1][1].cget("text"), "Second best · Current preview")
        requests.put.reset_mock()
        app.busy = ""
        app._maybe_auto_start()  # only once per launch; a stopped or failed session stays stopped
        requests.put.assert_not_called()
        existing = Profile(enabled=True, learn_confirmed=True, confirmed_examples=(
            SpeechExample(transcript="call Mary at 5", sentence=OPTIONS[1], language="en", confirmations=4),
        ))
        app._load_profile(existing)
        self.assertIn("Confirmations: 4", app.memory_summary.cget("text"))
        app._save_profile()
        command, (saved, expected) = requests.put.call_args.args[0]
        self.assertEqual(command, "profile_save")
        self.assertEqual(expected, existing)
        self.assertEqual(saved.confirmed_examples, existing.confirmed_examples)


if __name__ == "__main__":
    unittest.main()
