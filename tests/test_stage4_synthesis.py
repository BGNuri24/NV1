import json
import os
import unittest
from base64 import b64encode
from threading import Event
from unittest.mock import patch

import numpy as np
from websockets.exceptions import WebSocketException

from ai.synthesis import OpenAISynthesizer, SynthesisError
from config import SynthesisSettings


SENTENCE = "Bring the blue bag."
PART = {"response_id": "response", "item_id": "item", "output_index": 0, "content_index": 0}
SETTINGS = SynthesisSettings(
    api_key="test-key", model="gpt-realtime-2.1-mini", voice="cedar", speed=0.9, cloud_consent=True,
)


def response_events(*, spoken=SENTENCE, status="completed", pcm=b"\x00\x20\x00\xe0"):
    return [
        {"type": "session.created"},
        {"type": "session.updated"},
        {"type": "response.created", "response": {"id": "response"}},
        {"type": "response.output_audio.delta", **PART, "delta": b64encode(pcm).decode()},
        {"type": "response.output_audio.done", **PART},
        {"type": "response.output_audio_transcript.done", **PART, "transcript": spoken},
        {"type": "response.done", "response": {"id": "response", "status": status}},
    ]


class SynthesisTests(unittest.TestCase):
    def test_voice_settings_and_consent_are_separate(self):
        with patch("config.dotenv_values", return_value={
            "SECOND_VOICE_CLOUD_CONSENT": "yes", "SECOND_VOICE_RECONSTRUCTION_CONSENT": "yes",
            "SECOND_VOICE_TTS_VOICE": "marin",
        }), patch.dict(os.environ, {"OPENAI_API_KEY": "test-key", "SECOND_VOICE_TTS_VOICE": "echo"}, clear=True):
            settings = SynthesisSettings.load(speed=0.8)
            self.assertFalse(settings.cloud_consent)
            self.assertEqual((settings.voice, settings.speed), ("echo", 0.8))
            self.assertNotIn("test-key", repr(settings))
            self.assertTrue(SynthesisSettings.load(cloud_consent=True).cloud_consent)
        for kwargs in ({"speed": 2}, {"voice": "unsupported"}, {"timeout_seconds": 0}, {"model": " "}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SynthesisSettings(**kwargs)

    def test_missing_consent_or_cancelled_attempt_never_opens_connection(self):
        with patch("ai.synthesis.connect") as connect:
            with self.assertRaisesRegex(SynthesisError, "OPENAI_API_KEY"):
                OpenAISynthesizer(SynthesisSettings(cloud_consent=True))
            with self.assertRaisesRegex(SynthesisError, "consent"):
                OpenAISynthesizer(SynthesisSettings(api_key="test-key"))
            stop = Event()
            stop.set()
            with self.assertRaisesRegex(SynthesisError, "cancelled"):
                OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, stop)
        connect.assert_not_called()

    def test_configured_text_only_request_returns_completed_pcm_clip(self):
        with patch("ai.synthesis.connect") as connect:
            socket = connect.return_value.__enter__.return_value
            socket.recv.side_effect = [json.dumps(event) for event in response_events(spoken="bring the blue bag")]
            clip = OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, Event())
        self.assertEqual(connect.call_args.args[0], "wss://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini")
        connection_options, request = [json.loads(call.args[0]) for call in socket.send.call_args_list]
        self.assertEqual(connection_options["session"]["audio"]["output"], {
            "format": {"type": "audio/pcm", "rate": 24000}, "voice": "cedar", "speed": 0.9,
        })
        self.assertEqual(connection_options["session"]["tools"], [])
        self.assertEqual(request["response"]["conversation"], "none")
        self.assertEqual(request["response"]["input"][0]["content"], [{"type": "input_text", "text": SENTENCE}])
        connect.return_value.__exit__.assert_called_once()
        self.assertEqual(clip.sample_rate, 24000)
        np.testing.assert_array_equal(clip.samples, np.array([[0.25], [-0.25]], dtype=np.float32))

    def test_partial_silent_or_changed_audio_is_rejected(self):
        malformed = response_events()
        malformed[3]["delta"] = "invalid base64"
        unexpected = response_events()
        unexpected[3]["response_id"] = "another-response"
        for events in (
            response_events(spoken="Bring the red bag."),
            response_events(status="incomplete"),
            response_events(pcm=b"\x00\x00"),
            response_events(pcm=b"\x01"),
            response_events()[:4] + response_events()[5:],
            malformed,
            unexpected,
        ):
            with self.subTest(events=events), patch("ai.synthesis.connect") as connect:
                connect.return_value.__enter__.return_value.recv.side_effect = [
                    json.dumps(event) for event in events
                ]
                with self.assertRaises(SynthesisError):
                    OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, Event())

    def test_cancellation_during_response_closes_socket_and_discards_clip(self):
        stop = Event()
        events = iter(response_events())

        def receive(*, timeout):
            event = next(events)
            if event["type"] == "response.output_audio.delta":
                stop.set()
            return json.dumps(event)

        with patch("ai.synthesis.connect") as connect:
            connect.return_value.__enter__.return_value.recv.side_effect = receive
            with self.assertRaisesRegex(SynthesisError, "cancelled"):
                OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, stop)
            connect.return_value.__exit__.assert_called_once()

    def test_timeout_and_provider_failure_do_not_expose_raw_messages(self):
        with patch("ai.synthesis.connect") as connect, \
                patch("ai.synthesis.monotonic", side_effect=[0, 0, 31]):
            connect.return_value.__enter__.return_value.recv.side_effect = TimeoutError
            with self.assertRaisesRegex(SynthesisError, "timed out"):
                OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, Event())

        with patch("ai.synthesis.connect", side_effect=WebSocketException("test-key")):
            with self.assertRaises(SynthesisError) as error:
                OpenAISynthesizer(SETTINGS).synthesize(SENTENCE, Event())
            self.assertNotIn("test-key", str(error.exception))


if __name__ == "__main__":
    unittest.main()
