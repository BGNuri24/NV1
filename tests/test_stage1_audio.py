import io
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import sounddevice as sd
import soundfile as sf

from audio.devices import WASAPI, Device, StreamFormat, list_devices, negotiate_format, resolve_device
from audio.errors import AudioDeviceError, AudioFormatError, AudioStreamError
from audio.session import AudioSession
from audio.wav import AudioClip, read_wav, write_wav
from config import AudioSettings
from scripts.test_audio import main


DEVICES = [
    Device(2, "AirPods Microphone", WASAPI, 1, 0, 16_000),
    Device(5, "AirPods Headphones", WASAPI, 0, 2, 48_000),
    Device(6, "Computer Speakers", WASAPI, 0, 2, 48_000),
    Device(8, "Computer Microphone", WASAPI, 2, 0, 48_000),
]
SETTINGS = AudioSettings(
    microphone="AirPods Microphone",
    private_output="AirPods Headphones",
    public_output="Computer Speakers",
    settle_seconds=0,
)


def tone_clip() -> AudioClip:
    rate = 16_000
    wave = 0.2 * np.sin(2 * np.pi * 440 * np.arange(rate // 10) / rate)
    return AudioClip(wave[:, None], rate)


class DeviceTests(unittest.TestCase):
    def test_discovery_reports_capabilities_and_marks_legacy_endpoints(self):
        host_apis = [{"name": "MME"}, {"name": WASAPI}]
        device_info = [
            {"name": "Sound Mapper", "hostapi": 0, "max_input_channels": 0,
             "max_output_channels": 2, "default_samplerate": 44_100.0},
            {"name": "AirPods", "hostapi": 1, "max_input_channels": 1,
             "max_output_channels": 0, "default_samplerate": 16_000.0},
        ]
        with patch.object(sd, "query_hostapis", return_value=host_apis), patch.object(
            sd, "query_devices", return_value=device_info
        ):
            devices = list_devices()
        self.assertFalse(devices[0].selectable)
        self.assertEqual(devices[1], Device(1, "AirPods", WASAPI, 1, 0, 16_000))

    def test_explicit_selection_requires_exact_name_direction_and_host(self):
        legacy_alias = Device(9, "Default Output", "MME", 0, 2, 48_000)
        with patch("audio.devices.list_devices", return_value=[*DEVICES, legacy_alias]):
            self.assertEqual(resolve_device("airpods headphones", "output", "private"), DEVICES[1])
            self.assertEqual(resolve_device("Computer Microphone", "input", "microphone"), DEVICES[3])
            for name in (None, "", "AirPods", "AirPods Microphone", "Default Output", "5"):
                with self.subTest(name=name), self.assertRaises(AudioDeviceError):
                    resolve_device(name, "output", "private")

    def test_duplicate_output_names_fail_closed(self):
        other = Device(7, "AirPods Headphones", WASAPI, 0, 2, 48_000)
        with patch("audio.devices.list_devices", return_value=[*DEVICES, other]):
            with self.assertRaisesRegex(AudioDeviceError, "ambiguous"):
                resolve_device("AirPods Headphones", "output", "private")

    def test_rate_and_channel_negotiation(self):
        def probe(**kwargs):
            if (kwargs["samplerate"], kwargs["channels"]) != (48_000, 2):
                raise sd.PortAudioError("Unsupported format")

        with patch.object(sd, "check_input_settings", side_effect=probe) as check:
            selected = negotiate_format(DEVICES[3], "input", 16_000)
        self.assertEqual(selected, StreamFormat(48_000, 2))
        self.assertEqual(check.call_args_list[0].kwargs["samplerate"], 16_000)
        self.assertEqual(check.call_args_list[-1].kwargs["device"], 8)

    def test_format_failure_names_the_endpoint(self):
        with patch.object(sd, "check_output_settings", side_effect=sd.PortAudioError("unavailable")):
            with self.assertRaisesRegex(AudioFormatError, "AirPods Headphones.*unavailable"):
                negotiate_format(DEVICES[1], "output", 16_000)


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("audio.devices.list_devices", return_value=DEVICES))
        self.enterContext(patch.object(sd, "check_input_settings"))
        self.enterContext(patch.object(sd, "check_output_settings"))
        self.session = AudioSession(SETTINGS)

    def test_repeated_cycles_close_capture_before_playback_and_keep_outputs_distinct(self):
        events = []

        def stream_factory(recording, **kwargs):
            stream = Mock(latency=0.1)
            index = kwargs["device"]
            frames = 2048 if recording else 48_000
            data = np.full((frames, kwargs["channels"]), 0.125 if recording else -1, dtype=np.float32)

            def start():
                events.append(("start", index))
                with self.assertRaises(sd.CallbackStop):
                    kwargs["callback"](data, frames, None, sd.CallbackFlags())
                if index == 5:
                    np.testing.assert_allclose(data[:1600], 0.125)
                    np.testing.assert_allclose(data[1600:], 0)
                if index == 6:
                    self.assertLessEqual(float(np.abs(data).max()), 0.121)
                kwargs["finished_callback"]()

            stream.start.side_effect = start
            stream.close.side_effect = lambda: events.append(("close", index))
            return stream

        with patch.object(sd, "InputStream", side_effect=lambda **kw: stream_factory(True, **kw)), patch.object(
            sd, "OutputStream", side_effect=lambda **kw: stream_factory(False, **kw)
        ), patch("audio.session.sleep", side_effect=lambda _: events.append(("settle", 2))):
            for _ in range(3):
                clip = self.session.record(0.1)
                self.assertEqual(clip.samples.shape, (1600, 1))
                self.session.play_private(clip)
            self.session.test_public_output()

        cycle = [("start", 2), ("close", 2), ("settle", 2), ("start", 5), ("close", 5)]
        self.assertEqual(events, cycle * 3 + [("start", 6), ("close", 6)])

    def test_missing_private_device_never_uses_public_device(self):
        without_headset = [DEVICES[0], DEVICES[2], DEVICES[3]]
        with patch("audio.devices.list_devices", return_value=without_headset), patch.object(sd, "OutputStream") as output:
            with self.assertRaisesRegex(AudioDeviceError, "private output"):
                self.session.play_private(tone_clip())
        output.assert_not_called()

    def test_device_disconnect_on_stream_start_closes_handle(self):
        with patch.object(sd, "OutputStream") as output:
            output.return_value.start.side_effect = sd.PortAudioError("Device unavailable")
            with self.assertRaisesRegex(AudioStreamError, "AirPods Headphones.*Device unavailable"):
                self.session.play_private(tone_clip())
        self.assertEqual(output.call_count, 1)
        self.assertEqual(output.call_args.kwargs["device"], 5)
        output.return_value.close.assert_called_once()

    def test_stream_stops_early_during_recording(self):
        def early_stop(**kwargs):
            stream = Mock(latency=0.1)
            stream.start.side_effect = kwargs["finished_callback"]
            return stream

        with patch.object(sd, "InputStream", side_effect=early_stop):
            with self.assertRaisesRegex(AudioStreamError, "stopped before all frames"):
                self.session.record(0.1)

    def test_no_callback_times_out_and_aborts_the_explicit_output(self):
        with patch.object(sd, "OutputStream") as output, patch("audio.session.Event") as deadline:
            output.return_value.latency = 0.1
            deadline.return_value.wait.return_value = False
            with self.assertRaisesRegex(AudioStreamError, "timed out"):
                self.session.play_private(tone_clip())
        output.return_value.abort.assert_called_once()
        output.return_value.close.assert_called_once()


class WavTests(unittest.TestCase):
    def test_wav_roundtrip_is_pcm16_and_refuses_to_overwrite(self):
        clip = tone_clip()
        with TemporaryDirectory() as folder:
            path = Path(folder) / "phrase.wav"
            write_wav(path, clip)
            loaded = read_wav(path)
            self.assertEqual(sf.info(path).subtype, "PCM_16")
            np.testing.assert_allclose(clip.samples, loaded.samples, atol=1 / 32768)
            self.assertEqual(loaded.sample_rate, clip.sample_rate)
            with self.assertRaisesRegex(AudioFormatError, "already exists"):
                write_wav(path, clip)

    def test_upsample_and_duplicate_mono_for_stereo_output(self):
        converted = tone_clip().for_playback(48_000, 2)
        self.assertEqual(converted.shape, (4800, 2))
        self.assertEqual(converted.dtype, np.float32)
        np.testing.assert_array_equal(converted[:, 0], converted[:, 1])

    def test_invalid_wav_reports_friendly_error(self):
        with TemporaryDirectory() as folder:
            file = Path(folder) / "broken.wav"
            file.write_bytes(b"no audio")
            with self.assertRaisesRegex(AudioFormatError, "Could not read WAV file"):
                read_wav(file)


class ConfigAndCliTests(unittest.TestCase):
    def test_device_precedence(self):
        with TemporaryDirectory() as folder, patch.dict(
            os.environ, {"SECOND_VOICE_INPUT_DEVICE": "Process mic"}, clear=True
        ):
            path = Path(folder) / ".env"
            path.write_text(
                'SECOND_VOICE_INPUT_DEVICE="File mic"\nSECOND_VOICE_PRIVATE_DEVICE="File AirPods"\n',
                encoding="utf-8",
            )
            settings = AudioSettings.load(private_output="CLI AirPods", env_file=path)
        self.assertEqual(settings.microphone, "Process mic")
        self.assertEqual(settings.private_output, "CLI AirPods")

    def test_cannot_assign_the_same_private_and_public_outputs(self):
        with self.assertRaisesRegex(ValueError, "different endpoints"):
            AudioSettings(private_output="AirPods", public_output=" airpods ")

    def test_roundtrip_cli_stops_after_private_output_failure(self):
        with patch("scripts.test_audio.AudioSession") as session, patch("scripts.test_audio.sleep"), patch.dict(
            os.environ, {}, clear=True
        ), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as errors:
            audio = session.return_value
            audio.record.return_value = tone_clip()
            audio.play_private.side_effect = AudioStreamError("headphones disconnected")
            result = main(["roundtrip", "--input", "AirPods mic", "--private", "AirPods", "--repeat", "2"])
        self.assertEqual(result, 1)
        self.assertIn("headphones disconnected", errors.getvalue())
        audio.record.assert_called_once()
        audio.test_public_output.assert_not_called()

    def test_public_tone_command_uses_no_capture_or_private_playback(self):
        with patch("scripts.test_audio.AudioSession") as session, patch.dict(
            os.environ, {}, clear=True
        ), redirect_stdout(io.StringIO()):
            result = main(["public-tone", "--public", "Computer Speakers"])
        self.assertEqual(result, 0)
        session.return_value.test_public_output.assert_called_once()
        session.return_value.record.assert_not_called()
        session.return_value.play_private.assert_not_called()
