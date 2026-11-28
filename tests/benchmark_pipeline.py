"""Measure local pipeline overhead with mocked cloud transports and WASAPI callbacks."""

import argparse
import json
from statistics import median, quantiles
from unittest.mock import Mock, patch

import httpx2
import numpy as np
import openai
import sounddevice as sd

from ai.reconstruction import OpenAIReconstructor
from ai.synthesis import OpenAISynthesizer
from ai.transcription import OpenAITranscriber
from audio.devices import WASAPI, Device
from audio.session import AudioSession
from config import AudioSettings, ReconstructionSettings, SynthesisSettings, TranscriptionSettings
from core.workflow import CommunicationWorkflow, Decision, State
from tests.test_stage3_reconstruction import interpretations, response_body, structured_output
from tests.test_stage4_synthesis import SENTENCE, response_events


def mock_stream(**kwargs):
    stream = Mock(latency=0)

    def start():
        data = np.full((480, kwargs["channels"]), 0.1, dtype=np.float32)
        for _ in range(1000):
            try:
                kwargs["callback"](data, len(data), None, sd.CallbackFlags())
            except sd.CallbackStop:
                kwargs["finished_callback"]()
                return
        raise AssertionError("The mock stream exceeded its callback limit.")

    stream.start.side_effect = start
    return stream


def measure(runs: int):
    devices = [
        Device(1, "Mock microphone", WASAPI, 1, 0, 48000),
        Device(2, "Mock AirPods", WASAPI, 0, 2, 48000),
        Device(3, "Mock speakers", WASAPI, 0, 2, 48000),
    ]
    audio = AudioSession(AudioSettings(devices[0].name, devices[1].name, devices[2].name,
                                       sample_rate=48000, settle_seconds=0))
    wave = (1000 * np.sin(np.arange(24000) / 17)).astype("<i2").tobytes()
    socket_frames = [json.dumps(event) for event in response_events(pcm=wave)]
    answer = response_body(structured_output(interpretations([SENTENCE])))

    def http_response(request):
        if request.url.path.endswith("/audio/transcriptions"):
            return httpx2.Response(200, json={"text": "brin the blue ba"})
        return httpx2.Response(200, json=answer)

    output = []
    with openai.OpenAI(
        api_key="offline-fixture", max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(http_response)),
    ) as client, patch("audio.devices.list_devices", return_value=devices), patch(
        "audio.devices.sd.check_input_settings",
    ), patch("audio.devices.sd.check_output_settings"), patch(
        "audio.session.sd.InputStream", side_effect=mock_stream,
    ), patch("audio.session.sd.OutputStream", side_effect=mock_stream), patch("ai.synthesis.connect") as connect:
        workflow = CommunicationWorkflow(
            audio,
            OpenAITranscriber(TranscriptionSettings(api_key="offline-fixture", cloud_consent=True), client),
            OpenAIReconstructor(ReconstructionSettings(api_key="offline-fixture", cloud_consent=True), client),
            OpenAISynthesizer(SynthesisSettings(api_key="offline-fixture", cloud_consent=True)),
            expose_details=True,
        )
        for index in range(runs + 5):
            connect.return_value.__enter__.return_value.recv.side_effect = socket_frames
            assert workflow.start(4) and workflow.state is State.AWAITING_CONFIRMATION, workflow.message
            token = workflow.pending_confirmation
            assert workflow.decide(token, Decision.CONFIRM) and workflow.message == "Delivered."
            view = workflow.view()
            if index >= 5:
                output.append(dict(view.stage_seconds, processing=view.processing_seconds))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()
    if args.runs < 2:
        parser.error("Use at least two measured runs.")
    results = measure(args.runs)
    print(f"Offline pipeline overhead in milliseconds ({args.runs} runs, 5 warm-ups)")
    for stage in results[0]:
        values = [sample[stage] * 1000 for sample in results]
        p95 = quantiles(values, n=100, method="inclusive")[94]
        print(f"{stage:20} median {median(values):7.2f}  p95 {p95:7.2f}")


if __name__ == "__main__":
    main()
