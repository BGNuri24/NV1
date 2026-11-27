"""Local Stage 1 configuration. The CLI can override each device independently."""

import os
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from dotenv import dotenv_values

ENV_FILE = Path(__file__).resolve().with_name(".env")


def validate_sample_rate(rate: int) -> int:
    if not 8_000 <= rate <= 192_000:
        raise ValueError("Sample rate must be between 8000 and 192000 Hz.")
    return rate


def validate_settle_seconds(seconds: float) -> float:
    if not isfinite(seconds) or not 0 <= seconds <= 10:
        raise ValueError("Bluetooth settle time must be between 0 and 10 seconds.")
    return seconds


@dataclass(frozen=True, slots=True)
class AudioSettings:
    microphone: str | None = None
    private_output: str | None = None
    public_output: str | None = None
    sample_rate: int = 16_000
    settle_seconds: float = 0.8

    def __post_init__(self) -> None:
        validate_sample_rate(self.sample_rate)
        validate_settle_seconds(self.settle_seconds)
        if (
            self.private_output
            and self.public_output
            and self.private_output.strip().casefold() == self.public_output.strip().casefold()
        ):
            raise ValueError("Private and public output must use different endpoints.")

    @classmethod
    def load(
        cls,
        *,
        microphone: str | None = None,
        private_output: str | None = None,
        public_output: str | None = None,
        sample_rate: int | None = None,
        settle_seconds: float | None = None,
        env_file: Path = ENV_FILE,
    ) -> "AudioSettings":
        values = {**dotenv_values(env_file, interpolate=False), **os.environ}
        return cls(
            microphone=microphone if microphone is not None else values.get("SECOND_VOICE_INPUT_DEVICE"),
            private_output=(
                private_output if private_output is not None else values.get("SECOND_VOICE_PRIVATE_DEVICE")
            ),
            public_output=public_output if public_output is not None else values.get("SECOND_VOICE_PUBLIC_DEVICE"),
            sample_rate=(
                sample_rate if sample_rate is not None else int(values.get("SECOND_VOICE_SAMPLE_RATE") or "16000")
            ),
            settle_seconds=(
                settle_seconds if settle_seconds is not None
                else float(values.get("SECOND_VOICE_SETTLE_SECONDS") or "0.8")
            ),
        )
