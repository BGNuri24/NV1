"""Validate and update the user's local personalization profile."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, field_validator

from config import PROFILE_PATH, SYNTHESIS_VOICES

MAX_EXAMPLES = 250
MAX_PROFILE_BYTES = 512 * 1024
MAX_CONFIRMATIONS = 1_000_000
Hint = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
ExampleText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
Language = Annotated[str, StringConstraints(pattern=r"^[a-z]{2}$")]


class ProfileError(RuntimeError):
    """A local profile could not be read or changed."""


class _ProfileModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False)


class SpeechExample(_ProfileModel):
    transcript: ExampleText
    sentence: ExampleText
    language: Language | None = None
    confirmations: int = Field(default=1, ge=1, le=MAX_CONFIRMATIONS)


class Accessibility(_ProfileModel):
    confirmation_seconds: float | None = Field(default=None, ge=1, le=300)
    gesture_sensitivity: float | None = Field(default=None, ge=0.65, le=1.5)
    silence_seconds: float | None = Field(default=None, ge=0.4, le=10)
    mic_gain: float | None = Field(default=None, ge=0.25, le=8)


class Profile(_ProfileModel):
    version: Literal[1] = 1
    enabled: bool = False
    learn_confirmed: bool = False
    share_context: bool = False
    preferred_language: Language | Literal["auto"] | None = None
    voice: str | None = None
    offline_voice: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=180)] | None = None
    voice_speed: float | None = Field(default=None, ge=0.25, le=1.5)
    accessibility: Accessibility = Field(default_factory=Accessibility)
    frequent_words: tuple[Hint, ...] = Field(default=(), max_length=100)
    names: tuple[Hint, ...] = Field(default=(), max_length=100)
    custom_vocabulary: tuple[Hint, ...] = Field(default=(), max_length=100)
    common_expressions: tuple[Hint, ...] = Field(default=(), max_length=100)
    confirmed_examples: tuple[SpeechExample, ...] = Field(default=(), max_length=MAX_EXAMPLES)

    @field_validator("voice")
    @classmethod
    def supported_voice(cls, voice: str | None) -> str | None:
        if voice is not None and voice not in SYNTHESIS_VOICES:
            raise ValueError("Select a supported synthetic voice.")
        return voice


class ProfileStore:
    def __init__(self, path: Path = PROFILE_PATH) -> None:
        self.path = path

    def read(self, *, detailed: bool = False) -> Profile | None:
        try:
            with self.path.open("rb") as source:
                data = source.read(MAX_PROFILE_BYTES + 1)
        except FileNotFoundError:
            return None
        except OSError:
            raise ProfileError("Could not read the local profile.") from None
        if len(data) > MAX_PROFILE_BYTES:
            raise ProfileError("The local profile exceeds 512 KiB.")
        try:
            return Profile.model_validate_json(data)
        except ValidationError as exc:
            if detailed:
                locations = [
                    ".".join(map(str, error["loc"])) or "JSON"
                    for error in exc.errors(include_input=False, include_context=False)[:10]
                ]
                raise ProfileError("Check these profile fields: " + ", ".join(locations)) from None
            raise ProfileError("Profile JSON is invalid. Run profile validate for field names to check.") from None

    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.with_suffix(".lock").open("a+b") as guard:
                if os.name == "nt":
                    import msvcrt

                    guard.seek(0)
                    msvcrt.locking(guard.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield
        except OSError:
            raise ProfileError("Could not update the local profile. Check file access and retry.") from None

    def _write(self, profile: Profile) -> None:
        data = (profile.model_dump_json(indent=2) + "\n").encode("utf-8")
        if len(data) > MAX_PROFILE_BYTES:
            raise ProfileError("The local profile exceeds 512 KiB. Remove older entries.")
        temporary = None
        try:
            with NamedTemporaryFile(
                dir=self.path.parent, prefix=f".{self.path.name}-", suffix=".tmp", delete=False,
            ) as target:
                temporary = Path(target.name)
                target.write(data)
                target.flush()
                os.fsync(target.fileno())
            temporary.replace(self.path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def initialize(self) -> None:
        with self._locked():
            if self.path.exists():
                raise ProfileError("A local profile already exists.")
            self._write(Profile())

    def save(self, profile: Profile, *, expected: Profile | None) -> None:
        """Apply a user edit only if the profile still matches the editor's loaded copy."""
        with self._locked():
            if self.read() != expected:
                raise ProfileError("The profile changed while editing. Reload it before saving.")
            self._write(profile)

    def authorize(self, enabled: bool, *, learn: bool = False, share: bool = False) -> None:
        with self._locked():
            profile = self.read()
            if profile is None:
                raise ProfileError("Create a profile with profile init first.")
            self._write(profile.model_copy(update={
                "enabled": enabled, "learn_confirmed": enabled and learn, "share_context": enabled and share,
            }))

    def delete(self) -> None:
        with self._locked():
            for temporary in self.path.parent.glob(f".{self.path.name}-*.tmp"):
                temporary.unlink()
            self.path.unlink(missing_ok=True)

    def remember(self, transcript: str, sentence: str, language: str | None) -> None:
        if not transcript.strip() or not sentence.strip() or max(len(transcript), len(sentence)) > 1000:
            return
        profile = self.read()
        if profile is None or not profile.enabled or not profile.learn_confirmed:
            return
        example = SpeechExample(transcript=transcript, sentence=sentence, language=language)
        with self._locked():
            profile = self.read()
            if profile is None or not profile.enabled or not profile.learn_confirmed:
                return
            key = _example_key(example)
            examples = []
            confirmations = 1
            for old in profile.confirmed_examples:
                if _example_key(old) == key:
                    confirmations += old.confirmations
                else:
                    examples.append(old)
            examples = (*examples[-(MAX_EXAMPLES - 1):],
                        example.model_copy(update={"confirmations": min(confirmations, MAX_CONFIRMATIONS)}))
            self._write(profile.model_copy(update={"confirmed_examples": examples}))


def _example_key(example: SpeechExample) -> tuple[str, str, str | None]:
    return (" ".join(example.transcript.casefold().split()),
            " ".join(example.sentence.casefold().split()), example.language)
