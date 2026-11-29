"""Own one communication attempt and the only application gate to public speech."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum, auto
from math import isfinite
from threading import Event, Lock, Thread
from time import monotonic, perf_counter
from typing import Protocol
from uuid import UUID, uuid4
from warnings import warn

import numpy as np

from ai.reconstruction import ReconstructionError, ReconstructionInput, ReconstructionResult, Suggestion
from ai.synthesis import SynthesisError, Synthesizer
from ai.transcription import Transcript, Transcriber, TranscriptionError
from audio.errors import AudioError
from audio.session import AudioSession, PlaybackRoutes, validate_record_seconds
from audio.vad import PauseCallback, VoiceDetector
from audio.wav import AudioClip
from config import ListeningSettings
from personalization.profile import ProfileError
from personalization.retrieval import Personalization


class State(StrEnum):
    IDLE = auto()
    LISTENING = auto()
    RECORDING = auto()
    TRANSCRIBING = auto()
    RECONSTRUCTING = auto()
    GENERATING_AUDIO = auto()
    PRIVATE_PLAYBACK = auto()
    AWAITING_CONFIRMATION = auto()
    PUBLIC_PLAYBACK = auto()
    CLARIFICATION_REQUIRED = auto()
    ERROR = auto()


class Decision(StrEnum):
    CONFIRM = auto()
    REJECT = auto()


class StemMode(StrEnum):
    PATTERNS = auto()
    SCAN = auto()
    REVIEW = auto()


class Reconstructor(Protocol):
    def reconstruct(self, utterance: ReconstructionInput) -> ReconstructionResult: ...


class UtteranceTranscription(Protocol):
    offer: PauseCallback

    def reuse(self, clip: AudioClip) -> Transcript | None: ...
    def cancel(self) -> None: ...


@dataclass(frozen=True, slots=True)
class Confirmation:
    attempt_id: UUID
    candidate_id: UUID
    expires_at: float
    preview_id: UUID = field(default_factory=uuid4)


@dataclass(frozen=True, slots=True)
class WorkflowView:
    state: State = State.IDLE
    message: str = ""
    transcript: str = ""
    candidate: str = ""
    alternatives: tuple[str, ...] = ()
    confirmation: Confirmation | None = None
    processing_seconds: float | None = None
    stage_seconds: tuple[tuple[str, float], ...] = ()
    ranked_options: tuple[str, ...] = ()
    available_options: tuple[int, ...] = ()
    active_option: int | None = None
    stem_confirmation_option: int | None = None
    speech_to_preview_seconds: float | None = None


@dataclass(frozen=True, slots=True)
class _Preview:
    confirmation: Confirmation
    routes: PlaybackRoutes
    clip: AudioClip
    sentence: str
    stem_confirmation_option: int | None = None


@dataclass(slots=True)
class _RankedGeneration:
    updated: Event = field(default_factory=Event)
    done: Event = field(default_factory=Event)
    stop: Event = field(default_factory=Event)
    error: Exception | None = None


@dataclass(slots=True)
class _Attempt:
    id: UUID
    stop: Event
    suggestions: tuple[Suggestion, ...] = ()
    rejected: set[UUID] = field(default_factory=set)
    question: str | None = None
    transcript: tuple[str, str | None] | None = None
    generation: _RankedGeneration | None = None
    last_voice_at: float | None = None

    def available_options(self) -> tuple[int, ...]:
        return tuple(index for index, item in enumerate(self.suggestions) if item.id not in self.rejected)


class _AttemptCancelled(Exception):
    pass


class CommunicationWorkflow:
    """Run audio on the calling thread. Decisions, cancellation, and state are lock-protected."""

    def __init__(
        self, audio: AudioSession, transcriber: Transcriber, reconstructor: Reconstructor, synthesizer: Synthesizer,
        *, confirmation_seconds: float = 30, clock: Callable[[], float] = monotonic,
        personalization: Personalization | None = None, expose_details: bool = False,
        timing_clock: Callable[[], float] = perf_counter,
        stem_mode: StemMode | None = None,
        stream_options: Callable[[ReconstructionInput, Event], Iterator[ReconstructionResult]] | None = None,
        begin_pause_transcription: Callable[[Event], UtteranceTranscription] | None = None,
    ) -> None:
        if not isfinite(confirmation_seconds) or not 1 <= confirmation_seconds <= 300:
            raise ValueError("Confirmation time must be between 1 and 300 seconds.")
        self._audio = audio
        self._transcriber = transcriber
        self._reconstructor = reconstructor
        self._synthesizer = synthesizer
        self._confirmation_seconds = confirmation_seconds
        self._clock = clock
        self._timing_clock = timing_clock
        self._personalization = personalization
        self._expose_details = expose_details
        self._stem_mode = stem_mode
        self._stream_options = stream_options if stem_mode in (None, StemMode.REVIEW) else None
        self._begin_pause_transcription = begin_pause_transcription
        self._option_announcements: dict[int, AudioClip] = {}
        self._transcript = ""
        self._candidate = ""
        self._alternatives: tuple[str, ...] = ()
        self._ranked_options: tuple[str, ...] = ()
        self._active_option: int | None = None
        self._processing_started: float | None = None
        self._processing_seconds: float | None = None
        self._speech_to_preview_seconds: float | None = None
        self._stage_seconds: dict[str, float] = {}
        self._lock = Lock()
        self._state = State.IDLE
        self._message = ""
        self._attempt: _Attempt | None = None
        self._preview: _Preview | None = None

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    @property
    def message(self) -> str:
        with self._lock:
            return self._message

    @property
    def pending_confirmation(self) -> Confirmation | None:
        with self._lock:
            preview = self._valid_preview_locked()
            return preview.confirmation if preview is not None else None

    def view(self) -> WorkflowView:
        with self._lock:
            preview = self._valid_preview_locked()
            attempt = self._attempt
            available = attempt.available_options() if self._expose_details and attempt is not None else ()
            return WorkflowView(
                self._state, self._message, self._transcript, self._candidate, self._alternatives,
                preview.confirmation if preview is not None else None, self._processing_seconds,
                tuple(self._stage_seconds.items()), self._ranked_options, available, self._active_option,
                preview.stem_confirmation_option if preview is not None else None,
                self._speech_to_preview_seconds,
            )

    def start(self, seconds: float, stop: Event | None = None) -> bool:
        """Start one bounded recording from idle. Keep the calling thread on the audio stack."""
        validate_record_seconds(seconds)
        return self._start_capture(
            stop, State.RECORDING, lambda attempt: self._audio.record_until(attempt.stop, seconds),
        )

    def start_listening(self, detector: VoiceDetector, settings: ListeningSettings, stop: Event) -> bool:
        """Capture at most one automatically detected utterance in an authorized session."""
        pause = self._begin_pause_transcription(stop) if self._begin_pause_transcription is not None else None

        def capture(attempt: _Attempt) -> AudioClip:
            options = {}
            if pause is not None:
                def voiced() -> None:
                    attempt.last_voice_at = self._timing_clock()

                options = {"on_pause": pause.offer, "on_voiced": voiced}
            return self._audio.listen_for_speech(
                attempt.stop, detector, settings,
                lambda: self._advance(attempt, State.LISTENING, State.RECORDING), **options,
            )

        def transcribe(clip: AudioClip) -> Transcript:
            assert pause is not None
            result = pause.reuse(clip)
            pause.cancel()
            if stop.is_set():
                raise _AttemptCancelled
            return result if result is not None else self._transcriber.transcribe(clip)

        try:
            return self._start_capture(stop, State.LISTENING, capture, transcribe if pause is not None else None)
        finally:
            if pause is not None:
                pause.cancel()

    def _start_capture(
        self, stop: Event | None, initial: State, capture: Callable[[_Attempt], AudioClip],
        transcribe: Callable[[AudioClip], Transcript] | None = None,
    ) -> bool:
        with self._lock:
            if self._state is not State.IDLE:
                return False
            attempt = _Attempt(uuid4(), stop if stop is not None else Event())
            self._attempt = attempt
            self._state = initial
            self._message = ""
            self._transcript = ""
            self._candidate = ""
            self._alternatives = ()
            self._ranked_options = ()
            self._active_option = None
            self._processing_seconds = None
            self._speech_to_preview_seconds = None
            self._processing_started = None
            self._stage_seconds.clear()
        self._run(attempt, lambda: self._record_and_preview(attempt, initial, capture, transcribe))
        return True

    def decide(self, confirmation: Confirmation, decision: Decision) -> bool:
        """Consume a decision for the currently previewed candidate at most once."""
        if decision is not Decision.CONFIRM and decision is not Decision.REJECT:
            return False
        with self._lock:
            preview = self._valid_preview_locked()
            if preview is None or confirmation != preview.confirmation:
                return False
            attempt = self._attempt
            assert attempt is not None
            self._preview = None
            if decision is Decision.CONFIRM:
                if attempt.generation is not None:
                    attempt.generation.stop.set()
                self._state = State.PUBLIC_PLAYBACK
            else:
                attempt.rejected.add(preview.confirmation.candidate_id)
                self._state = State.GENERATING_AUDIO

        if decision is Decision.CONFIRM:
            self._run(attempt, lambda: self._deliver(attempt, preview))
        else:
            self._run(attempt, lambda: self._preview_after_rejection(attempt, preview.routes))
        return True

    def _preview_after_rejection(self, attempt: _Attempt, routes: PlaybackRoutes) -> None:
        while True:
            with self._lock:
                self._check_locked(attempt, State.GENERATING_AUDIO)
                available = attempt.available_options()
                if available:
                    break
                generation = attempt.generation
                if generation is None or generation.done.is_set():
                    self._finish_locked(State.CLARIFICATION_REQUIRED, attempt.question or "Please say that another way.")
                    return
                generation.updated.clear()
            self._wait_for_generation(attempt, generation.updated)
        self._preview_option(attempt, routes, available[0])

    def select_option(self, confirmation: Confirmation, index: int, *, by_stem: bool = False) -> bool:
        """Privately preview a ranked option and issue a fresh confirmation after playback."""
        if type(index) is not int:
            return False
        with self._lock:
            preview = self._valid_preview_locked()
            if preview is None or confirmation != preview.confirmation:
                return False
            attempt = self._attempt
            assert attempt is not None
            if index not in attempt.available_options():
                return False
            clip = preview.clip if attempt.suggestions[index].id == confirmation.candidate_id else None
            self._preview = None
            self._state = State.GENERATING_AUDIO
        self._run(attempt, lambda: self._preview_option(attempt, preview.routes, index, clip, by_stem=by_stem))
        return True

    def advance_scan(self, confirmation: Confirmation) -> bool:
        """Move past an unselected preview without rejecting or broadcasting it."""
        with self._lock:
            preview = self._valid_preview_locked()
            if (self._stem_mode is not StemMode.SCAN or preview is None or preview.confirmation != confirmation
                    or preview.stem_confirmation_option is not None):
                return False
            attempt = self._attempt
            active = self._active_option
            assert attempt is not None and active is not None
            next_option = next((index for index in attempt.available_options() if index > active), None)
            if next_option is None:
                self._finish_locked(State.IDLE, "No option selected.")
                return True
            self._preview = None
            self._state = State.GENERATING_AUDIO
        self._run(attempt, lambda: self._preview_option(attempt, preview.routes, next_option))
        return True

    def cancel(self, attempt_id: UUID) -> bool:
        with self._lock:
            attempt = self._attempt
            if attempt is None or attempt.id != attempt_id:
                return False
            attempt.stop.set()
            if self._state is State.AWAITING_CONFIRMATION:
                self._finish_locked(State.IDLE, "Cancelled.")
            return True

    def acknowledge(self) -> None:
        with self._lock:
            if self._state in (State.ERROR, State.CLARIFICATION_REQUIRED):
                self._finish_locked(State.IDLE, "")

    def _valid_preview_locked(self) -> _Preview | None:
        if self._state is not State.AWAITING_CONFIRMATION or self._preview is None:
            return None
        assert self._attempt is not None
        if self._attempt.stop.is_set():
            self._finish_locked(State.IDLE, "Cancelled.")
        elif self._clock() >= self._preview.confirmation.expires_at:
            self._finish_locked(State.IDLE, "Confirmation expired.")
        return self._preview

    def _finish_locked(self, state: State, message: str) -> None:
        if self._attempt is not None and self._attempt.generation is not None:
            self._attempt.generation.stop.set()
        self._preview = None
        self._attempt = None
        self._message = message
        self._state = state

    def _check_locked(self, attempt: _Attempt, expected: State) -> None:
        if self._attempt is not attempt or attempt.stop.is_set():
            raise _AttemptCancelled
        if self._state is not expected:
            raise RuntimeError("Unexpected workflow state.")

    def _advance(self, attempt: _Attempt, expected: State, target: State) -> None:
        with self._lock:
            self._check_locked(attempt, expected)
            self._state = target

    def _run(self, attempt: _Attempt, operation: Callable[[], None]) -> None:
        try:
            operation()
        except Exception as exc:
            with self._lock:
                if self._attempt is attempt:
                    if attempt.stop.is_set() or isinstance(exc, _AttemptCancelled):
                        self._finish_locked(State.IDLE, "Cancelled.")
                    else:
                        self._finish_locked(State.ERROR, self._error_message(exc))

    @contextmanager
    def _measure(self, stage: str):
        if not self._expose_details:
            yield
            return
        started = self._timing_clock()
        try:
            yield
        finally:
            elapsed = self._timing_clock() - started
            with self._lock:
                self._stage_seconds.setdefault(stage, elapsed)

    def _error_message(self, exc: Exception) -> str:
        if isinstance(exc, (AudioError, SynthesisError)):
            return str(exc)
        if isinstance(exc, TranscriptionError):
            return "Transcription failed. Check your OpenAI access, settings, and connection."
        if isinstance(exc, ReconstructionError):
            return "Reconstruction failed. Check your OpenAI access, settings, and connection."
        return f"The {self._state.value.replace('_', ' ')} step failed. Start a new recording to try again."

    def _record_and_preview(
        self, attempt: _Attempt, initial: State, capture: Callable[[_Attempt], AudioClip],
        transcribe: Callable[[AudioClip], Transcript] | None = None,
    ) -> None:
        with self._lock:
            self._check_locked(attempt, initial)
        routes = self._audio.output_routes()
        if attempt.stop.is_set():
            raise _AttemptCancelled
        with self._measure("capture"):
            recording = capture(attempt)
        self._advance(attempt, State.RECORDING, State.TRANSCRIBING)
        if self._expose_details:
            self._processing_started = self._timing_clock()
        try:
            with self._measure("transcription"):
                transcript = (transcribe or self._transcriber.transcribe)(recording)
        finally:
            del recording

        if self._expose_details and not transcript.simulated:
            with self._lock:
                self._check_locked(attempt, State.TRANSCRIBING)
                self._transcript = transcript.text
        if transcript.simulated or transcript.status != "transcribed" or not transcript.has_text:
            with self._lock:
                self._check_locked(attempt, State.TRANSCRIBING)
                self._finish_locked(State.CLARIFICATION_REQUIRED, "No speech was recognized. Please try again.")
            return

        self._advance(attempt, State.TRANSCRIBING, State.RECONSTRUCTING)
        with self._measure("reconstruction"):
            utterance = ReconstructionInput(original_transcript=transcript.text, language=transcript.language)
            if self._personalization is not None:
                try:
                    utterance = self._personalization.enrich(utterance)
                except ProfileError:
                    warn("The local profile could not be read. Reconstruction continued without it.", stacklevel=1)
            self._reconstruct(attempt, utterance)
        with self._lock:
            self._check_locked(attempt, State.RECONSTRUCTING)
            if not attempt.suggestions:
                self._finish_locked(State.CLARIFICATION_REQUIRED, attempt.question or "Please try again.")
                return
            if self._personalization is not None:
                attempt.transcript = (transcript.text, transcript.language)
            self._state = State.GENERATING_AUDIO
        self._preview_option(attempt, routes, 0)

    def _reconstruct(self, attempt: _Attempt, utterance: ReconstructionInput) -> None:
        stream = self._stream_options
        if stream is None:
            result = self._reconstructor.reconstruct(utterance)
            with self._lock:
                self._check_locked(attempt, State.RECONSTRUCTING)
                self._publish_options(attempt, utterance.original_transcript, result)
            return

        generation = _RankedGeneration()
        with self._lock:
            self._check_locked(attempt, State.RECONSTRUCTING)
            attempt.generation = generation

        def collect() -> None:
            try:
                for result in stream(utterance, generation.stop):
                    with self._lock:
                        if self._attempt is not attempt or attempt.stop.is_set() or generation.stop.is_set():
                            break
                        self._publish_options(attempt, utterance.original_transcript, result)
                        if attempt.suggestions:
                            generation.updated.set()
            except Exception as exc:
                generation.error = exc
            finally:
                with self._lock:
                    generation.done.set()
                    generation.updated.set()

        Thread(target=collect, name="offline-options", daemon=True).start()
        self._wait_for_generation(attempt, generation.updated)
        with self._lock:
            self._check_locked(attempt, State.RECONSTRUCTING)
            if generation.error is not None and not attempt.suggestions:
                raise generation.error

    @staticmethod
    def _wait_for_generation(attempt: _Attempt, ready: Event) -> None:
        while not attempt.stop.is_set():
            if ready.wait(0.025):
                return
        raise _AttemptCancelled

    def _publish_options(self, attempt: _Attempt, transcript: str, result: ReconstructionResult) -> None:
        if result.original_transcript != transcript:
            raise ReconstructionError("The reconstruction did not match the current transcript.")
        existing = tuple(item.proposed_sentence for item in attempt.suggestions)
        incoming = tuple(item.proposed_sentence for item in result.suggestions)
        if incoming[:len(existing)] != existing:
            raise ReconstructionError("The reconstruction changed an earlier option.")
        # Keep the identity the user already heard as additional options arrive.
        attempt.suggestions += result.suggestions[len(existing):]
        attempt.question = result.clarification_question
        if self._expose_details:
            self._ranked_options = incoming
            self._alternatives = tuple(attempt.suggestions[index].proposed_sentence
                                       for index in attempt.available_options() if index != self._active_option)

    def _preview_option(
        self, attempt: _Attempt, routes: PlaybackRoutes, index: int, clip: AudioClip | None = None,
        *, by_stem: bool = False,
    ) -> None:
        with self._lock:
            self._check_locked(attempt, State.GENERATING_AUDIO)
            suggestion = attempt.suggestions[index]
            if self._expose_details or self._stem_mode is not None:
                self._active_option = index
            if self._expose_details:
                self._candidate = suggestion.proposed_sentence
                self._alternatives = tuple(attempt.suggestions[other].proposed_sentence
                                           for other in attempt.available_options() if other != index)
        if clip is None:
            with self._measure("synthesis"):
                synthesized = self._synthesizer.synthesize(suggestion.proposed_sentence, attempt.stop)
                clip = AudioClip(synthesized.samples.copy(), synthesized.sample_rate)
                clip.samples.setflags(write=False)
        private_clip = clip
        stem_confirmation = None
        if self._stem_mode is not None:
            stem_confirmation = index if by_stem else None
            private_clip = self._with_stem_cues(attempt, clip, index, by_stem)
        with self._lock:
            self._check_locked(attempt, State.GENERATING_AUDIO)
            if self._processing_started is not None and self._processing_seconds is None:
                ready_at = self._timing_clock()
                self._processing_seconds = ready_at - self._processing_started
                if attempt.last_voice_at is not None:
                    self._speech_to_preview_seconds = ready_at - attempt.last_voice_at
        self._advance(attempt, State.GENERATING_AUDIO, State.PRIVATE_PLAYBACK)
        with self._measure("private_playback"):
            self._audio.play_preview(routes, private_clip, attempt.stop)
        with self._lock:
            self._check_locked(attempt, State.PRIVATE_PLAYBACK)
            seconds = self._confirmation_seconds
            if self._stem_mode is StemMode.REVIEW:
                seconds = max(5.0, seconds)
            confirmation = Confirmation(attempt.id, suggestion.id, self._clock() + seconds)
            self._preview = _Preview(confirmation, routes, clip, suggestion.proposed_sentence, stem_confirmation)
            self._state = State.AWAITING_CONFIRMATION

    def _with_stem_cues(self, attempt: _Attempt, clip: AudioClip, index: int, by_stem: bool) -> AudioClip:
        patterns = ("once", "twice", "three times")
        if self._stem_mode is StemMode.REVIEW:
            prompt = None
        elif self._stem_mode is StemMode.SCAN:
            prompt = "Press once again to speak." if by_stem else "Press once to choose this option."
        elif by_stem:
            prompt = f"Press {patterns[index]} again to speak."
        else:
            choices = ", or ".join(f"{patterns[option]} for option {option + 1}"
                                   for option in attempt.available_options())
            prompt = f"Press {choices}."
        intro = self._option_announcements.get(index)
        if intro is None:
            intro = self._synthesizer.synthesize(f"Option {index + 1}.", attempt.stop)
            self._option_announcements[index] = intro
        channels = clip.samples.shape[1]
        samples = [intro.for_playback(clip.sample_rate, channels), clip.samples]
        if prompt is not None:
            outro = self._synthesizer.synthesize(prompt, attempt.stop)
            samples.append(outro.for_playback(clip.sample_rate, channels))
        return AudioClip(np.concatenate(samples), clip.sample_rate)

    def _deliver(self, attempt: _Attempt, preview: _Preview) -> None:
        with self._lock:
            self._check_locked(attempt, State.PUBLIC_PLAYBACK)
        with self._measure("public_playback"):
            self._audio._play_confirmed(preview.routes, preview.clip, attempt.stop)
        with self._lock:
            self._check_locked(attempt, State.PUBLIC_PLAYBACK)
            message = "Delivered."
            if self._personalization is not None and attempt.transcript is not None:
                transcript, language = attempt.transcript
                try:
                    self._personalization.remember(transcript, preview.sentence, language)
                except ProfileError:
                    message = "Delivered. The local profile could not be updated."
            self._finish_locked(State.IDLE, message)
