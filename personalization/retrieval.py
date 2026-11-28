"""Select a small amount of relevant, user-authorized reconstruction context."""

import json
import re
from difflib import SequenceMatcher
from unicodedata import normalize

from ai.reconstruction import ConfirmedSpeechPattern, ReconstructionInput, preserves_literal_details
from personalization.profile import ProfileStore, SpeechExample

MAX_PATTERNS = 3
MAX_HINTS = 6
MAX_CONTEXT_BYTES = 1200
_WORDS = re.compile(r"[^\W_]+", re.UNICODE)
_CONTRACTIONS = re.compile(
    r"\b(?:i|you|he|she|it|we|they|that|what|there|who)['’](?:m|re|ve|ll|d|s)\b|n['’]t\b"
)


def _words(text: str) -> list[str]:
    return _WORDS.findall(normalize("NFKC", text).casefold())


def _ratio(left: str, right: str) -> float:
    return SequenceMatcher(None, left, right).ratio()


def _trigrams(text: str) -> set[str]:
    return {text[index:index + 3] for index in range(len(text) - 2)}


def _context_size(hints: list[str], patterns: list[ConfirmedSpeechPattern]) -> int:
    value = {"personal_vocabulary": hints, "confirmed_speech_patterns": [p.model_dump() for p in patterns]}
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def _local_style(examples: tuple[SpeechExample, ...], language: str | None) -> tuple[str, ...]:
    if language not in (None, "en"):
        return ()
    sentences = {
        " ".join(example.sentence.casefold().split())
        for example in examples if example.language in (None, "en")
    }
    if len(sentences) < 3:
        return ()
    styles = []
    if 4 * sum(len(_words(sentence)) <= 10 for sentence in sentences) >= 3 * len(sentences):
        styles.append("Prefer short, direct wording when it preserves the current meaning.")
    if 4 * sum(bool(_CONTRACTIONS.search(sentence)) for sentence in sentences) >= 3 * len(sentences):
        styles.append("Prefer natural contractions when they fit the current wording.")
    if 4 * sum("please" in _words(sentence) for sentence in sentences) >= 3 * len(sentences):
        styles.append("For requests, prefer a polite phrasing when appropriate.")
    return tuple(styles)


class Personalization:
    def __init__(self, store: ProfileStore, *, local: bool = False) -> None:
        self.store = store
        self.local = local

    def enrich(self, utterance: ReconstructionInput) -> ReconstructionInput:
        profile = self.store.read()
        if profile is None or not profile.enabled or not (self.local or profile.share_context):
            return utterance
        # Skip unusually long input instead of doing fuzzy comparisons over paragraphs.
        if len(utterance.original_transcript) > 1000:
            return utterance
        tokens = _words(utterance.original_transcript)
        if not tokens:
            return utterance
        query = " ".join(tokens)
        literal_query = " ".join(utterance.original_transcript.casefold().split())
        query_grams = _trigrams(query)
        patterns = []
        exact_matches = []
        for example in profile.confirmed_examples:
            if utterance.language and example.language and utterance.language != example.language:
                continue
            source = " ".join(_words(example.transcript))
            if self.local and literal_query == " ".join(example.transcript.casefold().split()):
                exact_matches.append(example)
            if source == query:
                score = 1.0
            elif min(len(query), len(source)) >= 5 and 2 * min(len(query), len(source)) >= max(len(query), len(source)):
                source_grams = _trigrams(source)
                score = 2 * len(query_grams & source_grams) / (len(query_grams) + len(source_grams))
            else:
                continue
            if score >= 0.72 and preserves_literal_details(
                utterance.original_transcript, example.sentence, utterance.language or example.language,
            ):
                patterns.append((score, example))

        selected_patterns = list(utterance.confirmed_speech_patterns)
        selected_hints = list(utterance.personal_vocabulary)
        for _, example in sorted(reversed(patterns), key=lambda match: (match[0], match[1].confirmations), reverse=True):
            if len(selected_patterns) >= MAX_PATTERNS:
                break
            pattern = ConfirmedSpeechPattern(
                original_transcript=example.transcript, confirmed_sentence=example.sentence,
            )
            if (pattern not in selected_patterns
                    and _context_size(selected_hints, [*selected_patterns, pattern]) <= MAX_CONTEXT_BYTES):
                selected_patterns.append(pattern)

        hints = []
        fragments_by_width: dict[int, set[str]] = {}
        for hint in (*profile.names, *profile.custom_vocabulary, *profile.frequent_words, *profile.common_expressions):
            parts = _words(hint)
            if not parts:
                continue
            phrase = " ".join(parts)
            if f" {phrase} " in f" {query} ":
                score = 1.0
            else:
                width = len(parts)
                if width not in fragments_by_width:
                    fragments_by_width[width] = {
                        " ".join(tokens[index:index + width]) for index in range(len(tokens) - width + 1)
                    }
                score = max((
                    _ratio(phrase, fragment) for fragment in fragments_by_width[width]
                    if min(len(phrase), len(fragment)) >= 4 and abs(len(phrase) - len(fragment)) <= 2
                ), default=0.0)
            if score >= 0.80:
                hints.append((score, hint))
        known = {hint.casefold() for hint in selected_hints}
        for _, hint in sorted(hints, key=lambda match: match[0], reverse=True):
            if len(selected_hints) >= MAX_HINTS:
                break
            if (hint.casefold() not in known
                    and _context_size([*selected_hints, hint], selected_patterns) <= MAX_CONTEXT_BYTES):
                selected_hints.append(hint)
                known.add(hint.casefold())

        preferred = None
        if exact_matches and len({" ".join(match.sentence.casefold().split()) for match in exact_matches}) == 1:
            best = max(exact_matches, key=lambda example: example.confirmations)
            if best.confirmations >= 2 and preserves_literal_details(
                utterance.original_transcript, best.sentence, utterance.language or best.language,
            ):
                preferred = best.sentence
        return utterance.model_copy(update={
            "personal_vocabulary": tuple(selected_hints),
            "confirmed_speech_patterns": tuple(selected_patterns),
            "local_preferred_sentence": preferred,
            "local_style": _local_style(profile.confirmed_examples, utterance.language) if self.local else (),
        })

    def remember(self, transcript: str, sentence: str, language: str | None) -> None:
        self.store.remember(transcript, sentence, language)
