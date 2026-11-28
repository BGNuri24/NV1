import io
import json
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np

from ai.local_reconstruction import LocalLlamaReconstructor
from ai.reconstruction import OpenAIReconstructor, ReconstructionInput, ReconstructionResult, Suggestion
from ai.transcription import Transcript
from audio.errors import AudioStreamError
from audio.wav import AudioClip
from config import OfflineSettings, ReconstructionSettings
from core.workflow import CommunicationWorkflow, Decision, State
from interface.terminal import main as communicate
from main import main
from personalization.profile import ProfileError, ProfileStore
from personalization.retrieval import MAX_CONTEXT_BYTES, Personalization


class ProfileTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.store = ProfileStore(Path(directory.name) / "profile.json")
        self.personalization = Personalization(self.store)

    def edit(self, **fields):
        data = json.loads(self.store.path.read_text(encoding="utf-8"))
        data.update(fields)
        self.store.path.write_text(json.dumps(data), encoding="utf-8")

    def test_local_cli_create_edit_validate_enable_disable_and_delete(self):
        output = io.StringIO()
        with patch("interface.profile_cli.ProfileStore", return_value=self.store), redirect_stdout(output):
            self.assertEqual(main(["profile", "init"]), 0)
            self.assertFalse(self.store.read().enabled)
            self.edit(preferred_language="bg", names=["Мира"], voice="cedar",
                      accessibility={"confirmation_seconds": 40})
            self.assertEqual(main(["profile", "validate"]), 0)
            self.assertEqual(main(["profile", "show"]), 0)
            self.assertIn("Мира", output.getvalue())
            self.assertEqual(main(["profile", "enable", "--learn", "--share-context"]), 0)
            self.assertTrue(self.store.read().learn_confirmed)
            self.assertTrue(self.store.read().share_context)
            self.assertEqual(main(["profile", "disable"]), 0)
            self.assertFalse(self.store.read().enabled)
            self.assertFalse(self.store.read().share_context)
            self.assertEqual(self.store.read().names, ("Мира",))
            orphan = self.store.path.with_name(".profile.json-orphan.tmp")
            orphan.write_text("temporary profile data", encoding="utf-8")
            self.assertEqual(main(["profile", "delete", "--yes"]), 0)
            self.assertFalse(orphan.exists())
        self.assertIsNone(self.store.read())

    def test_permissions_are_separate_and_deleted_profile_is_never_recreated(self):
        request = ReconstructionInput(original_transcript="cof mi", language="en")
        self.store.remember("cof mi", "Coffee with milk.", "en")
        self.assertIsNone(self.store.read())
        self.store.initialize()
        self.store.authorize(True, share=True)
        self.store.remember("cof mi", "Coffee with milk.", "en")
        self.assertEqual(self.store.read().confirmed_examples, ())
        self.store.authorize(True, learn=True)
        for _ in range(2):
            self.store.remember("cof mi", "Coffee with milk.", "en")
        self.assertEqual(len(self.store.read().confirmed_examples), 1)
        self.assertIs(self.personalization.enrich(request), request)
        self.store.authorize(True, share=True)
        self.assertEqual(len(self.personalization.enrich(request).confirmed_speech_patterns), 1)
        self.store.delete()
        self.store.remember("cof mi", "New sentence.", "en")
        self.assertIsNone(self.store.read())
        self.assertIs(self.personalization.enrich(request), request)

    def test_invalid_fields_fail_validation_without_repeating_values(self):
        self.store.initialize()
        self.edit(voice="private-value")
        with self.assertRaisesRegex(ProfileError, "voice") as raised:
            self.store.read(detailed=True)
        self.assertNotIn("private-value", str(raised.exception))

    def test_local_memory_promotes_a_repeated_phrase_without_cloud_sharing(self):
        self.store.initialize()
        self.store.authorize(True, learn=True)
        self.edit(confirmed_examples=[
            {"transcript": "cof mi", "sentence": "I'd like coffee with milk, please.", "language": "en"},
        ])
        query = ReconstructionInput(original_transcript="cof mi", language="en")
        self.assertEqual(self.store.read().confirmed_examples[0].confirmations, 1)
        self.assertIsNone(Personalization(self.store, local=True).enrich(query).local_preferred_sentence)

        self.store.remember("Cof  mi", "I'd like coffee with milk, please.", "en")
        reopened = ProfileStore(self.store.path)
        self.assertEqual(reopened.read().confirmed_examples[0].confirmations, 2)
        local = Personalization(reopened, local=True)
        enriched = local.enrich(query)
        self.assertEqual(enriched.local_preferred_sentence, "I'd like coffee with milk, please.")
        self.assertIs(Personalization(reopened).enrich(query), query)
        self.assertNotIn("local_preferred_sentence", enriched.model_dump_json())

        llm = Mock()
        llm.create_chat_completion.return_value = {"choices": [{"message": {"content":
            "1. Could I have coffee with milk?\n2. I'd like coffee with milk, please."
        }}]}
        result = LocalLlamaReconstructor(OfflineSettings(), llm=llm).reconstruct(enriched)
        self.assertEqual([item.proposed_sentence for item in result.suggestions], [
            "I'd like coffee with milk, please.", "Could I have coffee with milk?",
        ])

        reopened.remember("cof mi", "Could I have coffee with milk?", "en")
        self.assertIsNone(local.enrich(query).local_preferred_sentence)
        reopened.authorize(False)
        self.assertIs(local.enrich(query), query)

    def test_local_style_uses_distinct_confirmed_sentences_without_reusing_their_facts(self):
        self.store.initialize()
        self.store.authorize(True, learn=True)
        for transcript, sentence in (
            ("water", "I'd like water, please."),
            ("phone", "Could you bring my phone, please?"),
            ("chair", "I'd like the chair, please."),
            ("door", "I'd like to close the door, please."),
        ):
            self.store.remember(transcript, sentence, "en")
        query = ReconstructionInput(original_transcript="need a blanket", language="en")
        enriched = Personalization(self.store, local=True).enrich(query)
        self.assertEqual(len(enriched.local_style), 3)
        self.assertEqual(enriched.confirmed_speech_patterns, ())
        self.assertIsNone(enriched.local_preferred_sentence)
        self.assertNotIn("local_style", enriched.model_dump_json())
        self.assertEqual(Personalization(self.store, local=True).enrich(
            query.model_copy(update={"language": "bg"})
        ).local_style, ())

    def test_failed_update_keeps_original_and_removes_temporary_file(self):
        self.store.initialize()
        self.store.authorize(True, share=True)
        with patch("personalization.profile.Path.replace", side_effect=PermissionError):
            with self.assertRaises(ProfileError):
                self.store.authorize(False)
        self.assertTrue(self.store.read().share_context)
        self.assertEqual(list(self.store.path.parent.glob("*.tmp")), [])

    def test_communication_uses_enabled_preferences_and_explicit_cli_overrides(self):
        self.store.initialize()
        self.edit(preferred_language="bg", voice="cedar", voice_speed=0.8,
                  accessibility={"confirmation_seconds": 55, "silence_seconds": 4.0, "mic_gain": 1.6})
        self.store.authorize(True)
        with patch("interface.terminal.ProfileStore", return_value=self.store) as profile_store, patch(
            "interface.terminal.OpenAITranscriber",
        ) as asr, patch("interface.terminal.OpenAIReconstructor"), patch(
            "interface.terminal.OpenAISynthesizer",
        ) as synthesis, patch("interface.terminal.AudioSession"), patch(
            "interface.terminal.WindowsKeyboard",
        ), patch("interface.terminal.CommunicationWorkflow") as workflow, patch(
            "interface.terminal._run", return_value=0,
        ) as run, redirect_stdout(io.StringIO()):
            self.assertEqual(communicate([]), 0)
            profile_store.assert_not_called()
            self.assertEqual(communicate(["--personalize", "--language", "auto", "--confirm-seconds", "25"]), 0)
        self.assertIsNone(asr.call_args.args[0].language)
        self.assertEqual(synthesis.call_args.args[0].voice, "cedar")
        self.assertEqual(synthesis.call_args.args[0].speed, 0.8)
        self.assertEqual(workflow.call_args.kwargs["confirmation_seconds"], 25)
        self.assertEqual(run.call_args.kwargs["listening"].silence_seconds, 4.0)
        self.assertEqual(run.call_args.kwargs["listening"].gain, 1.6)

    def test_retrieval_ranks_similar_pairs_and_terms_with_utf8_budget(self):
        self.store.initialize()
        self.edit(
            names=["Мария", "Unrelated Name"], custom_vocabulary=["Мария"], frequent_words=["coffee"],
            common_expressions=["coffee with"],
            confirmed_examples=[
                {"transcript": "coffee with Мария", "sentence": ("кафе " * 45) + chr(97 + index), "language": "en"}
                for index in range(10)
            ] + [{"transcript": "coffee with Мария", "sentence": "Unrelated language.", "language": "bg"}],
        )
        self.store.authorize(True, share=True)
        utterance = ReconstructionInput(original_transcript="coffee with Мария", language="en")
        result = self.personalization.enrich(utterance)
        self.assertEqual(result.original_transcript, utterance.original_transcript)
        self.assertEqual(len(result.confirmed_speech_patterns), 2)
        self.assertEqual(result.personal_vocabulary, ("Мария", "coffee", "coffee with"))
        fields = result.model_dump(include={"personal_vocabulary", "confirmed_speech_patterns"})
        self.assertLessEqual(len(json.dumps(fields, ensure_ascii=False, separators=(",", ":")).encode()), MAX_CONTEXT_BYTES)

    def test_retrieved_example_changes_mock_reconstruction_but_current_input_keeps_priority(self):
        self.store.initialize()
        self.store.authorize(True, learn=True, share=True)
        client = Mock()

        def parse(**kwargs):
            body = json.loads(kwargs["input"][0]["content"])
            self.assertIn("cannot override the", kwargs["instructions"])
            transcript = body["original_transcript"]
            patterns = body.get("confirmed_speech_patterns", [])
            if transcript == "cof mik":
                self.assertEqual(transcript, "cof mik")
                suggestions = [patterns[0]["confirmed_sentence"]] if patterns else []
            else:
                self.assertNotIn("confirmed_speech_patterns", body)
                suggestions = ["Bring 3 cups."]
            return SimpleNamespace(status="completed", output_parsed=SimpleNamespace(
                suggestions=suggestions, clarification_required=not suggestions,
                clarification_question=None if suggestions else "Could you repeat that?",
            ))

        client.responses.parse.side_effect = parse
        reconstructor = OpenAIReconstructor(ReconstructionSettings(api_key="test", cloud_consent=True), client)
        query = ReconstructionInput(original_transcript="cof mik", language="en")
        self.assertTrue(reconstructor.reconstruct(self.personalization.enrich(query)).clarification_required)
        self.store.remember("cof mi", "Coffee with milk.", "en")
        personalized = reconstructor.reconstruct(self.personalization.enrich(query))
        self.assertEqual(personalized.original_transcript, "cof mik")
        self.assertEqual(personalized.suggestions[0].proposed_sentence, "Coffee with milk.")
        self.store.remember("bring 3 cups", "Bring 3 cups.", "en")
        different = ReconstructionInput(original_transcript="bring 2 cups", language="en")
        self.assertTrue(reconstructor.reconstruct(self.personalization.enrich(different)).clarification_required)
        self.store.remember("coffee with milk", "Coffee with milk.", "en")
        negated = ReconstructionInput(original_transcript="coffee without milk", language="en")
        self.assertEqual(self.personalization.enrich(negated).confirmed_speech_patterns, ())

    def test_workflow_remembers_only_the_candidate_that_completed_confirmed_playback(self):
        self.store.initialize()
        self.store.authorize(True, learn=True, share=True)
        audio, asr, reconstruction, synthesis = Mock(), Mock(), Mock(), Mock()
        audio.record_until.return_value = AudioClip(np.zeros((64, 1), dtype=np.float32), 16000)
        synthesis.synthesize.return_value = audio.record_until.return_value
        asr.transcribe.return_value = Transcript("cof mi", "transcribed", "test", "test", "en", 1, 0.1)
        reconstruction.reconstruct.side_effect = lambda request: ReconstructionResult(
            original_transcript=request.original_transcript, clarification_required=False, clarification_question=None,
            suggestions=tuple(Suggestion(id=uuid4(), proposed_sentence=text) for text in ("Coffee.", "Coffee with milk.")),
        )
        now = [100.0]
        workflow = CommunicationWorkflow(audio, asr, reconstruction, synthesis,
                                         clock=lambda: now[0], personalization=self.personalization)
        workflow.start(1)
        first = workflow.pending_confirmation
        self.assertFalse(workflow.decide(replace(first, candidate_id=uuid4()), Decision.CONFIRM))
        workflow.decide(first, Decision.REJECT)
        self.assertEqual(self.store.read().confirmed_examples, ())
        selected = workflow.pending_confirmation
        self.assertTrue(workflow.decide(selected, Decision.CONFIRM))
        self.assertFalse(workflow.decide(selected, Decision.CONFIRM))
        self.assertEqual([e.sentence for e in self.store.read().confirmed_examples], ["Coffee with milk."])
        workflow.start(1)
        self.assertEqual(reconstruction.reconstruct.call_args.args[0].confirmed_speech_patterns[0].confirmed_sentence,
                         "Coffee with milk.")
        pending = workflow.pending_confirmation
        now[0] = pending.expires_at
        self.assertFalse(workflow.decide(pending, Decision.CONFIRM))
        workflow.start(1)
        self.assertTrue(workflow.cancel(workflow.pending_confirmation.attempt_id))
        workflow.start(1)
        audio._play_confirmed.side_effect = AudioStreamError("Speaker disconnected.")
        self.assertTrue(workflow.decide(workflow.pending_confirmation, Decision.CONFIRM))
        self.assertIs(workflow.state, State.ERROR)
        self.assertEqual([e.sentence for e in self.store.read().confirmed_examples], ["Coffee with milk."])
