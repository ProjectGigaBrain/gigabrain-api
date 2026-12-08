"""The Twin's vote: what a reclassified requirement keeps, its subtype and the language of its motive.

Found in a test with the real model (08/12/2026): every requirement the vote turned from FR into NFR was saved
without a constraint card, one with the subtype "usabilidade", and the motive of the votes the expert agreed with
was in English in a Portuguese meeting.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from gigabrain import requirement_format
from gigabrain.agents.twin import DigitalTwin
from gigabrain.council import open_context
from gigabrain.providers import SimulatedProvider

DRAFT = {
    "index": 0, "title": "TVs", "statement": "O sistema deve ser responsivo para TVs.", "ears_pattern": "ubiquitous",
    "story": {"role": "loja", "goal": "usar o sistema na TV do balcão", "benefit": "atender no balcão"},
    "constraint": None, "acceptance_criteria": [], "class": "FR", "subtype": None, "topic": "plataformas", "turns": ["T4"],
}
UTTERANCES = {"T4": "As lojas têm televisões no balcão, então o sistema tem que ser responsivo para TVs."}


class ReclassifiesAsUsability(SimulatedProvider):
    """The vote turns the FR into an NFR and writes the subtype as a word, as the real model did."""

    def _twin_decide(self, messages):
        return {**super()._twin_decide(messages), "save": True, "class": "NFR", "subtype": "usabilidade"}


class GivesNoCard(ReclassifiesAsUsability):
    def _twin_card(self, messages):
        return {}


class TestVote(unittest.TestCase):
    def twin(self, provider) -> DigitalTwin:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), provider, validation=False)
        self.addCleanup(ctx.db.close)
        return DigitalTwin(ctx)

    def test_a_requirement_turned_into_an_nfr_gets_a_constraint_card(self):
        decision = self.twin(ReclassifiesAsUsability()).decide(DRAFT, {"action": "fix", "links": []}, UTTERANCES, "pt")
        self.assertEqual((decision["class"], decision["subtype"]), ("NFR", "US"))
        self.assertIsNone(decision["story"])
        saved = requirement_format.normalize({**DRAFT, **{k: decision[k] for k in ("statement", "class", "subtype", "story", "constraint")}})
        self.assertTrue(requirement_format.check(saved)["card_complete"])

    def test_without_a_usable_card_it_is_saved_as_before(self):
        decision = self.twin(GivesNoCard()).decide(DRAFT, {"action": "fix", "links": []}, UTTERANCES, "pt")
        self.assertEqual((decision["class"], decision["subtype"]), ("NFR", "US"))
        self.assertNotIn("constraint", decision)

    def test_a_vote_that_keeps_the_class_asks_for_no_card(self):
        provider = SimulatedProvider()
        calls = []
        original = provider.complete_json
        provider.complete_json = lambda role, *a, **k: calls.append(role) or original(role, *a, **k)
        self.twin(provider).decide(DRAFT, {"action": "fix", "links": []}, UTTERANCES, "pt")
        self.assertEqual(calls, ["twin_decide"])

    def test_the_motive_of_an_agreed_vote_is_in_the_language_of_the_meeting(self):
        twin = self.twin(SimulatedProvider())
        self.assertEqual(twin.decide(DRAFT, {"action": "keep", "links": []}, UTTERANCES, "pt")["motive"],
                         "o especialista concordou com o rascunho")
        self.assertEqual(twin.decide(DRAFT, {"action": "keep", "links": []}, UTTERANCES, "en")["motive"],
                         "the expert agreed with the draft")


class TestSubtype(unittest.TestCase):
    def test_a_name_becomes_its_code_and_an_unknown_one_other(self):
        for value, code in [("usabilidade", "US"), ("Portability", "PO"), ("po", "PO"), ("segurança", "SE"),
                            ("desempenho", "PE"), ("algo que não existe", "OT"), (None, None)]:
            self.assertEqual(requirement_format.subtype_code(value), code, value)

    def test_normalize_never_keeps_a_subtype_that_does_not_exist(self):
        self.assertEqual(requirement_format.normalize({"statement": "x", "class": "NFR", "subtype": "usabilidade"})["subtype"], "US")
        self.assertIsNone(requirement_format.normalize({"statement": "x", "class": "FR", "subtype": "PE"})["subtype"])


if __name__ == "__main__":
    unittest.main()
