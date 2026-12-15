"""The Critic's save gate assesses the requirement as it will be saved, card included.

Found on 10/12/2026 (blitdraft, llm-realistic, council with validation): when the vote turns an FR into an NFR,
`twin.card` writes the constraint card and `meeting._save` keeps it, but the artefact assessed before saving
copied only the statement, the class and the subtype of the vote. The requirement was recorded as failing
"no constraint card" while the repository report passed it, and strict mode would have discarded it.
"""

from __future__ import annotations

import os
import tempfile
import unittest

from gigabrain.agents.twin import DigitalTwin
from gigabrain.council import open_context
from gigabrain.providers import SimulatedProvider
from tests.test_vote_fixes import DRAFT, UTTERANCES, GivesNoCard, ReclassifiesAsUsability

PROJECT = {"id": "p1", "language": "pt", "turns": [{"id": "T4", "speaker": "Client", "text": UTTERANCES["T4"]}]}
RECOMMENDATION = {"action": "fix", "links": []}


class TestSaveGateSeesTheCard(unittest.TestCase):
    def saving_check(self, provider) -> tuple[dict, dict]:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), provider)
        self.addCleanup(ctx.db.close)
        final = DigitalTwin(ctx).decide(DRAFT, RECOMMENDATION, UTTERANCES, "pt")
        return final, ctx.critic.for_saving(DRAFT, RECOMMENDATION, final, PROJECT, None)

    @staticmethod
    def card_findings(check: dict) -> list[dict]:
        return [f for f in check["findings"] if f["check_id"] == "structure.constraint_card"]

    def test_the_card_the_vote_made_is_assessed(self):
        final, check = self.saving_check(ReclassifiesAsUsability())
        self.assertEqual(final["class"], "NFR")
        self.assertTrue(final["constraint"])
        self.assertEqual(self.card_findings(check), [])

    def test_an_nfr_saved_without_a_card_still_fails(self):
        final, check = self.saving_check(GivesNoCard())
        self.assertNotIn("constraint", final)
        self.assertEqual([f["severity"] for f in self.card_findings(check)], ["major"])

    def test_the_report_before_the_vote_stands_when_nothing_changed(self):
        # Review of 15/12/2026: with no reclassification and a vote that changed nothing, what is saved is what was
        # assessed before the vote, so that report stands for it: no new assessment, nor a new call to the judge.
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), SimulatedProvider())
        self.addCleanup(ctx.db.close)
        keep = {"action": "keep", "links": []}
        guidance = ctx.critic.guide(DRAFT, keep, PROJECT)
        final = {"save": True, "statement": DRAFT["statement"], "class": DRAFT["class"], "subtype": DRAFT["subtype"], "links": []}
        self.assertIs(ctx.critic.for_saving(DRAFT, keep, final, PROJECT, guidance), guidance)


if __name__ == "__main__":
    unittest.main()
