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


if __name__ == "__main__":
    unittest.main()
