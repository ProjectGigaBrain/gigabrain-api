"""Before the vote, a reclassified requirement is not asked for the card of its new class.

Found on 10/12/2026 (blitdraft, llm-realistic, council with validation): when the council recommends turning an
FR into an NFR (or back), the card of the new class does not exist yet, because twin.card writes it in the vote.
The gate of the recommendation and the report before the vote still asked for it: 5 of the 14 returns of the run
sent a recommendation back to the council for a missing constraint card, and the vote was guided by it.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from gigabrain.agents.critic import ValidationSettings
from gigabrain.agents.twin import DigitalTwin
from gigabrain.council import Council, open_context
from gigabrain.providers import SimulatedProvider
from gigabrain.validation import Envelope, ValidationEngine, host
from tests.test_vote_fixes import DRAFT as VOTE_DRAFT
from tests.test_vote_fixes import UTTERANCES, GivesNoCard

# The draft of test_vote_fixes with acceptance criteria, so that the card is the only thing a gate may object to.
DRAFT = {**VOTE_DRAFT, "acceptance_criteria": [
    "Dado que a loja abre o sistema numa TV do balcão, quando a tela carrega, então o sistema ajusta o layout à tela da TV.",
    "Dado que a loja abre o sistema num computador, quando a tela carrega, então o sistema mostra o layout de computador.",
]}

PROJECT = {"id": "p1", "language": "pt", "turns": [{"id": "T4", "speaker": "Client", "text": UTTERANCES["T4"]}]}
TO_NFR = {"action": "fix", "statement": DRAFT["statement"], "class": "NFR", "subtype": "US", "links": []}
CARD = {"quality": "usabilidade", "scope": "o sistema nas TVs do balcão", "measure": "layout legível numa TV de 32 polegadas"}
NFR_DRAFT = {**DRAFT, "class": "NFR", "subtype": "US", "story": None, "constraint": CARD}
TO_FR = {"action": "fix", "statement": DRAFT["statement"], "class": "FR", "subtype": None, "links": []}
# The same FR with a generic role in its story, and a recommendation that rewrites it and keeps it an FR.
USER_DRAFT = {**DRAFT, "story": {**DRAFT["story"], "role": "usuário"}}
STAYS_FR = {**TO_FR, "statement": "O sistema deve ajustar o layout à tela das TVs do balcão."}


class Leader:
    """Stands for the council: records each time the Critic sends a recommendation back."""

    def __init__(self, answer: dict):
        self.answer, self.returns = answer, []

    def consult_draft(self, draft, utterances, language="en", feedback=None):
        self.returns.append(feedback)
        return self.answer


class RecordsWhatTheJudgeReads(SimulatedProvider):
    def __init__(self):
        super().__init__()
        self.stories = []

    def _critic_judge(self, messages):
        self.stories.append(json.loads(messages[-1]["content"])["requirement"]["story"])
        return super()._critic_judge(messages)


class QualityCallsItAnNfr(GivesNoCard):
    """The quality expert turns the FR draft into an NFR, and the vote follows it without a usable card."""

    def _expert_quality(self, messages):
        return {"class": "NFR", "subtype": "US", "motive": "it is about how the system is used"}


def checks(report: dict | None) -> list[str]:
    return [f["check_id"] for f in (report or {}).get("findings") or []]


class TestCardBeforeTheVote(unittest.TestCase):
    def critic(self, provider=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), provider or SimulatedProvider())
        self.addCleanup(ctx.db.close)
        return ctx, ctx.critic

    @staticmethod
    def reports_of(critic) -> list:
        """The reports the Critic writes from now on."""
        reports, assess = [], critic.assess
        critic.assess = lambda *a, **k: reports.append(assess(*a, **k)) or reports[-1]
        return reports

    def test_the_gate_of_a_recommendation_to_nfr_does_not_ask_for_the_card(self):
        # Alone, the missing card leaves Conforming at the threshold; in the run it added to other findings
        # and sent the recommendation back. Here the report itself is what is looked at.
        _, critic = self.critic()
        reports = self.reports_of(critic)
        critic.gate_recommendation(Leader(TO_NFR), DRAFT, TO_NFR, UTTERANCES, PROJECT)
        self.assertNotIn("structure.constraint_card", [f.check_id for f in reports[0].all_findings()])
        self.assertIn("twin.card", reports[0].checks_skipped["structure.constraint_card"])

    def test_the_report_before_the_vote_does_not_ask_for_the_card(self):
        _, critic = self.critic()
        self.assertNotIn("structure.constraint_card", checks(critic.guide(DRAFT, TO_NFR, PROJECT)))

    def test_a_recommendation_to_fr_is_not_sent_back_for_a_story(self):
        _, critic = self.critic()
        leader = Leader(TO_FR)
        critic.gate_recommendation(leader, NFR_DRAFT, TO_FR, UTTERANCES, PROJECT)
        self.assertEqual(leader.returns, [])
        self.assertNotIn("structure.story_format", checks(critic.guide(NFR_DRAFT, TO_FR, PROJECT)))

    def test_an_nfr_that_stays_an_nfr_is_still_asked_for_its_card(self):
        _, critic = self.critic()
        without_card = {**NFR_DRAFT, "constraint": None}
        rewrite = {**TO_NFR, "statement": "O sistema deve ser legível em TVs de 32 polegadas."}
        self.assertIn("structure.constraint_card", checks(critic.guide(without_card, rewrite, PROJECT)))

    def test_at_the_save_gate_a_missing_card_is_still_reported(self):
        # The vote reclassifies but writes no usable card: the report before the vote, which skipped the
        # card, must not stand for the assessment of what is saved.
        ctx, critic = self.critic(GivesNoCard())
        guidance = critic.guide(DRAFT, TO_NFR, PROJECT)
        final = DigitalTwin(ctx).decide(DRAFT, TO_NFR, UTTERANCES, "pt", guidance)
        self.assertNotIn("constraint", final)
        check = critic.for_saving(DRAFT, TO_NFR, final, PROJECT, guidance)
        self.assertIn("structure.constraint_card", checks(check))

    def test_a_meeting_in_the_chat_records_the_assessment_of_what_the_vote_saved(self):
        # Review of 15/12/2026: the meeting pasted in the chat recorded the report before the vote, which skips the
        # card of a reclassified draft, as the validation the PO approves. The vote wrote no card and nothing said so.
        ctx, critic = self.critic(QualityCallsItAnNfr())
        reports = self.reports_of(critic)
        council = Council(ctx)
        council.start()
        answer = council.hear_meeting("Cliente: O sistema deve enviar um e-mail ao cliente quando o pedido for aprovado.")
        requirement = answer["requirements"][0]
        self.assertEqual((requirement["class"], requirement["constraint"]), ("NFR", None))
        recorded = next(r for r in reports if r.run_id == requirement["validation"]["report_id"])
        self.assertIn("structure.constraint_card", [f.check_id for f in recorded.all_findings()])

    def test_a_repetition_in_a_later_part_of_the_meeting_is_not_assessed_again(self):
        # Review of 15/12/2026: the chat ran the save gate before dropping a draft said again in a later part, so a
        # reclassified repetition cost a new assessment (and a call to the judge, when on) for nothing.
        ctx, critic = self.critic(QualityCallsItAnNfr())
        saving, for_saving = [], critic.for_saving
        critic.for_saving = lambda *a, **k: saving.append(a[2]) or for_saving(*a, **k)
        council = Council(ctx)
        council.start()
        meeting = "Cliente: O sistema deve enviar um e-mail ao cliente quando o pedido for aprovado."
        council.hear_meeting(meeting)
        self.assertEqual(len(saving), 1)
        answer = council.hear_meeting(meeting)
        self.assertEqual((answer["new"], answer["discarded"]), ([], 1))
        self.assertEqual(len(saving), 1)

    # Review of 15/12/2026: a draft the council turns into an NFR kept its FR story in what the Critic assessed,
    # though the NFR is saved without it (requirement_format.normalize). The checks of the story still read it.

    def test_a_draft_turned_into_an_nfr_is_not_assessed_on_its_old_story(self):
        _, critic = self.critic()
        reports = self.reports_of(critic)
        critic.guide(USER_DRAFT, STAYS_FR, PROJECT)  # an FR: its story is what the check reads
        self.assertIn("ambiguity.generic_persona", [f.check_id for f in reports[-1].all_findings()])
        critic.guide(USER_DRAFT, TO_NFR, PROJECT)
        self.assertNotIn("ambiguity.generic_persona", [f.check_id for f in reports[-1].all_findings()])

    def test_the_judge_does_not_read_the_old_story_of_a_draft_turned_into_an_nfr(self):
        provider = RecordsWhatTheJudgeReads()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), provider, validation=ValidationSettings(judge=True))
        self.addCleanup(ctx.db.close)
        ctx.critic.guide(USER_DRAFT, STAYS_FR, PROJECT)
        self.assertIn("usuário", provider.stories[-1])  # an FR: the judge reads its story
        provider.stories.clear()
        ctx.critic.guide(USER_DRAFT, TO_NFR, PROJECT)
        self.assertTrue(provider.stories)
        self.assertEqual(set(provider.stories), {""})

    # Review of 15/12/2026: the class is read as the checks read it (envelope.as_req_type), so "NF" is an NFR too.
    # It reaches the Critic as it is only with the quality expert off (--no-quality).

    def test_a_draft_the_council_calls_nf_is_not_assessed_on_its_old_story(self):
        _, critic = self.critic()
        reports = self.reports_of(critic)
        critic.guide(USER_DRAFT, {**TO_NFR, "class": "NF"}, PROJECT)
        self.assertNotIn("ambiguity.generic_persona", [f.check_id for f in reports[-1].all_findings()])

    def test_an_nfr_the_council_calls_nf_is_still_asked_for_its_card(self):
        _, critic = self.critic()
        without_card = {**NFR_DRAFT, "constraint": None}
        rewrite = {**TO_NFR, "class": "NF", "statement": "O sistema deve ser legível em TVs de 32 polegadas."}
        self.assertIn("structure.constraint_card", checks(critic.guide(without_card, rewrite, PROJECT)))

    def test_the_report_says_why_the_check_did_not_run(self):
        nfr = host.artifact_from_requirement({**NFR_DRAFT, "constraint": None}, "D1")
        report = ValidationEngine().validate(Envelope(artifacts=[nfr]), not_yet={"structure.constraint_card": "made later"})
        self.assertEqual(report.checks_skipped["structure.constraint_card"], "made later")
        self.assertNotIn("structure.constraint_card", [f.check_id for i in report.item_results for f in i.findings])


if __name__ == "__main__":
    unittest.main()
