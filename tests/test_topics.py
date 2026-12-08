"""One expert per topic, whatever form the topic comes in.

A real run (08/12/2026) created "plataforma", "plataformas" and "tv" in one conversation about the platforms the
system runs on.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from gigabrain.agents.leader import Leader, _topic_key
from gigabrain.council import Council, open_context
from gigabrain.providers import SimulatedProvider


class TempContext(unittest.TestCase):
    def context(self, provider=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        ctx = open_context(os.path.join(tmp.name, "data"), provider or SimulatedProvider(), validation=False)
        self.addCleanup(ctx.db.close)
        return ctx


class ProposesWithTopics(SimulatedProvider):
    """The Twin of the chat proposes one requirement with the topics it lists, as the real one did."""

    def __init__(self, topics):
        super().__init__()
        self.topics = topics

    def _twin(self, messages):
        return {"action": "propose", "message_to_po": "Proponho.", "query": None, "requirements": [{
            "title": "Android", "statement": "O sistema deve estar disponível como aplicativo para Android.", "class": "FR",
            "topics": self.topics, "story": {"role": "vendedor", "goal": "usar no celular", "benefit": "vender na rua"},
            "acceptance_criteria": [{"scenario": "s", "given": "g", "when": "w", "then": "o aplicativo abre"}]}]}


class TestExpertsOfAnApproval(TempContext):
    def approve(self, topics, existing=()):
        ctx = self.context(ProposesWithTopics(topics))
        for topic in existing:
            Leader(ctx)._get_or_create({"topic": topic})
        council = Council(ctx)
        council.start()
        council.talk("Quero o sistema no Android.")
        council.approve()
        return sorted(e["id"] for e in ctx.db.list_experts())

    def test_a_topic_with_an_expert_takes_the_requirement_and_no_other_is_created(self):
        # A real run made one expert per topic the Twin listed: ten in one conversation (08/12/2026).
        self.assertEqual(self.approve(["android", "plataforma", "mobile"], existing=["plataformas"]), ["plataformas"])

    def test_with_no_expert_yet_only_one_is_created(self):
        self.assertEqual(self.approve(["plataformas", "android", "mobile"]), ["plataformas"])


class TestTopicKey(unittest.TestCase):
    def test_singular_plural_and_accents_are_one_topic(self):
        for a, b in [("plataforma", "plataformas"), ("notificação", "Notificações"), ("payment", "payments"),
                     ("TV", "TVs"), ("address", "addresses"), ("category", "categories"), ("relatório", "relatórios")]:
            self.assertEqual(_topic_key(a), _topic_key(b), (a, b))

    def test_different_topics_stay_apart(self):
        self.assertNotEqual(_topic_key("pagamento"), _topic_key("página"))
        self.assertNotEqual(_topic_key("status"), _topic_key("stat"))


class TestLeader(TempContext):
    def test_a_topic_in_another_form_goes_to_the_expert_that_exists(self):
        ctx = self.context()
        leader = Leader(ctx)
        first = leader._get_or_create({"topic": "plataformas"})
        again = leader._get_or_create({"topic": "plataforma"})
        self.assertEqual(again.id, first.id)
        self.assertEqual([e["id"] for e in ctx.db.list_experts()], ["plataformas"])


class SplitsIntoForms(SimulatedProvider):
    """The Leader splits the query in one subquery per form of the same topic."""

    def _leader_decompose(self, messages):
        q = json.loads(messages[-1]["content"])["question"]
        return {"subqueries": [{"expert_id": None, "topic": t, "description": t, "question": q}
                               for t in ("plataformas", "plataforma", "Plataformas")]}


class TestConsult(TempContext):
    def test_one_topic_in_several_forms_is_one_expert_asked_once(self):
        ctx = self.context(SplitsIntoForms())
        answer = Leader(ctx).consult("Em quais plataformas o sistema roda?", ["plataformas"], "Portuguese")
        self.assertEqual([e["id"] for e in ctx.db.list_experts()], ["plataformas"])
        self.assertEqual([s["ref"] for s in answer["sources"] if s["kind"] == "expert"], ["plataformas"])

    def test_the_leader_is_told_to_keep_devices_and_synonyms_in_one_topic(self):
        # A real run made android, tv, desktop, interface, login and autenticacao experts in one chat (08/12/2026).
        from gigabrain.agents.leader import DECOMPOSE_PROMPT
        self.assertIn("ONE topic (platforms), not one per device", DECOMPOSE_PROMPT)
        self.assertIn("synonyms are one topic", DECOMPOSE_PROMPT)


class RecordsDraftPayload(SimulatedProvider):
    def __init__(self):
        super().__init__()
        self.payloads = []

    def _twin_draft(self, messages):
        self.payloads.append(json.loads(messages[-1]["content"]))
        return super()._twin_draft(messages)


class TestDraftTopics(TempContext):
    def test_the_twin_drafting_a_meeting_in_a_conversation_sees_the_topics_in_use(self):
        provider = RecordsDraftPayload()
        council = Council(self.context(provider))
        council.start()
        council.hear_meeting("Cliente: O sistema deve sair para celulares Android.")
        council.hear_meeting("Cliente: O sistema deve ser responsivo para TVs.")
        self.assertNotIn("topics_in_use", provider.payloads[0])  # no expert yet
        self.assertTrue(provider.payloads[-1]["topics_in_use"])


class TestMeetingOnlyConversation(TempContext):
    def test_a_requirement_from_a_meeting_sent_in_the_chat_cites_no_missing_source(self):
        # A conversation where the PO only sent meetings has nothing the PO wrote: cited as a source, it made every
        # requirement of it fail with "the cited source does not exist" (08/12/2026).
        from gigabrain.validation.host import validation_of
        ctx = open_context(os.path.join(tempfile.mkdtemp(), "data"), SimulatedProvider())
        self.addCleanup(ctx.db.close)
        council = Council(ctx)
        council.start()
        council.hear_meeting("Cliente: O sistema deve sair para celulares Android.")
        council.approve()
        report = validation_of(ctx.db, "R1")
        checks = {f["check_id"] for f in report.get("findings") or []}
        self.assertNotIn("grounding.evidence_resolvable", checks)


if __name__ == "__main__":
    unittest.main()
