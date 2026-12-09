"""What the Critic takes from the memory (hub/) as a source: the documents, never the records of decisions.

No LLM and no service: what the hub logs when the memory answers a search (`memory_recall`) is written by hand.
"""

from __future__ import annotations

from gigabrain.hub import decisions
from gigabrain.messages import Message
from gigabrain.validation import host

from .flows import Flow

PO_SAID = "I want the login to be safer against people guessing passwords."
PROPOSED = {"title": "Lock the account", "statement": "The system shall lock the account after 3 failed login attempts.",
            "class": "FR", "topics": ["security"]}
DRAFT = {"draft_id": "D1", "origin": "chat", "title": "Lock the account",
         "statement": "The system shall lock the account after 3 failed login attempts.", "topics": ["security"]}
POLICY = "Security policy: the system shall lock the account after 3 failed login attempts and tell the user by email."


def recalled(record: decisions.Record) -> dict:
    """A record of a decision as the hub logs it when a search returns it (hub.Hub.recall)."""
    return {"ref": f"{record.key}@v1", "kind": decisions.TYPE, "date": "2026-12-01", "text": decisions.clip(record.text, 600)}


def rejected() -> dict:
    return recalled(decisions.draft_rejected(conversation_id="c-old", draft=DRAFT,
                                             reason="No, that is not how we work; I have to check with security first."))


def document() -> dict:
    return {"ref": "attachment:security-policy.md@v1", "kind": "outro", "date": "2026-12-01", "text": POLICY}


class TestMemoryAsASource(Flow):
    def conversation(self, *records):
        council = self.council()
        ctx = council.ctx
        ctx.recorder.record(Message(sender="po", recipient="twin", kind="po_request", content={"text": PO_SAID},
                                    conversation_id=ctx.conversation_id))
        if records:
            ctx.recorder.record(Message(sender="memory", recipient="leader", kind="memory_recall",
                                        content={"query": "login", "topic": "security", "records": list(records)},
                                        conversation_id=ctx.conversation_id))
        return ctx

    def grounding(self, ctx) -> set[str]:
        candidates, sources = ctx.critic._proposal_artifacts([dict(PROPOSED)])
        report = ctx.critic.engine.validate(host.Envelope(artifacts=candidates, sources=sources),
                                            focus={c.id for c in candidates}, document_level=False)
        return {f.check_id for f in report.all_findings()
                if f.check_id in ("grounding.number_supported", "grounding.statement_supported")}

    def test_a_draft_the_po_rejected_does_not_vouch_for_the_same_requirement(self):
        # The PO said nothing about 3 attempts in this conversation: the 3 is only in the record of a rejected draft.
        nothing = self.grounding(self.conversation())
        self.assertEqual(nothing, {"grounding.number_supported", "grounding.statement_supported"})
        self.assertEqual(self.grounding(self.conversation(rejected())), nothing)

    def test_a_document_the_memory_found_is_still_a_source(self):
        self.assertNotIn("grounding.number_supported", self.grounding(self.conversation(document())))

    def test_the_records_of_decisions_are_left_out_and_the_documents_stay(self):
        ctx = self.conversation(rejected(), document())
        evidence, _ = host.conversation_evidence(ctx.db, ctx.conversation_id)
        cited = [e.source_id for e in evidence if e.source_id.startswith("memory:")]
        self.assertEqual(cited, ["memory:attachment:security-policy.md@v1"])

    def test_a_saved_requirement_does_not_cite_a_record_of_a_decision(self):
        ctx = self.conversation(rejected(), document())
        requirement = {"sources": [{"kind": "memory", "ref": rejected()["ref"]}, {"kind": "memory", "ref": document()["ref"]}]}
        evidence, sources = host.RepositoryReader(ctx.db).declared(requirement, ctx.conversation_id)
        self.assertEqual([e.source_id for e in evidence], ["memory:attachment:security-policy.md@v1"])
        self.assertEqual([s.id for s in sources], ["memory:attachment:security-policy.md@v1"])

    def test_the_marks_of_a_record_are_the_ones_the_hub_writes(self):
        record = decisions.draft_rejected(conversation_id="c-old", draft=DRAFT, reason=None)
        self.assertEqual(decisions.TYPE, host.DECISION_KIND)
        self.assertTrue(record.key.startswith(host.DECISION_KEY))
        self.assertTrue(host.is_decision_record(f"{record.key}@v1"))
        self.assertFalse(host.is_decision_record("attachment:security-policy.md@v1", "outro"))
