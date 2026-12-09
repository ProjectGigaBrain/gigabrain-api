"""The alarm "the proposal brings back what the PO rejected" (grounding.rejected_again).

No LLM and no service. The board is the Council's own; what the hub logs when the memory answers a search
(`memory_recall`) is written by hand.
"""

from __future__ import annotations

from gigabrain.hub import decisions
from gigabrain.messages import Message
from gigabrain.validation import host
from gigabrain.validation.model import Severity
from gigabrain.validation.report import to_agent_feedback

from .flows import Flow

LOCK = "The system shall lock the account after 3 failed login attempts."
DRAFT = {"draft_id": "D1", "origin": "chat", "title": "Lock the account", "statement": LOCK, "topics": ["security"]}
REASON = "Not like that; I have to check with security first."


def memory(*records: decisions.Record) -> list[dict]:
    """Records as the hub logs them when a search returns them (hub.Hub.recall)."""
    return [{"ref": f"{r.key}@v1", "kind": decisions.TYPE, "date": "2026-12-01", "text": decisions.clip(r.text, 600)}
            for r in records]


class TestRejectedAgain(Flow):
    def conversation(self, recalled: list[dict] | None = None):
        council = self.council()
        council.ctx.recorder.record(Message(sender="po", recipient="twin", kind="po_request",
                                            content={"text": "I want the login to be safer."},
                                            conversation_id=council.ctx.conversation_id))
        if recalled:
            council.ctx.recorder.record(Message(sender="memory", recipient="leader", kind="memory_recall",
                                                content={"query": "login", "topic": "security", "records": recalled},
                                                conversation_id=council.ctx.conversation_id))
        return council

    def rejected_in_this_conversation(self, statement: str = LOCK):
        council = self.conversation()
        council._put({"title": "Lock the account", "statement": statement}, "chat", [])
        council.reject("D1")  # with the button: the Twin is not told
        return council

    def alarms(self, council, statement: str) -> list:
        critic = council.ctx.critic
        candidates, sources = critic._proposal_artifacts([{"title": "Lock", "statement": statement}])
        report = critic.engine.validate(host.Envelope(artifacts=candidates, sources=sources),
                                        focus={c.id for c in candidates}, document_level=False)
        return [f for f in report.all_findings() if f.check_id == "grounding.rejected_again"], report

    # ------------------------------------------------------------------ this conversation

    def test_the_same_requirement_proposed_again_after_the_po_rejected_it(self):
        found, report = self.alarms(self.rejected_in_this_conversation(), LOCK)
        self.assertEqual([f.severity for f in found], [Severity.MINOR])
        self.assertIn("The PO rejected D1 in this conversation", found[0].message)
        self.assertIn("The PO rejected D1", to_agent_feedback(report))  # when the proposal goes back, the alarm goes too

    def test_said_in_other_words(self):
        found, _ = self.alarms(self.rejected_in_this_conversation(),
                               "After 3 failed login attempts, the system shall lock the user's account.")
        self.assertEqual(len(found), 1)

    def test_in_portuguese(self):
        council = self.rejected_in_this_conversation("O sistema deve bloquear a conta após 3 tentativas erradas de login.")
        found, _ = self.alarms(council, "O sistema deve bloquear a conta depois de 3 tentativas de login erradas.")
        self.assertEqual(len(found), 1)

    def test_another_number_is_another_requirement(self):
        found, _ = self.alarms(self.rejected_in_this_conversation(),
                               "The system shall lock the account after 5 failed login attempts.")
        self.assertEqual(found, [])

    def test_another_requirement_of_the_same_topic(self):
        found, _ = self.alarms(self.rejected_in_this_conversation(),
                               "The system shall ask for an email and a password at login.")
        self.assertEqual(found, [])

    def test_a_draft_the_po_restored_is_not_rejected(self):
        council = self.rejected_in_this_conversation()
        council.restore("D1")
        found, _ = self.alarms(council, LOCK)
        self.assertEqual(found, [])

    def test_nothing_rejected_nothing_to_say(self):
        found, _ = self.alarms(self.conversation(), LOCK)
        self.assertEqual(found, [])

    # ------------------------------------------------------------------ earlier conversations (memory, hub on)

    def test_a_rejection_the_memory_recalled(self):
        council = self.conversation(memory(decisions.draft_rejected(conversation_id="c-old", draft=DRAFT, reason=REASON)))
        found, _ = self.alarms(council, LOCK)
        self.assertEqual(len(found), 1)
        self.assertIn("in an earlier conversation", found[0].message)
        self.assertIn(REASON, found[0].message)

    def test_a_rejection_the_memory_also_shows_restored(self):
        council = self.conversation(memory(decisions.draft_rejected(conversation_id="c-old", draft=DRAFT, reason=REASON),
                                           decisions.draft_restored(conversation_id="c-old", draft=DRAFT)))
        found, _ = self.alarms(council, LOCK)
        self.assertEqual(found, [])

    def test_an_approval_or_a_document_is_not_a_rejection(self):
        approved = decisions.requirement_approved(conversation_id="c-old", requirement_id="R1", version=1, draft=DRAFT,
                                                  content=DRAFT, reason=None, links=[], decided_by="PO (explicit approval)",
                                                  changes=None, revisions=[])
        document = {"ref": "attachment:policy.md@v1", "kind": "outro", "date": "2026-12-01", "text": f"Policy: {LOCK}"}
        council = self.conversation(memory(approved) + [document])
        found, _ = self.alarms(council, LOCK)
        self.assertEqual(found, [])

    def test_what_the_critic_reads_from_a_record(self):
        council = self.conversation(memory(decisions.draft_rejected(conversation_id="c-old", draft=DRAFT, reason=REASON)))
        [rejected] = host.rejected_drafts(council.ctx.db, council.ctx.conversation_id)
        self.assertEqual((rejected["draft_id"], rejected["statement"], rejected["reason"]), ("D1", LOCK, REASON))
