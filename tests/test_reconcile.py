"""Chronological reconciliation: a later decision supersedes, revises or withdraws what was saved before."""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from gigabrain import dataset, meeting, reconcile
from gigabrain.council import Council, open_context
from gigabrain.providers import SimulatedProvider
from tests.test_meeting import make_dataset

# A meeting that changes its mind: the LCD screen of T2 is removed in T4.
UTTERANCES = [
    ("Analyst", "Okay, next topic: display. What should the remote show?"),
    ("Client", "The remote control shall have a small LCD screen to confirm each command."),
    ("Analyst", "And the case?"),
    ("Client", "Because of the budget the LCD screen was removed from the remote control, replies go to the TV."),
]
GOLD = [("p:R1", "The remote shall show replies on the TV screen.", "FR", None, "T4")]


def content(statement: str) -> dict:
    return {"title": statement[:30], "statement": statement, "class": "FR", "topics": ["display"]}


class TempFolder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def context(self, name: str):
        ctx = open_context(os.path.join(self.tmp.name, name), SimulatedProvider())
        self.addCleanup(ctx.db.close)
        return ctx


class TestWithdraw(TempFolder):
    def test_withdraw_keeps_history_and_reviews_dependents(self):
        db = self.context("db").db
        db.save_requirement(content("The remote shall find itself when the user whistles."), None)
        db.save_requirement(content("The remote shall beep while it is being found."), None,
                            links=[{"kind": "depends_on", "target": "R1"}])
        result = db.withdraw("R1", "idea dropped for cost", sources=[{"kind": "turn", "ref": "T9"}])
        self.assertEqual(result, {"requirement_id": "R1", "status": "withdrawn", "under_review": ["R2"]})
        self.assertEqual(db.get_requirement("R1")["status"], "withdrawn")
        self.assertEqual([r["id"] for r in db.list_requirements(only_active=True)], ["R2"])
        self.assertEqual(db.status_changes("R1")[0]["sources"], [{"kind": "turn", "ref": "T9"}])
        self.assertEqual([s["event"] for s in db.trace("R1")], ["version", "status"])
        self.assertIsNone(db.withdraw("R1", "again"))  # only what still holds can be withdrawn


class TestCheck(unittest.TestCase):
    VIEW = [{"id": "R1", "statement": "LCD screen"}, {"id": "R2", "statement": "rubber buttons"},
            {"id": "R3", "statement": "LCD removed"}, {"id": "D1", "statement": "plastic only"}]

    def test_drops_what_cannot_be_applied(self):
        changes = [
            {"action": "supersede", "target": "R1", "by": "R3", "turns": ["T4"]},  # ok
            {"action": "withdraw", "target": "R9", "turns": ["T4"]},  # unknown requirement
            {"action": "withdraw", "target": "R2", "turns": ["T99"]},  # cites nothing of this meeting
            {"action": "supersede", "target": "R3", "by": "R2", "turns": ["T4"]},  # older replacing newer
            {"action": "withdraw", "target": "R1", "turns": ["T4"]},  # second change of R1
            {"action": "revise", "target": "R2", "statement": "rubber buttons", "turns": ["T4"]},  # nothing changes
            {"action": "supersede", "target": "R2", "by": "D1", "turns": ["T4"]},  # a newer draft: ok
        ]
        kept = reconcile.check(changes, self.VIEW, {"T4"})
        self.assertEqual([(c["action"], c["target"], c["by"]) for c in kept],
                         [("supersede", "R1", "R3"), ("supersede", "R2", "D1")])

    def test_what_goes_away_cannot_replace(self):
        changes = [{"action": "supersede", "target": "R1", "by": "R3", "turns": ["T4"]},
                   {"action": "withdraw", "target": "R3", "turns": ["T4"]}]
        self.assertEqual([c["target"] for c in reconcile.check(changes, self.VIEW, {"T4"})], ["R3"])


class TestMeeting(TempFolder):
    def setUp(self):
        super().setUp()
        make_dataset(self.tmp.name, UTTERANCES, GOLD)
        self.project = dataset.load_project("test-project", self.tmp.name)

    def test_council_withdraws_what_a_later_utterance_removed(self):
        ctx = self.context("council")
        r = meeting.process_and_evaluate(ctx, self.project, os.path.join(self.tmp.name, "council"), "council")
        self.assertEqual(ctx.db.get_requirement("R1")["status"], "withdrawn")
        self.assertEqual([p["id"] for p in r["retired"]], ["R1"])
        self.assertNotIn("R1", [p["id"] for p in r["predicted"]])  # the final specification only
        self.assertEqual(r["reconciled"][0]["action"], "withdraw")
        reasons = [v["reason"] for e in ctx.db.list_experts() for v in ctx.db.knowledge_versions(e["id"])]
        self.assertIn("R1 withdraw", reasons)  # the expert of the topic writes it down

    def test_baselines_are_not_reconciled(self):
        ctx = self.context("single")
        r = meeting.process_and_evaluate(ctx, self.project, os.path.join(self.tmp.name, "single"), "single_agent")
        self.assertEqual(r["retired"], [])
        self.assertEqual(ctx.db.get_requirement("R1")["status"], "active")


class TestConversation(TempFolder):
    def test_change_of_a_saved_requirement_waits_for_the_po(self):
        ctx = self.context("chat")
        council = Council(ctx)
        council.start()
        council.hear_meeting("Client: The remote control shall have a small LCD screen to confirm each command.")
        council.approve()
        self.assertEqual(ctx.db.get_requirement("R1")["status"], "active")

        answer = council.hear_meeting("Client: Because of the budget the LCD screen was removed from the remote control, "
                                      "replies go to the TV.")
        changes = [d for d in council.drafts if d["requirement"].get("change")]
        self.assertEqual([d["requirement"]["change"]["target"] for d in changes], ["R1"])
        self.assertEqual(ctx.db.get_requirement("R1")["status"], "active")  # nothing changes before the PO approves
        self.assertIn(changes[0]["draft_id"], answer["new"])

        council.approve([changes[0]["draft_id"]])
        self.assertEqual(ctx.db.get_requirement("R1")["status"], "withdrawn")
        self.assertEqual(changes[0]["status"], "approved")


class PlatformsDropped(SimulatedProvider):
    """The test of 08/12/2026: Android and TVs saved, then a meeting keeps only the desktop.

    Read one utterance at a time, the Twin drafts the negative "shall not be available for Android nor TVs" and links
    it as the replacement of the Android requirement; the reconciliation withdraws both platforms."""

    def _twin_draft(self, messages):
        data = json.loads(messages[-1]["content"])
        if "apenas para desktop" in data["utterance"]:
            return {"requirements": [{"title": "Sem Android nem TVs", "class": "FR", "topic": "plataformas",
                                      "statement": "O sistema não deve ser disponibilizado para Android nem para TVs."}]}
        return super()._twin_draft(messages)

    def _expert_review(self, messages):
        statement = json.loads(messages[-1]["content"])["draft"]["statement"]
        if "não deve ser disponibilizado" in statement:
            return {"action": "keep", "duplicate_of": None, "motive": "substitui R1",
                    "links": [{"kind": "supersedes", "target": "R1", "reason": "sem Android"}]}
        return super()._expert_review(messages)

    def _twin_reconcile(self, messages):
        return {"changes": [{"action": "withdraw", "target": "R1", "reason": "só desktop", "turns": ["T3"]},
                            {"action": "withdraw", "target": "R2", "reason": "só desktop", "turns": ["T3"]}]}


class TestOneDecisionTwoMechanisms(TempFolder):
    def council(self):
        ctx = open_context(os.path.join(self.tmp.name, "platforms"), PlatformsDropped(), validation=False)
        self.addCleanup(ctx.db.close)
        council = Council(ctx)
        council.start()
        council.hear_meeting("Cliente: O sistema deve sair para celulares Android.\nCliente: O sistema deve ser responsivo para TVs.")
        council.approve()
        return ctx, council

    def test_the_reconciliation_decides_and_the_draft_lets_go_of_its_replacement_link(self):
        ctx, council = self.council()
        self.assertEqual([r["id"] for r in ctx.db.list_requirements(only_active=True)], ["R1", "R2"])
        council.hear_meeting("Cliente: Por isso o sistema será lançado apenas para desktop.")
        negative = next(d for d in council.drafts if "não deve" in (d["requirement"].get("statement") or ""))
        self.assertFalse([l for l in negative["requirement"].get("links") or [] if l["kind"] == "supersedes"])

        council.approve()
        self.assertEqual({r: ctx.db.get_requirement(r)["status"] for r in ("R1", "R2")}, {"R1": "withdrawn", "R2": "withdrawn"})
        changes = [d for d in council.drafts if d["requirement"].get("change")]
        self.assertEqual([d["status"] for d in changes], ["approved", "approved"])  # nothing rejected behind the PO's back

    def test_a_change_whose_target_left_in_the_same_approval_is_done_and_says_so(self):
        ctx, council = self.council()
        council.hear_meeting("Cliente: Por isso o sistema será lançado apenas para desktop.")
        # Put back what the old code did: the negative draft still replaces R1 when the withdrawal of R1 is approved.
        negative = next(d for d in council.drafts if "não deve" in (d["requirement"].get("statement") or ""))
        negative["requirement"]["links"] = [{"kind": "supersedes", "target": "R1", "reason": "sem Android"}]
        council.approve()
        withdraw_r1 = next(d for d in council.drafts if (d["requirement"].get("change") or {}).get("target") == "R1")
        self.assertEqual(withdraw_r1["status"], "approved")
        self.assertIn("R1", withdraw_r1["note"])
        board = {d["draft_id"]: d for d in council.board()}
        self.assertEqual(board[withdraw_r1["draft_id"]]["note"], withdraw_r1["note"])  # the PO sees why


class OnlyDesktopWithdrawnToo(PlatformsDropped):
    """The manual test of 08/12/2026: the draft of the decision itself says "only for desktop", and the reconciliation
    withdraws it together with Android and TVs."""

    def _twin_draft(self, messages):
        data = json.loads(messages[-1]["content"])
        if "apenas para desktop" in data["utterance"]:
            return {"requirements": [{"title": "Só desktop", "class": "FR", "topic": "plataformas",
                                      "statement": "O sistema deve ser lançado apenas para desktop, sem versão para Android nem para TVs."}]}
        return SimulatedProvider._twin_draft(self, messages)

    def _expert_review(self, messages):
        return SimulatedProvider._expert_review(self, messages)

    def _twin_reconcile(self, messages):
        desktop = next(i["id"] for i in json.loads(messages[-1]["content"])["repository"] if i.get("pending_draft"))
        return {"changes": [{"action": "withdraw", "target": "R1", "reason": "só desktop", "turns": ["T3"]},
                            {"action": "withdraw", "target": "R2", "reason": "só desktop", "turns": ["T3"]},
                            {"action": "withdraw", "target": desktop, "reason": "é a própria decisão", "turns": ["T3"]}]}


class TestTheDecisionItselfStays(TempFolder):
    def test_a_draft_saying_only_desktop_is_kept_while_the_platforms_leave(self):
        ctx = open_context(os.path.join(self.tmp.name, "only"), OnlyDesktopWithdrawnToo(), validation=False)
        self.addCleanup(ctx.db.close)
        council = Council(ctx)
        council.start()
        council.hear_meeting("Cliente: O sistema deve sair para celulares Android.\nCliente: O sistema deve ser responsivo para TVs.")
        council.approve()
        council.hear_meeting("Cliente: Por isso o sistema será lançado apenas para desktop.")
        council.approve()
        statuses = {r["id"]: r["status"] for r in ctx.db.list_requirements()}
        self.assertEqual(statuses, {"R1": "withdrawn", "R2": "withdrawn", "R3": "active"})
        self.assertIn("apenas para desktop", ctx.db.get_requirement("R3")["content"]["statement"])

    def test_the_vote_is_told_that_a_later_decision_is_saved(self):
        from gigabrain.agents.twin import DECIDE_PROMPT
        self.assertIn("never a reason to discard it", DECIDE_PROMPT)


if __name__ == "__main__":
    unittest.main()
