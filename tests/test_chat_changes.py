"""A later decision told in the chat (Message mode) changes what was already saved.

The test of 08/12/2026: the two meetings attached as documents in the chat. Android, TVs and login were saved; the
second meeting kept only the desktop. The Twin answered "I remove D2 (TV)", but D2 was already R2 and nothing
happened; it also proposed the login again, and the same login was saved twice.
"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

from gigabrain.council import Council, open_context
from gigabrain.providers import SimulatedProvider


def requirement(statement: str, **extra) -> dict:
    return {"title": statement[:40], "statement": statement, "class": "FR", "topics": ["plataformas"],
            "story": {"role": "vendedor", "goal": "usar o sistema", "benefit": "vender"},
            "acceptance_criteria": [{"scenario": "s", "given": "g", "when": "w", "then": "o sistema mostra a tela inicial"}],
            **extra}


ANDROID = "O sistema deve estar disponível como aplicativo para dispositivos Android."
TV = "O sistema deve apresentar uma interface adaptada a telas grandes, para uso em televisões no balcão das lojas."
LOGIN = "Quando um vendedor inicia a sessão, o sistema deve autenticá-lo por e-mail e senha com pelo menos 8 caracteres."
DESKTOP = "O sistema deve estar disponível num navegador de computador (desktop)."


class TwinOfTheTest(SimulatedProvider):
    """What the real Twin answered to each of the two meetings."""

    def __init__(self, second: dict):
        super().__init__()
        self.second = second
        self.received: list[dict] = []

    def _twin(self, messages):
        data = json.loads(messages[-1]["content"])
        self.received.append(data)
        if data.get("from") != "po":
            return super()._twin(messages)
        if "reuniao_1" in data["text"]:
            return {"action": "propose", "message_to_po": "Da reunião saem três requisitos.", "query": None,
                    "requirements": [requirement(ANDROID), requirement(TV), requirement(LOGIN)]}
        return {"action": "propose", "query": None, **self.second}


SECOND_AS_IN_THE_TEST = {
    "message_to_po": "Android e TVs saem; o sistema fica só para desktop. O login se mantém. Removo o rascunho D2 (TV).",
    "requirements": [requirement(DESKTOP, draft_id="D1", links=[{"kind": "supersedes", "target": "R1", "reason": "só desktop"}]),
                     requirement(LOGIN, draft_id="D3")],
    "remove_drafts": ["D2"],
}


class TestChatChanges(unittest.TestCase):
    def council(self, second: dict, validation=False) -> tuple:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        provider = TwinOfTheTest(second)
        ctx = open_context(os.path.join(tmp.name, "data"), provider, validation=validation)
        self.addCleanup(ctx.db.close)
        council = Council(ctx)
        council.start()
        council.talk("--- Attached document: reuniao_1.txt ---\nCliente: Android, TVs e login.")
        council.approve()
        return ctx, council, provider

    def statuses(self, ctx) -> dict:
        return {r["id"]: r["status"] for r in ctx.db.list_requirements()}

    def test_removing_an_approved_draft_changes_nothing_and_is_logged(self):
        # The Twin's draft numbers are not reliable: with the real model, "remove D2" meant the TV, which had never
        # become a draft, and D2 was the login. Read as "withdraw what D2 became", the login left (08/12/2026).
        ctx, council, _ = self.council(SECOND_AS_IN_THE_TEST)
        council.talk("--- Attached document: reuniao_2.txt ---\nCliente: só desktop.")
        self.assertFalse([d for d in council.drafts if d["requirement"].get("change")])
        ignored = [e["content"] for e in ctx.db.list_events(ctx.conversation_id, limit=1000) if e["kind"] == "remove_ignored"]
        self.assertEqual([(i["draft_id"], i["saved_as"]) for i in ignored], [("D2", "R2")])
        council.approve()
        self.assertEqual(self.statuses(ctx), {"R1": "superseded", "R2": "active", "R3": "active", "R4": "active"})

    def test_a_saved_requirement_leaves_only_by_a_withdrawal_that_names_it(self):
        second = {**SECOND_AS_IN_THE_TEST, "withdraw": [{"target": "R2", "reason": "sem versão para TVs"}]}
        ctx, council, _ = self.council(second)
        council.talk("--- Attached document: reuniao_2.txt ---\nCliente: só desktop.")
        council.approve()
        self.assertEqual(self.statuses(ctx), {"R1": "superseded", "R2": "withdrawn", "R3": "active", "R4": "active"})

    def test_a_requirement_proposed_again_as_it_was_saved_is_not_saved_twice(self):
        ctx, council, _ = self.council(SECOND_AS_IN_THE_TEST)
        council.talk("--- Attached document: reuniao_2.txt ---\nCliente: só desktop.")
        council.approve()
        logins = [r["id"] for r in ctx.db.list_requirements() if r["content"]["statement"] == LOGIN]
        self.assertEqual(logins, ["R3"])
        skipped = [e for e in ctx.db.list_events(ctx.conversation_id, limit=1000) if e["kind"] == "draft_skipped"]
        self.assertEqual(skipped[0]["content"]["repeats"], "R3")

    def test_the_twin_can_withdraw_a_saved_requirement(self):
        second = {"message_to_po": "Sai a versão para TVs.", "requirements": [], "withdraw": [{"target": "R2", "reason": "corte de orçamento"}]}
        ctx, council, provider = self.council(second)
        answer = council.talk("Pode tirar a versão para TVs, a diretoria cortou o orçamento.")
        self.assertEqual(answer["action"], "propose")  # a withdrawal alone is a proposal for the PO
        council.approve()
        self.assertEqual(self.statuses(ctx)["R2"], "withdrawn")
        self.assertEqual(ctx.db.status_changes("R2")[0]["reason"], "corte de orçamento")

    def test_the_twin_knows_which_requirement_each_approved_draft_became(self):
        ctx, council, provider = self.council(SECOND_AS_IN_THE_TEST)
        council.talk("--- Attached document: reuniao_2.txt ---\nCliente: só desktop.")
        saved = provider.received[-1]["saved_in_this_conversation"]
        self.assertEqual([(s["draft_id"], s["requirement"]) for s in saved], [("D1", "R1"), ("D2", "R2"), ("D3", "R3")])

    def test_a_withdrawal_of_what_no_longer_holds_or_twice_is_not_proposed(self):
        second = {"message_to_po": "Sai R2 e R9.", "requirements": [],
                  "withdraw": [{"target": "R2", "reason": "a"}, {"target": "R2", "reason": "b"}, {"target": "R9", "reason": "c"}]}
        ctx, council, _ = self.council(second)
        council.talk("Tira a TV.")
        targets = [d["requirement"]["change"]["target"] for d in council.drafts if d["requirement"].get("change")]
        self.assertEqual(targets, ["R2"])

    def test_with_the_critic_on_the_same_happens(self):
        second = {**SECOND_AS_IN_THE_TEST, "withdraw": [{"target": "R2", "reason": "sem versão para TVs"}]}
        ctx, council, _ = self.council(second, validation=True)
        council.talk("--- Attached document: reuniao_2.txt ---\nCliente: só desktop.")
        council.approve()
        self.assertEqual(self.statuses(ctx)["R2"], "withdrawn")
        self.assertEqual([r["id"] for r in ctx.db.list_requirements() if r["content"]["statement"] == LOGIN], ["R3"])


if __name__ == "__main__":
    unittest.main()
