"""Runs a whole conversation between the PO and GigaBrain.

Flow of one PO message:

    PO ──message──▶ Twin ──(consult?)──▶ Leader ──▶ Experts
                      ▲                      │
                      └── consolidated answer┘
                      │
                      ├─ ask ─────▶ PO
                      └─ propose ─▶ Critic ──(a competency failed: back to the Twin)
                                      │
                                      └─ drafts + validation report ─▶ PO

The PO may also send a meeting (or the next part of one). It is read one utterance at a time,
as in the evaluation (meeting.py): the Twin drafts, the expert of the topic and the quality
expert recommend, and the Twin votes. What it keeps becomes a draft; nothing is saved yet.

Drafts (D1, D2...) are the working list of the conversation. The PO changes them by talking
("in D3 the limit is 5"), by sending more of the meeting, or one by one: approve, reject,
restore. Approving saves a draft in the Repository and the conversation goes on, so the PO can
keep talking, send more meetings and approve again.

After each part of a meeting, the Twin reads it as a whole against the Repository (reconcile.py):
a later decision that makes a saved requirement obsolete becomes a draft too ("withdraw R7",
"R50 supersedes R32", a new version of R32), and a pending draft that a later utterance dropped
is rejected (the PO can restore it).

When a draft is approved:
1. it is saved (new requirement or new version), with its sources (conversation, utterances,
   experts consulted, the Critic's report) and links; a change draft withdraws or supersedes
2. requirements that depended on one that changed become "under_review"
3. the experts of the topics involved update their knowledge file
"""

from __future__ import annotations

import os
import re
from contextlib import nullcontext
from typing import TYPE_CHECKING

from . import reconcile, requirement_format, transcript
from .agents import Context, DigitalTwin, Expert, Leader
from .agents.base import as_json
from .agents.twin import DRAFTS_NOTE
from .approval import is_approval
from .database import LIVE_STATUSES, Database, slug
from .language import phrase, spoken_language
from .log import Recorder
from .messages import LEADER, PO, REGISTRY, REPOSITORY, SYSTEM, TWIN, Message

if TYPE_CHECKING:
    from .agents.critic import ValidationSettings

MAX_CONSULTATIONS_PER_MESSAGE = 2
REQUIREMENT_FIELDS = ("title", "statement", "ears_pattern", "story", "constraint", "acceptance_criteria", "class", "subtype", "kind", "topics",
                      "turns")
DRAFT_STATUSES = ("pending", "approved", "rejected")
# What the Twin sees of each draft: enough to change it, short enough for a long list.
DRAFT_SUMMARY = ("draft_id", "title", "statement", "class", "subtype", "topics", "origin")


def open_context(data_folder: str, provider, mode: str = "after_meeting", show_agents: bool = False,
                 validation: ValidationSettings | bool = True, hub=None) -> Context:
    """`validation`: True for the Critic with its defaults, settings to adjust it, False to run without it.

    `hub`: the settings of the connection to the memory and traceability service (hub/), or None to run
    without it, as every command does unless it is asked to. If the service cannot be reached, it runs without it too.
    """
    os.makedirs(data_folder, exist_ok=True)
    db = Database(data_folder)
    recorder = Recorder(db, os.path.join(data_folder, "logs"), show_agents=show_agents)
    ctx = Context(db, recorder, provider, os.path.join(data_folder, "knowledge"), mode)
    if validation:
        from .agents.critic import Critic, ValidationSettings  # here so that an error in validation/ cannot stop a run without it
        ctx.critic = Critic(ctx, validation if isinstance(validation, ValidationSettings) else None)
    if hub is not None:
        from .hub import connect  # here so that a run without the hub never loads it
        ctx.hub = connect(hub, os.path.basename(os.path.normpath(data_folder)), provider)
        recorder.hub = ctx.hub
    return ctx


# "Only" words: a statement with one of them says what the system does, even when it also says what it no longer does.
_ONLY = re.compile(r"\b(apenas|somente|s[oó]|exclusivamente|only|exclusively|solely)\b", re.I)


def _says_only(statement: str) -> bool:
    return bool(_ONLY.search(statement))


def _record(ctx: Context, sender: str, recipient: str, kind: str, content: dict) -> None:
    ctx.recorder.record(Message(sender=sender, recipient=recipient, kind=kind, content=content, conversation_id=ctx.conversation_id))


class _NoTurn:
    def finish(self, result) -> None:
        pass


def _turn(ctx: Context, kind: str, **entrada):
    """One thing the PO did, as one execution in the traceability service (nothing without the hub)."""
    return ctx.hub.turn(kind, entrada) if ctx.hub else nullcontext(_NoTurn())


class Council:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.twin = DigitalTwin(ctx)
        self.leader = Leader(ctx)
        self.drafts: list[dict] = []
        self.turns: list[dict] = []  # every utterance of the meetings sent in this conversation
        self.sources: list[dict] = []
        self.related: list[str] = []
        # Kept only to be written in the memory when the conversation ends (hub/decisions.py).
        self._po_messages: list[str] = []
        self._history: dict[str, list[dict]] = {}  # draft id -> what changed it before it was approved
        self._times: dict[tuple[str, str], int] = {}  # (draft id, "rejected"/"restored") -> how many times, to number the records
        self._open_question: str | None = None
        self._saved: list[str] = []
        self._ended = False
        self._last_twin_text: str | None = None  # what the Twin said last: the context of what the PO answers

    def start(self) -> str:
        self.ctx.conversation_id = self.ctx.db.start_conversation(self.ctx.mode)
        hub = self.ctx.hub
        if hub:
            hub.open_session(self.ctx.conversation_id, self.ctx.mode)
            self.twin.memory_note = hub.memory_on
            with _turn(self.ctx, "open"):
                records = hub.briefing()  # where the last conversations stopped
                if records:
                    self.twin.briefing = records
                    _record(self.ctx, "memory", TWIN, "memory_briefing", {"records": records})
        return self.ctx.conversation_id

    def end(self, status: str = "closed", reason: str | None = None) -> None:
        """`reason`: why the PO is leaving with drafts not approved, if they said."""
        if not self.ctx.conversation_id:
            return
        with _turn(self.ctx, "end", status=status):
            if not self._ended:
                self._ended = True
                self._remember_ending(status, reason)
            self.ctx.db.end_conversation(self.ctx.conversation_id, status)
        if self.ctx.hub:
            self.ctx.hub.close_session()

    @classmethod
    def resume(cls, ctx: Context, conversation_id: str) -> Council:
        """Bring back a conversation from the log (e.g. after the API restarted).

        The drafts come from the last board, the utterances from the meetings sent, and the
        Twin gets back the messages it exchanged with the PO.
        """
        council = cls(ctx)
        ctx.conversation_id = conversation_id
        for event in ctx.db.list_events(conversation_id, limit=100000):
            c = event["content"]
            if event["kind"] == "po_request":
                council.twin.history.append({"role": "user", "content": as_json({"from": "po", "text": c.get("text", "")})})
                council.twin.language = spoken_language(c.get("text", "")) or council.twin.language
                council._po_messages.append(c.get("text", ""))
            elif event["kind"] in ("question_to_po", "proposal") and event["sender"] == TWIN:
                action = "propose" if event["kind"] == "proposal" else "ask"
                council.twin.history.append({"role": "assistant", "content": as_json({"action": action, "message_to_po": c.get("text", "")})})
                council._last_twin_text = c.get("text") or None
            elif event["kind"] == "meeting":
                council.turns += c.get("turns") or []
            elif event["kind"] == "draft_board":
                council.drafts = c.get("drafts") or []
            elif event["kind"] == "requirement_saved":
                council._saved.append(c["requirement_id"])
        if ctx.hub:
            ctx.hub.open_session(conversation_id, ctx.mode)  # the same session as before the restart
            council.twin.memory_note = ctx.hub.memory_on
        return council

    # ------------------------------------------------------------------ drafts

    @property
    def pending_proposal(self) -> list[dict] | None:
        """The requirements waiting for the PO's approval (None when there are none)."""
        pending = [d["requirement"] for d in self.drafts if d["status"] == "pending"]
        return pending or None

    def board(self) -> list[dict]:
        """Every draft of the conversation, as the PO sees it."""
        return [{**d["requirement"], "draft_id": d["draft_id"], "status": d["status"], "origin": d["origin"],
                 "saved_as": d.get("saved_as"), "sources": d.get("sources", []), "note": d.get("note"),
                 "quality": requirement_format.check(d["requirement"])} for d in self.drafts]

    def _draft(self, draft_id: str | None) -> dict | None:
        return next((d for d in self.drafts if d["draft_id"] == draft_id), None)

    def _put(self, requirement: dict, origin: str, sources: list[dict], draft_id: str | None = None) -> tuple[str, bool]:
        """Add a draft, or change a pending one. Returns (draft id, whether it changed an existing one)."""
        existing = self._draft(draft_id)
        if existing and existing["status"] == "pending":
            requirement["draft_id"] = existing["draft_id"]
            existing["requirement"] = requirement
            existing["sources"] = existing["sources"] + [s for s in sources if s not in existing["sources"]]
            existing["revision"] = existing.get("revision", 1) + 1
            return existing["draft_id"], True
        new_id = f"D{len(self.drafts) + 1}"
        requirement["draft_id"] = new_id
        self.drafts.append({"draft_id": new_id, "status": "pending", "origin": origin, "requirement": requirement,
                            "sources": sources, "saved_as": None, "revision": 1})
        return new_id, False

    def _record_board(self) -> None:
        _record(self.ctx, TWIN, PO, "draft_board", {"drafts": self.drafts})

    def _for_the_twin(self) -> list[dict]:
        return [{k: d["requirement"].get(k) for k in DRAFT_SUMMARY} | {"draft_id": d["draft_id"], "origin": d["origin"]}
                for d in self.drafts if d["status"] == "pending"]

    def reject(self, draft_id: str, reason: str | None = None) -> dict:
        """`reason`: why the PO rejects it, if they said (it is kept in the memory)."""
        with _turn(self.ctx, "reject", draft=draft_id):
            draft = self._set_status(draft_id, "pending", "rejected")
            self._remember_rejected(draft, reason)
            return draft

    def restore(self, draft_id: str) -> dict:
        """Undo a rejection: the draft is pending again."""
        with _turn(self.ctx, "restore", draft=draft_id):
            draft = self._set_status(draft_id, "rejected", "pending")
            self._remember_restored(draft)
            return draft

    def _set_status(self, draft_id: str, before: str, after: str) -> dict:
        draft = self._draft(draft_id)
        if not draft:
            raise KeyError(draft_id)
        if draft["status"] != before:
            raise ValueError(f"{draft_id} is {draft['status']}, not {before}")
        draft["status"] = after
        self._record_board()
        return draft

    # ------------------------------------------------------------------ conversation

    def talk(self, text: str, attachments: list[tuple[str, str]] | None = None) -> dict:
        """Receive a PO message and return what to show to the PO.

        `attachments`: (name, text) of the files that came with it. Their text is already in `text`;
        they are also kept in the memory, so that the experts can find them later.
        Returns {"action": "ask"|"propose"|"approved", "message_to_po": ..., "requirements": [...]}
        """
        with _turn(self.ctx, "po_message", text=text) as turn:
            answer = self._talk(text, attachments)
            turn.finish({"action": answer.get("action"), "message_to_po": answer.get("message_to_po"),
                         "proposed": len(answer.get("requirements") or []),
                         "saved": [s["requirement_id"] for s in answer.get("saved") or []]})
            return answer

    def _talk(self, text: str, attachments: list[tuple[str, str]] | None) -> dict:
        self._remember_attachments(attachments)
        typed = text.split("--- Attached document:", 1)[0].strip() or text[:200]  # what the PO wrote, not the files
        if self.pending_proposal and is_approval(text):
            _record(self.ctx, PO, TWIN, "approval", {"text": text})
            return self.approve()

        self._po_messages.append(typed)
        self._open_question = None
        _record(self.ctx, PO, TWIN, "po_request", {"text": text})
        facts = self._recall_person(typed)
        decision = self.twin.hear_po(text, self._for_the_twin(), facts, self._saved_here())

        consultations = 0
        while decision["action"] == "consult":
            if consultations >= MAX_CONSULTATIONS_PER_MESSAGE:
                decision = self.twin.hear_system("Consultation limit reached for this message. Ask the PO or propose with what you know.")
                if decision["action"] == "consult":
                    decision = {"action": "ask", "message_to_po": decision.get("message_to_po", ""), "requirements": []}
                break
            query = decision.get("query") or {}
            answer = self.leader.consult(query.get("question") or text, query.get("topics") or [], self.twin.language)
            self._keep_sources(answer)
            consultations += 1
            decision = self.twin.hear_leader(answer)

        # Only a proposal changes the drafts: if the Twin answers a question in between,
        # the drafts stay as they were and can still be approved.
        if decision["action"] == "propose":
            sources = [*self.sources, *({"kind": "requirement", "ref": rid} for rid in self.related)]
            withdraw = list(decision.get("withdraw") or [])
            for requirement in decision["requirements"]:
                pending = (self._draft(requirement.get("draft_id")) or {}).get("status") == "pending"
                repeats = None if pending or requirement.get("base") else self._repeats_a_saved_requirement(requirement["statement"])
                if repeats:
                    # Proposed again as it was saved ("login stays as it is"): it is not a new requirement. A real run
                    # saved the same login twice this way (08/12/2026).
                    _record(self.ctx, TWIN, SYSTEM, "draft_skipped", {"statement": requirement["statement"], "repeats": repeats})
                    continue
                before = self._snapshot(requirement.get("draft_id"))
                draft_id, changed = self._put(requirement, "chat", list(sources), requirement.get("draft_id"))
                if changed:  # what the PO said is why the draft changed
                    self._remember_revised(draft_id, before, typed, "the PO said")
            for draft_id in decision.get("remove_drafts") or []:
                draft = self._draft(draft_id)
                if draft and draft["status"] == "pending":
                    draft["status"] = "rejected"
                    self._remember_rejected(draft, typed)
                elif draft:
                    # Not a pending draft: nothing changes. A saved requirement leaves only through "withdraw", which
                    # names it. Turning "remove D2" into "withdraw what D2 became" withdrew the login in a real run: the
                    # Twin meant the TV, which had never become a draft (08/12/2026).
                    _record(self.ctx, TWIN, SYSTEM, "remove_ignored", {"draft_id": draft_id, "status": draft["status"],
                                                                     "saved_as": draft.get("saved_as")})
            self._withdraw_in_chat(withdraw, typed)
            self._record_board()
        elif decision["action"] == "ask":
            self._open_question = decision.get("message_to_po")
        self._remember_turn(typed, decision.get("message_to_po"))
        return decision

    def _keep_sources(self, answer: dict) -> None:
        for source in (answer.get("sources") or []):
            if source not in self.sources:
                self.sources.append(source)
        for rid in (answer.get("related_requirements") or []):
            if rid not in self.related:
                self.related.append(rid)

    # ------------------------------------------------------------------ meeting

    def hear_meeting(self, text: str, title: str | None = None) -> dict:
        with _turn(self.ctx, "meeting", title=title, chars=len(text)) as turn:
            answer = self._hear_meeting(text, title)
            turn.finish({"action": answer["action"], "new": len(answer["new"]), "changed": len(answer["changed"]),
                         "discarded": answer["discarded"]})
            return answer

    def _hear_meeting(self, text: str, title: str | None = None) -> dict:
        """Read a meeting (or its next part) one utterance at a time and turn it into drafts.

        As in the evaluation: the Twin drafts, the Consultative Council recommends, the Critic
        scores and the Twin votes. What the Twin keeps becomes a draft for the PO to approve; a
        draft that corrects a pending one changes it instead of creating another.
        """
        first = len(self.turns)
        new_turns = transcript.parse(text, start=first + 1)
        part = sum(1 for e in self.ctx.db.list_events(self.ctx.conversation_id, limit=100000) if e["kind"] == "meeting") + 1
        language = spoken_language(" ".join(t["text"] for t in new_turns[:40])) or self.twin.language
        self.twin.language = language or self.twin.language
        _record(self.ctx, PO, TWIN, "meeting", {"text": f"{title or 'Meeting'} (part {part}): {len(new_turns)} utterances",
                                                 "title": title, "part": part, "turns": new_turns})
        self.turns += new_turns
        code = {"English": "en", "Portuguese": "pt"}.get(language or "", "en")
        project = {"id": self.ctx.conversation_id, "title": title or "Meeting", "language": code, "turns": self.turns}
        utterances = {t["id"]: t["text"] for t in self.turns}
        critic = self.ctx.critic
        new, changed, discarded = [], [], 0

        for i in range(first, len(self.turns)):
            turn = self.turns[i]
            if transcript.leads_the_meeting(turn["speaker"]):  # the analyst only leads; it is context
                continue
            _record(self.ctx, SYSTEM, TWIN, "utterance", {"turn": turn["id"], "speaker": turn["speaker"], "text": turn["text"]})
            topics = [e["topic"] for e in self.ctx.db.list_experts() if e["id"] != "quality"]
            for draft in self.twin.draft(project, i, self._known(), len(self.drafts), DRAFTS_NOTE, topics):
                cited = {t: utterances[t] for t in draft["turns"] if t in utterances}
                if critic:  # gate of the Twin: the five item competencies of its draft
                    draft = critic.gate_draft(self.twin, draft, project)
                self.twin.send(LEADER, "query", {"question": f"draft from {turn['id']}: {draft['statement'][:100]}", "draft": draft})
                recommendation = self.leader.consult_draft(draft, cited, code)
                guidance = None
                if critic:
                    recommendation = critic.gate_recommendation(self.leader, draft, recommendation, cited, project)
                    guidance = critic.guide(draft, recommendation, project)
                final = self.twin.decide(draft, recommendation, cited, code, guidance)
                if not final["save"]:
                    discarded += 1
                    continue
                requirement = {**requirement_format.normalize({**draft, "statement": final["statement"], "class": final["class"],
                                                               "subtype": final["subtype"],
                                                               **{k: final[k] for k in ("story", "constraint") if k in final}}),
                               "topics": [draft["topic"]], "turns": draft["turns"], "links": final.get("links") or [],
                               "reason": final.get("motive") or "drafted from the meeting"}
                sources = [{"kind": "turn", "ref": t, "meeting": part} for t in draft["turns"]]
                if recommendation.get("expert_id"):
                    sources.append({"kind": "expert", "ref": recommendation["expert_id"],
                                    "version": recommendation.get("knowledge_version"), "action": recommendation.get("action")})
                replaces = draft.get("replaces") if (self._draft(draft.get("replaces")) or {}).get("status") == "pending" else None
                if not replaces and self._repeats_a_draft(requirement["statement"]):
                    discarded += 1  # said again in a later part: the draft is already there
                    continue
                # The PO approves the requirement as the vote left it, so it carries the assessment of that requirement,
                # as in the batch meeting: the report before the vote stands for it only when the vote changed nothing
                # and no check was left for the vote (the card of a reclassified draft). Only for what becomes a draft:
                # a repetition is dropped above without being assessed again.
                check = critic.for_saving(draft, recommendation, final, project, guidance) if critic else None
                if check:
                    requirement["validation"] = {k: check.get(k) for k in ("report_id", "verdict", "passed", "score", "scores",
                                                                           "failed_dimensions") if k in check}
                before = self._snapshot(replaces)
                draft_id, was_changed = self._put(requirement, "meeting", sources, replaces)
                if was_changed:
                    self._remember_revised(draft_id, before, "a later part of the meeting corrected it (" + ", ".join(draft["turns"]) + ")",
                                           "the meeting")
                (changed if was_changed else new).append(draft_id)

        reconciled = self._reconcile(new_turns, utterances, code, language, part)
        new += reconciled["new"]
        changed += [d for d in reconciled["changed"] if d not in changed]
        discarded += reconciled["dropped"]

        self._record_board()
        pending = self.pending_proposal or []
        message = phrase("meeting_read", language, utterances=len(new_turns), new=len(new), changed=len(changed),
                         discarded=discarded, pending=len(pending))
        if reconciled["count"]:
            message += phrase("meeting_changes", language, n=reconciled["count"])
        action = "propose" if pending else "ask"
        if pending:
            self.twin.send(PO, "proposal", {"text": message, "requirements": pending})
        else:
            self.twin.send(PO, "question_to_po", {"text": message})
        # The Twin keeps the meeting in its conversation, so the PO can talk about it afterwards.
        self.twin.history.append({"role": "user", "content": as_json({"from": "system", "notice": message})})
        return {"action": action, "message_to_po": message, "requirements": pending, "new": new, "changed": changed,
                "discarded": discarded}

    def _reconcile(self, turns: list[dict], utterances: dict[str, str], code: str, language: str | None, part: int) -> dict:
        """What this part of the meeting made obsolete. Nothing is saved: changes to the Repository
        become drafts for the PO, and a pending draft a later utterance dropped is rejected."""
        pending = [d for d in self.drafts if d["status"] == "pending"]
        out = {"new": [], "changed": [], "dropped": 0, "count": 0}
        for change in reconcile.run(self.ctx, self.twin, turns, code, pending):
            target, by = change["target"], change.get("by")
            sources = [{"kind": "turn", "ref": t, "meeting": part} for t in change["turns"]]
            if target.startswith("D"):  # a pending draft: no requirement exists yet
                draft = self._draft(target)
                if change["action"] != "revise" and _says_only(draft["requirement"].get("statement") or ""):
                    # "Only for desktop" is what the system does from now on, not just what it stops doing. A real run
                    # withdrew it with the requirements it replaced, and the decision itself was lost (08/12/2026).
                    continue
                if change["action"] == "revise":
                    draft["requirement"] = {**draft["requirement"], "statement": change["statement"]}
                    draft["revision"] = draft.get("revision", 1) + 1
                    out["changed"].append(target)
                else:
                    draft["status"], draft["note"] = "rejected", change["reason"]
                    out["dropped"] += 1
                out["count"] += 1
                continue
            if change["action"] == "supersede" and by.startswith("D"):  # the newer draft carries the link
                draft = self._draft(by)
                links = draft["requirement"].get("links") or []
                if not any(l.get("kind") == "supersedes" and l.get("target") == target for l in links):
                    draft["requirement"]["links"] = [*links, {"kind": "supersedes", "target": target, "reason": change["reason"]}]
                    draft["sources"] = draft["sources"] + [s for s in sources if s not in draft["sources"]]
                out["changed"].append(by)
                out["count"] += 1
                continue
            # The meeting read as a whole decides what happens to the target. A draft that, read one utterance at a
            # time, had already linked itself as its replacement lets go of it: two drafts acting on one requirement
            # left the second one rejected at approval, with no word to the PO (08/12/2026).
            for other in self.drafts:
                links = other["requirement"].get("links") or []
                if other["status"] == "pending" and any(l.get("kind") == "supersedes" and l.get("target") == target for l in links):
                    other["requirement"]["links"] = [l for l in links if not (l.get("kind") == "supersedes" and l.get("target") == target)]
                    if other["draft_id"] not in out["changed"]:
                        out["changed"].append(other["draft_id"])
            if change["action"] == "revise":
                requirement = {**reconcile.revised_content(self.ctx, self.twin, target, change, utterances, code),
                               "base": target, "links": [], "reason": change["reason"]}
                draft_id, _ = self._put(requirement, "meeting", sources)
            else:
                draft_id = self._change_draft(change, "meeting", sources, language)
            out["new"].append(draft_id)
            out["count"] += 1
        return out

    def _change_draft(self, change: dict, origin: str, sources: list[dict], language: str | None) -> str:
        """A draft that withdraws or supersedes a saved requirement, for the PO to approve like any other."""
        req = self.ctx.db.get_requirement(change["target"])
        key = "change_withdraw" if change["action"] == "withdraw" else "change_supersede"
        text = phrase(key, language, target=change["target"], by=change.get("by"), reason=change["reason"])
        change = {"action": change["action"], "target": change["target"], "by": change.get("by"),
                  "reason": change["reason"], "turns": list(change.get("turns") or [])}
        requirement = {"title": text, "statement": text, "kind": "change", "topics": req["topics"],
                       "turns": change["turns"], "reason": change["reason"], "change": change}
        draft_id, _ = self._put(requirement, origin, sources)
        return draft_id

    def _withdraw_in_chat(self, wanted: list[dict], typed: str) -> list[str]:
        """Withdrawals the Twin proposed in the chat, as drafts the PO approves.

        Only a saved requirement that still holds, and only once: a pending withdrawal of it is not repeated."""
        made = []
        for item in wanted:
            target = item["target"]
            req = self.ctx.db.get_requirement(target)
            if not req or req["status"] not in LIVE_STATUSES:
                continue
            if any(d["status"] == "pending" and (d["requirement"].get("change") or {}).get("target") == target for d in self.drafts):
                continue
            change = {"action": "withdraw", "target": target, "reason": item.get("reason") or typed[:200], "turns": []}
            made.append(self._change_draft(change, "chat", [{"kind": "conversation", "ref": self.ctx.conversation_id}],
                                           self.twin.language))
        return made

    def _saved_here(self) -> list[dict]:
        """The drafts of this conversation the PO approved, and the requirement each became (for the Twin)."""
        return [{"draft_id": d["draft_id"], "requirement": d["saved_as"], "statement": d["requirement"].get("statement")}
                for d in self.drafts if d["status"] == "approved" and str(d.get("saved_as") or "").startswith("R")
                and not d["requirement"].get("change")]

    def _repeats_a_saved_requirement(self, statement: str) -> str | None:
        """The saved requirement that still holds and says the same, if any."""
        from .evaluation import similarity
        return next((r["id"] for r in self.ctx.db.list_requirements(only_active=True)
                     if similarity(statement, r["content"].get("statement") or "") >= 0.9), None)

    def _repeats_a_draft(self, statement: str) -> bool:
        from .evaluation import similarity
        return any(similarity(statement, d["requirement"].get("statement") or "") >= 0.9
                   for d in self.drafts if d["status"] == "pending")

    def _known(self) -> list[dict]:
        """What the Twin must not draft again: the Repository and the pending drafts."""
        saved = [{"id": r["id"], "statement": r["content"].get("statement") or r["title"]}
                 for r in self.ctx.db.list_requirements(only_active=True)]
        return saved + [{"id": d["draft_id"], "statement": d["requirement"].get("statement")}
                        for d in self.drafts if d["status"] == "pending"]

    # ------------------------------------------------------------------ approval

    def approve(self, draft_ids: list[str] | None = None) -> dict:
        """Save the pending drafts (all of them, or only `draft_ids`). The conversation goes on."""
        with _turn(self.ctx, "approval", drafts=draft_ids) as turn:
            answer = self._approve(draft_ids)
            turn.finish({"action": answer.get("action"), "saved": [s["requirement_id"] for s in answer.get("saved") or []]})
            return answer

    def _approve(self, draft_ids: list[str] | None) -> dict:
        chosen = [d for d in self.drafts if d["status"] == "pending" and (draft_ids is None or d["draft_id"] in draft_ids)]
        if not chosen:
            return {"action": "ask", "message_to_po": phrase("nothing_to_approve", self.twin.language), "requirements": []}

        saved_as = {d["draft_id"]: d["saved_as"] for d in self.drafts if d.get("saved_as")}
        resolve = lambda ref: saved_as.get(ref) if isinstance(ref, str) and ref.startswith("D") else ref
        saved = []
        retired_by: dict[str, str] = {}  # requirement -> what retired it in this approval
        for draft in chosen:
            proposed = draft["requirement"]
            if proposed.get("change"):  # withdraw or supersede a saved requirement
                change = {**proposed["change"], "by": resolve(proposed["change"].get("by"))}
                outcome = reconcile.apply(self.ctx, self.twin, change, {}, self.twin.language, "po (explicit approval)",
                                          [{"kind": "conversation", "ref": self.ctx.conversation_id}])
                if not outcome:
                    # Nothing to change: the requirement no longer holds. If this same approval retired it, what the
                    # PO approved happened; otherwise the PO is told why, instead of a bare "rejected".
                    target = change["target"]
                    if target in retired_by:
                        draft["status"], draft["saved_as"] = "approved", target
                        draft["note"] = phrase("change_already_done", self.twin.language, target=target, by=retired_by[target])
                    else:
                        status = (self.ctx.db.get_requirement(target) or {}).get("status", "?")
                        draft["status"] = "rejected"
                        draft["note"] = phrase("change_not_applied", self.twin.language, target=target, status=status)
                    continue
                if outcome["action"] in ("withdraw", "supersede"):
                    retired_by[change["target"]] = draft["draft_id"]
                draft["status"], draft["saved_as"] = "approved", change["target"]
                saved.append({"requirement_id": change["target"], "version": None, "change": outcome["action"],
                              "under_review": outcome["under_review"], "links": []})
                continue
            content = {k: proposed[k] for k in REQUIREMENT_FIELDS if k in proposed}
            sources = [{"kind": "conversation", "ref": self.ctx.conversation_id}, *draft.get("sources", [])]
            if proposed.get("validation") and proposed["validation"].get("report_id"):  # which report of the Critic it was approved with
                sources.append({"kind": "validation", "ref": proposed["validation"]["report_id"],
                                "verdict": proposed["validation"].get("verdict")})
            # A link to another draft only holds once that draft is a requirement.
            links = [{**l, "target": resolve(l.get("target"))} for l in (proposed.get("links") or [])]
            links = [l for l in links if l["target"]]
            result = self.ctx.db.save_requirement(content, self.ctx.conversation_id, base_id=resolve(proposed.get("base")),
                                                  reason=proposed.get("reason"), links=links, sources=sources)
            draft["status"], draft["saved_as"] = "approved", result["requirement_id"]
            saved_as[draft["draft_id"]] = result["requirement_id"]
            for link in links:
                if link.get("kind") == "supersedes":
                    retired_by[link["target"]] = result["requirement_id"]
            _record(self.ctx, TWIN, REPOSITORY, "requirement_saved", {**result, "draft_id": draft["draft_id"],
                                                                      "decided_by": "po (explicit approval)"})
            for rid in result["under_review"]:
                _record(self.ctx, REPOSITORY, TWIN, "requirement_under_review", {"requirement_id": rid, "because_of": result["requirement_id"]})
            if draft["origin"] == "meeting":
                self._note_in_expert(result, proposed)
            else:
                self._update_experts(result)
            self._saved.append(result["requirement_id"])
            self._remember_approved(draft, proposed, result)
            saved.append(result)

        label = lambda s: f"{s['requirement_id']} ({s['change']})" if s.get("change") else f"{s['requirement_id']} v{s['version']}"
        text = phrase("saved", self.twin.language, ids=", ".join(label(s) for s in saved))
        _record(self.ctx, TWIN, PO, "confirmation", {"text": text, "saved": [s["requirement_id"] for s in saved]})
        self._record_board()
        self.ctx.db.set_conversation_status(self.ctx.conversation_id, "approved")
        return {"action": "approved", "message_to_po": text, "saved": saved, "requirements": self.pending_proposal or []}

    # ------------------------------------------------------------------ memory of the decisions (hub/)

    def _memory(self):
        hub = self.ctx.hub
        return hub if hub and hub.memory_on else None

    @staticmethod
    def _view(draft: dict) -> dict:
        """A draft as the memory records it: its content now, and which revision it is."""
        r = draft["requirement"]
        return {**{k: r.get(k) for k in ("title", "statement", "class", "subtype", "topics", "story", "constraint",
                                         "acceptance_criteria")},
                "draft_id": draft["draft_id"], "origin": draft["origin"], "revision": draft.get("revision", 1)}

    def _snapshot(self, draft_id: str | None) -> dict | None:
        """How a pending draft is right now, to tell what changed once it is changed."""
        draft = self._draft(draft_id)
        return self._view(draft) if self._memory() and draft and draft["status"] == "pending" else None

    def _remember(self, record) -> None:
        hub = self._memory()
        if hub:
            _record(self.ctx, TWIN, "memory", "memory_saved",
                    {"key": record.key, "type": record.metadata.get("tipo_registro"), "text": record.text})
            hub.remember(record)

    def _recall_person(self, typed: str) -> list[dict]:
        """What the Twin remembers about the PO that fits what they just said (Mem0). It is in the log."""
        hub = self.ctx.hub
        facts = hub.recall_person(typed) if hub else []
        if facts:
            _record(self.ctx, "memory", TWIN, "memory_facts", {"query": typed, "facts": facts})
        return facts

    def _remember_turn(self, typed: str, answer: str | None) -> None:
        """The Twin's own memory of the PO (Mem0) gets the talk: what the PO said and the Twin answered, with the
        Twin's previous message as context ("yes" means something only next to the question). Only the talk:
        decisions and files are kept exactly in the other memory, so they are not given to Mem0 as well."""
        hub = self.ctx.hub
        if hub and hub.person_memory_on and typed.strip():
            messages = [{"role": "assistant", "content": self._last_twin_text[:1500]}] if self._last_twin_text else []
            messages.append({"role": "user", "content": typed[:2000]})
            if answer:
                messages.append({"role": "assistant", "content": answer[:1500]})
            hub.remember_turn(messages)
        self._last_twin_text = answer

    def _remember_attachments(self, files: list[tuple[str, str]] | None) -> None:
        hub = self._memory()
        for name, content in (files or []) if hub else []:
            hub.remember_document(name, content)

    def _remember_revised(self, draft_id: str, before: dict | None, reason: str, by: str) -> None:
        if not self._memory() or before is None:
            return
        from .hub import decisions
        self._history.setdefault(draft_id, []).append({"by": by, "reason": reason})
        self._remember(decisions.draft_revised(conversation_id=self.ctx.conversation_id, draft=self._view(self._draft(draft_id)),
                                               before=before, reason=reason, by=by))

    def _remember_rejected(self, draft: dict, reason: str | None) -> None:
        if self._memory():
            from .hub import decisions
            n = self._times[(draft["draft_id"], "rejected")] = self._times.get((draft["draft_id"], "rejected"), 0) + 1
            self._remember(decisions.draft_rejected(conversation_id=self.ctx.conversation_id, draft=self._view(draft),
                                                    reason=(reason or "").strip() or None, number=n))

    def _remember_restored(self, draft: dict) -> None:
        if self._memory():
            from .hub import decisions
            n = self._times[(draft["draft_id"], "restored")] = self._times.get((draft["draft_id"], "restored"), 0) + 1
            self._remember(decisions.draft_restored(conversation_id=self.ctx.conversation_id, draft=self._view(draft), number=n))

    def _remember_approved(self, draft: dict, proposed: dict, result: dict) -> None:
        if not self._memory():
            return
        from .hub import decisions
        req_id, versions = result["requirement_id"], self.ctx.db.requirement_versions(result["requirement_id"])
        changes = decisions.diff_versions(versions[-2]["content"], versions[-1]["content"]) if len(versions) > 1 else None
        self._remember(decisions.requirement_approved(
            conversation_id=self.ctx.conversation_id, requirement_id=req_id, version=result["version"],
            draft=self._view(draft), content=versions[-1]["content"], reason=proposed.get("reason"), links=result["links"],
            decided_by="PO (explicit approval)", changes=changes, revisions=self._history.get(draft["draft_id"], [])))

    def _remember_ending(self, status: str, reason: str | None) -> None:
        """The conversation is over: what was never approved, and a summary for the next one to start from."""
        if not self._memory():
            return
        from .hub import decisions
        views = []
        for d in self.drafts:
            view = self._view(d)
            if d["status"] == "pending":
                self._remember(decisions.draft_abandoned(conversation_id=self.ctx.conversation_id, draft=view,
                                                         reason=(reason or "").strip() or None))
            views.append({**view, "status": "abandoned" if d["status"] == "pending" else d["status"]})
        if self._po_messages or self.turns or self.drafts:
            self._remember(decisions.session_summary(
                conversation_id=self.ctx.conversation_id, status=status, po_messages=self._po_messages,
                meeting_utterances=len(self.turns), drafts=views, saved=self._saved, open_question=self._open_question))

    def _note_in_expert(self, result: dict, proposed: dict) -> None:
        """A draft read from a meeting: the expert of its topic writes it down without the LLM, as in meeting.py."""
        for topic in proposed.get("topics") or []:
            exp = Expert.load(self.ctx, slug(topic))
            if exp:
                exp.note_requirement({"id": result["requirement_id"], "statement": proposed["statement"],
                                      "class": proposed.get("class"), "reason": proposed.get("reason")},
                                     result["links"], result["under_review"])

    def _update_experts(self, result: dict) -> None:
        """Tell the experts of every topic touched by the saved requirement."""
        db = self.ctx.db
        req = db.get_requirement(result["requirement_id"])
        topics = list(req["topics"])
        for link in result["links"]:
            target = db.get_requirement(link["target"])
            topics += [t for t in target["topics"] if t not in topics]

        trigger = {
            "kind": "requirement_approved",
            "requirement": {"id": req["id"], "version": req["current_version"],
                            "reason": db.requirement_versions(req["id"])[-1]["reason"], **req["content"]},
            "links": result["links"],
            "under_review": result["under_review"],
        }
        # Every topic is looked up in its other forms too (plataforma/plataformas). When some topic of the requirement
        # already has an expert, those experts learn it and no other is created: every approval used to create one
        # expert per topic the Twin listed, ten in one conversation about platforms (08/12/2026).
        found: dict[str, Expert] = {}
        for topic in topics:
            exp = Expert.load(self.ctx, slug(topic)) or self.leader._same_topic(slug(topic), topic)
            if exp and exp.id not in found:
                found[exp.id] = exp
        for exp in found.values():
            exp.update(trigger, f"{req['id']} v{req['current_version']} approved", self.twin.language)
        if found or not topics:
            return
        topic = topics[0]
        if self.ctx.mode == "in_meeting":
            _record(self.ctx, LEADER, REGISTRY, "pending", {"motive": "approved requirement in a topic without an expert", "topic": topic})
            return
        # A new expert reads the topic requirements when it is born, including this one.
        Expert.create(self.ctx, topic, f"Business rules and requirements about {topic}.", created_by=SYSTEM,
                      language=self.twin.language)


def feed_expert(ctx: Context, expert_id: str, document_name: str, text: str) -> int | None:
    """Give a project document (minutes, business rules, glossary) to an expert."""
    exp = Expert.load(ctx, expert_id)
    if not exp:
        raise ValueError(f"expert not found: {expert_id}")
    return exp.update({"kind": "document", "name": document_name, "text": text}, f"document {document_name}")
