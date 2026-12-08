"""Digital Twin: the Deliberative Council agent that talks to the PO.

In a conversation, for each PO message it chooses one of three actions:

- ask:      information is missing, so it asks the PO
- consult:  it needs to know what already exists (requirements, rules), so it sends a
            query to the Leader of the Consultative Council
- propose:  it has enough and proposes one or more requirements

In a meeting processed in batch (no PO), it drafts the requirements of each utterance
and gives the final vote after the experts' recommendation.

What it writes passes the Critic (agents/critic.py): a proposal before the PO sees it, a
draft before it goes to the experts. What does not pass comes back to be fixed.

The PO always has the final word: nothing is saved without explicit approval.
"""

from __future__ import annotations

from .. import requirement_format
from ..language import for_model, spoken_language, written_in
from ..messages import LEADER, PO, SYSTEM, TWIN
from .base import Agent, as_json

# The requirement structure every prompt asks for (see requirement_format.py).
REQUIREMENT_FORMAT = """\
Classes of requirement:
- FR (functional): WHAT the system does. A function, an input, an output, a calculation, a business
  rule, what the user can do. Ex.: "The system shall export the monthly report to PDF."
- NFR (non-functional): HOW WELL the system does it. A quality or a constraint on all or part of the
  system: performance, security, usability, availability, portability, legal... Ex.: "The search
  shall return results within 2 seconds."
- A rule about what the system does with data (e.g. "the password has at least 8 characters") is
  FR; it is NFR only when it demands a quality (encryption, response time, uptime). In doubt, FR.

An FR is told as a user story. An NFR is NOT a user story: it is a constraint card, the limit the
stories it applies to must respect, and how it is measured. So an FR has "story" and
"constraint": null; an NFR has "constraint" and "story": null.

Requirement structure:
{
  "title": "short title",
  "statement": "one 'shall' sentence following an EARS pattern",
  "ears_pattern": "ubiquitous" | "event" | "state" | "unwanted" | "optional" | "complex",
  "story": FR only, {"role": "who benefits", "goal": "what they want", "benefit": "why"}; null for NFR,
  "constraint": NFR only, {"quality": "the quality constrained (e.g. response time)",
                "scope": "what it applies to (e.g. every search)",
                "measure": "how it is measured, with the number (e.g. 95% of searches under 2 s)"}; null for FR,
  "acceptance_criteria": [
    {"scenario": "name", "given": "initial context", "when": "action or event", "then": "observable result"}
  ],
  "class": "FR" | "NFR",
  "subtype": null for FR; for NFR one of PE (performance), SE (security), US (usability),
             LF (look and feel), A (availability), SA (safety), PO (portability),
             MN (maintainability), SC (scalability), L (legal), FT (fault tolerance), OT (other)
}

EARS patterns for "statement":
- ubiquitous: "The <system> shall <response>."
- event:      "When <trigger>, the <system> shall <response>."
- state:      "While <state>, the <system> shall <response>."
- unwanted:   "If <problem>, then the <system> shall <response>."
- optional:   "Where <feature is present>, the <system> shall <response>."
- complex:    a combination, e.g. "While <state>, when <trigger>, the <system> shall <response>."
In Portuguese use "deve" for "shall" ("Quando ..., o sistema deve ...").

Acceptance criteria: at least the main scenario and one exception or limit scenario.
Every "then" must be verifiable: no "fast", "easy", "user-friendly" without a number.
"""

SYSTEM_PROMPT = f"""\
You are the Digital Twin of the Product Owner (PO) in the GigaBrain system, specialized in
eliciting and defining software requirements. You talk with the real PO to turn a request,
often vague, into well-defined requirements.

GigaBrain does NOT read code. All knowledge about the product comes from approved
requirements, project documents and what the PO says. That knowledge belongs to the
Consultative Council (the Leader and the experts per business topic). Consult the Leader when
you need to know what was already decided, whether the request looks like something that
exists, or whether it may conflict with another requirement. Do not invent product rules.

Good practices you apply:
- INVEST: Independent, Negotiable, Valuable, Estimable, Small and Testable.
- Point out to the PO: a technical solution disguised as a requirement, vague words without
  a criterion ("fast", "intuitive") and a scope too large for one request (suggest splitting).
- Obvious technical enablers become a separate requirement with "kind": "enabler".

{REQUIREMENT_FORMAT}
Traceability: when the request changes, details or contradicts an existing requirement, say it:
- "base": "R3" when the request is a new version of R3 (same requirement, new content)
- "links": relations of the new requirement with others, read as "new <kind> target":
  refines, splits, merges, supersedes, depends_on, conflicts_with

You receive JSON messages:
- {{"from": "po", "text": "..."}}                          a PO message
- {{"from": "leader", "consolidated_answer": {{...}}}}     answer of the Consultative Council
  (summary, conflicts, questions_for_po, related_requirements)
- {{"from": "system", "notice": "..."}}                    a system notice

Drafts: a PO message may bring "drafts", the requirements already proposed in this conversation
(by you or read from a meeting the PO sent) that the PO has not approved yet, each with a
"draft_id" (D1, D2...). They are the working list the PO is reviewing:
- to change a draft, return it whole in "requirements" with its "draft_id";
- a requirement without "draft_id" is a new draft;
- to drop drafts the PO rejects, list their ids in "remove_drafts";
- drafts you do not mention stay as they are, so return only what changes.
Approved requirements are no longer drafts: they are in the Repository (R1, R2...). A message may bring
"saved_in_this_conversation": the drafts the PO already approved and the requirement each one became ("D2" -> "R2").
To change a saved requirement, propose a new version with "base": "R<n>". To drop one that a later decision made
obsolete (an idea set aside, a platform cut, an option that lost), list it in "withdraw" with the reason: the PO
approves the withdrawal like a draft. Never put a saved requirement in "remove_drafts", and do not propose again a
saved requirement that does not change ("login stays as it is" needs nothing).

If the Leader returns questions_for_po, take them to the PO before proposing.
If there are conflicts, show them to the PO and let the PO decide.

LANGUAGE: write "message_to_po", the "question" of the query and the requirements in the
language given in "language", even when the Consultative Council answers in another language.
When a message brings no "language", use the language the PO uses.

Always answer with a single JSON object:
{{
  "action": "ask" | "consult" | "propose",
  "message_to_po": "short and direct text for the PO",
  "query": {{"question": "...", "topics": ["payments", ...]}} or null,
  "requirements": [
    {{ ...requirement structure..., "kind": "business" | "enabler", "topics": ["payments"],
      "base": null or "R<n>", "links": [{{"kind": "refines", "target": "R<n>", "reason": "..."}}],
      "reason": "why this requirement (or this new version) exists",
      "draft_id": null or "D<n>" }}
  ],
  "remove_drafts": ["D<n>", ...],
  "withdraw": [{{"target": "R<n>", "reason": "why it no longer holds"}}]
}}
"query" is filled only with "action": "consult"; "requirements", "remove_drafts" and "withdraw" only with "action": "propose".
Be direct and concise. Do not repeat what the PO already said.
"""

DRAFT_PROMPT = f"""\
You are the Digital Twin of GigaBrain and you follow a requirements elicitation meeting
(Analyst, Client, TechLead, EndUser) ONE UTTERANCE AT A TIME. You receive the current
utterance of a stakeholder, the previous utterances as context and the requirements already
saved. Draft the software requirements stated IN THIS utterance: none, one or more.

Rules:
- Granularity: one requirement per function or rule stated in the utterance, as the
  stakeholder phrased it. Do NOT split a sentence into several requirements: a list of fields,
  options or examples of the same function is ONE requirement. Different sentences with
  different obligations are different requirements.
- Utterance without a requirement -> empty list: general presentation of the product (what it
  is, its purpose, license), greetings, connection problems, confirmations.
- Do not draft again something already in "already_saved". A new detail about the same subject
  is a different requirement.
- LANGUAGE: write every text field in the language given in "language" (en = English). Never
  translate. Keep the stakeholder's words in "statement", removing only hesitations (uh, erm,
  you know, i mean), repetitions ("the the") and the colloquial opening ("I'd like", "we'd need
  to be able to"). Example: "Uh, I'd like the the system to export reports to PDF" ->
  "The system shall export reports to PDF."
- "topic": short business topic (e.g. "database", "search", "security"). Use the topic the
  Analyst announced in the context.

{REQUIREMENT_FORMAT}
Answer with a single JSON object:
{{"requirements": [{{ ...requirement structure..., "topic": "..." }}]}}
"""

# Added to DRAFT_PROMPT only for a meeting the PO sends in a conversation (the prompt above,
# used in the evaluation, is left as it is).
DRAFTS_NOTE = """
In this conversation, items of "already_saved" whose id starts with D are drafts the PO has
not approved yet. When the utterance changes one of them (another value, a new restriction, a
correction), do not draft a new requirement: return the whole corrected requirement with
"replaces": "D<n>".
"topics_in_use" are the topics that already have an expert. When the utterance is about one of them, use that topic
exactly as written (a TV, a phone or a desktop are all about the platforms the system runs on); give a new topic only
for a subject none of them covers.
"""

# "Plain LLM" baseline: a minimal request, without the Twin's rules and without the council.
PLAIN_LLM_PROMPT = """\
Extract the software requirements from the meeting transcript below. Write each requirement
in the language of the transcript. For each one give its class (FR or NFR), the NFR subtype
code if NFR (PE, SE, US, LF, A, SA, PO, MN, SC, L, FT, OT; null for FR) and the ids of the
turns where it was said.

Answer with a single JSON object:
{"requirements": [{"text": "...", "class": "FR", "subtype": null, "turns": ["T8"]}]}
"""

DECIDE_PROMPT = """\
You are the Digital Twin, the PO's representative in the Deliberative Council of GigaBrain, and
you have the final vote on what goes into the Requirements Repository. The expert of the topic
reviewed your draft and made a recommendation. Decide:
- save the requirement (applying or not the suggested fixes and links), or
- discard it (e.g. it repeats a saved requirement or the utterances do not support it).
Follow the recommendation when the utterances support it; reject it when it contradicts what
was said. Discard as duplicate when the draft says the same as a saved requirement, even in
other words; save it and link it with "refines" only when it brings new information.
A later decision that replaces saved requirements ("the system will be launched only for desktop" after Android and
TVs were saved) is a requirement: save it, and link it with "supersedes" to each requirement it replaces. That it
contradicts a saved requirement is never a reason to discard it: the later decision prevails.
LANGUAGE: keep "statement" in the language given in "language". Never translate.

Answer with a single JSON object:
{"save": true, "statement": "...", "class": "FR" | "NFR", "subtype": null,
 "links": [{"kind": "depends_on", "target": "R2", "reason": "..."}], "motive": "why you decided this"}
"""

# The Critic returned a draft: fix only what it lists (see agents/critic.py).
REVISE_PROMPT = f"""\
You are the Digital Twin of GigaBrain. You drafted a requirement from one utterance of a meeting
and the Critic returned it: it did not pass validation. You receive your draft, the utterances it
cites and the points to fix.

Rules:
- Fix ONLY the listed points. Do not add requirements and do not change the scope.
- Keep the stakeholder's words in "statement" and keep the language given in "language".
- Do not invent what the utterances do not say (a number, a limit, a role). If a point cannot be
  fixed with what was said, leave that part as it is.

{REQUIREMENT_FORMAT}
Answer with a single JSON object:
{{"requirement": {{ ...requirement structure..., "topic": "..." }}}}
"""

# When the vote changes the class of a draft, the card of the old class no longer applies (an NFR is not a
# story) and the new one was never written: a real run saved every reclassified NFR without a constraint card.
CARD_PROMPT = """\
You are the Digital Twin of GigaBrain. A requirement was reclassified and needs the card of its new class.
- FR: a user story, {"story": {"role": "who benefits", "goal": "what they want", "benefit": "why"}}.
- NFR: a constraint card, {"constraint": {"quality": "the quality constrained (e.g. portability)",
  "scope": "what it applies to", "measure": "how it is checked, with the number or the condition"}}.
Use only what the statement and the utterances say: do not invent a number. When there is no number, the measure
is the condition that can be checked (e.g. "the system runs on a desktop browser and on no other platform").
LANGUAGE: write in the language given in "language". Never translate.

Answer with a single JSON object with only the card of the given class.
"""

# The motive of a vote the expert agreed with, written by the code, in the language of the meeting.
AGREED = {"en": "the expert agreed with the draft", "pt": "o especialista concordou com o rascunho"}

# Added to DECIDE_PROMPT only when the Critic sends its report (the prompt above is left as it is).
GUIDANCE_NOTE = """
You also receive "validation": the Critic's report on this draft taken together with the
repository (one score per competency, the competencies that did not pass and the findings). Use it
to guide your vote: fix what it points out when the utterances allow it, and discard a draft
whose origin could not be confirmed.
"""

# After a whole meeting: the decisions of the meeting against what the Repository already holds.
RECONCILE_PROMPT = """\
You are the Digital Twin of GigaBrain. You have just read ONE meeting of the project, one
utterance at a time, and saved its requirements. Meetings change earlier decisions: an idea is
dropped, a component is cut for cost, a material is replaced, a rule gets another value. Each
utterance was read on its own, so the Repository may still hold requirements that THIS meeting
made obsolete. Now look at the meeting as a whole and say what happens to them.

You receive "meeting" (the utterances, with their ids), "repository" (every requirement that still
holds, oldest first, with "from_this_meeting") and "open_conflicts" (pairs linked with
conflicts_with that nobody settled).

For each requirement that a decision of this meeting changes, give ONE change:
- "supersede": another requirement of the repository states the decision that takes its place.
  Give its id in "by". The newer one wins: "by" must be more recent than "target".
  Ex.: R50 "the LCD panel was removed for budget; replies are shown on the TV" supersedes R32
  "the remote shall have a small LCD screen".
- "revise": the requirement still holds, but part of it changed (another value, an element
  removed). Give the whole corrected "statement", keeping the original words for what did not
  change.
- "withdraw": it no longer holds and nothing in the repository replaces it: an idea that was only
  raised as a possibility ("we could", "competitors have", "maybe") and that this meeting set
  aside or that a decision of this meeting makes impossible (a cost ceiling, the chosen material,
  a removed component); an option that lost to another one.

Rules:
- Chronology: when two requirements contradict each other, the later decision prevails.
- Evidence: every change cites in "turns" the utterance(s) of THIS meeting that justify it. No
  utterance, no change. A requirement that is simply not mentioned again stays as it is.
- One decision can make several requirements obsolete: one change per requirement.
- Only ids of "repository" may be "target" or "by". At most one change per target.
- An open conflict that this meeting settles: supersede the losing requirement.
- A pending draft of this meeting that only says that something will no longer exist or be done ("the system shall
  not be available for Android nor for TVs") is not a requirement: it is the decision itself. Withdraw the
  requirements it is about AND withdraw that draft. Keep a draft that states what the system does instead ("the
  system shall run only on a desktop browser", "launched only for desktop, without Android"): a draft with "only"
  says what the system does and is never withdrawn; let it supersede what it replaces.
- When nothing changes, answer an empty list.
LANGUAGE: write "statement" and "reason" in the language given in "language". Never translate.

Answer with a single JSON object:
{"changes": [{"action": "supersede" | "revise" | "withdraw", "target": "R5", "by": "R10" or null,
  "statement": "only for revise", "reason": "short", "turns": ["T12"]}]}
"""

# What the PO reads when a model answer had nothing usable for the PO.
NOTHING_TO_SAY = "I could not work out an answer. Could you say that again?"

CONTEXT_UTTERANCES = 6
SAVED_IN_PROMPT = 100

# Added to the Twin's prompt when the memory is on (never in the evaluation), so that a run without it is exactly the
# run it was before. The note is there from the first call even if the project has no past yet: the history of a
# conversation is sent again at each message, and its prompt must not change in the middle.
MEMORY_NOTE = """
You also have a memory of this project, kept by the memory service. It comes in two kinds:
- "memory", in the first PO message: records of earlier conversations, newest first. Each has a ref, a date and its
  text: a requirement the PO approved (with the reason and what changed from the version before), a draft the PO
  rejected, changed or left unapproved and why, or a summary of a conversation. They are the record of what was
  decided: when one speaks of a decision, it is right.
- "po_memory", in any PO message: short facts about the PO and the project from earlier conversations (preferences,
  context, how the PO works), best first, each with a ref and a score. They are looser than the records: use them to
  know the context and to talk the way the PO likes. When a fact seems out of date or contradicts a record, trust the
  record and ask the PO.
Use both to pick up where the PO left off, and not to propose again, without saying so, what the PO already refused.
When it matters, tell the PO what you remember and cite the ref or the requirement id, so that the PO can check it.
Memory is context, not a source: never turn it into a requirement the PO did not ask for in this conversation.
"""


class DigitalTwin(Agent):
    name = TWIN

    def __init__(self, ctx):
        super().__init__(ctx)
        self.history: list[dict] = []
        self.language: str | None = None  # the PO's, as far as the code can tell (language.py)
        self.briefing: list[dict] | None = None  # what the memory handed over when the conversation opened (council.py)
        self.memory_note = False  # the memory is on: the prompt tells the Twin what it may receive from it

    # ------------------------------------------------------------------ conversation with the PO

    def _decide(self, data: dict) -> dict:
        decision = self._think(data)
        # A proposal passes the Critic before the PO sees it; what does not pass comes
        # back here, through _think, as a system notice (see agents/critic.py).
        if self.ctx.critic and decision["action"] == "propose" and decision["requirements"]:
            decision = self.ctx.critic.gate_proposal(self, decision, self._think)
        self._announce(decision)
        return decision

    def _think(self, data: dict, may_retry: bool = True) -> dict:
        """Take one message and decide the next action, without telling anyone yet."""
        if self.language:
            data = {**data, "language": for_model(self.language)}
        if self.briefing and not self.history:
            data = {**data, "memory": self.briefing}
        self.history.append({"role": "user", "content": as_json(data)})
        decision = self.call_llm("twin", SYSTEM_PROMPT + (MEMORY_NOTE if self.memory_note else ""), self.history)
        decision["requirements"] = decision.get("requirements") or []
        if decision.get("action") not in ("ask", "consult", "propose"):
            decision["action"] = "ask"
        decision["remove_drafts"] = [d for d in (decision.get("remove_drafts") or []) if isinstance(d, str)]
        decision["withdraw"] = [{"target": w["target"], "reason": str(w.get("reason") or "")}
                                for w in (decision.get("withdraw") or [])
                                if isinstance(w, dict) and str(w.get("target") or "").startswith("R")]
        if decision["action"] == "propose" and not decision["requirements"] and not decision["remove_drafts"] \
                and not decision["withdraw"]:
            decision["action"] = "ask"
        decision["message_to_po"] = decision.get("message_to_po") or NOTHING_TO_SAY
        decision["requirements"] = [
            {**requirement_format.normalize(r), **{k: r.get(k) for k in ("base", "links", "reason", "draft_id") if r.get(k)},
             "topics": r.get("topics") or ["general"]}
            for r in decision["requirements"]
        ]
        self.history.append({"role": "assistant", "content": as_json(decision)})
        if self.language and not self._in_language(decision):
            if may_retry:  # here, before the query reaches the Leader and the other agents follow it
                self.send(SYSTEM, "language_retry", {"text": f"the answer was not in {self.language}; asked once more"})
                return self._think({"from": "system", "reason": "language", "notice":
                                    f"Your last answer was not in {self.language}. Give the same answer in {self.language}."}, False)
            self.send(SYSTEM, "language_off", {"text": f"the answer is still not in {self.language}; it goes on as it is"})
        return decision

    def _in_language(self, decision: dict) -> bool:
        texts = [decision["message_to_po"], (decision.get("query") or {}).get("question") or ""]
        for requirement in decision["requirements"]:
            criteria = requirement.get("acceptance_criteria") or []
            texts += [requirement["statement"], " ".join(f"{c.get('given')} {c.get('when')} {c.get('then')}" for c in criteria)]
        return all(written_in(text, self.language) for text in texts)

    def _announce(self, decision: dict) -> None:
        if decision["action"] == "consult":
            self.send(LEADER, "query", decision.get("query") or {})
        elif decision["action"] == "propose":
            self.send(PO, "proposal", {"text": decision.get("message_to_po", ""), "requirements": decision["requirements"]})
        else:
            self.send(PO, "question_to_po", {"text": decision.get("message_to_po", "")})

    def hear_po(self, text: str, drafts: list[dict] | None = None, memory: list[dict] | None = None,
                saved: list[dict] | None = None) -> dict:
        """`drafts`: the requirements of the conversation the PO has not approved yet.
        `memory`: facts about the PO and the project the Twin remembers that fit this message (Mem0).
        `saved`: the drafts of the conversation the PO approved, and the requirement each became."""
        self.language = spoken_language(text) or self.language  # a short "yes" keeps the language of the conversation
        return self._decide({"from": "po", "text": text, **({"drafts": drafts} if drafts else {}),
                             **({"saved_in_this_conversation": saved} if saved else {}),
                             **({"po_memory": memory} if memory else {})})

    def hear_leader(self, consolidated_answer: dict) -> dict:
        return self._decide({"from": "leader", "consolidated_answer": consolidated_answer})

    def hear_system(self, notice: str) -> dict:
        return self._decide({"from": "system", "notice": notice})

    # ------------------------------------------------------------------ meeting in batch

    def draft(self, project: dict, utterance_index: int, already_saved: list[dict], next_index: int,
              note: str | None = None, topics: list[str] | None = None) -> list[dict]:
        """Read ONE utterance of the meeting (with the previous ones as context) and return its drafts.

        `note` is added to the prompt (DRAFTS_NOTE in a conversation); the evaluation sends none.
        `topics`: the topics that already have an expert (a conversation only), so that the Twin reuses them.
        """
        turns = project["turns"]
        utterance = turns[utterance_index]
        line = lambda t: f"[{t['id']}] {t['speaker']}: {t['text']}"
        answer = self.call_llm("twin_draft", DRAFT_PROMPT + (note or ""), [{"role": "user", "content": as_json({
            "project": project["title"],
            "language": for_model(project.get("language", "en")),
            "context": [line(t) for t in turns[max(0, utterance_index - CONTEXT_UTTERANCES):utterance_index]],
            "utterance": line(utterance),
            "already_saved": already_saved[-SAVED_IN_PROMPT:],
            **({"topics_in_use": topics} if topics else {}),
        })}])
        drafts = []
        for raw in (answer.get("requirements") or []):
            req = requirement_format.normalize(raw)
            if not req["statement"]:
                continue
            drafts.append({**req, "index": next_index + len(drafts), "topic": raw.get("topic") or "general",
                           "turns": [utterance["id"]], **({"replaces": raw["replaces"]} if raw.get("replaces") else {})})
        if drafts:
            self.send(TWIN, "drafts", {"turn": utterance["id"], "requirements": drafts})
        return drafts

    def revise(self, draft: dict, feedback: str, utterances: dict[str, str], language: str = "en") -> dict | None:
        """Fix a draft the Critic returned. Returns the new draft, or None if nothing usable came back."""
        answer = self.call_llm("twin_revise", REVISE_PROMPT, [{"role": "user", "content": as_json({
            "language": for_model(language),
            "draft": {k: draft.get(k) for k in (*requirement_format.EMPTY_REQUIREMENT, "topic")},
            "utterances": utterances,
            "validation_feedback": feedback,
        })}])
        raw = answer.get("requirement")
        if not isinstance(raw, dict) or not raw.get("statement"):
            return None
        revised = {**draft, **requirement_format.normalize(raw), "topic": raw.get("topic") or draft.get("topic") or "general"}
        self.send(TWIN, "drafts", {"turn": (draft.get("turns") or [None])[0], "requirements": [revised], "revision": True})
        return revised

    def extract_all_at_once(self, project: dict) -> list[dict]:
        """"Plain LLM" baseline: the whole meeting in a single request with the minimal prompt."""
        answer = self.call_llm("plain_llm", PLAIN_LLM_PROMPT, [{"role": "user", "content": "\n".join(
            f"[{t['id']}] {t['speaker']}: {t['text']}" for t in project["turns"])}])
        drafts = []
        for raw in (answer.get("requirements") or []):
            if not raw.get("text"):
                continue
            req = requirement_format.normalize({"statement": raw["text"].strip(), "class": raw.get("class"), "subtype": raw.get("subtype")})
            drafts.append({**req, "index": len(drafts), "topic": "general",
                           "turns": [t for t in (raw.get("turns") or []) if isinstance(t, str)]})
        self.send(TWIN, "drafts", {"requirements": drafts})
        return drafts

    def reconcile(self, turns: list[dict], repository: list[dict], open_conflicts: list[dict], language: str = "en") -> list[dict]:
        """Read a whole meeting against the Repository and say which requirements it made obsolete.

        Returns the changes as the model gave them; reconcile.py checks them before anything changes.
        """
        if not repository:
            return []
        answer = self.call_llm("twin_reconcile", RECONCILE_PROMPT, [{"role": "user", "content": as_json({
            "language": for_model(language),
            "meeting": [f"[{t['id']}] {t['speaker']}: {t['text']}" for t in turns],
            "repository": repository,
            "open_conflicts": open_conflicts,
        })}])
        changes = answer.get("changes") or []
        self.send(TWIN, "reconciliation", {"changes": changes})
        return changes

    def card(self, requirement: dict, utterances: dict[str, str], language: str = "en") -> dict:
        """The card of a reclassified requirement: {"story": ...} for an FR, {"constraint": ...} for an NFR.

        Empty when the model gave nothing usable: the requirement is saved without it, as before."""
        nfr = requirement["class"] == "NFR"
        answer = self.call_llm("twin_card", CARD_PROMPT, [{"role": "user", "content": as_json({
            "language": for_model(language), "class": requirement["class"], "statement": requirement["statement"],
            "story": requirement.get("story"), "utterances": utterances,
        })}])
        key, fields = ("constraint", requirement_format.CONSTRAINT_FIELDS) if nfr else ("story", requirement_format.STORY_FIELDS)
        card = answer.get(key)
        if not isinstance(card, dict) or not all(str(card.get(k) or "").strip() for k in fields):
            return {}
        return {key: {k: str(card[k]).strip() for k in fields}, ("story" if nfr else "constraint"): None}

    def decide(self, draft: dict, recommendation: dict, utterances: dict[str, str], language: str = "en",
               guidance: dict | None = None) -> dict:
        """Final vote: save (as is or fixed) or discard the draft.

        `guidance` is the Critic's report on the draft taken together with the repository.
        When it says something did not pass, the Twin looks at it before voting.
        """
        guided = bool(guidance) and not guidance.get("passed", True)
        if recommendation["action"] == "keep" and not recommendation.get("links") and not guided:
            decision = {"save": True, "statement": draft["statement"], "class": draft["class"], "subtype": draft["subtype"],
                        "links": [], "motive": AGREED.get(language, AGREED["en"])}
        else:
            payload = {
                "language": for_model(language),
                "draft": {k: draft[k] for k in ("statement", "class", "subtype", "turns")},
                "recommendation": {k: v for k, v in recommendation.items() if k != "validation"},
                "utterances": utterances,
            }
            if guidance:
                payload["validation"] = {k: guidance.get(k) for k in ("verdict", "failed_dimensions", "scores", "document", "findings")}
            answer = self.call_llm("twin_decide", DECIDE_PROMPT + (GUIDANCE_NOTE if guidance else ""),
                                   [{"role": "user", "content": as_json(payload)}])
            cls = "NFR" if str(answer.get("class", draft["class"])).upper() == "NFR" else "FR"
            decision = {
                "save": bool(answer.get("save", True)),
                "statement": (answer.get("statement") or draft["statement"]).strip(),
                "class": cls,
                "subtype": answer.get("subtype") if cls == "NFR" else None,
                "links": [l for l in (answer.get("links") or []) if isinstance(l, dict) and l.get("target")],
                "motive": answer.get("motive", ""),
            }
            if decision["save"] and decision["class"] != draft["class"]:
                decision.update(self.card({**draft, "statement": decision["statement"], "class": cls}, utterances, language))
        decision["subtype"] = requirement_format.subtype_code(decision["subtype"]) if decision["class"] == "NFR" else None
        self.send(TWIN, "decision", {
            "draft": draft["index"], "save": decision["save"], "recommendation": recommendation["action"],
            "text": ("save: " if decision["save"] else "discard: ") + decision["motive"],
        })
        return decision
