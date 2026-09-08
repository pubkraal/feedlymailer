"""Actions: what the reader must do, derived from the dossier and kept alive.

This is the product. Everything upstream — extraction, resolution, the fact ledger,
the dossier — exists to make one action trustworthy enough to put in front of a
client, and the two grounding rules in this module are what "trustworthy" means:

- the condition must name an entity the event is actually linked to, so
  "review your security posture" cannot reach anyone;
- the verification must either quote a stored evidence span or be a state check
  the reader can observe, so no client is ever handed a command no source printed.

Both are decided in Python with no API call. The model proposes wording and says
whether a proposal is new, the same as one already open, or a replacement for one;
Python derives the urgency (commitment 4), checks the grounding, and owns the
lifecycle. Identity is `fingerprint.fingerprint(text)` and the schema's unique index
over (event, fingerprint) is the only deduplication there is.
"""

import logging
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from pydantic import BaseModel

import dossier
import emission
import events
import extract
import fingerprint as fingerprints
import llm
import naming
import store
import urgency as urgencies

log = logging.getLogger(__name__)

ACTION_CLASSES = (
    "patch",
    "mitigate",
    "monitor",
    "inventory",
    "verify",
    "policy",
    "inform",
    "assess",
)

# How long an action stands before the lifecycle expires it unheard. The scale is
# the half-life of the advice, not the severity: a patch nobody applied in a
# fortnight is no longer news, while a policy change is still live a quarter later.
EXPIRY_DAYS = {
    "patch": 14,
    "mitigate": 14,
    "verify": 10,
    "monitor": 7,
    "inventory": 30,
    "assess": 30,
    "policy": 90,
    "inform": 7,
}

# An action is advice a client acts on. An event the extractor could not place in
# the taxonomy, or could not rate, has not earned that: the first live run modelled
# two conference advertisements as events, and marketing must never be able to
# generate a to-do for a reader.
BLOCKED_KINDS = frozenset({"other"})
BLOCKED_SEVERITIES = frozenset({"unknown"})

# An event the story has left behind demands nothing of anyone. A resolved or
# retracted one is over, an archived or dormant one went quiet months ago, and a
# merged one is read through its survivor. Deriving anyway spent an Opus call and
# then wrote an action Gate 2 reported to the reader as new — the brief asserting
# an action applies when the event itself says it does not.
BLOCKED_STATES = frozenset({*events.TERMINAL_STATES, events.DORMANT_STATE})

DISPOSITIONS = ("ADD", "REUSE", "SUPERSEDE")

# Which states count as still live. Taken from Gate 2's own reading of an action,
# so "open" cannot mean one thing here and another in emission.next_checkpoint.
LIVE_STATES = ("open", "snoozed")

# The closed set of state checks a verification may be, when it quotes no stored
# span. Each is an assertion about something the reader can observe on their own
# estate, and each must begin with the observing verb. That anchor alone is not the
# rule: it caught "Run `get system status` and check the build is >= 7.4.7" while
# waving through "Confirm your build is >= 7.4.7 by running `execute factoryreset`",
# so _COMMAND_MARKERS below refuses an instruction wherever in the sentence it sits.
# Every threshold here resolves toward dropping the verification, because an action
# with no verification is merely less useful and an action with an invented one is
# actively dangerous.
_STATE_CHECKS = (
    (
        "version_floor",
        r"\b(?:build|version|release|firmware)\b.*"
        r"(?:>=|≥|\bor later\b|\bor newer\b|\bor above\b|\bat least\b)",
    ),
    (
        "exposure",
        r"\b(?:exposed|internet-facing|reachable|publicly accessible)\b",
    ),
    (
        "deployment",
        r"\b(?:whether|if)\b.*\b(?:you|your)\b.*\b(?:run|use|deploy|operate|have)\b",
    ),
    (
        "setting",
        r"\b(?:enabled|disabled|configured|set to|turned on|turned off)\b",
    ),
)

_OBSERVING_VERBS = r"^(?:confirm|verify|check)\b.*"

_STATE_CHECK_PATTERNS = tuple(
    re.compile(_OBSERVING_VERBS + tail) for _, tail in _STATE_CHECKS
)

# Shell and CLI syntax a state check has no use for: a code span, a pipe, a
# separator, a redirect, a path, a flag, a prompt. `>=` and `<=` are version
# floors rather than redirects, so they are the one exception.
_COMMAND_SYNTAX = r"[`~|;&$#/\\]|<(?!=)|>(?!=)|(?<!\w)--"

# How to look rather than what to see. A state check names the state; the moment
# it names an instrument it is carrying a procedure, and a procedure the model
# reached for is a command no source printed.
_INSTRUMENTS = r"\b(?:by|via|using)\b"

# The verbs a command is written with, including the CLI ones a vendor advisory
# uses. The reader as subject is the exception the deployment check is built on:
# "whether you run FortiGate" describes an estate, "then run fnsysctl" does not.
_COMMAND_VERBS = (
    r"(?<!you )(?<!your )\b(?:run|runs|running|execute|executes|executing|exec|"
    r"enter|entering|type|typing|invoke|invoking|issue|issuing|launch|launching|"
    r"install|reinstall|delete|remove|reboot|restart|reset|diagnose|curl|wget|"
    r"ssh|sudo|chmod|cat|grep|cli|console|terminal|shell|command|commands)\b"
)

# Verification is the one field whose worst failure is not uselessness but harm,
# so the state-check rule anchors the observing verb *and* refuses anything that
# reads like an instruction anywhere in the sentence. A command a source really
# printed is still reachable — `ground_verification` tries the stored spans first.
_COMMAND_MARKERS = re.compile("|".join((_COMMAND_SYNTAX, _INSTRUMENTS, _COMMAND_VERBS)))


DERIVE_SYSTEM = f"""You turn one event in a threat-intelligence knowledge base into the
actions a reader must take. Your audience is a client organisation, not the vendor and
not a journalist, so an action is always conditional — "if you run X, do Y" — and never
an instruction to the world at large.

You are given a bounded extract of the event's dossier and the actions already open on
it. That extract is everything you may reason from: you never see the articles, and a
claim the dossier does not carry is one you must not make.

For each action, choose a disposition:
- ADD: this event now demands something nobody has been told to do yet.
- REUSE: an action already open still says exactly this. Give its id in `supersedes`.
- SUPERSEDE: an open action is now the wrong advice and this replaces it — "monitor for
  a patch" becomes "apply 7.4.7" the day the patch lands. Give the id it replaces in
  `supersedes`. That is a replacement, not a new action and not a duplicate.

Propose nothing when the event demands nothing. An empty list is a good answer; filler
is not. Never propose "review your security posture", "stay vigilant" or "monitor the
situation" — advice that names nothing is rejected before it reaches anyone.

condition: the test a reader applies to themselves. The condition MUST name a vendor,
product, actor or vulnerability that appears in the dossier above; a condition naming
anything else is discarded by the caller, so it is wasted output.

text: the action itself, one imperative sentence, specific enough to be finished.

verification: how the reader confirms the action worked, or an empty string when you
cannot ground one. It must be EITHER a verbatim quotation from an evidence span in the
dossier, OR a state check the reader can observe: "confirm your build is >= 7.4.7",
"check whether SSL-VPN is exposed to the internet", "verify that web mode is disabled".
Never invent a command, a file path or a console step. A verification that quotes no
source and checks no observable state is dropped, and the action stands without one; an
invented command is the single worst thing this system can hand a client.

why: one line tying the action to what the dossier says, for a reader deciding whether
this is about them.

action_class: one of {", ".join(ACTION_CLASSES)}.

evidence: the shortest line of the dossier extract that supports this action.

Never state or imply how urgent an action is, and never give it a deadline. Urgency is
computed from the fact ledger by the caller; an adjective you reach for here is one the
facts have not earned."""


class ProposedAction(BaseModel):
    """One action the model proposes, before Python has grounded or dated it."""

    disposition: str
    supersedes: int | None
    condition: str
    text: str
    verification: str
    why: str
    action_class: str
    evidence: str


class ActionProposals(BaseModel):
    """Everything the model proposes for one event this run."""

    actions: list[ProposedAction]


@dataclass(frozen=True)
class Grounding:
    """The verdict of one grounding rule, and the entity that satisfied it."""

    ok: bool
    reason: str
    entity_id: int | None


def _stamp(moment: datetime) -> str:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc).isoformat()

    return moment.astimezone(timezone.utc).isoformat()


def _moment(value: str | None) -> datetime | None:
    if value is None:
        return None

    parsed = datetime.fromisoformat(value)

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)

    return parsed


def _targets(con: sqlite3.Connection, event_id: int) -> list[int]:
    """The survivor's id and every event merged into it, survivor first."""
    return store.merged_entity_ids(con, event_id)


def _placeholders(values) -> str:
    return ", ".join("?" * len(values))


def _named(con: sqlite3.Connection, ids: set[int]) -> set[int]:
    """Drop the generic entities: a name that names everyone names nobody.

    `events._linked_entities` already refuses one for candidate selection — "Cloud"
    in common is not evidence of anything — and the same is true of a condition. "If
    your organisation uses Microsoft products" is the filler rule one exists to
    stop, and a generic entity was letting it through.
    """
    if not ids:
        return ids

    ordered = sorted(ids)
    rows = con.execute(
        f"SELECT entity_id FROM entities WHERE entity_id IN ({_placeholders(ordered)})"  # nosec B608
        " AND NOT is_generic",
        ordered,
    ).fetchall()

    return {row["entity_id"] for row in rows}


def _linked_entity_ids(con: sqlite3.Connection, event_id: int) -> set[int]:
    """Every entity this event is grounded in: its edges and its facts.

    An edge to another event is not an entity a reader runs, so it is excluded;
    ids are canonicalised, because a condition names the survivor of a merge.
    """
    ids = _targets(con, event_id)
    rows = con.execute(
        "SELECT r.dst_id FROM relationships r"
        " JOIN entities n ON n.entity_id = r.dst_id"
        f" WHERE r.src_id IN ({_placeholders(ids)})"  # nosec B608
        " AND r.retracted_at IS NULL AND n.entity_type <> 'event'",
        ids,
    ).fetchall()
    linked = {store.canonical_entity_id(con, row["dst_id"]) for row in rows}

    return _named(con, linked | events.fact_entity_ids(con, event_id))


def _names_of(con: sqlite3.Connection, entity_id: int) -> list[str]:
    """The names an entity answers to: its own, and every confirmed alias.

    A provisional alias is a proposal nothing has vouched for, and the resolution
    ladder does not honour one either; grounding an action on a guess would put a
    vendor's name in front of a client on the strength of one model's hunch.
    """
    ids = _targets(con, entity_id)
    rows = con.execute(
        "SELECT canonical_name AS name FROM entities"
        f" WHERE entity_id IN ({_placeholders(ids)})"  # nosec B608
        " UNION SELECT alias AS name FROM entity_aliases"
        f" WHERE entity_id IN ({_placeholders(ids)})"  # nosec B608
        " AND status = 'confirmed'",
        [*ids, *ids],
    ).fetchall()

    return [row["name"] for row in rows]


def _mentions(haystack: str, name: str) -> int:
    """How many normalised tokens of `name` the condition names, or 0 for no match.

    Both sides go through naming.name_norm, so case, accents, punctuation and a
    legal suffix cannot separate "FORTINET, Inc." from "Fortinet". The padded
    comparison is a whole-token one: "Acme" must not match "Acmex Gateway", and a
    name that normalises to nothing needs no guard of its own — name_norm joins
    tokens with single spaces, so the empty key's " " * 2 matches no condition.
    """
    key = naming.name_norm(name)

    if f" {key} " not in haystack:
        return 0

    return len(key.split())


def ground_condition(
    con: sqlite3.Connection, *, event_id: int, condition: str
) -> Grounding:
    """Rule one: the condition must name an entity linked to the event.

    The most specific match wins — the entity whose name spends the most tokens
    inside the condition — and an exact tie goes to the lower id, so the column
    the action stores is a function of the graph and not of row order.
    """
    if not condition.strip():
        return Grounding(False, "empty_condition", None)

    linked = _linked_entity_ids(con, event_id)

    if not linked:
        return Grounding(False, "no_linked_entities", None)

    haystack = f" {naming.name_norm(condition)} "
    matched = [
        (
            -max(_mentions(haystack, name) for name in _names_of(con, entity_id)),
            entity_id,
        )
        for entity_id in sorted(linked)
    ]
    hits = [pair for pair in matched if pair[0] < 0]

    if not hits:
        return Grounding(False, "names_nothing_linked", None)

    return Grounding(True, "entity_named", min(hits)[1])


def _spans(con: sqlite3.Connection, event_id: int) -> list[str]:
    ids = _targets(con, event_id)
    holes = _placeholders(ids)
    rows = con.execute(
        f"SELECT evidence FROM event_timeline WHERE event_id IN ({holes})"  # nosec B608
        " AND evidence IS NOT NULL"
        f" UNION SELECT evidence FROM event_facts WHERE event_id IN ({holes})"  # nosec B608
        " AND evidence IS NOT NULL",
        [*ids, *ids],
    ).fetchall()

    return [row["evidence"] for row in rows]


def _is_state_check(collapsed: str) -> bool:
    if _COMMAND_MARKERS.search(collapsed):
        return False

    return any(pattern.search(collapsed) for pattern in _STATE_CHECK_PATTERNS)


def ground_verification(
    con: sqlite3.Connection, *, event_id: int, verification: str
) -> Grounding:
    """Rule two: a verification is a stored quotation or a state check, or nothing.

    The span comparison reuses extract's own normaliser rather than a second copy
    of it: two spellings of "the same text" would eventually disagree, and the one
    that let an invented command through would be the one nobody noticed.
    """
    if not verification.strip():
        return Grounding(False, "empty_verification", None)

    collapsed = extract._collapse(verification)  # noqa: SLF001

    if any(collapsed in extract._collapse(span) for span in _spans(con, event_id)):
        return Grounding(True, "quoted_evidence", None)

    if _is_state_check(collapsed):
        return Grounding(True, "state_check", None)

    return Grounding(False, "not_grounded", None)


def _open_block(con: sqlite3.Connection, event_id: int) -> str:
    ids = _targets(con, event_id)
    rows = con.execute(
        "SELECT action_id, action_class, urgency, condition, text FROM actions"
        f" WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        f" AND state IN ({_placeholders(LIVE_STATES)})"  # nosec B608
        " ORDER BY action_id",
        [*ids, *LIVE_STATES],
    ).fetchall()

    if not rows:
        return "open actions: none"

    lines = [
        f"#{row['action_id']} [{row['action_class']}] {row['condition']}"
        f" -> {row['text']}"
        for row in rows
    ]

    return "\n".join(["open actions:", *lines])


def _derive_prompt(con: sqlite3.Connection, event_id: int, now: datetime) -> str:
    block = dossier.prompt_block(dossier.load(con, event_id))

    return "\n\n".join(
        [f"Today: {now.date().isoformat()}", block, _open_block(con, event_id)]
    )


def _derivable(row: dict | None) -> bool:
    if row is None:
        log.warning("No event to derive actions for")

        return False

    if row["kind"] in BLOCKED_KINDS or row["severity"] in BLOCKED_SEVERITIES:
        log.info(
            "Event %s is %s/%s, which cannot demand an action of a reader",
            row["event_id"],
            row["kind"],
            row["severity"],
        )

        return False

    if row["state"] in BLOCKED_STATES:
        log.info(
            "Event %s is %s, so it demands nothing further of a reader",
            row["event_id"],
            row["state"],
        )

        return False

    return True


def derive(
    client,
    con: sqlite3.Connection,
    *,
    event_id: int,
    now: datetime,
    model: str = llm.OPUS,
    usage: llm.UsageTracker | None = None,
) -> ActionProposals | None:
    """Ask the model what this event demands of a reader, or None for nothing to ask.

    The prompt sees the dossier extract and the event's open actions, never article
    text: commitment 1 is that an article is read once, and by here it has been.
    """
    row = events.event_row(con, event_id)

    if not _derivable(row):
        return None

    return llm.ask(
        client,
        system=DERIVE_SYSTEM,
        prompt=_derive_prompt(con, event_id, now),
        schema=ActionProposals,
        model=model,
        usage=usage,
    )


@dataclass(frozen=True)
class _Applied:
    """What one event's proposals did to the table."""

    action_ids: list[int]
    created: int = 0
    superseded: int = 0


@dataclass(frozen=True)
class _Landed:
    """Where one proposal landed: the row it is now on, and how it got there."""

    action_id: int | None
    created: bool = False
    replaced: bool = False


def _reject(
    con: sqlite3.Connection,
    *,
    event_id: int,
    proposal: ProposedAction,
    method: str,
    reason: str,
    run_id: int | None,
    now: datetime,
) -> None:
    """Record a refused proposal where `kb.py audit` will show it.

    The decision log's scopes are closed, so an action refusal is logged against
    the event it was proposed for. It carries no confidence, which keeps it out of
    the audit's "matches nobody was sure about" query while leaving it readable.
    """
    log.warning("Rejecting action %r for event %s: %s", proposal.text, event_id, reason)
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope="event",
        decision="reject",
        method=method,
        chosen_id=event_id,
        mention_text=proposal.condition,
        reasoning=f"{reason}: {proposal.text}",
        evidence=proposal.evidence,
    )


def _verification(con: sqlite3.Connection, event_id: int, proposed: str) -> str | None:
    """The proposed verification if it is grounded, else nothing at all.

    The action itself survives an ungrounded verification: advice without a check
    is weaker, advice with an invented check is dangerous.
    """
    grounding = ground_verification(con, event_id=event_id, verification=proposed)

    if grounding.ok:
        return proposed

    log.info(
        "Dropping verification %r on event %s: %s", proposed, event_id, grounding.reason
    )

    return None


def _source_article(con: sqlite3.Connection, ids: list[int]) -> str | None:
    row = con.execute(
        "SELECT article_id FROM event_timeline"
        f" WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        " AND article_id IS NOT NULL"
        " ORDER BY occurred_at DESC, entry_id DESC LIMIT 1",
        ids,
    ).fetchone()

    return None if row is None else row["article_id"]


def _existing(
    con: sqlite3.Connection, ids: list[int], digest: str
) -> sqlite3.Row | None:
    return con.execute(
        f"SELECT * FROM actions WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        " AND fingerprint = ?",
        [*ids, digest],
    ).fetchone()


def _insert(
    con: sqlite3.Connection,
    *,
    event_id: int,
    proposal: ProposedAction,
    verification: str | None,
    urgency: str,
    digest: str,
    entity_id: int | None,
    article_id: str | None,
    now: datetime,
) -> int:
    expires = now + timedelta(days=EXPIRY_DAYS[proposal.action_class])
    cur = con.execute(
        "INSERT INTO actions (event_id, condition, text, verification, why,"
        " fingerprint, action_class, urgency, state, condition_entity_id,"
        " source_article_id, created_at, expires_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?, ?, ?)",
        (
            event_id,
            proposal.condition,
            proposal.text,
            verification,
            proposal.why,
            digest,
            proposal.action_class,
            urgency,
            entity_id,
            article_id,
            _stamp(now),
            _stamp(expires),
        ),
    )

    return cur.lastrowid


def _reuse(existing: sqlite3.Row) -> int | None:
    """Land a proposal on the row that already carries its fingerprint.

    Nothing about the row changes. The wording is the one first written, because
    the fingerprint says the two sentences are the same instruction and rewriting
    it every run would churn a brief nobody could read; the urgency has already
    been swept by `_escalate`, which does not care whether the model re-proposed
    this action. A closed action is left closed: the lifecycle decided that, and a
    re-derivation must not quietly undo it.
    """
    if existing["state"] not in LIVE_STATES:
        log.info(
            "Action %s is %s; not reopening it for a repeated proposal",
            existing["action_id"],
            existing["state"],
        )

        return None

    return existing["action_id"]


def _replace(
    con: sqlite3.Connection,
    *,
    ids: list[int],
    predecessor: int | None,
    successor: int,
    now: datetime,
) -> bool:
    """Close the action this one replaces, if it is really this event's and still live.

    A predecessor of None needs no guard: `WHERE action_id = NULL` matches no row,
    which is the same refusal by a shorter road.
    """
    cur = con.execute(
        "UPDATE actions SET state = 'superseded', superseded_by = ?, closed_at = ?,"
        " close_reason = 'superseded' WHERE action_id = ?"
        f" AND event_id IN ({_placeholders(ids)})"  # nosec B608
        f" AND state IN ({_placeholders(LIVE_STATES)})",  # nosec B608
        [successor, _stamp(now), predecessor, *ids, *LIVE_STATES],
    )

    if cur.rowcount == 0:
        log.warning(
            "Action %s cannot supersede %s: no live action of this event carries that id",
            successor,
            predecessor,
        )

        return False

    return True


def _disposition(proposal: ProposedAction) -> str:
    """The proposal's disposition in the vocabulary's own spelling.

    Free-text drift is the failure this project has already had once — the live run
    of 2026-09-07 saw `patch_status` arrive in five spellings — and here the cost is
    silent: a "supersede" the exact-case test missed left the advice the model had
    just called wrong standing in front of the reader, with nothing to correct it.
    An unrecognised value is still an addition, which is what it was before, because
    a new action is the safe reading of a word nobody understands.
    """
    said = proposal.disposition.strip().upper()

    if said not in DISPOSITIONS:
        log.warning("Reading unknown disposition %r as ADD", proposal.disposition)

    return said


def _supersession(
    con: sqlite3.Connection,
    *,
    ids: list[int],
    disposition: str,
    predecessor: int | None,
    successor: int,
    now: datetime,
) -> bool:
    """Close the action this proposal replaces, whichever row the proposal landed on.

    A SUPERSEDE whose wording fingerprints to an action already open lands on that
    row rather than a new one, and the replacement still has to happen: leaving it
    to the insert path once left "monitor for a patch" open beside "apply 7.4.7",
    with Gate 2 seeing no change at all to correct it later. An action cannot
    supersede itself — that is a REUSE the model mislabelled.
    """
    if disposition != "SUPERSEDE" or predecessor == successor:
        return False

    return _replace(con, ids=ids, predecessor=predecessor, successor=successor, now=now)


def _apply_one(
    con: sqlite3.Connection,
    *,
    ids: list[int],
    proposal: ProposedAction,
    urgency: str,
    article_id: str | None,
    run_id: int | None,
    now: datetime,
) -> _Landed:
    event_id = ids[0]

    if proposal.action_class not in ACTION_CLASSES:
        _reject(
            con,
            event_id=event_id,
            proposal=proposal,
            method="unknown_action_class",
            reason=f"unknown action class {proposal.action_class!r}",
            run_id=run_id,
            now=now,
        )

        return _Landed(None)

    condition = ground_condition(con, event_id=event_id, condition=proposal.condition)

    if not condition.ok:
        _reject(
            con,
            event_id=event_id,
            proposal=proposal,
            method="condition_not_grounded",
            reason=condition.reason,
            run_id=run_id,
            now=now,
        )

        return _Landed(None)

    digest = fingerprints.fingerprint(proposal.text)
    existing = _existing(con, ids, digest)
    disposition = _disposition(proposal)

    # The unique index over (event, fingerprint) is the only deduplication there is,
    # so a collision the model called ADD is a REUSE whatever the model said.
    if existing is not None:
        reused = _reuse(existing)
        replaced = reused is not None and _supersession(
            con,
            ids=ids,
            disposition=disposition,
            predecessor=proposal.supersedes,
            successor=reused,
            now=now,
        )

        return _Landed(reused, replaced=replaced)

    action_id = _insert(
        con,
        event_id=event_id,
        proposal=proposal,
        verification=_verification(con, event_id, proposal.verification),
        urgency=urgency,
        digest=digest,
        entity_id=condition.entity_id,
        article_id=article_id,
        now=now,
    )
    replaced = _supersession(
        con,
        ids=ids,
        disposition=disposition,
        predecessor=proposal.supersedes,
        successor=action_id,
        now=now,
    )

    return _Landed(action_id, created=True, replaced=replaced)


def _escalate(
    con: sqlite3.Connection, ids: list[int], urgency: str, now: datetime
) -> None:
    """Lift every live action of the event to the urgency its facts now imply.

    Urgency is derived from the event's facts and severity, so it belongs to the
    event and not to whichever actions the model happened to mention this run: a
    flaw that became exploited-in-wild makes every standing instruction about it
    more urgent, including the ones nobody re-proposed. It only ever rises —
    `urgency.is_escalation` decides — because a fact ledger that has gone quiet is
    not evidence that the danger receded.

    The checkpoint is pulled back to now, which is what makes the lift outlive this
    run. Gate 2's delta is run-local and only one run a day carries a brief, so an
    escalation on any of the other five was computed, discarded, and never seen: the
    next morning's BEFORE snapshot already held the new urgency and reported nothing.
    A checkpoint in the past is the one durable way the ledger has of saying "the
    reader has not been told about this yet", and it survives until a brief goes out.
    """
    rows = con.execute(
        f"SELECT action_id, urgency FROM actions WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        f" AND state IN ({_placeholders(LIVE_STATES)})",  # nosec B608
        [*ids, *LIVE_STATES],
    ).fetchall()
    lifted = [
        row["action_id"]
        for row in rows
        if urgencies.is_escalation(row["urgency"], urgency)
    ]

    if not lifted:
        return

    log.info("Raising %d standing action(s) to urgency %s", len(lifted), urgency)
    con.execute(
        "UPDATE actions SET urgency = ?, next_surface_at = ?"
        f" WHERE action_id IN ({_placeholders(lifted)})",  # nosec B608
        [urgency, _stamp(now), *lifted],
    )
    con.commit()


def _apply(
    con: sqlite3.Connection,
    *,
    event_id: int,
    proposals,
    facts: dict[str, str],
    severity: str,
    run_id: int | None,
    now: datetime,
) -> _Applied:
    ids = _targets(con, event_id)
    article_id = _source_article(con, ids)
    # Commitment 4: the model asserts facts and proposes wording; the ladder is
    # Python's. `deadline` stays None until Phase 5 enrichment gives a KEV due date
    # a fact can carry — an inferred deadline would be an urgency nobody can check.
    urgency = urgencies.derive_urgency(facts, severity, None, now.date())
    _escalate(con, ids, urgency, now)
    applied = _Applied([])

    for proposal in proposals:
        landed = _apply_one(
            con,
            ids=ids,
            proposal=proposal,
            urgency=urgency,
            article_id=article_id,
            run_id=run_id,
            now=now,
        )
        con.commit()

        if landed.action_id is None:
            continue

        applied = _Applied(
            [*applied.action_ids, landed.action_id],
            applied.created + int(landed.created),
            applied.superseded + int(landed.replaced),
        )

    return applied


def apply(
    con: sqlite3.Connection,
    *,
    event_id: int,
    proposals,
    facts: dict[str, str],
    severity: str,
    run_id: int | None,
    now: datetime,
) -> list[int]:
    """Ground, date and write one event's proposals; the ids they landed on.

    A proposal that fails a grounding rule is refused and logged rather than
    written, so the list is shorter than the proposals whenever the model reached
    for filler. Ids repeat when two proposals share a fingerprint: the database
    says they are one instruction.

    Every live action of the event is swept to the urgency the facts now imply,
    proposed again this run or not, so an empty proposal list is still worth
    applying when the ledger moved.
    """
    return _apply(
        con,
        event_id=event_id,
        proposals=proposals,
        facts=facts,
        severity=severity,
        run_id=run_id,
        now=now,
    ).action_ids


def _state_of(row: sqlite3.Row) -> emission.ActionState:
    return emission.ActionState(
        action_id=row["action_id"],
        fingerprint=row["fingerprint"],
        urgency=row["urgency"],
        state=row["state"],
        created_at=_moment(row["created_at"]),
        last_emitted_at=_moment(row["last_emitted_at"]),
        emit_count=row["emit_count"],
        next_surface_at=_moment(row["next_surface_at"]),
        superseded_by=row["superseded_by"],
    )


def open_actions(
    con: sqlite3.Connection, *, event_id: int | None = None
) -> list[emission.ActionState]:
    """The live actions, as Gate 2 reads them: everything open or snoozed."""
    clauses = [f"state IN ({_placeholders(LIVE_STATES)})"]  # nosec B608
    values: list = [*LIVE_STATES]

    if event_id is not None:
        ids = _targets(con, event_id)
        clauses.append(f"event_id IN ({_placeholders(ids)})")  # nosec B608
        values.extend(ids)

    rows = con.execute(
        f"SELECT * FROM actions WHERE {' AND '.join(clauses)}"  # nosec B608
        " ORDER BY action_id",
        values,
    ).fetchall()

    return [_state_of(row) for row in rows]


def snapshot(con: sqlite3.Connection) -> list[emission.ActionState]:
    """Every action in whatever state it is in — the input to emission.action_delta.

    Closed and superseded rows are in it deliberately: Gate 2 decides by comparing
    two of these, and an action that vanished from the second could not be told
    apart from one nobody ever wrote.
    """
    rows = con.execute("SELECT * FROM actions ORDER BY action_id").fetchall()

    return [_state_of(row) for row in rows]


# The close_reason `expire` stamps, and the one `unreported_expiries` reads back.
EXPIRED_REASON = "expired_unheard"


def expire(con: sqlite3.Connection, now: datetime) -> list[dict]:
    """Expire every live action past its date, and report what went unheard.

    Live, not open: a snooze defers when the reader is asked again, and it does not
    extend how long the advice is worth giving. A patch action snoozed for a month
    is stale a fortnight in whether anyone deferred it or not, and expiring it says
    so — where leaving it snoozed would keep it out of every listing and every
    brief for ever, which is the one outcome a deferral must not produce.

    Deviation from the brief's `-> int`: `len()` is still the count, but the silent
    expiry of a patch action is itself information — the brief has to be able to
    say which advice nobody acted on, and a bare count cannot.
    """
    stamp = _stamp(now)
    rows = con.execute(
        f"SELECT action_id FROM actions WHERE state IN ({_placeholders(LIVE_STATES)})"  # nosec B608
        " AND expires_at < ?",
        [*LIVE_STATES, stamp],
    ).fetchall()
    ids = [row["action_id"] for row in rows]

    if not ids:
        return []

    con.execute(
        "UPDATE actions SET state = 'expired', closed_at = ?, close_reason = ?"
        f" WHERE action_id IN ({_placeholders(ids)})",  # nosec B608
        [stamp, EXPIRED_REASON, *ids],
    )
    con.commit()
    expired = con.execute(
        f"SELECT * FROM actions WHERE action_id IN ({_placeholders(ids)})"  # nosec B608
        " ORDER BY action_id",
        ids,
    ).fetchall()

    return [dict(row) for row in expired]


def unreported_expiries(con: sqlite3.Connection) -> list[dict]:
    """Every expiry the reader has not been shown yet, oldest first.

    `expire` returns what it expired on the run that happened to notice, and commits
    it. On the documented four-hourly cron five runs in six send no brief, so an
    expiry landing on one of them was reported nowhere: the next run has nothing left
    to expire, and the BEFORE snapshot is deliberately taken after the sweep, so Gate
    2 has nothing to say either. Reading it back out of the table is what makes the
    report outlive the run that made it.

    "Not shown" is `last_emitted_at`, which `touch_emitted` stamps only once Mailgun
    has accepted a brief carrying the action. An expiry closed after that stamp — or
    on an action that was never emitted at all — is one the reader still has coming.
    """
    rows = con.execute(
        "SELECT * FROM actions WHERE state = 'expired' AND close_reason = ?"
        " AND (last_emitted_at IS NULL OR closed_at > last_emitted_at)"
        " ORDER BY action_id",
        (EXPIRED_REASON,),
    ).fetchall()

    return [dict(row) for row in rows]


# What an event's own state does to the actions standing on it. A resolved or
# retracted story is over, so everything it asked for is done with; a mitigated one
# has answered exactly the question a monitor was watching for, and nothing else.
_CLOSE_ALL_STATES = ("resolved", "retracted")
_CLOSE_MONITORING_STATE = "mitigated"


def close_for_event(
    con: sqlite3.Connection, *, event_id: int, state: str, now: datetime
) -> int:
    """Close the actions an event's new state has answered. Returns how many."""
    ids = _targets(con, event_id)
    clauses = [
        f"event_id IN ({_placeholders(ids)})",  # nosec B608
        f"state IN ({_placeholders(LIVE_STATES)})",  # nosec B608
    ]
    values: list = [_stamp(now), f"event_{state}", *ids, *LIVE_STATES]

    if state == _CLOSE_MONITORING_STATE:
        clauses.append("action_class = 'monitor'")
    elif state not in _CLOSE_ALL_STATES:
        return 0

    cur = con.execute(
        "UPDATE actions SET state = 'completed', closed_at = ?, close_reason = ?"
        f" WHERE {' AND '.join(clauses)}",  # nosec B608
        values,
    )
    con.commit()

    return cur.rowcount


def touch_emitted(con: sqlite3.Connection, action_ids, now: datetime) -> None:
    """Record that these actions were emitted, and put them back on the ageing ladder.

    Ids are deduplicated because `apply` returns one twice when two proposals share a
    fingerprint: the database says they are one instruction, and one emission of one
    instruction is one emission. Counting it twice skipped a rung of the ladder.
    """
    stamp = _stamp(now)

    for action_id in dict.fromkeys(action_ids):
        row = con.execute(
            "SELECT * FROM actions WHERE action_id = ?", (action_id,)
        ).fetchone()

        if row is None:
            log.warning("Cannot record an emission of unknown action %s", action_id)

            continue

        emitted = _state_of(row)
        emitted = emission.ActionState(
            action_id=emitted.action_id,
            fingerprint=emitted.fingerprint,
            urgency=emitted.urgency,
            state=emitted.state,
            created_at=emitted.created_at,
            last_emitted_at=now,
            emit_count=emitted.emit_count + 1,
            next_surface_at=emitted.next_surface_at,
            superseded_by=emitted.superseded_by,
        )
        checkpoint = emission.next_checkpoint(emitted, now)
        con.execute(
            "UPDATE actions SET emit_count = ?, first_emitted_at = COALESCE(?, ?),"
            " last_emitted_at = ?, next_surface_at = ? WHERE action_id = ?",
            (
                emitted.emit_count,
                row["first_emitted_at"],
                stamp,
                stamp,
                None if checkpoint is None else _stamp(checkpoint),
                action_id,
            ),
        )

    con.commit()


# Opus calls per run. An event whose dossier changed is worth one; the cap is what
# stops a day of heavy news from spending an unbounded amount on a single run.
DERIVATION_BUDGET = 20


@dataclass(frozen=True)
class ActionRun:
    """What one run did to the action table, for the counters and the log line."""

    derived: int = 0
    created: int = 0
    superseded: int = 0
    closed: int = 0
    expired: int = 0
    failed: int = 0


def _budget(cfg: dict) -> int:
    return (cfg.get("actions") or {}).get("derivation_budget", DERIVATION_BUDGET)


def _considered(con: sqlite3.Connection, changed_event_ids) -> list[int]:
    """The events to derive for: canonical, deduplicated, in the order given.

    Two ids that merged into one event are one event, and deriving twice would
    spend a second Opus call to be told the same thing.
    """
    seen: dict[int, None] = {}

    for event_id in changed_event_ids:
        seen.setdefault(_targets(con, event_id)[0])

    return list(seen)


def _one(
    con: sqlite3.Connection,
    client,
    *,
    event_id: int,
    run_id: int | None,
    now: datetime,
    model: str,
    usage: llm.UsageTracker | None,
) -> ActionRun:
    row = events.event_row(con, event_id)

    if row is None:
        log.warning("No event %s to derive actions for", event_id)

        return ActionRun()

    proposals = derive(
        client, con, event_id=event_id, now=now, model=model, usage=usage
    )
    # `_apply` runs even when the model gave nothing: the urgency sweep inside it
    # is derived from the ledger, so an event whose facts escalated still reaches
    # the reader through its standing actions when the API call failed.
    applied = _apply(
        con,
        event_id=event_id,
        proposals=[] if proposals is None else proposals.actions,
        facts=events.facts_by_key(con, event_id),
        severity=row["severity"],
        run_id=run_id,
        now=now,
    )

    # Closure runs after the proposals land, not before: an event that reached
    # `resolved` this run has answered the action it just asked for as well as the
    # ones already standing, and the reader should be told both.
    return ActionRun(
        derived=int(proposals is not None),
        created=applied.created,
        superseded=applied.superseded,
        closed=close_for_event(con, event_id=event_id, state=row["state"], now=now),
    )


def _plus(total: ActionRun, one: ActionRun) -> ActionRun:
    return ActionRun(
        derived=total.derived + one.derived,
        created=total.created + one.created,
        superseded=total.superseded + one.superseded,
        closed=total.closed + one.closed,
        expired=total.expired + one.expired,
        failed=total.failed + one.failed,
    )


def run(
    con: sqlite3.Connection,
    client,
    *,
    changed_event_ids,
    run_id: int | None,
    now: datetime,
    cfg: dict,
    usage: llm.UsageTracker | None = None,
) -> ActionRun:
    """Derive, ground and age the actions of every event whose dossier moved.

    Only the changed events are derived: re-deriving an unchanged one costs an Opus
    call to be handed back the actions it already has. One event's failure is
    logged, counted and stepped over — the same contract resolve.run keeps, because
    a single malformed event must never cost the reader the rest of the brief.
    """
    total = ActionRun()

    for event_id in _considered(con, changed_event_ids)[: _budget(cfg)]:
        try:
            total = _plus(
                total,
                _one(
                    con,
                    client,
                    event_id=event_id,
                    run_id=run_id,
                    now=now,
                    model=llm.deep_model(cfg),
                    usage=usage,
                ),
            )
        except Exception:  # one event must never cost the rest of the batch
            log.exception("Could not derive actions for event %s", event_id)
            con.rollback()
            total = _plus(total, ActionRun(failed=1))

    return _plus(total, ActionRun(expired=len(expire(con, now))))
