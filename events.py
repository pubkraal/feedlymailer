"""Event dossiers: creation, the timeline, and the Gate 1 fact ledger.

Every statement touching `events`, `event_timeline` and `event_facts` lives here,
so the counters, the idempotency of a replayed article and the supersession rules
of the ledger cannot be bypassed or drift apart.

The lifecycle — the state machine, dormancy, resurfacing and the reconciliation
of two events that turn out to be one story — is the last section of the file.
"""

import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import combinations

from pydantic import BaseModel

import dossier
import extract
import llm
import novelty
import store

# One event has one exploitation state, one patch state, one base score and one count
# of each kind. Leaving a superseded value in force lets the older assertion read as
# novel again on every re-run, which re-marks the event material forever.
SINGLE_VALUED_KEYS = (
    "exploitation_status",
    "patch_status",
    "cvss_base",
    *novelty.MAGNITUDE_KEYS,
)

CLOSED_STATES = ("merged", "archived")

_MAX_SQL_VARIABLES = 900


@dataclass(frozen=True)
class AssertedFact:
    """One fact as an article asserted it, with the span that was verified against it.

    Commitment 5 travels here rather than inside `novelty.Fact`: Gate 1 compares
    claims, and a span on the dataclass it compares would put provenance inside
    every novelty comparison. A fact nobody quoted carries no span at all.

    `entity_id` rides here for the same reason: it is the identity behind the value,
    resolved by the caller, and Gate 1 must stay a comparison over strings. A value
    the caller could not place on an entity carries no id at all.
    """

    fact: novelty.Fact
    evidence: str | None = None
    entity_id: int | None = None


@dataclass(frozen=True)
class FactVerdict:
    """One asserted fact, Gate 1's verdict on it, and the ledger row it landed on."""

    fact: novelty.Fact
    novel: bool
    reason: str
    fact_id: int | None


def _stamp(moment: str | datetime) -> str:
    if isinstance(moment, str):
        return moment

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc).isoformat()

    return moment.astimezone(timezone.utc).isoformat()


def _chunks(values: list, size: int = _MAX_SQL_VARIABLES):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _placeholders(values) -> str:
    return ", ".join("?" * len(values))


def _target(con: sqlite3.Connection, event_id: int) -> int:
    """The surviving event id, or the given one when no entity carries it.

    An unknown id is handed back untouched so the foreign keys refuse it, rather
    than being turned into a LookupError that hides a broken link.
    """
    known = con.execute(
        "SELECT 1 FROM entities WHERE entity_id = ?", (event_id,)
    ).fetchone()

    if known is None:
        return event_id

    return store.canonical_entity_id(con, event_id)


def _targets(con: sqlite3.Connection, event_id: int) -> list[int]:
    """Every id whose rows belong to this event: the survivor and all it absorbed.

    A merge is a soft pointer, so the absorbed event's timeline entries and ledger
    rows keep its old id. Reading only the survivor's id would make them invisible.
    """
    return store.merged_entity_ids(con, _target(con, event_id))


def create(
    con: sqlite3.Connection,
    *,
    title: str,
    kind: str,
    severity: str,
    article: dict,
    run_id: int | None,
    now: datetime,
    confidence: float | None = None,
) -> int:
    """Create the entity row and its events row, returning the event_id.

    Activity starts at the article's publication date when it has one: ingest time
    would silently reorder history against articles that were fetched late.
    """
    stamp = _stamp(now)
    activity = article.get("published_at") or stamp

    try:
        cur = con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('event', ?, NULL, ?, ?)",
            (title, stamp, stamp),
        )
        event_id = cur.lastrowid
        con.execute(
            "INSERT INTO events (event_id, title, kind, severity, created_at,"
            " first_activity_at, last_activity_at, created_run_id,"
            " creation_confidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                title,
                kind,
                severity,
                stamp,
                activity,
                activity,
                run_id,
                confidence,
            ),
        )
    except sqlite3.Error:
        con.rollback()
        raise

    con.commit()

    return event_id


# Recomputed from the timeline rather than incremented: a counter that drifts
# from the entries it counts is a dossier nobody can trust.
_COUNTERS = """
UPDATE events SET
    article_count = (SELECT COUNT(*) FROM event_timeline WHERE event_id IN ({ids})),
    material_count = (SELECT COUNT(*) FROM event_timeline
        WHERE event_id IN ({ids}) AND materiality = 'material'),
    last_material_at = (SELECT MAX(occurred_at) FROM event_timeline
        WHERE event_id IN ({ids}) AND materiality = 'material'),
    last_activity_at = MAX(last_activity_at, (SELECT MAX(occurred_at)
        FROM event_timeline WHERE event_id IN ({ids}))),
    source_count = (SELECT COUNT(DISTINCT a.source) FROM event_timeline t
        JOIN articles a ON a.article_id = t.article_id
        WHERE t.event_id IN ({ids}) AND a.source <> '')
WHERE event_id = ?
"""


def _recount(con: sqlite3.Connection, target: int, ids: list[int]) -> None:
    statement = _COUNTERS.format(ids=_placeholders(ids))  # nosec B608

    con.execute(statement, [*ids * 5, target])


def append(
    con: sqlite3.Connection,
    *,
    event_id: int,
    article_id: str,
    occurred_at: str | datetime | None,
    development_type: str,
    materiality: str,
    delta_summary: str,
    evidence: str | None,
    confidence: float | None,
    run_id: int | None,
    now: datetime,
    suppress_reason: str | None = None,
) -> int | None:
    """Append one timeline entry; None when this article is already on this event.

    Absorbed entries are written like any other: an article that added nothing is
    still the answer to "why did nobody tell me about this".
    """
    ids = _targets(con, event_id)
    target = ids[0]
    seen = con.execute(
        "SELECT 1 FROM event_timeline"
        f" WHERE event_id IN ({_placeholders(ids)}) AND article_id = ?",  # nosec B608
        [*ids, article_id],
    ).fetchone()

    if seen is not None:
        return None

    stamp = _stamp(now)
    cur = con.execute(
        "INSERT INTO event_timeline (event_id, article_id, occurred_at,"
        " development_type, materiality, suppress_reason, delta_summary, evidence,"
        " confidence, created_at, run_id)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            target,
            article_id,
            _stamp(occurred_at) if occurred_at is not None else stamp,
            development_type,
            materiality,
            suppress_reason,
            delta_summary,
            evidence,
            confidence,
            stamp,
            run_id,
        ),
    )
    _recount(con, target, ids)
    con.commit()

    return cur.lastrowid


def existing_facts(con: sqlite3.Connection, event_id: int) -> list[novelty.Fact]:
    """The facts in force, as novelty.Fact, oldest first."""
    ids = _targets(con, event_id)
    rows = con.execute(
        "SELECT fact_key, fact_value, numeric_value FROM event_facts"
        f" WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        " AND superseded_at IS NULL"
        " ORDER BY first_seen_at, fact_id",
        ids,
    ).fetchall()

    return [
        novelty.Fact(row["fact_key"], row["fact_value"], row["numeric_value"])
        for row in rows
    ]


def _asserted(fact: novelty.Fact | AssertedFact) -> AssertedFact:
    """Read a caller's fact as an assertion, whether or not it came with a span."""
    if isinstance(fact, AssertedFact):
        return fact

    return AssertedFact(fact)


def _span(evidence: str | None) -> str | None:
    """Reduce a missing or blank span to NULL, keeping a real one character-exact.

    An empty string in `evidence` would read back as a quotation of nothing, which
    is a different claim from "nobody quoted this" and one no article ever made.
    """
    if not (evidence or "").strip():
        return None

    return evidence


def _ledger_row(
    con: sqlite3.Connection,
    event_id: int,
    asserted: AssertedFact,
    article_id: str | None,
    entry_id: int | None,
    stamp: str,
) -> int:
    fact = asserted.fact
    known = con.execute(
        "SELECT fact_id, numeric_value FROM event_facts"
        " WHERE event_id = ? AND fact_key = ? AND fact_value = ?",
        (event_id, fact.key, fact.value),
    ).fetchone()

    if known is None:
        cur = con.execute(
            "INSERT INTO event_facts (event_id, fact_key, fact_value, numeric_value,"
            " entity_id, first_article_id, first_entry_id, first_seen_at, evidence)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                fact.key,
                fact.value,
                fact.numeric,
                asserted.entity_id,
                article_id,
                entry_id,
                stamp,
                _span(asserted.evidence),
            ),
        )

        return cur.lastrowid

    if known["numeric_value"] == fact.numeric:
        # Only the row's standing changed. Its value is the one it always carried,
        # so the span and citation it already holds still prove exactly that.
        con.execute(
            "UPDATE event_facts SET superseded_at = NULL, superseded_by = NULL"
            " WHERE fact_id = ?",
            (known["fact_id"],),
        )

        return known["fact_id"]

    # The number is refreshed as well as the row revived: Gate 1 judged this assertion
    # novel on the strength of the new figure, and a ledger left on the old one would
    # report the wrong scale and judge the same figure novel again on every later run.
    # Span and citation move with it, because commitment 5 is that the quotation
    # beside a claim proves that claim: the sentence that proved 50,000 customers
    # proves nothing about 2.6 million, and leaving it there would show the reader a
    # figure no cited article ever printed.
    con.execute(
        "UPDATE event_facts SET superseded_at = NULL, superseded_by = NULL,"
        " numeric_value = ?, evidence = ?, first_article_id = ?, first_entry_id = ?"
        " WHERE fact_id = ?",
        (
            fact.numeric,
            _span(asserted.evidence),
            article_id,
            entry_id,
            known["fact_id"],
        ),
    )

    return known["fact_id"]


def _supersede(
    con: sqlite3.Connection,
    ids: list[int],
    fact: novelty.Fact,
    fact_id: int,
    stamp: str,
) -> None:
    con.execute(
        "UPDATE event_facts SET superseded_at = ?, superseded_by = ?"
        f" WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        " AND fact_key = ? AND fact_id <> ? AND superseded_at IS NULL",
        [stamp, fact_id, *ids, fact.key, fact_id],
    )


def _under_an_old_name(
    con: sqlite3.Connection, event_id: int, asserted: AssertedFact
) -> int | None:
    """The row this entity already holds for this key under a name it has outgrown.

    A canonical name is mutable — an entity merge replaces it — while the identity
    behind it is not, so a claim resolved onto an entity already in force is the
    same claim however it is now spelled. Comparing the strings instead recorded
    "Progress" and "Progress Software" as two advisory issuers of one event, scored
    the article material for a rename, and spent an Opus derivation on it.

    Gate 1 is left a pure comparison over strings (commitment 4): identity is
    resolved here, where the stored `entity_id` is, and only ever to refuse.
    """
    if asserted.entity_id is None:
        return None

    identity = store.canonical_entity_id(con, asserted.entity_id)
    fact = asserted.fact
    held = next(
        (
            row
            for row in facts_in_force(con, event_id)
            if row["fact_key"] == fact.key
            and row["entity_id"] == identity
            and row["fact_value"] != fact.value
        ),
        None,
    )

    if held is None:
        return None

    # OR IGNORE because UNIQUE(event_id, fact_key, fact_value) may already hold the
    # new spelling on a row of its own: the identity is the same either way, and the
    # row that was there first is the one whose citation proves it.
    con.execute(
        "UPDATE OR IGNORE event_facts SET fact_value = ? WHERE fact_id = ?",
        (fact.value, held["fact_id"]),
    )

    return held["fact_id"]


def record_facts(
    con: sqlite3.Connection,
    *,
    event_id: int,
    facts: Sequence[novelty.Fact | AssertedFact],
    article_id: str | None,
    entry_id: int | None,
    now: datetime,
) -> list[FactVerdict]:
    """Put each asserted fact through Gate 1 and write the ones that add knowledge.

    A fact may be given bare or as an `AssertedFact` carrying the verified span that
    supports it; the span is recorded with the row and never shown to Gate 1.

    Facts accepted earlier in the same call count as in force for the ones after
    them, so a batch asserting the same victim twice records it once.
    """
    ids = _targets(con, event_id)
    target = ids[0]
    stamp = _stamp(now)
    in_force = existing_facts(con, target)
    verdicts = []

    for asserted in (_asserted(entry) for entry in facts):
        fact = asserted.fact
        renamed = _under_an_old_name(con, target, asserted)

        if renamed is not None:
            in_force = [*in_force, fact]
            verdicts.append(FactVerdict(fact, False, "same_entity", renamed))
            continue

        novel, reason = novelty.is_novel(fact, in_force)

        if not novel:
            verdicts.append(FactVerdict(fact, False, reason, None))
            continue

        fact_id = _ledger_row(con, target, asserted, article_id, entry_id, stamp)

        if fact.key in SINGLE_VALUED_KEYS:
            _supersede(con, ids, fact, fact_id, stamp)

        in_force = [*in_force, fact]
        verdicts.append(FactVerdict(fact, True, reason, fact_id))

    con.commit()

    return verdicts


def any_novel(verdicts: list[FactVerdict]) -> bool:
    """Report whether anything asserted was new, which is what materiality turns on."""
    return any(verdict.novel for verdict in verdicts)


def event_row(con: sqlite3.Connection, event_id: int) -> dict | None:
    """The surviving event's row, or None when no event carries that id.

    The supertype columns live on `entities`; read them with entities.entity_row.
    """
    row = con.execute(
        "SELECT * FROM events WHERE event_id = ?", (_target(con, event_id),)
    ).fetchone()

    return None if row is None else dict(row)


def timeline(
    con: sqlite3.Connection,
    event_id: int,
    *,
    limit: int | None = None,
    materiality: str | None = None,
) -> list[dict]:
    """The event's entries, newest first, each carrying its article's citation."""
    ids = _targets(con, event_id)
    clauses = [f"t.event_id IN ({_placeholders(ids)})"]  # nosec B608
    values = [*ids]

    if materiality is not None:
        clauses.append("t.materiality = ?")
        values.append(materiality)

    statement = (
        "SELECT t.*, a.title, a.url, a.source, a.published_at FROM event_timeline t"
        " LEFT JOIN articles a ON a.article_id = t.article_id"
        f" WHERE {' AND '.join(clauses)}"  # nosec B608
        " ORDER BY t.occurred_at DESC, t.entry_id DESC"
    )

    if limit is not None:
        statement += " LIMIT ?"
        values.append(limit)

    return [dict(row) for row in con.execute(statement, values)]


def facts_in_force(con: sqlite3.Connection, event_id: int) -> list[dict]:
    """The ledger rows in force, oldest first, with the span and article proving each.

    For a fact whose figure a later article revised, that is the article carrying
    the revision: a quotation only earns its place beside the value it proves.
    """
    ids = _targets(con, event_id)
    rows = con.execute(
        "SELECT f.*, a.title, a.url, a.source, a.published_at FROM event_facts f"
        " LEFT JOIN articles a ON a.article_id = f.first_article_id"
        f" WHERE f.event_id IN ({_placeholders(ids)})"  # nosec B608
        " AND f.superseded_at IS NULL"
        " ORDER BY f.first_seen_at, f.fact_id",
        ids,
    )

    return [_with_canonical_entity(con, dict(row)) for row in rows]


def _with_canonical_entity(con: sqlite3.Connection, row: dict) -> dict:
    """Read a fact's entity through any merge it has been through since.

    The stored id is left as written — it is the audit trail of what was linked when
    — but every reader is handed the survivor, so a merge never hands the grounder
    an id the graph has stopped answering to.
    """
    if row["entity_id"] is None:
        return row

    return {**row, "entity_id": store.canonical_entity_id(con, row["entity_id"])}


def facts_by_key(con: sqlite3.Connection, event_id: int) -> dict[str, str]:
    """The facts in force as urgency.derive_urgency wants them: fact_key -> fact_value.

    Which of several rows answers for a key is Gate 1's own decision, asked one pair
    at a time: a value replaces the one held only when `novelty.is_novel` reads it as
    moving past it. For a set-valued key — three victim organisations, two advisory
    issuers — that is the most recently first seen, because a flat mapping can carry
    one value per key and the newest assertion is the one a reader would state.

    A single-valued key normally has exactly one row in force, because `_supersede`
    retires the others as they are accepted. A merge is the exception: two events
    that each recorded an exploitation status bring both ledgers into force at once,
    and `_absorb` deliberately moves no rows, so a wrong merge stays undoable by
    hand. Deciding by row order there once derated an exploited-in-wild flaw to
    `this_week` permanently — Gate 1 then judges every restatement a duplicate, so
    nothing ever corrects it. Asking Gate 1 keeps the reading it would have kept.

    `kev_listed` is not a ledger key — extract.FACT_KEYS does not carry it and Gate 1
    answers "unknown_key" to it, so record_facts can never write one. It is therefore
    absent here until Phase 5 enrichment asserts it, and derive_urgency reads an
    absent key as "not listed" rather than escalating on a guess.
    """
    chosen: dict[str, novelty.Fact] = {}

    for row in facts_in_force(con, event_id):
        fact = novelty.Fact(row["fact_key"], row["fact_value"], row["numeric_value"])
        held = chosen.get(fact.key)

        if held is None or novelty.is_novel(fact, [held])[0]:
            chosen[fact.key] = fact

    return {key: fact.value for key, fact in chosen.items()}


def fact_entity_ids(con: sqlite3.Connection, event_id: int) -> set[int]:
    """Canonical entity ids the facts in force point at — the grounding allowlist."""
    return {
        row["entity_id"]
        for row in facts_in_force(con, event_id)
        if row["entity_id"] is not None
    }


def active_events(
    con: sqlite3.Connection,
    *,
    since: str | datetime,
    kinds: Sequence[str] | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Events still in play that moved at or after the cutoff, most recent first."""
    closed = ", ".join("?" * len(CLOSED_STATES))
    statement = (
        "SELECT e.* FROM events e JOIN entities n ON n.entity_id = e.event_id"
        f" WHERE n.merged_into IS NULL AND e.state NOT IN ({closed})"  # nosec B608
        " AND e.last_activity_at >= ?"
    )
    values = [*CLOSED_STATES, _stamp(since)]

    if kinds is not None:
        placeholders = ", ".join("?" * len(kinds))
        statement += f" AND e.kind IN ({placeholders})"  # nosec B608
        values.extend(kinds)

    statement += " ORDER BY e.last_activity_at DESC, e.event_id DESC"

    if limit is not None:
        statement += " LIMIT ?"
        values.append(limit)

    return [dict(row) for row in con.execute(statement, values)]


def events_for_articles(
    con: sqlite3.Connection, article_ids: Iterable[str]
) -> dict[str, int]:
    """Map each article that sits on a timeline to its event, latest entry winning."""
    mapping: dict[str, int] = {}

    for chunk in _chunks(list(article_ids)):
        placeholders = ", ".join("?" * len(chunk))
        rows = con.execute(
            "SELECT article_id, event_id FROM event_timeline"
            f" WHERE article_id IN ({placeholders})"  # nosec B608
            " ORDER BY entry_id",
            chunk,
        ).fetchall()

        for row in rows:
            mapping[row["article_id"]] = store.canonical_entity_id(con, row["event_id"])

    return mapping


# --- The lifecycle ---------------------------------------------------------
#
# Everything below moves an event's `state`. It is kept in one block, and the
# transition table is one pure function, because the table is the part that will
# be argued about in six months: reading it must need no database and no mocking.

ACTIVE_STATES = ("emerging", "developing", "confirmed", "mitigated", "disputed")

# The states a development never leaves. Deliberately not `CLOSED_STATES`, which is
# a narrower question — which events a reader or a candidate pool must not see — and
# is answered differently: a resolved event is still shown, but nothing an article
# says can move it. Only kb.py reopens one of these.
TERMINAL_STATES = ("resolved", "retracted", "archived", "merged")

DORMANT_STATE = "dormant"

# The ladder a story climbs. `disputed` is off it: a dispute is a standing doubt
# about the story rather than a stage of it, so it is left by being settled, not by
# being outgrown.
PROGRESS_ORDER = ("emerging", "developing", "confirmed", "mitigated")

CONFIRMING_TYPES = frozenset({"official_confirmation", "official_advisory"})

# One report is a report; two are a story. Promotion out of `emerging` is the one
# transition no single article asserts, so it is counted rather than judged.
DEVELOPING_AFTER_MATERIAL = 2

DORMANT_AFTER_DAYS = 21
ARCHIVE_AFTER_DAYS = 180


def _forward(current: str, target: str) -> str:
    """The later of the two rungs. Only an explicit reopening walks the ladder back."""
    if PROGRESS_ORDER.index(target) <= PROGRESS_ORDER.index(current):
        return current

    return target


def _reopens(development_type: str, facts: dict[str, str]) -> bool:
    """Report whether this development puts a settled event back in play.

    Both readings are of facts Gate 1 has already accepted, so they are forward
    moves by construction: `novelty.is_novel` refuses a backward exploitation
    status and a restated patch status outright.
    """
    if development_type == "exploitation_status_change":
        return facts.get("exploitation_status") in novelty.EXPLOITATION_SCALE

    return (
        development_type == "patch_or_mitigation"
        and facts.get("patch_status") == "patch_incomplete"
    )


def next_state(
    current: str,
    *,
    development_type: str,
    facts: dict[str, str],
    material_count: int,
    contradicted: bool = False,
) -> str:
    """The state this development moves the event to — pure, no database.

    `facts` are the facts this development asserted *and Gate 1 accepted*, as
    fact_key -> fact_value, the flat shape `urgency.derive_urgency` reads.
    `material_count` counts the event's material developments, this one included.

    `contradicted` says whether one of those assertions contradicts a fact already
    in force; it is Gate 1's own verdict, computed by `apply_state` from
    `novelty.is_novel`, because a flat dict of the facts in hand cannot show a
    disagreement with the ledger. It defaults to False, so a caller that has not
    consulted the ledger never invents a dispute.
    """
    if current not in ACTIVE_STATES:
        return current

    if development_type == "correction":
        return "retracted"

    if contradicted:
        return "disputed"

    if current == "disputed":
        return "confirmed" if development_type in CONFIRMING_TYPES else current

    if _reopens(development_type, facts):
        return "developing"

    if (
        development_type == "patch_or_mitigation"
        and facts.get("patch_status") == "patch_available"
    ):
        return _forward(current, "mitigated")

    if development_type in CONFIRMING_TYPES:
        return _forward(current, "confirmed")

    if (
        development_type not in extract.DEVELOPMENT_TYPES
        or development_type in extract.NEVER_MATERIAL
    ):
        return current

    if material_count >= DEVELOPING_AFTER_MATERIAL:
        return _forward(current, "developing")

    return current


def _moment(value: str | datetime) -> datetime:
    """The instant a stored stamp or a caller's clock names, as an aware UTC time."""
    return datetime.fromisoformat(_stamp(value))


def _contradicts(con: sqlite3.Connection, event_id: int, facts: dict[str, str]) -> bool:
    """Report whether these assertions disagree with a fact already in force.

    Gate 1 answers this: `novelty.is_novel` returns the reason "contradiction" for
    exactly the case a second, different attribution makes. The comparison is run
    against the ledger with this development's own assertions taken out, so it
    gives the same answer whether it is asked before or after `record_facts` has
    written them — Gate 1 keeps both attributions in force, and a check that saw
    its own row would read the disagreement back as a duplicate.
    """
    asserted = [novelty.Fact(key, value) for key, value in facts.items()]
    mine = {(fact.key, fact.value) for fact in asserted}
    in_force = [
        fact
        for fact in existing_facts(con, event_id)
        if (fact.key, fact.value) not in mine
    ]

    return any(
        novelty.is_novel(fact, in_force)[1] == "contradiction" for fact in asserted
    )


def _slept_in(con: sqlite3.Connection, event_id: int) -> str:
    """The state a dormant event was in when it went quiet.

    Read from the newest timeline stamp rather than from a column, because the
    schema has nowhere to put it and `apply_state` stamps every entry it sees:
    the last `state_after` in ACTIVE_STATES is by construction the state the event
    was in when the last article that moved it arrived. An event the machine never
    stamped is restored to the schema default, which is the only thing that is
    actually known about it.

    Only an active state is a candidate. `apply_state` stamps an entry even when the
    machine did not run, so a roundup arriving while the event was asleep is stamped
    ('dormant', 'dormant') — and reading that back as the state to wake into left the
    event in `dormant` with `dormant_since` cleared: `wake` restored dormancy every
    time, `next_state` refused to move it, and `sweep_dormant` could neither retire
    nor archive it. A vulnerability confirmed as exploited in the wild was frozen
    where no reader would ever hear of it again. A terminal state is refused for the
    same reason from the other side: it is a state the event has already left.
    """
    ids = _targets(con, event_id)
    row = con.execute(
        "SELECT state_after FROM event_timeline"
        f" WHERE event_id IN ({_placeholders(ids)})"  # nosec B608
        f" AND state_after IN ({_placeholders(ACTIVE_STATES)})"  # nosec B608
        " ORDER BY occurred_at DESC, entry_id DESC LIMIT 1",
        [*ids, *ACTIVE_STATES],
    ).fetchone()

    return PROGRESS_ORDER[0] if row is None else row[0]


def wake(con: sqlite3.Connection, *, event_id: int, now: datetime) -> int | None:
    """Return an event from dormant to its prior state, returning the days it slept.

    None when the event is unknown or was never asleep. The gap is the reader's
    news — the brief says "resurfaced after N days" — so it is returned rather
    than left to be recomputed from a column the wake is about to clear.
    """
    row = event_row(con, event_id)

    if row is None or row["state"] != DORMANT_STATE:
        return None

    target = row["event_id"]
    since = _moment(row["dormant_since"] or row["last_activity_at"])
    con.execute(
        "UPDATE events SET state = ?, dormant_since = NULL WHERE event_id = ?",
        (_slept_in(con, target), target),
    )
    con.commit()

    return (_moment(now) - since).days


def _stamp_entry(
    con: sqlite3.Connection, entry_id: int | None, before: str, after: str
) -> None:
    """Record the transition on the entry that caused it, movement or not.

    An entry with no stamp is indistinguishable from one written before the
    machine existed, so both states are always written: the lifecycle has to be
    reconstructible from the timeline alone. A development recorded without an
    entry stamps nothing — `entry_id = NULL` matches no row.
    """
    con.execute(
        "UPDATE event_timeline SET state_before = ?, state_after = ?"
        " WHERE entry_id = ?",
        (before, after, entry_id),
    )


def _set_state(
    con: sqlite3.Connection, event_id: int, state: str, now: datetime
) -> None:
    con.execute(
        "UPDATE events SET state = ?, closed_at = ? WHERE event_id = ?",
        (state, _stamp(now) if state in TERMINAL_STATES else None, event_id),
    )


def apply_state(
    con: sqlite3.Connection,
    *,
    event_id: int,
    entry_id: int | None,
    development_type: str,
    facts: dict[str, str],
    now: datetime,
) -> tuple[str, str]:
    """Move the event and stamp state_before/state_after on the timeline entry.

    Returns the states either side of this development. A dormant event is woken
    first when the development is material, so the machine runs from the state it
    slept in; the entry still records that it had been asleep.
    """
    row = event_row(con, event_id)

    if row is None:
        raise LookupError(f"unknown event {event_id}")

    target = row["event_id"]
    before = row["state"]
    current = before

    if (
        before == DORMANT_STATE
        and extract.materiality_of(development_type, bool(facts)) == "material"
    ):
        wake(con, event_id=target, now=now)
        current = event_row(con, target)["state"]

    after = next_state(
        current,
        development_type=development_type,
        facts=facts,
        material_count=row["material_count"],
        contradicted=_contradicts(con, target, facts),
    )

    if after != current:
        _set_state(con, target, after, now)

    _stamp_entry(con, entry_id, before, after)
    con.commit()

    return before, after


def sweep_dormant(con: sqlite3.Connection, now: datetime) -> tuple[int, int]:
    """Retire quiet events and archive long-dormant ones. Returns (dormant, archived).

    An event retired by this sweep cannot be archived by the same one: its
    `dormant_since` is this moment. Neither move touches the timeline — no article
    caused it — so `dormant_since` is the only record that it happened.
    """
    stamp = _stamp(now)
    quiet_since = _stamp(_moment(now) - timedelta(days=DORMANT_AFTER_DAYS))
    asleep_since = _stamp(_moment(now) - timedelta(days=ARCHIVE_AFTER_DAYS))
    retired = con.execute(
        "UPDATE events SET state = 'dormant', dormant_since = ?"
        f" WHERE state IN ({_placeholders(ACTIVE_STATES)})"  # nosec B608
        " AND COALESCE(last_material_at, first_activity_at) <= ?"
        " AND event_id IN (SELECT entity_id FROM entities WHERE merged_into IS NULL)",
        [stamp, *ACTIVE_STATES, quiet_since],
    ).rowcount
    archived = con.execute(
        "UPDATE events SET state = 'archived', closed_at = ?"
        " WHERE state = ? AND dormant_since <= ?",
        (stamp, DORMANT_STATE, asleep_since),
    ).rowcount
    con.commit()

    return retired, archived


# --- Reconciliation --------------------------------------------------------
#
# Two events that already exist are never merged inline during resolution: at that
# moment the second story is one article old and the evidence is thinnest. It is
# done here instead, on the two dossiers, and only on strong evidence.

RECONCILE_CONFIDENCE = 0.90

# One shared CVE is identity. Short of that, two named entities in common — a vendor
# and its product, an actor and a victim — is the floor worth an API call; one is the
# coincidence every roundup produces.
SHARED_ENTITY_FLOOR = 2

RECONCILE_SYSTEM = """You decide whether two events a threat-intelligence knowledge base
tracks separately are one event it has recorded twice.

You are given two events, each as a bounded extract of its dossier: its identity, kind,
state and severity, the facts currently in force, and its last five developments. Those
extracts are everything the knowledge base holds about them; assume nothing they do not
say.

Answer same_story true only when the two are unmistakably the same underlying event —
the same vulnerability, the same intrusion, the same enforcement action. A shared
vendor, a shared product, a shared threat actor, or two advisories in the same week is
not enough on its own: vendors ship many advisories and actors run many campaigns.

Merging two events that are not one silently and permanently hides news from the
reader; leaving a duplicate in place costs the reader a repeated headline. Prefer false.

Fields:
- same_story: true only if these are one event.
- confidence: 0.0 to 1.0, how confident you are in that answer.
- reasoning: one sentence.
- evidence: the shortest verbatim substring, copied character for character out of the
  two extracts you were given, that supports your answer. A span that does not literally
  occur in what you were given is discarded and your answer with it."""


class MergeProposal(BaseModel):
    """The model's read on whether two tracked events are one story."""

    same_story: bool
    confidence: float
    reasoning: str
    evidence: str


def _time_gate(kind: str) -> int:
    """The co-occurrence window for this kind of event, in days.

    Taken from `resolve` so the two cannot drift, and imported inside the function
    because `resolve` imports this module: at module level the cycle would resolve
    differently depending on which of the two a process happened to import first.
    """
    import resolve  # noqa: PLC0415

    return resolve.TIME_GATE_DAYS.get(kind, resolve.DEFAULT_TIME_GATE_DAYS)


def _reconcile_pool(con: sqlite3.Connection, now: datetime) -> dict[int, dict]:
    """The events worth reconciling: live, unmerged, and mentioned recently.

    An event nobody has added to in three weeks is on its way to dormant and is not
    worth an API call; once `sweep_dormant` has run there are none left to skip.
    """
    since = _stamp(_moment(now) - timedelta(days=DORMANT_AFTER_DAYS))
    rows = con.execute(
        "SELECT e.* FROM events e JOIN entities n ON n.entity_id = e.event_id"
        f" WHERE n.merged_into IS NULL AND e.state IN ({_placeholders(ACTIVE_STATES)})"  # nosec B608
        " AND e.last_activity_at >= ?",
        [*ACTIVE_STATES, since],
    ).fetchall()

    return {row["event_id"]: dict(row) for row in rows}


def _linked_entities(
    con: sqlite3.Connection, event_ids: list[int]
) -> dict[int, dict[str, set[int]]]:
    """Each event's named entities, and its vulnerabilities on their own.

    Generic vendors are dropped: "Cloud" in common is not evidence of anything.
    Ids are canonicalised, so two events that named the same CVE before one of the
    two entity rows was merged away still read as sharing it.
    """
    linked = {
        event_id: {"named": set(), "vulnerability": set()} for event_id in event_ids
    }
    # A merge leaves the absorbed event's edges on its own src_id, and every other
    # reader in this module follows `_targets` to find them. Reading the survivor's
    # ids alone lost the story it had just taken over, so the third report of the
    # same vulnerability was never shortlisted again and the reader kept getting the
    # headline twice.
    survivor_of = {
        target: event_id for event_id in event_ids for target in _targets(con, event_id)
    }

    for chunk in _chunks(sorted(survivor_of)):
        rows = con.execute(
            "SELECT r.src_id, r.dst_id FROM relationships r"
            " JOIN entities n ON n.entity_id = r.dst_id"
            f" WHERE r.src_id IN ({_placeholders(chunk)})"  # nosec B608
            " AND r.retracted_at IS NULL AND n.entity_type <> 'event'",
            chunk,
        ).fetchall()

        for row in rows:
            canonical = store.canonical_entity_id(con, row["dst_id"])
            meta = con.execute(
                "SELECT entity_type, is_generic FROM entities WHERE entity_id = ?",
                (canonical,),
            ).fetchone()
            mine = linked[survivor_of[row["src_id"]]]

            if meta["entity_type"] == "vulnerability":
                mine["vulnerability"].add(canonical)

            if not meta["is_generic"]:
                mine["named"].add(canonical)

    return linked


def _shares_enough(mine: dict[str, set[int]], theirs: dict[str, set[int]]) -> bool:
    if mine["vulnerability"] & theirs["vulnerability"]:
        return True

    return len(mine["named"] & theirs["named"]) >= SHARED_ENTITY_FLOOR


def _within_window(mine: dict, theirs: dict) -> bool:
    """Whether the two stories began close enough together to be one story.

    The narrower of the two kinds' windows decides, because every threshold here
    resolves toward leaving the two apart.
    """
    gate = min(_time_gate(mine["kind"]), _time_gate(theirs["kind"]))
    gap = _moment(mine["first_activity_at"]) - _moment(theirs["first_activity_at"])

    return abs(gap).days <= gate


def _survivor_first(mine: dict, theirs: dict) -> tuple[int, int]:
    """The pair ordered survivor first: older first activity, then lower id.

    Stated and tested because an arbitrary choice here would make a merge
    non-deterministic, and a merge nobody can predict is a merge nobody can review.
    """
    ranked = sorted(
        (mine, theirs), key=lambda row: (row["first_activity_at"], row["event_id"])
    )

    return ranked[0]["event_id"], ranked[1]["event_id"]


def merge_candidates(con: sqlite3.Connection, now: datetime) -> list[tuple[int, int]]:
    """Pairs of live events that might be one story, each ordered (survivor, absorbed).

    A pair qualifies only when both events are still in play, they share at least one
    vulnerability or at least two named entities, and they began within the narrower
    of their kinds' windows. Nothing here merges anything: this is the shortlist an
    API call is spent on.
    """
    pool = _reconcile_pool(con, now)
    ids = sorted(pool)
    linked = _linked_entities(con, ids)
    pairs = [
        _survivor_first(pool[mine], pool[theirs])
        for mine, theirs in combinations(ids, 2)
        if _shares_enough(linked[mine], linked[theirs])
        and _within_window(pool[mine], pool[theirs])
    ]

    return sorted(pairs)


def _quoted_from(evidence: str, source: str) -> bool:
    """Whether the span the model quoted literally occurs in what it was shown."""
    needle = " ".join((evidence or "").split()).casefold()

    if not needle:
        return False

    return needle in " ".join(source.split()).casefold()


def _reconcile_block(con: sqlite3.Connection, event_id: int) -> str:
    """One event as the bounded dossier extract a prompt may see. Never article text."""
    assembled = dossier.load(con, event_id)
    attributes = assembled.attributes

    return "\n".join(
        [
            f"#{event_id} {attributes['title']}"
            f" — kind {attributes.get('kind')}, state {attributes.get('state')},"
            f" severity {attributes.get('severity')},"
            f" first activity {attributes.get('first_activity_at')}",
            dossier.prompt_block(assembled),
        ]
    )


def _reconcile_prompt(con: sqlite3.Connection, winner: int, loser: int) -> str:
    return "\n".join(
        [
            "Event A",
            _reconcile_block(con, winner),
            "",
            "Event B",
            _reconcile_block(con, loser),
            "",
            "Are A and B one event, or two?",
        ]
    )


def _absorbed_already(con: sqlite3.Connection, event_id: int) -> bool:
    """Whether a merge earlier in this run has already taken this event away.

    Asked again for every pair: the shortlist was drawn before any of the merges
    on it happened, and nothing else in the run can move an event out of play.
    """
    return store.canonical_entity_id(con, event_id) != event_id


def _prior_row(con: sqlite3.Connection, loser: int) -> sqlite3.Row:
    """The absorbed event's name, status and state, read before anything moves.

    Captured up front because the decision row is what a split reads to restore
    them: logged after the merge, it would record the merge's own values and make
    the reversible act lossy after all.
    """
    return con.execute(
        "SELECT n.canonical_name, n.status, e.state FROM entities n"
        " JOIN events e ON e.event_id = n.entity_id WHERE n.entity_id = ?",
        (loser,),
    ).fetchone()


def _log_merge(
    con: sqlite3.Connection,
    *,
    run_id: int | None,
    now: datetime,
    winner: int,
    loser: int,
    prior: sqlite3.Row,
    decision: str,
    method: str,
    answer: MergeProposal | None,
    verified: bool,
    model: str,
) -> None:
    """Record the proposal, merged or not. A refused merge is what kb.py audit is for."""
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope="event_merge",
        decision=decision,
        method=method,
        entity_type="event",
        mention_text=prior["canonical_name"],
        candidates=[
            {
                "entity_id": loser,
                "method": method,
                "prior_status": prior["status"],
                "prior_state": prior["state"],
            }
        ],
        chosen_id=winner,
        confidence=None if answer is None else answer.confidence,
        threshold=RECONCILE_CONFIDENCE,
        reasoning=None if answer is None else answer.reasoning,
        evidence=None if answer is None else answer.evidence,
        evidence_verified=int(verified),
        model=model,
    )


def _absorb(con: sqlite3.Connection, *, winner: int, loser: int, now: datetime) -> None:
    """Point the loser at the winner and mark its event merged. Move nothing else.

    Two columns and one row: the readers all follow `merged_into` already, and a
    merge that rewrote foreign keys could not be undone by hand at three in the
    morning when it turns out to be wrong.
    """
    stamp = _stamp(now)
    con.execute(
        "UPDATE entities SET merged_into = ?, merged_at = ?, status = 'merged'"
        " WHERE entity_id = ?",
        (winner, stamp, loser),
    )
    con.execute("UPDATE events SET state = 'merged' WHERE event_id = ?", (loser,))
    con.commit()


def _too_deep(con: sqlite3.Connection, loser: int) -> bool:
    """Whether absorbing this event would bury something past the readers' reach.

    `store.canonical_entity_id` follows `MAX_MERGE_DEPTH` links and no more, so an
    event already carrying a chain that long must not be pushed one link further:
    the entity at the tail would stop being readable, splittable or mergeable.
    """
    _, hops = store.deepest_absorbed(con, loser)

    return hops + 1 > store.MAX_MERGE_DEPTH


def _proposed(
    con: sqlite3.Connection,
    client,
    *,
    winner: int,
    loser: int,
    model: str,
    usage: llm.UsageTracker | None,
) -> tuple[MergeProposal | None, bool]:
    prompt = _reconcile_prompt(con, winner, loser)
    answer = llm.ask(
        client,
        system=RECONCILE_SYSTEM,
        prompt=prompt,
        schema=MergeProposal,
        model=model,
        usage=usage,
    )

    if answer is None:
        return None, False

    return answer, _quoted_from(answer.evidence, prompt)


def _verdict(answer: MergeProposal | None, verified: bool) -> tuple[bool, str, str]:
    """Whether to merge, and the decision and method to log it under."""
    if answer is None:
        return False, "abstain", "fallback_split"

    if answer.same_story and verified and answer.confidence >= RECONCILE_CONFIDENCE:
        return True, "merge", "reconciled"

    return False, "reject", "reconciled"


def reconcile_events(
    con: sqlite3.Connection,
    client,
    *,
    run_id: int | None,
    now: datetime,
    model: str = llm.OPUS,
    usage: llm.UsageTracker | None = None,
    limit: int = 10,
) -> int:
    """Confirm the strongest duplicate-event pairs and merge them. Returns merges made.

    One API call per pair, at most `limit` of them, each seeing two dossier extracts
    and no article text. A merge needs the model to say the two are one story, to
    quote what it was shown, and to be at least `RECONCILE_CONFIDENCE` sure; anything
    less leaves both events standing, which costs the reader a repeated headline
    rather than a story they never hear about.
    """
    merged = 0

    for winner, loser in merge_candidates(con, now)[:limit]:
        if _absorbed_already(con, winner) or _absorbed_already(con, loser):
            continue

        prior = _prior_row(con, loser)

        if _too_deep(con, loser):
            _log_merge(
                con,
                run_id=run_id,
                now=now,
                winner=winner,
                loser=loser,
                prior=prior,
                decision="reject",
                method="chain_too_deep",
                answer=None,
                verified=False,
                model=model,
            )

            continue

        answer, verified = _proposed(
            con, client, winner=winner, loser=loser, model=model, usage=usage
        )
        agreed, decision, method = _verdict(answer, verified)

        if agreed:
            _absorb(con, winner=winner, loser=loser, now=now)
            merged += 1

        _log_merge(
            con,
            run_id=run_id,
            now=now,
            winner=winner,
            loser=loser,
            prior=prior,
            decision=decision,
            method=method,
            answer=answer,
            verified=verified,
            model=model,
        )

    return merged
