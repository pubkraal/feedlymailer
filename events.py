"""Event dossiers: creation, the timeline, and the Gate 1 fact ledger.

Every statement touching `events`, `event_timeline` and `event_facts` lives here,
so the counters, the idempotency of a replayed article and the supersession rules
of the ledger cannot be bypassed or drift apart.

The lifecycle state machine — promotion, dormancy, resurfacing — is not here:
`state` keeps its schema default until the phase that owns it.
"""

import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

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
    """

    fact: novelty.Fact
    evidence: str | None = None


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
            " first_article_id, first_entry_id, first_seen_at, evidence)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                event_id,
                fact.key,
                fact.value,
                fact.numeric,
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

    return [dict(row) for row in rows]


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
