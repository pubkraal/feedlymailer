#!/usr/bin/env python3
"""kb.py — inspection and manual correction of the digest knowledge base.

The read commands never migrate or otherwise mutate the database: their
connection is opened `mode=ro`, so a stale schema is reported rather than
fixed, a WAL pragma is never written into the file header, and a mistyped
path is an error instead of a new empty database.

The write commands are the correction path the plan promises instead of file
edits, so they need a writable handle — obtained through a second, clearly
separate opener that still refuses to create a database that is not there.
Every correction they make records a `decision_log` row with `actor='manual'`,
so a human's merge and the system's merge are read from one audit trail.
"""

import argparse
import json
import re
import sqlite3
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import dossier
import entities
import naming
import store

DB_PATH = Path(__file__).parent / "state.db"

_DURATION = re.compile(r"(\d+)([mhdw])")

_DURATION_UNITS = {
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}

_ARTICLE_KEYS = (
    "id",
    "title",
    "url",
    "source",
    "category",
    "published_at",
    "first_seen_at",
    "relevant",
    "sent_at",
)

_SELECT_ARTICLES = (
    "SELECT article_id AS id, title, url, source, category, published_at,"
    " first_seen_at, relevant, sent_at FROM articles"
    " WHERE first_seen_at >= ? ORDER BY first_seen_at DESC, article_id"
)


def parse_since(value: str, now: datetime) -> datetime:
    """Resolve a --since value: a duration such as 7d, or an ISO 8601 date or datetime."""
    duration = _DURATION.fullmatch(value)

    if duration is not None:
        amount, unit = duration.groups()

        try:
            return now - timedelta(**{_DURATION_UNITS[unit]: int(amount)})
        except OverflowError:
            raise ValueError(
                f"--since value {value!r} reaches further back than a date can go"
            ) from None

    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"unrecognised --since value {value!r}: expected a duration like 7d,"
            " 24h, 30m or 2w, or an ISO 8601 date"
        ) from None

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)

    return moment


def articles_since(con, since: datetime) -> list[dict]:
    """Return the articles first seen at or after the given moment, newest first.

    `first_seen_at` is stored as a UTC ISO string and compared as text, so the
    cutoff is normalised to UTC first: an offset-carrying `since` would
    otherwise select by wall clock rather than by instant.
    """
    rows = con.execute(
        _SELECT_ARTICLES, (since.astimezone(timezone.utc).isoformat(),)
    ).fetchall()

    return [dict(zip(_ARTICLE_KEYS, row)) for row in rows]


def _marker(row: dict) -> str:
    if row["relevant"] is None:
        return "unscored"

    if not row["relevant"]:
        return "not-relevant"

    if row["sent_at"]:
        return "sent"

    return "relevant"


def _text_line(row: dict) -> str:
    return (
        f"{row['first_seen_at'][:10]}  {_marker(row):<12}"
        f"  {(row['category'] or '-'):<14}  {(row['source'] or '-'):<22}  {row['title']}"
    )


def render_articles(rows: list[dict], fmt: str) -> str:
    """Render article rows as scannable text or as JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2)

    return "\n".join([*(_text_line(row) for row in rows), f"{len(rows)} articles"])


class _Refused(Exception):
    """A command declined to act; the message is the whole error the user sees."""


# One tuple behind one `except` line. Every command has to reach the user as a
# message and exit 2 rather than as a traceback, and a merge loop — the one core
# failure that is neither a lookup nor a value — must not be the hole in that.
_FAILURES = (_Refused, ValueError, LookupError, store.MergeCycleError)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _connect_readonly(path) -> sqlite3.Connection:
    """Open the database strictly for reading, shaped like `store.connect`'s handle.

    The row factory has to match, because the core's readers index rows by column
    name; the pragmas `store.connect` sets deliberately do not, since each one is
    a write into a file this path promises never to touch.
    """
    con = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    return con


def _connect_writable(path) -> sqlite3.Connection:
    """Open for correction, refusing to invent a database at a mistyped path.

    `store.connect` would happily create one, and a correction written into an
    empty database nobody reads is worse than a refusal.
    """
    if not Path(path).exists():
        raise _Refused(f"cannot open {path}: no such database")

    return store.connect(path)


def _opened(path, *, writable: bool) -> sqlite3.Connection:
    """Open the database for one command, refusing anything that is not one.

    `sqlite3.DatabaseError`, not its `OperationalError` subclass: a path that is
    a file but not a database — and `config.yaml` is one keystroke away from
    `state.db` on the same command line — reports that only when a page is read,
    which is the write path's WAL pragma and the read path's schema pragma. Both
    have to reach the user as a message and exit 2, never as a traceback.
    """
    con = None

    try:
        con = _connect_writable(path) if writable else _connect_readonly(path)
        version = con.execute("PRAGMA user_version").fetchone()[0]
    except sqlite3.DatabaseError as exc:
        if con is not None:
            con.close()

        raise _Refused(f"cannot open {path}: {exc}") from None

    if version < store.SCHEMA_VERSION:
        con.close()

        raise _Refused(
            f"{path} is at schema v{version}, but v{store.SCHEMA_VERSION} is"
            " required; run digest.py to migrate it"
        )

    return con


def _run(args, work, *, writable: bool = False) -> int:
    """Open the database, hand it to `work`, print what comes back, exit 0 or 2."""
    try:
        con = _opened(args.db, writable=writable)
    except _Refused as exc:
        print(exc, file=sys.stderr)

        return 2

    try:
        output = work(con)
    except _FAILURES as exc:
        print(exc, file=sys.stderr)

        return 2
    finally:
        con.close()

    print(output)

    return 0


def _articles_command(args) -> int:
    try:
        since = parse_since(args.since, _now())
    except ValueError as exc:
        print(exc, file=sys.stderr)

        return 2

    return _run(
        args, lambda con: render_articles(articles_since(con, since), args.format)
    )


def _name_of(con: sqlite3.Connection, entity_id: int) -> str:
    row = con.execute(
        "SELECT canonical_name FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()

    return "unknown" if row is None else row[0]


def _labelled(con: sqlite3.Connection, entity_id: int) -> str:
    return f"{_name_of(con, entity_id)} (#{entity_id})"


def merge_loop_members(con: sqlite3.Connection) -> list[int]:
    """Every entity sitting in a `merged_into` loop.

    Read once into a dict and walked in Python: the core refuses to follow a loop
    at all, so naming the entities caught in one is the only way a human can break
    it, and asking the core to resolve them would raise all over again.
    """
    parent = {
        row[0]: row[1]
        for row in con.execute(
            "SELECT entity_id, merged_into FROM entities WHERE merged_into IS NOT NULL"
        )
    }
    looped: set[int] = set()

    for start in parent:
        walked: list[int] = []
        current = start

        while current in parent and current not in walked:
            walked.append(current)
            current = parent[current]

        if current in walked:
            looped.update(walked[walked.index(current) :])

    return sorted(looped)


def _loop_note(con: sqlite3.Connection) -> str:
    members = merge_loop_members(con)

    if not members:
        return ""

    return "; entities in the loop: " + ", ".join(
        _labelled(con, entity_id) for entity_id in members
    )


def _resolved(con: sqlite3.Connection, ref: str) -> int:
    """The entity a `type:value` ref names, following merges to the survivor."""
    try:
        return dossier.resolve_ref(con, ref)
    except store.MergeCycleError as exc:
        raise _Refused(f"cannot resolve {ref!r}: {exc}{_loop_note(con)}") from None


def _show(con: sqlite3.Connection, args) -> str:
    return dossier.render(dossier.load(con, _resolved(con, args.ref)), args.format)


_STATUSES = ("provisional", "confirmed", "rejected", "merged")

_LIST_KEYS = (
    "entity_id",
    "canonical_name",
    "entity_type",
    "status",
    "mention_count",
    "source_count",
    "is_generic",
    "merged_into",
    "first_seen_at",
    "last_seen_at",
)


def listed(
    con: sqlite3.Connection,
    entity_type: str,
    *,
    status: str | None = None,
    limit: int | None = None,
) -> tuple[list[dict], int]:
    """Entities of one type, newest activity first, with the total before the limit.

    The core orders by mention count, which is the wrong end for a human catching
    up, so the order is redone here: a stable sort on id first, then on activity,
    leaves same-day entities in id order rather than an arbitrary one.
    """
    rows = sorted(
        entities.entities_of_type(con, entity_type, status=status),
        key=lambda row: row["entity_id"],
    )
    rows.sort(key=lambda row: row["last_seen_at"], reverse=True)
    shown = rows if limit is None else rows[:limit]

    return [{key: row[key] for key in _LIST_KEYS} for row in shown], len(rows)


def _entity_line(row: dict) -> str:
    marks = [row["status"]]

    if row["is_generic"]:
        marks.append("generic")

    if row["merged_into"]:
        marks.append(f"merged into #{row['merged_into']}")

    return (
        f"{row['last_seen_at'][:10]}  #{row['entity_id']:<5}"
        f"  {row['canonical_name']:<34}  mentions {row['mention_count']:<4}"
        f"  sources {row['source_count']:<4}  {', '.join(marks)}"
    )


def render_entities(rows: list[dict], total: int, entity_type: str, fmt: str) -> str:
    """Render an entity listing as scannable text or as JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2)

    counted = (
        f"{len(rows)} {entity_type} entities"
        if len(rows) == total
        else f"{len(rows)} of {total} {entity_type} entities"
    )

    return "\n".join([*(_entity_line(row) for row in rows), counted])


def _list(con: sqlite3.Connection, args) -> str:
    rows, total = listed(con, args.type, status=args.status, limit=args.limit)

    return render_entities(rows, total, args.type, args.format)


DEFAULT_AUDIT_DAYS = 7

# PLAN.md §11: a confidently-wrong merge is caught only by a human reading this
# command, so the default bound is the one that shows every match the system was
# not sure about rather than the handful it flagged.
DEFAULT_MAX_CONFIDENCE = 0.95

_SCOPES = ("entity", "event", "alias", "event_merge")


def _optional_name(con: sqlite3.Connection, entity_id) -> str | None:
    if entity_id is None:
        return None

    return _name_of(con, entity_id)


def _article_title(con: sqlite3.Connection, article_id) -> str | None:
    if not article_id:
        return None

    row = con.execute(
        "SELECT title FROM articles WHERE article_id = ?", (article_id,)
    ).fetchone()

    return None if row is None else row[0]


def _audited(con: sqlite3.Connection, row: dict) -> dict:
    """One decision with every id it cites resolved to a name.

    A row the reader cannot act on without opening the database is a row they
    will stop reading, and an entity id alone is exactly that.
    """
    seen = dict(row)
    seen["article_title"] = _article_title(con, row["article_id"])
    seen["chosen_name"] = _optional_name(con, row["chosen_id"])
    seen["created_name"] = _optional_name(con, row["created_id"])
    seen["candidates"] = [
        {**candidate, "name": _optional_name(con, _candidate_id(candidate))}
        for candidate in row["candidates"]
    ]

    return seen


def audit_rows(
    con: sqlite3.Connection,
    *,
    days: int,
    scope: str | None,
    max_confidence: float | None,
    limit: int,
) -> list[dict]:
    """Read the decision log back over a window, newest first, with names resolved."""
    rows = store.decisions(
        con,
        since=_now() - timedelta(days=days),
        scope=scope,
        max_confidence=max_confidence,
        limit=limit,
    )

    return [_audited(con, row) for row in rows]


def _confidence_text(confidence) -> str:
    return "unscored" if confidence is None else f"{confidence:.2f}"


def _named_text(entity_id, name) -> str | None:
    if entity_id is None:
        return None

    return f"{name} (#{entity_id})" if name else f"#{entity_id}"


def _article_text(row: dict) -> str | None:
    """The cited article, named as fully as the database still allows.

    A decision that cites no article comes back as None and drops out of the
    block entirely, which is why there is no guard for it here.
    """
    article_id = row["article_id"]
    title = row["article_title"]

    return f"{article_id} — {title}" if title else article_id


def _mention_text(row: dict) -> str | None:
    if not row["mention_text"]:
        return None

    return f'"{row["mention_text"]}" ({row["entity_type"] or "unknown type"})'


def _quoted(evidence) -> str | None:
    """A verified span, printed as the quotation it is — the dossier's convention."""
    if not evidence:
        return None

    return f'"{evidence}"'


def _candidate_id(candidate: dict):
    """An entity decision names its candidates entity_id; an event decision, event_id."""
    return candidate.get("entity_id", candidate.get("event_id"))


def _candidate_why(candidate: dict) -> str:
    """How this candidate got here: the method that found it, or the score it earned.

    Event candidates are scored, not matched by a named method. Rendering them as
    "via unknown" hid what the adjudicator was weighing on exactly the decisions a
    wrong merge would come from.
    """
    if candidate.get("method"):
        return f'via {candidate["method"]}'

    score = candidate.get("score")

    return "scored ?" if score is None else f"scored {score:.2f}"


def _candidates_text(row: dict) -> str | None:
    labels = [
        f'{_named_text(_candidate_id(candidate), candidate.get("name"))}'
        f" {_candidate_why(candidate)}"
        for candidate in row["candidates"]
    ]

    return ", ".join(labels) if labels else None


def _audit_block(row: dict) -> str:
    lines = [
        f"{row['created_at'][:19]}  #{row['decision_id']}"
        f"  {row['scope']}/{row['decision']}  by {row['actor']}"
        f"  method={row['method']}  confidence={_confidence_text(row['confidence'])}"
    ]
    fields = (
        ("article", _article_text(row)),
        ("mention", _mention_text(row)),
        ("matched", _named_text(row["chosen_id"], row["chosen_name"])),
        ("created", _named_text(row["created_id"], row["created_name"])),
        ("candidates", _candidates_text(row)),
        ("because", row["reasoning"]),
        ("evidence", _quoted(row["evidence"])),
    )
    lines.extend(f"  {label:<11}{value}" for label, value in fields if value)

    return "\n".join(lines)


# The bound the reader is looking through, said out loud. Every row this tool
# writes itself carries no confidence, so the module's promise of one audit trail
# is only kept if the default view admits which half of it the reader is seeing.
_BOUNDED_NOTE = (
    "unscored decisions — every correction made through this tool — are outside"
    " this bound; --max-confidence all shows them"
)


def _audit_summary(rows: list[dict]) -> str:
    if not rows:
        return "0 decisions"

    counted = Counter(row["decision"] for row in rows)
    breakdown = ", ".join(f"{count} {name}" for name, count in sorted(counted.items()))

    return f"{len(rows)} decisions: {breakdown}"


def render_audit(rows: list[dict], fmt: str, *, bounded: bool = False) -> str:
    """Render decision rows as judgeable blocks, or as JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2)

    summary = _audit_summary(rows)

    if bounded:
        summary = f"{summary} ({_BOUNDED_NOTE})"

    return "\n\n".join([*(_audit_block(row) for row in rows), summary])


def _audit(con: sqlite3.Connection, args) -> str:
    rows = audit_rows(
        con,
        days=args.days,
        scope=args.scope,
        max_confidence=args.max_confidence,
        limit=args.limit,
    )

    return render_audit(rows, args.format, bounded=args.max_confidence is not None)


def _confidence_bound(value: str) -> float | None:
    """Read a --max-confidence bound: a number, or 'all' for any confidence at all."""
    if value.strip().lower() == "all":
        return None

    try:
        return float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a number or 'all', got {value!r}"
        ) from None


def _own_row(con: sqlite3.Connection, entity_id: int) -> sqlite3.Row | None:
    """The entity's own row, never followed to a merge survivor.

    Correction works on the row the human named — the absorbed one included — so
    the core's canonicalising readers are the wrong tool here.
    """
    return con.execute(
        "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()


def _absorbed_by(con: sqlite3.Connection, entity_id: int, ref: str) -> list[int]:
    """The merged-away entities a ref literally names, having resolved to a survivor.

    Every resolver in the core follows `merged_into`, so a ref for an absorbed
    entity comes back as its survivor. Splitting one needs the id underneath that,
    and a merge into one owes the reader a note saying where it actually landed.
    """
    absorbed = store.merged_entity_ids(con, entity_id)[1:]

    # Nothing absorbed means nothing to name, and it also means an empty IN list,
    # which SQLite happens to tolerate and standard SQL does not.
    if not absorbed:
        return []

    entity_type, value = dossier.parse_ref(ref)

    if entity_type == "event":
        return [found for found in absorbed if str(found) == value]

    holes = ", ".join("?" * len(absorbed))
    key = naming.name_norm(value)
    rows = con.execute(
        f"SELECT entity_id FROM entities"  # nosec B608
        f" WHERE entity_id IN ({holes}) AND name_norm = ?"
        f" UNION SELECT entity_id FROM entity_aliases"
        f" WHERE entity_id IN ({holes}) AND alias_norm = ? AND status <> 'rejected'"
        " ORDER BY entity_id",
        [*absorbed, key, *absorbed, key],
    ).fetchall()

    return [row[0] for row in rows]


def _redirect_note(con: sqlite3.Connection, ref: str, entity_id: int) -> str | None:
    absorbed = _absorbed_by(con, entity_id, ref)

    if not absorbed:
        return None

    return (
        f"{ref} names {_labelled(con, absorbed[0])}, which was merged into"
        f" {_labelled(con, entity_id)}"
    )


def _merge_scope(entity_type: str) -> str:
    return "event_merge" if entity_type == "event" else "entity"


def _refuse_if_too_deep(con: sqlite3.Connection, loser: int, winner: int) -> None:
    """Refuse a merge that would put an already-absorbed entity out of reach.

    Correcting a canonical name twice — "actually the next one is right" — chains
    merges, and every reader follows `merged_into` only `store.MAX_MERGE_DEPTH`
    links. Past that the entity at the tail cannot be shown, split or merged at
    all, which would make a soft pointer a one-way loss after all. Splitting the
    tail out is the way back, so the refusal names it.
    """
    deepest, hops = store.deepest_absorbed(con, loser)

    if hops + 1 <= store.MAX_MERGE_DEPTH:
        return

    raise _Refused(
        f"cannot merge {_labelled(con, loser)} into {_labelled(con, winner)}:"
        f" it would leave {_labelled(con, deepest)} {hops + 1} merges from its"
        f" survivor and no reader follows more than {store.MAX_MERGE_DEPTH};"
        f" split {_labelled(con, deepest)} out first"
    )


def _merge(con: sqlite3.Connection, args) -> str:
    """Point one entity at another, changing nothing else about either of them.

    A wrong merge is silent data loss, so this writes a soft pointer and no more:
    no row is deleted, no timeline entry is moved, no foreign key is rewritten.
    The core's readers already follow `merged_into`, and `split` undoes the whole
    of it with one UPDATE.
    """
    now = _now()
    loser = _resolved(con, args.ref)
    winner = _resolved(con, args.into_ref)
    notes = [
        note
        for note in (
            _redirect_note(con, args.ref, loser),
            _redirect_note(con, args.into_ref, winner),
        )
        if note
    ]

    if loser == winner:
        raise _Refused(f"cannot merge {_labelled(con, loser)} into itself")

    loser_row = _own_row(con, loser)
    winner_row = _own_row(con, winner)

    if loser_row["entity_type"] != winner_row["entity_type"]:
        raise _Refused(
            f"cannot merge {_labelled(con, loser)}, a {loser_row['entity_type']},"
            f" into {_labelled(con, winner)}, a {winner_row['entity_type']}"
        )

    _refuse_if_too_deep(con, loser, winner)
    con.execute(
        "UPDATE entities SET merged_into = ?, merged_at = ?, status = 'merged'"
        " WHERE entity_id = ?",
        (winner, now.isoformat(), loser),
    )
    con.commit()
    decision_id = store.log_decision(
        con,
        run_id=None,
        now=now,
        scope=_merge_scope(loser_row["entity_type"]),
        decision="merge",
        method="manual_merge",
        entity_type=loser_row["entity_type"],
        mention_text=loser_row["canonical_name"],
        candidates=[
            {
                "entity_id": loser,
                "method": "manual_merge",
                "prior_status": loser_row["status"],
            }
        ],
        chosen_id=winner,
        reasoning=args.reason
        or f"manual merge of {loser_row['canonical_name']}"
        f" into {winner_row['canonical_name']}",
        actor="manual",
    )

    return "\n".join(
        [
            *notes,
            f"merged {_labelled(con, loser)} into {_labelled(con, winner)};"
            f" decision #{decision_id}",
        ]
    )


def _prior_status(con: sqlite3.Connection, entity_id: int) -> str:
    """The status the entity carried before it was merged away.

    Read back out of the audit trail, which is the only place the merge could
    have left it. A split that restored a confirmed entity as provisional would
    make the reversible act lossy after all; a merge this tool never made leaves
    nothing to read, and provisional is the safe floor to hand back.
    """
    for row in con.execute(
        "SELECT candidates FROM decision_log WHERE decision = 'merge'"
        " ORDER BY decision_id DESC"
    ):
        for candidate in json.loads(row[0]):
            if candidate.get("entity_id") == entity_id and candidate.get(
                "prior_status"
            ):
                return candidate["prior_status"]

    return "provisional"


def _split(con: sqlite3.Connection, args) -> str:
    """Undo one merge with a single UPDATE, restoring the state it replaced."""
    now = _now()
    survivor = _resolved(con, args.ref)
    absorbed = _absorbed_by(con, survivor, args.ref)

    if not absorbed:
        raise _Refused(
            f"{args.ref} names {_labelled(con, survivor)},"
            " which is not merged into anything"
        )

    if len(absorbed) > 1:
        named = ", ".join(_labelled(con, found) for found in absorbed)

        raise _Refused(
            f"{args.ref} could name any of {named}; name one of them instead"
        )

    entity_id = absorbed[0]
    row = _own_row(con, entity_id)
    con.execute(
        "UPDATE entities SET merged_into = NULL, merged_at = NULL, status = ?"
        " WHERE entity_id = ?",
        (_prior_status(con, entity_id), entity_id),
    )
    con.commit()
    decision_id = store.log_decision(
        con,
        run_id=None,
        now=now,
        scope=_merge_scope(row["entity_type"]),
        decision="reject",
        method="manual_split",
        entity_type=row["entity_type"],
        mention_text=row["canonical_name"],
        candidates=[{"entity_id": survivor, "method": "manual_split"}],
        chosen_id=entity_id,
        reasoning=f"manual split of {row['canonical_name']}"
        f" out of {_name_of(con, survivor)}",
        actor="manual",
    )

    return (
        f"split {_labelled(con, entity_id)} out of {_labelled(con, survivor)};"
        f" decision #{decision_id}"
    )


def _claimants(con: sqlite3.Connection, entity_type: str, key: str) -> list[int]:
    """Who of this type already answers to a name, for the refusal message.

    The core refuses the alias by id; a human needs the name of whatever it
    collided with, and reading that back is all this does.
    """
    rows = con.execute(
        "SELECT entity_id FROM entities WHERE entity_type = ? AND name_norm = ?"
        " UNION SELECT a.entity_id FROM entity_aliases a"
        " JOIN entities e ON e.entity_id = a.entity_id"
        " WHERE a.alias_norm = ? AND a.status = 'confirmed' AND e.entity_type = ?"
        " ORDER BY entity_id",
        (entity_type, key, key, entity_type),
    ).fetchall()

    return [row[0] for row in rows]


def _alias_add(con: sqlite3.Connection, args) -> str:
    now = _now()
    entity_id = _resolved(con, args.ref)
    row = _own_row(con, entity_id)
    status = "confirmed" if args.confirm else "provisional"

    try:
        alias_id = entities.add_alias(
            con,
            entity_id=entity_id,
            alias=args.alias,
            provenance="manual",
            now=now,
            status=status,
        )
    except entities.AmbiguousAliasError:
        claimed = _claimants(con, row["entity_type"], naming.name_norm(args.alias))

        raise _Refused(
            f"cannot add alias {args.alias!r} to {_labelled(con, entity_id)}:"
            f" it already names {', '.join(_labelled(con, other) for other in claimed)}"
        ) from None

    decision_id = store.log_decision(
        con,
        run_id=None,
        now=now,
        scope="alias",
        decision="new",
        method="manual_alias",
        entity_type=row["entity_type"],
        mention_text=args.alias,
        chosen_id=entity_id,
        reasoning=f"manual alias added as {status}",
        actor="manual",
    )

    return (
        f"added alias {args.alias!r} to {_labelled(con, entity_id)} as {status}"
        f" (alias #{alias_id}); decision #{decision_id}"
    )


_ALIAS_KEYS = (
    "alias_id",
    "entity_id",
    "alias",
    "alias_norm",
    "provenance",
    "status",
    "confidence",
    "created_at",
    "confirmed_at",
)


def aliases_of(con: sqlite3.Connection, entity_id: int) -> list[dict]:
    """Every alias on an entity and on everything merged into it, rejected included.

    `alias reject` is addressed by alias id, and a rejected alias is exactly what
    a human checking an earlier correction came to look at, so neither is hidden
    the way the dossier's reader-facing listing hides them.
    """
    ids = store.merged_entity_ids(con, entity_id)
    holes = ", ".join("?" * len(ids))
    rows = con.execute(
        f"SELECT {', '.join(_ALIAS_KEYS)} FROM entity_aliases"  # nosec B608
        f" WHERE entity_id IN ({holes}) ORDER BY alias, alias_id",
        ids,
    ).fetchall()

    return [dict(zip(_ALIAS_KEYS, row)) for row in rows]


def _alias_row_line(row: dict) -> str:
    return (
        f"#{row['alias_id']:<5}  {row['alias']:<28}"
        f"  {row['provenance']}, {row['status']}  on entity #{row['entity_id']}"
    )


def render_aliases(rows: list[dict], fmt: str) -> str:
    """Render an alias listing as scannable text or as JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2)

    return "\n".join([*(_alias_row_line(row) for row in rows), f"{len(rows)} aliases"])


def _alias_list(con: sqlite3.Connection, args) -> str:
    return render_aliases(aliases_of(con, _resolved(con, args.ref)), args.format)


def _alias_reject(con: sqlite3.Connection, args) -> str:
    now = _now()
    row = con.execute(
        "SELECT alias_id, alias, entity_id FROM entity_aliases WHERE alias_id = ?",
        (args.alias_id,),
    ).fetchone()

    if row is None:
        raise _Refused(f"unknown alias {args.alias_id}")

    con.execute(
        "UPDATE entity_aliases SET status = 'rejected' WHERE alias_id = ?",
        (args.alias_id,),
    )
    con.commit()
    entity_id = row["entity_id"]
    decision_id = store.log_decision(
        con,
        run_id=None,
        now=now,
        scope="alias",
        decision="reject",
        method="manual_alias_reject",
        entity_type=_own_row(con, entity_id)["entity_type"],
        mention_text=row["alias"],
        chosen_id=entity_id,
        reasoning=f"manual rejection of alias {row['alias']!r}",
        actor="manual",
    )

    return (
        f"rejected alias {row['alias']!r} (alias #{row['alias_id']})"
        f" on {_labelled(con, entity_id)}; decision #{decision_id}"
    )


def _with_db(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--db", type=Path, default=DB_PATH, help="database path")

    return parser


def _articles_parser(subcommands) -> None:
    articles = _with_db(
        subcommands.add_parser(
            "articles", help="list articles first seen since a given moment"
        )
    )
    articles.add_argument(
        "--since", required=True, help="duration (7d, 24h, 30m, 2w) or ISO 8601 date"
    )
    articles.add_argument("--format", choices=("text", "json"), default="text")
    articles.set_defaults(handler=_articles_command)


def _show_parser(subcommands) -> None:
    show = _with_db(subcommands.add_parser("show", help="render one entity's dossier"))
    show.add_argument("ref", help="entity reference, e.g. actor:APT29 or event:42")
    show.add_argument("--format", choices=("text", "md", "json"), default="text")
    show.set_defaults(handler=lambda args: _run(args, lambda con: _show(con, args)))


def _list_parser(subcommands) -> None:
    listing = _with_db(subcommands.add_parser("list", help="list entities of one type"))
    listing.add_argument("type", choices=sorted(entities.ENTITY_TYPES))
    listing.add_argument("--status", choices=_STATUSES, default=None)
    listing.add_argument("--limit", type=int, default=None)
    listing.add_argument("--format", choices=("text", "json"), default="text")
    listing.set_defaults(handler=lambda args: _run(args, lambda con: _list(con, args)))


def _audit_parser(subcommands) -> None:
    audit = _with_db(
        subcommands.add_parser("audit", help="read the decision log, newest first")
    )
    audit.add_argument("--days", type=int, default=DEFAULT_AUDIT_DAYS)
    audit.add_argument("--scope", choices=_SCOPES, default=None)
    audit.add_argument(
        "--max-confidence",
        type=_confidence_bound,
        default=DEFAULT_MAX_CONFIDENCE,
        help="only decisions at or below this confidence; 'all' for every decision",
    )
    audit.add_argument("--limit", type=int, default=store.DEFAULT_DECISION_LIMIT)
    audit.add_argument("--format", choices=("text", "json"), default="text")
    audit.set_defaults(handler=lambda args: _run(args, lambda con: _audit(con, args)))


def _merge_parser(subcommands) -> None:
    merge = _with_db(
        subcommands.add_parser("merge", help="merge one entity into another")
    )
    merge.add_argument("ref", help="the entity to merge away")
    merge.add_argument("into_ref", metavar="into-ref", help="the surviving entity")
    merge.add_argument("--reason", default=None, help="why, for the audit trail")
    merge.set_defaults(
        handler=lambda args: _run(args, lambda con: _merge(con, args), writable=True)
    )


def _split_parser(subcommands) -> None:
    split = _with_db(subcommands.add_parser("split", help="undo a merge"))
    split.add_argument("ref", help="the entity to free from its survivor")
    split.set_defaults(
        handler=lambda args: _run(args, lambda con: _split(con, args), writable=True)
    )


def _alias_parser(subcommands) -> None:
    alias = subcommands.add_parser("alias", help="inspect and correct aliases")
    actions = alias.add_subparsers(dest="alias_command", required=True)

    add = _with_db(actions.add_parser("add", help="attach an alias to an entity"))
    add.add_argument("ref")
    add.add_argument("alias")
    add.add_argument(
        "--confirm", action="store_true", help="store it as confirmed, not provisional"
    )
    add.set_defaults(
        handler=lambda args: _run(
            args, lambda con: _alias_add(con, args), writable=True
        )
    )

    listing = _with_db(actions.add_parser("list", help="list an entity's aliases"))
    listing.add_argument("ref")
    listing.add_argument("--format", choices=("text", "json"), default="text")
    listing.set_defaults(
        handler=lambda args: _run(args, lambda con: _alias_list(con, args))
    )

    reject = _with_db(actions.add_parser("reject", help="reject a stored alias"))
    reject.add_argument("alias_id", metavar="alias-id", type=int)
    reject.set_defaults(
        handler=lambda args: _run(
            args, lambda con: _alias_reject(con, args), writable=True
        )
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb.py", description="Inspect and correct the digest knowledge base."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    _articles_parser(subcommands)
    _show_parser(subcommands)
    _list_parser(subcommands)
    _audit_parser(subcommands)
    _merge_parser(subcommands)
    _split_parser(subcommands)
    _alias_parser(subcommands)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the kb CLI, returning the process exit code."""
    args = _build_parser().parse_args(argv)

    return args.handler(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
