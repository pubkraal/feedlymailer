"""Assemble, narrate and render an entity's dossier.

Commitment 1 of the design stance: the dossier is the substrate and articles are
disposable citations. A dossier is built from structured rows every time it is
asked for and never stored as a blob, so a correction to one row corrects every
view of it. Only two things are cached on `entities`: the rolling narrative and
the hash of the fact set it was written from.
"""

import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass

import llm
import naming
import store

REF_TYPES = ("event", "actor", "vulnerability", "vendor", "product")

# `cve:CVE-2026-1234` is how a reader thinks of a vulnerability ref; the schema
# calls the type `vulnerability`.
REF_SPELLINGS = {"cve": "vulnerability"}

_SUBTYPE_SELECT = {
    "event": "SELECT * FROM events WHERE event_id = ?",
    "actor": "SELECT * FROM actors WHERE entity_id = ?",
    "vulnerability": "SELECT * FROM vulnerabilities WHERE entity_id = ?",
    "vendor": "SELECT * FROM vendors WHERE entity_id = ?",
    "product": "SELECT * FROM products WHERE entity_id = ?",
}

_SUBTYPE_KEYS = ("entity_id", "event_id")

# Every query below filters on the whole merged-into set rather than the survivor's
# id alone. A merge is a soft pointer: the absorbed entity's aliases, edges and
# mentions keep its old id, and reading only the survivor loses all of them.
_ALIAS_SELECT = (
    "SELECT alias, alias_norm, provenance, status, confidence, evidence,"
    " created_at, confirmed_at FROM entity_aliases"
    " WHERE entity_id IN ({placeholders}) AND status <> 'rejected'"
    " ORDER BY alias, alias_id"
)

# The `entity_type = 'event'` arms keep this function honest about what it returns.
# Every table it feeds keys on a column with a foreign key to events(event_id), so a
# non-event neighbour could not match rows there either; the filter is what stops a
# later reader having to know that.
_LINKED_EVENTS = (
    "SELECT r.src_id AS other_id FROM relationships r"
    " JOIN entities e ON e.entity_id = r.src_id"
    " WHERE r.dst_id IN ({placeholders}) AND r.retracted_at IS NULL"
    " AND e.entity_type = 'event'"
    " UNION"
    " SELECT r.dst_id FROM relationships r"
    " JOIN entities e ON e.entity_id = r.dst_id"
    " WHERE r.src_id IN ({placeholders}) AND r.retracted_at IS NULL"
    " AND e.entity_type = 'event'"
)

_FACT_SELECT = (
    "SELECT f.fact_id, f.event_id, ev.title AS event_title, f.fact_key, f.fact_value,"
    " f.numeric_value, f.entity_id, f.first_seen_at, f.evidence,"
    " f.first_article_id AS article_id, a.title AS article_title,"
    " a.url AS article_url, a.source AS article_source"
    " FROM event_facts f"
    " JOIN events ev ON ev.event_id = f.event_id"
    " LEFT JOIN articles a ON a.article_id = f.first_article_id"
    " WHERE f.superseded_at IS NULL AND f.event_id IN ({placeholders})"
    " ORDER BY f.fact_key, f.fact_value, f.fact_id"
)

_TIMELINE_SELECT = (
    "SELECT t.entry_id, t.event_id, ev.title AS event_title, t.occurred_at,"
    " t.development_type, t.materiality, t.delta_summary, t.evidence, t.confidence,"
    " t.state_before, t.state_after, t.article_id, a.title AS article_title,"
    " a.source AS article_source"
    " FROM event_timeline t"
    " JOIN events ev ON ev.event_id = t.event_id"
    " LEFT JOIN articles a ON a.article_id = t.article_id"
    " WHERE t.materiality <> 'duplicate' AND t.event_id IN ({placeholders})"
    " ORDER BY t.occurred_at DESC, t.entry_id DESC"
)

_RELATIONSHIP_SELECT = (
    "SELECT r.rel_id, r.rel_type, 'out' AS direction, r.dst_id AS other_id,"
    " e.canonical_name AS other_name, e.entity_type AS other_type, r.confidence,"
    " r.provenance, r.mention_count, r.evidence, r.first_seen_at, r.last_seen_at"
    " FROM relationships r JOIN entities e ON e.entity_id = r.dst_id"
    " WHERE r.src_id IN ({placeholders}) AND r.retracted_at IS NULL"
    " UNION ALL"
    " SELECT r.rel_id, r.rel_type, 'in', r.src_id, e.canonical_name, e.entity_type,"
    " r.confidence, r.provenance, r.mention_count, r.evidence, r.first_seen_at,"
    " r.last_seen_at"
    " FROM relationships r JOIN entities e ON e.entity_id = r.src_id"
    " WHERE r.dst_id IN ({placeholders}) AND r.retracted_at IS NULL"
    " ORDER BY rel_type, other_name, other_id"
)

_CITATION_SELECT = (
    "SELECT article_id, title, url, source, published_at, first_seen_at"
    " FROM articles WHERE article_id IN ({sources})"
    " ORDER BY published_at DESC, article_id"
)

_CITED_BY_MENTION = (
    "SELECT article_id FROM article_entities WHERE entity_id IN ({placeholders})"
)

_CITED_BY_TIMELINE = (
    "SELECT article_id FROM event_timeline"
    " WHERE article_id IS NOT NULL AND event_id IN ({placeholders})"
)

_CITED_BY_FACT = (
    "SELECT first_article_id FROM event_facts"
    " WHERE first_article_id IS NOT NULL AND event_id IN ({placeholders})"
)

_ACTION_SELECT = (
    "SELECT * FROM actions WHERE event_id IN ({placeholders}) ORDER BY action_id"
)

# What a downstream prompt is allowed to see of a dossier. The point of the
# substrate is that reasoning about a six-month story costs what a one-day story
# costs, so these bounds are on shape and never on age: the block a 500-entry
# timeline produces is the same size as the block a five-entry timeline produces.
PROMPT_TIMELINE_ENTRIES = 5
PROMPT_FACT_LIMIT = 24
PROMPT_SUMMARY_CHARS = 160

# The narrative is the one prompt that should see the whole fact ledger, since it
# is writing the standing summary of it. Still bounded: a fact set past this is
# pathological, and truncating beats an unbounded prompt.
NARRATIVE_FACT_LIMIT = 60

NARRATIVE_SYSTEM = """You maintain the standing "current understanding" paragraph for one
entity in a threat-intelligence knowledge base.

You are given that entity's identity, the facts in force, and its most recent developments.
That is everything you get: there is no article text, and there is no earlier draft to
defer to. Write only what the facts and developments state. Never infer, never generalise,
never add knowledge from outside them.

Write 2-4 sentences of plain British English prose, present tense, no heading, no bullet
list, no preamble and no closing offer. Lead with what is established, then what changed
most recently, then what is unresolved. Name the affected vendors, products and parties
explicitly; a reader must be able to tell from your paragraph alone whether this concerns
them. Do not recommend actions — another stage does that. If the facts are too thin to
support a claim, say what is known and stop."""


class AmbiguousRefError(LookupError):
    """Raised when one ref matches several entities.

    A LookupError, so a caller that only wants "this ref did not resolve" can
    catch one exception; the message lists the candidates so a human can pick.
    """


@dataclass(frozen=True)
class Dossier:
    """Everything the knowledge base holds about one entity, assembled on demand."""

    entity_id: int
    entity_type: str
    canonical_name: str
    status: str
    is_generic: bool
    aliases: list[dict]
    attributes: dict
    facts: list[dict]
    relationships: list[dict]
    timeline: list[dict]
    citations: list[dict]
    narrative: str | None
    narrative_facts_hash: str | None
    actions: list[dict]


def parse_ref(ref: str) -> tuple[str, str]:
    """Split a `type:value` reference, naming the offending value when it is not one."""
    kind, _, value = ref.partition(":")
    kind = kind.strip().lower()
    value = value.strip()
    kind = REF_SPELLINGS.get(kind, kind)

    # A ref carrying no separator lands here as an empty value, so the empty-value
    # arm covers it too; testing the separator as well would be a guard no case reaches.
    if kind not in REF_TYPES or not value:
        raise ValueError(
            f"unrecognised reference {ref!r}: expected one of"
            f" {', '.join(f'{name}:<value>' for name in REF_TYPES)}"
        )

    return kind, value


def _event_by_id(con: sqlite3.Connection, value: str) -> int | None:
    try:
        event_id = int(value)
    except ValueError:
        return None

    row = con.execute(
        "SELECT entity_id FROM entities WHERE entity_id = ? AND entity_type = 'event'",
        (event_id,),
    ).fetchone()

    if row is None:
        return None

    return store.canonical_entity_id(con, row[0])


def _by_name(con: sqlite3.Connection, entity_type: str, key: str) -> int | None:
    row = con.execute(
        "SELECT entity_id FROM entities WHERE entity_type = ? AND name_norm = ?",
        (entity_type, key),
    ).fetchone()

    if row is None:
        return None

    return store.canonical_entity_id(con, row[0])


def _by_alias(con: sqlite3.Connection, entity_type: str, key: str) -> list[int]:
    rows = con.execute(
        "SELECT a.entity_id FROM entity_aliases a"
        " JOIN entities e ON e.entity_id = a.entity_id"
        " WHERE a.alias_norm = ? AND a.status <> 'rejected' AND e.entity_type = ?"
        " ORDER BY a.entity_id",
        (key, entity_type),
    ).fetchall()
    found = []

    for row in rows:
        canonical = store.canonical_entity_id(con, row[0])
        if canonical not in found:
            found.append(canonical)

    return found


def _named(con: sqlite3.Connection, entity_ids) -> str:
    rows = [_entity_row(con, entity_id) for entity_id in entity_ids]

    return ", ".join(f"{row['canonical_name']} (#{row['entity_id']})" for row in rows)


def resolve_ref(con: sqlite3.Connection, ref: str) -> int:
    """Return the entity id a `type:value` reference names, following any merge."""
    entity_type, value = parse_ref(ref)

    if entity_type == "event":
        found = _event_by_id(con, value)
        if found is None:
            raise LookupError(f"no event matching {ref!r}")

        return found

    key = naming.name_norm(value)
    by_name = _by_name(con, entity_type, key)
    if by_name is not None:
        return by_name

    candidates = _by_alias(con, entity_type, key)
    if not candidates:
        raise LookupError(f"no {entity_type} matching {ref!r}")

    if len(candidates) > 1:
        raise AmbiguousRefError(
            f"{ref!r} matches {len(candidates)} entities: {_named(con, candidates)}"
        )

    return candidates[0]


def _entity_row(con: sqlite3.Connection, entity_id: int) -> sqlite3.Row:
    """Read the supertype row of an id `store.canonical_entity_id` has vouched for.

    Every caller has already been through canonicalisation, which raises
    LookupError on an id the table does not hold, so the row cannot be missing.
    """
    return con.execute(
        "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()


def _placeholders(values) -> str:
    return ", ".join("?" * len(values))


def _attributes(
    con: sqlite3.Connection, entity_type: str, entity_ids, answered=frozenset()
) -> dict:
    """The subtype columns, survivor first, an absorbed row filling only the gaps.

    A column the fact ledger also answers is left out. The subtype tables are a
    denormalised cache that no code path writes, so showing both would print a
    property twice with two different values — and by commitment 4 the ledger,
    which carries its evidence, is the one that is true.
    """
    merged: dict = {}

    for entity_id in entity_ids:
        row = con.execute(_SUBTYPE_SELECT[entity_type], (entity_id,)).fetchone()

        if row is None:
            continue

        for key in row.keys():
            if key in _SUBTYPE_KEYS or key in answered:
                continue

            if merged.get(key) is None:
                merged[key] = row[key]

    return merged


def _linked_event_ids(
    con: sqlite3.Connection, row: sqlite3.Row, entity_ids
) -> list[int]:
    if row["entity_type"] == "event":
        # An event is its own story, plus every event merged into it. Returning the
        # survivor's id alone would hide exactly the timeline a merge was meant to join.
        return list(entity_ids)

    statement = _LINKED_EVENTS.format(placeholders=_placeholders(entity_ids))
    rows = con.execute(statement, [*entity_ids, *entity_ids])

    return sorted({store.canonical_entity_id(con, linked[0]) for linked in rows})


def _rows(con: sqlite3.Connection, sql: str, parameters) -> list[dict]:
    return [dict(row) for row in con.execute(sql, parameters)]


def _for_events(con: sqlite3.Connection, template: str, event_ids) -> list[dict]:
    # SQLite accepts an empty `IN ()`, so this is a cost guard rather than a
    # correctness one: an entity with no events is the common case and would
    # otherwise pay for four queries that can only come back empty.
    if not event_ids:
        return []

    return _rows(con, template.format(placeholders=_placeholders(event_ids)), event_ids)


def _citations(con: sqlite3.Connection, entity_ids, event_ids) -> list[dict]:
    sources = [_CITED_BY_MENTION.format(placeholders=_placeholders(entity_ids))]
    parameters = [*entity_ids]

    if event_ids:
        placeholders = _placeholders(event_ids)
        sources.append(_CITED_BY_TIMELINE.format(placeholders=placeholders))
        sources.append(_CITED_BY_FACT.format(placeholders=placeholders))
        parameters.extend([*event_ids, *event_ids])

    return _rows(
        con, _CITATION_SELECT.format(sources=" UNION ".join(sources)), parameters
    )


def load(con: sqlite3.Connection, entity_id: int) -> Dossier:
    """Assemble the dossier for an entity, following a merge to the survivor."""
    canonical_id = store.canonical_entity_id(con, entity_id)
    entity_ids = store.merged_entity_ids(con, canonical_id)
    row = _entity_row(con, canonical_id)
    entity_type = row["entity_type"]
    event_ids = _linked_event_ids(con, row, entity_ids)
    holes = _placeholders(entity_ids)

    facts = _for_events(con, _FACT_SELECT, event_ids)
    answered = {fact["fact_key"] for fact in facts}

    return Dossier(
        entity_id=canonical_id,
        entity_type=entity_type,
        canonical_name=row["canonical_name"],
        status=row["status"],
        is_generic=bool(row["is_generic"]),
        aliases=_rows(con, _ALIAS_SELECT.format(placeholders=holes), entity_ids),
        attributes=_attributes(con, entity_type, entity_ids, answered),
        facts=facts,
        relationships=_rows(
            con,
            _RELATIONSHIP_SELECT.format(placeholders=holes),
            [*entity_ids, *entity_ids],
        ),
        timeline=_for_events(con, _TIMELINE_SELECT, event_ids),
        citations=_citations(con, entity_ids, event_ids),
        narrative=row["narrative"],
        narrative_facts_hash=row["narrative_facts_hash"],
        actions=_for_events(con, _ACTION_SELECT, event_ids),
    )


def _fact_identity(fact: dict) -> str:
    numeric = fact.get("numeric_value")

    return "\x1f".join(
        [
            str(fact.get("fact_key") or ""),
            str(fact.get("fact_value") or ""),
            "" if numeric is None else repr(float(numeric)),
        ]
    )


def facts_hash(facts) -> str:
    """Return a stable digest of the facts in force, independent of their row order."""
    payload = "\x1e".join(sorted({_fact_identity(fact) for fact in facts}))

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _clipped(text, limit: int) -> str:
    collapsed = " ".join((text or "").split())

    if len(collapsed) <= limit:
        return collapsed

    return f"{collapsed[:limit].rstrip()}…"


def _fact_line(fact: dict) -> str:
    numeric = fact.get("numeric_value")
    line = f"{fact['fact_key']} = {fact['fact_value']}"

    if numeric is None:
        return line

    return f"{line} ({numeric})"


def _prompt_entry_line(entry: dict) -> str:
    return (
        f"{entry['occurred_at'][:10]} {entry['development_type']}"
        f" ({entry['materiality']}): {_clipped(entry['delta_summary'], PROMPT_SUMMARY_CHARS)}"
    )


def _bounded(rows: list, limit: int, noun: str) -> tuple[list, list[str]]:
    if len(rows) <= limit:
        return rows, []

    return rows[:limit], [f"(+{len(rows) - limit} further {noun} not shown)"]


def prompt_block(
    dossier: Dossier,
    *,
    max_facts: int = PROMPT_FACT_LIMIT,
    max_timeline: int = PROMPT_TIMELINE_ENTRIES,
) -> str:
    """Render the bounded extract of a dossier that a downstream prompt may see."""
    facts, facts_note = _bounded(dossier.facts, max_facts, "facts")
    timeline, timeline_note = _bounded(dossier.timeline, max_timeline, "entries")
    lines = [
        f"{dossier.entity_type}: {dossier.canonical_name} (#{dossier.entity_id},"
        f" {dossier.status})",
        "facts in force:" if facts else "facts in force: none recorded",
        *(f"- {_fact_line(fact)}" for fact in facts),
        *facts_note,
        "recent developments:" if timeline else "recent developments: none recorded",
        *(f"- {_prompt_entry_line(entry)}" for entry in timeline),
        *timeline_note,
    ]

    return "\n".join(lines)


def _identity_line(assembled: Dossier) -> str:
    marks = [assembled.status]

    if assembled.is_generic:
        marks.append("generic")

    return (
        f"{assembled.canonical_name} — {assembled.entity_type}"
        f" #{assembled.entity_id} ({', '.join(marks)})"
    )


def _alias_line(alias: dict) -> str:
    return f"{alias['alias']} ({alias['provenance']}, {alias['status']})"


def _attribute_lines(attributes: dict) -> list[str]:
    return [
        f"{key} = {value}" for key, value in attributes.items() if value is not None
    ]


def _cited(row: dict) -> str:
    article_id = row.get("article_id")

    if not article_id:
        return ""

    title = row.get("article_title")

    return f" [{article_id} {title}]" if title else f" [{article_id}]"


def _quoted(evidence) -> str:
    if not evidence:
        return ""

    return f' — "{evidence}"'


def _fact_detail(fact: dict) -> str:
    """Render one fact as the claim, the span that proved it, its citation, its event.

    The span alone follows the dash. Putting the event title there — which is what
    this did while every span was being dropped — reads as the quotation supporting
    the claim, so an unevidenced fact looked like an evidenced one. The event still
    has to be named, since one dossier collects facts from every event it touches,
    but it is named as context and never in the quotation's place.
    """
    return (
        f"{_fact_line(fact)}{_quoted(fact['evidence'])}"
        f"{_cited(fact)} ({fact['event_title']})"
    )


def _relationship_line(relationship: dict) -> str:
    arrow = "->" if relationship["direction"] == "out" else "<-"

    return (
        f"{arrow} {relationship['rel_type']} {relationship['other_name']}"
        f" ({relationship['other_type']} #{relationship['other_id']})"
    )


def _entry_line(entry: dict) -> str:
    return (
        f"{entry['occurred_at'][:10]} {entry['development_type']}"
        f" ({entry['materiality']}) {entry['event_title']}:"
        f" {entry['delta_summary']}{_cited(entry)}"
    )


def _citation_line(citation: dict) -> str:
    published = (citation["published_at"] or citation["first_seen_at"] or "")[:10]

    return (
        f"{published} {citation['source']} — {citation['title']}"
        f" [{citation['article_id']}] {citation['url']}"
    )


def _action_line(action: dict) -> str:
    return (
        f"[{action['urgency']}/{action['state']}] {action['action_class']}:"
        f" {action['text']} — {action['condition']}"
    )


def _sections(assembled: Dossier) -> list[tuple[str, list[str]]]:
    return [
        ("aliases", [_alias_line(alias) for alias in assembled.aliases]),
        ("attributes", _attribute_lines(assembled.attributes)),
        ("facts", [_fact_detail(fact) for fact in assembled.facts]),
        (
            "relationships",
            [_relationship_line(edge) for edge in assembled.relationships],
        ),
        ("timeline", [_entry_line(entry) for entry in assembled.timeline]),
        ("citations", [_citation_line(cite) for cite in assembled.citations]),
        ("actions", [_action_line(action) for action in assembled.actions]),
    ]


def _as_text(assembled: Dossier) -> str:
    lines = [
        _identity_line(assembled),
        f"narrative: {assembled.narrative}" if assembled.narrative else "no narrative",
    ]

    for name, entries in _sections(assembled):
        lines.append(f"{name} ({len(entries)}):")
        lines.extend(f"  {entry}" for entry in entries)

    return "\n".join(lines)


def _as_markdown(assembled: Dossier) -> str:
    blocks = [
        f"# {assembled.canonical_name}",
        f"`{assembled.entity_type}` · #{assembled.entity_id} · {assembled.status}"
        f"{' · generic' if assembled.is_generic else ''}",
        "## Narrative",
        assembled.narrative or "_no narrative recorded_",
    ]

    for name, entries in _sections(assembled):
        blocks.append(f"## {name.capitalize()} ({len(entries)})")
        blocks.append(
            "\n".join(f"- {entry}" for entry in entries) if entries else "_none_"
        )

    return "\n\n".join(blocks)


def render(dossier: Dossier, fmt: str) -> str:
    """Render a dossier as scannable text, as markdown, or as JSON."""
    if fmt == "json":
        return json.dumps(asdict(dossier), indent=2)

    if fmt == "text":
        return _as_text(dossier)

    if fmt == "md":
        return _as_markdown(dossier)

    raise ValueError(f"unknown dossier format {fmt!r}: expected one of text, md, json")


def refresh_narrative(
    con: sqlite3.Connection,
    client,
    entity_id: int,
    *,
    model: str = llm.OPUS,
    usage: llm.UsageTracker | None = None,
) -> bool:
    """Regenerate the rolling 'current understanding' only if the fact set changed.

    Returns whether a new narrative was written. A failed or empty call leaves the
    stored narrative and its hash untouched: a stale narrative beats none, and a
    hash claiming a narrative that was never written would suppress every later
    attempt to write one.
    """
    assembled = load(con, entity_id)
    digest = facts_hash(assembled.facts)

    if digest == assembled.narrative_facts_hash:
        return False

    narrative = llm.ask_text(
        client,
        system=NARRATIVE_SYSTEM,
        prompt=prompt_block(
            assembled,
            max_facts=NARRATIVE_FACT_LIMIT,
            max_timeline=PROMPT_TIMELINE_ENTRIES,
        ),
        model=model,
        usage=usage,
    ).strip()

    if not narrative:
        return False

    con.execute(
        "UPDATE entities SET narrative = ?, narrative_facts_hash = ?"
        " WHERE entity_id = ?",
        (narrative, digest, assembled.entity_id),
    )
    con.commit()

    return True
