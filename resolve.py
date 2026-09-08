"""Decide which event an article belongs to, and split whenever the evidence is thin.

Commitment 3 of the design stance lives here. A wrong merge silently hides news from
the reader for as long as the event stays open; a wrong split only reproduces what the
digest already did before any of this existed. So every threshold resolves toward
splitting: an unusable answer, an unverifiable evidence span, an exhausted budget and
a model naming an event that was never a candidate all end the same way — a new event.

Merging two events that already exist never happens here; `possible_duplicate_of` is
the worklist that a later reconciliation pass reads.
"""

import logging
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

import anthropic
from pydantic import BaseModel

import dossier
import entities
import events
import extract
import llm
import naming
import novelty
import scoring
import store

log = logging.getLogger(__name__)

TIME_GATE_DAYS = {
    "vulnerability": 21,
    "exploitation_campaign": 21,
    "breach": 21,
    "ransomware": 21,
    "outage": 21,
    "research": 30,
    "product_release": 30,
    "geopolitical": 30,
    "regulatory": 120,
    "legal": 120,
    "corporate": 120,
    "other": 30,
}

DEFAULT_TIME_GATE_DAYS = 30

TERM_WINDOW_DAYS = 90

MATCH_CONFIDENCE = 0.85
SPLIT_FLOOR = 0.60
ADJUDICATION_BUDGET = 30

VERDICTS = ("MATCH", "NEW", "UNCERTAIN")

RELATIONSHIP_BY_TYPE = {
    "vulnerability": "event_involves_vuln",
    "actor": "event_attributed_to",
    "vendor": "event_affects_vendor",
    "product": "event_affects_product",
}

VICTIM_RELATIONSHIP = "event_victim"

# Only a role that says what the article is *about* may assert identity. A CVE, a
# vendor or an actor named in passing — a roundup, an analysis piece, a "recall the
# earlier flaw" aside — is not evidence that this is the same story, and shared_cve
# is strong enough on its own to auto-match past the time gate with no LLM call.
IDENTITY_ROLES = frozenset({"subject", "affected", "attributed_actor", "victim"})

EVENT_ENTITY_RELS = (*RELATIONSHIP_BY_TYPE.values(), VICTIM_RELATIONSHIP)

DUPLICATE_SUPPRESS_REASON = "near_duplicate_title"

PROMPT_ARTICLE_CHARS = 1200

ADJUDICATION_SYSTEM = """You decide whether one news article is a further development of an
event a threat-intelligence knowledge base already tracks, or the first report of a
separate event.

You are given the article and up to five candidate events, each as a bounded extract of
its dossier: its identity, kind, state and severity, the facts currently in force, and
its last five developments. That extract is everything the knowledge base holds about
the candidate; assume nothing it does not say.

Answer MATCH only when the article is unmistakably about the same underlying event as
one candidate — the same vulnerability, the same intrusion, the same enforcement action.
A shared vendor, a shared product, a shared threat actor or a similar headline is not
enough on its own: vendors ship many advisories and actors run many campaigns.

If two candidates could plausibly be the same story but you are not certain, answer
UNCERTAIN. Creating a separate event is a minor cost; wrongly merging two stories
permanently hides news from the reader. Prefer NEW.

Fields:
- verdict: MATCH, NEW or UNCERTAIN.
- event_id: the candidate id you mean, copied exactly, for MATCH and UNCERTAIN; null for
  NEW. An id that was not offered to you is discarded along with your verdict.
- confidence: 0.0 to 1.0, how confident you are that the article belongs to the event you
  named in event_id.
- reasoning: one sentence.
- evidence: the shortest verbatim substring, copied character for character out of the
  article or that candidate's extract, that supports your verdict. A span that does not
  literally occur in what you were given is discarded and your answer with it."""

_MAX_SQL_VARIABLES = 900


@dataclass(frozen=True)
class _Meta:
    """The identity of one confirmed entity, after any merge has been followed."""

    entity_id: int
    entity_type: str
    is_generic: bool


def _chunks(values: list, size: int = _MAX_SQL_VARIABLES):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _placeholders(values) -> str:
    return ", ".join("?" * len(values))


def _meta(con: sqlite3.Connection, entity_id: int, cache: dict) -> _Meta | None:
    """The entity's canonical identity, or None when it is not confirmed.

    A provisional entity is one source's reading of a name. Letting it generate
    candidates is how a misread turns two unrelated stories into one event, so it
    is dropped here rather than weighted down later.
    """
    if entity_id in cache:
        return cache[entity_id]

    canonical = store.canonical_entity_id(con, entity_id)
    row = con.execute(
        "SELECT entity_id, entity_type, status, is_generic FROM entities"
        " WHERE entity_id = ?",
        (canonical,),
    ).fetchone()
    found = (
        None
        if row["status"] != "confirmed"
        else _Meta(row["entity_id"], row["entity_type"], bool(row["is_generic"]))
    )
    cache[entity_id] = found

    return found


def _by_type(con: sqlite3.Connection, entity_ids, cache: dict) -> dict[str, set[int]]:
    grouped: dict[str, set[int]] = {}

    for entity_id in entity_ids:
        found = _meta(con, entity_id, cache)

        if found is None:
            continue

        grouped.setdefault(found.entity_type, set()).add(found.entity_id)

    return grouped


def _generic_ids(cache: dict) -> set[int]:
    return {found.entity_id for found in cache.values() if found and found.is_generic}


def _events_sharing_vulnerability(con: sqlite3.Connection, vuln_ids) -> list[int]:
    """Open events linked to one of these vulnerabilities, however long ago.

    A CVE waking up after six months is itself the news, and scoring.py adds the
    shared-CVE arm after the recency decay for the same reason.
    """
    if not vuln_ids:
        return []

    ids = sorted(vuln_ids)
    closed = _placeholders(events.CLOSED_STATES)
    rows = con.execute(
        "SELECT DISTINCT r.src_id FROM relationships r"
        " JOIN events e ON e.event_id = r.src_id"
        " JOIN entities n ON n.entity_id = e.event_id"
        f" WHERE r.dst_id IN ({_placeholders(ids)})"  # nosec B608
        " AND r.rel_type = 'event_involves_vuln' AND r.retracted_at IS NULL"
        f" AND n.merged_into IS NULL AND e.state NOT IN ({closed})",  # nosec B608
        [*ids, *events.CLOSED_STATES],
    ).fetchall()

    return [row[0] for row in rows]


def _pool(con: sqlite3.Connection, *, cutoff: datetime, vuln_ids) -> dict[int, dict]:
    rows = {row["event_id"]: row for row in events.active_events(con, since=cutoff)}

    for event_id in _events_sharing_vulnerability(con, vuln_ids):
        if event_id not in rows:
            rows[event_id] = events.event_row(con, event_id)

    return rows


def _event_entities(
    con: sqlite3.Connection, event_ids: list[int], cache: dict
) -> dict[int, dict[str, set[int]]]:
    linked: dict[int, dict[str, set[int]]] = {event_id: {} for event_id in event_ids}

    for chunk in _chunks(event_ids):
        rows = con.execute(
            "SELECT src_id, dst_id FROM relationships"
            f" WHERE src_id IN ({_placeholders(chunk)})"  # nosec B608
            f" AND rel_type IN ({_placeholders(EVENT_ENTITY_RELS)})"  # nosec B608
            " AND retracted_at IS NULL",
            [*chunk, *EVENT_ENTITY_RELS],
        ).fetchall()

        for row in rows:
            found = _meta(con, row["dst_id"], cache)

            if found is None:
                continue

            linked[row["src_id"]].setdefault(found.entity_type, set()).add(
                found.entity_id
            )

    return linked


def _terms(article: dict, extraction: extract.Extraction) -> list[str]:
    named = [entity.name for entity in extraction.entities]
    headline = naming.title_norm(article.get("title") or "").split()

    return list(dict.fromkeys([*named, *headline]))


def _fts_by_event(
    con: sqlite3.Connection,
    *,
    article: dict,
    extraction: extract.Extraction,
    now: datetime,
) -> dict[int, float]:
    """The best full-text score any of an event's own articles earns, per event."""
    terms = store.rare_terms(
        con, _terms(article, extraction), now - timedelta(days=TERM_WINDOW_DAYS)
    )
    scores = store.fts_scores(con, terms, exclude_article_id=article.get("id"))

    if not scores:
        return {}

    best: dict[int, float] = {}

    for article_id, event_id in events.events_for_articles(con, scores).items():
        best[event_id] = max(best.get(event_id, 0.0), scores[article_id])

    return best


def _title_similarity(con: sqlite3.Connection, article: dict, event_id: int) -> float:
    """1.0 when the event already carries this exact content, else headline overlap."""
    twin = con.execute(
        "SELECT 1 FROM event_timeline t JOIN articles a ON a.article_id = t.article_id"
        " WHERE t.event_id = ? AND a.content_hash ="
        " (SELECT content_hash FROM articles WHERE article_id = ?) LIMIT 1",
        (event_id, article.get("id")),
    ).fetchone()

    if twin is not None:
        return 1.0

    latest = con.execute(
        "SELECT a.title FROM event_timeline t"
        " JOIN articles a ON a.article_id = t.article_id"
        " WHERE t.event_id = ? ORDER BY t.occurred_at DESC, t.entry_id DESC LIMIT 1",
        (event_id,),
    ).fetchone()

    if latest is None:
        return 0.0

    return naming.jaccard(article.get("title") or "", latest["title"])


def _moment(value) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None

    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)

    return parsed


def _days_since(value, now: datetime) -> float:
    """Days of silence, never negative: an event dated ahead of now is simply current."""
    parsed = _moment(value)

    if parsed is None:
        return 0.0

    return max(0.0, (now - parsed).total_seconds() / 86400.0)


def _conflicting_vendor(mine: set[int], theirs: set[int], generic: set[int]) -> bool:
    named_mine = mine - generic
    named_theirs = theirs - generic

    return bool(named_mine) and bool(named_theirs) and not named_mine & named_theirs


def _signals(
    con: sqlite3.Connection,
    *,
    article: dict,
    event: dict,
    mine: dict[str, set[int]],
    theirs: dict[str, set[int]],
    generic: set[int],
    kind: str,
    fts_score: float,
    now: datetime,
) -> scoring.Signals:
    vendors = mine.get("vendor", set()) & theirs.get("vendor", set())

    return scoring.Signals(
        shared_cve=bool(
            mine.get("vulnerability", set()) & theirs.get("vulnerability", set())
        ),
        shared_product=bool(mine.get("product", set()) & theirs.get("product", set())),
        shared_actor=bool(mine.get("actor", set()) & theirs.get("actor", set())),
        shared_vendor=bool(vendors),
        vendor_is_generic=bool(vendors) and vendors <= generic,
        fts_score=fts_score,
        title_similarity=_title_similarity(con, article, event["event_id"]),
        days_since_activity=_days_since(event["last_activity_at"], now),
        same_kind=event["kind"] == kind,
        conflicting_vendor=_conflicting_vendor(
            mine.get("vendor", set()), theirs.get("vendor", set()), generic
        ),
    )


def candidates(
    con: sqlite3.Connection,
    *,
    article: dict,
    extraction: extract.Extraction,
    entity_ids: dict[str, list[int]],
    kind: str,
    now: datetime,
) -> list[scoring.Candidate]:
    """Score every open event this article could plausibly belong to, best first.

    Only confirmed entities generate evidence, and only events inside the kind's
    time gate are considered — except that a shared vulnerability ignores the gate.
    """
    cache: dict = {}
    mine = _by_type(con, _flatten(entity_ids), cache)
    gate = TIME_GATE_DAYS.get(kind, DEFAULT_TIME_GATE_DAYS)
    pool = _pool(
        con,
        cutoff=now - timedelta(days=gate),
        vuln_ids=mine.get("vulnerability", set()),
    )

    if not pool:
        return []

    linked = _event_entities(con, list(pool), cache)
    fts = _fts_by_event(con, article=article, extraction=extraction, now=now)
    generic = _generic_ids(cache)
    found = [
        _candidate(
            con,
            article=article,
            event=event,
            mine=mine,
            theirs=linked[event_id],
            generic=generic,
            kind=kind,
            fts_score=fts.get(event_id, 0.0),
            now=now,
        )
        for event_id, event in pool.items()
    ]
    found.sort(key=lambda candidate: (-candidate.score, candidate.event_id))

    return found


def _candidate(con: sqlite3.Connection, *, event: dict, **fields) -> scoring.Candidate:
    signals = _signals(con, event=event, **fields)

    return scoring.Candidate(
        event_id=event["event_id"], signals=signals, score=scoring.score(signals)
    )


def _flatten(entity_ids: dict[str, list[int]]) -> list[int]:
    return [entity_id for group in entity_ids.values() for entity_id in group]


def identity_ids(resolved) -> dict[str, list[int]]:
    """Group the resolved mentions that carry identity, by entity type.

    Reading the ids back off `article_entities` instead would hand every passing
    mention the same weight as the article's subject.
    """
    grouped: dict[str, set[int]] = {}

    for entity, entity_id in resolved:
        if entity.role not in IDENTITY_ROLES:
            continue

        grouped.setdefault(entity.entity_type, set()).add(entity_id)

    return {kind: sorted(ids) for kind, ids in sorted(grouped.items())}


class Adjudication(BaseModel):
    """The model's read on whether an article continues a candidate event."""

    verdict: str
    event_id: int | None
    confidence: float
    reasoning: str
    evidence: str


@dataclass
class Budget:
    """The run's allowance of adjudication calls, shared across a batch."""

    limit: int = ADJUDICATION_BUDGET
    used: int = 0

    def spend(self) -> bool:
        """Claim one adjudication, reporting False once the allowance is gone."""
        if self.used >= self.limit:
            return False

        self.used += 1

        return True


@dataclass(frozen=True)
class ResolveStats:
    """What one batch did, for the run counters and the operator's log line."""

    articles: int = 0
    events_created: int = 0
    matched: int = 0
    duplicates: int = 0
    adjudicated: int = 0
    facts_recorded: int = 0
    failed: int = 0
    # The events an action derivation is worth paying for. Deriving an event whose
    # dossier did not move spends an Opus call to be handed back the actions it
    # already has, so the batch reports what moved rather than making the caller
    # re-derive it from the timeline.
    changed_event_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class _Placement:
    """Where an article landed, and how much the system believed it."""

    event_id: int
    created: bool
    matched: bool = False
    duplicate: bool = False
    adjudicated: bool = False
    confidence: float | None = None


@dataclass(frozen=True)
class _Outcome:
    """One resolved article, as the batch counters see it."""

    event_id: int
    created: bool
    matched: bool
    duplicate: bool
    adjudicated: bool
    facts_recorded: int
    materiality: str


def _clipped(text: str, limit: int) -> str:
    collapsed = " ".join((text or "").split())

    if len(collapsed) <= limit:
        return collapsed

    return f"{collapsed[:limit].rstrip()}…"


def _adjudication_prompt(
    article: dict, candidates: list[scoring.Candidate], blocks: dict[int, str]
) -> str:
    lines = [
        "Article",
        f"title: {article.get('title') or ''}",
        f"source: {article.get('source') or ''}",
        f"published: {article.get('published_at') or 'unknown'}",
        f"summary: {_clipped(article.get('snippet') or '', PROMPT_ARTICLE_CHARS)}",
        "",
        "Candidate events",
    ]

    if not candidates:
        lines.append("(none)")

    for candidate in candidates:
        lines.extend(
            [
                "",
                f"#{candidate.event_id} (deterministic score {candidate.score:.2f})",
                blocks.get(candidate.event_id, "(no dossier extract available)"),
            ]
        )

    lines.extend(["", "Which candidate, if any, is this article a development of?"])

    return "\n".join(lines)


def adjudicate(
    client: anthropic.Anthropic,
    *,
    article: dict,
    candidates: list[scoring.Candidate],
    blocks: dict[int, str],
    model: str = llm.OPUS,
    usage: llm.UsageTracker | None = None,
) -> Adjudication | None:
    """Ask the model which shortlisted event this article continues, if any.

    The article reaches the model as its headline and summary only, and each candidate
    as a bounded dossier extract: a full timeline never enters a prompt.
    """
    return llm.ask(
        client,
        system=ADJUDICATION_SYSTEM,
        prompt=_adjudication_prompt(article, candidates, blocks),
        schema=Adjudication,
        model=model,
        usage=usage,
    )


def _block(con: sqlite3.Connection, event_id: int) -> str:
    assembled = dossier.load(con, event_id)
    attributes = assembled.attributes

    return "\n".join(
        [
            f"{attributes.get('title') or assembled.canonical_name} — kind"
            f" {attributes.get('kind')}, state {attributes.get('state')},"
            f" severity {attributes.get('severity')}",
            dossier.prompt_block(assembled),
        ]
    )


def _verbatim(evidence: str, source: str) -> bool:
    needle = " ".join((evidence or "").split()).casefold()

    if not needle:
        return False

    return needle in " ".join(source.split()).casefold()


@dataclass(frozen=True)
class _Choice:
    """What to do with the model's answer, and whether it quoted its source."""

    action: str
    chosen: int | None
    decision: str
    method: str
    verified: bool


def _choose(answer: Adjudication | None, allowed: list[int], source: str) -> _Choice:
    """Turn the model's answer into an action, resolving every doubt toward a split.

    `verified` is the span check's own verdict, not an inference from `method`: an
    answer refused for naming an event that was never a candidate may still have
    quoted the article perfectly, and `evidence_verified` is the column that audits
    how often the model fails to quote.
    """
    if answer is None:
        return _Choice("split", None, "abstain", "fallback_split", False)

    verified = _verbatim(answer.evidence, source)

    if answer.verdict not in VERDICTS:
        log.warning("Adjudication returned verdict %r, splitting", answer.verdict)

        return _Choice("split", None, "abstain", "fallback_split", verified)

    if not verified:
        log.warning(
            "Adjudication evidence %r is not in what the model was shown, splitting",
            answer.evidence,
        )

        return _Choice("split", None, "abstain", "fallback_split", False)

    if answer.verdict == "MATCH":
        return _chosen_match(answer, allowed)

    if answer.verdict == "UNCERTAIN":
        near = answer.event_id if answer.event_id in allowed else allowed[0]

        return _Choice("uncertain", near, "uncertain_split", "adjudicated", True)

    return _Choice("split", None, "new", "adjudicated", True)


def _chosen_match(answer: Adjudication, allowed: list[int]) -> _Choice:
    if answer.event_id not in allowed:
        log.warning(
            "Adjudication named event %r, which was never a candidate; splitting",
            answer.event_id,
        )

        return _Choice("split", None, "abstain", "fallback_split", True)

    if answer.confidence >= MATCH_CONFIDENCE:
        return _Choice("match", answer.event_id, "match", "adjudicated", True)

    if answer.confidence >= SPLIT_FLOOR:
        return _Choice(
            "uncertain", answer.event_id, "uncertain_split", "adjudicated", True
        )

    return _Choice("split", None, "new", "adjudicated", True)


def _log_placement(
    con: sqlite3.Connection,
    *,
    run_id: int | None,
    now: datetime,
    article: dict,
    ranked: list[scoring.Candidate],
    decision: str,
    method: str,
    **fields,
) -> None:
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope="event",
        decision=decision,
        method=method,
        article_id=article.get("id"),
        mention_text=article.get("title"),
        candidates=[
            {"event_id": candidate.event_id, "score": round(candidate.score, 4)}
            for candidate in ranked
        ],
        **fields,
    )


def _created(
    con: sqlite3.Connection,
    *,
    article: dict,
    extraction: extract.Extraction,
    run_id: int | None,
    now: datetime,
    creation_confidence: float | None = None,
    **logged,
) -> int:
    event_id = events.create(
        con,
        title=extraction.event_title,
        kind=extraction.event_kind,
        severity=extraction.severity,
        article=article,
        run_id=run_id,
        now=now,
        confidence=creation_confidence,
    )
    _log_placement(
        con,
        run_id=run_id,
        now=now,
        article=article,
        created_id=event_id,
        **logged,
    )

    return event_id


def _place(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    article: dict,
    extraction: extract.Extraction,
    pool: list[scoring.Candidate],
    run_id: int | None,
    now: datetime,
    model: str,
    usage: llm.UsageTracker | None,
    budget: Budget,
) -> _Placement:
    verdict, top = scoring.classify(pool)
    ranked = scoring.shortlist(pool)

    if verdict == "auto_new":
        event_id = _created(
            con,
            article=article,
            extraction=extraction,
            run_id=run_id,
            now=now,
            ranked=ranked,
            decision="new",
            method="auto_new",
        )

        return _Placement(event_id, created=True)

    if verdict == "adjudicate":
        return _adjudicated(
            con,
            client,
            article=article,
            extraction=extraction,
            ranked=ranked,
            run_id=run_id,
            now=now,
            model=model,
            usage=usage,
            budget=budget,
        )

    duplicate = verdict == "auto_duplicate"
    _log_placement(
        con,
        run_id=run_id,
        now=now,
        article=article,
        ranked=ranked,
        decision="match",
        method=verdict,
        chosen_id=top.event_id,
        confidence=top.score,
    )

    return _Placement(
        top.event_id,
        created=False,
        matched=not duplicate,
        duplicate=duplicate,
        confidence=top.score,
    )


def _adjudicated(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    article: dict,
    extraction: extract.Extraction,
    ranked: list[scoring.Candidate],
    run_id: int | None,
    now: datetime,
    model: str,
    usage: llm.UsageTracker | None,
    budget: Budget,
) -> _Placement:
    if not budget.spend():
        log.info("Adjudication budget spent; splitting article %s", article.get("id"))
        event_id = _created(
            con,
            article=article,
            extraction=extraction,
            run_id=run_id,
            now=now,
            ranked=ranked,
            decision="new",
            method="cap_exceeded",
        )

        return _Placement(event_id, created=True)

    blocks = {
        candidate.event_id: _block(con, candidate.event_id) for candidate in ranked
    }
    allowed = [candidate.event_id for candidate in ranked]
    answer = adjudicate(
        client,
        article=article,
        candidates=ranked,
        blocks=blocks,
        model=model,
        usage=usage,
    )
    choice = _choose(answer, allowed, _adjudication_prompt(article, ranked, blocks))
    judged = {
        "confidence": None if answer is None else answer.confidence,
        "threshold": MATCH_CONFIDENCE,
        "reasoning": None if answer is None else answer.reasoning,
        "evidence": None if answer is None else answer.evidence,
        "evidence_verified": None if answer is None else int(choice.verified),
        "model": model,
    }

    if choice.action == "match":
        _log_placement(
            con,
            run_id=run_id,
            now=now,
            article=article,
            ranked=ranked,
            decision=choice.decision,
            method=choice.method,
            chosen_id=choice.chosen,
            **judged,
        )

        return _Placement(
            choice.chosen,
            created=False,
            matched=True,
            adjudicated=True,
            confidence=answer.confidence,
        )

    event_id = _created(
        con,
        article=article,
        extraction=extraction,
        run_id=run_id,
        now=now,
        ranked=ranked,
        decision=choice.decision,
        method=choice.method,
        chosen_id=choice.chosen,
        creation_confidence=_creation_confidence(answer, choice.method),
        **judged,
    )

    if choice.action == "uncertain":
        entities.upsert_relationship(
            con,
            src_id=event_id,
            dst_id=choice.chosen,
            rel_type="possible_duplicate_of",
            now=now,
            confidence=answer.confidence,
            evidence=answer.evidence,
        )

    return _Placement(event_id, created=True, adjudicated=True)


def _creation_confidence(answer: Adjudication | None, method: str) -> float | None:
    """Only a model that actually judged the story new vouches for the new event."""
    if answer is None or method != "adjudicated" or answer.verdict != "NEW":
        return None

    return answer.confidence


def _kb(cfg: dict) -> dict:
    return cfg.get("knowledge_base") or {}


def _budget_limit(cfg: dict) -> int:
    return _kb(cfg).get("adjudication_budget", ADJUDICATION_BUDGET)


def _generic_names(cfg: dict) -> frozenset[str]:
    return frozenset(_kb(cfg).get("generic_vendors") or ())


def _rel_type(entity: extract.ExtractedEntity) -> str | None:
    """The edge this mention justifies, or None when it justifies none.

    Every rel_type the schema allows between an event and an entity asserts that
    the event acts on it — affects, involves, is attributed to, victimises — and a
    vendor an analysis piece recalled in passing is none of those. Writing the edge
    anyway made "reminiscent of the Fortinet SSL-VPN bug" enough to ground a
    FortiGate action on an Ivanti event, because `actions._linked_entity_ids` reads
    edges and the mention's role never reached it. The mention itself is not lost:
    `article_entities` keeps it, and a fact that names the entity carries its
    identity into the ledger.
    """
    if entity.role not in IDENTITY_ROLES:
        return None

    if entity.role == "victim":
        return VICTIM_RELATIONSHIP

    return RELATIONSHIP_BY_TYPE[entity.entity_type]


def _resolve_one_entity(
    con: sqlite3.Connection,
    entity: extract.ExtractedEntity,
    *,
    article: dict,
    run_id: int | None,
    now: datetime,
    generic_names: frozenset[str],
    vendor_id: int | None,
) -> int | None:
    try:
        resolution = entities.resolve(
            con,
            name=entity.name,
            entity_type=entity.entity_type,
            article_id=article["id"],
            run_id=run_id,
            now=now,
            vendor_id=vendor_id,
            generic_names=generic_names,
        )
    except entities.EntityError as exc:
        log.warning("Dropping mention %r: %s", entity.name, exc)

        return None

    entities.record_mention(
        con,
        article_id=article["id"],
        entity_id=resolution.entity_id,
        role=entity.role,
        mention_text=entity.mention_text,
        evidence=entity.evidence,
        confidence=None,
        method=resolution.method,
        run_id=run_id,
        now=now,
    )
    entities.promote(con, resolution.entity_id, now)

    return resolution.entity_id


def _resolve_entities(
    con: sqlite3.Connection,
    *,
    article: dict,
    extraction: extract.Extraction,
    run_id: int | None,
    now: datetime,
    cfg: dict,
) -> list[tuple[extract.ExtractedEntity, int]]:
    """Place every mention on an entity, vendors first so a product can be qualified.

    A product name means nothing without its vendor — two vendors both ship an
    "Access" — so when the article names exactly one vendor the product is resolved
    inside it. Two vendors leave it ambiguous, and an ambiguous qualification would
    weld one vendor's product onto another's.
    """
    generic_names = _generic_names(cfg)
    vendors = [e for e in extraction.entities if e.entity_type == "vendor"]
    others = [e for e in extraction.entities if e.entity_type != "vendor"]
    resolved = []

    for entity in vendors:
        entity_id = _resolve_one_entity(
            con,
            entity,
            article=article,
            run_id=run_id,
            now=now,
            generic_names=generic_names,
            vendor_id=None,
        )

        if entity_id is not None:
            resolved.append((entity, entity_id))

    named = {entity_id for _, entity_id in resolved}
    only_vendor = next(iter(named)) if len(named) == 1 else None

    # Only a product is qualified by a vendor; entities.resolve ignores the argument
    # for every other type, so this says what is meant rather than what is needed.
    for entity in others:
        entity_id = _resolve_one_entity(
            con,
            entity,
            article=article,
            run_id=run_id,
            now=now,
            generic_names=generic_names,
            vendor_id=only_vendor if entity.entity_type == "product" else None,
        )

        if entity_id is not None:
            resolved.append((entity, entity_id))

    return resolved


def _link_entities(
    con: sqlite3.Connection, *, event_id: int, resolved, now: datetime
) -> None:
    for entity, entity_id in resolved:
        rel_type = _rel_type(entity)

        if rel_type is None:
            log.info(
                "Not linking %r to event %s: role %r asserts nothing about it",
                entity.name,
                event_id,
                entity.role,
            )

            continue

        entities.upsert_relationship(
            con,
            src_id=event_id,
            dst_id=entity_id,
            rel_type=rel_type,
            now=now,
            evidence=entity.evidence,
        )


@dataclass(frozen=True)
class _Named:
    """One entity of this article, under the canonical name a fact value takes."""

    entity_id: int
    canonical_name: str


def _alias_keys(con: sqlite3.Connection, entity_id: int) -> list[str]:
    ids = store.merged_entity_ids(con, entity_id)
    rows = con.execute(
        "SELECT alias_norm FROM entity_aliases"
        f" WHERE entity_id IN ({', '.join('?' * len(ids))})"  # nosec B608
        " AND status = 'confirmed'",
        ids,
    ).fetchall()

    return [row["alias_norm"] for row in rows]


def _identity_keys(
    con: sqlite3.Connection, entity: extract.ExtractedEntity, row: dict
) -> set[str]:
    """Every normalised name this entity answers to for the length of one article.

    The name this article used counts alongside the canonical one: a product stored
    as "Fortinet FortiOS" is what an article saying "FortiOS" just resolved to, so a
    fact value saying "FortiOS" names it too. Only *confirmed* aliases are read —
    a provisional alias asserts nothing the resolution ladder honours either.
    """
    return {
        naming.name_norm(entity.name),
        naming.name_norm(row["canonical_name"]),
        *_alias_keys(con, row["entity_id"]),
    }


def _entity_slots(con: sqlite3.Connection, resolved):
    """Each (entity type, normalised name) slot one of this article's entities fills."""
    for entity, entity_id in resolved:
        row = entities.entity_row(con, entity_id)
        named = _Named(row["entity_id"], row["canonical_name"])

        for key in _identity_keys(con, entity, row):
            yield (row["entity_type"], key), named


def _fact_entity_index(
    con: sqlite3.Connection, resolved
) -> dict[tuple[str, str], _Named]:
    """Index this article's own entities by type and normalised name.

    Only this article's entities are in it. A fact value is looser than a mention —
    "more than six million customers of the telecom provider" is a value, not a name
    — so a value that misses stays free text and mints nothing: an entity minted from
    fact text would be junk that then acts as a merge magnet.

    A key two of the article's entities answer to is dropped rather than resolved to
    one of them. The ladder refuses to create that state, but a database repaired by
    hand can hold it, and picking either would be a coin-flip merge (commitment 3).
    """
    index: dict[tuple[str, str], _Named] = {}
    contested = set()

    for slot, named in _entity_slots(con, resolved):
        if index.get(slot, named).entity_id != named.entity_id:
            contested.add(slot)

        index[slot] = named

    for slot in contested:
        log.warning(
            "Name %r is claimed by two %ss; linking no fact to either", slot[1], slot[0]
        )
        index.pop(slot)

    return index


def _asserted_fact(
    claim: extract.ExtractedFact, index: dict[tuple[str, str], _Named]
) -> events.AssertedFact:
    """One claim in the ledger's shape, carrying the entity its value names.

    A hit rewrites the value to the entity's canonical name, which is what makes
    UNIQUE(event_id, fact_key, fact_value) and Gate 1's set difference work on
    identity rather than spelling — with no change to novelty.py, which stays a pure
    comparison over strings. The article's own wording is not lost: the span beside
    the row still quotes it verbatim.

    A key naming no entity answers None to `entity_type_of`, and no slot in the index
    carries a None type, so such a claim misses without needing a guard of its own.
    """
    found = index.get(
        (extract.entity_type_of(claim.key), naming.name_norm(claim.value))
    )

    if found is None:
        return events.AssertedFact(
            novelty.Fact(claim.key, claim.value, claim.numeric), claim.evidence
        )

    return events.AssertedFact(
        novelty.Fact(claim.key, found.canonical_name, claim.numeric),
        claim.evidence,
        entity_id=found.entity_id,
    )


def _asserted_facts(
    con: sqlite3.Connection, extraction: extract.Extraction, resolved
) -> list[events.AssertedFact]:
    """Carry each verified claim into the ledger's shape, span, identity and all.

    `extract.verify` has already proved every span occurs in the article, so this is
    the last place it could be dropped — and a ledger row with no span records that
    something was believed without recording why.
    """
    index = _fact_entity_index(con, resolved)

    return [_asserted_fact(claim, index) for claim in extraction.facts]


def _asserts_anything_new(
    con: sqlite3.Connection, event_id: int, facts: list[events.AssertedFact]
) -> bool:
    """Gate 1's verdict on the batch, asked before the entry that reports it exists.

    events.record_facts is still the only writer; this only asks, so the timeline
    entry can carry the materiality the ledger is about to justify. Gate 1 sees the
    bare claim: a span is provenance and no part of whether a fact is new.
    """
    in_force = events.existing_facts(con, event_id)

    return any(novelty.is_novel(asserted.fact, in_force)[0] for asserted in facts)


def _entry_evidence(extraction: extract.Extraction) -> str | None:
    for claim in [*extraction.facts, *extraction.entities]:
        return claim.evidence

    return None


def resolve_article(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    article: dict,
    extraction: extract.Extraction | None,
    run_id: int | None,
    now: datetime,
    cfg: dict,
    usage: llm.UsageTracker | None = None,
    budget: Budget | None = None,
) -> int | None:
    """Place one article on an event, returning that event's id.

    None means there was nothing to place: an extraction the model never produced.
    """
    outcome = _resolve(
        con,
        client,
        article=article,
        extraction=extraction,
        run_id=run_id,
        now=now,
        cfg=cfg,
        usage=usage,
        budget=budget if budget is not None else Budget(limit=_budget_limit(cfg)),
    )

    return None if outcome is None else outcome.event_id


def _resolve(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    article: dict,
    extraction: extract.Extraction | None,
    run_id: int | None,
    now: datetime,
    cfg: dict,
    usage: llm.UsageTracker | None,
    budget: Budget,
) -> _Outcome | None:
    if extraction is None:
        return None

    article_id = article["id"]
    _stored(con, article_id)
    resolved = _resolve_entities(
        con,
        article=article,
        extraction=extraction,
        run_id=run_id,
        now=now,
        cfg=cfg,
    )
    pool = candidates(
        con,
        article=article,
        extraction=extraction,
        entity_ids=identity_ids(resolved),
        kind=extraction.event_kind,
        now=now,
    )
    placement = _place(
        con,
        client,
        article=article,
        extraction=extraction,
        pool=pool,
        run_id=run_id,
        now=now,
        model=llm.deep_model(cfg),
        usage=usage,
        budget=budget,
    )
    facts = _asserted_facts(con, extraction, resolved)
    materiality = _materiality(con, placement, extraction, facts)
    entry_id = events.append(
        con,
        event_id=placement.event_id,
        article_id=article_id,
        occurred_at=article.get("published_at"),
        development_type=extraction.development_type,
        materiality=materiality,
        delta_summary=extraction.delta_summary,
        evidence=_entry_evidence(extraction),
        confidence=placement.confidence,
        run_id=run_id,
        now=now,
        suppress_reason=DUPLICATE_SUPPRESS_REASON if placement.duplicate else None,
    )
    verdicts = events.record_facts(
        con,
        event_id=placement.event_id,
        facts=facts,
        article_id=article_id,
        entry_id=entry_id,
        now=now,
    )
    _advance(
        con,
        event_id=placement.event_id,
        entry_id=entry_id,
        development_type=extraction.development_type,
        verdicts=verdicts,
        now=now,
    )
    _link_entities(con, event_id=placement.event_id, resolved=resolved, now=now)
    store.mark_resolved(con, article_id, now)

    return _Outcome(
        event_id=placement.event_id,
        created=placement.created,
        matched=placement.matched,
        duplicate=placement.duplicate,
        adjudicated=placement.adjudicated,
        facts_recorded=sum(1 for verdict in verdicts if verdict.novel),
        materiality=materiality,
    )


def _advance(
    con: sqlite3.Connection,
    *,
    event_id: int,
    entry_id: int | None,
    development_type: str,
    verdicts: list[events.FactVerdict],
    now: datetime,
) -> None:
    """Run the lifecycle state machine over the development just recorded.

    Without this call `events.apply_state` had no production caller at all: every
    event stayed in the state it was created in, `actions.close_for_event` could
    never fire because it is handed that state, and Gate 2's `closed` kind was
    unreachable in the live pipeline. An event the world had answered went on asking
    the reader to act until it expired unheard.

    Only the facts Gate 1 accepted are passed: `next_state` reads them to decide
    whether a development reopens a settled event, and a restated status the ledger
    already held is not a reopening.
    """
    before, after = events.apply_state(
        con,
        event_id=event_id,
        entry_id=entry_id,
        development_type=development_type,
        facts={
            verdict.fact.key: verdict.fact.value
            for verdict in verdicts
            if verdict.novel
        },
        now=now,
    )

    if after != before:
        log.info(
            "Event %s moved %s -> %s on a %s", event_id, before, after, development_type
        )


def _stored(con: sqlite3.Connection, article_id: str) -> None:
    """Refuse an article the database does not hold.

    Every row resolution writes carries a foreign key to the article, so resolving
    one that is not stored would create an event, then fail on the timeline entry
    that was supposed to justify it.
    """
    known = con.execute(
        "SELECT 1 FROM articles WHERE article_id = ?", (article_id,)
    ).fetchone()

    if known is None:
        raise LookupError(f"article {article_id!r} is not stored")


def _materiality(
    con: sqlite3.Connection,
    placement: _Placement,
    extraction: extract.Extraction,
    facts: list[events.AssertedFact],
) -> str:
    if placement.duplicate:
        return "duplicate"

    return extract.materiality_of(
        extraction.development_type,
        _asserts_anything_new(con, placement.event_id, facts),
    )


def _one(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    article: dict,
    run_id: int | None,
    now: datetime,
    cfg: dict,
    usage: llm.UsageTracker | None,
    budget: Budget,
) -> _Outcome | None:
    try:
        extraction = extract.extract(
            client, article, model=llm.fast_model(cfg), usage=usage
        )

        if extraction is None:
            log.warning("No usable extraction for article %s", article.get("id"))

            return None

        outcome = _resolve(
            con,
            client,
            article=article,
            extraction=extraction,
            run_id=run_id,
            now=now,
            cfg=cfg,
            usage=usage,
            budget=budget,
        )
        store.mark_extracted(con, article["id"], now)

        return outcome
    except Exception:  # one article must never cost the rest of the batch
        log.exception("Could not resolve article %s", article.get("id"))
        con.rollback()

        return None


def _moved(stats: ResolveStats, outcome: _Outcome) -> tuple[int, ...]:
    """The changed events after this outcome, in the order they first moved.

    An event moved when it was created or when the article said something material
    about it. An absorbed development adds a line to the timeline and nothing to the
    ledger the actions are derived from, and a duplicate adds neither: paying Opus
    to re-read either would buy the actions the event already has.
    """
    if not (outcome.created or outcome.materiality == "material"):
        return stats.changed_event_ids

    if outcome.event_id in stats.changed_event_ids:
        return stats.changed_event_ids

    return (*stats.changed_event_ids, outcome.event_id)


def _tally(stats: ResolveStats, outcome: _Outcome) -> ResolveStats:
    return replace(
        stats,
        events_created=stats.events_created + int(outcome.created),
        matched=stats.matched + int(outcome.matched),
        duplicates=stats.duplicates + int(outcome.duplicate),
        adjudicated=stats.adjudicated + int(outcome.adjudicated),
        facts_recorded=stats.facts_recorded + outcome.facts_recorded,
        changed_event_ids=_moved(stats, outcome),
    )


def run(
    con: sqlite3.Connection,
    client: anthropic.Anthropic,
    *,
    articles: list[dict],
    run_id: int | None,
    now: datetime,
    cfg: dict,
    usage: llm.UsageTracker | None = None,
) -> ResolveStats:
    """Extract and place every article in the batch, sharing one adjudication budget.

    One article's failure is counted and stepped over: a single malformed feed item
    must never cost the digest the rest of the run.
    """
    budget = Budget(limit=_budget_limit(cfg))
    stats = ResolveStats()

    for article in articles:
        stats = replace(stats, articles=stats.articles + 1)
        outcome = _one(
            con,
            client,
            article=article,
            run_id=run_id,
            now=now,
            cfg=cfg,
            usage=usage,
            budget=budget,
        )

        if outcome is None:
            stats = replace(stats, failed=stats.failed + 1)

            continue

        stats = _tally(stats, outcome)

    return stats
