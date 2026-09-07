"""Owns the digest database: connections, schema version and migrations."""

import json
import os
import sqlite3
from collections.abc import Callable
from datetime import datetime, timedelta, timezone

import naming

SCHEMA_VERSION = 2

_LEGACY_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS seen_articles (
        article_id TEXT PRIMARY KEY,
        seen_at    TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS sent_articles (
        article_id TEXT,
        title      TEXT,
        url        TEXT,
        source     TEXT,
        category   TEXT,
        summary    TEXT,
        reason     TEXT,
        sent_at    TEXT
    )
    """,
)

_SCHEMA_V2 = (
    """
    CREATE TABLE runs (
        run_id INTEGER PRIMARY KEY,
        started_at TEXT NOT NULL, finished_at TEXT,
        outcome TEXT, emitted INTEGER NOT NULL DEFAULT 0, email_sent_at TEXT,
        articles_fetched INTEGER NOT NULL DEFAULT 0,
        articles_new INTEGER NOT NULL DEFAULT 0,
        articles_extracted INTEGER NOT NULL DEFAULT 0,
        events_created INTEGER NOT NULL DEFAULT 0,
        actions_changed INTEGER NOT NULL DEFAULT 0,
        llm_calls INTEGER NOT NULL DEFAULT 0,
        input_tokens INTEGER NOT NULL DEFAULT 0,
        output_tokens INTEGER NOT NULL DEFAULT 0,
        error TEXT,
        CHECK (outcome IS NULL OR outcome IN ('ok','partial','failed'))
    )
    """,
    """
    CREATE TABLE articles (
        article_id TEXT PRIMARY KEY,
        url TEXT NOT NULL, url_norm TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT '', title_norm TEXT NOT NULL DEFAULT '',
        source TEXT NOT NULL DEFAULT '', category TEXT NOT NULL DEFAULT '',
        published_raw TEXT, published_at TEXT,
        content_hash TEXT,
        first_seen_at TEXT NOT NULL,
        first_run_id INTEGER REFERENCES runs(run_id),
        snippet TEXT, body TEXT, body_fetched_at TEXT, body_pruned_at TEXT,
        relevant INTEGER, reason TEXT, summary TEXT,
        extracted_at TEXT, resolved_at TEXT, sent_at TEXT,
        CHECK (relevant IS NULL OR relevant IN (0,1))
    )
    """,
    "CREATE INDEX ix_articles_url_norm ON articles(url_norm)",
    "CREATE INDEX ix_articles_first_seen ON articles(first_seen_at)",
    "CREATE INDEX ix_articles_content_hash ON articles(content_hash)",
    """
    CREATE INDEX ix_articles_unextracted ON articles(extracted_at)
        WHERE extracted_at IS NULL
    """,
    """
    CREATE INDEX ix_articles_prunable ON articles(first_seen_at)
        WHERE body IS NOT NULL
    """,
    """
    CREATE VIRTUAL TABLE articles_fts USING fts5(
        title, snippet, content='articles', content_rowid='rowid',
        tokenize='porter unicode61 remove_diacritics 2')
    """,
    """
    CREATE TRIGGER articles_ai AFTER INSERT ON articles BEGIN
        INSERT INTO articles_fts (rowid, title, snippet)
        VALUES (new.rowid, new.title, new.snippet);
    END
    """,
    """
    CREATE TRIGGER articles_ad AFTER DELETE ON articles BEGIN
        INSERT INTO articles_fts (articles_fts, rowid, title, snippet)
        VALUES ('delete', old.rowid, old.title, old.snippet);
    END
    """,
    """
    CREATE TRIGGER articles_au AFTER UPDATE OF title, snippet ON articles BEGIN
        INSERT INTO articles_fts (articles_fts, rowid, title, snippet)
        VALUES ('delete', old.rowid, old.title, old.snippet);
        INSERT INTO articles_fts (rowid, title, snippet)
        VALUES (new.rowid, new.title, new.snippet);
    END
    """,
    """
    CREATE TABLE entities (
        entity_id INTEGER PRIMARY KEY,
        entity_type TEXT NOT NULL, canonical_name TEXT NOT NULL, name_norm TEXT,
        status TEXT NOT NULL DEFAULT 'provisional',
        mention_count INTEGER NOT NULL DEFAULT 0,
        source_count INTEGER NOT NULL DEFAULT 0,
        is_generic INTEGER NOT NULL DEFAULT 0,
        narrative TEXT, narrative_facts_hash TEXT,
        first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
        merged_into INTEGER REFERENCES entities(entity_id), merged_at TEXT, notes TEXT,
        CHECK (entity_type IN ('event','actor','vulnerability','vendor','product')),
        CHECK (status IN ('provisional','confirmed','rejected','merged'))
    )
    """,
    """
    CREATE UNIQUE INDEX ux_entities_type_norm ON entities(entity_type, name_norm)
        WHERE name_norm IS NOT NULL
    """,
    "CREATE INDEX ix_entities_type_status ON entities(entity_type, status)",
    """
    CREATE TABLE entity_aliases (
        alias_id INTEGER PRIMARY KEY,
        entity_id INTEGER NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        alias TEXT NOT NULL, alias_norm TEXT NOT NULL,
        provenance TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'provisional',
        confidence REAL, evidence TEXT, created_at TEXT NOT NULL, confirmed_at TEXT,
        CHECK (provenance IN ('config','llm','derived','manual')),
        CHECK (status IN ('provisional','confirmed','rejected'))
    )
    """,
    "CREATE UNIQUE INDEX ux_alias_norm_entity ON entity_aliases(alias_norm, entity_id)",
    "CREATE INDEX ix_alias_norm ON entity_aliases(alias_norm, status)",
    """
    CREATE TABLE actors (
        entity_id INTEGER PRIMARY KEY REFERENCES entities(entity_id) ON DELETE CASCADE,
        actor_type TEXT, attributed_country TEXT, motivation TEXT,
        CHECK (actor_type IS NULL OR actor_type IN
            ('state','apt','ransomware','criminal','hacktivist','insider',
             'researcher','unknown'))
    )
    """,
    """
    CREATE TABLE vulnerabilities (
        entity_id INTEGER PRIMARY KEY REFERENCES entities(entity_id) ON DELETE CASCADE,
        cve_id TEXT UNIQUE, cvss_base REAL, cvss_severity TEXT, epss_score REAL,
        kev_listed INTEGER NOT NULL DEFAULT 0, kev_listed_at TEXT,
        exploitation_status TEXT NOT NULL DEFAULT 'unknown',
        patch_status TEXT NOT NULL DEFAULT 'unknown',
        disclosed_at TEXT, description TEXT,
        CHECK (exploitation_status IN
            ('unknown','theoretical','poc_public','exploited_in_wild',
             'mass_exploitation')),
        CHECK (patch_status IN
            ('unknown','no_patch','workaround_only','patch_available',
             'patch_incomplete','eol'))
    )
    """,
    """
    CREATE TABLE vendors (
        entity_id INTEGER PRIMARY KEY REFERENCES entities(entity_id) ON DELETE CASCADE,
        sector TEXT, country TEXT, homepage TEXT
    )
    """,
    """
    CREATE TABLE products (
        entity_id INTEGER PRIMARY KEY REFERENCES entities(entity_id) ON DELETE CASCADE,
        vendor_id INTEGER REFERENCES entities(entity_id), product_kind TEXT
    )
    """,
    """
    CREATE TABLE events (
        event_id INTEGER PRIMARY KEY REFERENCES entities(entity_id) ON DELETE CASCADE,
        title TEXT NOT NULL, kind TEXT NOT NULL,
        state TEXT NOT NULL DEFAULT 'emerging',
        severity TEXT NOT NULL DEFAULT 'unknown',
        reader_relevance TEXT,
        created_at TEXT NOT NULL, first_activity_at TEXT NOT NULL,
        last_activity_at TEXT NOT NULL,
        last_material_at TEXT, last_emitted_at TEXT, dormant_since TEXT,
        closed_at TEXT,
        article_count INTEGER NOT NULL DEFAULT 0,
        material_count INTEGER NOT NULL DEFAULT 0,
        emit_count INTEGER NOT NULL DEFAULT 0,
        source_count INTEGER NOT NULL DEFAULT 0,
        created_run_id INTEGER REFERENCES runs(run_id), creation_confidence REAL,
        CHECK (kind IN ('vulnerability','exploitation_campaign','breach','ransomware',
                        'outage','regulatory','legal','geopolitical','research',
                        'product_release','corporate','other')),
        CHECK (state IN ('emerging','developing','confirmed','mitigated','resolved',
                         'dormant','archived','disputed','retracted','merged')),
        CHECK (severity IN ('unknown','info','low','medium','high','critical'))
    )
    """,
    "CREATE INDEX ix_events_state_activity ON events(state, last_activity_at)",
    """
    CREATE TABLE event_timeline (
        entry_id INTEGER PRIMARY KEY,
        event_id INTEGER NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
        article_id TEXT REFERENCES articles(article_id),
        occurred_at TEXT NOT NULL, development_type TEXT NOT NULL,
        materiality TEXT NOT NULL,
        suppress_reason TEXT, delta_summary TEXT NOT NULL DEFAULT '', evidence TEXT,
        confidence REAL, state_before TEXT, state_after TEXT,
        created_at TEXT NOT NULL, emitted_at TEXT,
        run_id INTEGER REFERENCES runs(run_id),
        UNIQUE(event_id, article_id),
        CHECK (materiality IN ('material','absorbed','duplicate')),
        CHECK (development_type IN ('initial_report','state_transition',
            'exploitation_status_change','patch_or_mitigation','official_advisory',
            'actor_attribution','new_affected_party','scale_change','regulatory_action',
            'legal_action','official_confirmation','technical_detail','reader_context',
            'analysis','roundup','syndicated_duplicate','minor_update','correction'))
    )
    """,
    "CREATE INDEX ix_timeline_event ON event_timeline(event_id, occurred_at DESC)",
    """
    CREATE TABLE event_facts (
        fact_id INTEGER PRIMARY KEY,
        event_id INTEGER NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
        fact_key TEXT NOT NULL, fact_value TEXT NOT NULL, numeric_value REAL,
        entity_id INTEGER REFERENCES entities(entity_id),
        first_article_id TEXT REFERENCES articles(article_id),
        first_entry_id INTEGER REFERENCES event_timeline(entry_id),
        first_seen_at TEXT NOT NULL,
        superseded_at TEXT, superseded_by INTEGER REFERENCES event_facts(fact_id),
        evidence TEXT,
        UNIQUE(event_id, fact_key, fact_value)
    )
    """,
    """
    CREATE INDEX ix_facts_event_key ON event_facts(event_id, fact_key)
        WHERE superseded_at IS NULL
    """,
    """
    CREATE TABLE relationships (
        rel_id INTEGER PRIMARY KEY,
        src_id INTEGER NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        dst_id INTEGER NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        rel_type TEXT NOT NULL, confidence REAL NOT NULL DEFAULT 1.0,
        provenance TEXT NOT NULL DEFAULT 'llm',
        first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL,
        mention_count INTEGER NOT NULL DEFAULT 1, evidence TEXT, retracted_at TEXT,
        UNIQUE(src_id, dst_id, rel_type), CHECK (src_id <> dst_id),
        CHECK (rel_type IN ('event_involves_vuln','event_attributed_to',
            'event_affects_vendor','event_affects_product','event_victim',
            'vuln_affects_product','product_of_vendor','actor_uses_vuln',
            'actor_related_to','event_supersedes','possible_duplicate_of',
            'possible_alias_of'))
    )
    """,
    "CREATE INDEX ix_rel_src ON relationships(src_id, rel_type)",
    "CREATE INDEX ix_rel_dst ON relationships(dst_id, rel_type)",
    """
    CREATE TABLE article_entities (
        article_id TEXT NOT NULL REFERENCES articles(article_id) ON DELETE CASCADE,
        entity_id INTEGER NOT NULL REFERENCES entities(entity_id) ON DELETE CASCADE,
        role TEXT NOT NULL, mention_text TEXT NOT NULL, evidence TEXT, confidence REAL,
        method TEXT NOT NULL, run_id INTEGER REFERENCES runs(run_id),
        created_at TEXT NOT NULL,
        PRIMARY KEY (article_id, entity_id, role)
    )
    """,
    """
    CREATE TABLE actions (
        action_id INTEGER PRIMARY KEY,
        event_id INTEGER REFERENCES events(event_id) ON DELETE CASCADE,
        condition TEXT NOT NULL DEFAULT '', text TEXT NOT NULL,
        verification TEXT, why TEXT,
        fingerprint TEXT NOT NULL, action_class TEXT NOT NULL,
        urgency TEXT NOT NULL DEFAULT 'watch', state TEXT NOT NULL DEFAULT 'open',
        condition_entity_id INTEGER REFERENCES entities(entity_id),
        source_article_id TEXT REFERENCES articles(article_id),
        created_at TEXT NOT NULL, expires_at TEXT NOT NULL,
        first_emitted_at TEXT, last_emitted_at TEXT,
        emit_count INTEGER NOT NULL DEFAULT 0, next_surface_at TEXT,
        superseded_by INTEGER REFERENCES actions(action_id),
        closed_at TEXT, close_reason TEXT,
        CHECK (state IN ('open','snoozed','superseded','completed','expired',
                         'dismissed')),
        CHECK (urgency IN ('watch','this_month','this_week','now')),
        CHECK (action_class IN ('patch','mitigate','monitor','inventory','verify',
                                'policy','inform','assess'))
    )
    """,
    "CREATE UNIQUE INDEX ux_actions_fp ON actions(COALESCE(event_id,-1), fingerprint)",
    """
    CREATE INDEX ix_actions_open ON actions(state, next_surface_at)
        WHERE state IN ('open','snoozed')
    """,
    """
    CREATE TABLE decision_log (
        decision_id INTEGER PRIMARY KEY,
        run_id INTEGER REFERENCES runs(run_id), created_at TEXT NOT NULL,
        actor TEXT NOT NULL DEFAULT 'system', scope TEXT NOT NULL,
        article_id TEXT REFERENCES articles(article_id), mention_text TEXT,
        entity_type TEXT,
        candidates TEXT NOT NULL DEFAULT '[]',
        chosen_id INTEGER, created_id INTEGER,
        decision TEXT NOT NULL, method TEXT NOT NULL,
        confidence REAL, threshold REAL, reasoning TEXT,
        evidence TEXT, evidence_verified INTEGER, model TEXT, prompt_hash TEXT,
        CHECK (actor IN ('system','manual')),
        CHECK (decision IN ('match','new','uncertain_split','abstain','merge',
                            'reject')),
        CHECK (scope IN ('entity','event','alias','event_merge'))
    )
    """,
    "CREATE INDEX ix_decision_run ON decision_log(run_id, scope)",
    """
    CREATE TABLE daily_metrics (
        day TEXT NOT NULL, category TEXT NOT NULL,
        articles_fetched INTEGER NOT NULL DEFAULT 0,
        articles_new INTEGER NOT NULL DEFAULT 0,
        articles_relevant INTEGER NOT NULL DEFAULT 0,
        events_created INTEGER NOT NULL DEFAULT 0,
        developments_material INTEGER NOT NULL DEFAULT 0,
        actions_opened INTEGER NOT NULL DEFAULT 0,
        actions_escalated INTEGER NOT NULL DEFAULT 0,
        actions_closed INTEGER NOT NULL DEFAULT 0,
        actions_open_total INTEGER NOT NULL DEFAULT 0,
        computed_at TEXT NOT NULL,
        PRIMARY KEY (day, category)
    )
    """,
)


def connect(path) -> sqlite3.Connection:
    """Open the digest database with the pragmas the schema relies on.

    A path that is not a database only says so when the first page is read, which
    is the journal pragma. The handle is closed before that reaches the caller:
    a connection nobody holds is one the interpreter finalises whenever it likes,
    warning about it in the middle of unrelated work.
    """
    con = sqlite3.connect(path)

    try:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys = ON")
        con.execute("PRAGMA journal_mode = WAL")
    except Exception:
        con.close()

        raise

    return con


def _user_version(con: sqlite3.Connection) -> int:
    return con.execute("PRAGMA user_version").fetchone()[0]


def _checked_version(version) -> int:
    if type(version) is not int:
        raise TypeError(f"schema version must be an int, got {version!r}")

    return version


def _set_user_version(con: sqlite3.Connection, version) -> None:
    con.execute(f"PRAGMA user_version = {_checked_version(version):d}")


def _backup(con: sqlite3.Connection, backup_path: str) -> None:
    if os.path.exists(backup_path):
        raise FileExistsError(f"backup already exists: {backup_path}")

    con.commit()
    con.execute("VACUUM INTO ?", (backup_path,))


def _apply(con: sqlite3.Connection, target, migration) -> None:
    con.execute("BEGIN")
    try:
        migration(con)
        _set_user_version(con, target)
    except Exception:
        con.rollback()
        raise

    con.commit()


def _migrate_0_to_1(con: sqlite3.Connection) -> None:
    for statement in _LEGACY_SCHEMA:
        con.execute(statement)


def _sent_article_row(
    article_id, title, url, source, category, summary, reason, sent_at
):
    url = url or article_id
    title = title or ""

    return (
        article_id,
        url,
        naming.url_norm(url),
        title,
        naming.title_norm(title),
        source or "",
        category or "",
        summary,
        reason,
        naming.content_hash(title, "") if title else None,
        sent_at or "",
        sent_at,
    )


def _backfill_sent(con: sqlite3.Connection) -> None:
    rows = con.execute(
        "SELECT article_id, title, url, source, category, summary, reason,"
        " MAX(sent_at) AS sent_at FROM sent_articles GROUP BY article_id"
    ).fetchall()

    con.executemany(
        "INSERT OR IGNORE INTO articles (article_id, url, url_norm, title, title_norm,"
        " source, category, summary, reason, content_hash, first_seen_at, sent_at,"
        " relevant) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,1)",
        [_sent_article_row(*row) for row in rows],
    )


def _backfill_seen(con: sqlite3.Connection) -> None:
    rows = con.execute("SELECT article_id, seen_at FROM seen_articles").fetchall()

    con.executemany(
        "INSERT OR IGNORE INTO articles (article_id, url, url_norm, first_seen_at)"
        " VALUES (?,?,?,?)",
        [
            (article_id, article_id, naming.url_norm(article_id), seen_at)
            for article_id, seen_at in rows
        ],
    )


def _reconcile_first_seen(con: sqlite3.Connection) -> None:
    con.execute(
        "UPDATE articles SET first_seen_at = (SELECT MIN(s.seen_at,"
        " COALESCE(NULLIF(articles.first_seen_at, ''), s.seen_at))"
        " FROM seen_articles s"
        " WHERE s.article_id = articles.article_id)"
        " WHERE article_id IN (SELECT article_id FROM seen_articles)"
    )


def _seed_daily_metrics(con: sqlite3.Connection, now: str) -> None:
    """Seed the rollup from the legacy send log, aggregate row included.

    The '*' row is what `stats.history` reads by default, and seeding only the
    per-category rows left every one of those days invisible to the baseline: a
    database with a month of history reported `insufficient_history` for a
    fortnight, which is the one verdict that silences the comparison entirely.
    """
    con.execute(
        "INSERT INTO daily_metrics (day, category, articles_relevant, computed_at)"
        " SELECT substr(sent_at, 1, 10), COALESCE(category, ''),"
        " COUNT(DISTINCT article_id), ? FROM sent_articles"
        " WHERE sent_at IS NOT NULL"
        " GROUP BY substr(sent_at, 1, 10), COALESCE(category, '')",
        (now,),
    )
    con.execute(
        "INSERT INTO daily_metrics (day, category, articles_relevant, computed_at)"
        " SELECT day, '*', SUM(articles_relevant), ? FROM daily_metrics"
        " WHERE category <> '*' GROUP BY day",
        (now,),
    )


def _migrate_1_to_2(con: sqlite3.Connection) -> None:
    for statement in _SCHEMA_V2:
        con.execute(statement)

    _backfill_sent(con)
    _backfill_seen(con)
    _reconcile_first_seen(con)
    _seed_daily_metrics(con, datetime.now(timezone.utc).isoformat())


MIGRATIONS: list[tuple[int, Callable[[sqlite3.Connection], None]]] = [
    (1, _migrate_0_to_1),
    (2, _migrate_1_to_2),
]


def _pending_migrations(current: int) -> list[tuple[int, Callable]]:
    ordered = sorted(MIGRATIONS, key=lambda entry: _checked_version(entry[0]))

    return [entry for entry in ordered if entry[0] > current]


def migrate(con: sqlite3.Connection, backup_path: str | None = None) -> int:
    """Bring the database up to SCHEMA_VERSION, returning the version reached."""
    current = _user_version(con)

    if current >= SCHEMA_VERSION:
        return current

    pending = _pending_migrations(current)

    if backup_path is not None:
        _backup(con, backup_path)

    for target, migration in pending:
        _apply(con, target, migration)

    return _user_version(con)


class MergeCycleError(RuntimeError):
    """Raised when merged_into links loop or run deeper than the cap allows."""


_RUN_COUNTERS = (
    "emitted",
    "articles_fetched",
    "articles_new",
    "articles_extracted",
    "events_created",
    "actions_changed",
    "llm_calls",
    "input_tokens",
    "output_tokens",
    "error",
)

_ARTICLE_COLUMNS = (
    "url",
    "title",
    "source",
    "category",
    "published_raw",
    "published_at",
    "snippet",
    "body",
    "body_fetched_at",
    "relevant",
    "reason",
    "summary",
    "extracted_at",
    "resolved_at",
    "sent_at",
)

DEFAULT_PENDING_AGE = timedelta(days=2)

_MAX_SQL_VARIABLES = 900
MAX_MERGE_DEPTH = 8


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)

    return moment.astimezone(timezone.utc)


def _chunks(values: list, size: int = _MAX_SQL_VARIABLES):
    for start in range(0, len(values), size):
        yield values[start : start + size]


def start_run(con: sqlite3.Connection, now: datetime) -> int:
    """Open a run row and return its id."""
    cur = con.execute("INSERT INTO runs (started_at) VALUES (?)", (now.isoformat(),))
    con.commit()

    return cur.lastrowid


def finish_run(
    con: sqlite3.Connection,
    run_id: int,
    outcome: str,
    now: datetime,
    **counters,
) -> None:
    """Close a run row, recording its outcome and whichever counters are given."""
    unknown = sorted(set(counters) - set(_RUN_COUNTERS))
    if unknown:
        raise ValueError(f"unknown run counters: {unknown}")

    names = [name for name in _RUN_COUNTERS if name in counters]
    assignments = ", ".join(
        f"{name} = ?" for name in ["finished_at", "outcome", *names]
    )
    params = [now.isoformat(), outcome, *(counters[name] for name in names), run_id]

    con.execute(f"UPDATE runs SET {assignments} WHERE run_id = ?", params)  # nosec B608
    con.commit()


def last_emission(con: sqlite3.Connection) -> datetime | None:
    """Return when the digest was last emailed, or None if it never was."""
    sent_at = con.execute(
        "SELECT MAX(email_sent_at) FROM runs WHERE emitted = 1"
    ).fetchone()[0]

    if sent_at is None:
        return None

    return datetime.fromisoformat(sent_at)


def _emission_update(con: sqlite3.Connection, run_id: int, now: datetime) -> None:
    con.execute(
        "UPDATE runs SET emitted = 1, email_sent_at = ? WHERE run_id = ?",
        (now.isoformat(), run_id),
    )


def record_emission(con: sqlite3.Connection, run_id: int, now: datetime) -> None:
    """Mark a run as having emailed the digest at the given moment."""
    _emission_update(con, run_id, now)
    con.commit()


def record_delivery(
    con: sqlite3.Connection, run_id: int, article_ids, now: datetime
) -> None:
    """Record the emission and stamp the delivered articles in one transaction.

    Committed separately, an interruption between the two writes leaves a
    digest delivered and recorded while its articles stay pending, so the next
    run pays to compose and send the same digest again.
    """
    try:
        _emission_update(con, run_id, now)
        _sent_update(con, article_ids, now)
    except Exception:
        con.rollback()

        raise

    con.commit()


def _article_columns(article: dict, article_id: str) -> dict:
    columns = {name: article[name] for name in _ARTICLE_COLUMNS if name in article}
    columns["url"] = columns.get("url") or article_id
    columns["url_norm"] = naming.url_norm(columns["url"])

    if "title" in columns:
        columns["title"] = columns["title"] or ""
        columns["title_norm"] = naming.title_norm(columns["title"])
        columns["content_hash"] = naming.content_hash(
            columns["title"], columns.get("snippet") or ""
        )

    return columns


def upsert_article(
    con: sqlite3.Connection, article: dict, run_id: int | None, now: datetime
) -> bool:
    """Store an article, reporting True when the row was newly inserted."""
    article_id = article["id"]
    columns = _article_columns(article, article_id)
    known = con.execute(
        "SELECT 1 FROM articles WHERE article_id = ?", (article_id,)
    ).fetchone()

    if known is None:
        names = ["article_id", "first_seen_at", "first_run_id", *columns]
        placeholders = ", ".join("?" * len(names))
        con.execute(
            f"INSERT INTO articles ({', '.join(names)}) VALUES ({placeholders})",  # nosec B608
            [article_id, now.isoformat(), run_id, *columns.values()],
        )
    else:
        assignments = ", ".join(f"{name} = ?" for name in columns)
        con.execute(
            f"UPDATE articles SET {assignments} WHERE article_id = ?",  # nosec B608
            [*columns.values(), article_id],
        )

    con.commit()

    return known is None


def filter_unseen(con: sqlite3.Connection, articles: list[dict]) -> list[dict]:
    """Return the articles whose ids the database has not recorded yet."""
    ids = [article["id"] for article in articles]
    known = set()

    for chunk in _chunks(ids):
        placeholders = ", ".join("?" * len(chunk))
        known.update(
            row[0]
            for row in con.execute(
                f"SELECT article_id FROM articles WHERE article_id IN ({placeholders})",  # nosec B608
                chunk,
            )
        )

    return [article for article in articles if article["id"] not in known]


def _sent_update(con: sqlite3.Connection, article_ids, now: datetime) -> None:
    for chunk in _chunks(list(article_ids), _MAX_SQL_VARIABLES - 1):
        placeholders = ", ".join("?" * len(chunk))
        con.execute(
            f"UPDATE articles SET sent_at = ? WHERE article_id IN ({placeholders})",  # nosec B608
            [now.isoformat(), *chunk],
        )


def mark_sent(con: sqlite3.Connection, article_ids, now: datetime) -> None:
    """Stamp the given articles as included in the digest sent at that moment."""
    _sent_update(con, article_ids, now)
    con.commit()


_ARTICLE_VIEW = (
    "article_id, url, title, source, category, published_at, snippet,"
    " relevant, reason, summary"
)


def _article_view(row: sqlite3.Row) -> dict:
    return {
        "id": row["article_id"],
        "url": row["url"],
        "title": row["title"],
        "source": row["source"],
        "category": row["category"],
        "published_at": row["published_at"],
        "snippet": row["snippet"] or "",
        "relevant": row["relevant"],
        "reason": row["reason"] or "",
        "summary": row["summary"] or "",
    }


def _windowed(
    con: sqlite3.Connection,
    columns: str,
    unstamped: str,
    now: datetime,
    max_age: timedelta,
) -> list[sqlite3.Row]:
    return con.execute(
        f"SELECT {columns} FROM articles"  # nosec B608
        f" WHERE {unstamped} IS NULL AND first_seen_at >= ?"
        " ORDER BY first_seen_at, article_id",
        (_as_utc(now - max_age).isoformat(),),
    ).fetchall()


def pending_articles(
    con: sqlite3.Connection, now: datetime, max_age: timedelta = DEFAULT_PENDING_AGE
) -> list[dict]:
    """Return unsent articles first seen within the window, oldest first.

    `first_seen_at` is stored as a UTC ISO string and compared as text, so the
    cutoff is normalised to UTC before the query; a naive `now` is read as UTC.
    """
    rows = _windowed(con, _ARTICLE_VIEW, "sent_at", now, max_age)

    return [_article_view(row) for row in rows]


def articles_for_extraction(
    con: sqlite3.Connection, now: datetime, max_age: timedelta = DEFAULT_PENDING_AGE
) -> list[dict]:
    """Return articles inside the window that have not been extracted yet, oldest first.

    Extraction is independent of emission: an article the reader was already sent
    still needs parsing, and one that never cleared relevance may still be the
    first report of an event.

    `body_fetched_at` rides along because a caller fetching bodies needs to know
    which URLs were already tried: an empty body and an untried URL look alike.
    """
    rows = _windowed(
        con, f"{_ARTICLE_VIEW}, body, body_fetched_at", "extracted_at", now, max_age
    )

    return [
        {
            **_article_view(row),
            "body": row["body"] or "",
            "body_fetched_at": row["body_fetched_at"],
        }
        for row in rows
    ]


def mark_extracted(con: sqlite3.Connection, article_id: str, now: datetime) -> None:
    """Record that the article has been parsed into entities and facts."""
    con.execute(
        "UPDATE articles SET extracted_at = ? WHERE article_id = ?",
        (now.isoformat(), article_id),
    )
    con.commit()


def mark_resolved(con: sqlite3.Connection, article_id: str, now: datetime) -> None:
    """Record that the article's mentions have been resolved to entities."""
    con.execute(
        "UPDATE articles SET resolved_at = ? WHERE article_id = ?",
        (now.isoformat(), article_id),
    )
    con.commit()


def prune_bodies(con: sqlite3.Connection, now: datetime, days: int = 30) -> int:
    """Drop stored body and snippet text past the retention window, keeping citations."""
    cutoff = (now - timedelta(days=days)).isoformat()
    cur = con.execute(
        "UPDATE articles SET body = NULL, snippet = NULL, body_pruned_at = ?"
        " WHERE body IS NOT NULL AND first_seen_at < ?",
        (now.isoformat(), cutoff),
    )
    con.commit()

    return cur.rowcount


def canonical_entity_id(con: sqlite3.Connection, entity_id: int) -> int:
    """Follow merged_into to the surviving entity, refusing loops and long chains."""
    visited = {entity_id}
    current = entity_id

    for _ in range(MAX_MERGE_DEPTH + 1):
        row = con.execute(
            "SELECT merged_into FROM entities WHERE entity_id = ?", (current,)
        ).fetchone()

        if row is None:
            raise LookupError(f"unknown entity {current}")

        if row[0] is None:
            return current

        if row[0] in visited:
            raise MergeCycleError(f"merge cycle at entity {row[0]}")

        visited.add(row[0])
        current = row[0]

    raise MergeCycleError(f"merge chain deeper than {MAX_MERGE_DEPTH} from {entity_id}")


_MERGED_SET = """
WITH RECURSIVE absorbed(entity_id) AS (
    SELECT ?
    UNION
    SELECT e.entity_id FROM entities e
    JOIN absorbed a ON e.merged_into = a.entity_id
)
SELECT entity_id FROM absorbed WHERE entity_id <> ? ORDER BY entity_id
"""


_DEEPEST_ABSORBED = """
WITH RECURSIVE below(entity_id, depth) AS (
    SELECT ?, 0
    UNION
    SELECT e.entity_id, b.depth + 1 FROM entities e
    JOIN below b ON e.merged_into = b.entity_id
    WHERE b.depth < ?
)
SELECT entity_id, depth FROM below ORDER BY depth DESC, entity_id LIMIT 1
"""


def deepest_absorbed(con: sqlite3.Connection, entity_id: int) -> tuple[int, int]:
    """The entity furthest below this one by `merged_into`, and how many hops away.

    The entity itself, at zero hops, when nothing was merged into it. The walk
    stops at `MAX_MERGE_DEPTH` because a caller only ever needs to know whether
    there is still room under the cap this module refuses to read past.
    """
    row = con.execute(_DEEPEST_ABSORBED, (entity_id, MAX_MERGE_DEPTH)).fetchone()

    return row[0], row[1]


def merged_entity_ids(con: sqlite3.Connection, entity_id: int) -> list[int]:
    """The surviving entity's id first, then every entity merged into it.

    A merge leaves the absorbed entity's own rows carrying its old id, so a reader
    that asks only about the survivor sees none of them. This is the id set such a
    reader must filter on, survivor first so a caller writing new rows can take the
    head of the list. An id the table does not hold is handed back on its own,
    matching `canonical_entity_id`'s refusal to invent identities.
    """
    known = con.execute(
        "SELECT 1 FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()

    if known is None:
        return [entity_id]

    canonical = canonical_entity_id(con, entity_id)
    absorbed = con.execute(_MERGED_SET, (canonical, canonical)).fetchall()

    return [canonical, *(row[0] for row in absorbed)]


DEFAULT_DECISION_LIMIT = 200
DEFAULT_TERM_SHARE = 0.20
DEFAULT_TERM_LIMIT = 8
DEFAULT_FTS_LIMIT = 50


def log_decision(
    con: sqlite3.Connection,
    *,
    run_id: int | None,
    now: datetime,
    scope: str,
    decision: str,
    method: str,
    article_id: str | None = None,
    mention_text: str | None = None,
    entity_type: str | None = None,
    candidates: list[dict] | None = None,
    chosen_id: int | None = None,
    created_id: int | None = None,
    confidence: float | None = None,
    threshold: float | None = None,
    reasoning: str | None = None,
    evidence: str | None = None,
    evidence_verified: int | None = None,
    model: str | None = None,
    prompt_hash: str | None = None,
    actor: str = "system",
) -> int:
    """Record one resolution decision and return its id."""
    cur = con.execute(
        "INSERT INTO decision_log (run_id, created_at, actor, scope, article_id,"
        " mention_text, entity_type, candidates, chosen_id, created_id, decision,"
        " method, confidence, threshold, reasoning, evidence, evidence_verified,"
        " model, prompt_hash)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (
            run_id,
            now.isoformat(),
            actor,
            scope,
            article_id,
            mention_text,
            entity_type,
            json.dumps(candidates if candidates is not None else []),
            chosen_id,
            created_id,
            decision,
            method,
            confidence,
            threshold,
            reasoning,
            evidence,
            evidence_verified,
            model,
            prompt_hash,
        ),
    )
    con.commit()

    return cur.lastrowid


def _decision_row(row: sqlite3.Row) -> dict:
    record = dict(row)
    record["candidates"] = json.loads(record["candidates"])

    return record


def decisions(
    con: sqlite3.Connection,
    *,
    since: datetime | None = None,
    scope: str | None = None,
    max_confidence: float | None = None,
    limit: int = DEFAULT_DECISION_LIMIT,
) -> list[dict]:
    """Read the log back, newest first, for kb.py audit.

    `max_confidence` is the audit query that matters: every match the system was
    not sure about. A decision that carries no confidence is not one of them.
    """
    clauses = []
    params: list = []

    if since is not None:
        clauses.append("created_at >= ?")
        params.append(_as_utc(since).isoformat())

    if scope is not None:
        clauses.append("scope = ?")
        params.append(scope)

    if max_confidence is not None:
        clauses.append("confidence <= ?")
        params.append(max_confidence)

    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    rows = con.execute(
        f"SELECT * FROM decision_log{where}"  # nosec B608
        " ORDER BY created_at DESC, decision_id DESC LIMIT ?",
        [*params, limit],
    ).fetchall()

    return [_decision_row(row) for row in rows]


def _fts_quote(term: str) -> str:
    escaped = term.replace('"', '""')

    return f'"{escaped}"'


def _term_hits(con: sqlite3.Connection, term: str, cutoff: str) -> int:
    return con.execute(
        "SELECT COUNT(*) FROM articles_fts"
        " JOIN articles a ON a.rowid = articles_fts.rowid"
        " WHERE articles_fts MATCH ? AND a.first_seen_at >= ?",
        (_fts_quote(term), cutoff),
    ).fetchone()[0]


def rare_terms(
    con: sqlite3.Connection,
    terms,
    since: datetime,
    *,
    max_share: float = DEFAULT_TERM_SHARE,
    limit: int = DEFAULT_TERM_LIMIT,
) -> list[str]:
    """Keep the terms rare enough to discriminate, rarest first.

    "security", "attack" and "researchers" match every event in the database; a
    term that common turns the FTS signal into noise. With no corpus there is no
    denominator and so no evidence, and nothing is kept.
    """
    cutoff = _as_utc(since).isoformat()
    corpus = con.execute(
        "SELECT COUNT(*) FROM articles WHERE first_seen_at >= ?", (cutoff,)
    ).fetchone()[0]

    if not corpus:
        return []

    counted = ((_term_hits(con, term, cutoff), term) for term in dict.fromkeys(terms))
    kept = sorted(pair for pair in counted if pair[0] / corpus <= max_share)

    return [term for _, term in kept[:limit]]


def _normalised(ranked: dict[str, float]) -> dict[str, float]:
    if not ranked:
        return {}

    best = min(ranked.values())
    worst = max(ranked.values())
    spread = worst - best

    # No spread means the query separated none of the rows it returned, which is the
    # ordinary case when exactly one row matched. Calling that a perfect match hands
    # an incidental keyword hit the full fts arm — enough on its own to clear
    # scoring.SHORTLIST_FLOOR — so it is scored as the evidence it is: none.
    if not spread:
        return {article_id: 0.0 for article_id in ranked}

    return {article_id: (worst - rank) / spread for article_id, rank in ranked.items()}


def fts_scores(
    con: sqlite3.Connection,
    terms,
    *,
    exclude_article_id: str | None = None,
    limit: int = DEFAULT_FTS_LIMIT,
) -> dict[str, float]:
    """Map article_id -> normalised 0..1 relevance for an OR query over the terms.

    bm25 scores are negative-better, so they are min-max inverted here: the best
    row is 1.0, which is what scoring.Signals.fts_score expects.
    """
    if not terms:
        return {}

    rows = con.execute(
        "SELECT a.article_id, bm25(articles_fts) AS bm25_score FROM articles_fts"
        " JOIN articles a ON a.rowid = articles_fts.rowid"
        " WHERE articles_fts MATCH ? AND a.article_id IS NOT ?"
        " ORDER BY bm25_score LIMIT ?",
        (
            " OR ".join(_fts_quote(term) for term in terms),
            exclude_article_id,
            limit,
        ),
    ).fetchall()

    return _normalised({row["article_id"]: row["bm25_score"] for row in rows})
