"""Tests for store.py — connection setup, schema versioning and migrations."""

import gc
import json
import os
import sqlite3
import tempfile
import unittest
import warnings
from datetime import date, datetime, timedelta, timezone
from unittest import mock

import naming
import scoring
import stats
import store

_LEGACY_SEEN_DDL = """
    CREATE TABLE seen_articles (
        article_id TEXT PRIMARY KEY,
        seen_at    TEXT NOT NULL
    )
"""

_LEGACY_SENT_DDL = """
    CREATE TABLE sent_articles (
        article_id TEXT,
        title      TEXT,
        url        TEXT,
        source     TEXT,
        category   TEXT,
        summary    TEXT,
        reason     TEXT,
        sent_at    TEXT
    )
"""


def _sent_row(
    article_id="https://example.com/one",
    title="Ransomware crew hits a hospital",
    url=None,
    source="Dark Reading",
    category="Security",
    summary="A summary.",
    reason="Because.",
    sent_at="2026-03-05T08:36:51.158231+00:00",
):
    return (
        article_id,
        title,
        article_id if url is None else url,
        source,
        category,
        summary,
        reason,
        sent_at,
    )


def _table_names(con):
    return {
        row[0]
        for row in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
    }


class _StoreTest(unittest.TestCase):

    def _connect(self, path=":memory:"):
        con = store.connect(path)
        self.addCleanup(con.close)

        return con

    def _legacy_db(self, seen=(), sent=()):
        con = self._connect()
        con.execute(_LEGACY_SEEN_DDL)
        con.execute(_LEGACY_SENT_DDL)
        con.executemany("INSERT INTO seen_articles VALUES (?, ?)", seen)
        con.executemany("INSERT INTO sent_articles VALUES (?,?,?,?,?,?,?,?)", sent)
        con.commit()

        return con

    def _ready_db(self):
        con = self._connect()
        store.migrate(con)

        return con

    def _migrated_legacy_db(self, seen=(), sent=()):
        con = self._legacy_db(seen=seen, sent=sent)
        store.migrate(con)

        return con


class TestConnect(_StoreTest):

    def test_rows_are_addressable_by_column_name(self):
        con = self._connect()
        con.execute("CREATE TABLE t (a, b)")
        con.execute("INSERT INTO t VALUES (1, 2)")

        row = con.execute("SELECT a, b FROM t").fetchone()

        self.assertEqual(row["b"], 2)

    def test_foreign_keys_are_enforced(self):
        con = self._connect()
        con.execute("CREATE TABLE parent (id INTEGER PRIMARY KEY)")
        con.execute("CREATE TABLE child (parent_id INTEGER REFERENCES parent(id))")

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("INSERT INTO child VALUES (99)")
            con.commit()

    def test_file_databases_use_write_ahead_logging(self):
        with tempfile.TemporaryDirectory() as tmp:
            con = self._connect(os.path.join(tmp, "s.db"))
            mode = con.execute("PRAGMA journal_mode").fetchone()[0]
            con.close()

        self.assertEqual(mode, "wal")

    def test_a_file_that_is_not_a_database_leaves_no_connection_behind(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "config.yaml")
            with open(path, "w", encoding="utf-8") as handle:
                handle.write("anthropic:\n  api_key: sk-not-a-database\n")

            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")

                with self.assertRaises(sqlite3.DatabaseError):
                    store.connect(path)

                gc.collect()

        self.assertEqual([str(warning.message) for warning in caught], [])


class TestMigrationInventory(_StoreTest):

    def test_targets_ascend_without_gaps_up_to_the_schema_version(self):
        targets = [target for target, _ in store.MIGRATIONS]

        self.assertEqual(targets, list(range(1, store.SCHEMA_VERSION + 1)))


class TestMigrate(_StoreTest):

    def test_fresh_database_reaches_the_current_schema_version(self):
        con = self._connect()

        self.assertEqual(store.migrate(con), store.SCHEMA_VERSION)
        self.assertEqual(
            con.execute("PRAGMA user_version").fetchone()[0], store.SCHEMA_VERSION
        )

    def test_a_second_migration_changes_nothing(self):
        con = self._connect()
        store.migrate(con)
        before = sorted(_table_names(con))

        self.assertEqual(store.migrate(con), store.SCHEMA_VERSION)
        self.assertEqual(sorted(_table_names(con)), before)

    def test_fresh_database_carries_the_legacy_tables_too(self):
        con = self._connect()
        store.migrate(con)

        self.assertIn("seen_articles", _table_names(con))
        self.assertIn("sent_articles", _table_names(con))

    def test_legacy_database_gains_the_new_tables(self):
        con = self._migrated_legacy_db(sent=[_sent_row()])

        self.assertTrue({"runs", "articles", "events", "actions"} <= _table_names(con))

    def test_legacy_tables_and_their_rows_survive(self):
        seen = [("https://example.com/seen", "2026-03-01T00:00:00+00:00")]
        sent = [_sent_row(), _sent_row(sent_at="2026-03-06T00:00:00+00:00")]
        con = self._migrated_legacy_db(seen=seen, sent=sent)

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM seen_articles").fetchone()[0], 1
        )
        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM sent_articles").fetchone()[0], 2
        )

    def test_backup_is_written_before_migrating(self):
        con = self._legacy_db(
            seen=[("https://example.com/a", "2026-03-01T00:00:00+00:00")]
        )

        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "backup.db")
            store.migrate(con, backup_path=backup)

            restored = sqlite3.connect(backup)
            tables = {
                row[0]
                for row in restored.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            rows = restored.execute("SELECT COUNT(*) FROM seen_articles").fetchone()[0]
            restored.close()

        self.assertEqual(rows, 1)
        self.assertNotIn("articles", tables)

    def test_backup_refuses_to_overwrite_an_existing_file(self):
        con = self._legacy_db()

        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "backup.db")
            with open(backup, "w", encoding="utf-8") as handle:
                handle.write("precious")

            with self.assertRaises(FileExistsError):
                store.migrate(con, backup_path=backup)

            with open(backup, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), "precious")

        self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], 0)

    def test_no_backup_is_taken_when_the_schema_is_already_current(self):
        con = self._connect()
        store.migrate(con)

        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "backup.db")
            store.migrate(con, backup_path=backup)

            self.assertFalse(os.path.exists(backup))

    def test_a_failing_migration_rolls_back_and_can_be_rerun(self):
        con = self._connect()

        def _boom(connection):
            connection.execute("CREATE TABLE half_built (a)")
            raise RuntimeError("crash")

        with mock.patch.object(store, "MIGRATIONS", [(1, _boom)]):
            with self.assertRaises(RuntimeError):
                store.migrate(con)

        self.assertNotIn("half_built", _table_names(con))
        self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], 0)
        self.assertEqual(store.migrate(con), store.SCHEMA_VERSION)

    def test_an_earlier_migration_survives_a_later_failure(self):
        con = self._connect()

        def _first(connection):
            connection.execute("CREATE TABLE step_one (a)")

        def _second(connection):
            connection.execute("CREATE TABLE step_two (a)")
            raise RuntimeError("crash")

        with mock.patch.object(store, "MIGRATIONS", [(1, _first), (2, _second)]):
            with self.assertRaises(RuntimeError):
                store.migrate(con)

        self.assertIn("step_one", _table_names(con))
        self.assertNotIn("step_two", _table_names(con))
        self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], 1)

    def test_a_non_integer_target_version_never_reaches_the_pragma(self):
        for target in ("2; DROP TABLE seen_articles", 2.0, True, None):
            with self.subTest(target=target):
                con = self._connect()

                with mock.patch.object(store, "MIGRATIONS", [(target, lambda _: None)]):
                    with self.assertRaises(TypeError):
                        store.migrate(con)

                self.assertEqual(con.execute("PRAGMA user_version").fetchone()[0], 0)


class TestBackfill(_StoreTest):

    def test_duplicate_sent_rows_collapse_to_one_article(self):
        con = self._migrated_legacy_db(
            sent=[
                _sent_row(sent_at="2026-03-05T00:00:00+00:00"),
                _sent_row(sent_at="2026-03-07T00:00:00+00:00"),
            ]
        )

        rows = con.execute("SELECT article_id, sent_at FROM articles").fetchall()

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["sent_at"], "2026-03-07T00:00:00+00:00")

    def test_sent_articles_carry_their_citation_and_are_marked_relevant(self):
        con = self._migrated_legacy_db(sent=[_sent_row()])

        row = con.execute("SELECT * FROM articles").fetchone()

        self.assertEqual(row["relevant"], 1)
        self.assertEqual(row["title"], "Ransomware crew hits a hospital")
        self.assertEqual(row["source"], "Dark Reading")
        self.assertEqual(row["category"], "Security")
        self.assertEqual(row["summary"], "A summary.")
        self.assertEqual(row["reason"], "Because.")
        self.assertEqual(row["first_seen_at"], "2026-03-05T08:36:51.158231+00:00")

    def test_sent_article_keeps_its_own_url_column(self):
        con = self._migrated_legacy_db(
            sent=[_sent_row(article_id="guid-1", url="https://example.com/real")]
        )

        row = con.execute("SELECT url FROM articles").fetchone()

        self.assertEqual(row["url"], "https://example.com/real")

    def test_sent_article_without_a_url_falls_back_to_the_article_id(self):
        con = self._migrated_legacy_db(
            sent=[_sent_row(article_id="https://example.com/guid", url="")]
        )

        row = con.execute("SELECT url, url_norm FROM articles").fetchone()

        self.assertEqual(row["url"], "https://example.com/guid")
        self.assertEqual(row["url_norm"], "https://example.com/guid")

    def test_normalised_join_keys_are_derived_with_the_shared_helpers(self):
        title = "Ransomware crew hits a hospital"
        url = "https://example.com/a?utm_source=rss&b=2"
        con = self._migrated_legacy_db(sent=[_sent_row(article_id=url, title=title)])

        row = con.execute(
            "SELECT url_norm, title_norm, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["url_norm"], naming.url_norm(url))
        self.assertEqual(row["title_norm"], naming.title_norm(title))
        self.assertEqual(row["content_hash"], naming.content_hash(title, ""))

    def test_tracking_parameters_do_not_split_the_url_join_key(self):
        con = self._migrated_legacy_db(
            sent=[
                _sent_row(article_id="https://example.com/a?utm_source=rss"),
                _sent_row(article_id="https://example.com/a?fbclid=zz"),
            ]
        )

        norms = {
            row["url_norm"] for row in con.execute("SELECT url_norm FROM articles")
        }

        self.assertEqual(norms, {"https://example.com/a"})

    def test_untitled_sent_article_gets_no_content_hash(self):
        con = self._migrated_legacy_db(
            sent=[_sent_row(article_id="guid-1", title=None)]
        )

        row = con.execute(
            "SELECT title, title_norm, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["title"], "")
        self.assertEqual(row["title_norm"], "")
        self.assertIsNone(row["content_hash"])

    def test_sent_article_without_a_timestamp_still_migrates(self):
        con = self._migrated_legacy_db(
            sent=[_sent_row(article_id="guid-1", sent_at=None)]
        )

        row = con.execute("SELECT first_seen_at, sent_at FROM articles").fetchone()

        self.assertEqual(row["first_seen_at"], "")
        self.assertIsNone(row["sent_at"])

    def test_seen_only_articles_use_their_id_as_the_url(self):
        con = self._migrated_legacy_db(
            seen=[("https://example.com/seen", "2026-03-01T00:00:00+00:00")]
        )

        row = con.execute("SELECT * FROM articles").fetchone()

        self.assertEqual(row["url"], "https://example.com/seen")
        self.assertEqual(row["url_norm"], naming.url_norm("https://example.com/seen"))
        self.assertEqual(row["first_seen_at"], "2026-03-01T00:00:00+00:00")
        self.assertIsNone(row["relevant"])

    def test_every_legacy_row_becomes_exactly_one_article(self):
        con = self._migrated_legacy_db(
            seen=[
                ("https://example.com/a", "2026-03-01T00:00:00+00:00"),
                ("https://example.com/b", "2026-03-01T00:00:00+00:00"),
            ],
            sent=[_sent_row(article_id="https://example.com/c")],
        )

        self.assertEqual(con.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 3)

    def test_first_seen_at_takes_the_earlier_seen_timestamp(self):
        con = self._migrated_legacy_db(
            seen=[("https://example.com/one", "2026-03-01T00:00:00+00:00")],
            sent=[_sent_row(sent_at="2026-03-05T00:00:00+00:00")],
        )

        row = con.execute("SELECT first_seen_at, sent_at FROM articles").fetchone()

        self.assertEqual(row["first_seen_at"], "2026-03-01T00:00:00+00:00")
        self.assertEqual(row["sent_at"], "2026-03-05T00:00:00+00:00")

    def test_first_seen_at_keeps_the_sent_timestamp_when_it_is_earlier(self):
        con = self._migrated_legacy_db(
            seen=[("https://example.com/one", "2026-03-09T00:00:00+00:00")],
            sent=[_sent_row(sent_at="2026-03-05T00:00:00+00:00")],
        )

        row = con.execute("SELECT first_seen_at FROM articles").fetchone()

        self.assertEqual(row["first_seen_at"], "2026-03-05T00:00:00+00:00")

    def test_the_sent_row_wins_over_the_sparse_seen_row(self):
        con = self._migrated_legacy_db(
            seen=[("https://example.com/one", "2026-03-01T00:00:00+00:00")],
            sent=[_sent_row()],
        )

        row = con.execute("SELECT title, relevant FROM articles").fetchone()

        self.assertEqual(row["title"], "Ransomware crew hits a hospital")
        self.assertEqual(row["relevant"], 1)


class TestDailyMetricsSeed(_StoreTest):

    def test_relevant_counts_are_grouped_by_day_and_category(self):
        con = self._migrated_legacy_db(
            sent=[
                _sent_row(
                    article_id="a",
                    category="Security",
                    sent_at="2026-03-05T01:00:00+00:00",
                ),
                _sent_row(
                    article_id="b",
                    category="Security",
                    sent_at="2026-03-05T09:00:00+00:00",
                ),
                _sent_row(
                    article_id="c",
                    category="Legal",
                    sent_at="2026-03-05T09:00:00+00:00",
                ),
                _sent_row(
                    article_id="d",
                    category="Security",
                    sent_at="2026-03-06T09:00:00+00:00",
                ),
            ]
        )

        rows = con.execute(
            "SELECT day, category, articles_relevant FROM daily_metrics"
            " ORDER BY day, category"
        ).fetchall()

        self.assertEqual(
            [tuple(row) for row in rows],
            [
                ("2026-03-05", "*", 3),
                ("2026-03-05", "Legal", 1),
                ("2026-03-05", "Security", 2),
                ("2026-03-06", "*", 1),
                ("2026-03-06", "Security", 1),
            ],
        )

    def test_the_seeded_history_is_visible_to_the_default_baseline(self):
        con = self._migrated_legacy_db(
            sent=[
                _sent_row(
                    article_id=f"a{offset}",
                    category="Security",
                    sent_at=f"2026-03-{offset:02d}T09:00:00+00:00",
                )
                for offset in range(1, 15)
            ]
        )

        samples = stats.history(
            con, "articles_relevant", day=date(2026, 3, 15), days=28
        )

        self.assertEqual(samples, [1.0] * 14)

    def test_a_resend_is_not_counted_twice_in_a_day(self):
        con = self._migrated_legacy_db(
            sent=[
                _sent_row(article_id="a", sent_at="2026-03-05T01:00:00+00:00"),
                _sent_row(article_id="a", sent_at="2026-03-05T09:00:00+00:00"),
            ]
        )

        row = con.execute("SELECT articles_relevant FROM daily_metrics").fetchone()

        self.assertEqual(row["articles_relevant"], 1)

    def test_rows_without_a_timestamp_are_not_seeded(self):
        con = self._migrated_legacy_db(sent=[_sent_row(sent_at=None)])

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM daily_metrics").fetchone()[0], 0
        )

    def test_the_seed_records_when_it_was_computed(self):
        con = self._migrated_legacy_db(sent=[_sent_row()])

        row = con.execute("SELECT computed_at FROM daily_metrics").fetchone()

        self.assertIsNotNone(datetime.fromisoformat(row["computed_at"]).tzinfo)


class TestFullTextIndex(_StoreTest):

    def _matches(self, con, query):
        return [
            row[0]
            for row in con.execute(
                "SELECT a.article_id FROM articles_fts f"
                " JOIN articles a ON a.rowid = f.rowid"
                " WHERE articles_fts MATCH ? ORDER BY a.article_id",
                (query,),
            )
        ]

    def test_backfilled_articles_are_searchable(self):
        con = self._migrated_legacy_db(sent=[_sent_row(article_id="a")])

        self.assertEqual(self._matches(con, "ransomware"), ["a"])

    def test_an_inserted_article_is_searchable_by_its_snippet(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, snippet,"
            " first_seen_at) VALUES ('a', 'u', 'u', 'Patch Tuesday',"
            " 'Microsoft shipped fixes', '2026-03-05T00:00:00+00:00')"
        )

        self.assertEqual(self._matches(con, "shipped"), ["a"])

    def test_a_retitled_article_drops_out_of_its_old_search_term(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, first_seen_at)"
            " VALUES ('a', 'u', 'u', 'Ransomware outbreak', '2026-03-05T00:00:00+00:00')"
        )

        con.execute("UPDATE articles SET title = 'Quiet week' WHERE article_id = 'a'")

        self.assertEqual(self._matches(con, "ransomware"), [])
        self.assertEqual(self._matches(con, "quiet"), ["a"])

    def test_a_deleted_article_leaves_the_index(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, first_seen_at)"
            " VALUES ('a', 'u', 'u', 'Ransomware outbreak', '2026-03-05T00:00:00+00:00')"
        )

        con.execute("DELETE FROM articles WHERE article_id = 'a'")

        self.assertEqual(self._matches(con, "ransomware"), [])


def _article(
    article_id="https://example.com/one",
    title="Patch Tuesday lands",
    url=None,
    source="Dark Reading",
    category="Security",
    snippet="Microsoft shipped fixes.",
):
    article = {
        "id": article_id,
        "title": title,
        "url": article_id if url is None else url,
        "source": source,
        "category": category,
        "snippet": snippet,
    }

    return {key: value for key, value in article.items() if value is not None}


def _add_entity(con, entity_id, merged_into=None):
    con.execute(
        "INSERT INTO entities (entity_id, entity_type, canonical_name, first_seen_at,"
        " last_seen_at, merged_into) VALUES (?, 'actor', ?, ?, ?, ?)",
        (entity_id, f"e{entity_id}", _WHEN, _WHEN, merged_into),
    )


def _merge_chain(con, length):
    for entity_id in range(1, length + 1):
        _add_entity(con, entity_id)

    for entity_id in range(1, length):
        con.execute(
            "UPDATE entities SET merged_into = ? WHERE entity_id = ?",
            (entity_id + 1, entity_id),
        )


_WHEN = "2026-03-05T08:00:00+00:00"
_NOW = datetime(2026, 3, 5, 8, 0, tzinfo=timezone.utc)


class TestRuns(_StoreTest):

    def test_each_run_gets_its_own_id(self):
        con = self._ready_db()

        first = store.start_run(con, _NOW)
        second = store.start_run(con, _NOW + timedelta(hours=1))

        self.assertNotEqual(first, second)

    def test_a_started_run_records_when_it_began(self):
        con = self._ready_db()

        run_id = store.start_run(con, _NOW)

        row = con.execute(
            "SELECT started_at, finished_at, outcome, emitted FROM runs WHERE run_id = ?",
            (run_id,),
        ).fetchone()

        self.assertEqual(row["started_at"], _NOW.isoformat())
        self.assertIsNone(row["finished_at"])
        self.assertIsNone(row["outcome"])
        self.assertEqual(row["emitted"], 0)

    def test_finishing_a_run_records_the_outcome_and_counters(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        store.finish_run(
            con,
            run_id,
            "ok",
            _NOW + timedelta(minutes=3),
            articles_fetched=40,
            articles_new=7,
            llm_calls=2,
        )

        row = con.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()

        self.assertEqual(row["outcome"], "ok")
        self.assertEqual(row["finished_at"], (_NOW + timedelta(minutes=3)).isoformat())
        self.assertEqual(row["articles_fetched"], 40)
        self.assertEqual(row["articles_new"], 7)
        self.assertEqual(row["llm_calls"], 2)
        self.assertEqual(row["events_created"], 0)

    def test_a_failed_run_can_record_its_error(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        store.finish_run(con, run_id, "failed", _NOW, error="feed timeout")

        row = con.execute(
            "SELECT error FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()

        self.assertEqual(row["error"], "feed timeout")

    def test_a_run_can_finish_without_counters(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        store.finish_run(con, run_id, "partial", _NOW)

        row = con.execute(
            "SELECT outcome FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()

        self.assertEqual(row["outcome"], "partial")

    def test_an_unknown_counter_is_rejected(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        with self.assertRaises(ValueError):
            store.finish_run(con, run_id, "ok", _NOW, articles_fetched=1, bananas=3)

        row = con.execute(
            "SELECT outcome FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()

        self.assertIsNone(row["outcome"])

    def test_an_unknown_outcome_is_rejected(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        with self.assertRaises(sqlite3.IntegrityError):
            store.finish_run(con, run_id, "mostly fine", _NOW)


class TestEmission(_StoreTest):

    def test_a_database_that_never_emitted_has_no_last_emission(self):
        self.assertIsNone(store.last_emission(self._ready_db()))

    def test_recording_an_emission_makes_it_the_last_emission(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        store.record_emission(con, run_id, _NOW)

        self.assertEqual(store.last_emission(con), _NOW)

    def test_the_newest_emission_wins(self):
        con = self._ready_db()
        later = _NOW + timedelta(days=2)
        store.record_emission(con, store.start_run(con, _NOW), _NOW)
        store.record_emission(con, store.start_run(con, later), later)

        self.assertEqual(store.last_emission(con), later)

    def test_a_run_that_did_not_emit_is_ignored(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        con.execute(
            "UPDATE runs SET email_sent_at = ?, emitted = 0 WHERE run_id = ?",
            ((_NOW + timedelta(days=9)).isoformat(), run_id),
        )
        con.commit()

        self.assertIsNone(store.last_emission(con))


class TestUpsertArticle(_StoreTest):

    def test_a_first_sighting_reports_itself_as_new(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)

        self.assertTrue(store.upsert_article(con, _article(), run_id, _NOW))

        row = con.execute("SELECT * FROM articles").fetchone()

        self.assertEqual(row["title"], "Patch Tuesday lands")
        self.assertEqual(row["source"], "Dark Reading")
        self.assertEqual(row["first_seen_at"], _NOW.isoformat())
        self.assertEqual(row["first_run_id"], run_id)

    def test_a_repeat_sighting_is_not_new(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        store.upsert_article(con, _article(), run_id, _NOW)

        self.assertFalse(store.upsert_article(con, _article(), run_id, _NOW))
        self.assertEqual(con.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 1)

    def test_a_repeat_sighting_keeps_the_first_sighting_provenance(self):
        con = self._ready_db()
        first_run = store.start_run(con, _NOW)
        store.upsert_article(con, _article(), first_run, _NOW)
        later = _NOW + timedelta(days=1)
        second_run = store.start_run(con, later)

        store.upsert_article(con, _article(), second_run, later)

        row = con.execute("SELECT first_seen_at, first_run_id FROM articles").fetchone()

        self.assertEqual(row["first_seen_at"], _NOW.isoformat())
        self.assertEqual(row["first_run_id"], first_run)

    def test_a_repeat_sighting_refreshes_the_changed_fields(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        store.upsert_article(con, _article(), run_id, _NOW)

        store.upsert_article(
            con, _article(title="Patch Tuesday lands late"), run_id, _NOW
        )

        row = con.execute(
            "SELECT title, title_norm, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["title"], "Patch Tuesday lands late")
        self.assertEqual(
            row["title_norm"], naming.title_norm("Patch Tuesday lands late")
        )
        self.assertEqual(
            row["content_hash"],
            naming.content_hash("Patch Tuesday lands late", "Microsoft shipped fixes."),
        )

    def test_fields_left_out_of_an_update_are_not_overwritten(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        store.upsert_article(con, _article(), run_id, _NOW)

        store.upsert_article(
            con,
            {"id": "https://example.com/one", "summary": "A summary."},
            run_id,
            _NOW,
        )

        row = con.execute("SELECT title, source, summary FROM articles").fetchone()

        self.assertEqual(row["title"], "Patch Tuesday lands")
        self.assertEqual(row["source"], "Dark Reading")
        self.assertEqual(row["summary"], "A summary.")

    def test_the_article_id_stands_in_for_a_missing_url(self):
        con = self._ready_db()

        store.upsert_article(con, {"id": "https://example.com/x"}, None, _NOW)

        row = con.execute("SELECT url, url_norm FROM articles").fetchone()

        self.assertEqual(row["url"], "https://example.com/x")
        self.assertEqual(row["url_norm"], "https://example.com/x")

    def test_join_keys_use_the_shared_helpers(self):
        con = self._ready_db()
        url = "https://example.com/a?utm_source=rss&b=2"
        article = _article(article_id="guid-1", url=url)

        store.upsert_article(con, article, None, _NOW)

        row = con.execute(
            "SELECT url_norm, title_norm, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["url_norm"], naming.url_norm(url))
        self.assertEqual(row["title_norm"], naming.title_norm(article["title"]))
        self.assertEqual(
            row["content_hash"],
            naming.content_hash(article["title"], article["snippet"]),
        )

    def test_a_titleless_article_is_stored_with_an_empty_title(self):
        con = self._ready_db()

        store.upsert_article(
            con, {"id": "guid-1", "title": None, "snippet": None}, None, _NOW
        )

        row = con.execute(
            "SELECT title, title_norm, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["title"], "")
        self.assertEqual(row["title_norm"], "")
        self.assertEqual(row["content_hash"], naming.content_hash("", ""))

    def test_keys_that_are_not_article_columns_are_ignored(self):
        con = self._ready_db()

        store.upsert_article(con, {"id": "guid-1", "relevance_score": 0.9}, None, _NOW)

        self.assertEqual(con.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 1)

    def test_a_new_article_is_immediately_searchable(self):
        con = self._ready_db()

        store.upsert_article(con, _article(), None, _NOW)

        rows = con.execute(
            "SELECT rowid FROM articles_fts WHERE articles_fts MATCH 'tuesday'"
        ).fetchall()

        self.assertEqual(len(rows), 1)


class TestFilterUnseen(_StoreTest):

    def test_an_empty_batch_yields_an_empty_batch(self):
        self.assertEqual(store.filter_unseen(self._ready_db(), []), [])

    def test_known_articles_are_dropped_and_order_is_kept(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="b"), None, _NOW)

        batch = [
            _article(article_id="a"),
            _article(article_id="b"),
            _article(article_id="c"),
        ]

        self.assertEqual([a["id"] for a in store.filter_unseen(con, batch)], ["a", "c"])

    def test_a_batch_larger_than_the_sqlite_variable_limit_still_works(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="id-0700"), None, _NOW)
        store.upsert_article(con, _article(article_id="id-1400"), None, _NOW)
        batch = [_article(article_id=f"id-{n:04d}") for n in range(1500)]

        unseen = store.filter_unseen(con, batch)

        self.assertEqual(len(unseen), 1498)
        self.assertNotIn("id-0700", {a["id"] for a in unseen})
        self.assertNotIn("id-1400", {a["id"] for a in unseen})


class TestMarkSent(_StoreTest):

    def test_the_named_articles_are_stamped(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)
        store.upsert_article(con, _article(article_id="b"), None, _NOW)

        store.mark_sent(con, ["a"], _NOW)

        rows = dict(con.execute("SELECT article_id, sent_at FROM articles"))

        self.assertEqual(rows["a"], _NOW.isoformat())
        self.assertIsNone(rows["b"])

    def test_an_empty_list_changes_nothing(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)

        store.mark_sent(con, [], _NOW)

        self.assertIsNone(con.execute("SELECT sent_at FROM articles").fetchone()[0])

    def test_more_ids_than_the_sqlite_variable_limit_are_stamped(self):
        con = self._ready_db()
        ids = [f"id-{n:04d}" for n in range(1500)]
        for article_id in ids:
            store.upsert_article(con, _article(article_id=article_id), None, _NOW)

        store.mark_sent(con, ids, _NOW)

        self.assertEqual(
            con.execute(
                "SELECT COUNT(*) FROM articles WHERE sent_at IS NOT NULL"
            ).fetchone()[0],
            1500,
        )


class TestPruneBodies(_StoreTest):

    def _with_body(self, con, article_id, first_seen_at):
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, source,"
            " published_at, content_hash, snippet, body, first_seen_at)"
            " VALUES (?, 'https://example.com/a', 'https://example.com/a', 'T',"
            " 'Src', '2026-01-01T00:00:00+00:00', 'hash', 'snip', 'body', ?)",
            (article_id, first_seen_at),
        )
        con.commit()

    def test_old_bodies_are_dropped_and_counted(self):
        con = self._ready_db()
        self._with_body(con, "old", (_NOW - timedelta(days=40)).isoformat())

        self.assertEqual(store.prune_bodies(con, _NOW), 1)

        row = con.execute(
            "SELECT body, snippet, body_pruned_at FROM articles"
        ).fetchone()

        self.assertIsNone(row["body"])
        self.assertIsNone(row["snippet"])
        self.assertEqual(row["body_pruned_at"], _NOW.isoformat())

    def test_recent_bodies_are_kept(self):
        con = self._ready_db()
        self._with_body(con, "fresh", (_NOW - timedelta(days=5)).isoformat())

        self.assertEqual(store.prune_bodies(con, _NOW), 0)
        self.assertEqual(con.execute("SELECT body FROM articles").fetchone()[0], "body")

    def test_the_citation_survives_pruning(self):
        con = self._ready_db()
        self._with_body(con, "old", (_NOW - timedelta(days=40)).isoformat())

        store.prune_bodies(con, _NOW)

        row = con.execute(
            "SELECT url, title, source, published_at, content_hash FROM articles"
        ).fetchone()

        self.assertEqual(row["url"], "https://example.com/a")
        self.assertEqual(row["title"], "T")
        self.assertEqual(row["source"], "Src")
        self.assertEqual(row["published_at"], "2026-01-01T00:00:00+00:00")
        self.assertEqual(row["content_hash"], "hash")

    def test_a_second_prune_finds_nothing_left(self):
        con = self._ready_db()
        self._with_body(con, "old", (_NOW - timedelta(days=40)).isoformat())
        store.prune_bodies(con, _NOW)

        self.assertEqual(store.prune_bodies(con, _NOW), 0)

    def test_the_retention_window_is_configurable(self):
        con = self._ready_db()
        self._with_body(con, "old", (_NOW - timedelta(days=5)).isoformat())

        self.assertEqual(store.prune_bodies(con, _NOW, days=2), 1)


class TestCanonicalEntityId(_StoreTest):

    def test_an_unmerged_entity_is_its_own_canonical_id(self):
        con = self._ready_db()
        _add_entity(con, 1)

        self.assertEqual(store.canonical_entity_id(con, 1), 1)

    def test_a_merge_chain_is_followed_to_its_end(self):
        con = self._ready_db()
        _merge_chain(con, 3)

        self.assertEqual(store.canonical_entity_id(con, 1), 3)

    def test_a_chain_at_the_depth_cap_still_resolves(self):
        con = self._ready_db()
        _merge_chain(con, 9)

        self.assertEqual(store.canonical_entity_id(con, 1), 9)

    def test_a_chain_beyond_the_depth_cap_is_rejected(self):
        con = self._ready_db()
        _merge_chain(con, 10)

        with self.assertRaises(store.MergeCycleError):
            store.canonical_entity_id(con, 1)

    def test_a_merge_cycle_is_rejected(self):
        con = self._ready_db()
        _add_entity(con, 1)
        _add_entity(con, 2, merged_into=1)
        con.execute("UPDATE entities SET merged_into = 2 WHERE entity_id = 1")

        with self.assertRaises(store.MergeCycleError):
            store.canonical_entity_id(con, 1)

    def test_an_entity_pointing_at_itself_is_rejected(self):
        con = self._ready_db()
        _add_entity(con, 1)
        con.execute("UPDATE entities SET merged_into = 1 WHERE entity_id = 1")

        with self.assertRaises(store.MergeCycleError):
            store.canonical_entity_id(con, 1)

    def test_an_unknown_entity_is_rejected(self):
        con = self._ready_db()

        with self.assertRaises(LookupError):
            store.canonical_entity_id(con, 404)


class TestDeepestAbsorbed(_StoreTest):

    def test_an_entity_nothing_was_merged_into_is_its_own_deepest(self):
        con = self._ready_db()
        _add_entity(con, 1)

        self.assertEqual(store.deepest_absorbed(con, 1), (1, 0))

    def test_a_chain_reports_its_tail_and_the_hops_to_it(self):
        con = self._ready_db()
        _merge_chain(con, 4)

        self.assertEqual(store.deepest_absorbed(con, 4), (1, 3))

    def test_the_longest_branch_wins_over_a_shorter_one(self):
        con = self._ready_db()
        _add_entity(con, 5)
        _add_entity(con, 4, merged_into=5)
        _add_entity(con, 3, merged_into=4)
        _add_entity(con, 9, merged_into=5)

        self.assertEqual(store.deepest_absorbed(con, 5), (3, 2))

    def test_a_chain_past_the_cap_reports_the_cap_rather_than_walking_on(self):
        con = self._ready_db()
        _merge_chain(con, 20)

        self.assertEqual(store.deepest_absorbed(con, 20)[1], store.MAX_MERGE_DEPTH)

    def test_the_question_is_asked_of_the_entity_named_and_not_its_survivor(self):
        con = self._ready_db()
        _merge_chain(con, 3)

        self.assertEqual(store.deepest_absorbed(con, 2), (1, 1))


class TestMergedEntityIds(_StoreTest):

    def test_an_unmerged_entity_is_the_whole_set(self):
        con = self._ready_db()
        _add_entity(con, 1)

        self.assertEqual(store.merged_entity_ids(con, 1), [1])

    def test_the_survivor_comes_first_and_carries_what_it_absorbed(self):
        con = self._ready_db()
        _add_entity(con, 5)
        _add_entity(con, 1, merged_into=5)
        _add_entity(con, 3, merged_into=5)

        self.assertEqual(store.merged_entity_ids(con, 5), [5, 1, 3])

    def test_an_absorbed_entity_asks_the_question_its_survivor_answers(self):
        con = self._ready_db()
        _add_entity(con, 5)
        _add_entity(con, 1, merged_into=5)

        self.assertEqual(store.merged_entity_ids(con, 1), [5, 1])

    def test_a_chain_of_merges_collapses_onto_the_last_survivor(self):
        con = self._ready_db()
        _merge_chain(con, 3)

        self.assertEqual(store.merged_entity_ids(con, 3), [3, 1, 2])

    def test_an_entity_the_table_does_not_hold_is_its_own_set(self):
        con = self._ready_db()

        self.assertEqual(store.merged_entity_ids(con, 404), [404])

    def test_a_merge_cycle_is_still_rejected(self):
        con = self._ready_db()
        _add_entity(con, 1)
        _add_entity(con, 2, merged_into=1)
        con.execute("UPDATE entities SET merged_into = 2 WHERE entity_id = 1")

        with self.assertRaises(store.MergeCycleError):
            store.merged_entity_ids(con, 1)


def _legacy_corpus():
    seen = [
        (f"https://example.com/seen-{n}", f"2026-02-{n + 1:02d}T00:00:00+00:00")
        for n in range(12)
    ]
    sent = [
        _sent_row(
            article_id=f"https://example.com/sent-{n}",
            title=f"Headline {n}",
            category="Security" if n % 2 else "Legal",
            sent_at=f"2026-03-{n + 1:02d}T09:00:00+00:00",
        )
        for n in range(10)
    ]
    sent += [
        _sent_row(article_id="https://example.com/sent-3", title="Headline 3 redux"),
        _sent_row(article_id="https://example.com/seen-4", title="Was seen first"),
        _sent_row(article_id="https://example.com/sparse", title=None, category=None),
    ]

    return seen, sent


def _rows(con, sql):
    return [tuple(row) for row in con.execute(sql)]


def _object_sql(con, names):
    return {
        row[0]: row[1]
        for row in con.execute("SELECT name, sql FROM sqlite_master")
        if row[0] in names
    }


class _CountingConnection:
    """Records how many statements a helper issues against a real connection."""

    def __init__(self, con):
        self._con = con
        self.executed = 0

    def execute(self, *args):
        self.executed += 1

        return self._con.execute(*args)


class TestMigrationSequencing(_StoreTest):

    def test_only_the_migrations_above_the_current_version_run(self):
        con = self._legacy_db()
        con.execute("PRAGMA user_version = 1")
        applied = []

        migrations = [
            (1, lambda _: applied.append(1)),
            (2, lambda _: applied.append(2)),
        ]

        with mock.patch.object(store, "MIGRATIONS", migrations):
            store.migrate(con)

        self.assertEqual(applied, [2])

    def test_a_migration_runs_before_its_version_is_recorded(self):
        con = self._connect()
        seen = []

        def _record(connection):
            seen.append(connection.execute("PRAGMA user_version").fetchone()[0])

        with mock.patch.object(store, "MIGRATIONS", [(1, _record), (2, _record)]):
            store.migrate(con)

        self.assertEqual(seen, [0, 1])

    def test_migrate_reports_the_version_it_actually_reached(self):
        con = self._connect()

        with mock.patch.object(store, "MIGRATIONS", [(1, lambda _: None)]):
            reached = store.migrate(con)

        self.assertEqual(reached, 1)

    def test_an_invalid_target_version_stops_before_anything_is_touched(self):
        for target in ("1; DROP TABLE articles", 2.0, True, None):
            with self.subTest(target=target):
                con = self._connect()
                applied = []

                with tempfile.TemporaryDirectory() as tmp:
                    backup = os.path.join(tmp, "backup.db")
                    migrations = [(target, lambda _: applied.append(target))]

                    with mock.patch.object(store, "MIGRATIONS", migrations):
                        with self.assertRaises(TypeError):
                            store.migrate(con, backup_path=backup)

                    self.assertFalse(os.path.exists(backup))

                self.assertEqual(applied, [])

    def test_the_backup_captures_writes_that_were_still_pending(self):
        con = self._legacy_db()
        con.execute(
            "INSERT INTO seen_articles VALUES ('https://example.com/late',"
            " '2026-03-01T00:00:00+00:00')"
        )

        with tempfile.TemporaryDirectory() as tmp:
            backup = os.path.join(tmp, "backup.db")
            store.migrate(con, backup_path=backup)

            restored = sqlite3.connect(backup)
            rows = _rows(restored, "SELECT article_id FROM seen_articles")
            restored.close()

        self.assertEqual(rows, [("https://example.com/late",)])


class TestLegacyDataSurvives(_StoreTest):

    def test_every_legacy_row_and_both_table_definitions_are_untouched(self):
        seen, sent = _legacy_corpus()
        con = self._legacy_db(seen=seen, sent=sent)
        legacy = ("seen_articles", "sent_articles")
        before_sql = _object_sql(con, legacy)
        before_seen = _rows(con, "SELECT * FROM seen_articles ORDER BY article_id")
        before_sent = _rows(con, "SELECT rowid, * FROM sent_articles ORDER BY rowid")

        store.migrate(con)

        self.assertEqual(_object_sql(con, legacy), before_sql)
        self.assertEqual(
            _rows(con, "SELECT * FROM seen_articles ORDER BY article_id"), before_seen
        )
        self.assertEqual(
            _rows(con, "SELECT rowid, * FROM sent_articles ORDER BY rowid"), before_sent
        )

    def test_the_whole_legacy_corpus_lands_in_articles_exactly_once(self):
        seen, sent = _legacy_corpus()
        con = self._migrated_legacy_db(seen=seen, sent=sent)
        expected = {article_id for article_id, _ in seen} | {row[0] for row in sent}

        self.assertEqual(
            {row[0] for row in _rows(con, "SELECT article_id FROM articles")}, expected
        )

    def test_a_second_migration_leaves_the_migrated_data_alone(self):
        seen, sent = _legacy_corpus()
        con = self._migrated_legacy_db(seen=seen, sent=sent)
        before_articles = _rows(con, "SELECT * FROM articles ORDER BY article_id")
        before_metrics = _rows(
            con, "SELECT * FROM daily_metrics ORDER BY day, category"
        )

        store.migrate(con)

        self.assertEqual(
            _rows(con, "SELECT * FROM articles ORDER BY article_id"), before_articles
        )
        self.assertEqual(
            _rows(con, "SELECT * FROM daily_metrics ORDER BY day, category"),
            before_metrics,
        )


class TestSchemaConstraints(_StoreTest):

    def _entity(self, con, entity_id, entity_type="actor", name_norm=None):
        con.execute(
            "INSERT INTO entities (entity_id, entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?)",
            (entity_id, entity_type, f"e{entity_id}", name_norm, _WHEN, _WHEN),
        )

    def _event(self, con, event_id):
        self._entity(con, event_id, entity_type="event")
        con.execute(
            "INSERT INTO events (event_id, title, kind, created_at, first_activity_at,"
            " last_activity_at) VALUES (?, 'T', 'breach', ?, ?, ?)",
            (event_id, _WHEN, _WHEN, _WHEN),
        )

    def _article(self, con, article_id):
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, first_seen_at)"
            " VALUES (?, 'u', 'u', ?)",
            (article_id, _WHEN),
        )

    def test_relevant_only_accepts_the_boolean_flags(self):
        con = self._ready_db()
        self._article(con, "a")

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("UPDATE articles SET relevant = 2 WHERE article_id = 'a'")

    def test_two_entities_of_a_type_cannot_share_a_normalised_name(self):
        con = self._ready_db()
        self._entity(con, 1, name_norm="acme")

        with self.assertRaises(sqlite3.IntegrityError):
            self._entity(con, 2, name_norm="acme")

    def test_entities_without_a_normalised_name_do_not_collide(self):
        con = self._ready_db()
        self._entity(con, 1)
        self._entity(con, 2)

        self.assertEqual(con.execute("SELECT COUNT(*) FROM entities").fetchone()[0], 2)

    def test_a_relationship_cannot_point_at_itself(self):
        con = self._ready_db()
        self._entity(con, 1)

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(
                "INSERT INTO relationships (src_id, dst_id, rel_type, first_seen_at,"
                " last_seen_at) VALUES (1, 1, 'actor_related_to', ?, ?)",
                (_WHEN, _WHEN),
            )

    def test_an_article_enters_an_event_timeline_only_once(self):
        con = self._ready_db()
        self._event(con, 1)
        self._article(con, "a")
        entry = (
            "INSERT INTO event_timeline (event_id, article_id, occurred_at,"
            " development_type, materiality, created_at)"
            " VALUES (1, 'a', ?, 'initial_report', 'material', ?)"
        )
        con.execute(entry, (_WHEN, _WHEN))

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(entry, (_WHEN, _WHEN))

    def test_a_day_and_category_hold_one_metrics_row(self):
        con = self._ready_db()
        row = (
            "INSERT INTO daily_metrics (day, category, computed_at)"
            " VALUES ('2026-03-05', 'Security', ?)"
        )
        con.execute(row, (_WHEN,))

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(row, (_WHEN,))

    def test_an_action_fingerprint_is_unique_per_event(self):
        con = self._ready_db()
        self._event(con, 1)
        action = (
            "INSERT INTO actions (event_id, text, fingerprint, action_class,"
            " created_at, expires_at) VALUES (?, 'patch it', 'fp', 'patch', ?, ?)"
        )
        con.execute(action, (1, _WHEN, _WHEN))

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(action, (1, _WHEN, _WHEN))

    def test_eventless_actions_share_one_fingerprint_namespace(self):
        con = self._ready_db()
        action = (
            "INSERT INTO actions (event_id, text, fingerprint, action_class,"
            " created_at, expires_at) VALUES (NULL, 'patch it', 'fp', 'patch', ?, ?)"
        )
        con.execute(action, (_WHEN, _WHEN))

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(action, (_WHEN, _WHEN))

    def test_deleting_an_entity_takes_its_aliases_with_it(self):
        con = self._ready_db()
        self._entity(con, 1)
        con.execute(
            "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance,"
            " created_at) VALUES (1, 'Acme', 'acme', 'config', ?)",
            (_WHEN,),
        )

        con.execute("DELETE FROM entities WHERE entity_id = 1")

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM entity_aliases").fetchone()[0], 0
        )

    def test_deleting_an_article_takes_its_entity_mentions_with_it(self):
        con = self._ready_db()
        self._entity(con, 1)
        self._article(con, "a")
        con.execute(
            "INSERT INTO article_entities (article_id, entity_id, role, mention_text,"
            " method, created_at) VALUES ('a', 1, 'subject', 'Acme', 'llm', ?)",
            (_WHEN,),
        )

        con.execute("DELETE FROM articles WHERE article_id = 'a'")

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM article_entities").fetchone()[0], 0
        )

    def test_the_prunable_index_covers_the_rows_that_still_have_a_body(self):
        con = self._ready_db()

        con.execute(
            "SELECT article_id FROM articles INDEXED BY ix_articles_prunable"
            " WHERE body IS NOT NULL AND first_seen_at < ?",
            (_WHEN,),
        ).fetchall()

    def test_the_unextracted_index_covers_the_rows_awaiting_extraction(self):
        con = self._ready_db()

        con.execute(
            "SELECT article_id FROM articles INDEXED BY ix_articles_unextracted"
            " WHERE extracted_at IS NULL"
        ).fetchall()

    def test_an_action_cannot_reference_an_event_that_does_not_exist(self):
        con = self._ready_db()

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute(
                "INSERT INTO actions (event_id, text, fingerprint, action_class,"
                " created_at, expires_at) VALUES (77, 't', 'fp', 'patch', ?, ?)",
                (_WHEN, _WHEN),
            )


class TestBackfillEdges(_StoreTest):

    def test_a_sent_row_without_a_category_still_seeds_its_day(self):
        con = self._migrated_legacy_db(
            sent=[_sent_row(article_id="guid-1", category=None)]
        )

        row = con.execute(
            "SELECT category, articles_relevant FROM daily_metrics"
        ).fetchone()

        self.assertEqual(row["category"], "")
        self.assertEqual(row["articles_relevant"], 1)

    def test_a_sent_row_without_a_timestamp_inherits_the_seen_timestamp(self):
        con = self._migrated_legacy_db(
            seen=[("https://example.com/one", "2026-03-01T00:00:00+00:00")],
            sent=[_sent_row(sent_at=None)],
        )

        row = con.execute("SELECT first_seen_at, sent_at FROM articles").fetchone()

        self.assertEqual(row["first_seen_at"], "2026-03-01T00:00:00+00:00")
        self.assertIsNone(row["sent_at"])


class TestFullTextIndexHygiene(_StoreTest):

    def _index_rowids(self, con, query):
        return [
            row[0]
            for row in con.execute(
                "SELECT rowid FROM articles_fts WHERE articles_fts MATCH ?", (query,)
            )
        ]

    def test_a_deleted_article_leaves_no_stale_entry_in_the_index(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, first_seen_at)"
            " VALUES ('a', 'u', 'u', 'Ransomware outbreak', ?)",
            (_WHEN,),
        )

        con.execute("DELETE FROM articles WHERE article_id = 'a'")

        self.assertEqual(self._index_rowids(con, "ransomware"), [])

    def test_a_retitled_article_leaves_no_stale_entry_in_the_index(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, title, first_seen_at)"
            " VALUES ('a', 'u', 'u', 'Ransomware outbreak', ?)",
            (_WHEN,),
        )

        con.execute("UPDATE articles SET title = 'Quiet week' WHERE article_id = 'a'")

        self.assertEqual(self._index_rowids(con, "ransomware"), [])
        self.assertEqual(len(self._index_rowids(con, "quiet")), 1)


class TestScopedWrites(_StoreTest):

    def test_finishing_one_run_leaves_the_others_open(self):
        con = self._ready_db()
        first = store.start_run(con, _NOW)
        second = store.start_run(con, _NOW + timedelta(hours=1))

        store.finish_run(con, second, "ok", _NOW + timedelta(hours=2), articles_new=3)

        rows = dict(con.execute("SELECT run_id, outcome FROM runs"))

        self.assertIsNone(rows[first])
        self.assertEqual(rows[second], "ok")

    def test_recording_an_emission_touches_only_that_run(self):
        con = self._ready_db()
        first = store.start_run(con, _NOW)
        second = store.start_run(con, _NOW + timedelta(hours=1))

        store.record_emission(con, second, _NOW + timedelta(hours=2))

        rows = dict(con.execute("SELECT run_id, emitted FROM runs"))

        self.assertEqual(rows[first], 0)
        self.assertEqual(rows[second], 1)

    def test_updating_one_article_leaves_the_others_alone(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="a", title="First"), None, _NOW)
        store.upsert_article(con, _article(article_id="b", title="Second"), None, _NOW)

        store.upsert_article(con, {"id": "a", "title": "First, revised"}, None, _NOW)

        rows = dict(con.execute("SELECT article_id, title FROM articles"))

        self.assertEqual(rows["a"], "First, revised")
        self.assertEqual(rows["b"], "Second")

    def test_an_empty_url_falls_back_to_the_article_id(self):
        con = self._ready_db()

        store.upsert_article(
            con, {"id": "https://example.com/x", "url": ""}, None, _NOW
        )

        row = con.execute("SELECT url, url_norm FROM articles").fetchone()

        self.assertEqual(row["url"], "https://example.com/x")
        self.assertEqual(row["url_norm"], "https://example.com/x")


class TestWritesAreDurable(_StoreTest):

    def _file_db(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = os.path.join(tmp.name, "state.db")
        con = self._connect(path)
        store.migrate(con)

        return con, path

    def _reader(self, path):
        reader = sqlite3.connect(path)
        self.addCleanup(reader.close)

        return reader

    def test_a_started_run_is_visible_to_another_connection(self):
        con, path = self._file_db()

        run_id = store.start_run(con, _NOW)

        self.assertEqual(
            self._reader(path)
            .execute("SELECT started_at FROM runs WHERE run_id = ?", (run_id,))
            .fetchone()[0],
            _NOW.isoformat(),
        )

    def test_a_finished_run_is_visible_to_another_connection(self):
        con, path = self._file_db()
        run_id = store.start_run(con, _NOW)

        store.finish_run(con, run_id, "ok", _NOW, articles_new=4)

        self.assertEqual(
            self._reader(path)
            .execute(
                "SELECT outcome, articles_new FROM runs WHERE run_id = ?", (run_id,)
            )
            .fetchone(),
            ("ok", 4),
        )

    def test_a_recorded_emission_is_visible_to_another_connection(self):
        con, path = self._file_db()
        run_id = store.start_run(con, _NOW)

        store.record_emission(con, run_id, _NOW)

        self.assertEqual(
            self._reader(path)
            .execute("SELECT emitted FROM runs WHERE run_id = ?", (run_id,))
            .fetchone()[0],
            1,
        )

    def test_a_stored_article_is_visible_to_another_connection(self):
        con, path = self._file_db()

        store.upsert_article(con, _article(article_id="a"), None, _NOW)

        self.assertEqual(
            self._reader(path).execute("SELECT COUNT(*) FROM articles").fetchone()[0],
            1,
        )

    def test_a_sent_stamp_is_visible_to_another_connection(self):
        con, path = self._file_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)

        store.mark_sent(con, ["a"], _NOW)

        self.assertEqual(
            self._reader(path)
            .execute("SELECT sent_at FROM articles WHERE article_id = 'a'")
            .fetchone()[0],
            _NOW.isoformat(),
        )

    def test_a_prune_is_visible_to_another_connection(self):
        con, path = self._file_db()
        store.upsert_article(
            con,
            {"id": "a", "body": "text", "snippet": "snip"},
            None,
            _NOW - timedelta(days=40),
        )

        store.prune_bodies(con, _NOW)

        self.assertIsNone(
            self._reader(path)
            .execute("SELECT body FROM articles WHERE article_id = 'a'")
            .fetchone()[0]
        )

    def test_a_logged_decision_is_visible_to_another_connection(self):
        con, path = self._file_db()

        decision_id = store.log_decision(
            con, run_id=None, now=_NOW, scope="entity", decision="new", method="exact"
        )

        self.assertEqual(
            self._reader(path)
            .execute(
                "SELECT scope FROM decision_log WHERE decision_id = ?", (decision_id,)
            )
            .fetchone()[0],
            "entity",
        )

    def test_an_extraction_stamp_is_visible_to_another_connection(self):
        con, path = self._file_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)

        store.mark_extracted(con, "a", _NOW)

        self.assertEqual(
            self._reader(path)
            .execute("SELECT extracted_at FROM articles WHERE article_id = 'a'")
            .fetchone()[0],
            _NOW.isoformat(),
        )

    def test_a_resolution_stamp_is_visible_to_another_connection(self):
        con, path = self._file_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)

        store.mark_resolved(con, "a", _NOW)

        self.assertEqual(
            self._reader(path)
            .execute("SELECT resolved_at FROM articles WHERE article_id = 'a'")
            .fetchone()[0],
            _NOW.isoformat(),
        )


class TestVariableBudget(_StoreTest):

    def _batch(self, ids):
        return [_article(article_id=article_id) for article_id in ids]

    def test_filter_unseen_fits_the_documented_999_variable_ceiling(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="id-0700"), None, _NOW)
        con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)

        unseen = store.filter_unseen(
            con, self._batch(f"id-{n:04d}" for n in range(1500))
        )

        self.assertEqual(len(unseen), 1499)

    def test_every_batched_statement_fits_the_modules_own_budget(self):
        con = self._ready_db()
        ids = [f"id-{n:04d}" for n in range(1500)]
        for article_id in ids:
            store.upsert_article(con, _article(article_id=article_id), None, _NOW)
        con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, store._MAX_SQL_VARIABLES)

        self.assertEqual(store.filter_unseen(con, self._batch(ids)), [])
        store.mark_sent(con, ids, _NOW)

        self.assertEqual(
            con.execute(
                "SELECT COUNT(*) FROM articles WHERE sent_at IS NOT NULL"
            ).fetchone()[0],
            1500,
        )


class TestPruneCutoff(_StoreTest):

    def _with_body(self, con, article_id, first_seen_at):
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, body, first_seen_at)"
            " VALUES (?, 'u', 'u', 'body', ?)",
            (article_id, first_seen_at),
        )
        con.commit()

    def test_the_retention_window_ends_exactly_at_the_cutoff(self):
        con = self._ready_db()
        cutoff = _NOW - timedelta(days=30)
        self._with_body(con, "at-the-cutoff", cutoff.isoformat())
        self._with_body(
            con, "a-moment-older", (cutoff - timedelta(microseconds=1)).isoformat()
        )

        self.assertEqual(store.prune_bodies(con, _NOW), 1)

        rows = dict(con.execute("SELECT article_id, body FROM articles"))

        self.assertEqual(rows["at-the-cutoff"], "body")
        self.assertIsNone(rows["a-moment-older"])


class TestMergeCycleDetection(_StoreTest):

    def test_a_cycle_is_caught_without_walking_out_to_the_depth_cap(self):
        con = self._ready_db()
        _add_entity(con, 1)
        _add_entity(con, 2, merged_into=1)
        con.execute("UPDATE entities SET merged_into = 2 WHERE entity_id = 1")
        counted = _CountingConnection(con)

        with mock.patch.object(store, "MAX_MERGE_DEPTH", 5000):
            with self.assertRaises(store.MergeCycleError):
                store.canonical_entity_id(counted, 1)

        self.assertLessEqual(counted.executed, 4)


class TestAdoptedLegacySchema(_StoreTest):

    def test_a_fresh_database_keys_seen_articles_by_article_id(self):
        con = self._ready_db()
        con.execute("INSERT INTO seen_articles VALUES ('a', ?)", (_WHEN,))

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("INSERT INTO seen_articles VALUES ('a', ?)", (_WHEN,))

    def test_a_fresh_database_demands_a_seen_timestamp(self):
        con = self._ready_db()

        with self.assertRaises(sqlite3.IntegrityError):
            con.execute("INSERT INTO seen_articles VALUES ('a', NULL)")

    def test_a_fresh_database_still_lets_sent_articles_repeat(self):
        con = self._ready_db()
        row = _sent_row()

        con.executemany(
            "INSERT INTO sent_articles VALUES (?,?,?,?,?,?,?,?)", [row, row]
        )

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM sent_articles").fetchone()[0], 2
        )


class TestColumnVocabularies(_StoreTest):

    def _populated(self):
        con = self._ready_db()
        con.execute(
            "INSERT INTO entities (entity_id, entity_type, canonical_name,"
            " first_seen_at, last_seen_at) VALUES (1, 'event', 'e1', ?, ?)",
            (_WHEN, _WHEN),
        )
        con.execute(
            "INSERT INTO events (event_id, title, kind, created_at, first_activity_at,"
            " last_activity_at) VALUES (1, 'T', 'breach', ?, ?, ?)",
            (_WHEN, _WHEN, _WHEN),
        )
        con.execute(
            "INSERT INTO articles (article_id, url, url_norm, first_seen_at)"
            " VALUES ('a', 'u', 'u', ?)",
            (_WHEN,),
        )
        con.execute(
            "INSERT INTO actions (action_id, event_id, text, fingerprint, action_class,"
            " created_at, expires_at) VALUES (1, 1, 't', 'fp', 'patch', ?, ?)",
            (_WHEN, _WHEN),
        )
        con.execute(
            "INSERT INTO event_timeline (entry_id, event_id, article_id, occurred_at,"
            " development_type, materiality, created_at)"
            " VALUES (1, 1, 'a', ?, 'initial_report', 'material', ?)",
            (_WHEN, _WHEN),
        )
        con.execute(
            "INSERT INTO vulnerabilities (entity_id) VALUES (1)",
        )

        return con

    def test_out_of_vocabulary_values_are_refused(self):
        con = self._populated()
        rejected = (
            ("entities.entity_type", "UPDATE entities SET entity_type = 'thing'"),
            ("entities.status", "UPDATE entities SET status = 'maybe'"),
            ("events.kind", "UPDATE events SET kind = 'gossip'"),
            ("events.state", "UPDATE events SET state = 'vibes'"),
            ("events.severity", "UPDATE events SET severity = 'spicy'"),
            ("actions.state", "UPDATE actions SET state = 'pondering'"),
            ("actions.urgency", "UPDATE actions SET urgency = 'eventually'"),
            ("actions.action_class", "UPDATE actions SET action_class = 'vibes'"),
            (
                "event_timeline.materiality",
                "UPDATE event_timeline SET materiality = 'quite'",
            ),
            (
                "event_timeline.development_type",
                "UPDATE event_timeline SET development_type = 'chatter'",
            ),
            (
                "vulnerabilities.exploitation_status",
                "UPDATE vulnerabilities SET exploitation_status = 'rumoured'",
            ),
            (
                "vulnerabilities.patch_status",
                "UPDATE vulnerabilities SET patch_status = 'soon'",
            ),
        )

        for column, sql in rejected:
            with self.subTest(column=column):
                with self.assertRaises(sqlite3.IntegrityError):
                    con.execute(sql)

    def test_the_documented_values_are_accepted(self):
        con = self._populated()
        accepted = (
            "UPDATE entities SET status = 'confirmed'",
            "UPDATE events SET kind = 'ransomware', state = 'dormant',"
            " severity = 'critical'",
            "UPDATE actions SET state = 'snoozed', urgency = 'this_week',"
            " action_class = 'assess'",
            "UPDATE event_timeline SET materiality = 'absorbed',"
            " development_type = 'correction'",
            "UPDATE vulnerabilities SET exploitation_status = 'mass_exploitation',"
            " patch_status = 'workaround_only'",
        )

        for sql in accepted:
            with self.subTest(sql=sql):
                con.execute(sql)


class TestRequiredArticleColumns(_StoreTest):

    _INSERT = (
        "INSERT INTO articles (article_id, url, url_norm, first_seen_at)"
        " VALUES (?, ?, ?, ?)"
    )
    _COMPLETE = ("a", "https://example.com/a", "https://example.com/a", _WHEN)

    def test_a_complete_article_row_is_accepted(self):
        con = self._ready_db()

        con.execute(self._INSERT, self._COMPLETE)

        self.assertEqual(con.execute("SELECT COUNT(*) FROM articles").fetchone()[0], 1)

    def test_an_article_cannot_be_stored_without_its_identity_columns(self):
        con = self._ready_db()

        for position, column in enumerate(("url", "url_norm", "first_seen_at"), 1):
            with self.subTest(column=column):
                values = list(self._COMPLETE)
                values[position] = None

                with self.assertRaises(sqlite3.IntegrityError):
                    con.execute(self._INSERT, values)


class _RefusingConnection:
    """A real connection whose writes to one table fail, as a locked database does."""

    def __init__(self, con, table):
        self._con = con
        self._table = table

    def execute(self, sql, *args):
        if f"UPDATE {self._table}" in sql:
            raise sqlite3.OperationalError("database is locked")

        return self._con.execute(sql, *args)

    def __getattr__(self, name):
        return getattr(self._con, name)


class TestRecordDelivery(_StoreTest):

    def _delivered_db(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        store.upsert_article(con, _article(article_id="a"), run_id, _NOW)

        return con, run_id

    def _emitted(self, con, run_id):
        return con.execute(
            "SELECT emitted, email_sent_at FROM runs WHERE run_id = ?", (run_id,)
        ).fetchone()

    def test_the_emission_and_the_sent_stamps_land_together(self):
        con, run_id = self._delivered_db()

        store.record_delivery(con, run_id, ["a"], _NOW)

        row = self._emitted(con, run_id)
        self.assertEqual(row["emitted"], 1)
        self.assertEqual(row["email_sent_at"], _NOW.isoformat())
        self.assertEqual(store.pending_articles(con, _NOW), [])

    def test_a_refused_stamp_takes_the_emission_down_with_it(self):
        con, run_id = self._delivered_db()

        with self.assertRaises(sqlite3.OperationalError):
            store.record_delivery(
                _RefusingConnection(con, "articles"), run_id, ["a"], _NOW
            )

        self.assertEqual(self._emitted(con, run_id)["emitted"], 0)
        self.assertEqual(
            [row["id"] for row in store.pending_articles(con, _NOW)], ["a"]
        )


class TestPendingArticles(_StoreTest):

    def _ingest(self, con, article_id, first_seen_at, **fields):
        article = {**_article(article_id=article_id), **fields}
        store.upsert_article(con, article, None, first_seen_at)

    def test_an_empty_database_has_nothing_pending(self):
        self.assertEqual(store.pending_articles(self._ready_db(), _NOW), [])

    def test_only_the_unsent_articles_are_pending(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1))
        self._ingest(con, "b", _NOW - timedelta(hours=2))
        store.mark_sent(con, ["b"], _NOW)

        pending = store.pending_articles(con, _NOW)

        self.assertEqual([row["id"] for row in pending], ["a"])

    def test_an_article_ingested_by_an_earlier_run_is_still_pending(self):
        con = self._ready_db()
        earlier_run = store.start_run(con, _NOW - timedelta(hours=8))
        store.upsert_article(
            con, _article(article_id="a"), earlier_run, _NOW - timedelta(hours=8)
        )

        self.assertEqual(
            [row["id"] for row in store.pending_articles(con, _NOW)], ["a"]
        )

    def test_an_article_at_the_window_edge_is_still_pending(self):
        con = self._ready_db()
        self._ingest(con, "at-the-edge", _NOW - store.DEFAULT_PENDING_AGE)

        pending = store.pending_articles(con, _NOW)

        self.assertEqual([row["id"] for row in pending], ["at-the-edge"])

    def test_an_article_a_moment_past_the_window_is_dropped(self):
        con = self._ready_db()
        self._ingest(
            con,
            "a-moment-older",
            _NOW - store.DEFAULT_PENDING_AGE - timedelta(microseconds=1),
        )

        self.assertEqual(store.pending_articles(con, _NOW), [])

    def test_the_default_window_is_the_published_constant(self):
        con = self._ready_db()
        self._ingest(con, "inside", _NOW - timedelta(days=1))
        self._ingest(con, "outside", _NOW - timedelta(days=3))

        self.assertEqual(
            store.pending_articles(con, _NOW),
            store.pending_articles(con, _NOW, store.DEFAULT_PENDING_AGE),
        )
        self.assertEqual(
            [row["id"] for row in store.pending_articles(con, _NOW)], ["inside"]
        )

    def test_a_custom_window_overrides_the_default(self):
        con = self._ready_db()
        self._ingest(con, "three-days-old", _NOW - timedelta(days=3))

        self.assertEqual(store.pending_articles(con, _NOW), [])
        self.assertEqual(
            [row["id"] for row in store.pending_articles(con, _NOW, timedelta(days=7))],
            ["three-days-old"],
        )

    def test_a_narrower_window_drops_what_the_default_would_keep(self):
        con = self._ready_db()
        self._ingest(con, "a-day-old", _NOW - timedelta(days=1))

        self.assertEqual(store.pending_articles(con, _NOW, timedelta(hours=4)), [])

    def test_the_backfilled_legacy_corpus_is_not_pending(self):
        seen, sent = _legacy_corpus()
        con = self._migrated_legacy_db(seen=seen, sent=sent)
        much_later = datetime(2026, 9, 7, 8, 0, tzinfo=timezone.utc)

        self.assertEqual(store.pending_articles(con, much_later), [])

    def test_articles_are_returned_oldest_first(self):
        con = self._ready_db()
        self._ingest(con, "newest", _NOW - timedelta(hours=1))
        self._ingest(con, "oldest", _NOW - timedelta(hours=9))
        self._ingest(con, "middle", _NOW - timedelta(hours=5))

        pending = store.pending_articles(con, _NOW)

        self.assertEqual([row["id"] for row in pending], ["oldest", "middle", "newest"])

    def test_articles_sharing_a_timestamp_are_ordered_by_id(self):
        con = self._ready_db()
        same_moment = _NOW - timedelta(hours=1)
        for article_id in ("c", "a", "b"):
            self._ingest(con, article_id, same_moment)

        pending = store.pending_articles(con, _NOW)

        self.assertEqual([row["id"] for row in pending], ["a", "b", "c"])

    def test_an_article_carries_the_fields_the_renderer_needs(self):
        con = self._ready_db()
        self._ingest(
            con,
            "a",
            _NOW - timedelta(hours=1),
            published_at="2026-03-05T06:00:00+00:00",
            relevant=1,
            reason="Affects the estate.",
            summary="Patches shipped.",
        )

        row = store.pending_articles(con, _NOW)[0]

        self.assertEqual(
            row,
            {
                "id": "a",
                "url": "a",
                "title": "Patch Tuesday lands",
                "source": "Dark Reading",
                "category": "Security",
                "published_at": "2026-03-05T06:00:00+00:00",
                "snippet": "Microsoft shipped fixes.",
                "relevant": 1,
                "reason": "Affects the estate.",
                "summary": "Patches shipped.",
            },
        )

    def test_an_unscored_article_keeps_a_null_relevance(self):
        con = self._ready_db()
        self._ingest(con, "unscored", _NOW - timedelta(hours=1))
        self._ingest(con, "rejected", _NOW - timedelta(hours=1), relevant=0)
        self._ingest(con, "accepted", _NOW - timedelta(hours=1), relevant=1)

        relevance = {
            row["id"]: row["relevant"] for row in store.pending_articles(con, _NOW)
        }

        self.assertIsNone(relevance["unscored"])
        self.assertEqual(relevance["rejected"], 0)
        self.assertEqual(relevance["accepted"], 1)

    def test_a_missing_reason_and_summary_become_empty_strings(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1))

        row = store.pending_articles(con, _NOW)[0]

        self.assertEqual(row["reason"], "")
        self.assertEqual(row["summary"], "")

    def test_a_missing_publication_date_stays_absent(self):
        con = self._ready_db()
        store.upsert_article(
            con, {"id": "a", "title": "Bare"}, None, _NOW - timedelta(hours=1)
        )

        self.assertIsNone(store.pending_articles(con, _NOW)[0]["published_at"])

    def test_the_window_depends_on_the_instant_not_on_how_it_is_written(self):
        con = self._ready_db()
        self._ingest(con, "47h-old", _NOW - timedelta(hours=47))
        two_hours_east = _NOW.astimezone(timezone(timedelta(hours=2)))

        for label, when in (
            ("utc", _NOW),
            ("offset", two_hours_east),
            ("naive", _NOW.replace(tzinfo=None)),
        ):
            with self.subTest(now=label):
                pending = store.pending_articles(con, when)

                self.assertEqual([row["id"] for row in pending], ["47h-old"])

    def test_a_missing_snippet_becomes_an_empty_string(self):
        con = self._ready_db()
        store.upsert_article(
            con, {"id": "a", "title": "Bare"}, None, _NOW - timedelta(hours=1)
        )

        self.assertEqual(store.pending_articles(con, _NOW)[0]["snippet"], "")

    def test_a_legacy_backfilled_article_carries_a_usable_snippet(self):
        seen_at = (_NOW - timedelta(hours=1)).isoformat()
        con = self._migrated_legacy_db(seen=[("https://example.com/legacy", seen_at)])

        row = store.pending_articles(con, _NOW)[0]

        self.assertEqual(row["id"], "https://example.com/legacy")
        self.assertEqual(row["snippet"], "")


def _decision(**overrides):
    fields = {
        "run_id": None,
        "now": _NOW,
        "scope": "entity",
        "decision": "match",
        "method": "alias_exact",
    }
    fields.update(overrides)

    return fields


class TestLogDecision(_StoreTest):

    def test_a_decision_records_every_column_the_audit_reads(self):
        con = self._ready_db()
        run_id = store.start_run(con, _NOW)
        store.upsert_article(con, _article(article_id="a"), run_id, _NOW)

        decision_id = store.log_decision(
            con,
            run_id=run_id,
            now=_NOW,
            scope="event",
            decision="match",
            method="llm_adjudication",
            article_id="a",
            mention_text="Fortinet",
            entity_type="vendor",
            candidates=[{"event_id": 7, "score": 0.62}],
            chosen_id=7,
            created_id=None,
            confidence=0.62,
            threshold=0.75,
            reasoning="Same CVE and vendor.",
            evidence="a verbatim span",
            evidence_verified=1,
            model="claude-sonnet-5",
            prompt_hash="abc123",
            actor="manual",
        )

        row = con.execute(
            "SELECT * FROM decision_log WHERE decision_id = ?", (decision_id,)
        ).fetchone()

        self.assertEqual(row["run_id"], run_id)
        self.assertEqual(row["created_at"], _NOW.isoformat())
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "event")
        self.assertEqual(row["article_id"], "a")
        self.assertEqual(row["mention_text"], "Fortinet")
        self.assertEqual(row["entity_type"], "vendor")
        self.assertEqual(
            json.loads(row["candidates"]), [{"event_id": 7, "score": 0.62}]
        )
        self.assertEqual(row["chosen_id"], 7)
        self.assertIsNone(row["created_id"])
        self.assertEqual(row["decision"], "match")
        self.assertEqual(row["method"], "llm_adjudication")
        self.assertEqual(row["confidence"], 0.62)
        self.assertEqual(row["threshold"], 0.75)
        self.assertEqual(row["reasoning"], "Same CVE and vendor.")
        self.assertEqual(row["evidence"], "a verbatim span")
        self.assertEqual(row["evidence_verified"], 1)
        self.assertEqual(row["model"], "claude-sonnet-5")
        self.assertEqual(row["prompt_hash"], "abc123")

    def test_each_decision_gets_its_own_id(self):
        con = self._ready_db()

        first = store.log_decision(con, **_decision())
        second = store.log_decision(con, **_decision())

        self.assertNotEqual(first, second)

    def test_a_sparse_decision_defaults_to_a_system_actor_and_no_candidates(self):
        con = self._ready_db()

        decision_id = store.log_decision(con, **_decision())

        row = con.execute(
            "SELECT * FROM decision_log WHERE decision_id = ?", (decision_id,)
        ).fetchone()

        self.assertEqual(row["actor"], "system")
        self.assertEqual(row["candidates"], "[]")
        self.assertIsNone(row["run_id"])
        self.assertIsNone(row["article_id"])
        self.assertIsNone(row["confidence"])
        self.assertIsNone(row["evidence_verified"])

    def test_an_empty_candidate_list_is_stored_as_an_empty_json_list(self):
        con = self._ready_db()

        decision_id = store.log_decision(con, **_decision(candidates=[]))

        self.assertEqual(
            con.execute(
                "SELECT candidates FROM decision_log WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()[0],
            "[]",
        )

    def test_the_shortlist_survives_the_round_trip_as_json(self):
        con = self._ready_db()
        shortlist = [
            {"event_id": 3, "score": 0.81, "signals": {"shared_cve": True}},
            {"event_id": 9, "score": 0.34, "signals": {"shared_cve": False}},
        ]

        store.log_decision(con, **_decision(candidates=shortlist))

        stored = con.execute("SELECT candidates FROM decision_log").fetchone()[0]

        self.assertEqual(json.loads(stored), shortlist)

    def test_an_out_of_vocabulary_value_is_refused_by_the_schema(self):
        rejected = (
            ("scope", {"scope": "vibes"}),
            ("decision", {"decision": "probably"}),
            ("actor", {"actor": "robot"}),
        )

        for column, override in rejected:
            with self.subTest(column=column):
                con = self._ready_db()

                with self.assertRaises(sqlite3.IntegrityError):
                    store.log_decision(con, **_decision(**override))

                self.assertEqual(
                    con.execute("SELECT COUNT(*) FROM decision_log").fetchone()[0], 0
                )

    def test_the_documented_vocabularies_are_accepted(self):
        con = self._ready_db()

        for scope in ("entity", "event", "alias", "event_merge"):
            for decision in (
                "match",
                "new",
                "uncertain_split",
                "abstain",
                "merge",
                "reject",
            ):
                with self.subTest(scope=scope, decision=decision):
                    store.log_decision(con, **_decision(scope=scope, decision=decision))

        self.assertEqual(
            con.execute("SELECT COUNT(*) FROM decision_log").fetchone()[0], 24
        )

    def test_a_decision_cannot_cite_an_article_that_does_not_exist(self):
        con = self._ready_db()

        with self.assertRaises(sqlite3.IntegrityError):
            store.log_decision(con, **_decision(article_id="nope"))


class TestDecisions(_StoreTest):

    def _log(self, con, when, **overrides):
        return store.log_decision(con, **_decision(now=when, **overrides))

    def test_an_empty_log_reads_back_as_nothing(self):
        self.assertEqual(store.decisions(self._ready_db()), [])

    def test_decisions_come_back_newest_first(self):
        con = self._ready_db()
        middle = self._log(con, _NOW - timedelta(hours=1), mention_text="middle")
        oldest = self._log(con, _NOW - timedelta(hours=9), mention_text="oldest")
        newest = self._log(con, _NOW, mention_text="newest")

        ids = [row["decision_id"] for row in store.decisions(con)]

        self.assertEqual(ids, [newest, middle, oldest])

    def test_decisions_sharing_a_moment_keep_the_later_write_first(self):
        con = self._ready_db()
        first = self._log(con, _NOW)
        second = self._log(con, _NOW)

        ids = [row["decision_id"] for row in store.decisions(con)]

        self.assertEqual(ids, [second, first])

    def test_the_candidate_shortlist_comes_back_decoded(self):
        con = self._ready_db()
        self._log(con, _NOW, candidates=[{"event_id": 4, "score": 0.5}])

        self.assertEqual(
            store.decisions(con)[0]["candidates"], [{"event_id": 4, "score": 0.5}]
        )

    def test_a_decision_without_candidates_reads_back_as_an_empty_list(self):
        con = self._ready_db()
        self._log(con, _NOW)

        self.assertEqual(store.decisions(con)[0]["candidates"], [])

    def test_a_row_carries_the_columns_the_audit_prints(self):
        con = self._ready_db()
        self._log(
            con,
            _NOW,
            scope="event_merge",
            decision="merge",
            method="llm_adjudication",
            mention_text="Fortinet",
            chosen_id=7,
            confidence=0.93,
            reasoning="Same CVE.",
        )

        row = store.decisions(con)[0]

        self.assertEqual(row["created_at"], _NOW.isoformat())
        self.assertEqual(row["scope"], "event_merge")
        self.assertEqual(row["decision"], "merge")
        self.assertEqual(row["method"], "llm_adjudication")
        self.assertEqual(row["mention_text"], "Fortinet")
        self.assertEqual(row["chosen_id"], 7)
        self.assertEqual(row["confidence"], 0.93)
        self.assertEqual(row["reasoning"], "Same CVE.")

    def test_only_the_decisions_since_the_cutoff_are_returned(self):
        con = self._ready_db()
        self._log(con, _NOW - timedelta(days=3), mention_text="old")
        recent = self._log(con, _NOW - timedelta(hours=1), mention_text="recent")

        rows = store.decisions(con, since=_NOW - timedelta(days=1))

        self.assertEqual([row["decision_id"] for row in rows], [recent])

    def test_a_decision_exactly_at_the_cutoff_is_returned(self):
        con = self._ready_db()
        cutoff = _NOW - timedelta(days=1)
        self._log(con, cutoff)
        self._log(con, cutoff - timedelta(microseconds=1))

        self.assertEqual(len(store.decisions(con, since=cutoff)), 1)

    def test_the_cutoff_depends_on_the_instant_not_on_how_it_is_written(self):
        con = self._ready_db()
        cutoff = _NOW - timedelta(days=1)
        self._log(con, cutoff)

        for label, when in (
            ("utc", cutoff),
            ("offset", cutoff.astimezone(timezone(timedelta(hours=2)))),
            ("naive", cutoff.replace(tzinfo=None)),
        ):
            with self.subTest(since=label):
                self.assertEqual(len(store.decisions(con, since=when)), 1)

    def test_a_scope_filter_keeps_only_that_scope(self):
        con = self._ready_db()
        merge = self._log(con, _NOW, scope="event_merge", decision="merge")
        self._log(con, _NOW, scope="entity")

        rows = store.decisions(con, scope="event_merge")

        self.assertEqual([row["decision_id"] for row in rows], [merge])

    def test_the_uncertain_matches_are_the_ones_at_or_below_the_ceiling(self):
        con = self._ready_db()
        unsure = self._log(con, _NOW, confidence=0.80)
        exactly = self._log(con, _NOW, confidence=0.95)
        self._log(con, _NOW, confidence=0.96)

        rows = store.decisions(con, max_confidence=0.95)

        self.assertEqual(
            sorted(row["decision_id"] for row in rows), sorted([unsure, exactly])
        )

    def test_a_decision_without_a_confidence_is_not_an_uncertain_match(self):
        con = self._ready_db()
        self._log(con, _NOW, confidence=None)

        self.assertEqual(store.decisions(con, max_confidence=0.95), [])
        self.assertEqual(len(store.decisions(con)), 1)

    def test_the_filters_combine(self):
        con = self._ready_db()
        wanted = self._log(
            con, _NOW, scope="event_merge", decision="merge", confidence=0.5
        )
        self._log(con, _NOW, scope="entity", confidence=0.5)
        self._log(con, _NOW, scope="event_merge", decision="merge", confidence=0.99)
        self._log(
            con,
            _NOW - timedelta(days=3),
            scope="event_merge",
            decision="merge",
            confidence=0.5,
        )

        rows = store.decisions(
            con,
            since=_NOW - timedelta(days=1),
            scope="event_merge",
            max_confidence=0.9,
        )

        self.assertEqual([row["decision_id"] for row in rows], [wanted])

    def test_the_limit_keeps_the_newest_decisions(self):
        con = self._ready_db()
        for hours in range(5):
            self._log(con, _NOW - timedelta(hours=hours), mention_text=str(hours))

        rows = store.decisions(con, limit=2)

        self.assertEqual([row["mention_text"] for row in rows], ["0", "1"])

    def test_the_default_limit_is_two_hundred(self):
        con = self._ready_db()
        for _ in range(201):
            self._log(con, _NOW)

        self.assertEqual(len(store.decisions(con)), 200)
        self.assertEqual(len(store.decisions(con, limit=201)), 201)


class TestArticlesForExtraction(_StoreTest):

    def _ingest(self, con, article_id, first_seen_at, **fields):
        article = {**_article(article_id=article_id), **fields}
        store.upsert_article(con, article, None, first_seen_at)

    def test_an_empty_database_has_nothing_to_extract(self):
        self.assertEqual(store.articles_for_extraction(self._ready_db(), _NOW), [])

    def test_an_extracted_article_is_not_offered_again(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1))
        self._ingest(con, "b", _NOW - timedelta(hours=2))
        store.mark_extracted(con, "b", _NOW)

        rows = store.articles_for_extraction(con, _NOW)

        self.assertEqual([row["id"] for row in rows], ["a"])

    def test_an_emailed_article_still_needs_extracting(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1))
        store.mark_sent(con, ["a"], _NOW)

        self.assertEqual(store.pending_articles(con, _NOW), [])
        self.assertEqual(
            [row["id"] for row in store.articles_for_extraction(con, _NOW)], ["a"]
        )

    def test_an_article_the_reader_never_wanted_still_needs_extracting(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1), relevant=0)

        self.assertEqual(
            [row["id"] for row in store.articles_for_extraction(con, _NOW)], ["a"]
        )

    def test_an_article_at_the_window_edge_is_still_offered(self):
        con = self._ready_db()
        self._ingest(con, "at-the-edge", _NOW - store.DEFAULT_PENDING_AGE)

        self.assertEqual(
            [row["id"] for row in store.articles_for_extraction(con, _NOW)],
            ["at-the-edge"],
        )

    def test_an_article_a_moment_past_the_window_is_dropped(self):
        con = self._ready_db()
        self._ingest(
            con,
            "a-moment-older",
            _NOW - store.DEFAULT_PENDING_AGE - timedelta(microseconds=1),
        )

        self.assertEqual(store.articles_for_extraction(con, _NOW), [])

    def test_the_default_window_is_the_published_constant(self):
        con = self._ready_db()
        self._ingest(con, "inside", _NOW - timedelta(days=1))
        self._ingest(con, "outside", _NOW - timedelta(days=3))

        self.assertEqual(
            store.articles_for_extraction(con, _NOW),
            store.articles_for_extraction(con, _NOW, store.DEFAULT_PENDING_AGE),
        )
        self.assertEqual(
            [row["id"] for row in store.articles_for_extraction(con, _NOW)], ["inside"]
        )

    def test_a_custom_window_overrides_the_default(self):
        con = self._ready_db()
        self._ingest(con, "three-days-old", _NOW - timedelta(days=3))

        self.assertEqual(store.articles_for_extraction(con, _NOW), [])
        self.assertEqual(
            [
                row["id"]
                for row in store.articles_for_extraction(con, _NOW, timedelta(days=7))
            ],
            ["three-days-old"],
        )

    def test_the_window_depends_on_the_instant_not_on_how_it_is_written(self):
        con = self._ready_db()
        self._ingest(con, "47h-old", _NOW - timedelta(hours=47))
        two_hours_east = _NOW.astimezone(timezone(timedelta(hours=2)))

        for label, when in (
            ("utc", _NOW),
            ("offset", two_hours_east),
            ("naive", _NOW.replace(tzinfo=None)),
        ):
            with self.subTest(now=label):
                rows = store.articles_for_extraction(con, when)

                self.assertEqual([row["id"] for row in rows], ["47h-old"])

    def test_articles_are_returned_oldest_first(self):
        con = self._ready_db()
        self._ingest(con, "newest", _NOW - timedelta(hours=1))
        self._ingest(con, "oldest", _NOW - timedelta(hours=9))
        self._ingest(con, "middle", _NOW - timedelta(hours=5))

        rows = store.articles_for_extraction(con, _NOW)

        self.assertEqual([row["id"] for row in rows], ["oldest", "middle", "newest"])

    def test_articles_sharing_a_timestamp_are_ordered_by_id(self):
        con = self._ready_db()
        same_moment = _NOW - timedelta(hours=1)
        for article_id in ("c", "a", "b"):
            self._ingest(con, article_id, same_moment)

        rows = store.articles_for_extraction(con, _NOW)

        self.assertEqual([row["id"] for row in rows], ["a", "b", "c"])

    def test_an_article_carries_the_body_extraction_reads(self):
        con = self._ready_db()
        self._ingest(
            con,
            "a",
            _NOW - timedelta(hours=1),
            published_at="2026-03-05T06:00:00+00:00",
            body="The full article text.",
        )

        row = store.articles_for_extraction(con, _NOW)[0]

        self.assertEqual(
            row,
            {
                "id": "a",
                "url": "a",
                "title": "Patch Tuesday lands",
                "source": "Dark Reading",
                "category": "Security",
                "published_at": "2026-03-05T06:00:00+00:00",
                "snippet": "Microsoft shipped fixes.",
                "body": "The full article text.",
                "body_fetched_at": None,
                "relevant": None,
                "reason": "",
                "summary": "",
            },
        )

    def test_an_article_says_whether_its_body_was_ever_fetched(self):
        con = self._ready_db()
        self._ingest(con, "never-tried", _NOW - timedelta(hours=2))
        self._ingest(
            con,
            "tried-once",
            _NOW - timedelta(hours=1),
            body_fetched_at=_NOW.isoformat(),
        )

        rows = {
            row["id"]: row["body_fetched_at"]
            for row in store.articles_for_extraction(con, _NOW)
        }

        self.assertIsNone(rows["never-tried"])
        self.assertEqual(rows["tried-once"], _NOW.isoformat())

    def test_a_pruned_body_becomes_an_empty_string(self):
        con = self._ready_db()
        self._ingest(con, "a", _NOW - timedelta(hours=1))

        self.assertEqual(store.articles_for_extraction(con, _NOW)[0]["body"], "")


class TestPipelineMarkers(_StoreTest):

    def _two_articles(self):
        con = self._ready_db()
        store.upsert_article(con, _article(article_id="a"), None, _NOW)
        store.upsert_article(con, _article(article_id="b"), None, _NOW)

        return con

    def test_extraction_stamps_only_the_named_article(self):
        con = self._two_articles()

        store.mark_extracted(con, "a", _NOW)

        rows = dict(con.execute("SELECT article_id, extracted_at FROM articles"))

        self.assertEqual(rows["a"], _NOW.isoformat())
        self.assertIsNone(rows["b"])

    def test_resolution_stamps_only_the_named_article(self):
        con = self._two_articles()

        store.mark_resolved(con, "a", _NOW)

        rows = dict(con.execute("SELECT article_id, resolved_at FROM articles"))

        self.assertEqual(rows["a"], _NOW.isoformat())
        self.assertIsNone(rows["b"])

    def test_the_two_markers_are_independent(self):
        con = self._two_articles()

        store.mark_extracted(con, "a", _NOW)

        row = con.execute(
            "SELECT extracted_at, resolved_at FROM articles WHERE article_id = 'a'"
        ).fetchone()

        self.assertEqual(row["extracted_at"], _NOW.isoformat())
        self.assertIsNone(row["resolved_at"])

    def test_resolution_does_not_claim_extraction(self):
        con = self._two_articles()

        store.mark_resolved(con, "a", _NOW)

        row = con.execute(
            "SELECT extracted_at, resolved_at FROM articles WHERE article_id = 'a'"
        ).fetchone()

        self.assertIsNone(row["extracted_at"])
        self.assertEqual(row["resolved_at"], _NOW.isoformat())


class TestRareTerms(_StoreTest):

    def _ingest(self, con, article_id, title, when=None, snippet=""):
        store.upsert_article(
            con,
            {"id": article_id, "title": title, "snippet": snippet},
            None,
            _NOW - timedelta(hours=1) if when is None else when,
        )

    def _corpus(self, con, count, *, prefix="a", when=None):
        for n in range(count):
            self._ingest(con, f"{prefix}{n}", f"security story {n}", when=when)

    def test_an_empty_corpus_keeps_nothing(self):
        con = self._ready_db()

        self.assertEqual(
            store.rare_terms(con, ["fortinet"], _NOW - timedelta(days=7)), []
        )

    def test_no_terms_keeps_nothing(self):
        con = self._ready_db()
        self._corpus(con, 5)

        self.assertEqual(store.rare_terms(con, [], _NOW - timedelta(days=7)), [])

    def test_a_term_in_every_article_is_dropped(self):
        con = self._ready_db()
        self._corpus(con, 5)
        self._ingest(con, "rare", "security Fortinet FortiGate advisory")

        kept = store.rare_terms(con, ["security", "fortinet"], _NOW - timedelta(days=7))

        self.assertEqual(kept, ["fortinet"])

    def test_a_term_exactly_at_the_share_ceiling_is_kept(self):
        con = self._ready_db()
        self._corpus(con, 4)
        self._ingest(con, "rare", "security fortinet")

        self.assertEqual(
            store.rare_terms(con, ["fortinet"], _NOW - timedelta(days=7)), ["fortinet"]
        )

    def test_a_term_a_hair_over_the_share_ceiling_is_dropped(self):
        con = self._ready_db()
        self._corpus(con, 3)
        self._ingest(con, "rare", "security fortinet")

        self.assertEqual(
            store.rare_terms(con, ["fortinet"], _NOW - timedelta(days=7)), []
        )

    def test_the_share_ceiling_is_configurable(self):
        con = self._ready_db()
        self._corpus(con, 3)
        self._ingest(con, "rare", "security fortinet")

        self.assertEqual(
            store.rare_terms(
                con, ["fortinet"], _NOW - timedelta(days=7), max_share=0.25
            ),
            ["fortinet"],
        )

    def test_the_rarest_term_comes_first(self):
        con = self._ready_db()
        self._corpus(con, 20)
        self._ingest(con, "x1", "security fortigate advisory")
        self._ingest(con, "x2", "security fortigate roundup")
        self._ingest(con, "x3", "security cve-2026-0001 advisory")

        kept = store.rare_terms(
            con, ["fortigate", "cve-2026-0001"], _NOW - timedelta(days=7)
        )

        self.assertEqual(kept, ["cve-2026-0001", "fortigate"])

    def test_terms_that_are_equally_rare_are_ordered_alphabetically(self):
        con = self._ready_db()
        self._corpus(con, 20)
        self._ingest(con, "x1", "security zebra alpha")

        kept = store.rare_terms(con, ["zebra", "alpha"], _NOW - timedelta(days=7))

        self.assertEqual(kept, ["alpha", "zebra"])

    def test_a_repeated_term_is_only_kept_once(self):
        con = self._ready_db()
        self._corpus(con, 20)
        self._ingest(con, "x1", "security fortigate")

        kept = store.rare_terms(
            con, ["fortigate", "fortigate"], _NOW - timedelta(days=7)
        )

        self.assertEqual(kept, ["fortigate"])

    def test_only_the_rarest_eight_terms_survive_by_default(self):
        con = self._ready_db()
        self._corpus(con, 40)
        terms = [f"term{n:02d}" for n in range(10)]
        for n, term in enumerate(terms):
            for copy in range(n + 1):
                self._ingest(con, f"x{n}-{copy}", f"security {term}")

        kept = store.rare_terms(con, terms, _NOW - timedelta(days=7))

        self.assertEqual(kept, terms[:8])

    def test_the_limit_is_configurable(self):
        con = self._ready_db()
        self._corpus(con, 40)
        terms = [f"term{n:02d}" for n in range(10)]
        for n, term in enumerate(terms):
            for copy in range(n + 1):
                self._ingest(con, f"x{n}-{copy}", f"security {term}")

        kept = store.rare_terms(con, terms, _NOW - timedelta(days=7), limit=2)

        self.assertEqual(kept, terms[:2])

    def test_an_old_article_does_not_make_a_term_look_common(self):
        con = self._ready_db()
        old = _NOW - timedelta(days=30)
        for n in range(20):
            self._ingest(con, f"old{n}", "security fortigate", when=old)
        self._corpus(con, 4)
        self._ingest(con, "recent", "security fortigate")

        kept = store.rare_terms(con, ["fortigate"], _NOW - timedelta(days=7))

        self.assertEqual(kept, ["fortigate"])

    def test_an_old_article_does_not_pad_the_corpus_a_term_is_measured_against(self):
        con = self._ready_db()
        self._corpus(con, 20, prefix="old", when=_NOW - timedelta(days=30))
        self._corpus(con, 3)
        self._ingest(con, "recent", "security fortigate")

        kept = store.rare_terms(con, ["fortigate"], _NOW - timedelta(days=7))

        self.assertEqual(kept, [])

    def test_the_corpus_edge_is_inclusive(self):
        con = self._ready_db()
        since = _NOW - timedelta(days=7)
        self._corpus(con, 4, when=since)
        self._ingest(con, "at-the-edge", "security fortigate", when=since)

        self.assertEqual(store.rare_terms(con, ["fortigate"], since), ["fortigate"])

    def test_the_cutoff_depends_on_the_instant_not_on_how_it_is_written(self):
        con = self._ready_db()
        since = _NOW - timedelta(days=7)
        self._corpus(con, 4, when=since)
        self._ingest(con, "rare", "security fortinet", when=since)

        for label, when in (
            ("utc", since),
            ("offset", since.astimezone(timezone(timedelta(hours=2)))),
            ("naive", since.replace(tzinfo=None)),
        ):
            with self.subTest(since=label):
                self.assertEqual(
                    store.rare_terms(con, ["fortinet"], when), ["fortinet"]
                )

    def test_a_term_that_is_an_fts_operator_does_not_break_the_query(self):
        con = self._ready_db()
        self._corpus(con, 20)
        self._ingest(con, "x1", "Fortinet AND NEAR OR NOT quoted")

        kept = store.rare_terms(
            con,
            ["AND", "NEAR", "OR", "NOT", "*", '"', 'say "hi"', ""],
            _NOW - timedelta(days=7),
        )

        self.assertIn("AND", kept)
        self.assertIn("NEAR", kept)


class TestFtsScores(_StoreTest):

    def _ingest(self, con, article_id, title, snippet=""):
        store.upsert_article(
            con, {"id": article_id, "title": title, "snippet": snippet}, None, _NOW
        )

    def test_no_terms_never_touches_the_database(self):
        con = self._ready_db()
        counted = _CountingConnection(con)

        self.assertEqual(store.fts_scores(counted, []), {})
        self.assertEqual(counted.executed, 0)

    def test_terms_nothing_matches_score_nothing(self):
        con = self._ready_db()
        self._ingest(con, "a", "Quiet week")

        self.assertEqual(store.fts_scores(con, ["fortigate"]), {})

    def test_a_lone_match_carries_no_discriminating_evidence(self):
        con = self._ready_db()
        self._ingest(con, "a", "Fortinet FortiGate advisory")
        self._ingest(con, "b", "Quiet week")

        self.assertEqual(store.fts_scores(con, ["fortigate"]), {"a": 0.0})

    def test_a_lone_match_cannot_shortlist_a_candidate_on_its_own(self):
        con = self._ready_db()
        self._ingest(con, "a", "Fortinet FortiGate advisory")

        lone = store.fts_scores(con, ["fortigate"])["a"]

        self.assertLess(
            scoring.score(scoring.Signals(fts_score=lone)), scoring.SHORTLIST_FLOOR
        )

    def test_rows_that_all_score_alike_discriminate_between_nothing(self):
        con = self._ready_db()
        for article_id in ("a", "b", "c"):
            self._ingest(con, article_id, "Fortinet FortiGate advisory")

        self.assertEqual(
            store.fts_scores(con, ["fortigate"]), {"a": 0.0, "b": 0.0, "c": 0.0}
        )

    def test_the_best_match_scores_one_and_the_worst_scores_zero(self):
        con = self._ready_db()
        self._ingest(
            con, "both", "Fortinet VPN flaw", snippet="Quiet operators exploit"
        )
        self._ingest(con, "one", "Fortinet VPN flaw", snippet="Nothing else here")
        self._ingest(con, "other", "Quiet week", snippet="calm")

        scores = store.fts_scores(con, ["fortinet", "quiet"])

        self.assertEqual(scores["both"], 1.0)
        self.assertEqual(scores["one"], 0.0)
        self.assertGreater(scores["other"], 0.0)
        self.assertLess(scores["other"], 1.0)

    def test_every_score_lands_inside_the_unit_range(self):
        con = self._ready_db()
        for n in range(6):
            self._ingest(con, f"a{n}", "Fortinet advisory " * (n + 1))

        scores = store.fts_scores(con, ["fortinet", "advisory"])

        self.assertEqual(len(scores), 6)
        for article_id, value in scores.items():
            with self.subTest(article_id=article_id):
                self.assertGreaterEqual(value, 0.0)
                self.assertLessEqual(value, 1.0)

    def test_an_article_matching_only_one_term_still_scores(self):
        con = self._ready_db()
        self._ingest(con, "a", "Fortinet advisory")
        self._ingest(con, "b", "Quiet week")

        self.assertEqual(set(store.fts_scores(con, ["fortinet", "quiet"])), {"a", "b"})

    def test_the_article_being_matched_is_excluded_from_its_own_candidates(self):
        con = self._ready_db()
        self._ingest(con, "self", "Fortinet advisory")
        self._ingest(con, "other", "Fortinet advisory")

        scores = store.fts_scores(con, ["fortinet"], exclude_article_id="self")

        self.assertEqual(set(scores), {"other"})

    def test_excluding_nothing_keeps_every_match(self):
        con = self._ready_db()
        self._ingest(con, "a", "Fortinet advisory")
        self._ingest(con, "b", "Fortinet roundup")

        self.assertEqual(set(store.fts_scores(con, ["fortinet"])), {"a", "b"})

    def test_the_limit_keeps_the_best_matches(self):
        con = self._ready_db()
        self._ingest(
            con, "both", "Fortinet VPN flaw", snippet="Quiet operators exploit"
        )
        self._ingest(con, "one", "Fortinet VPN flaw", snippet="Nothing else here")
        self._ingest(con, "other", "Quiet week", snippet="calm")

        scores = store.fts_scores(con, ["fortinet", "quiet"], limit=2)

        self.assertEqual(set(scores), {"both", "other"})

    def test_the_default_limit_is_fifty(self):
        con = self._ready_db()
        for n in range(60):
            self._ingest(con, f"a{n:02d}", "Fortinet advisory")

        self.assertEqual(len(store.fts_scores(con, ["fortinet"])), 50)

    def test_a_term_that_is_an_fts_operator_does_not_break_the_query(self):
        con = self._ready_db()
        self._ingest(con, "a", "Fortinet AND NEAR OR NOT quoted")

        self.assertEqual(store.fts_scores(con, ["AND", "*", 'say "hi"']), {"a": 0.0})


if __name__ == "__main__":
    unittest.main()
