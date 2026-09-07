"""Tests for kb.py — the read-only knowledge-base inspection CLI."""

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import actions
import emission
import kb
import naming
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
ISO = NOW.isoformat()
EXPIRES = (NOW + timedelta(days=14)).isoformat()
UTC_MIDNIGHT = datetime(2026, 9, 1, tzinfo=timezone.utc)


def _article(
    article_id="https://example.com/a",
    title="Ransomware crew hits a hospital",
    source="Dark Reading",
    category="Security",
    published_at="2026-09-06T09:00:00+00:00",
    relevant=None,
    sent_at=None,
):
    return {
        "id": article_id,
        "url": article_id,
        "title": title,
        "source": source,
        "category": category,
        "published_at": published_at,
        "relevant": relevant,
        "sent_at": sent_at,
    }


def _row(first_seen_at="2026-09-06T08:00:00+00:00", **overrides):
    article = _article(**overrides)

    return {
        "id": article["id"],
        "title": article["title"],
        "url": article["url"],
        "source": article["source"],
        "category": article["category"],
        "published_at": article["published_at"],
        "first_seen_at": first_seen_at,
        "relevant": article["relevant"],
        "sent_at": article["sent_at"],
    }


class _DBCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "state.db")
        self.con = store.connect(self.db_path)
        self.addCleanup(self.con.close)

    def migrate(self):
        store.migrate(self.con)

    def fresh_db(self):
        con = store.connect(":memory:")
        self.addCleanup(con.close)
        store.migrate(con)

        return con

    def add_to(self, con, first_seen_at, **overrides):
        store.upsert_article(
            con, _article(**overrides), None, datetime.fromisoformat(first_seen_at)
        )

    def add(self, first_seen_at, **overrides):
        self.add_to(self.con, first_seen_at, **overrides)

    def user_version(self):
        con = store.connect(self.db_path)
        self.addCleanup(con.close)

        return con.execute("PRAGMA user_version").fetchone()[0]

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(argv)

        return code, out.getvalue(), err.getvalue()


class TestParseSinceDurations(unittest.TestCase):
    def test_each_unit_subtracts_its_own_span(self):
        cases = [
            ("30m", timedelta(minutes=30)),
            ("24h", timedelta(hours=24)),
            ("7d", timedelta(days=7)),
            ("2w", timedelta(weeks=2)),
            ("1m", timedelta(minutes=1)),
            ("0d", timedelta(0)),
        ]
        for value, span in cases:
            with self.subTest(value=value):
                self.assertEqual(kb.parse_since(value, NOW), NOW - span)

    def test_multi_digit_durations_are_read_whole(self):
        self.assertEqual(kb.parse_since("365d", NOW), NOW - timedelta(days=365))


class TestParseSinceISO(unittest.TestCase):
    def test_bare_date_becomes_utc_midnight(self):
        self.assertEqual(kb.parse_since("2026-09-01", NOW), UTC_MIDNIGHT)

    def test_naive_datetime_is_read_as_utc(self):
        self.assertEqual(
            kb.parse_since("2026-09-01T04:00:00", NOW),
            datetime(2026, 9, 1, 4, 0, tzinfo=timezone.utc),
        )

    def test_offset_is_preserved(self):
        parsed = kb.parse_since("2026-09-01T04:00:00+02:00", NOW)
        self.assertEqual(parsed.utcoffset(), timedelta(hours=2))
        self.assertEqual(parsed, datetime(2026, 9, 1, 2, 0, tzinfo=timezone.utc))

    def test_iso_value_ignores_now(self):
        later = NOW + timedelta(days=900)
        self.assertEqual(kb.parse_since("2026-09-01", later), UTC_MIDNIGHT)


class TestParseSinceRejections(unittest.TestCase):
    def test_rejects_and_names_the_offending_value(self):
        values = [
            "-7d",
            "",
            "7",
            "d",
            "7x",
            "7 d",
            "7days",
            "7d ago",
            "1w2d",
            "next tuesday",
            "1.5d",
        ]
        for value in values:
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    kb.parse_since(value, NOW)

                self.assertIn(repr(value), str(caught.exception))

    def test_rejects_a_duration_no_calendar_can_hold(self):
        for value in ("1000000d", "99999999999d"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError) as caught:
                    kb.parse_since(value, NOW)

                self.assertIn(repr(value), str(caught.exception))


class TestArticlesSince(_DBCase):
    def setUp(self):
        super().setUp()
        self.migrate()

    def test_boundary_is_inclusive_and_older_rows_are_dropped(self):
        self.add("2026-09-01T00:00:00+00:00", article_id="at-boundary")
        self.add("2026-08-31T23:59:59+00:00", article_id="before")
        self.add("2026-09-02T00:00:00+00:00", article_id="after")

        found = [row["id"] for row in kb.articles_since(self.con, UTC_MIDNIGHT)]

        self.assertEqual(found, ["after", "at-boundary"])

    def test_newest_first_then_article_id(self):
        for order in (("a-tie", "b-tie"), ("b-tie", "a-tie")):
            with self.subTest(inserted=order):
                con = self.fresh_db()
                for article_id in order:
                    self.add_to(con, "2026-09-05T00:00:00+00:00", article_id=article_id)
                self.add_to(con, "2026-09-06T00:00:00+00:00", article_id="newest")

                found = [row["id"] for row in kb.articles_since(con, UTC_MIDNIGHT)]

                self.assertEqual(found, ["newest", "a-tie", "b-tie"])

    def test_a_since_carrying_an_offset_selects_by_instant(self):
        self.add("2026-09-01T03:00:00+00:00", article_id="an-hour-after-the-cutoff")

        found = kb.articles_since(
            self.con, datetime.fromisoformat("2026-09-01T04:00:00+02:00")
        )

        self.assertEqual([row["id"] for row in found], ["an-hour-after-the-cutoff"])

    def test_a_since_carrying_an_offset_still_drops_older_rows(self):
        self.add("2026-09-10T02:00:00+00:00", article_id="before-the-cutoff")

        found = kb.articles_since(
            self.con, datetime.fromisoformat("2026-09-10T00:00:00-05:00")
        )

        self.assertEqual(found, [])

    def test_row_carries_the_documented_keys_and_values(self):
        self.add(
            "2026-09-05T00:00:00+00:00",
            article_id="https://example.com/one",
            title="Hospital hit by ransomware",
            source="Dark Reading",
            category="Security",
            published_at="2026-09-04T09:00:00+00:00",
            relevant=1,
            sent_at="2026-09-05T06:00:00+00:00",
        )

        (row,) = kb.articles_since(self.con, UTC_MIDNIGHT)

        self.assertEqual(
            row,
            {
                "id": "https://example.com/one",
                "title": "Hospital hit by ransomware",
                "url": "https://example.com/one",
                "source": "Dark Reading",
                "category": "Security",
                "published_at": "2026-09-04T09:00:00+00:00",
                "first_seen_at": "2026-09-05T00:00:00+00:00",
                "relevant": 1,
                "sent_at": "2026-09-05T06:00:00+00:00",
            },
        )

    def test_unscored_article_keeps_a_null_relevant(self):
        self.add("2026-09-05T00:00:00+00:00")

        (row,) = kb.articles_since(self.con, UTC_MIDNIGHT)

        self.assertIsNone(row["relevant"])
        self.assertIsNone(row["sent_at"])

    def test_no_matching_articles_returns_an_empty_list(self):
        self.assertEqual(kb.articles_since(self.con, UTC_MIDNIGHT), [])


class TestRenderArticlesText(unittest.TestCase):
    def test_line_carries_the_scannable_fields(self):
        rendered = kb.render_articles(
            [
                _row(
                    first_seen_at="2026-09-05T07:30:00+00:00",
                    title="Hospital hit by ransomware",
                    source="Dark Reading",
                    category="Security",
                )
            ],
            "text",
        )

        for expected in [
            "2026-09-05",
            "Security",
            "Dark Reading",
            "Hospital hit by ransomware",
        ]:
            with self.subTest(expected=expected):
                self.assertIn(expected, rendered)

    def test_marker_names_the_scoring_and_sending_state(self):
        cases = [
            (None, None, "unscored"),
            (0, None, "not-relevant"),
            (1, None, "relevant"),
            (1, "2026-09-05T06:00:00+00:00", "sent"),
        ]
        for relevant, sent_at, marker in cases:
            with self.subTest(marker=marker):
                rendered = kb.render_articles(
                    [_row(relevant=relevant, sent_at=sent_at)], "text"
                )

                self.assertIn(marker, rendered.splitlines()[0])

    def test_a_blank_category_and_source_render_as_placeholders(self):
        rendered = kb.render_articles([_row(category="", source="")], "text")

        self.assertEqual(
            rendered.splitlines()[0].split(),
            [
                "2026-09-06",
                "unscored",
                "-",
                "-",
                *"Ransomware crew hits a hospital".split(),
            ],
        )

    def test_a_relevant_unsent_article_is_not_marked_sent(self):
        rendered = kb.render_articles([_row(relevant=1)], "text")

        self.assertNotIn("sent", rendered.splitlines()[0])

    def test_one_line_per_article_plus_a_count_line(self):
        rows = [_row(article_id=f"id-{n}") for n in range(3)]

        rendered = kb.render_articles(rows, "text")

        self.assertEqual(len(rendered.splitlines()), 4)
        self.assertIn("3 articles", rendered.splitlines()[-1])

    def test_empty_renders_a_zero_count(self):
        self.assertIn("0 articles", kb.render_articles([], "text"))


class TestRenderArticlesJSON(unittest.TestCase):
    def test_json_round_trips_the_rows_in_order(self):
        rows = [_row(article_id="zulu"), _row(article_id="alpha")]

        self.assertEqual(json.loads(kb.render_articles(rows, "json")), rows)

    def test_json_keeps_the_key_order_of_the_rows(self):
        rendered = kb.render_articles([_row()], "json")

        self.assertEqual(list(json.loads(rendered)[0]), list(_row()))

    def test_empty_renders_an_empty_json_array(self):
        self.assertEqual(json.loads(kb.render_articles([], "json")), [])


class TestMainArticles(_DBCase):
    def setUp(self):
        super().setUp()
        self.migrate()

    def test_prints_matching_articles_as_text(self):
        self.add("2026-09-05T00:00:00+00:00", title="Hospital hit by ransomware")
        self.add(
            "2026-08-01T00:00:00+00:00", article_id="too-old", title="Ancient history"
        )

        code, out, err = self.run_cli(
            ["articles", "--since", "2026-09-01", "--db", self.db_path]
        )

        self.assertEqual(code, 0)
        self.assertIn("Hospital hit by ransomware", out)
        self.assertNotIn("Ancient history", out)
        self.assertIn("1 articles", out)
        self.assertEqual(err, "")

    def test_json_format_prints_parseable_output(self):
        self.add("2026-09-05T00:00:00+00:00", article_id="https://example.com/one")

        code, out, _ = self.run_cli(
            [
                "articles",
                "--since",
                "2026-09-01",
                "--db",
                self.db_path,
                "--format",
                "json",
            ]
        )

        self.assertEqual(code, 0)
        self.assertEqual(
            [row["id"] for row in json.loads(out)], ["https://example.com/one"]
        )

    def test_relative_since_reaches_recent_articles(self):
        self.add(datetime.now(timezone.utc).isoformat(), title="Fresh off the wire")

        code, out, _ = self.run_cli(["articles", "--since", "1d", "--db", self.db_path])

        self.assertEqual(code, 0)
        self.assertIn("Fresh off the wire", out)

    def test_empty_database_still_succeeds(self):
        code, out, _ = self.run_cli(
            ["articles", "--since", "2026-09-01", "--db", self.db_path]
        )

        self.assertEqual(code, 0)
        self.assertIn("0 articles", out)

    def test_bad_since_reports_the_value_on_stderr(self):
        code, out, err = self.run_cli(
            ["articles", "--since", "yesterday", "--db", self.db_path]
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("yesterday", err)


class TestMainSchemaGuard(_DBCase):
    def test_an_unmigrated_database_is_reported_not_migrated(self):
        code, out, err = self.run_cli(
            ["articles", "--since", "2026-09-01", "--db", self.db_path]
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("digest.py", err)
        self.assertEqual(self.user_version(), 0)

    def test_the_schema_before_this_one_is_reported_by_its_version(self):
        self.con.execute(f"PRAGMA user_version = {store.SCHEMA_VERSION - 1}")
        self.con.commit()

        code, out, err = self.run_cli(
            ["articles", "--since", "2026-09-01", "--db", self.db_path]
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"schema v{store.SCHEMA_VERSION - 1}", err)
        self.assertIn("digest.py", err)

    def test_a_migrated_database_passes_the_guard(self):
        self.migrate()

        code, _, err = self.run_cli(
            ["articles", "--since", "2026-09-01", "--db", self.db_path]
        )

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(self.user_version(), store.SCHEMA_VERSION)


class TestReadOnlyAccess(unittest.TestCase):
    """kb.py reports on the database; it must never write to it."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.db_path = os.path.join(self.dir, "state.db")

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(argv)

        return code, out.getvalue(), err.getvalue()

    def _fingerprint(self):
        digest = hashlib.sha256(Path(self.db_path).read_bytes()).hexdigest()

        return digest, sorted(os.listdir(self.dir))

    def _seed(self):
        con = sqlite3.connect(self.db_path)
        store.migrate(con)
        con.close()

    def test_reading_leaves_the_database_file_byte_identical(self):
        self._seed()
        before = self._fingerprint()

        code, _, err = self.run_cli(["articles", "--since", "7d", "--db", self.db_path])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(self._fingerprint(), before)

    def test_a_missing_database_is_reported_and_never_created(self):
        missing = os.path.join(self.dir, "typo.db")

        code, out, err = self.run_cli(["articles", "--since", "7d", "--db", missing])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("typo.db", err)
        self.assertEqual(os.listdir(self.dir), [])


class TestMainParser(unittest.TestCase):
    def test_an_unknown_subcommand_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                kb.main(["reticulate", "1", "2"])

        self.assertNotEqual(caught.exception.code, 0)

    def test_a_missing_subcommand_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                kb.main([])

        self.assertNotEqual(caught.exception.code, 0)

    def test_the_default_database_is_the_repo_state_db(self):
        self.assertEqual(kb.DB_PATH.name, "state.db")
        self.assertEqual(kb.DB_PATH.parent, Path(kb.__file__).parent)


class _KBCase(unittest.TestCase):
    """A migrated database on disk, seeded directly, driven through `kb.main`.

    The seeding connection is a plain `sqlite3.connect`, never `store.connect`:
    that leaves the file in its default journal mode, so a read command that
    wrongly opened a writable handle would flip it to WAL and be caught by the
    byte-identical checks below.
    """

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name
        self.db_path = os.path.join(self.dir, "state.db")
        self.con = sqlite3.connect(self.db_path)
        self.con.row_factory = sqlite3.Row
        self.addCleanup(self.con.close)
        store.migrate(self.con)

    def run_kb(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main([*argv, "--db", self.db_path])

        return code, out.getvalue(), err.getvalue()

    def insert(self, table, fields):
        # The column names are this fixture's own literals, never data under test.
        columns = ", ".join(fields)
        placeholders = ", ".join("?" * len(fields))
        cur = self.con.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",  # nosec B608
            list(fields.values()),
        )
        self.con.commit()

        return cur.lastrowid

    def entity(self, entity_type="actor", name="APT29", **columns):
        fields = {
            "entity_type": entity_type,
            "canonical_name": name,
            "name_norm": None if entity_type == "event" else naming.name_norm(name),
            "first_seen_at": ISO,
            "last_seen_at": ISO,
        }
        fields.update(columns)

        return self.insert("entities", fields)

    def event(self, title="FortiOS SSL-VPN flaw", **columns):
        event_id = self.entity("event", title)
        fields = {
            "event_id": event_id,
            "title": title,
            "kind": "vulnerability",
            "state": "developing",
            "created_at": ISO,
            "first_activity_at": ISO,
            "last_activity_at": ISO,
        }
        fields.update(columns)
        self.insert("events", fields)

        return event_id

    def article(self, article_id="a1", title="Fortinet patches SSL-VPN flaw"):
        store.upsert_article(
            self.con,
            {
                "id": article_id,
                "url": f"https://example.com/{article_id}",
                "title": title,
                "source": "BleepingComputer",
                "category": "Security",
                "published_at": "2026-09-06T09:00:00+00:00",
            },
            None,
            NOW,
        )

        return article_id

    def alias(self, entity_id, alias, status="provisional", provenance="manual"):
        return self.insert(
            "entity_aliases",
            {
                "entity_id": entity_id,
                "alias": alias,
                "alias_norm": naming.name_norm(alias),
                "provenance": provenance,
                "status": status,
                "created_at": ISO,
            },
        )

    def action(self, event_id=None, text="Upgrade to FortiOS 7.4.7", **columns):
        fields = {
            "event_id": event_id,
            "condition": "if you run FortiOS SSL-VPN",
            "text": text,
            "verification": "confirm your build is >= 7.4.7",
            "why": "Fortinet says the flaw is exploited in the wild",
            "fingerprint": f"fp-{text}",
            "action_class": "patch",
            "urgency": "watch",
            "state": "open",
            "created_at": ISO,
            "expires_at": EXPIRES,
        }
        fields.update(columns)

        return self.insert("actions", fields)

    def entity_rows(self):
        return [
            tuple(row)
            for row in self.con.execute("SELECT * FROM entities ORDER BY entity_id")
        ]

    def column(self, entity_id, name):
        return self.con.execute(
            f"SELECT {name} FROM entities WHERE entity_id = ?",  # nosec B608
            (entity_id,),
        ).fetchone()[0]

    def decision_rows(self):
        return [
            dict(row)
            for row in self.con.execute(
                "SELECT * FROM decision_log ORDER BY decision_id"
            )
        ]


class TestShow(_KBCase):
    def test_an_actor_ref_renders_that_actors_dossier(self):
        self.entity(name="APT29", status="confirmed")

        code, out, err = self.run_kb(["show", "actor:APT29"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("APT29 — actor", out)
        self.assertIn("citations (0):", out)

    def test_a_cve_ref_reaches_the_vulnerability(self):
        entity_id = self.entity("vulnerability", "CVE-2026-1234")
        self.insert(
            "vulnerabilities", {"entity_id": entity_id, "cve_id": "CVE-2026-1234"}
        )

        code, out, _ = self.run_kb(["show", "cve:CVE-2026-1234"])

        self.assertEqual(code, 0)
        self.assertIn("CVE-2026-1234 — vulnerability", out)

    def test_an_event_ref_renders_by_id(self):
        event_id = self.event(title="Hospital ransomware")

        code, out, _ = self.run_kb(["show", f"event:{event_id}"])

        self.assertEqual(code, 0)
        self.assertIn("Hospital ransomware — event", out)

    def test_an_alias_reaches_the_entity_it_names(self):
        entity_id = self.entity(name="APT29")
        self.alias(entity_id, "Cozy Bear", status="confirmed")

        code, out, _ = self.run_kb(["show", "actor:Cozy Bear"])

        self.assertEqual(code, 0)
        self.assertIn("APT29 — actor", out)

    def test_json_format_round_trips(self):
        entity_id = self.entity(name="APT29")

        code, out, _ = self.run_kb(["show", "actor:APT29", "--format", "json"])

        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["entity_id"], entity_id)

    def test_markdown_format_leads_with_a_heading(self):
        self.entity(name="APT29")

        code, out, _ = self.run_kb(["show", "actor:APT29", "--format", "md"])

        self.assertEqual(code, 0)
        self.assertIn("# APT29", out)

    def test_a_merged_entity_shows_the_survivor(self):
        survivor = self.entity(name="APT29")
        absorbed = self.entity(name="Dukes")
        self.con.execute(
            "UPDATE entities SET merged_into = ?, status = 'merged' WHERE entity_id = ?",
            (survivor, absorbed),
        )
        self.con.commit()

        code, out, _ = self.run_kb(["show", "actor:Dukes"])

        self.assertEqual(code, 0)
        self.assertIn(f"APT29 — actor #{survivor}", out)

    def test_an_unknown_ref_is_reported_on_stderr(self):
        code, out, err = self.run_kb(["show", "actor:APT29"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("actor:APT29", err)

    def test_a_malformed_ref_names_what_was_expected(self):
        code, out, err = self.run_kb(["show", "wizard:merlin"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("wizard:merlin", err)
        self.assertIn("actor:<value>", err)

    def test_an_ambiguous_ref_names_both_candidates(self):
        first = self.entity(name="APT29")
        second = self.entity(name="Turla")
        self.alias(first, "The Bears", status="confirmed")
        self.alias(second, "The Bears", status="confirmed")

        code, out, err = self.run_kb(["show", "actor:The Bears"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("APT29", err)
        self.assertIn("Turla", err)


class TestList(_KBCase):
    def test_entities_are_listed_newest_activity_first(self):
        self.entity(name="Older", last_seen_at="2026-09-01T00:00:00+00:00")
        self.entity(name="Newest", last_seen_at="2026-09-06T00:00:00+00:00")
        self.entity(name="Middle", last_seen_at="2026-09-03T00:00:00+00:00")

        code, out, err = self.run_kb(["list", "actor"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertLess(out.index("Newest"), out.index("Middle"))
        self.assertLess(out.index("Middle"), out.index("Older"))

    def test_each_row_carries_its_counts_and_status(self):
        self.entity(name="APT29", status="confirmed", mention_count=7, source_count=3)

        code, out, _ = self.run_kb(["list", "actor"])

        self.assertEqual(code, 0)
        self.assertIn("APT29", out)
        self.assertIn("confirmed", out)
        self.assertIn("7", out)
        self.assertIn("3", out)
        self.assertIn("1 actor entities", out)

    def test_only_the_asked_for_type_is_listed(self):
        self.entity(name="APT29")
        self.entity("vendor", "Fortinet")

        code, out, _ = self.run_kb(["list", "vendor"])

        self.assertEqual(code, 0)
        self.assertIn("Fortinet", out)
        self.assertNotIn("APT29", out)

    def test_status_filters_the_listing(self):
        self.entity(name="Confirmed one", status="confirmed")
        self.entity(name="Provisional one", status="provisional")

        code, out, _ = self.run_kb(["list", "actor", "--status", "confirmed"])

        self.assertEqual(code, 0)
        self.assertIn("Confirmed one", out)
        self.assertNotIn("Provisional one", out)

    def test_the_limit_takes_the_most_recent_and_says_how_many_were_held_back(self):
        self.entity(name="Older", last_seen_at="2026-09-01T00:00:00+00:00")
        self.entity(name="Newest", last_seen_at="2026-09-06T00:00:00+00:00")

        code, out, _ = self.run_kb(["list", "actor", "--limit", "1"])

        self.assertEqual(code, 0)
        self.assertIn("Newest", out)
        self.assertNotIn("Older", out)
        self.assertIn("1 of 2 actor entities", out)

    def test_a_merged_entity_names_its_survivor(self):
        survivor = self.entity(name="APT29")
        absorbed = self.entity(name="Dukes")
        self.con.execute(
            "UPDATE entities SET merged_into = ?, status = 'merged' WHERE entity_id = ?",
            (survivor, absorbed),
        )
        self.con.commit()

        code, out, _ = self.run_kb(["list", "actor"])

        self.assertEqual(code, 0)
        self.assertIn(f"merged into #{survivor}", out)

    def test_entities_with_the_same_activity_are_tied_by_id_not_by_mentions(self):
        first = self.entity(
            name="Alpha", last_seen_at="2026-09-06T00:00:00+00:00", mention_count=1
        )
        second = self.entity(
            name="Beta", last_seen_at="2026-09-06T00:00:00+00:00", mention_count=9
        )

        code, out, _ = self.run_kb(["list", "actor"])

        self.assertEqual(code, 0)
        self.assertLess(out.index(f"#{first}"), out.index(f"#{second}"))

    def test_a_generic_entity_is_marked_as_one(self):
        self.entity(name="Ransomware", is_generic=1)

        code, out, _ = self.run_kb(["list", "actor"])

        self.assertEqual(code, 0)
        self.assertIn("generic", out)

    def test_json_format_round_trips(self):
        entity_id = self.entity(name="APT29", mention_count=4)

        code, out, _ = self.run_kb(["list", "actor", "--format", "json"])

        self.assertEqual(code, 0)
        self.assertEqual(
            json.loads(out),
            [
                {
                    "entity_id": entity_id,
                    "canonical_name": "APT29",
                    "entity_type": "actor",
                    "status": "provisional",
                    "mention_count": 4,
                    "source_count": 0,
                    "is_generic": 0,
                    "merged_into": None,
                    "first_seen_at": ISO,
                    "last_seen_at": ISO,
                }
            ],
        )

    def test_an_empty_knowledge_base_lists_nothing_and_succeeds(self):
        code, out, err = self.run_kb(["list", "vulnerability"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("0 vulnerability entities", out)


class TestAudit(_KBCase):
    """The command PLAN.md §11 says is the only thing that catches a wrong merge."""

    def decision(self, **fields):
        defaults = {
            "run_id": None,
            "now": datetime.now(timezone.utc),
            "scope": "entity",
            "decision": "match",
            "method": "llm_adjudicated",
            "confidence": 0.93,
        }
        defaults.update(fields)

        return store.log_decision(self.con, **defaults)

    def test_a_confident_decision_is_left_out_by_default(self):
        self.decision(mention_text="unsure mention", confidence=0.93)
        self.decision(mention_text="certain mention", confidence=0.99)

        code, out, err = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("unsure mention", out)
        self.assertNotIn("certain mention", out)

    def test_an_event_decisions_candidates_are_named_with_their_scores(self):
        """resolve.py logs event candidates as {event_id, score}, not {entity_id, method}."""
        event_id = self.event("Citrix NetScaler exploitation")
        self.decision(
            scope="event",
            decision="new",
            method="adjudicated",
            confidence=0.8,
            candidates=[{"event_id": event_id, "score": 0.3431}],
        )

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("Citrix NetScaler exploitation", out)
        self.assertIn("0.34", out)
        self.assertNotIn("unknown", out)

    def test_a_candidate_with_neither_method_nor_score_does_not_crash_the_audit(self):
        """candidates is free-form JSON; one odd row must not cost the reader the audit."""
        event_id = self.event("Half-written candidate")
        self.decision(
            scope="event", decision="new", candidates=[{"event_id": event_id}]
        )

        code, out, err = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("Half-written candidate", out)
        self.assertIn("scored ?", out)

    def test_an_entity_decisions_candidates_are_still_named_with_their_method(self):
        entity_id = self.entity("actor", "APT29")
        self.decision(candidates=[{"entity_id": entity_id, "method": "alias_exact"}])

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("APT29", out)
        self.assertIn("alias_exact", out)

    def test_the_confidence_bound_can_be_raised(self):
        self.decision(mention_text="certain mention", confidence=0.99)

        code, out, _ = self.run_kb(["audit", "--max-confidence", "1.0"])

        self.assertEqual(code, 0)
        self.assertIn("certain mention", out)

    def test_every_decision_including_unscored_manual_ones_is_reachable(self):
        self.decision(mention_text="manual correction", confidence=None, actor="manual")

        bounded, out, _ = self.run_kb(["audit"])
        code, everything, _ = self.run_kb(["audit", "--max-confidence", "all"])

        self.assertEqual((bounded, code), (0, 0))
        self.assertNotIn("manual correction", out)
        self.assertIn("manual correction", everything)
        self.assertIn("manual", everything)

    def test_the_bounded_audit_says_the_unscored_decisions_are_not_in_it(self):
        self.decision(mention_text="manual correction", confidence=None, actor="manual")

        code, out, err = self.run_kb(["audit"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 decisions", out)
        self.assertIn("--max-confidence all", out)

    def test_the_unbounded_audit_needs_no_such_note(self):
        self.decision(mention_text="manual correction", confidence=None, actor="manual")

        code, out, _ = self.run_kb(["audit", "--max-confidence", "all"])

        self.assertEqual(code, 0)
        self.assertIn("manual correction", out)
        self.assertNotIn("--max-confidence all", out)

    def test_the_note_rides_along_with_the_decisions_that_did_pass(self):
        self.decision(mention_text="unsure mention", confidence=0.80)

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("1 decisions", out)
        self.assertIn("--max-confidence all", out)

    def test_a_row_carries_everything_needed_to_judge_it(self):
        entity_id = self.entity("product", "Fortinet FortiOS")
        other_id = self.entity("product", "FortiOS Cloud")
        self.article("a1", title="Fortinet patches SSL-VPN flaw")
        self.decision(
            article_id="a1",
            mention_text="FortiOS",
            entity_type="product",
            chosen_id=entity_id,
            candidates=[
                {"entity_id": entity_id, "method": "fts"},
                {"entity_id": other_id, "method": "fts"},
            ],
            confidence=0.93,
            reasoning="Both name the same SSL-VPN appliance operating system.",
        )

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("a1", out)
        self.assertIn("Fortinet patches SSL-VPN flaw", out)
        self.assertIn("FortiOS", out)
        self.assertIn(f"Fortinet FortiOS (#{entity_id})", out)
        self.assertIn(f"FortiOS Cloud (#{other_id})", out)
        self.assertIn("llm_adjudicated", out)
        self.assertIn("0.93", out)
        self.assertIn("Both name the same SSL-VPN appliance", out)

    def test_a_verified_span_is_printed_as_a_quotation(self):
        self.decision(evidence="Fortinet has released FortiOS 7.4.7")

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn('"Fortinet has released FortiOS 7.4.7"', out)

    def test_a_created_entity_is_named_too(self):
        entity_id = self.entity("actor", "Scattered Spider")
        self.decision(decision="new", method="created", created_id=entity_id)

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn(f"Scattered Spider (#{entity_id})", out)
        self.assertNotIn("matched", out)
        self.assertNotIn("mention", out)

    def test_a_decision_with_no_article_shows_no_article_line(self):
        self.decision(mention_text="a bare mention")

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("a bare mention", out)
        self.assertNotIn("article", out)

    def test_a_decision_citing_a_row_the_database_no_longer_holds_still_renders(self):
        self.insert(
            "decision_log",
            {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "actor": "system",
                "scope": "entity",
                "article_id": "vanished-article",
                "chosen_id": 999,
                "decision": "match",
                "method": "llm_adjudicated",
                "confidence": 0.9,
            },
        )

        code, out, err = self.run_kb(["audit"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("vanished-article", out)
        self.assertIn("#999", out)
        self.assertNotIn("None", out)

    def test_older_decisions_fall_outside_the_default_window(self):
        old = datetime.now(timezone.utc) - timedelta(days=10)
        self.decision(mention_text="ancient mention", now=old)

        code, out, _ = self.run_kb(["audit"])
        wider, widened, _ = self.run_kb(["audit", "--days", "30"])

        self.assertEqual((code, wider), (0, 0))
        self.assertNotIn("ancient mention", out)
        self.assertIn("ancient mention", widened)

    def test_scope_filters_the_listing(self):
        self.decision(scope="entity", mention_text="an entity call")
        self.decision(scope="alias", mention_text="an alias call")

        code, out, _ = self.run_kb(["audit", "--scope", "alias"])

        self.assertEqual(code, 0)
        self.assertIn("an alias call", out)
        self.assertNotIn("an entity call", out)

    def test_newest_first(self):
        now = datetime.now(timezone.utc)
        self.decision(mention_text="older call", now=now - timedelta(hours=2))
        self.decision(mention_text="newer call", now=now)

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertLess(out.index("newer call"), out.index("older call"))

    def test_the_summary_counts_rows_by_decision(self):
        self.decision(decision="match")
        self.decision(decision="match")
        self.decision(decision="uncertain_split")

        code, out, _ = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertIn("3 decisions", out)
        self.assertIn("2 match", out)
        self.assertIn("1 uncertain_split", out)

    def test_the_limit_caps_the_rows_read(self):
        for index in range(3):
            self.decision(mention_text=f"mention {index}")

        code, out, _ = self.run_kb(["audit", "--limit", "1"])

        self.assertEqual(code, 0)
        self.assertIn("1 decisions", out)

    def test_json_format_round_trips_with_the_names_resolved(self):
        entity_id = self.entity("product", "Fortinet FortiOS")
        self.article("a1", title="Fortinet patches SSL-VPN flaw")
        self.decision(article_id="a1", chosen_id=entity_id, mention_text="FortiOS")

        code, out, _ = self.run_kb(["audit", "--format", "json"])

        self.assertEqual(code, 0)
        (row,) = json.loads(out)
        self.assertEqual(row["chosen_name"], "Fortinet FortiOS")
        self.assertEqual(row["article_title"], "Fortinet patches SSL-VPN flaw")
        self.assertEqual(row["mention_text"], "FortiOS")

    def test_an_empty_knowledge_base_audits_to_nothing(self):
        code, out, err = self.run_kb(["audit"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertIn("0 decisions", out)

    def test_a_confidence_bound_that_is_not_a_number_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as caught:
                kb.main(["audit", "--max-confidence", "high", "--db", self.db_path])

        self.assertNotEqual(caught.exception.code, 0)
        self.assertIn("high", err.getvalue())


class TestMerge(_KBCase):
    """A merge is a soft pointer: nothing is deleted and nothing is rewritten."""

    def two_actors(self):
        survivor = self.entity(name="APT29", status="confirmed")
        absorbed = self.entity(name="The Dukes", status="confirmed")

        return survivor, absorbed

    def test_a_merge_points_the_loser_at_the_survivor(self):
        survivor, absorbed = self.two_actors()

        code, out, err = self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.assertEqual(code, 0)
        self.assertEqual(err, "")
        self.assertEqual(self.column(absorbed, "merged_into"), survivor)
        self.assertEqual(self.column(absorbed, "status"), "merged")
        self.assertIsNotNone(self.column(absorbed, "merged_at"))
        self.assertIn("The Dukes", out)
        self.assertIn(f"APT29 (#{survivor})", out)

    def test_the_survivor_is_left_alone(self):
        survivor, _ = self.two_actors()

        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.assertIsNone(self.column(survivor, "merged_into"))
        self.assertEqual(self.column(survivor, "status"), "confirmed")

    def test_nothing_the_absorbed_entity_owns_is_moved_or_deleted(self):
        survivor, absorbed = self.two_actors()
        self.alias(absorbed, "Cozy Bear")
        event_id = self.event()
        self.insert(
            "relationships",
            {
                "src_id": event_id,
                "dst_id": absorbed,
                "rel_type": "event_attributed_to",
                "first_seen_at": ISO,
                "last_seen_at": ISO,
            },
        )

        code, _, _ = self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.assertEqual(code, 0)
        self.assertEqual(
            self.con.execute(
                "SELECT entity_id FROM entity_aliases WHERE alias = 'Cozy Bear'"
            ).fetchone()[0],
            absorbed,
        )
        self.assertEqual(
            self.con.execute("SELECT dst_id FROM relationships").fetchone()[0],
            absorbed,
        )
        self.assertEqual(
            self.con.execute("SELECT COUNT(*) FROM entities").fetchone()[0], 3
        )

    def test_a_merge_is_recorded_as_a_manual_decision(self):
        survivor, absorbed = self.two_actors()

        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "entity")
        self.assertEqual(row["decision"], "merge")
        self.assertEqual(row["chosen_id"], survivor)
        self.assertEqual(row["entity_type"], "actor")
        self.assertIn("The Dukes", row["mention_text"])
        self.assertEqual(
            [candidate["entity_id"] for candidate in json.loads(row["candidates"])],
            [absorbed],
        )

    def test_merging_events_is_recorded_under_the_event_merge_scope(self):
        survivor = self.event(title="FortiOS flaw")
        absorbed = self.event(title="Fortinet advisory")

        code, _, err = self.run_kb(["merge", f"event:{absorbed}", f"event:{survivor}"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.column(absorbed, "merged_into"), survivor)
        self.assertEqual(self.decision_rows()[0]["scope"], "event_merge")

    def test_a_reason_reaches_the_audit_trail(self):
        self.two_actors()

        self.run_kb(
            [
                "merge",
                "actor:The Dukes",
                "actor:APT29",
                "--reason",
                "Mandiant names them the same crew",
            ]
        )

        self.assertIn("Mandiant names them", self.decision_rows()[0]["reasoning"])

    def test_merging_an_entity_into_itself_is_refused(self):
        entity_id = self.entity(name="APT29")

        code, out, err = self.run_kb(["merge", "actor:APT29", "actor:APT29"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("APT29", err)
        self.assertIsNone(self.column(entity_id, "merged_into"))
        self.assertEqual(self.decision_rows(), [])

    def test_merging_across_types_is_refused(self):
        self.entity(name="APT29")
        vendor = self.entity("vendor", "Fortinet")

        code, out, err = self.run_kb(["merge", "actor:APT29", "vendor:Fortinet"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("actor", err)
        self.assertIn("vendor", err)
        self.assertIsNone(self.column(vendor, "merged_into"))

    def test_merging_into_an_entity_that_was_merged_away_lands_on_its_survivor(self):
        survivor, absorbed = self.two_actors()
        latecomer = self.entity(name="Nobelium")
        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        code, out, _ = self.run_kb(["merge", "actor:Nobelium", "actor:The Dukes"])

        self.assertEqual(code, 0)
        self.assertEqual(self.column(latecomer, "merged_into"), survivor)
        self.assertIn("The Dukes", out)
        self.assertIn(f"APT29 (#{survivor})", out)
        self.assertIn("merged", out)

    def test_a_merge_loop_is_reported_rather_than_followed(self):
        first = self.entity(name="Loop head")
        second = self.entity(name="Loop tail")
        self.con.execute(
            "UPDATE entities SET merged_into = ? WHERE entity_id = ?", (second, first)
        )
        self.con.execute(
            "UPDATE entities SET merged_into = ? WHERE entity_id = ?", (first, second)
        )
        self.con.commit()
        self.entity(name="Innocent")

        code, out, err = self.run_kb(["merge", "actor:Innocent", "actor:Loop head"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"Loop head (#{first})", err)
        self.assertIn(f"Loop tail (#{second})", err)

    def test_an_entity_pointing_into_a_loop_is_not_itself_named_as_part_of_it(self):
        head = self.entity(name="Loop head")
        tail = self.entity(name="Loop tail")
        approach = self.entity(name="Bystander")
        for loser, winner in ((head, tail), (tail, head), (approach, head)):
            self.con.execute(
                "UPDATE entities SET merged_into = ? WHERE entity_id = ?",
                (winner, loser),
            )
        self.con.commit()
        self.entity(name="Innocent")

        code, _, err = self.run_kb(["merge", "actor:Innocent", "actor:Loop head"])

        self.assertEqual(code, 2)
        self.assertIn("Loop head", err)
        self.assertNotIn("Bystander", err)

    def test_a_merge_chain_too_deep_to_follow_is_reported_without_a_loop(self):
        chain = [self.entity(name=f"Link {index}") for index in range(12)]
        for loser, winner in zip(chain, chain[1:]):
            self.con.execute(
                "UPDATE entities SET merged_into = ? WHERE entity_id = ?",
                (winner, loser),
            )
        self.con.commit()
        self.entity(name="Innocent")

        code, out, err = self.run_kb(["merge", "actor:Innocent", "actor:Link 0"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("chain", err)
        self.assertNotIn("in the loop", err)

    def _chain(self, length):
        """Seed `length` actors and merge each into the next but the last two."""
        actors = [self.entity(name=f"Actor{index}") for index in range(length)]

        for index in range(length - 2):
            code, _, err = self.run_kb(
                ["merge", f"actor:Actor{index}", f"actor:Actor{index + 1}"]
            )
            self.assertEqual((index, code, err), (index, 0, ""))

        return actors

    def test_a_merge_that_would_strand_the_tail_of_its_chain_is_refused(self):
        actors = self._chain(10)

        code, out, err = self.run_kb(["merge", "actor:Actor8", "actor:Actor9"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("Actor0", err)
        self.assertIsNone(self.column(actors[8], "merged_into"))

    def test_the_tail_of_a_chain_is_still_readable_after_the_refusal(self):
        self._chain(10)

        self.run_kb(["merge", "actor:Actor8", "actor:Actor9"])

        code, out, err = self.run_kb(["show", "actor:Actor0"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("Actor8", out)

    def test_the_deepest_merge_the_readers_can_follow_is_still_allowed(self):
        self._chain(9)

        code, _, err = self.run_kb(["merge", "actor:Actor7", "actor:Actor8"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.run_kb(["show", "actor:Actor0"])[0], 0)

    def test_an_unknown_ref_is_refused_before_anything_is_written(self):
        self.entity(name="APT29")

        code, _, err = self.run_kb(["merge", "actor:Ghost", "actor:APT29"])

        self.assertEqual(code, 2)
        self.assertIn("actor:Ghost", err)
        self.assertEqual(self.decision_rows(), [])


class TestSplit(_KBCase):
    def test_a_merge_then_a_split_leaves_the_entity_graph_as_it_was(self):
        self.entity(name="APT29", status="confirmed")
        self.entity(name="The Dukes", status="confirmed")
        before = self.entity_rows()

        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])
        merged = self.entity_rows()
        code, out, err = self.run_kb(["split", "actor:The Dukes"])

        self.assertEqual((code, err), (0, ""))
        self.assertNotEqual(merged, before)
        self.assertEqual(self.entity_rows(), before)
        self.assertIn("The Dukes", out)

    def test_a_split_restores_a_provisional_status_too(self):
        self.entity(name="APT29")
        absorbed = self.entity(name="The Dukes", status="provisional")
        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.run_kb(["split", "actor:The Dukes"])

        self.assertEqual(self.column(absorbed, "status"), "provisional")
        self.assertIsNone(self.column(absorbed, "merged_at"))

    def test_a_split_restores_the_status_of_the_entity_it_frees(self):
        self.entity(name="Target Group")
        sandworm = self.entity(name="Sandworm", status="rejected")
        apt29 = self.entity(name="APT29", status="confirmed")
        self.run_kb(["merge", "actor:Sandworm", "actor:Target Group"])
        self.run_kb(["merge", "actor:APT29", "actor:Target Group"])

        code, _, err = self.run_kb(["split", "actor:Sandworm"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.column(sandworm, "status"), "rejected")
        self.assertEqual(self.column(apt29, "status"), "merged")

    def test_a_second_split_restores_the_status_the_second_merge_replaced(self):
        self.entity(name="APT29")
        absorbed = self.entity(name="The Dukes", status="provisional")
        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])
        self.run_kb(["split", "actor:The Dukes"])
        self.con.execute(
            "UPDATE entities SET status = 'confirmed' WHERE entity_id = ?",
            (absorbed,),
        )
        self.con.commit()
        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        code, _, err = self.run_kb(["split", "actor:The Dukes"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.column(absorbed, "status"), "confirmed")

    def test_a_split_is_recorded_as_a_manual_decision(self):
        self.entity(name="APT29")
        absorbed = self.entity(name="The Dukes")
        self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.run_kb(["split", "actor:The Dukes"])

        row = self.decision_rows()[-1]
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["decision"], "reject")
        self.assertEqual(row["chosen_id"], absorbed)
        self.assertEqual(row["scope"], "entity")

    def test_an_event_split_is_recorded_under_the_event_merge_scope(self):
        survivor = self.event(title="FortiOS flaw")
        absorbed = self.event(title="Fortinet advisory")
        self.run_kb(["merge", f"event:{absorbed}", f"event:{survivor}"])

        code, _, err = self.run_kb(["split", f"event:{absorbed}"])

        self.assertEqual((code, err), (0, ""))
        self.assertIsNone(self.column(absorbed, "merged_into"))
        self.assertEqual(self.decision_rows()[-1]["scope"], "event_merge")

    def test_splitting_an_entity_that_is_not_merged_is_refused(self):
        self.entity(name="APT29")

        code, out, err = self.run_kb(["split", "actor:APT29"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("APT29", err)
        self.assertEqual(self.decision_rows(), [])

    def test_a_split_that_cannot_tell_which_entity_is_meant_is_refused(self):
        survivor = self.entity(name="APT29")
        first = self.entity(name="The Dukes")
        second = self.entity(name="Nobelium")
        for absorbed in (first, second):
            self.alias(absorbed, "Cozy Bear")
            self.con.execute(
                "UPDATE entities SET merged_into = ?, merged_at = ?,"
                " status = 'merged' WHERE entity_id = ?",
                (survivor, ISO, absorbed),
            )
        self.con.commit()

        code, out, err = self.run_kb(["split", "actor:Cozy Bear"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("The Dukes", err)
        self.assertIn("Nobelium", err)
        self.assertEqual(self.column(first, "merged_into"), survivor)

    def test_a_split_does_not_resolve_through_an_alias_a_human_rejected(self):
        absorbed = self.entity(name="Cozy Bear")
        survivor = self.entity(name="Nobelium")
        self.alias(absorbed, "Nobelium", status="rejected")
        self.run_kb(["merge", "actor:Cozy Bear", "actor:Nobelium"])

        code, out, err = self.run_kb(["split", "actor:Nobelium"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("not merged into anything", err)
        self.assertEqual(self.column(absorbed, "merged_into"), survivor)

    def test_a_split_frees_only_the_event_its_ref_names(self):
        first = self.event(title="FortiOS flaw one")
        second = self.event(title="FortiOS flaw two")
        survivor = self.event(title="FortiOS flaw three")
        self.run_kb(["merge", f"event:{first}", f"event:{survivor}"])
        self.run_kb(["merge", f"event:{second}", f"event:{survivor}"])

        code, out, err = self.run_kb(["split", f"event:{first}"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("FortiOS flaw one", out)
        self.assertIsNone(self.column(first, "merged_into"))
        self.assertEqual(self.column(second, "merged_into"), survivor)

    def test_a_split_of_a_merge_this_tool_did_not_make_still_frees_the_entity(self):
        survivor = self.entity(name="APT29")
        absorbed = self.entity(name="The Dukes")
        self.con.execute(
            "UPDATE entities SET merged_into = ?, merged_at = ?, status = 'merged'"
            " WHERE entity_id = ?",
            (survivor, ISO, absorbed),
        )
        self.con.commit()

        code, _, err = self.run_kb(["split", "actor:The Dukes"])

        self.assertEqual((code, err), (0, ""))
        self.assertIsNone(self.column(absorbed, "merged_into"))
        self.assertEqual(self.column(absorbed, "status"), "provisional")


class TestAlias(_KBCase):
    def test_add_attaches_a_provisional_alias(self):
        entity_id = self.entity(name="APT29")

        code, out, err = self.run_kb(["alias", "add", "actor:APT29", "Cozy Bear"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("Cozy Bear", out)
        (row,) = self.con.execute(
            "SELECT entity_id, status, provenance FROM entity_aliases"
        ).fetchall()
        self.assertEqual(tuple(row), (entity_id, "provisional", "manual"))

    def test_add_can_confirm_the_alias_outright(self):
        self.entity(name="APT29")

        code, out, _ = self.run_kb(
            ["alias", "add", "actor:APT29", "Cozy Bear", "--confirm"]
        )

        self.assertEqual(code, 0)
        self.assertIn("confirmed", out)
        self.assertEqual(
            self.con.execute("SELECT status FROM entity_aliases").fetchone()[0],
            "confirmed",
        )

    def test_add_is_recorded_as_a_manual_decision(self):
        entity_id = self.entity(name="APT29")

        self.run_kb(["alias", "add", "actor:APT29", "Cozy Bear"])

        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "alias")
        self.assertEqual(row["decision"], "new")
        self.assertEqual(row["chosen_id"], entity_id)
        self.assertEqual(row["mention_text"], "Cozy Bear")

    def test_add_refuses_a_name_another_entity_already_answers_to(self):
        self.entity(name="APT29")
        rival = self.entity(name="Turla")

        code, out, err = self.run_kb(
            ["alias", "add", "actor:APT29", "Turla", "--confirm"]
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"it already names Turla (#{rival})", err)
        self.assertEqual(
            self.con.execute("SELECT COUNT(*) FROM entity_aliases").fetchone()[0], 0
        )
        self.assertEqual(self.decision_rows(), [])

    def test_add_refuses_an_alias_that_normalises_to_nothing(self):
        self.entity(name="APT29")

        code, _, err = self.run_kb(["alias", "add", "actor:APT29", "   "])

        self.assertEqual(code, 2)
        self.assertIn("empty", err)

    def test_list_shows_each_alias_with_the_id_reject_needs(self):
        entity_id = self.entity(name="APT29")
        alias_id = self.alias(entity_id, "Cozy Bear", status="confirmed")

        code, out, err = self.run_kb(["alias", "list", "actor:APT29"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{alias_id}", out)
        self.assertIn("Cozy Bear", out)
        self.assertIn("confirmed", out)
        self.assertIn("1 aliases", out)

    def test_list_carries_the_aliases_of_absorbed_entities_too(self):
        survivor = self.entity(name="APT29")
        absorbed = self.entity(name="The Dukes")
        self.alias(absorbed, "Cozy Bear")
        self.con.execute(
            "UPDATE entities SET merged_into = ?, status = 'merged' WHERE entity_id = ?",
            (survivor, absorbed),
        )
        self.con.commit()

        code, out, _ = self.run_kb(["alias", "list", "actor:APT29"])

        self.assertEqual(code, 0)
        self.assertIn("Cozy Bear", out)

    def test_list_json_round_trips(self):
        entity_id = self.entity(name="APT29")
        alias_id = self.alias(entity_id, "Cozy Bear")

        code, out, _ = self.run_kb(["alias", "list", "actor:APT29", "--format", "json"])

        self.assertEqual(code, 0)
        (row,) = json.loads(out)
        self.assertEqual(row["alias_id"], alias_id)
        self.assertEqual(row["alias"], "Cozy Bear")
        self.assertEqual(row["entity_id"], entity_id)

    def test_list_on_an_entity_with_no_aliases_says_so(self):
        self.entity(name="APT29")

        code, out, err = self.run_kb(["alias", "list", "actor:APT29"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 aliases", out)

    def test_reject_marks_the_alias_rejected_and_records_it(self):
        entity_id = self.entity(name="APT29")
        alias_id = self.alias(entity_id, "Cozy Bear", status="confirmed")

        code, out, err = self.run_kb(["alias", "reject", str(alias_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("Cozy Bear", out)
        self.assertEqual(
            self.con.execute("SELECT status FROM entity_aliases").fetchone()[0],
            "rejected",
        )
        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "alias")
        self.assertEqual(row["decision"], "reject")
        self.assertEqual(row["chosen_id"], entity_id)

    def test_reject_refuses_an_alias_id_that_does_not_exist(self):
        code, out, err = self.run_kb(["alias", "reject", "404"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("404", err)
        self.assertEqual(self.decision_rows(), [])


class TestAliasClaimants(_KBCase):
    """A refusal names what actually blocked the alias, and nothing else."""

    def test_only_the_confirmed_claimant_is_named(self):
        self.entity(name="APT29")
        sandworm = self.entity(name="Sandworm")
        turla = self.entity(name="Turla")
        self.alias(sandworm, "Nobelium", status="confirmed")
        self.alias(turla, "Nobelium", status="provisional")

        code, out, err = self.run_kb(
            ["alias", "add", "actor:APT29", "Nobelium", "--confirm"]
        )

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"Sandworm (#{sandworm})", err)
        self.assertNotIn("Turla", err)


class _ActionQueueCase(_KBCase):
    """A seeded action queue, driven through `kb.main` the way a reader drives it."""

    def queue(self, argv):
        return self.run_kb(["actions", *argv])

    def listed(self, argv=()):
        code, out, err = self.queue([*argv, "--format", "json"])

        self.assertEqual((code, err), (0, ""))

        return json.loads(out)

    def ids(self, argv=()):
        return [row["action_id"] for row in self.listed(argv)]

    def stored(self, action_id):
        return dict(
            self.con.execute(
                "SELECT * FROM actions WHERE action_id = ?", (action_id,)
            ).fetchone()
        )


class TestActionsList(_ActionQueueCase):
    def test_an_empty_database_lists_nothing(self):
        code, out, err = self.queue([])

        self.assertEqual((code, err), (0, ""))
        self.assertIn("0 actions", out)

    def test_an_open_action_is_shown_with_everything_needed_to_judge_it(self):
        event_id = self.event(title="FortiOS SSL-VPN flaw")
        action_id = self.action(event_id, urgency="now")

        code, out, err = self.queue([])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{action_id}", out)
        self.assertIn("now", out)
        self.assertIn("open", out)
        self.assertIn("patch", out)
        self.assertIn("if you run FortiOS SSL-VPN", out)
        self.assertIn("Upgrade to FortiOS 7.4.7", out)
        self.assertIn(f"event #{event_id}", out)
        self.assertIn("FortiOS SSL-VPN flaw", out)
        self.assertIn("1 actions", out)

    def test_the_queue_is_ordered_by_urgency_then_by_age(self):
        newer_now = self.action(
            text="b", urgency="now", created_at="2026-09-05T00:00:00+00:00"
        )
        older_now = self.action(
            text="a", urgency="now", created_at="2026-09-01T00:00:00+00:00"
        )
        this_week = self.action(
            text="c", urgency="this_week", created_at="2026-08-01T00:00:00+00:00"
        )
        watch = self.action(
            text="d", urgency="watch", created_at="2026-07-01T00:00:00+00:00"
        )

        self.assertEqual(self.ids(), [older_now, newer_now, this_week, watch])

    def test_actions_of_one_urgency_created_together_stay_in_id_order(self):
        first = self.action(text="a")
        second = self.action(text="b")

        self.assertEqual(self.ids(), [first, second])

    def test_each_action_is_a_block_separated_by_a_blank_line(self):
        self.action(text="a")
        self.action(text="b")

        code, out, _ = self.queue([])

        self.assertEqual(code, 0)
        self.assertEqual(out.rstrip("\n").count("\n\n"), 2)

    def test_the_age_is_counted_in_whole_days_from_creation(self):
        born = datetime.now(timezone.utc) - timedelta(days=30, hours=1)
        self.action(created_at=born.isoformat())

        (row,) = self.listed()

        self.assertEqual(row["age_days"], 30)
        self.assertIn("30d", self.queue([])[1])

    def test_a_stamp_written_without_a_zone_is_read_as_utc(self):
        born = datetime.now(timezone.utc) - timedelta(days=9, hours=1)
        self.action(created_at=born.replace(tzinfo=None).isoformat())

        (row,) = self.listed()

        self.assertEqual(row["age_days"], 9)

    def test_only_open_actions_are_listed_by_default(self):
        open_id = self.action(text="open one")
        self.action(text="done one", state="completed")
        self.action(text="snoozed one", state="snoozed")

        self.assertEqual(self.ids(), [open_id])

    def test_state_all_lists_every_state(self):
        open_id = self.action(text="open one")
        closed_id = self.action(text="done one", state="completed")

        self.assertEqual(self.ids(["--state", "all"]), [open_id, closed_id])

    def test_state_names_one_state_to_list(self):
        self.action(text="open one")
        snoozed_id = self.action(text="snoozed one", state="snoozed")

        self.assertEqual(self.ids(["--state", "snoozed"]), [snoozed_id])

    def test_a_snoozed_action_says_when_it_comes_back(self):
        """Without the wake date a live deferral and an elapsed one read identically,
        and the reader working `--state snoozed` cannot tell which is due."""
        wake = "2026-10-07T00:00:00+00:00"
        action_id = self.action(
            text="snoozed one", state="snoozed", next_surface_at=wake
        )

        code, out, err = self.queue(["--state", "snoozed"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{action_id}", out)
        self.assertIn(wake, out)

    def test_an_open_action_has_no_wake_line(self):
        self.action(text="open one", next_surface_at="2026-10-07T00:00:00+00:00")

        code, out, _ = self.queue([])

        self.assertEqual(code, 0)
        self.assertNotIn("wake", out)

    def test_urgency_filters_to_one_rung(self):
        urgent = self.action(text="a", urgency="now")
        self.action(text="b", urgency="watch")

        self.assertEqual(self.ids(["--urgency", "now"]), [urgent])

    def test_event_filters_to_one_events_actions(self):
        mine = self.event(title="FortiOS SSL-VPN flaw")
        other = self.event(title="Ivanti appliance flaw")
        wanted = self.action(mine, text="a")
        self.action(other, text="b")

        self.assertEqual(self.ids(["--event", str(mine)]), [wanted])

    def test_event_reaches_the_actions_of_an_event_merged_into_it(self):
        survivor = self.event(title="FortiOS SSL-VPN flaw")
        absorbed = self.event(title="FortiOS flaw, again")
        self.con.execute(
            "UPDATE entities SET merged_into = ?, status = 'merged' WHERE entity_id = ?",
            (survivor, absorbed),
        )
        self.con.commit()
        action_id = self.action(absorbed, text="a")

        self.assertEqual(self.ids(["--event", str(survivor)]), [action_id])

    def test_an_action_with_no_event_is_still_listed(self):
        action_id = self.action(None)

        code, out, _ = self.queue([])

        self.assertEqual(code, 0)
        self.assertIn(f"#{action_id}", out)
        self.assertIn("no event", out)

    def test_json_round_trips(self):
        event_id = self.event()
        action_id = self.action(event_id, urgency="this_week")

        (row,) = self.listed()

        self.assertEqual(row["action_id"], action_id)
        self.assertEqual(row["event_id"], event_id)
        self.assertEqual(row["urgency"], "this_week")
        self.assertEqual(row["state"], "open")
        self.assertEqual(row["condition"], "if you run FortiOS SSL-VPN")
        self.assertEqual(row["text"], "Upgrade to FortiOS 7.4.7")
        self.assertEqual(row["event_title"], "FortiOS SSL-VPN flaw")

    def test_json_on_an_empty_queue_is_an_empty_list(self):
        self.assertEqual(self.listed(), [])


class TestActionsShow(_ActionQueueCase):
    def test_show_renders_all_four_parts_with_the_event_and_the_dates(self):
        event_id = self.event(title="FortiOS SSL-VPN flaw")
        action_id = self.action(event_id, urgency="now")

        code, out, err = self.queue(["show", str(action_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"action #{action_id}", out)
        self.assertIn("patch", out)
        self.assertIn("now", out)
        self.assertIn("if you run FortiOS SSL-VPN", out)
        self.assertIn("Upgrade to FortiOS 7.4.7", out)
        self.assertIn("confirm your build is >= 7.4.7", out)
        self.assertIn("Fortinet says the flaw is exploited in the wild", out)
        self.assertIn(f"#{event_id}", out)
        self.assertIn("FortiOS SSL-VPN flaw", out)
        self.assertIn(ISO, out)
        self.assertIn(EXPIRES, out)

    def test_show_says_an_absent_field_out_loud_rather_than_leaving_a_blank(self):
        """render_action promises all four parts are always shown.

        A verification the grounding rules dropped is a fact about the action, and a
        blank line where it should be reads as a rendering bug rather than the refusal
        it is. Nothing pinned that promise, so dropping any of the placeholders left
        the whole suite green.
        """
        action_id = self.action(verification=None, why=None)

        code, out, err = self.queue(["show", str(action_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"verify    {kb._NOTHING}", out)
        self.assertIn(f"because   {kb._NOTHING}", out)
        self.assertIn(f"next      {kb._NOTHING}", out)
        self.assertNotIn("closed", out)

    def test_show_says_when_an_action_has_never_been_emitted(self):
        action_id = self.action()

        code, out, _ = self.queue(["show", str(action_id)])

        self.assertEqual(code, 0)
        self.assertIn("never emitted", out)

    def test_show_reports_the_emission_history_it_has(self):
        action_id = self.action(
            emit_count=2,
            first_emitted_at="2026-09-01T00:00:00+00:00",
            last_emitted_at="2026-09-05T00:00:00+00:00",
            next_surface_at="2026-09-12T00:00:00+00:00",
        )

        code, out, _ = self.queue(["show", str(action_id)])

        self.assertEqual(code, 0)
        self.assertIn("2 times", out)
        self.assertIn("2026-09-01T00:00:00+00:00", out)
        self.assertIn("2026-09-05T00:00:00+00:00", out)
        self.assertIn("2026-09-12T00:00:00+00:00", out)

    def test_show_admits_an_action_that_carries_no_verification(self):
        action_id = self.action(verification=None, why=None)

        code, out, _ = self.queue(["show", str(action_id)])

        self.assertEqual(code, 0)
        self.assertIn("none", out)

    def test_show_reports_how_a_closed_action_was_closed(self):
        action_id = self.action(
            state="completed", closed_at=ISO, close_reason="patched on 2026-09-07"
        )

        code, out, _ = self.queue(["show", str(action_id)])

        self.assertEqual(code, 0)
        self.assertIn("completed", out)
        self.assertIn("patched on 2026-09-07", out)

    def test_show_names_an_action_with_no_event(self):
        action_id = self.action(None)

        code, out, _ = self.queue(["show", str(action_id)])

        self.assertEqual(code, 0)
        self.assertIn("no event", out)

    def test_show_refuses_an_action_id_that_does_not_exist(self):
        code, out, err = self.queue(["show", "404"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("unknown action 404", err)


class TestActionsDone(_ActionQueueCase):
    def test_done_completes_the_action_and_stamps_it(self):
        action_id = self.action(self.event())

        code, out, err = self.queue(["done", str(action_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{action_id}", out)
        row = self.stored(action_id)
        self.assertEqual(row["state"], "completed")
        self.assertIsNotNone(row["closed_at"])
        self.assertTrue(row["close_reason"])

    def test_done_takes_its_close_reason_from_the_note(self):
        action_id = self.action()

        self.queue(["done", str(action_id), "--note", "patched on 2026-09-07"])

        self.assertEqual(
            self.stored(action_id)["close_reason"], "patched on 2026-09-07"
        )

    def test_done_is_recorded_as_a_manual_decision(self):
        event_id = self.event()
        action_id = self.action(event_id)

        self.queue(["done", str(action_id), "--note", "patched"])

        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "entity")
        self.assertEqual(row["decision"], "match")
        self.assertEqual(row["method"], "manual_action_done")
        self.assertEqual(row["entity_type"], "event")
        self.assertEqual(row["chosen_id"], event_id)
        self.assertEqual(row["mention_text"], "Upgrade to FortiOS 7.4.7")
        self.assertEqual(
            row["reasoning"], f"manual completion of action #{action_id}: patched"
        )

    def test_done_clears_the_checkpoint_so_nothing_can_resurface_it(self):
        action_id = self.action(next_surface_at="2026-09-01T00:00:00+00:00")

        self.queue(["done", str(action_id)])

        self.assertIsNone(self.stored(action_id)["next_surface_at"])

    def test_done_can_close_a_snoozed_action(self):
        action_id = self.action(state="snoozed")

        code, _, err = self.queue(["done", str(action_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.stored(action_id)["state"], "completed")

    def test_done_refuses_an_action_that_is_already_closed(self):
        action_id = self.action(
            state="completed", closed_at=ISO, close_reason="event_resolved"
        )

        code, out, err = self.queue(["done", str(action_id)])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"cannot complete action #{action_id}", err)
        self.assertIn("already completed", err)
        self.assertIn("event_resolved", err)
        self.assertEqual(self.decision_rows(), [])

    def test_done_refuses_a_superseded_action_that_carries_no_close_reason(self):
        action_id = self.action(state="superseded")

        code, _, err = self.queue(["done", str(action_id)])

        self.assertEqual(code, 2)
        self.assertIn("already superseded", err)
        self.assertNotIn("None", err)

    def test_done_refuses_an_action_id_that_does_not_exist(self):
        code, out, err = self.queue(["done", "404"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("unknown action 404", err)
        self.assertEqual(self.decision_rows(), [])


class TestActionsDismiss(_ActionQueueCase):
    def test_dismiss_marks_the_action_dismissed_and_stamps_it(self):
        action_id = self.action()

        code, out, err = self.queue(["dismiss", str(action_id)])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{action_id}", out)
        row = self.stored(action_id)
        self.assertEqual(row["state"], "dismissed")
        self.assertIsNotNone(row["closed_at"])
        self.assertTrue(row["close_reason"])
        self.assertIsNone(row["next_surface_at"])

    def test_dismiss_takes_its_close_reason_from_the_note(self):
        action_id = self.action()

        self.queue(["dismiss", str(action_id), "--note", "we do not run FortiOS"])

        self.assertEqual(
            self.stored(action_id)["close_reason"], "we do not run FortiOS"
        )

    def test_dismiss_is_recorded_as_a_manual_rejection(self):
        event_id = self.event()
        action_id = self.action(event_id)

        self.queue(["dismiss", str(action_id)])

        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "entity")
        self.assertEqual(row["decision"], "reject")
        self.assertEqual(row["method"], "manual_action_dismiss")
        self.assertEqual(row["chosen_id"], event_id)
        self.assertIn(f"manual dismissal of action #{action_id}", row["reasoning"])

    def test_dismiss_refuses_an_action_that_is_already_closed(self):
        action_id = self.action(state="dismissed", closed_at=ISO, close_reason="no")

        code, out, err = self.queue(["dismiss", str(action_id)])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn(f"cannot dismiss action #{action_id}", err)
        self.assertIn("already dismissed", err)

    def test_dismiss_refuses_an_action_id_that_does_not_exist(self):
        code, _, err = self.queue(["dismiss", "404"])

        self.assertEqual(code, 2)
        self.assertIn("unknown action 404", err)


class TestActionsSnooze(_ActionQueueCase):
    def test_snooze_defers_the_action_to_a_dated_checkpoint(self):
        action_id = self.action(next_surface_at="2026-09-01T00:00:00+00:00")

        code, out, err = self.queue(["snooze", str(action_id), "5"])

        self.assertEqual((code, err), (0, ""))
        self.assertIn(f"#{action_id}", out)
        row = self.stored(action_id)
        self.assertEqual(row["state"], "snoozed")
        woken = datetime.fromisoformat(row["next_surface_at"])
        self.assertAlmostEqual(
            (woken - datetime.now(timezone.utc)).total_seconds(),
            timedelta(days=5).total_seconds(),
            delta=60,
        )

    def test_snooze_leaves_the_action_closed_by_nothing(self):
        action_id = self.action()

        self.queue(["snooze", str(action_id), "5"])

        row = self.stored(action_id)
        self.assertIsNone(row["closed_at"])
        self.assertIsNone(row["close_reason"])

    def test_snooze_is_recorded_as_a_manual_decision(self):
        event_id = self.event()
        action_id = self.action(event_id)

        self.queue(["snooze", str(action_id), "5"])

        (row,) = self.decision_rows()
        self.assertEqual(row["actor"], "manual")
        self.assertEqual(row["scope"], "entity")
        self.assertEqual(row["decision"], "abstain")
        self.assertEqual(row["method"], "manual_action_snooze")
        self.assertEqual(row["chosen_id"], event_id)
        self.assertIn("5 days", row["reasoning"])

    def test_a_snooze_can_be_extended(self):
        action_id = self.action(state="snoozed")

        code, _, err = self.queue(["snooze", str(action_id), "5"])

        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.stored(action_id)["state"], "snoozed")

    def test_a_snooze_past_the_expiry_says_the_action_will_not_come_back(self):
        expires = (datetime.now(timezone.utc) + timedelta(days=3)).isoformat()
        action_id = self.action(expires_at=expires)

        code, out, _ = self.queue(["snooze", str(action_id), "90"])

        self.assertEqual(code, 0)
        self.assertIn("expire unheard", out)
        self.assertIn(expires, out)

    def test_a_snooze_inside_the_expiry_says_nothing_about_expiring(self):
        expires = (datetime.now(timezone.utc) + timedelta(days=60)).isoformat()
        action_id = self.action(expires_at=expires)

        code, out, _ = self.queue(["snooze", str(action_id), "2"])

        self.assertEqual(code, 0)
        self.assertNotIn("expire", out)

    def test_snooze_refuses_a_span_shorter_than_a_day(self):
        action_id = self.action()

        code, out, err = self.queue(["snooze", str(action_id), "0"])

        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertIn("at least one day", err)
        self.assertEqual(self.stored(action_id)["state"], "open")

    def test_snooze_refuses_a_span_that_runs_off_the_end_of_the_calendar(self):
        """Every command has to reach the user as a message and exit 2, not a traceback.

        `now + timedelta(days=n)` raises OverflowError twice over — once for a date
        past year 9999, once for an int too large for a C int — and OverflowError was
        not in `_FAILURES`, so both escaped as a traceback and exit 1.
        """
        action_id = self.action()

        for days in ("3652059", "99999999999"):
            with self.subTest(days=days):
                code, out, err = self.queue(["snooze", str(action_id), days])

                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn("calendar", err)
                self.assertEqual(self.stored(action_id)["state"], "open")

    def test_snooze_refuses_an_action_that_is_already_closed(self):
        action_id = self.action(
            state="expired", closed_at=ISO, close_reason="expired_unheard"
        )

        code, _, err = self.queue(["snooze", str(action_id), "5"])

        self.assertEqual(code, 2)
        self.assertIn(f"cannot snooze action #{action_id}", err)
        self.assertIn("already expired", err)

    def test_snooze_refuses_an_action_id_that_does_not_exist(self):
        code, _, err = self.queue(["snooze", "404", "5"])

        self.assertEqual(code, 2)
        self.assertIn("unknown action 404", err)


class TestActionsReachTheLifecycle(_ActionQueueCase):
    """What the hand-written states mean to the engine that reads them next.

    These are the tests that make the snooze decision real: a deferral that the
    ageing gate refused would never come back, and one the expiry refused would
    outlive the advice it carries.
    """

    def _snapshot(self):
        return actions.snapshot(self.con)

    def test_a_snoozed_action_comes_back_when_the_snooze_ends(self):
        action_id = self.action(self.event())
        self.queue(["snooze", str(action_id), "5"])
        state = self._snapshot()
        woken = datetime.now(timezone.utc) + timedelta(days=5)

        changes = emission.action_delta(state, state, woken)

        self.assertEqual([c.kind for c in changes], ["ageing"])
        self.assertEqual(changes[0].action_id, action_id)

    def test_a_snoozed_action_stays_quiet_until_then(self):
        action_id = self.action(self.event())
        self.queue(["snooze", str(action_id), "5"])
        state = self._snapshot()

        self.assertEqual(
            emission.action_delta(state, state, datetime.now(timezone.utc)), []
        )

    def test_a_snooze_does_not_outlive_the_advice(self):
        action_id = self.action(self.event())
        self.queue(["snooze", str(action_id), "90"])

        expired = actions.expire(self.con, NOW + timedelta(days=30))

        self.assertEqual([row["action_id"] for row in expired], [action_id])

    def test_a_completed_action_is_out_of_the_queue_and_out_of_the_brief(self):
        action_id = self.action(
            self.event(), next_surface_at="2026-09-01T00:00:00+00:00"
        )
        before = self._snapshot()
        self.queue(["done", str(action_id)])
        after = self._snapshot()

        self.assertEqual(actions.open_actions(self.con), [])
        self.assertEqual(
            [c.kind for c in emission.action_delta(before, after, NOW)], ["closed"]
        )

    def test_a_dismissed_action_never_surfaces_again(self):
        action_id = self.action(
            self.event(), next_surface_at="2026-09-01T00:00:00+00:00"
        )
        before = self._snapshot()
        self.queue(["dismiss", str(action_id)])
        after = self._snapshot()

        self.assertEqual(actions.open_actions(self.con), [])
        self.assertEqual(emission.action_delta(before, after, NOW), [])
        self.assertEqual(actions.expire(self.con, NOW + timedelta(days=90)), [])


class TestActionsCommandLine(_ActionQueueCase):
    def test_a_database_named_before_the_subcommand_is_the_one_written(self):
        action_id = self.action()

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["actions", "--db", self.db_path, "done", str(action_id)])

        self.assertEqual((code, err.getvalue()), (0, ""))
        self.assertEqual(self.stored(action_id)["state"], "completed")

    def test_a_write_refuses_a_database_that_is_not_there(self):
        missing = os.path.join(self.dir, "typo.db")

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["actions", "done", "1", "--db", missing])

        self.assertEqual(code, 2)
        self.assertIn("typo.db", err.getvalue())
        self.assertFalse(os.path.exists(missing))


class TestReadAndWritePathsAreSeparate(_KBCase):
    """Read commands may never acquire a writable handle."""

    def fingerprint(self):
        return (
            hashlib.sha256(Path(self.db_path).read_bytes()).hexdigest(),
            sorted(os.listdir(self.dir)),
        )

    def test_no_read_command_touches_the_file(self):
        entity_id = self.entity(name="APT29")
        self.article("a1")
        store.log_decision(
            self.con,
            run_id=None,
            now=datetime.now(timezone.utc),
            scope="entity",
            decision="match",
            method="llm_adjudicated",
            chosen_id=entity_id,
            confidence=0.9,
        )
        action_id = self.action(self.event())
        before = self.fingerprint()
        commands = (
            ["show", "actor:APT29"],
            ["list", "actor"],
            ["audit"],
            ["articles", "--since", "7d"],
            ["alias", "list", "actor:APT29"],
            ["actions"],
            ["actions", "show", str(action_id)],
        )

        for argv in commands:
            with self.subTest(command=argv[0]):
                code, _, err = self.run_kb(argv)

                self.assertEqual((code, err), (0, ""))
                self.assertEqual(self.fingerprint(), before)

    def test_a_write_command_does_change_the_file(self):
        self.entity(name="APT29")
        self.entity(name="The Dukes")
        before = self.fingerprint()

        code, _, _ = self.run_kb(["merge", "actor:The Dukes", "actor:APT29"])

        self.assertEqual(code, 0)
        self.assertNotEqual(self.fingerprint(), before)

    def test_a_write_command_never_creates_the_database_it_was_pointed_at(self):
        missing = os.path.join(self.dir, "typo.db")

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["merge", "actor:a", "actor:b", "--db", missing])

        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("typo.db", err.getvalue())
        self.assertFalse(os.path.exists(missing))

    def _not_a_database(self) -> str:
        path = os.path.join(self.dir, "config.yaml")
        Path(path).write_text("anthropic:\n  api_key: sk-not-a-database\n")

        return path

    def test_a_read_command_refuses_a_file_that_is_not_a_database(self):
        path = self._not_a_database()

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["articles", "--since", "7d", "--db", path])

        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("config.yaml", err.getvalue())

    def test_a_write_command_refuses_a_file_that_is_not_a_database(self):
        path = self._not_a_database()
        before = Path(path).read_bytes()

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["merge", "actor:a", "actor:b", "--db", path])

        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("config.yaml", err.getvalue())
        self.assertEqual(Path(path).read_bytes(), before)

    def test_a_write_command_refuses_an_unmigrated_database(self):
        stale = os.path.join(self.dir, "stale.db")
        sqlite3.connect(stale).close()

        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = kb.main(["merge", "actor:a", "actor:b", "--db", stale])

        self.assertEqual(code, 2)
        self.assertEqual(out.getvalue(), "")
        self.assertIn("digest.py", err.getvalue())


if __name__ == "__main__":
    unittest.main()
