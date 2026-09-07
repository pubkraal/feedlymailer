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

import kb
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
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
                kb.main(["merge", "1", "2"])

        self.assertNotEqual(caught.exception.code, 0)

    def test_a_missing_subcommand_is_rejected(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                kb.main([])

        self.assertNotEqual(caught.exception.code, 0)

    def test_the_default_database_is_the_repo_state_db(self):
        self.assertEqual(kb.DB_PATH.name, "state.db")
        self.assertEqual(kb.DB_PATH.parent, Path(kb.__file__).parent)


if __name__ == "__main__":
    unittest.main()
