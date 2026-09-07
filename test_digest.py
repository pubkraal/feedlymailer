"""Tests for digest.py — one run observed through the email it produced and the database it left."""

import logging
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import digest
import relevance
import store
from mailer import SendError

IN_WINDOW = datetime(2026, 9, 7, 5, 0, tzinfo=timezone.utc)
OUTSIDE_WINDOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
YESTERDAY_EVENING = datetime(2026, 9, 6, 23, 0, tzinfo=timezone.utc)

_ROUTE_HEADS = {
    "relevance": relevance.RELEVANCE_SYSTEM.split("\n", 1)[0],
    "summary": relevance.SUMMARY_SYSTEM.split("\n", 1)[0],
    "intro": relevance.INTRO_SYSTEM.split("\n", 1)[0],
    "actions": relevance.ACTIONS_SYSTEM.split("\n", 1)[0],
}


def _route_of(system: str) -> str:
    head = system.split("\n", 1)[0]
    for route, known in _ROUTE_HEADS.items():
        if head == known:
            return route

    raise AssertionError(f"unroutable system prompt: {head!r}")


class _Usage:
    def __init__(self, input_tokens=10, output_tokens=5):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _ParsedMessage:
    def __init__(self, parsed_output):
        self.parsed_output = parsed_output
        self.usage = _Usage()


class _Block:
    def __init__(self, text):
        self.text = text


class _TextMessage:
    def __init__(self, text):
        self.content = [_Block(text)]
        self.usage = _Usage()


class _FakeMessages:
    def __init__(self, client):
        self._client = client

    def parse(self, **kwargs):
        return self._client.respond(kwargs)

    def create(self, **kwargs):
        return self._client.respond(kwargs)


class _FakeClient:
    """Anthropic stand-in that answers each stage from canned, id-keyed data."""

    def __init__(
        self,
        scores=None,
        summaries=None,
        intro="Two breaches, one patch.",
        actions=(),
        unparseable=(),
    ):
        self.scores = dict(scores or {})
        self.summaries = dict(summaries or {})
        self.intro = intro
        self.actions = list(actions)
        self.unparseable = set(unparseable)
        self.calls = []
        self.messages = _FakeMessages(self)

    def respond(self, kwargs):
        route = _route_of(kwargs["system"])
        self.calls.append((route, kwargs))
        prompt = kwargs["messages"][0]["content"]
        if any(f"id={i!r}" in prompt for i in self.unparseable):
            return _ParsedMessage(None)

        return self._response(route)

    def _response(self, route):
        if route == "relevance":
            return _ParsedMessage(
                relevance.RelevanceScores(
                    scores=[
                        relevance.RelevanceItem(
                            id=i, relevant=r, reason=f"matters because {i}"
                        )
                        for i, r in self.scores.items()
                    ]
                )
            )

        if route == "summary":
            return _ParsedMessage(
                relevance.Summaries(
                    summaries=[
                        relevance.SummaryItem(id=i, summary=s)
                        for i, s in self.summaries.items()
                    ]
                )
            )

        if route == "actions":
            return _ParsedMessage(
                relevance.ActionItems(
                    action_items=[
                        relevance.ActionItem(
                            action=a, source_url=None, source_title=None
                        )
                        for a in self.actions
                    ]
                )
            )

        return _TextMessage(self.intro)

    def count(self, route):
        return sum(1 for name, _ in self.calls if name == route)

    def kwargs_for(self, route):
        return [kwargs for name, kwargs in self.calls if name == route]


def _cfg(**over):
    cfg = {
        "debug": False,
        "anthropic": {"api_key": "test-key", "model": "test-model"},
        "mailgun": {"api_key": "mg-key", "domain": "mail.example.test"},
        "email": {"to": ["reader@example.test"]},
        "interests": "vulnerability management",
        "feeds": {"max_relevant_per_category": 5},
    }
    cfg.update(over)

    return cfg


def _article(article_id="a1", **over):
    article = {
        "id": article_id,
        "title": f"Title {article_id}",
        "url": f"https://example.test/{article_id}",
        "source": "Example Wire",
        "category": "Security",
        "published_raw": "Mon, 07 Sep 2026 09:00:00 GMT",
        "published_at": "2026-09-07T09:00:00+00:00",
        "snippet": f"snippet for {article_id}",
    }
    article.update(over)

    return article


def _pending(
    article_id, *, relevant=1, published_at=None, category="Security", summary=""
):
    return {
        "id": article_id,
        "url": f"https://example.test/{article_id}",
        "title": f"Title {article_id}",
        "source": "Example Wire",
        "category": category,
        "published_at": published_at,
        "snippet": "snippet",
        "relevant": relevant,
        "reason": "",
        "summary": summary,
    }


class _DigestRun(unittest.TestCase):
    """Drives digest.main against a real database, faking only the outside world."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmpdir = Path(tmp.name)
        self.db = self.tmpdir / "state.db"

        self.cfg = _cfg()
        self.fetched = []
        self.fetch_error = None
        self.client = _FakeClient()
        self.api_keys = []
        self.emails = []
        self.send_error = None
        self.log_text = ""

    def _fetch(self, cfg):
        if self.fetch_error is not None:
            raise self.fetch_error

        return list(self.fetched)

    def _send(self, cfg, subject, html):
        if self.send_error is not None:
            raise self.send_error

        self.emails.append((subject, html))

    def _build_client(self, api_key, *args, **kwargs):
        self.api_keys.append(api_key)

        return self.client

    def run_digest(self, now, argv=None):
        argv = ["--db", str(self.db)] if argv is None else argv

        with self.assertLogs("digest", level="INFO") as captured:
            with (
                patch("digest.load_config", return_value=self.cfg),
                patch("digest.fetch_rss_articles", side_effect=self._fetch),
                patch("digest.send_digest", side_effect=self._send),
                patch("digest._utc_now", return_value=now),
                patch("llm.build_client", side_effect=self._build_client),
            ):
                code = digest.main(argv)

        self.log_text = "\n".join(captured.output)

        return code

    def seed_emission(self, when):
        con = self._open()
        try:
            store.migrate(con)
            store.record_emission(con, store.start_run(con, when), when)
        finally:
            con.close()

    def _open(self, path=None):
        return store.connect(path or self.db)

    def articles(self, path=None):
        con = self._open(path)
        try:
            return {
                row["article_id"]: dict(row)
                for row in con.execute("SELECT * FROM articles")
            }
        finally:
            con.close()

    def runs(self, path=None):
        con = self._open(path)
        try:
            return [
                dict(row) for row in con.execute("SELECT * FROM runs ORDER BY run_id")
            ]
        finally:
            con.close()

    def last_run(self, path=None):
        return self.runs(path)[-1]

    def only_email(self):
        self.assertEqual(
            len(self.emails), 1, f"expected exactly one email, got {len(self.emails)}"
        )

        return self.emails[0]


class EmittingRunTest(_DigestRun):
    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1"), _article("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": False},
            summaries={"a1": "Attackers are exploiting it today."},
            intro="One vulnerability needs attention.",
            actions=["Patch the appliance"],
        )

    def test_a_run_in_the_window_emails_the_relevant_article(self):
        code = self.run_digest(IN_WINDOW)

        subject, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertTrue(subject.startswith("📰 Feed Digest — "), subject)
        self.assertIn("Title a1", html)
        self.assertIn("Attackers are exploiting it today.", html)
        self.assertIn("One vulnerability needs attention.", html)
        self.assertIn("Patch the appliance", html)
        self.assertNotIn("Title a2", html)

    def test_the_emailed_article_keeps_the_url_it_was_ingested_with(self):
        self.run_digest(IN_WINDOW)

        _, html = self.only_email()
        self.assertIn("https://example.test/a1", html)
        self.assertEqual(self.articles()["a1"]["url"], "https://example.test/a1")

    def test_only_the_emailed_article_is_stamped_as_sent(self):
        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertEqual(rows["a1"]["sent_at"], IN_WINDOW.isoformat())
        self.assertIsNone(rows["a2"]["sent_at"])

    def test_the_run_records_the_emission_and_its_counters(self):
        self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertEqual(run["outcome"], "ok")
        self.assertEqual(run["emitted"], 1)
        self.assertEqual(run["email_sent_at"], IN_WINDOW.isoformat())
        self.assertEqual(run["articles_fetched"], 2)
        self.assertEqual(run["articles_new"], 2)
        self.assertIsNotNone(run["finished_at"])
        self.assertIsNone(run["error"])

    def test_every_llm_call_is_counted_against_the_run(self):
        self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertEqual(self.client.count("relevance"), 1)
        self.assertEqual(self.client.count("summary"), 1)
        self.assertEqual(self.client.count("actions"), 1)
        self.assertEqual(self.client.count("intro"), 1)
        self.assertEqual(run["llm_calls"], 4)
        self.assertEqual(run["input_tokens"], 40)
        self.assertEqual(run["output_tokens"], 20)

    def test_the_configured_model_and_api_key_are_used(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(self.api_keys, ["test-key"])
        self.assertEqual(
            {kwargs["model"] for _, kwargs in self.client.calls}, {"test-model"}
        )

    def test_the_relevance_verdicts_and_summaries_are_persisted(self):
        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertEqual(rows["a1"]["relevant"], 1)
        self.assertEqual(rows["a2"]["relevant"], 0)
        self.assertEqual(rows["a1"]["reason"], "matters because a1")
        self.assertEqual(rows["a2"]["reason"], "matters because a2")
        self.assertEqual(rows["a1"]["summary"], "Attackers are exploiting it today.")

    def test_a_second_run_the_same_day_does_not_email_again(self):
        self.run_digest(IN_WINDOW)

        self.client = _FakeClient()
        code = self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.client.calls, [])
        self.assertIn("already_sent_today", self.log_text)
        self.assertEqual(self.last_run()["emitted"], 0)

    def test_the_db_flag_sends_the_run_somewhere_other_than_the_default(self):
        elsewhere = self.tmpdir / "copy" / "other.db"
        elsewhere.parent.mkdir()

        self.run_digest(IN_WINDOW, argv=["--db", str(elsewhere)])

        self.assertTrue(elsewhere.exists())
        self.assertIn("a1", self.articles(elsewhere))
        self.assertFalse(self.db.exists())


class NonEmittingRunTest(_DigestRun):
    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1")]
        self.client = _FakeClient(scores={"a1": True}, summaries={"a1": "s"})

    def test_a_run_outside_the_window_ingests_without_emailing_or_scoring(self):
        self.seed_emission(YESTERDAY_EVENING)

        code = self.run_digest(OUTSIDE_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual(self.client.calls, [])
        self.assertIn("outside_window", self.log_text)

        row = self.articles()["a1"]
        self.assertIsNone(row["relevant"])
        self.assertIsNone(row["sent_at"])
        self.assertEqual(self.last_run()["emitted"], 0)
        self.assertEqual(self.last_run()["articles_new"], 1)

    def test_articles_ingested_outside_the_window_are_emailed_by_the_next_run(self):
        self.seed_emission(YESTERDAY_EVENING)
        self.run_digest(OUTSIDE_WINDOW)

        self.fetched = []
        self.client = _FakeClient(
            scores={"a1": True}, summaries={"a1": "Still worth reading."}
        )
        code = self.run_digest(datetime(2026, 9, 8, 5, 0, tzinfo=timezone.utc))

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertIn("Title a1", html)
        self.assertIn("Still worth reading.", html)
        self.assertEqual(self.last_run()["articles_fetched"], 0)

    def test_thirty_hours_of_silence_emails_outside_the_window(self):
        self.seed_emission(OUTSIDE_WINDOW.replace(day=6, hour=6))

        code = self.run_digest(OUTSIDE_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertIn("recovery_max_silence", self.log_text)

    def test_no_articles_at_all_finishes_the_run_without_an_email(self):
        self.fetched = []

        code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual(self.client.calls, [])
        self.assertEqual(self.last_run()["outcome"], "ok")
        self.assertEqual(self.last_run()["articles_fetched"], 0)
        self.assertIn("No pending articles", self.log_text)

    def test_articles_already_in_the_database_are_not_ingested_twice(self):
        self.run_digest(IN_WINDOW)
        self.client = _FakeClient()

        self.run_digest(IN_WINDOW.replace(hour=7))

        run = self.last_run()
        self.assertEqual(run["articles_fetched"], 1)
        self.assertEqual(run["articles_new"], 0)

    def test_nothing_relevant_means_no_email_and_no_summaries(self):
        self.client = _FakeClient(scores={"a1": False})

        code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual(self.client.count("summary"), 0)
        self.assertEqual(self.articles()["a1"]["relevant"], 0)
        self.assertIsNone(self.articles()["a1"]["sent_at"])
        self.assertEqual(self.last_run()["emitted"], 0)

    def test_an_unsummarised_article_is_not_emailed(self):
        self.client = _FakeClient(scores={"a1": True}, summaries={})

        code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual(self.articles()["a1"]["relevant"], 1)
        self.assertIsNone(self.articles()["a1"]["summary"])
        self.assertIsNone(self.articles()["a1"]["sent_at"])
        self.assertIn("No summarised content", self.log_text)

    def test_a_stored_placeholder_summary_is_never_emailed(self):
        con = self._open()
        try:
            store.migrate(con)
            store.upsert_article(
                con,
                {**_article("a1"), "relevant": 1, "summary": relevance.NO_SUMMARY},
                None,
                IN_WINDOW,
            )
        finally:
            con.close()

        self.fetched = []
        code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual(self.client.count("summary"), 0)

    def test_a_rejected_article_is_never_rescored(self):
        self.client = _FakeClient(scores={"a1": False})
        self.run_digest(IN_WINDOW)

        self.client = _FakeClient(scores={"a1": True}, summaries={"a1": "s"})
        self.run_digest(IN_WINDOW.replace(day=8))

        self.assertEqual(self.client.count("relevance"), 0)
        self.assertEqual(self.articles()["a1"]["relevant"], 0)
        self.assertEqual(self.emails, [])


_LEGACY_ID = "https://example.test/legacy"

_LEGACY_SCHEMA = (
    "CREATE TABLE seen_articles (article_id TEXT PRIMARY KEY, seen_at TEXT NOT NULL)",
    "CREATE TABLE sent_articles (article_id TEXT, title TEXT, url TEXT, source TEXT,"
    " category TEXT, summary TEXT, reason TEXT, sent_at TEXT)",
    "PRAGMA user_version = 1",
)


class LegacyDatabaseTest(_DigestRun):
    """Rows backfilled from the legacy schema carry no snippet at all."""

    def setUp(self):
        super().setUp()
        self.fetched = []
        self.client = _FakeClient(
            scores={_LEGACY_ID: True},
            summaries={_LEGACY_ID: "Still worth reading."},
        )

        con = self._open()
        try:
            for statement in _LEGACY_SCHEMA:
                con.execute(statement)
            con.execute(
                "INSERT INTO seen_articles VALUES (?, ?)",
                (_LEGACY_ID, (IN_WINDOW - timedelta(hours=3)).isoformat()),
            )
            con.commit()
        finally:
            con.close()

    def test_a_recently_seen_legacy_article_is_scored_and_emailed(self):
        code = self.run_digest(IN_WINDOW)

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertEqual(self.last_run()["outcome"], "ok")
        self.assertIsNone(self.last_run()["error"])
        self.assertEqual(self.articles()[_LEGACY_ID]["relevant"], 1)
        self.assertIn("Still worth reading.", html)


class CategoryCapTest(_DigestRun):
    """The per-category cap is the digest's recency call, not the model's."""

    def setUp(self):
        super().setUp()
        self.cfg = _cfg(feeds={"max_relevant_per_category": 1})
        self.fetched = [
            _article("a-older", published_at="2026-09-06T09:00:00+00:00"),
            _article("z-newer", published_at="2026-09-07T09:00:00+00:00"),
        ]
        self.client = _FakeClient(
            scores={"a-older": True, "z-newer": True},
            summaries={"a-older": "The old one.", "z-newer": "The new one."},
        )

    def test_the_newest_relevant_article_survives_the_cap(self):
        self.run_digest(IN_WINDOW)

        _, html = self.only_email()
        self.assertIn("Title z-newer", html)
        self.assertNotIn("Title a-older", html)

    def test_the_deferred_article_keeps_its_verdict_and_is_emailed_next_run(self):
        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertEqual(rows["a-older"]["relevant"], 1)
        self.assertEqual(rows["z-newer"]["relevant"], 1)

        self.client = _FakeClient(
            summaries={"a-older": "Still worth reading."}, intro="Second day."
        )
        code = self.run_digest(IN_WINDOW.replace(day=8))

        self.assertEqual(code, 0)
        self.assertEqual(self.client.count("relevance"), 0)
        self.assertEqual(len(self.emails), 2)
        self.assertIn("Title a-older", self.emails[1][1])


class SendFailureTest(_DigestRun):
    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1"), _article("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": False},
            summaries={"a1": "Exploited in the wild."},
        )
        self.send_error = SendError("mailgun said no")

    def test_a_failed_send_leaves_the_articles_unsent(self):
        code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertIsNone(self.articles()["a1"]["sent_at"])

        run = self.last_run()
        self.assertEqual(run["outcome"], "ok")
        self.assertEqual(run["emitted"], 0)
        self.assertIsNone(run["email_sent_at"])

    def test_the_retry_after_a_failed_send_does_not_pay_to_score_again(self):
        self.run_digest(IN_WINDOW)

        self.send_error = None
        self.client = _FakeClient(intro="Retry intro.", actions=[])
        code = self.run_digest(IN_WINDOW.replace(hour=7))

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertEqual(self.client.count("relevance"), 0)
        self.assertEqual(self.client.count("summary"), 0)
        self.assertIn("Exploited in the wild.", html)
        self.assertEqual(
            self.articles()["a1"]["sent_at"], IN_WINDOW.replace(hour=7).isoformat()
        )


class PartialSummaryTest(_DigestRun):
    """Only the articles that actually reached the reader may be stamped sent."""

    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1"), _article("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": True},
            summaries={"a1": "Only this one was summarised."},
        )

    def test_an_unsummarised_article_is_not_stamped_as_sent(self):
        self.run_digest(IN_WINDOW)

        _, html = self.only_email()
        self.assertIn("Title a1", html)
        self.assertNotIn("Title a2", html)
        self.assertEqual(self.articles()["a1"]["sent_at"], IN_WINDOW.isoformat())
        self.assertIsNone(self.articles()["a2"]["sent_at"])

    def test_the_unsummarised_article_is_emailed_by_the_next_run(self):
        self.run_digest(IN_WINDOW)

        self.client = _FakeClient(summaries={"a2": "Caught up."}, intro="Day two.")
        code = self.run_digest(IN_WINDOW.replace(day=8))

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 2)
        self.assertIn("Title a2", self.emails[1][1])
        self.assertIn("Caught up.", self.emails[1][1])


class UnscoredArticleTest(_DigestRun):
    """A category whose relevance call returned nothing keeps a NULL verdict."""

    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1"), _article("p1", category="Policy")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Exploited today."},
            unparseable=["p1"],
        )

    def test_an_unscored_article_never_reaches_the_actions_prompt(self):
        code = self.run_digest(IN_WINDOW)

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertIn("Title a1", html)
        self.assertIsNone(self.articles()["p1"]["relevant"])

        prompt = self.client.kwargs_for("actions")[0]["messages"][0]["content"]
        self.assertNotIn("p1", prompt)

    def test_the_unscored_article_is_rescored_by_the_next_run(self):
        self.run_digest(IN_WINDOW)

        self.client = _FakeClient(scores={"p1": False}, summaries={}, intro="Day two.")
        self.run_digest(IN_WINDOW.replace(day=8))

        self.assertEqual(self.client.count("relevance"), 1)
        self.assertEqual(self.articles()["p1"]["relevant"], 0)


class RetentionTest(_DigestRun):
    def test_bodies_past_the_retention_window_are_pruned(self):
        con = self._open()
        try:
            store.migrate(con)
            store.upsert_article(
                con,
                {**_article("stale"), "body": "the full article text"},
                None,
                IN_WINDOW - timedelta(days=40),
            )
        finally:
            con.close()

        code = self.run_digest(IN_WINDOW)

        row = self.articles()["stale"]
        self.assertEqual(code, 0)
        self.assertIsNone(row["body"])
        self.assertEqual(row["body_pruned_at"], IN_WINDOW.isoformat())


class DeliveryBookkeepingTest(_DigestRun):
    """The emission record and the sent stamps are one unit or neither."""

    def setUp(self):
        super().setUp()
        self.fetched = [_article("a1")]
        self.client = _FakeClient(
            scores={"a1": True}, summaries={"a1": "Exploited today."}
        )

    def test_a_refused_bookkeeping_write_records_no_emission(self):
        with patch(
            "digest.store.record_delivery",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 1)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.last_run()["emitted"], 0)
        self.assertIsNone(self.articles()["a1"]["sent_at"])


class InterruptTest(_DigestRun):
    def test_a_keyboard_interrupt_is_not_recorded_as_a_failed_run(self):
        self.fetch_error = KeyboardInterrupt()

        with self.assertRaises(KeyboardInterrupt):
            self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertIsNone(run["outcome"])
        self.assertIsNone(run["finished_at"])
        self.assertEqual(self.emails, [])


class DatabaseOpenFailureTest(_DigestRun):
    def test_a_failed_migration_exits_non_zero_and_closes_the_connection(self):
        with patch(
            "digest.store.migrate",
            side_effect=RuntimeError("schema is newer than this build"),
        ):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 1)
        self.assertIn("schema is newer than this build", self.log_text)
        self.assertFalse(self.db.with_name("state.db-wal").exists())

    def test_an_unopenable_database_exits_non_zero(self):
        nowhere = self.tmpdir / "no-such-directory" / "state.db"

        code = self.run_digest(IN_WINDOW, argv=["--db", str(nowhere)])

        self.assertEqual(code, 1)
        self.assertFalse(nowhere.parent.exists())


class CrashTest(_DigestRun):
    def test_an_unexpected_failure_closes_the_run_and_exits_non_zero(self):
        self.fetch_error = RuntimeError("feed reader exploded")

        code = self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertEqual(code, 1)
        self.assertEqual(run["outcome"], "failed")
        self.assertIn("feed reader exploded", run["error"])
        self.assertIsNotNone(run["finished_at"])
        self.assertEqual(self.emails, [])


class SelectTest(unittest.TestCase):
    def test_only_articles_scored_relevant_are_selected(self):
        pending = [
            _pending("a", relevant=1),
            _pending("b", relevant=0),
            _pending("c", relevant=None),
        ]

        selected = digest._select(pending, _cfg())

        self.assertEqual([a["id"] for a in selected], ["a"])

    def test_each_category_is_capped_independently(self):
        pending = [_pending(f"s{i}") for i in range(4)] + [
            _pending(f"p{i}", category="Policy") for i in range(4)
        ]

        selected = digest._select(pending, _cfg(feeds={"max_relevant_per_category": 2}))

        self.assertEqual(len(selected), 4)
        self.assertEqual(len([a for a in selected if a["category"] == "Security"]), 2)
        self.assertEqual(len([a for a in selected if a["category"] == "Policy"]), 2)

    def test_the_cap_defaults_to_five_when_the_config_says_nothing(self):
        pending = [_pending(f"a{i}") for i in range(7)]

        selected = digest._select(pending, {})

        self.assertEqual(len(selected), 5)

    def test_dropping_articles_to_the_cap_is_logged_with_the_category(self):
        pending = [_pending(f"a{i}") for i in range(3)]

        with self.assertLogs("digest", level="WARNING") as captured:
            digest._select(pending, _cfg(feeds={"max_relevant_per_category": 1}))

        self.assertIn("Security", "\n".join(captured.output))
        self.assertIn("3", "\n".join(captured.output))

    def test_nothing_is_logged_when_the_cap_discards_nothing(self):
        logger = logging.getLogger("digest")
        with patch.object(logger, "warning") as warned:
            digest._select([_pending("a")], _cfg())

        warned.assert_not_called()

    def test_the_most_recently_published_articles_survive_the_cap(self):
        pending = [
            _pending("old", published_at="2026-09-01T00:00:00+00:00"),
            _pending("new", published_at="2026-09-05T00:00:00+00:00"),
            _pending("mid", published_at="2026-09-03T00:00:00+00:00"),
        ]

        selected = digest._select(pending, _cfg(feeds={"max_relevant_per_category": 2}))

        self.assertEqual([a["id"] for a in selected], ["new", "mid"])

    def test_articles_without_a_publication_date_sort_last(self):
        pending = [
            _pending("undated"),
            _pending("dated", published_at="2026-09-01T00:00:00+00:00"),
        ]

        selected = digest._select(pending, _cfg())

        self.assertEqual([a["id"] for a in selected], ["dated", "undated"])

    def test_articles_published_at_the_same_moment_are_ordered_by_id(self):
        stamp = "2026-09-01T00:00:00+00:00"
        pending = [
            _pending("c", published_at=stamp),
            _pending("a", published_at=stamp),
            _pending("b", published_at=stamp),
        ]

        selected = digest._select(pending, _cfg())

        self.assertEqual([a["id"] for a in selected], ["a", "b", "c"])

    def test_undated_articles_are_ordered_by_id(self):
        selected = digest._select([_pending("c"), _pending("a"), _pending("b")], _cfg())

        self.assertEqual([a["id"] for a in selected], ["a", "b", "c"])


class SetupLoggingTest(unittest.TestCase):
    def test_debug_config_asks_for_debug_level(self):
        with patch("digest.logging.basicConfig") as basic_config:
            digest.setup_logging(debug=True)

        self.assertEqual(basic_config.call_args.kwargs["level"], logging.DEBUG)

    def test_the_default_level_is_info(self):
        with patch("digest.logging.basicConfig") as basic_config:
            digest.setup_logging()

        self.assertEqual(basic_config.call_args.kwargs["level"], logging.INFO)


class DatabaseSafetyTest(_DigestRun):
    def test_the_default_database_is_the_one_beside_the_module(self):
        self.assertEqual(digest.DB_PATH, Path(digest.__file__).parent / "state.db")

    def test_a_finished_run_holds_no_connection_open(self):
        self.fetched = [_article("a1")]
        self.client = _FakeClient(scores={"a1": True}, summaries={"a1": "s"})

        self.run_digest(IN_WINDOW)

        self.assertFalse(self.db.with_name("state.db-wal").exists())

    def test_a_crashed_run_holds_no_connection_open(self):
        self.fetch_error = RuntimeError("boom")

        self.run_digest(IN_WINDOW)

        self.assertFalse(self.db.with_name("state.db-wal").exists())


class ClockTest(unittest.TestCase):
    def test_the_run_clock_reads_aware_utc_time(self):
        before = datetime.now(timezone.utc)

        value = digest._utc_now()

        self.assertEqual(value.tzinfo, timezone.utc)
        self.assertGreaterEqual(value, before)


if __name__ == "__main__":
    unittest.main()
