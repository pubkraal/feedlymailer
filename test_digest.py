"""Tests for digest.py — one run observed through the email it produced and the database it left."""

import contextlib
import io
import logging
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import actions
import brief
import digest
import events
import extract
import kb
import llm
import relevance
import resolve
import stats
import store
import mailer
from fetcher import FetchPolicy, FetchResult
from mailer import SendError

IN_WINDOW = datetime(2026, 9, 7, 5, 0, tzinfo=timezone.utc)
OUTSIDE_WINDOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
YESTERDAY_EVENING = datetime(2026, 9, 6, 23, 0, tzinfo=timezone.utc)

_ROUTE_HEADS = {
    "relevance": relevance.RELEVANCE_SYSTEM.split("\n", 1)[0],
    "summary": relevance.SUMMARY_SYSTEM.split("\n", 1)[0],
    "intro": relevance.INTRO_SYSTEM.split("\n", 1)[0],
    "actions": relevance.ACTIONS_SYSTEM.split("\n", 1)[0],
    "extract": extract.EXTRACT_SYSTEM.split("\n", 1)[0],
    "adjudicate": resolve.ADJUDICATION_SYSTEM.split("\n", 1)[0],
    "derive": actions.DERIVE_SYSTEM.split("\n", 1)[0],
    "reconcile": events.RECONCILE_SYSTEM.split("\n", 1)[0],
}


def _title_of(extract_prompt: str) -> str:
    """The article title the extraction prompt opens with, keying the canned answer."""
    return extract_prompt.split("\n", 1)[0].removeprefix("Title: ")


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
        extractions=None,
        adjudication=None,
        proposals=None,
        merge=None,
    ):
        self.scores = dict(scores or {})
        self.summaries = dict(summaries or {})
        self.intro = intro
        self.actions = list(actions)
        self.unparseable = set(unparseable)
        self.extractions = dict(extractions or {})
        self.adjudication = adjudication
        self.proposals = dict(proposals or {})
        self.merge = merge
        self.calls = []
        self.messages = _FakeMessages(self)

    def respond(self, kwargs):
        route = _route_of(kwargs["system"])
        self.calls.append((route, kwargs))
        prompt = kwargs["messages"][0]["content"]
        if any(f"id={i!r}" in prompt for i in self.unparseable):
            return _ParsedMessage(None)

        if route == "extract":
            return _ParsedMessage(self.extractions.get(_title_of(prompt)))

        if route == "adjudicate":
            return _ParsedMessage(self.adjudication)

        if route == "derive":
            return _ParsedMessage(self._proposed(prompt))

        if route == "reconcile":
            return _ParsedMessage(self.merge)

        return self._response(route)

    def _proposed(self, prompt):
        """The canned proposals for whichever event's dossier the prompt carries."""
        for title, proposed in self.proposals.items():
            if title in prompt:
                return proposed

        return None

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
        "email": {
            "to": ["reader@example.test"],
            "urgent_to": ["owner@example.test"],
        },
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


SPAN = "Fortinet has released FortiOS 7.4.7"


def _reported(article_id="a1", **over):
    """An article whose snippet carries the span every canned extraction quotes."""
    return _article(
        article_id, snippet=f"{SPAN}, closing the {article_id} flaw.", **over
    )


def _patched(title="Title a1", **over):
    """A canned extraction whose evidence quotes the CVE span."""
    fields = {
        "facts": [
            extract.ExtractedFact(
                key="patch_status",
                value="patch_available",
                numeric=None,
                evidence=CVE_SPAN,
            )
        ]
    }
    fields.update(over)

    return _extraction(title, **fields)


def _extraction(title="Title a1", **over):
    fields = {
        "event_title": f"Event behind {title}",
        "event_kind": "vulnerability",
        "severity": "high",
        "development_type": "initial_report",
        "delta_summary": "First report of the flaw.",
        "entities": [
            extract.ExtractedEntity(
                name="Fortinet",
                entity_type="vendor",
                role="affected",
                mention_text="Fortinet",
                evidence=SPAN,
            )
        ],
        "facts": [
            extract.ExtractedFact(
                key="patch_status",
                value="patch_available",
                numeric=None,
                evidence=SPAN,
            )
        ],
    }
    fields.update(over)

    return extract.Extraction(**fields)


CVE_SPAN = "Fortinet says CVE-2026-1111 is fixed in FortiOS 7.4.7"


def _vendor(name="Fortinet"):
    """The vendor an action's condition has to name to be grounded."""
    return extract.ExtractedEntity(
        name=name,
        entity_type="vendor",
        role="affected",
        mention_text=name,
        evidence=CVE_SPAN,
    )


def _vulnerability(name="CVE-2026-1111"):
    """The shared entity that makes two events look like one story."""
    return extract.ExtractedEntity(
        name=name,
        entity_type="vulnerability",
        role="subject",
        mention_text=name,
        evidence=CVE_SPAN,
    )


def _proposal(**over):
    """A proposal that survives grounding against the canned extraction above."""
    fields = {
        "disposition": "ADD",
        "supersedes": None,
        "condition": "If you run Fortinet FortiGate with SSL-VPN exposed",
        "text": "Apply FortiOS 7.4.7 or later",
        "verification": "Confirm your build is >= 7.4.7",
        "why": "A pre-auth flaw is fixed in 7.4.7",
        "action_class": "patch",
        "evidence": SPAN,
    }
    fields.update(over)

    return actions.ProposedAction(**fields)


def _proposals(*proposed):
    return actions.ActionProposals(actions=list(proposed) or [_proposal()])


class _FrozenClock(datetime):
    """A clock that never moves, so two rendered emails are comparable."""

    @classmethod
    def now(cls, tz=None):
        return datetime(2026, 9, 7, 6, 30, tzinfo=tz)


class _FakeFetcher:
    """Stands in for the Fetcher class and for the single instance a run builds."""

    def __init__(self, bodies=None, error=None, cap=None):
        self.bodies = dict(bodies or {})
        self.error = error
        self.cap = cap
        self.policies = []
        self.urls = []

    def __call__(self, policy=None):
        self.policies.append(policy)

        return self

    def fetch(self, url):
        self.urls.append(url)
        if self.error is not None:
            raise self.error

        if self.cap is not None and len(self.urls) > self.cap:
            return FetchResult(url, None, "rate_capped", "per-run fetch limit reached")

        body = self.bodies.get(url)
        if body is None:
            return FetchResult(url, None, "http_error", "HTTP 404")

        return FetchResult(url, body, "ok")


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
        self.sent = []
        self.send_error = None
        self.fetcher = _FakeFetcher()
        self.log_text = ""

    def _fetch(self, cfg):
        if self.fetch_error is not None:
            raise self.fetch_error

        return list(self.fetched)

    def _send(self, cfg, subject, html):
        if self.send_error is not None:
            raise self.send_error

        self.sent.append({"cfg": cfg, "subject": subject, "html": html})
        self.emails.append((subject, html))

    def recipients(self):
        """Every address every outbound call would actually have delivered to."""
        return [address for call in self.sent for address in call["cfg"]["email"]["to"]]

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
                patch("digest.Fetcher", self.fetcher),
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

    def rows(self, sql, path=None, parameters=()):
        con = self._open(path)
        try:
            return [dict(row) for row in con.execute(sql, parameters)]
        finally:
            con.close()

    def events(self, path=None):
        return self.rows("SELECT * FROM events ORDER BY event_id", path)

    def actions(self, path=None):
        return self.rows("SELECT * FROM actions ORDER BY action_id", path)

    def metrics(self, path=None):
        return self.rows(
            "SELECT * FROM daily_metrics ORDER BY day, category",
            path,
        )

    def facts(self, path=None):
        return self.rows(
            "SELECT fact_key, fact_value, evidence, first_article_id FROM event_facts"
            " ORDER BY fact_id",
            path,
        )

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
        self.assertEqual(self.client.count("extract"), 2)
        self.assertEqual(run["llm_calls"], 6)
        self.assertEqual(run["input_tokens"], 60)
        self.assertEqual(run["output_tokens"], 30)

    def test_the_configured_model_and_api_key_are_used(self):
        self.run_digest(IN_WINDOW)

        digest_calls = [
            kwargs for route, kwargs in self.client.calls if route != "extract"
        ]
        self.assertEqual(self.api_keys, ["test-key"])
        self.assertEqual({kwargs["model"] for kwargs in digest_calls}, {"test-model"})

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
        self.assertEqual(self.client.count("relevance"), 0)
        self.assertEqual(self.client.count("intro"), 0)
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
        self.assertEqual(self.client.count("relevance"), 0)
        self.assertEqual(self.client.count("summary"), 0)
        self.assertEqual(self.client.count("intro"), 0)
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

    def test_a_run_row_that_cannot_be_opened_exits_non_zero(self):
        with patch(
            "digest.store.start_run",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 1)
        self.assertIn("database is locked", self.log_text)
        self.assertEqual(self.emails, [])
        self.assertFalse(self.db.with_name("state.db-wal").exists())

    def test_a_run_row_that_cannot_be_closed_exits_non_zero_without_a_retry(self):
        self.fetched = [_article("a1")]
        self.client = _FakeClient(scores={"a1": True}, summaries={"a1": "s"})

        with patch(
            "digest.store.finish_run",
            side_effect=sqlite3.OperationalError("database is locked"),
        ) as finish:
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 1)
        self.assertEqual(finish.call_count, 1)
        self.assertEqual(len(self.emails), 1)
        self.assertIn("database is locked", self.log_text)
        self.assertFalse(self.db.with_name("state.db-wal").exists())


class KnowledgeBaseTest(_DigestRun):
    """Every run parses what it ingested into events, whether or not it emails."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Patch it today."},
            extractions={"Title a1": _extraction()},
        )

    def test_an_ingested_article_becomes_an_event_carrying_its_facts(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])
        self.assertEqual(
            self.facts(),
            [
                {
                    "fact_key": "patch_status",
                    "fact_value": "patch_available",
                    "evidence": SPAN,
                    "first_article_id": "a1",
                }
            ],
        )

    def test_the_parsed_article_is_stamped_extracted_and_resolved(self):
        self.run_digest(IN_WINDOW)

        row = self.articles()["a1"]
        self.assertEqual(row["extracted_at"], IN_WINDOW.isoformat())
        self.assertEqual(row["resolved_at"], IN_WINDOW.isoformat())

    def test_the_run_counts_what_the_knowledge_base_built(self):
        self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertEqual(run["outcome"], "ok")
        self.assertEqual(run["articles_extracted"], 1)
        self.assertEqual(run["events_created"], 1)

    def test_the_knowledge_base_is_built_on_a_run_that_sends_nothing(self):
        self.seed_emission(YESTERDAY_EVENING)

        code = self.run_digest(OUTSIDE_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])
        self.assertEqual(self.client.count("relevance"), 0)

    def test_an_article_is_never_extracted_twice(self):
        self.run_digest(IN_WINDOW)
        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.client.count("extract"), 1)
        self.assertEqual(len(self.events()), 1)

    def test_an_article_the_model_could_not_parse_is_not_counted_as_extracted(self):
        self.client = _FakeClient(scores={"a1": True}, summaries={"a1": "Patch it."})

        self.run_digest(IN_WINDOW)

        run = self.last_run()
        self.assertEqual(run["outcome"], "ok")
        self.assertEqual(run["articles_extracted"], 0)
        self.assertEqual(run["events_created"], 0)
        self.assertEqual(self.events(), [])


class ExtractionScopeTest(_DigestRun):
    """Every security article, plus whatever else cleared relevance."""

    def setUp(self):
        super().setUp()
        self.fetched = [
            _reported("sec", category="Security"),
            _reported("nerd", category="Nerds"),
        ]
        self.extractions = {
            "Title sec": _extraction("Title sec"),
            "Title nerd": _extraction("Title nerd"),
        }
        self.client = _FakeClient(
            scores={"sec": False, "nerd": False}, extractions=self.extractions
        )

    def test_a_security_article_is_extracted_even_when_it_never_reached_the_reader(
        self,
    ):
        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertEqual(rows["sec"]["relevant"], 0)
        self.assertIsNotNone(rows["sec"]["extracted_at"])
        self.assertIsNone(rows["nerd"]["extracted_at"])

    def test_another_category_is_extracted_only_once_it_has_passed_relevance(self):
        self.client = _FakeClient(
            scores={"sec": False, "nerd": True},
            summaries={"nerd": "Worth a read."},
            extractions=self.extractions,
        )

        self.run_digest(IN_WINDOW)
        self.assertIsNone(self.articles()["nerd"]["extracted_at"])

        later = IN_WINDOW.replace(hour=7)
        self.run_digest(later)
        self.assertEqual(self.articles()["nerd"]["extracted_at"], later.isoformat())

    def test_the_security_category_name_comes_from_the_config(self):
        self.cfg = _cfg(knowledge_base={"security_category": "Beveiliging"})
        self.fetched = [
            _reported("nl", category="Beveiliging"),
            _reported("sec", category="Security"),
        ]
        self.client = _FakeClient(
            scores={"nl": False, "sec": False},
            extractions={
                "Title nl": _extraction("Title nl"),
                "Title sec": _extraction("Title sec"),
            },
        )

        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertIsNotNone(rows["nl"]["extracted_at"])
        self.assertIsNone(rows["sec"]["extracted_at"])

    def test_an_empty_knowledge_base_section_is_read_as_no_settings(self):
        self.cfg = _cfg(knowledge_base=None)
        self.fetched = [_reported("sec", category="Security")]
        self.client = _FakeClient(
            scores={"sec": False}, extractions={"Title sec": _extraction("Title sec")}
        )

        self.run_digest(IN_WINDOW)

        self.assertEqual(self.last_run()["outcome"], "ok")
        self.assertEqual(
            [e["title"] for e in self.events()], ["Event behind Title sec"]
        )


class KnowledgeBaseFailureTest(_DigestRun):
    """A knowledge base that can take down the digest is worse than no knowledge base."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1"), _reported("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": False},
            summaries={"a1": "Exploited in the wild."},
            intro="One thing matters.",
            extractions={"Title a1": _extraction()},
        )

    def _broken_run(self, now=IN_WINDOW):
        with patch(
            "digest.resolve.run",
            side_effect=RuntimeError("the knowledge base fell over"),
        ):
            return self.run_digest(now)

    def test_kb_failure_does_not_prevent_digest(self):
        code = self._broken_run()

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertIn("Title a1", html)
        self.assertIn("Exploited in the wild.", html)
        self.assertNotIn("Title a2", html)
        self.assertEqual(self.articles()["a1"]["sent_at"], IN_WINDOW.isoformat())
        self.assertEqual(self.last_run()["emitted"], 1)
        self.assertIsNotNone(self.last_run()["finished_at"])

    def test_a_failed_knowledge_base_step_makes_the_run_partial(self):
        self._broken_run()

        run = self.last_run()
        self.assertEqual(run["outcome"], "partial")
        self.assertEqual(run["articles_extracted"], 0)
        self.assertEqual(run["events_created"], 0)
        self.assertIsNone(run["error"])
        self.assertIn("the knowledge base fell over", self.log_text)

    def _write_then_raise(self, con, *args, **kwargs):
        con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('actor', 'Ghost', 'ghost', ?, ?)",
            (IN_WINDOW.isoformat(), IN_WINDOW.isoformat()),
        )

        raise RuntimeError("the knowledge base fell over")

    def test_a_half_written_knowledge_base_is_not_committed_by_the_email(self):
        with patch("digest.resolve.run", side_effect=self._write_then_raise):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.last_run()["outcome"], "partial")
        self.assertEqual(self.rows("SELECT canonical_name FROM entities"), [])

    def test_a_failing_extraction_batch_query_still_sends_the_digest(self):
        with patch(
            "digest.store.articles_for_extraction",
            side_effect=sqlite3.OperationalError("database is locked"),
        ):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        run = self.last_run()
        self.assertEqual(run["outcome"], "partial")
        self.assertIsNone(run["error"])
        self.assertEqual(run["emitted"], 1)

    def _failing_body_write(self):
        real = store.upsert_article
        stamped = []

        def failing(con, article, run_id, now):
            if "body_fetched_at" not in article:
                return real(con, article, run_id, now)

            stamped.append(article["id"])
            if len(stamped) == 2:
                raise sqlite3.OperationalError("database is locked")

            return real(con, article, run_id, now)

        return failing, stamped

    def test_a_body_write_that_fails_mid_batch_leaves_the_rest_for_next_run(self):
        failing, stamped = self._failing_body_write()

        with patch("digest.store.upsert_article", side_effect=failing):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.last_run()["outcome"], "partial")
        rows = self.articles()
        self.assertIsNotNone(rows[stamped[0]]["body_fetched_at"])
        self.assertIsNone(rows[stamped[1]]["body_fetched_at"])

    def test_the_article_a_failed_body_write_skipped_is_fetched_next_run(self):
        failing, stamped = self._failing_body_write()
        with patch("digest.store.upsert_article", side_effect=failing):
            self.run_digest(IN_WINDOW)

        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertIsNotNone(self.articles()[stamped[1]]["body_fetched_at"])
        self.assertEqual(self.last_run()["outcome"], "ok")

    def test_the_next_run_builds_what_the_failed_one_missed(self):
        self._broken_run()

        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])
        self.assertEqual(self.last_run()["outcome"], "ok")


class BodyFetchTest(_DigestRun):
    """Extraction reads more than an RSS blurb, and each URL is tried exactly once."""

    URL = "https://example.test/a1"
    BODY = f"{SPAN} after a long investigation."
    OTHER_URL = "https://example.test/a2"
    OTHER_BODY = f"{SPAN} after the a2 investigation."

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1")]
        self.fetcher = _FakeFetcher(bodies={self.URL: self.BODY})
        self.client = _FakeClient(extractions={"Title a1": _extraction()})

    def _extract_prompts(self):
        return [
            kwargs["messages"][0]["content"]
            for kwargs in self.client.kwargs_for("extract")
        ]

    def test_the_body_is_fetched_stored_and_handed_to_extraction(self):
        self.run_digest(IN_WINDOW)

        row = self.articles()["a1"]
        self.assertEqual(self.fetcher.urls, [self.URL])
        self.assertEqual(row["body"], self.BODY)
        self.assertEqual(row["body_fetched_at"], IN_WINDOW.isoformat())
        self.assertIn("after a long investigation", self._extract_prompts()[0])

    def test_a_url_that_could_not_be_fetched_is_never_tried_again(self):
        self.fetcher = _FakeFetcher()
        self.client = _FakeClient()

        self.run_digest(IN_WINDOW)
        self.run_digest(IN_WINDOW.replace(hour=7))

        row = self.articles()["a1"]
        self.assertEqual(self.fetcher.urls, [self.URL])
        self.assertEqual(self.client.count("extract"), 2)
        self.assertIsNone(row["body"])
        self.assertEqual(row["body_fetched_at"], IN_WINDOW.isoformat())

    def test_a_body_already_fetched_is_reused_rather_than_fetched_again(self):
        self.client = _FakeClient()

        self.run_digest(IN_WINDOW)
        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.fetcher.urls, [self.URL])
        self.assertIn("after a long investigation", self._extract_prompts()[1])

    def test_a_batch_that_fetches_one_article_keeps_the_other_its_stored_body(self):
        self.client = _FakeClient()
        self.run_digest(IN_WINDOW)

        self.fetched = [_reported("a1"), _reported("a2")]
        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.fetcher.urls, [self.URL, "https://example.test/a2"])
        for prompt in self._extract_prompts():
            if _title_of(prompt) == "Title a1":
                self.assertIn("after a long investigation", prompt)

    def test_an_article_the_run_never_tried_to_fetch_is_left_untouched(self):
        self.fetched = [_reported("a1"), _reported("a2")]
        self.fetcher = _FakeFetcher(
            bodies={self.URL: self.BODY, self.OTHER_URL: self.OTHER_BODY}, cap=1
        )
        self.client = _FakeClient(
            extractions={
                "Title a1": _extraction(),
                "Title a2": _extraction("Title a2"),
            }
        )

        self.run_digest(IN_WINDOW)

        rows = self.articles()
        self.assertIsNone(rows["a2"]["body_fetched_at"])
        self.assertIsNone(rows["a2"]["body"])
        self.assertIsNone(rows["a2"]["extracted_at"])
        self.assertEqual(rows["a1"]["body_fetched_at"], IN_WINDOW.isoformat())
        self.assertEqual([_title_of(p) for p in self._extract_prompts()], ["Title a1"])

    def test_the_next_run_fetches_the_body_the_cap_denied(self):
        self.fetched = [_reported("a1"), _reported("a2")]
        self.fetcher = _FakeFetcher(
            bodies={self.URL: self.BODY, self.OTHER_URL: self.OTHER_BODY}, cap=1
        )
        self.client = _FakeClient(
            extractions={
                "Title a1": _extraction(),
                "Title a2": _extraction("Title a2"),
            }
        )
        self.run_digest(IN_WINDOW)

        self.fetcher = _FakeFetcher(bodies={self.OTHER_URL: self.OTHER_BODY})
        self.run_digest(IN_WINDOW.replace(hour=7))

        rows = self.articles()
        self.assertEqual(self.fetcher.urls, [self.OTHER_URL])
        self.assertEqual(rows["a2"]["body"], self.OTHER_BODY)
        self.assertEqual(
            rows["a2"]["body_fetched_at"], IN_WINDOW.replace(hour=7).isoformat()
        )
        self.assertIn("the a2 investigation", self._extract_prompts()[-1])

    def test_a_batch_mixing_a_stored_body_with_a_new_url_extracts_both(self):
        self.client = _FakeClient()
        self.run_digest(IN_WINDOW)

        self.fetched = [_reported("a1"), _reported("a2")]
        self.fetcher = _FakeFetcher(bodies={self.OTHER_URL: self.OTHER_BODY})
        self.client = _FakeClient(
            extractions={
                "Title a1": _extraction(),
                "Title a2": _extraction("Title a2"),
            }
        )
        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.fetcher.urls, [self.OTHER_URL])
        self.assertEqual(self.last_run()["outcome"], "ok")
        prompts = {_title_of(prompt): prompt for prompt in self._extract_prompts()}
        self.assertIn("after a long investigation", prompts["Title a1"])
        self.assertIn("the a2 investigation", prompts["Title a2"])

    def test_a_failed_fetch_still_extracts_from_the_snippet(self):
        self.fetcher = _FakeFetcher()

        self.run_digest(IN_WINDOW)

        self.assertIsNone(self.articles()["a1"]["body"])
        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])

    def test_a_fetcher_that_raises_does_not_stop_extraction(self):
        self.fetcher = _FakeFetcher(error=RuntimeError("the socket exploded"))

        self.run_digest(IN_WINDOW)

        self.assertEqual(self.last_run()["outcome"], "ok")
        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])
        self.assertEqual(
            self.articles()["a1"]["body_fetched_at"], IN_WINDOW.isoformat()
        )

    def test_one_fetcher_serves_the_whole_batch(self):
        self.fetched = [_reported("a1"), _reported("a2")]

        self.run_digest(IN_WINDOW)

        self.assertEqual(len(self.fetcher.policies), 1)
        self.assertEqual(self.fetcher.urls, [self.URL, "https://example.test/a2"])

    def test_nothing_left_to_fetch_builds_no_fetcher_at_all(self):
        self.client = _FakeClient()
        self.run_digest(IN_WINDOW)

        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(len(self.fetcher.policies), 1)


class FetchPolicyTest(_DigestRun):
    """Politeness is a correctness requirement, so the limits are configurable but not off."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1")]

    def test_the_policy_defaults_to_the_fetchers_own_limits(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(self.fetcher.policies, [FetchPolicy()])

    def test_a_configured_limit_reaches_the_fetcher(self):
        self.cfg = _cfg(
            knowledge_base={
                "fetch": {"max_fetches_per_run": 3, "min_host_interval_s": 5.0}
            }
        )

        self.run_digest(IN_WINDOW)

        policy = self.fetcher.policies[0]
        self.assertEqual(policy.max_fetches_per_run, 3)
        self.assertEqual(policy.min_host_interval_s, 5.0)
        self.assertEqual(policy.timeout_s, FetchPolicy().timeout_s)

    def test_robots_may_not_be_switched_off_from_the_config(self):
        self.cfg = _cfg(knowledge_base={"fetch": {"respect_robots": False}})

        self.run_digest(IN_WINDOW)

        self.assertTrue(self.fetcher.policies[0].respect_robots)
        self.assertIn("respect_robots", self.log_text)

    def test_an_unknown_fetch_setting_is_ignored_with_a_warning(self):
        self.cfg = _cfg(knowledge_base={"fetch": {"parallelism": 8}})

        self.run_digest(IN_WINDOW)

        self.assertEqual(self.fetcher.policies, [FetchPolicy()])
        self.assertIn("parallelism", self.log_text)


class DryRunTest(_DigestRun):
    """A dry run does everything except reach the reader or burn state."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Patch today."},
            intro="One thing.",
            extractions={"Title a1": _extraction()},
        )
        self.target = self.tmpdir / "digest.html"

    def _argv(self, *extra):
        return ["--db", str(self.db), *extra]

    def test_dry_run_never_sends(self):
        code = self.run_digest(IN_WINDOW, argv=self._argv("--dry-run"))

        self.assertEqual(code, 0)
        self.assertEqual(self.emails, [])
        self.assertIn("Dry run", self.log_text)

    def test_a_dry_run_records_no_emission_and_marks_nothing_sent(self):
        self.run_digest(IN_WINDOW, argv=self._argv("--dry-run"))

        run = self.last_run()
        self.assertEqual(run["emitted"], 0)
        self.assertIsNone(run["email_sent_at"])
        self.assertIsNone(self.articles()["a1"]["sent_at"])

    def test_the_next_real_run_still_sends_what_the_dry_run_composed(self):
        self.run_digest(IN_WINDOW, argv=self._argv("--dry-run"))

        later = IN_WINDOW.replace(hour=6)
        code = self.run_digest(later)

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertIn("Patch today.", html)
        self.assertEqual(self.articles()["a1"]["sent_at"], later.isoformat())

    def test_a_dry_run_still_builds_the_knowledge_base(self):
        self.run_digest(IN_WINDOW, argv=self._argv("--dry-run"))

        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])
        self.assertEqual(self.last_run()["articles_extracted"], 1)

    def test_render_to_writes_the_html_that_would_have_been_sent(self):
        self.run_digest(
            IN_WINDOW, argv=self._argv("--dry-run", "--render-to", str(self.target))
        )

        html = self.target.read_text(encoding="utf-8")
        self.assertEqual(self.emails, [])
        self.assertIn("Title a1", html)
        self.assertIn("Patch today.", html)

    def test_render_to_on_a_real_run_writes_exactly_what_was_emailed(self):
        self.run_digest(IN_WINDOW, argv=self._argv("--render-to", str(self.target)))

        _, html = self.only_email()
        self.assertEqual(self.target.read_text(encoding="utf-8"), html)

    def test_a_run_with_nothing_to_send_writes_no_file(self):
        self.fetched = []

        self.run_digest(
            IN_WINDOW, argv=self._argv("--dry-run", "--render-to", str(self.target))
        )

        self.assertFalse(self.target.exists())


class ActionEngineTest(_DigestRun):
    """The action engine runs on every run, between the knowledge base and the gate."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Patch it today."},
            extractions={"Title a1": _extraction()},
            proposals={"Event behind Title a1": _proposals()},
        )

    def test_an_ingested_article_opens_an_action(self):
        self.run_digest(IN_WINDOW)

        opened = self.actions()
        self.assertEqual(len(opened), 1)
        self.assertEqual(opened[0]["text"], "Apply FortiOS 7.4.7 or later")
        self.assertEqual(opened[0]["state"], "open")
        self.assertEqual(opened[0]["urgency"], "this_month")

    def test_only_the_events_whose_dossier_moved_are_derived(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.client.count("derive"), 1)

    def test_the_action_engine_runs_on_a_run_that_sends_nothing(self):
        self.seed_emission(YESTERDAY_EVENING)

        self.run_digest(OUTSIDE_WINDOW)

        self.assertEqual(self.emails, [])
        self.assertEqual(len(self.actions()), 1)

    def test_the_run_counts_the_changes_gate_two_found(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(self.last_run()["actions_changed"], 1)
        self.assertEqual(self.last_run()["outcome"], "ok")

    def test_an_action_past_its_date_is_expired_by_the_next_run(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=40))

        expired = self.actions()[0]
        self.assertEqual(expired["state"], "expired")
        self.assertEqual(expired["close_reason"], "expired_unheard")

    def test_a_long_quiet_event_is_retired_by_the_sweep(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=40))

        self.assertEqual(self.events()[0]["state"], "dormant")

    def test_the_derivation_is_asked_of_opus_whatever_the_digest_model_is(self):
        self.run_digest(IN_WINDOW)

        asked = self.client.kwargs_for("derive")
        self.assertEqual([kwargs["model"] for kwargs in asked], [llm.OPUS])


class ActionFailureTest(_DigestRun):
    """An action engine that can take down the digest is worse than no action engine."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1"), _reported("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": False},
            summaries={"a1": "Exploited in the wild."},
            intro="One thing matters.",
            extractions={"Title a1": _extraction()},
            proposals={"Event behind Title a1": _proposals()},
        )

    def _broken_run(self, now=IN_WINDOW):
        with patch(
            "digest.actions.run",
            side_effect=RuntimeError("the action engine fell over"),
        ):
            return self.run_digest(now)

    def test_action_failure_does_not_prevent_digest(self):
        code = self._broken_run()

        _, html = self.only_email()
        self.assertEqual(code, 0)
        self.assertIn("Title a1", html)
        self.assertIn("Exploited in the wild.", html)
        self.assertEqual(self.articles()["a1"]["sent_at"], IN_WINDOW.isoformat())
        self.assertEqual(self.last_run()["emitted"], 1)
        self.assertIsNotNone(self.last_run()["finished_at"])

    def test_a_failed_action_stage_makes_the_run_partial(self):
        self._broken_run()

        run = self.last_run()
        self.assertEqual(run["outcome"], "partial")
        self.assertEqual(run["actions_changed"], 0)
        self.assertIsNone(run["error"])
        self.assertIn("the action engine fell over", self.log_text)

    def _write_then_raise(self, con, *args, **kwargs):
        con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('actor', 'Ghost', 'ghost', ?, ?)",
            (IN_WINDOW.isoformat(), IN_WINDOW.isoformat()),
        )

        raise RuntimeError("the action engine fell over")

    def test_a_half_written_action_stage_is_not_committed_by_the_email(self):
        with patch("digest.actions.run", side_effect=self._write_then_raise):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.last_run()["outcome"], "partial")
        self.assertEqual(
            self.rows("SELECT canonical_name FROM entities WHERE name_norm = 'ghost'"),
            [],
        )

    def test_the_knowledge_base_still_reaches_the_events_table(self):
        self._broken_run()

        self.assertEqual([e["title"] for e in self.events()], ["Event behind Title a1"])


class ReconcileTest(_DigestRun):
    """The duplicate-event sweep is weekly by design, not four-hourly."""

    def setUp(self):
        super().setUp()
        self.fetched = [
            _article("a1", snippet=f"{CVE_SPAN}, says the vendor."),
            _article("a2", snippet=f"{CVE_SPAN}, a second wire reports."),
        ]
        self.client = _FakeClient(
            scores={"a1": True, "a2": True},
            summaries={"a1": "Patch it today.", "a2": "Patch it today."},
            extractions={
                "Title a1": _extraction(
                    entities=[_vulnerability()],
                    facts=[
                        extract.ExtractedFact(
                            key="patch_status",
                            value="patch_available",
                            numeric=None,
                            evidence=CVE_SPAN,
                        )
                    ],
                ),
                "Title a2": _extraction(
                    "Title a2",
                    entities=[_vulnerability()],
                    facts=[
                        extract.ExtractedFact(
                            key="patch_status",
                            value="patch_available",
                            numeric=None,
                            evidence=CVE_SPAN,
                        )
                    ],
                ),
            },
            adjudication=resolve.Adjudication(
                verdict="NEW",
                event_id=None,
                confidence=0.2,
                reasoning="Nothing on file resembles this.",
                evidence=SPAN,
            ),
        )

    def _sweeps(self):
        return self.rows(
            "SELECT created_at FROM decision_log"
            " WHERE method = ? ORDER BY decision_id",
            parameters=(digest.RECONCILE_METHOD,),
        )

    def test_the_first_run_reconciles(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(
            [row["created_at"] for row in self._sweeps()], [IN_WINDOW.isoformat()]
        )

    def test_the_next_run_four_hours_later_does_not_reconcile_again(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(hours=4))

        self.assertEqual(len(self._sweeps()), 1)

    def test_the_sweep_comes_round_again_a_week_later(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=7))

        self.assertEqual(len(self._sweeps()), 2)

    def test_the_interval_is_configurable(self):
        self.cfg = _cfg(knowledge_base={"reconcile_days": 1})
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=1))

        self.assertEqual(len(self._sweeps()), 2)

    def test_a_due_sweep_asks_the_model_about_the_duplicate_pair(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(len(self.events()), 2)
        self.assertEqual(self.client.count("reconcile"), 1)

    def test_a_sweep_that_is_not_due_asks_the_model_nothing(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []
        self.client.calls.clear()

        self.run_digest(IN_WINDOW + timedelta(hours=4))

        self.assertEqual(self.client.count("reconcile"), 0)


SENTINEL = "client-who-must-never-see-this@example.test"


class _ShadowRun(_DigestRun):
    """A run with --shadow, a client in email.to and the owner in email.urgent_to."""

    def setUp(self):
        super().setUp()
        self.cfg = _cfg(
            email={
                "to": ["reader@example.test", SENTINEL],
                "urgent_to": ["owner@example.test"],
                "from": "digest@example.test",
            }
        )
        self.brief_error = None
        self.fetched = [_reported("a1")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Patch it today."},
            intro="One vulnerability needs attention.",
            actions=["Patch the appliance"],
            extractions={"Title a1": _extraction()},
            proposals={"Event behind Title a1": _proposals()},
        )

    def _send(self, cfg, subject, html):
        if self.brief_error is not None and subject.startswith(brief.SHADOW_PREFIX):
            raise self.brief_error

        super()._send(cfg, subject, html)

    def shadow_run(self, now=IN_WINDOW, extra=()):
        return self.run_digest(now, argv=["--db", str(self.db), "--shadow", *extra])

    def briefs(self):
        return [call for call in self.sent if call["subject"].startswith("[SHADOW] ")]

    def digests(self):
        return [
            call for call in self.sent if not call["subject"].startswith("[SHADOW]")
        ]

    def only_brief(self):
        found = self.briefs()
        self.assertEqual(len(found), 1, f"expected one brief, got {len(found)}")

        return found[0]


class ShadowLeakTest(_ShadowRun):
    """PLAN section 8: clients see nothing. This is the acceptance criterion."""

    def test_shadow_mode_never_reads_email_to(self):
        self.shadow_run()

        brief_call = self.only_brief()
        self.assertEqual(brief_call["cfg"]["email"]["to"], ["owner@example.test"])
        self.assertNotIn(SENTINEL, repr(brief_call["cfg"]))
        self.assertNotIn(SENTINEL, brief_call["html"])
        self.assertNotIn(SENTINEL, brief_call["subject"])

    def test_no_client_address_reaches_the_brief_however_the_mailer_reads_it(self):
        self.shadow_run()

        self.assertNotIn("reader@example.test", repr(self.only_brief()["cfg"]))

    def test_the_brief_is_sent_with_nothing_but_what_the_send_needs(self):
        """Built from an allow-list, not narrowed from the client's own email block.

        A config the brief inherits and edits leaks whatever key is added to
        `email:` next; one assembled from the two fields a send needs cannot.
        """
        self.shadow_run()

        outbound = self.only_brief()["cfg"]
        self.assertEqual(sorted(outbound), ["email", "mailgun"])
        self.assertEqual(sorted(outbound["email"]), ["from", "to"])

    def test_the_owner_is_never_added_to_the_client_digest(self):
        self.shadow_run()

        digest_call = self.digests()[0]
        self.assertEqual(
            digest_call["cfg"]["email"]["to"], ["reader@example.test", SENTINEL]
        )
        self.assertNotIn("owner@example.test", repr(digest_call["cfg"]["email"]["to"]))

    def test_both_emails_go_out_and_they_are_different_documents(self):
        self.shadow_run()

        self.assertEqual(len(self.sent), 2)
        self.assertEqual(len(self.briefs()), 1)
        self.assertEqual(len(self.digests()), 1)
        self.assertNotEqual(self.briefs()[0]["html"], self.digests()[0]["html"])
        self.assertIn("Title a1", self.digests()[0]["html"])
        self.assertNotIn("Apply FortiOS 7.4.7 or later", self.digests()[0]["html"])

    def test_without_the_flag_no_brief_is_sent_at_all(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(self.briefs(), [])
        self.assertEqual(len(self.sent), 1)


class ShadowSenderTest(_ShadowRun):
    """The brief has to reach Mailgun with a sender, whatever config.yaml omits."""

    def setUp(self):
        super().setUp()
        self.cfg = _cfg(
            email={"to": ["reader@example.test"], "urgent_to": ["owner@example.test"]}
        )
        self.posted = []

    def _send(self, cfg, subject, html):
        """Deliver through the real mailer, so the wire values are the ones asserted."""
        with patch("mailer.send_one", side_effect=self._send_one):
            mailer.send_digest(cfg, subject, html)

        super()._send(cfg, subject, html)

    def _send_one(self, api_key, domain, from_addr, to_addr, subject, html):
        self.posted.append({"from": from_addr, "to": to_addr, "subject": subject})

    def test_owner_only_omits_a_from_address_that_is_not_configured(self):
        """A key present and None defeats the mailer's own default; an absent one does not."""
        owner_cfg = digest._owner_only(self.cfg, ["owner@example.test"])

        self.assertEqual(owner_cfg["email"], {"to": ["owner@example.test"]})

    def test_a_config_without_a_from_address_still_sends_the_brief(self):
        self.shadow_run()

        posted = [
            call
            for call in self.posted
            if call["subject"].startswith(brief.SHADOW_PREFIX)
        ]
        self.assertEqual(len(posted), 1)
        self.assertEqual(posted[0]["from"], "digest@mail.example.test")
        self.assertEqual(posted[0]["to"], "owner@example.test")


class ShadowBriefTest(_ShadowRun):
    """What the brief says, and when it says nothing."""

    def test_an_action_created_this_run_is_in_the_brief(self):
        self.shadow_run()

        brief_call = self.only_brief()
        self.assertIn("Apply FortiOS 7.4.7 or later", brief_call["html"])
        self.assertIn(
            "0 now, 0 this week, 1 this month, 0 watch", brief_call["subject"]
        )
        self.assertIn("2026-09-07", brief_call["subject"])

    def test_an_unchanged_action_reaches_neither_email(self):
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=1))

        self.assertEqual(len(self.actions()), 1)
        self.assertNotIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])
        self.assertIn(brief.QUIET_LINE, self.only_brief()["html"])

    def test_a_quiet_brief_is_still_sent(self):
        self.fetched = []

        self.shadow_run()

        self.assertEqual(len(self.briefs()), 1)
        self.assertIn(brief.QUIET_LINE, self.only_brief()["html"])

    def test_the_brief_carries_todays_numbers_not_an_unmeasured_day(self):
        self.shadow_run()

        html = self.only_brief()["html"]
        self.assertIn("articles_fetched today=1.0", html)
        self.assertIn("articles_relevant today=1.0", html)
        self.assertIn("actions_opened today=1.0", html)
        self.assertNotIn("articles_fetched today=n/a", html)

    def test_an_action_opened_on_a_silent_run_reaches_the_next_brief(self):
        self.run_digest(OUTSIDE_WINDOW)
        self.assertEqual(len(self.actions()), 1)
        self.assertEqual(self.briefs(), [])
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=1))

        self.assertIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])

    def test_an_action_already_briefed_is_not_briefed_again(self):
        self.shadow_run()
        briefed = self.actions()[0]
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=1))

        self.assertEqual(briefed["emit_count"], 1)
        self.assertEqual(briefed["first_emitted_at"], IN_WINDOW.isoformat())
        self.assertIsNotNone(briefed["next_surface_at"])
        self.assertEqual(self.actions()[0]["emit_count"], 1)
        self.assertNotIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])

    def test_an_action_comes_back_when_its_ageing_checkpoint_falls_due(self):
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=3))

        self.assertIn("Still open", self.only_brief()["html"])
        self.assertIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])

    def test_the_ladder_advances_so_the_same_action_is_not_repeated_daily(self):
        """`touch_emitted` has to run for an ageing change too.

        Skipping it leaves `emit_count` and `next_surface_at` where they were, and the
        checkpoint stays due: the same action then appears in "Still open" every single
        morning, which is the newsletter Gate 2 exists to prevent.
        """
        self.shadow_run()
        self.fetched = []
        self.shadow_run(IN_WINDOW + timedelta(days=3))
        self.assertEqual(self.actions()[0]["emit_count"], 2)
        self.sent = []
        self.emails = []

        self.shadow_run(IN_WINDOW + timedelta(days=4))

        html = self.only_brief()["html"]
        self.assertNotIn("Apply FortiOS 7.4.7 or later", html)
        self.assertIn(brief.QUIET_LINE, html)
        self.assertEqual(self.actions()[0]["emit_count"], 2)
        self.assertEqual(
            self.actions()[0]["next_surface_at"],
            (IN_WINDOW + timedelta(days=10)).isoformat(),
        )

    def test_an_expired_action_is_reported_as_silence_not_as_a_closure(self):
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=40))

        self.assertIn("Expired unactioned", self.only_brief()["html"])
        self.assertIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])


class ShadowSnoozeTest(_ShadowRun):
    """A deferral the reader made by hand has to survive the next morning's Gate 2."""

    def _snooze(self, action_id, days, now):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with patch("kb._now", return_value=now):
                code = kb.main(
                    [
                        "actions",
                        "--db",
                        str(self.db),
                        "snooze",
                        str(action_id),
                        str(days),
                    ]
                )

        self.assertEqual(code, 0, err.getvalue())

        return self.actions()[0]["next_surface_at"]

    def test_an_action_snoozed_before_it_was_ever_briefed_is_not_announced_as_new(self):
        """`_last_seen` drops every action with `emit_count` 0, so a state a human
        moved read as one nobody had ever seen: Gate 2 called it created, the brief
        printed it under Now the morning after the reader deferred it for a month,
        and `touch_emitted` then overwrote the wake date with the day-3 rung.
        """
        self.run_digest(OUTSIDE_WINDOW)
        self.assertEqual(self.actions()[0]["emit_count"], 0)
        wake = self._snooze(self.actions()[0]["action_id"], 30, OUTSIDE_WINDOW)
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=1))

        html = self.only_brief()["html"]
        self.assertNotIn("Apply FortiOS 7.4.7 or later", html)
        self.assertIn(brief.QUIET_LINE, html)
        self.assertEqual(self.actions()[0]["state"], "snoozed")
        self.assertEqual(self.actions()[0]["next_surface_at"], wake)
        self.assertEqual(self.actions()[0]["emit_count"], 0)


class ShadowDegradedTest(_ShadowRun):
    """A brief about a run whose action stage died must not claim the ledger was still."""

    def _broken_run(self, now=IN_WINDOW):
        with patch(
            "digest.actions.run",
            side_effect=RuntimeError("the action engine fell over"),
        ):
            return self.shadow_run(now)

    def test_a_brief_after_a_failed_action_stage_does_not_claim_a_quiet_ledger(self):
        """`actions.run` commits after each proposal lands, so rows survive a later
        failure inside the stage — and `_Actions(ok=False)` carries empty lists, which
        `brief.assemble` reads as "nothing changed"."""
        self._broken_run()

        html = self.only_brief()["html"]
        self.assertNotIn(brief.QUIET_LINE, html)
        self.assertIn(brief.DEGRADED_LINE, html)

    def test_the_subject_says_the_brief_is_incomplete(self):
        self._broken_run()

        self.assertIn(brief.DEGRADED_MARK, self.only_brief()["subject"])

    def test_a_healthy_run_says_nothing_about_being_incomplete(self):
        self.shadow_run()

        self.assertNotIn(brief.DEGRADED_LINE, self.only_brief()["html"])
        self.assertNotIn(brief.DEGRADED_MARK, self.only_brief()["subject"])


class ShadowExpiryTest(_ShadowRun):
    """An expiry is the one signal only the brief can carry, so it must survive the run."""

    def _expire_on_a_silent_run(self):
        """Let the action expire on a run the schedule refuses a brief on."""
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []
        expiry_day = IN_WINDOW + timedelta(days=40)
        self.seed_emission(expiry_day)
        self.shadow_run(expiry_day + timedelta(hours=3))

        self.assertEqual(self.actions()[0]["state"], "expired")
        self.assertEqual(self.briefs(), [])

        return expiry_day

    def test_an_expiry_on_a_run_that_sent_no_brief_reaches_the_next_one(self):
        """`actions.expire` reports only what it expired on this run, and commits it.

        The next run finds nothing left to expire, and the BEFORE snapshot is taken
        after the sweep on purpose, so Gate 2 has nothing to say either — the advice
        nobody acted on was reported nowhere at all.
        """
        expiry_day = self._expire_on_a_silent_run()

        self.shadow_run(expiry_day + timedelta(days=1))

        self.assertIn("Expired unactioned", self.only_brief()["html"])
        self.assertIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])

    def test_an_expiry_already_reported_is_not_reported_again(self):
        expiry_day = self._expire_on_a_silent_run()
        self.shadow_run(expiry_day + timedelta(days=1))
        self.sent = []
        self.emails = []

        self.shadow_run(expiry_day + timedelta(days=2))

        self.assertNotIn("Expired unactioned", self.only_brief()["html"])
        self.assertIn(brief.QUIET_LINE, self.only_brief()["html"])

    def test_an_expiry_is_reported_once_and_never_also_as_a_closure(self):
        """The BEFORE snapshot is taken after `actions.expire` on purpose.

        Taken one line earlier the action is `open` in BEFORE and `expired` in AFTER,
        so Gate 2 also calls it closed, and one brief carries the same action twice
        under two framings — "you can stop watching" and "nobody acted on it".
        """
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=40))

        html = self.only_brief()["html"]
        self.assertIn("Expired unactioned", html)
        self.assertNotIn("You can stop watching", html)
        self.assertEqual(html.count("Apply FortiOS 7.4.7 or later"), 1)

    def test_an_expiry_lost_to_an_undelivered_brief_comes_back(self):
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []
        expiry_day = IN_WINDOW + timedelta(days=40)
        self.brief_error = SendError("mailgun refused the brief")
        self.shadow_run(expiry_day)
        self.brief_error = None
        self.sent = []
        self.emails = []

        self.shadow_run(expiry_day + timedelta(days=1))

        self.assertIn("Expired unactioned", self.only_brief()["html"])


class ShadowTimingTest(_ShadowRun):
    """Gate 2 decides what the brief says; the emission window decides when."""

    def test_the_brief_waits_for_the_morning_window(self):
        self.seed_emission(YESTERDAY_EVENING)

        self.shadow_run(OUTSIDE_WINDOW)

        self.assertEqual(self.sent, [])
        self.assertEqual(len(self.actions()), 1)

    def test_a_dry_run_with_shadow_sends_neither_email(self):
        code = self.shadow_run(extra=["--dry-run"])

        self.assertEqual(code, 0)
        self.assertEqual(self.sent, [])
        self.assertEqual(self.actions()[0]["emit_count"], 0)

    def test_a_quiet_day_sends_one_brief_however_often_cron_runs(self):
        """`_emit` records no emission when there is nothing to send, so the schedule
        never re-arms: on the documented cron a feed with no news answered in_window
        twice and recovery_max_silence three times, and mailed the owner the same
        quiet brief five times before lunch."""
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []
        quiet_day = IN_WINDOW + timedelta(days=1)

        for hour in (0, 4, 8, 12, 16, 20):
            self.shadow_run(quiet_day.replace(hour=hour))

        self.assertEqual(len(self.briefs()), 1)

    def test_a_second_brief_is_sent_the_next_morning(self):
        self.shadow_run()
        self.sent = []
        self.emails = []
        self.fetched = []

        self.shadow_run(IN_WINDOW + timedelta(days=1))
        self.shadow_run(IN_WINDOW + timedelta(days=2))

        self.assertEqual(len(self.briefs()), 2)

    def test_the_brief_goes_out_even_when_the_digest_has_nothing_to_send(self):
        self.client = _FakeClient(
            scores={"a1": False},
            extractions={"Title a1": _extraction()},
            proposals={"Event behind Title a1": _proposals()},
        )

        self.shadow_run()

        self.assertEqual(self.digests(), [])
        self.assertEqual(len(self.briefs()), 1)


class ShadowRecipientTest(_ShadowRun):
    """A brief with nowhere owner-only to go is not sent to the client instead."""

    def test_a_missing_urgent_to_sends_no_brief(self):
        self.cfg = _cfg(email={"to": [SENTINEL]})

        self.shadow_run()

        self.assertEqual(self.briefs(), [])
        self.assertNotIn(SENTINEL, repr([call["subject"] for call in self.sent]))
        self.assertIn("urgent_to", self.log_text)

    def test_an_empty_urgent_to_sends_no_brief(self):
        self.cfg = _cfg(email={"to": [SENTINEL], "urgent_to": []})

        self.shadow_run()

        self.assertEqual(self.briefs(), [])
        self.assertIn("urgent_to", self.log_text)

    def test_a_brief_with_no_recipients_still_lets_the_digest_out(self):
        self.cfg = _cfg(email={"to": ["reader@example.test"]})

        code = self.shadow_run()

        self.assertEqual(code, 0)
        self.assertEqual(len(self.digests()), 1)
        self.assertEqual(self.last_run()["outcome"], "ok")

    def test_a_single_urgent_address_is_accepted_as_a_string(self):
        self.cfg = _cfg(
            email={"to": ["reader@example.test"], "urgent_to": "owner@example.test"}
        )

        self.shadow_run()

        self.assertEqual(
            self.only_brief()["cfg"]["email"]["to"], ["owner@example.test"]
        )


class ShadowFailureTest(_ShadowRun):
    """The brief is never allowed to cost the reader the ordinary digest."""

    def test_a_brief_that_cannot_be_delivered_leaves_the_digest_sent(self):
        self.brief_error = SendError("mailgun refused the brief")

        code = self.shadow_run()

        self.assertEqual(code, 0)
        self.assertEqual(len(self.digests()), 1)
        self.assertEqual(self.last_run()["outcome"], "ok")
        self.assertIn("mailgun refused the brief", self.log_text)

    def test_an_undelivered_brief_is_offered_again_the_next_morning(self):
        self.brief_error = SendError("mailgun refused the brief")
        self.shadow_run()
        self.brief_error = None
        self.fetched = []
        self.shadow_run(IN_WINDOW + timedelta(days=1))

        self.assertIn("Apply FortiOS 7.4.7 or later", self.only_brief()["html"])

    def test_a_brief_that_will_not_render_still_leaves_the_digest_sent(self):
        with patch(
            "digest.brief.render_html", side_effect=RuntimeError("the brief fell over")
        ):
            code = self.shadow_run()

        self.assertEqual(code, 0)
        self.assertEqual(len(self.digests()), 1)
        self.assertEqual(self.last_run()["outcome"], "partial")
        self.assertIn("the brief fell over", self.log_text)


class MetricsTest(_DigestRun):
    """The daily rollup is what makes a baseline possible in a fortnight."""

    def setUp(self):
        super().setUp()
        self.fetched = [_reported("a1"), _reported("a2")]
        self.client = _FakeClient(
            scores={"a1": True, "a2": False},
            summaries={"a1": "Patch it today."},
            extractions={"Title a1": _extraction()},
            proposals={"Event behind Title a1": _proposals()},
        )

    def aggregate(self, day="2026-09-07"):
        rows = {(row["day"], row["category"]): row for row in self.metrics()}

        return rows[(day, stats.AGGREGATE_CATEGORY)]

    def test_a_run_records_the_day_it_ran(self):
        self.run_digest(IN_WINDOW)

        row = self.aggregate()
        self.assertEqual(row["articles_fetched"], 2)
        self.assertEqual(row["articles_new"], 2)
        self.assertEqual(row["articles_relevant"], 1)
        self.assertEqual(row["events_created"], 1)
        self.assertEqual(row["developments_material"], 1)
        self.assertEqual(row["actions_opened"], 1)
        self.assertEqual(row["actions_open_total"], 1)
        self.assertEqual(row["actions_closed"], 0)
        self.assertEqual(row["actions_escalated"], 0)

    def test_metrics_are_recorded_on_a_run_that_sends_nothing(self):
        self.seed_emission(YESTERDAY_EVENING)

        self.run_digest(OUTSIDE_WINDOW)

        self.assertEqual(self.emails, [])
        self.assertEqual(self.aggregate()["articles_fetched"], 2)
        self.assertEqual(self.aggregate()["actions_opened"], 1)

    def test_the_days_counters_cover_every_run_of_the_day(self):
        self.run_digest(IN_WINDOW)
        self.fetched = [_reported("a3")]

        self.run_digest(IN_WINDOW.replace(hour=7))

        self.assertEqual(self.aggregate()["articles_fetched"], 3)
        self.assertEqual(self.aggregate()["articles_new"], 3)

    def test_an_expired_action_leaves_the_open_total(self):
        self.run_digest(IN_WINDOW)
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=40))

        later = "2026-10-17"
        self.assertEqual(self.aggregate(later)["actions_open_total"], 0)
        self.assertEqual(self.aggregate(later)["actions_closed"], 1)

    def test_a_run_that_could_not_record_its_metrics_is_partial(self):
        with patch(
            "digest.stats.record_day", side_effect=RuntimeError("the rollup fell over")
        ):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertEqual(self.last_run()["outcome"], "partial")
        self.assertIn("the rollup fell over", self.log_text)


class _KnownCVERun(_DigestRun):
    """A run whose knowledge base already trusts one CVE, so two articles meet on it."""

    def setUp(self):
        super().setUp()
        self._seed_known_cve()
        self.fetched = [_article("a1", snippet=f"{CVE_SPAN}, says the vendor.")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "Patch it today."},
            extractions={"Title a1": _patched(entities=[_vulnerability(), _vendor()])},
            proposals={"Event behind Title a1": _proposals()},
        )

    def _seed_known_cve(self):
        """A CVE the knowledge base already trusts, so both articles reach one event.

        A provisional entity is kept out of candidate generation on purpose, and two
        articles from one source never promote one. Seeding it confirmed is what lets
        this test be about escalation rather than about entity promotion.
        """
        con = self._open()
        try:
            store.migrate(con)
            stamp = IN_WINDOW.isoformat()
            cur = con.execute(
                "INSERT INTO entities (entity_type, canonical_name, name_norm, status,"
                " first_seen_at, last_seen_at)"
                " VALUES ('vulnerability', 'CVE-2026-1111', 'cve 2026 1111',"
                " 'confirmed', ?, ?)",
                (stamp, stamp),
            )
            con.execute(
                "INSERT INTO vulnerabilities (entity_id, cve_id) VALUES (?, ?)",
                (cur.lastrowid, "CVE-2026-1111"),
            )
            con.commit()
        finally:
            con.close()


class EscalationTest(_KnownCVERun):
    """An event whose facts worsened lifts the advice already standing on it."""

    def _exploit_run_with_shadow(self, now):
        return self._exploit_run(now, ["--db", str(self.db), "--shadow"])

    def _exploit_run(self, now, argv=None):
        self.fetched = [_article("a2", snippet=f"{CVE_SPAN}, now exploited.")]
        self.client = _FakeClient(
            scores={"a2": True},
            summaries={"a2": "Exploited in the wild."},
            adjudication=resolve.Adjudication(
                verdict="MATCH",
                event_id=self.events()[0]["event_id"],
                confidence=0.95,
                reasoning="The same CVE, a week on.",
                evidence=CVE_SPAN,
            ),
            extractions={
                "Title a2": _patched(
                    "Title a2",
                    development_type="exploitation_status_change",
                    entities=[_vulnerability(), _vendor()],
                    facts=[
                        extract.ExtractedFact(
                            key="exploitation_status",
                            value="exploited_in_wild",
                            numeric=None,
                            evidence=CVE_SPAN,
                        )
                    ],
                )
            },
        )

        return self.run_digest(now, argv)

    def test_the_standing_action_is_lifted_to_now(self):
        self.run_digest(IN_WINDOW)
        self.assertEqual(self.actions()[0]["urgency"], "this_month")

        self._exploit_run(IN_WINDOW + timedelta(days=1))

        self.assertEqual(len(self.events()), 1)
        self.assertEqual(self.actions()[0]["urgency"], "now")

    def test_the_escalation_is_counted_against_the_day(self):
        self.run_digest(IN_WINDOW, ["--db", str(self.db), "--shadow"])

        self._exploit_run(IN_WINDOW + timedelta(days=1))

        rows = {(row["day"], row["category"]): row for row in self.metrics()}
        self.assertEqual(
            rows[("2026-09-08", stats.AGGREGATE_CATEGORY)]["actions_escalated"], 1
        )

    def test_the_brief_reports_the_escalation_the_reader_already_knew_about(self):
        self.run_digest(IN_WINDOW, ["--db", str(self.db), "--shadow"])
        self.sent = []
        self.emails = []

        self._exploit_run_with_shadow(IN_WINDOW + timedelta(days=1))

        html = [call for call in self.sent if call["subject"].startswith("[SHADOW]")][0]
        self.assertIn(brief.ESCALATED_PREFIX, html["html"])
        self.assertIn("1 now, 0 this week, 0 this month, 0 watch", html["subject"])

    def test_an_escalation_on_a_run_that_sends_no_brief_reaches_the_next_one(self):
        """Gate 2's delta is run-local, and only one run a day can carry a brief.

        On the documented cron five escalations in six therefore landed on a run that
        threw the delta away, and the next morning's BEFORE snapshot already held the
        new urgency — so an act-today escalation was announced nowhere at all.
        """
        self.run_digest(IN_WINDOW, ["--db", str(self.db), "--shadow"])
        self.sent = []
        self.emails = []
        second_day = IN_WINDOW + timedelta(days=1)
        self.seed_emission(second_day)
        self._exploit_run_with_shadow(second_day + timedelta(hours=7))

        self.assertEqual(self.actions()[0]["urgency"], "now")
        self.assertEqual(
            [call for call in self.sent if call["subject"].startswith("[SHADOW]")], []
        )
        self.fetched = []
        self.client = _FakeClient()

        self.run_digest(
            second_day + timedelta(days=1), ["--db", str(self.db), "--shadow"]
        )

        html = [call for call in self.sent if call["subject"].startswith("[SHADOW]")][
            0
        ]["html"]
        self.assertIn("Still open", html)
        self.assertIn("Apply FortiOS 7.4.7 or later", html)
        self.assertIn("open, now", html)

    def test_an_escalation_the_reader_has_seen_is_counted_once(self):
        self.run_digest(IN_WINDOW, ["--db", str(self.db), "--shadow"])
        self._exploit_run(IN_WINDOW + timedelta(days=1))
        self.fetched = []

        self.run_digest(IN_WINDOW + timedelta(days=1, hours=4))

        rows = {(row["day"], row["category"]): row for row in self.metrics()}
        self.assertEqual(
            rows[("2026-09-08", stats.AGGREGATE_CATEGORY)]["actions_escalated"], 1
        )


class LifecycleTest(_KnownCVERun):
    """The event state machine has to run in the pipeline, not only in its own tests."""

    def _correction_run(self, now, argv=None):
        self.fetched = [_article("a2", snippet=f"{CVE_SPAN}, in error.")]
        self.client = _FakeClient(
            scores={"a2": True},
            summaries={"a2": "The advisory was withdrawn."},
            adjudication=resolve.Adjudication(
                verdict="MATCH",
                event_id=self.events()[0]["event_id"],
                confidence=0.95,
                reasoning="The same CVE, withdrawn.",
                evidence=CVE_SPAN,
            ),
            extractions={
                "Title a2": _patched(
                    "Title a2",
                    development_type="correction",
                    entities=[_vulnerability(), _vendor()],
                    facts=[],
                )
            },
        )

        return self.run_digest(now, argv)

    def test_a_correction_retracts_the_event(self):
        """`events.apply_state` had no production caller, so no event ever left the
        state it was created in and `close_for_event` could never fire."""
        self.run_digest(IN_WINDOW)

        self._correction_run(IN_WINDOW + timedelta(days=1))

        self.assertEqual(len(self.events()), 1)
        self.assertEqual(self.events()[0]["state"], "retracted")

    def test_a_retracted_event_closes_the_advice_standing_on_it(self):
        self.run_digest(IN_WINDOW)
        self.assertEqual(self.actions()[0]["state"], "open")

        self._correction_run(IN_WINDOW + timedelta(days=1))

        self.assertEqual(self.actions()[0]["state"], "completed")
        self.assertEqual(self.actions()[0]["close_reason"], "event_retracted")

    def test_the_brief_tells_the_reader_they_can_stop_watching(self):
        self.run_digest(IN_WINDOW, ["--db", str(self.db), "--shadow"])
        self.sent = []
        self.emails = []

        self._correction_run(
            IN_WINDOW + timedelta(days=1), ["--db", str(self.db), "--shadow"]
        )

        html = [call for call in self.sent if call["subject"].startswith("[SHADOW]")][
            0
        ]["html"]
        self.assertIn("Closed", html)
        self.assertIn("You can stop watching: Apply FortiOS 7.4.7 or later", html)


class AggregateRepairTest(_DigestRun):
    """A v2 database was seeded without its '*' rows; the baseline cannot see past that."""

    def _seed_without_aggregate(self):
        con = self._open()
        try:
            store.migrate(con)
            con.execute("DELETE FROM daily_metrics")
            con.execute(
                "INSERT INTO daily_metrics (day, category, articles_relevant,"
                " computed_at) VALUES ('2026-08-01', 'Security', 3, 'seeded')"
            )
            con.execute(
                "INSERT INTO daily_metrics (day, category, articles_relevant,"
                " computed_at) VALUES ('2026-08-01', 'Technology', 2, 'seeded')"
            )
            con.execute(
                "INSERT INTO daily_metrics (day, category, articles_relevant,"
                " computed_at) VALUES ('2026-08-02', 'Security', 7, 'seeded')"
            )
            con.commit()
        finally:
            con.close()

    def test_a_seeded_day_without_its_aggregate_is_repaired_at_startup(self):
        self._seed_without_aggregate()

        self.run_digest(IN_WINDOW)

        aggregates = {
            row["day"]: row["articles_relevant"]
            for row in self.metrics()
            if row["category"] == stats.AGGREGATE_CATEGORY
        }
        self.assertEqual(aggregates["2026-08-01"], 5)
        self.assertEqual(aggregates["2026-08-02"], 7)

    def test_repairing_a_database_that_is_already_whole_changes_nothing(self):
        self._seed_without_aggregate()
        self.run_digest(IN_WINDOW)
        before = self.metrics()

        self.run_digest(IN_WINDOW.replace(hour=7))

        repaired = [row for row in self.metrics() if row["day"] < "2026-09-07"]
        self.assertEqual(repaired, [row for row in before if row["day"] < "2026-09-07"])

    def test_a_repair_that_fails_still_lets_the_digest_out(self):
        self._seed_without_aggregate()
        self.fetched = [_article("a1")]
        self.client = _FakeClient(
            scores={"a1": True}, summaries={"a1": "Patch it today."}
        )

        with patch("digest.stats.METRICS", ("no_such_column",)):
            code = self.run_digest(IN_WINDOW)

        self.assertEqual(code, 0)
        self.assertEqual(len(self.emails), 1)
        self.assertIn("backfill", self.log_text)

    def test_a_day_that_already_has_its_aggregate_does_not_stop_the_others(self):
        self._seed_without_aggregate()
        con = self._open()
        try:
            con.execute(
                "INSERT INTO daily_metrics (day, category, articles_relevant,"
                " computed_at) VALUES ('2026-08-01', '*', 5, 'already whole')"
            )
            con.commit()
        finally:
            con.close()

        self.run_digest(IN_WINDOW)

        aggregates = {
            row["day"]: row["articles_relevant"]
            for row in self.metrics()
            if row["category"] == stats.AGGREGATE_CATEGORY
        }
        self.assertEqual(aggregates["2026-08-01"], 5)
        self.assertEqual(aggregates["2026-08-02"], 7)

    def test_the_repair_leaves_an_aggregate_it_did_not_write_alone(self):
        self._seed_without_aggregate()
        con = self._open()
        try:
            con.execute(
                "INSERT INTO daily_metrics (day, category, articles_relevant,"
                " computed_at) VALUES ('2026-08-01', '*', 99, 'by hand')"
            )
            con.commit()
        finally:
            con.close()

        self.run_digest(IN_WINDOW)

        kept = [
            row
            for row in self.metrics()
            if row["day"] == "2026-08-01" and row["category"] == "*"
        ]
        self.assertEqual([row["articles_relevant"] for row in kept], [99])


class ConfiguredModelTest(_DigestRun):
    """The dual split is a config decision; assert what actually reaches the API.

    Wiring like this is exactly the kind that passes every unit test while being
    disconnected — three phases of this project lost a function that way — so this
    asserts the model on the call, not the value of a helper.
    """

    FAST = "fast-test-model"
    DEEP = "deep-test-model"

    def setUp(self):
        super().setUp()
        self.cfg = _cfg(
            anthropic={
                "api_key": "test-key",
                "model": self.FAST,
                "reasoning_model": self.DEEP,
            }
        )
        self.fetched = [_reported("a1")]
        self.client = _FakeClient(
            scores={"a1": True},
            summaries={"a1": "One thing."},
            intro="An intro.",
            extractions={"Title a1": _extraction()},
        )

    def _models_for(self, route):
        return {call["model"] for call in self.client.kwargs_for(route)}

    def test_the_volume_stages_use_the_fast_model(self):
        self.run_digest(IN_WINDOW)

        for route in ("extract", "relevance", "summary"):
            with self.subTest(route=route):
                self.assertEqual(self._models_for(route), {self.FAST})

    def test_the_judgement_stages_use_the_reasoning_model(self):
        self.run_digest(IN_WINDOW)

        self.assertEqual(self._models_for("derive"), {self.DEEP})

    def test_neither_default_leaks_through_when_both_are_configured(self):
        self.run_digest(IN_WINDOW)

        used = {call["model"] for _, call in self.client.calls}
        self.assertNotIn(llm.SONNET, used)
        self.assertNotIn(llm.OPUS, used)

    def test_an_unconfigured_run_falls_back_to_the_documented_split(self):
        self.cfg = _cfg(anthropic={"api_key": "test-key"})

        self.run_digest(IN_WINDOW)

        self.assertEqual(self._models_for("extract"), {llm.SONNET})
        self.assertEqual(self._models_for("derive"), {llm.OPUS})


class InvisibilityTest(_DigestRun):
    """Phases 2 and 3 are invisible: nothing they build may reach the client email."""

    def _email_from(self, db_name, extractions, proposals=None, argv=None):
        self.db = self.tmpdir / db_name
        self.emails = []
        self.sent = []
        self.fetched = [_reported("a1"), _reported("a2")]
        self.fetcher = _FakeFetcher()
        self.client = _FakeClient(
            scores={"a1": True, "a2": True},
            summaries={"a1": "Patch today.", "a2": "Watch this one."},
            intro="Two things.",
            actions=["Patch the appliance"],
            extractions=extractions,
            proposals=proposals,
        )

        with patch("templates.datetime", _FrozenClock):
            self.run_digest(IN_WINDOW, argv)

        digests = [
            call for call in self.sent if not call["subject"].startswith("[SHADOW]")
        ]
        self.assertEqual(len(digests), 1, "expected exactly one client digest")

        return digests[0]["html"]

    def _both_extractions(self):
        return {"Title a1": _extraction(), "Title a2": _extraction("Title a2")}

    def test_a_populated_knowledge_base_produces_the_same_email_as_an_empty_one(self):
        populated = self._email_from("with-kb.db", self._both_extractions())
        empty = self._email_from("without-kb.db", {})

        self.assertEqual(len(self.events(self.tmpdir / "with-kb.db")), 2)
        self.assertEqual(self.events(self.tmpdir / "without-kb.db"), [])
        self.assertEqual(populated, empty)

    def test_a_populated_action_ledger_produces_the_same_email_as_an_empty_one(self):
        populated = self._email_from(
            "with-actions.db",
            self._both_extractions(),
            proposals={
                "Event behind Title a1": _proposals(),
                "Event behind Title a2": _proposals(
                    _proposal(text="Restrict SSL-VPN to known sources")
                ),
            },
        )
        empty = self._email_from("without-actions.db", {})

        self.assertEqual(len(self.actions(self.tmpdir / "with-actions.db")), 2)
        self.assertEqual(self.actions(self.tmpdir / "without-actions.db"), [])
        self.assertEqual(populated, empty)

    def test_shadow_mode_leaves_the_client_email_byte_identical(self):
        shadowed = self._email_from(
            "shadowed.db",
            self._both_extractions(),
            proposals={"Event behind Title a1": _proposals()},
            argv=["--db", str(self.tmpdir / "shadowed.db"), "--shadow"],
        )
        briefs = [call for call in self.sent if call["subject"].startswith("[SHADOW]")]
        plain = self._email_from("plain.db", self._both_extractions())

        self.assertEqual(len(briefs), 1, "the shadow run sent no brief to compare with")
        self.assertIn("Apply FortiOS 7.4.7 or later", briefs[0]["html"])
        self.assertEqual(len(self.actions(self.tmpdir / "shadowed.db")), 1)
        self.assertEqual(shadowed, plain)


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
