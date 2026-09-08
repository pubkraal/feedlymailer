"""Tests for resolve.py — which event an article belongs to, and how that is decided."""

import socket
import unittest
from datetime import datetime, timedelta, timezone

import anthropic
import httpx

import dossier
import entities
import events
import extract
import llm
import naming
import novelty
import resolve
import scoring
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)

_UNSET = object()

_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex
_REAL_CREATE_CONNECTION = socket.create_connection


def _no_network(*_args, **_kwargs):
    raise AssertionError("test attempted real network I/O")


def setUpModule():
    socket.socket.connect = _no_network
    socket.socket.connect_ex = _no_network
    socket.create_connection = _no_network


def tearDownModule():
    socket.socket.connect = _REAL_CONNECT
    socket.socket.connect_ex = _REAL_CONNECT_EX
    socket.create_connection = _REAL_CREATE_CONNECTION


class _Usage:
    def __init__(self, input_tokens: int, output_tokens: int):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _Message:
    def __init__(self, parsed_output, input_tokens=13, output_tokens=5):
        self.parsed_output = parsed_output
        self.usage = _Usage(input_tokens, output_tokens)


class _Messages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)

        if not self.outcomes:
            raise AssertionError("unexpected extra API call")

        outcome = self.outcomes.pop(0)

        if isinstance(outcome, BaseException):
            raise outcome

        return _Message(outcome)


class _Client:
    """Stands in for anthropic.Anthropic; every call goes through the real llm.ask."""

    def __init__(self, *outcomes):
        self.messages = _Messages(outcomes)

    @property
    def calls(self):
        return self.messages.calls


def _refused() -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request)

    return anthropic.APIStatusError("bad request", response=response, body=None)


def _entity(**overrides) -> extract.ExtractedEntity:
    fields = {
        "name": "Fortinet",
        "entity_type": "vendor",
        "role": "affected",
        "mention_text": "Fortinet",
        "evidence": "Fortinet has released FortiOS 7.4.7",
    }
    fields.update(overrides)

    return extract.ExtractedEntity(**fields)


def _fact(**overrides) -> extract.ExtractedFact:
    fields = {
        "key": "patch_status",
        "value": "patch_available",
        "numeric": None,
        "evidence": "Fortinet has released FortiOS 7.4.7",
    }
    fields.update(overrides)

    return extract.ExtractedFact(**fields)


def _extraction(**overrides) -> extract.Extraction:
    fields = {
        "event_title": "FortiOS SSL-VPN flaw exploited",
        "event_kind": "vulnerability",
        "severity": "high",
        "development_type": "patch_or_mitigation",
        "delta_summary": "Fortinet shipped a fix.",
        "entities": [_entity()],
        "facts": [_fact()],
    }
    fields.update(overrides)

    return extract.Extraction(**fields)


def _adjudication(**overrides) -> resolve.Adjudication:
    fields = {
        "verdict": "NEW",
        "event_id": None,
        "confidence": 0.2,
        "reasoning": "Nothing on file resembles this.",
        "evidence": "Fortinet has released FortiOS 7.4.7",
    }
    fields.update(overrides)

    return resolve.Adjudication(**fields)


class _ResolveTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        self.run_id = store.start_run(self.con, NOW)

    def _article(
        self,
        article_id="a1",
        *,
        title="Fortinet patches SSL-VPN flaw",
        snippet="Fortinet has released FortiOS 7.4.7 to address the flaw.",
        source="BleepingComputer",
        published_at=None,
        body="Attackers exploited the bug before the fix landed.",
        now=NOW,
    ) -> dict:
        article = {
            "id": article_id,
            "url": f"https://example.com/{article_id}",
            "title": title,
            "source": source,
            "snippet": snippet,
            "body": body,
        }

        if published_at is not None:
            article["published_at"] = published_at

        store.upsert_article(self.con, article, self.run_id, now)

        return article

    def _entity(self, name, entity_type, *, status="confirmed", generic=0) -> int:
        stamp = NOW.isoformat()
        cur = self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm, status,"
            " is_generic, first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (entity_type, name, naming.name_norm(name), status, generic, stamp, stamp),
        )
        entity_id = cur.lastrowid
        self._subtype(entity_id, entity_type, name)
        self.con.commit()

        return entity_id

    def _subtype(self, entity_id, entity_type, name):
        found = entities.CVE_PATTERN.search(name)

        if entity_type == "vulnerability":
            self.con.execute(
                "INSERT INTO vulnerabilities (entity_id, cve_id) VALUES (?, ?)",
                (entity_id, found.group().upper() if found else None),
            )

            return

        if entity_type == "product":
            self.con.execute(
                "INSERT INTO products (entity_id) VALUES (?)", (entity_id,)
            )

            return

        self.con.execute(
            f"INSERT INTO {entity_type}s (entity_id) VALUES (?)",  # nosec B608
            (entity_id,),
        )

    def _event(
        self,
        *,
        title="FortiOS SSL-VPN flaw",
        kind="vulnerability",
        article=None,
        links=(),
        state=None,
        last_activity_at=None,
        occurred_at=None,
        now=NOW,
    ) -> int:
        event_id = events.create(
            self.con,
            title=title,
            kind=kind,
            severity="high",
            article=article or {},
            run_id=self.run_id,
            now=now,
        )

        if article is not None:
            self._append(event_id, article["id"], occurred_at=occurred_at or now)

        for entity_id in links:
            self._link(event_id, entity_id)

        if state is not None:
            self.con.execute(
                "UPDATE events SET state = ? WHERE event_id = ?", (state, event_id)
            )

        if last_activity_at is not None:
            self.con.execute(
                "UPDATE events SET last_activity_at = ? WHERE event_id = ?",
                (last_activity_at, event_id),
            )

        self.con.commit()

        return event_id

    def _append(
        self,
        event_id,
        article_id,
        *,
        occurred_at=NOW,
        materiality="material",
        delta_summary="First report",
    ):
        return events.append(
            self.con,
            event_id=event_id,
            article_id=article_id,
            occurred_at=occurred_at,
            development_type="initial_report",
            materiality=materiality,
            delta_summary=delta_summary,
            evidence=None,
            confidence=0.9,
            run_id=self.run_id,
            now=NOW,
        )

    def _link(self, event_id, entity_id, *, rel_type=None, retracted=False):
        kind = self.con.execute(
            "SELECT entity_type FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()[0]
        rel_id = entities.upsert_relationship(
            self.con,
            src_id=event_id,
            dst_id=entity_id,
            rel_type=rel_type or resolve.RELATIONSHIP_BY_TYPE[kind],
            now=NOW,
        )

        if retracted:
            self.con.execute(
                "UPDATE relationships SET retracted_at = ? WHERE rel_id = ?",
                (NOW.isoformat(), rel_id),
            )
            self.con.commit()

        return rel_id

    def _merge(self, losing_id, surviving_id):
        self.con.execute(
            "UPDATE entities SET merged_into = ?, merged_at = ? WHERE entity_id = ?",
            (surviving_id, NOW.isoformat(), losing_id),
        )
        self.con.commit()

    def _candidates(self, *, article=None, extraction=None, entity_ids=None, **kwargs):
        fields = {
            "article": article or self._article(),
            "extraction": extraction or _extraction(),
            "entity_ids": entity_ids or {},
            "kind": "vulnerability",
            "now": NOW,
        }
        fields.update(kwargs)

        return resolve.candidates(self.con, **fields)

    def _resolve(self, client=None, *, extraction=_UNSET, **kwargs):
        fields = {
            "article": kwargs.pop("article", None) or self._article(),
            "extraction": _extraction() if extraction is _UNSET else extraction,
            "run_id": self.run_id,
            "now": NOW,
            "cfg": {},
        }
        fields.update(kwargs)

        return resolve.resolve_article(self.con, client or _Client(), **fields)

    def _timeline(self, event_id):
        return self._rows(
            "SELECT * FROM event_timeline WHERE event_id = ? ORDER BY entry_id",
            event_id,
        )

    def _edges(self, rel_type=None):
        if rel_type is None:
            return self._rows("SELECT * FROM relationships ORDER BY rel_id")

        return self._rows(
            "SELECT * FROM relationships WHERE rel_type = ? ORDER BY rel_id", rel_type
        )

    def _events(self):
        return self._rows("SELECT * FROM events ORDER BY event_id")

    def _event_row(self, event_id):
        return self._rows("SELECT * FROM events WHERE event_id = ?", event_id)[0]

    def _decisions(self, scope="event"):
        return [
            row
            for row in store.decisions(self.con, scope=scope)
            if row["scope"] == scope
        ]

    def _rows(self, statement, *params):
        return self.con.execute(statement, params).fetchall()


class TestTheTimeGate(_ResolveTest):

    def test_an_event_inside_the_gate_is_a_candidate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(
            links=[vuln], last_activity_at=(NOW - timedelta(days=20)).isoformat()
        )

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual([c.event_id for c in found], [event_id])
        self.assertTrue(found[0].signals.shared_cve)

    def test_an_event_older_than_the_gate_is_not_a_candidate(self):
        vendor = self._entity("Fortinet", "vendor")
        self._event(
            links=[vendor], last_activity_at=(NOW - timedelta(days=22)).isoformat()
        )

        self.assertEqual(self._candidates(entity_ids={"vendor": [vendor]}), [])

    def test_a_regulatory_event_stays_in_the_gate_for_four_months(self):
        vendor = self._entity("Fortinet", "vendor")
        event_id = self._event(
            kind="regulatory",
            links=[vendor],
            last_activity_at=(NOW - timedelta(days=100)).isoformat(),
        )

        found = self._candidates(entity_ids={"vendor": [vendor]}, kind="regulatory")

        self.assertEqual([c.event_id for c in found], [event_id])

    def test_a_shared_cve_bypasses_the_time_gate_entirely(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(
            links=[vuln], last_activity_at=(NOW - timedelta(days=200)).isoformat()
        )

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual([c.event_id for c in found], [event_id])
        self.assertTrue(found[0].signals.shared_cve)

    def test_a_retracted_vulnerability_link_does_not_bypass_the_time_gate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(last_activity_at=(NOW - timedelta(days=200)).isoformat())
        self._link(event_id, vuln, retracted=True)

        self.assertEqual(self._candidates(entity_ids={"vulnerability": [vuln]}), [])

    def test_a_shared_vendor_does_not_bypass_the_time_gate(self):
        vendor = self._entity("Fortinet", "vendor")
        self._event(
            links=[vendor], last_activity_at=(NOW - timedelta(days=200)).isoformat()
        )

        self.assertEqual(self._candidates(entity_ids={"vendor": [vendor]}), [])

    def test_an_unknown_kind_gets_no_more_than_the_default_gate(self):
        vendor = self._entity("Fortinet", "vendor")
        self._event(
            kind="other",
            links=[vendor],
            last_activity_at=(NOW - timedelta(days=35)).isoformat(),
        )

        self.assertEqual(
            self._candidates(entity_ids={"vendor": [vendor]}, kind="not_a_kind"), []
        )

    def test_an_unknown_kind_falls_back_to_the_default_gate(self):
        vendor = self._entity("Fortinet", "vendor")
        event_id = self._event(
            kind="other",
            links=[vendor],
            last_activity_at=(NOW - timedelta(days=25)).isoformat(),
        )

        found = self._candidates(entity_ids={"vendor": [vendor]}, kind="not_a_kind")

        self.assertEqual([c.event_id for c in found], [event_id])

    def test_every_event_kind_has_a_time_gate(self):
        self.assertEqual(sorted(resolve.TIME_GATE_DAYS), sorted(extract.EVENT_KINDS))

    def test_a_merged_event_is_never_a_candidate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        losing = self._event(links=[vuln])
        surviving = self._event(title="Another flaw")
        self._merge(losing, surviving)

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual([c.event_id for c in found], [surviving])

    def test_an_archived_event_is_never_a_candidate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln], state="archived")

        self.assertEqual(self._candidates(entity_ids={"vulnerability": [vuln]}), [])


class TestSharedEntitySignals(_ResolveTest):

    def _signals(self, entity_ids, **kwargs):
        found = self._candidates(entity_ids=entity_ids, **kwargs)
        self.assertEqual(len(found), 1)

        return found[0].signals

    def test_a_shared_product_is_evidence(self):
        product = self._entity("FortiOS", "product")
        self._event(links=[product])

        signals = self._signals({"product": [product]})

        self.assertTrue(signals.shared_product)
        self.assertFalse(signals.shared_actor)

    def test_a_shared_actor_is_evidence(self):
        actor = self._entity("Volt Typhoon", "actor")
        self._event(links=[actor])

        self.assertTrue(self._signals({"actor": [actor]}).shared_actor)

    def test_a_shared_vendor_is_evidence(self):
        vendor = self._entity("Fortinet", "vendor")
        self._event(links=[vendor])

        signals = self._signals({"vendor": [vendor]})

        self.assertTrue(signals.shared_vendor)
        self.assertFalse(signals.vendor_is_generic)

    def test_an_entity_the_event_does_not_carry_is_not_shared(self):
        mine = self._entity("Fortinet", "vendor")
        theirs = self._entity("Cisco", "vendor")
        self._event(links=[theirs])

        self.assertFalse(self._signals({"vendor": [mine]}).shared_vendor)

    def test_a_provisional_entity_produces_no_candidate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability", status="provisional")
        self._event(links=[vuln], last_activity_at=NOW.isoformat())

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertFalse(found[0].signals.shared_cve)
        self.assertEqual(scoring.classify(found), ("auto_new", None))

    def test_a_merged_entity_still_matches_through_its_survivor(self):
        surviving = self._entity("CVE-2026-1111", "vulnerability")
        losing = self._entity("CVE-2026-9999", "vulnerability")
        self._event(links=[losing])
        self._merge(losing, surviving)

        self.assertTrue(self._signals({"vulnerability": [surviving]}).shared_cve)

    def test_a_retracted_link_is_not_evidence(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(last_activity_at=NOW.isoformat())
        self._link(event_id, vuln, retracted=True)

        self.assertFalse(self._signals({"vulnerability": [vuln]}).shared_cve)

    def test_a_generic_vendor_is_flagged_as_generic(self):
        vendor = self._entity("Microsoft", "vendor", generic=1)
        self._event(links=[vendor])

        signals = self._signals({"vendor": [vendor]})

        self.assertTrue(signals.shared_vendor)
        self.assertTrue(signals.vendor_is_generic)

    def test_one_named_vendor_among_generics_is_not_generic(self):
        generic = self._entity("Microsoft", "vendor", generic=1)
        named = self._entity("Fortinet", "vendor")
        self._event(links=[generic, named])

        signals = self._signals({"vendor": [generic, named]})

        self.assertFalse(signals.vendor_is_generic)

    def test_two_different_named_vendors_conflict(self):
        mine = self._entity("Fortinet", "vendor")
        theirs = self._entity("Cisco", "vendor")
        self._event(links=[theirs], last_activity_at=NOW.isoformat())

        self.assertTrue(self._signals({"vendor": [mine]}).conflicting_vendor)

    def test_a_generic_vendor_never_conflicts(self):
        mine = self._entity("Microsoft", "vendor", generic=1)
        theirs = self._entity("Cisco", "vendor")
        self._event(links=[theirs], last_activity_at=NOW.isoformat())

        self.assertFalse(self._signals({"vendor": [mine]}).conflicting_vendor)

    def test_a_generic_vendor_on_the_candidate_never_conflicts(self):
        mine = self._entity("Fortinet", "vendor")
        theirs = self._entity("Microsoft", "vendor", generic=1)
        self._event(links=[theirs], last_activity_at=NOW.isoformat())

        self.assertFalse(self._signals({"vendor": [mine]}).conflicting_vendor)

    def test_an_event_with_no_vendor_never_conflicts(self):
        mine = self._entity("Fortinet", "vendor")
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln])

        self.assertFalse(
            self._signals(
                {"vendor": [mine], "vulnerability": [vuln]}
            ).conflicting_vendor
        )

    def test_a_shared_vendor_never_conflicts(self):
        shared = self._entity("Fortinet", "vendor")
        other = self._entity("Cisco", "vendor")
        self._event(links=[shared, other])

        self.assertFalse(self._signals({"vendor": [shared]}).conflicting_vendor)

    def test_the_same_kind_is_reported(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(kind="vulnerability", links=[vuln])

        self.assertTrue(self._signals({"vulnerability": [vuln]}).same_kind)

    def test_a_different_kind_is_reported(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(kind="vulnerability", links=[vuln])

        self.assertFalse(
            self._signals({"vulnerability": [vuln]}, kind="breach").same_kind
        )

    def test_a_cve_shared_across_kinds_does_not_auto_match(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(kind="vulnerability", links=[vuln])

        found = self._candidates(entity_ids={"vulnerability": [vuln]}, kind="breach")
        verdict, _ = scoring.classify(found)

        self.assertEqual(verdict, "adjudicate")


class TestRecencyAndTitleSignals(_ResolveTest):

    def test_days_since_activity_comes_from_the_event(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(
            links=[vuln], last_activity_at=(NOW - timedelta(days=6)).isoformat()
        )

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertAlmostEqual(found[0].signals.days_since_activity, 6.0)

    def test_activity_in_the_future_does_not_inflate_the_score(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(
            links=[vuln], last_activity_at=(NOW + timedelta(days=3)).isoformat()
        )

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual(found[0].signals.days_since_activity, 0.0)

    def test_an_unparseable_activity_stamp_is_treated_as_current(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln], last_activity_at="yesterday afternoon")

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual(found[0].signals.days_since_activity, 0.0)

    def test_a_naive_activity_stamp_is_read_as_utc(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(
            links=[vuln],
            last_activity_at=(NOW - timedelta(days=4)).replace(tzinfo=None).isoformat(),
        )

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertAlmostEqual(found[0].signals.days_since_activity, 4.0)

    def test_title_similarity_uses_the_events_most_recent_article(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        event_id = self._event(article=first, links=[vuln])
        recent = self._article("recent", title="Nothing whatsoever in common")
        self._append(event_id, "recent", occurred_at=NOW + timedelta(hours=1))

        found = self._candidates(
            article=self._article("new", title=first["title"], snippet="different"),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(recent["title"], "Nothing whatsoever in common")
        self.assertAlmostEqual(found[0].signals.title_similarity, 0.0)

    def test_an_identical_content_hash_matches_any_article_on_the_timeline(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        event_id = self._event(article=first, links=[vuln])
        self._article("recent", title="Nothing whatsoever in common")
        self._append(event_id, "recent", occurred_at=NOW + timedelta(hours=1))
        twin = self._article("twin", title=first["title"], snippet=first["snippet"])

        found = self._candidates(article=twin, entity_ids={"vulnerability": [vuln]})

        self.assertEqual(found[0].signals.title_similarity, 1.0)

    def test_an_event_with_no_articles_has_no_title_similarity(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln])

        found = self._candidates(entity_ids={"vulnerability": [vuln]})

        self.assertEqual(found[0].signals.title_similarity, 0.0)

    def test_a_rewritten_headline_still_scores_similar(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        self._event(article=first, links=[vuln])

        found = self._candidates(
            article=self._article("new", title="Fortinet patches the SSL-VPN flaw"),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.title_similarity, 1.0)


class TestTheFullTextSignal(_ResolveTest):

    WELL_BEFORE_THE_WINDOW = resolve.TERM_WINDOW_DAYS + 30

    def _corpus(self, count=10):
        for index in range(count):
            self._article(f"filler{index}", title="Weekly security roundup", snippet="")

    def _weaker_match(self):
        """A second, worse match, so the min-max normalisation has a spread to work on.

        With a single matching row the query has separated nothing, and store.fts_scores
        scores that as no evidence rather than as a perfect match.
        """
        self._article(
            "weaker",
            title="Weekly security roundup",
            snippet="Among much else, Zerthax got a passing mention this week.",
        )

    def test_a_rare_shared_term_lifts_the_event(self):
        self._corpus(20)
        self._weaker_match()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article(
            "earlier",
            title="Zerthax appliance flaw",
            snippet="The Zerthax appliance is affected.",
        )
        event_id = self._event(article=earlier, links=[vuln])

        found = self._candidates(
            article=self._article(
                "new", title="Zerthax appliance patched", snippet="Zerthax again."
            ),
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].event_id, event_id)
        self.assertGreater(found[0].signals.fts_score, 0.0)

    def test_a_rare_term_named_only_by_an_entity_lifts_the_event(self):
        self._corpus(20)
        self._weaker_match()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article(
            "earlier",
            title="Appliance flaw report",
            snippet="The Zerthax appliance is affected.",
        )
        self._event(article=earlier, links=[vuln])

        found = self._candidates(
            article=self._article("new", title="Appliance patched", snippet="Fixed."),
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertGreater(found[0].signals.fts_score, 0.0)

    def test_a_rare_term_carried_only_by_the_headline_lifts_the_event(self):
        self._corpus(20)
        self._weaker_match()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article(
            "earlier", title="Zerthax appliance flaw", snippet="Details."
        )
        self._event(article=earlier, links=[vuln])

        found = self._candidates(
            article=self._article(
                "new", title="Zerthax appliance patched", snippet="Fixed."
            ),
            extraction=_extraction(entities=[]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertGreater(found[0].signals.fts_score, 0.0)

    def test_an_article_outside_the_term_window_does_not_pad_the_corpus(self):
        ancient = NOW - timedelta(days=TestTheFullTextSignal.WELL_BEFORE_THE_WINDOW)

        for index in range(20):
            self._article(
                f"ancient{index}", title="Ancient news", snippet="", now=ancient
            )

        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article(
            "earlier", title="Zerthax appliance flaw", snippet="Zerthax is affected."
        )
        self._event(article=earlier, links=[vuln])

        found = self._candidates(
            article=self._article("new", title="Zerthax patched", snippet="Zerthax."),
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.fts_score, 0.0)

    def test_a_term_common_across_the_corpus_is_not_evidence(self):
        self._corpus()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article(
            "earlier", title="Weekly security roundup", snippet="Roundup."
        )
        self._event(article=earlier, links=[vuln])

        found = self._candidates(
            article=self._article("new", title="Weekly security roundup", snippet="x"),
            extraction=_extraction(entities=[]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.fts_score, 0.0)

    def test_an_article_does_not_vouch_for_its_own_event(self):
        self._corpus()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        article = self._article(
            "new", title="Zerthax appliance flaw", snippet="Zerthax is affected."
        )
        self._event(article=article, links=[vuln])

        found = self._candidates(
            article=article,
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.fts_score, 0.0)

    def test_the_events_best_article_sets_its_score(self):
        self._corpus(20)
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        best = self._article(
            "best", title="Zerthax Zerthax", snippet="Zerthax Zerthax."
        )
        event_id = self._event(article=best, links=[vuln])
        self._article(
            "worst",
            title="Weekly security roundup",
            snippet="Zerthax " + "unrelated filler prose. " * 80,
        )
        self._append(event_id, "worst", occurred_at=NOW - timedelta(hours=1))

        found = self._candidates(
            article=self._article("new", title="Zerthax patched", snippet="Fixed."),
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.fts_score, 1.0)

    def test_an_article_on_no_timeline_lends_no_score(self):
        self._corpus()
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._article(
            "loose", title="Zerthax appliance flaw", snippet="Zerthax is affected."
        )
        self._event(links=[vuln])

        found = self._candidates(
            article=self._article("new", title="Zerthax patched", snippet="Zerthax."),
            extraction=_extraction(entities=[_entity(name="Zerthax")]),
            entity_ids={"vulnerability": [vuln]},
        )

        self.assertEqual(found[0].signals.fts_score, 0.0)


class TestCandidateOrdering(_ResolveTest):

    def test_candidates_come_back_best_first_and_scored(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        vendor = self._entity("Fortinet", "vendor")
        weak = self._event(title="Vendor news", links=[vendor])
        strong = self._event(title="The flaw", links=[vuln, vendor])

        found = self._candidates(
            entity_ids={"vulnerability": [vuln], "vendor": [vendor]}
        )

        self.assertEqual([c.event_id for c in found], [strong, weak])
        self.assertGreater(found[0].score, found[1].score)
        self.assertEqual(found[0].score, scoring.score(found[0].signals))


class TestTheAdjudicationPrompt(_ResolveTest):

    def _shortlist(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        article = self._article("old", title="An older report")
        event_id = self._event(article=article, links=[vuln])

        return [
            scoring.Candidate(
                event_id=event_id, signals=scoring.Signals(shared_cve=True), score=0.9
            )
        ]

    def test_the_prompt_tells_the_model_to_prefer_splitting(self):
        self.assertIn(
            "If two candidates could plausibly be the same story but you are not"
            " certain, answer UNCERTAIN. Creating a separate event is a minor cost;"
            " wrongly merging two stories permanently hides news from the reader."
            " Prefer NEW.",
            " ".join(resolve.ADJUDICATION_SYSTEM.split()),
        )

    def test_an_answer_comes_back_parsed(self):
        client = _Client(_adjudication(verdict="MATCH", event_id=7, confidence=0.9))

        answer = resolve.adjudicate(
            client,
            article=self._article(),
            candidates=self._shortlist(),
            blocks={7: "event #7"},
        )

        self.assertEqual(answer.verdict, "MATCH")
        self.assertEqual(answer.event_id, 7)

    def test_adjudication_asks_the_opus_model_and_counts_its_tokens(self):
        client = _Client(_adjudication())
        usage = llm.UsageTracker()

        resolve.adjudicate(
            client,
            article=self._article(),
            candidates=self._shortlist(),
            blocks={},
            usage=usage,
        )

        self.assertEqual(client.calls[0]["model"], llm.OPUS)
        self.assertEqual(usage.total.calls, 1)
        self.assertEqual(usage.total.input_tokens, 13)

    def test_a_refused_call_yields_no_answer(self):
        client = _Client(_refused())

        answer = resolve.adjudicate(
            client, article=self._article(), candidates=[], blocks={}
        )

        self.assertIsNone(answer)

    def test_the_prompt_carries_the_article_and_every_candidate_block(self):
        client = _Client(_adjudication())
        shortlist = self._shortlist()
        event_id = shortlist[0].event_id

        resolve.adjudicate(
            client,
            article=self._article(title="Fortinet patches SSL-VPN flaw"),
            candidates=shortlist,
            blocks={event_id: "dossier extract for the flaw"},
        )
        prompt = client.calls[0]["messages"][0]["content"]

        self.assertIn("Fortinet patches SSL-VPN flaw", prompt)
        self.assertIn("dossier extract for the flaw", prompt)
        self.assertIn(str(event_id), prompt)

    def test_a_candidate_without_a_block_is_still_named(self):
        client = _Client(_adjudication())
        shortlist = self._shortlist()

        resolve.adjudicate(
            client, article=self._article(), candidates=shortlist, blocks={}
        )
        prompt = client.calls[0]["messages"][0]["content"]

        self.assertIn(f"#{shortlist[0].event_id}", prompt)

    def test_a_long_article_is_clipped_before_it_reaches_the_model(self):
        client = _Client(_adjudication())

        resolve.adjudicate(
            client,
            article=self._article(snippet="filler " * 4000),
            candidates=[],
            blocks={},
        )
        prompt = client.calls[0]["messages"][0]["content"]

        self.assertLess(len(prompt), resolve.PROMPT_ARTICLE_CHARS + 800)

    def test_the_article_body_never_reaches_the_adjudicator(self):
        client = _Client(_adjudication())

        resolve.adjudicate(
            client,
            article=self._article(body="Attackers exploited the bug"),
            candidates=[],
            blocks={},
        )

        self.assertNotIn(
            "Attackers exploited the bug", client.calls[0]["messages"][0]["content"]
        )


class _AdjudicatedTest(_ResolveTest):
    """One shortlisted candidate that shares a vendor and a product, but no CVE."""

    def setUp(self):
        super().setUp()
        self.vendor = self._entity("Fortinet", "vendor")
        self.product = self._entity("Fortinet FortiOS", "product")
        self.older = self._article(
            "old", title="An unrelated headline about appliances", snippet="Older."
        )
        self.event_id = self._event(
            title="FortiOS SSL-VPN flaw",
            article=self.older,
            links=[self.vendor, self.product],
        )
        self.article = self._article(
            "a1",
            title="Fortinet ships a fix",
            snippet="Fortinet has released FortiOS 7.4.7 to address the flaw.",
        )

    def _extraction(self, **overrides):
        fields = {
            "entities": [
                _entity(name="Fortinet", entity_type="vendor"),
                _entity(name="FortiOS", entity_type="product", role="affected"),
            ]
        }
        fields.update(overrides)

        return _extraction(**fields)

    def _adjudicated(self, answer, **kwargs):
        return self._resolve(
            _Client(answer),
            article=self.article,
            extraction=self._extraction(),
            **kwargs,
        )

    def _decision(self):
        rows = self._decisions()
        self.assertEqual(len(rows), 1)

        return rows[0]

    def test_the_configured_reasoning_model_reaches_the_adjudicator(self):
        """The wiring, not the helper: assert the model on the call that was made."""
        client = _Client(_adjudication(verdict="NEW", event_id=None, confidence=0.2))

        self._resolve(
            client,
            article=self.article,
            extraction=self._extraction(),
            cfg={"anthropic": {"model": "fast-x", "reasoning_model": "deep-x"}},
        )

        self.assertEqual({call["model"] for call in client.calls}, {"deep-x"})

    def test_an_unconfigured_run_still_adjudicates_with_opus(self):
        client = _Client(_adjudication(verdict="NEW", event_id=None, confidence=0.2))

        self._resolve(
            client,
            article=self.article,
            extraction=self._extraction(),
            cfg={},
        )

        self.assertEqual({call["model"] for call in client.calls}, {llm.OPUS})

    def test_the_fixture_reaches_adjudication(self):
        found = resolve.candidates(
            self.con,
            article=self.article,
            extraction=self._extraction(),
            entity_ids={"vendor": [self.vendor], "product": [self.product]},
            kind="vulnerability",
            now=NOW,
        )

        self.assertEqual(scoring.classify(found)[0], "adjudicate")

    def test_a_confident_match_links_the_article_to_that_event(self):
        event_id = self._adjudicated(
            _adjudication(verdict="MATCH", event_id=self.event_id, confidence=0.9)
        )

        self.assertEqual(event_id, self.event_id)
        self.assertEqual(len(self._events()), 1)
        self.assertEqual(
            [row["article_id"] for row in self._timeline(self.event_id)],
            ["old", "a1"],
        )
        self.assertEqual(self._timeline(self.event_id)[-1]["confidence"], 0.9)
        decision = self._decision()
        self.assertEqual(decision["decision"], "match")
        self.assertEqual(decision["chosen_id"], self.event_id)
        self.assertEqual(decision["confidence"], 0.9)
        self.assertEqual(decision["threshold"], resolve.MATCH_CONFIDENCE)
        self.assertEqual(decision["model"], llm.OPUS)
        self.assertEqual(decision["evidence_verified"], 1)

    def test_a_match_exactly_at_the_threshold_links(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH",
                event_id=self.event_id,
                confidence=resolve.MATCH_CONFIDENCE,
            )
        )

        self.assertEqual(event_id, self.event_id)
        self.assertEqual(self._decision()["decision"], "match")

    def test_a_middling_match_splits_and_leaves_a_duplicate_pointer(self):
        event_id = self._adjudicated(
            _adjudication(verdict="MATCH", event_id=self.event_id, confidence=0.7)
        )

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(len(self._events()), 2)
        edges = self._edges("possible_duplicate_of")
        self.assertEqual(
            [(row["src_id"], row["dst_id"]) for row in edges],
            [(event_id, self.event_id)],
        )
        self.assertEqual(edges[0]["confidence"], 0.7)
        decision = self._decision()
        self.assertEqual(decision["decision"], "uncertain_split")
        self.assertEqual(decision["created_id"], event_id)
        self.assertEqual(decision["chosen_id"], self.event_id)

    def test_a_match_exactly_at_the_split_floor_still_splits(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH", event_id=self.event_id, confidence=resolve.SPLIT_FLOOR
            )
        )

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(self._decision()["decision"], "uncertain_split")
        self.assertEqual(len(self._edges("possible_duplicate_of")), 1)

    def test_a_weak_match_splits_without_a_pointer(self):
        event_id = self._adjudicated(
            _adjudication(verdict="MATCH", event_id=self.event_id, confidence=0.5)
        )

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(self._edges("possible_duplicate_of"), [])
        self.assertEqual(self._decision()["decision"], "new")

    def test_an_uncertain_verdict_splits_and_leaves_a_pointer(self):
        event_id = self._adjudicated(
            _adjudication(verdict="UNCERTAIN", event_id=self.event_id, confidence=0.95)
        )

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(
            [
                (row["src_id"], row["dst_id"])
                for row in self._edges("possible_duplicate_of")
            ],
            [(event_id, self.event_id)],
        )
        self.assertEqual(self._decision()["decision"], "uncertain_split")

    def test_an_uncertain_verdict_naming_nothing_points_at_the_best_candidate(self):
        event_id = self._adjudicated(
            _adjudication(verdict="UNCERTAIN", event_id=None, confidence=0.5)
        )

        self.assertEqual(
            [
                (row["src_id"], row["dst_id"])
                for row in self._edges("possible_duplicate_of")
            ],
            [(event_id, self.event_id)],
        )

    def test_a_new_verdict_creates_an_event_with_no_pointer(self):
        event_id = self._adjudicated(_adjudication(verdict="NEW", event_id=None))

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(self._edges("possible_duplicate_of"), [])
        decision = self._decision()
        self.assertEqual(decision["decision"], "new")
        self.assertEqual(decision["created_id"], event_id)

    def test_a_failed_call_splits_rather_than_guessing(self):
        event_id = self._adjudicated(_refused())

        self.assertNotEqual(event_id, self.event_id)
        self.assertEqual(self._edges("possible_duplicate_of"), [])
        decision = self._decision()
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["method"], "fallback_split")

    def test_a_verdict_outside_the_vocabulary_splits(self):
        event_id = self._adjudicated(
            _adjudication(verdict="MAYBE", event_id=self.event_id, confidence=0.99)
        )

        self.assertNotEqual(event_id, self.event_id)
        decision = self._decision()
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["method"], "fallback_split")
        self.assertEqual(decision["evidence_verified"], 1)

    def test_a_match_on_an_event_that_was_never_a_candidate_is_refused(self):
        stranger = self._event(title="A completely different story", kind="breach")

        event_id = self._adjudicated(
            _adjudication(verdict="MATCH", event_id=stranger, confidence=0.99)
        )

        self.assertNotIn(event_id, (stranger, self.event_id))
        self.assertEqual(self._timeline(stranger), [])
        self.assertEqual(self._edges("possible_duplicate_of"), [])
        decision = self._decision()
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["method"], "fallback_split")
        self.assertEqual(decision["evidence_verified"], 1)

    def test_an_unquotable_evidence_span_is_not_honoured(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH",
                event_id=self.event_id,
                confidence=0.99,
                evidence="Fortinet has released FortiOS 9.9.9",
            )
        )

        self.assertNotEqual(event_id, self.event_id)
        decision = self._decision()
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["evidence_verified"], 0)

    def test_an_empty_evidence_span_quotes_nothing(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH",
                event_id=self.event_id,
                confidence=0.99,
                evidence="   ",
            )
        )

        self.assertNotEqual(event_id, self.event_id)
        decision = self._decision()
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["evidence_verified"], 0)

    def test_evidence_quoted_from_the_candidate_dossier_is_honoured(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH",
                event_id=self.event_id,
                confidence=0.99,
                evidence="FortiOS SSL-VPN flaw",
            )
        )

        self.assertEqual(event_id, self.event_id)
        self.assertEqual(self._decision()["evidence_verified"], 1)

    def test_evidence_quoted_across_a_line_break_is_honoured(self):
        event_id = self._adjudicated(
            _adjudication(
                verdict="MATCH",
                event_id=self.event_id,
                confidence=0.99,
                evidence="severity high event:",
            )
        )

        self.assertEqual(event_id, self.event_id)

    def test_an_uncertain_verdict_points_at_the_candidate_it_names(self):
        second = self._event(title="A second Fortinet story", links=[self.vendor])

        event_id = self._adjudicated(
            _adjudication(verdict="UNCERTAIN", event_id=second, confidence=0.5)
        )

        self.assertEqual(
            [
                (row["src_id"], row["dst_id"])
                for row in self._edges("possible_duplicate_of")
            ],
            [(event_id, second)],
        )

    def test_a_new_verdict_vouches_for_the_event_it_creates(self):
        event_id = self._adjudicated(
            _adjudication(verdict="NEW", event_id=None, confidence=0.8)
        )

        self.assertEqual(self._event_row(event_id)["creation_confidence"], 0.8)

    def test_a_split_from_a_claimed_match_vouches_for_nothing(self):
        event_id = self._adjudicated(
            _adjudication(verdict="MATCH", event_id=self.event_id, confidence=0.7)
        )

        self.assertIsNone(self._event_row(event_id)["creation_confidence"])

    def test_the_shortlist_is_logged_with_the_decision(self):
        self._adjudicated(_adjudication(verdict="NEW", event_id=None))

        self.assertEqual(self._decision()["candidates"][0]["event_id"], self.event_id)

    def test_an_exhausted_budget_splits_without_calling_the_model(self):
        event_id = self._resolve(
            _Client(),
            article=self.article,
            extraction=self._extraction(),
            budget=resolve.Budget(limit=0),
        )

        self.assertNotEqual(event_id, self.event_id)
        decision = self._decision()
        self.assertEqual(decision["decision"], "new")
        self.assertEqual(decision["method"], "cap_exceeded")

    def test_one_adjudication_is_charged_to_the_budget(self):
        budget = resolve.Budget(limit=2)

        self._resolve(
            _Client(_adjudication()),
            article=self.article,
            extraction=self._extraction(),
            budget=budget,
        )

        self.assertEqual(budget.used, 1)

    def test_the_candidate_block_is_bounded_to_five_timeline_entries(self):
        for index in range(9):
            self._article(f"filler{index}")
            self._append(
                self.event_id,
                f"filler{index}",
                occurred_at=NOW + timedelta(hours=index + 1),
                delta_summary=f"Development {index}",
            )
        client = _Client(_adjudication())

        self._resolve(client, article=self.article, extraction=self._extraction())
        prompt = client.calls[0]["messages"][0]["content"]

        self.assertEqual(prompt.count("Development "), 5)
        self.assertIn("further entries not shown", prompt)


class TestTheAutomaticPaths(_ResolveTest):

    def test_an_article_with_nothing_to_match_creates_an_event(self):
        event_id = self._resolve(_Client())

        rows = self._events()
        self.assertEqual([row["event_id"] for row in rows], [event_id])
        self.assertEqual(rows[0]["title"], "FortiOS SSL-VPN flaw exploited")
        self.assertEqual(rows[0]["kind"], "vulnerability")
        self.assertEqual(rows[0]["severity"], "high")
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "new")
        self.assertEqual(decision["method"], "auto_new")
        self.assertEqual(decision["created_id"], event_id)

    def test_a_shared_cve_of_the_same_kind_matches_without_the_model(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(links=[vuln])
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )

        event_id = self._resolve(_Client(), extraction=extraction)

        self.assertEqual(event_id, existing)
        self.assertEqual(len(self._events()), 1)
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "match")
        self.assertEqual(decision["method"], "auto_match")

    def test_the_same_cve_under_a_different_kind_is_adjudicated(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(kind="vulnerability", links=[vuln])
        extraction = _extraction(
            event_kind="breach",
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ],
        )

        event_id = self._resolve(
            _Client(_adjudication(verdict="NEW")), extraction=extraction
        )

        self.assertNotEqual(event_id, existing)
        self.assertEqual(self._decisions()[0]["method"], "adjudicated")

    def test_an_automatic_match_records_the_score_it_believed(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(links=[vuln])
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        entry = self._timeline(existing)[-1]
        self.assertIsNotNone(entry["confidence"])
        self.assertEqual(entry["confidence"], self._decisions()[0]["confidence"])

    def test_a_wire_story_rerun_by_another_outlet_is_absorbed_as_a_duplicate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        existing = self._event(article=first, links=[vuln])
        extraction = _extraction(
            event_kind="breach",
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ],
        )
        syndicated = self._article(
            "a2", title="Fortinet patches SSL-VPN flaw", source="Other Outlet"
        )

        event_id = self._resolve(_Client(), article=syndicated, extraction=extraction)

        self.assertEqual(event_id, existing)
        entry = self._timeline(existing)[-1]
        self.assertEqual(entry["article_id"], "a2")
        self.assertEqual(entry["materiality"], "duplicate")
        self.assertEqual(entry["suppress_reason"], resolve.DUPLICATE_SUPPRESS_REASON)
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "match")
        self.assertEqual(decision["method"], "auto_duplicate")

    def test_a_cve_named_only_in_passing_does_not_weld_two_stories_together(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        earlier = self._article("old", title="Acme intrusion")
        existing = self._event(
            title="Acme intrusion",
            kind="breach",
            article=earlier,
            links=[vuln],
            last_activity_at=(NOW - timedelta(days=200)).isoformat(),
        )
        article = self._article(
            "a1",
            title="Globex hit by ransomware crew",
            snippet=(
                "Globex says its plants are offline. Analysts recalled"
                " CVE-2026-1111 from the Acme case."
            ),
            body="",
        )
        extraction = _extraction(
            event_kind="breach",
            entities=[
                _entity(
                    name="CVE-2026-1111",
                    entity_type="vulnerability",
                    role="mentioned",
                    mention_text="CVE-2026-1111",
                    evidence="Analysts recalled CVE-2026-1111 from the Acme case.",
                )
            ],
            facts=[],
        )

        event_id = self._resolve(_Client(), article=article, extraction=extraction)

        self.assertNotEqual(event_id, existing)
        self.assertEqual(len(self._events()), 2)
        self.assertEqual(
            [row["article_id"] for row in self._timeline(existing)], ["old"]
        )

    def test_a_researcher_credited_in_passing_carries_no_identity(self):
        actor = self._entity("Volt Typhoon", "actor")
        existing = self._event(links=[actor])
        extraction = _extraction(
            entities=[
                _entity(
                    name="Volt Typhoon",
                    entity_type="actor",
                    role="researcher",
                    mention_text="Volt Typhoon",
                )
            ],
            facts=[],
        )

        found = self._candidates(
            extraction=extraction,
            entity_ids=resolve.identity_ids([(extraction.entities[0], actor)]),
        )

        self.assertEqual([c.event_id for c in found], [existing])
        self.assertFalse(found[0].signals.shared_actor)

    def test_an_affected_entity_still_carries_identity(self):
        vendor = self._entity("Fortinet", "vendor")
        existing = self._event(links=[vendor])
        extraction = _extraction()

        found = self._candidates(
            extraction=extraction,
            entity_ids=resolve.identity_ids([(extraction.entities[0], vendor)]),
        )

        self.assertEqual([c.event_id for c in found], [existing])
        self.assertTrue(found[0].signals.shared_vendor)


class TestTheLifecycleRuns(_ResolveTest):
    """`events.apply_state` had no production caller, so no event ever left its state."""

    def _cve(self):
        return _entity(
            name="CVE-2026-1111", entity_type="vulnerability", role="subject"
        )

    def test_a_development_moves_the_event_and_stamps_the_entry(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(links=[vuln])

        self._resolve(_Client(), extraction=_extraction(entities=[self._cve()]))

        self.assertEqual(self._event_row(existing)["state"], "mitigated")
        entry = self._timeline(existing)[-1]
        self.assertEqual(entry["state_before"], "emerging")
        self.assertEqual(entry["state_after"], "mitigated")

    def test_a_correction_retracts_the_event(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(links=[vuln])

        self._resolve(
            _Client(),
            extraction=_extraction(
                development_type="correction", entities=[self._cve()]
            ),
        )

        self.assertEqual(self._event_row(existing)["state"], "retracted")

    def test_a_restated_fact_does_not_reopen_a_settled_event(self):
        """Only what Gate 1 accepted may move the machine.

        `next_state` reads the facts to decide whether a development reopens a settled
        event, and its own reasoning is that both readings are of accepted facts —
        `novelty.is_novel` refuses a backward exploitation status outright. Handing it
        every asserted fact instead would let a wire rerun that added nothing drag a
        mitigated event back to `developing`.
        """
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        existing = self._event(links=[vuln], state="mitigated")
        events.record_facts(
            self.con,
            event_id=existing,
            facts=[novelty.Fact("exploitation_status", "exploited_in_wild")],
            article_id=None,
            entry_id=None,
            now=NOW,
        )

        self._resolve(
            _Client(),
            extraction=_extraction(
                development_type="exploitation_status_change",
                entities=[self._cve()],
                facts=[
                    _fact(
                        key="exploitation_status",
                        value="exploited_in_wild",
                        evidence="Attackers exploited the bug before the fix landed.",
                    )
                ],
            ),
        )

        self.assertEqual(self._event_row(existing)["state"], "mitigated")


class TestWhatResolutionWrites(_ResolveTest):

    def test_every_extracted_entity_is_resolved_and_recorded(self):
        extraction = _extraction(
            entities=[
                _entity(name="Fortinet", entity_type="vendor"),
                _entity(
                    name="Volt Typhoon", entity_type="actor", role="attributed_actor"
                ),
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        rows = self._rows(
            "SELECT e.canonical_name, e.entity_type, ae.role FROM article_entities ae"
            " JOIN entities e ON e.entity_id = ae.entity_id ORDER BY e.entity_id"
        )
        self.assertEqual(
            [(row["canonical_name"], row["entity_type"], row["role"]) for row in rows],
            [
                ("Fortinet", "vendor", "affected"),
                ("Volt Typhoon", "actor", "attributed_actor"),
            ],
        )

    def test_the_article_is_stamped_as_resolved(self):
        self._resolve(_Client())

        stamped = self._rows("SELECT resolved_at FROM articles WHERE article_id = 'a1'")
        self.assertEqual(stamped[0]["resolved_at"], NOW.isoformat())

    def test_a_second_source_confirms_a_provisional_entity(self):
        self._resolve(_Client(), article=self._article("a1", source="One"))
        self._resolve(_Client(), article=self._article("a2", source="Two"))

        status = self._rows("SELECT status FROM entities WHERE entity_type = 'vendor'")
        self.assertEqual([row["status"] for row in status], ["confirmed"])

    def test_the_event_is_linked_to_each_of_its_entities(self):
        extraction = _extraction(
            entities=[
                _entity(name="Fortinet", entity_type="vendor"),
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                ),
                _entity(name="Acme Hospital", entity_type="vendor", role="victim"),
            ]
        )

        event_id = self._resolve(_Client(), extraction=extraction)

        edges = {
            (row["src_id"], row["rel_type"]): row["dst_id"] for row in self._edges()
        }
        self.assertEqual(
            sorted(rel for source, rel in edges if source == event_id),
            ["event_affects_vendor", "event_involves_vuln", "event_victim"],
        )

    def test_a_vendor_named_only_in_passing_is_not_linked_to_the_event(self):
        extraction = _extraction(
            entities=[
                _entity(name="Ivanti", entity_type="vendor", role="affected"),
                _entity(
                    name="Fortinet",
                    entity_type="vendor",
                    role="mentioned",
                    mention_text="Fortinet",
                    evidence="reminiscent of the Fortinet SSL-VPN bug",
                ),
            ]
        )

        event_id = self._resolve(_Client(), extraction=extraction)

        linked = self._rows(
            "SELECT n.canonical_name FROM relationships r"
            " JOIN entities n ON n.entity_id = r.dst_id WHERE r.src_id = ?",
            event_id,
        )
        self.assertEqual([row["canonical_name"] for row in linked], ["Ivanti"])

    def test_a_passing_mention_is_still_recorded_on_the_article(self):
        extraction = _extraction(
            entities=[
                _entity(name="Ivanti", entity_type="vendor", role="affected"),
                _entity(
                    name="Fortinet",
                    entity_type="vendor",
                    role="mentioned",
                    mention_text="Fortinet",
                    evidence="reminiscent of the Fortinet SSL-VPN bug",
                ),
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        rows = self._rows(
            "SELECT e.canonical_name, ae.role FROM article_entities ae"
            " JOIN entities e ON e.entity_id = ae.entity_id ORDER BY e.entity_id"
        )
        self.assertEqual(
            [(row["canonical_name"], row["role"]) for row in rows],
            [("Ivanti", "affected"), ("Fortinet", "mentioned")],
        )

    def test_a_product_is_qualified_by_the_articles_only_vendor(self):
        extraction = _extraction(
            entities=[
                _entity(name="Fortinet", entity_type="vendor"),
                _entity(name="FortiOS", entity_type="product"),
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        rows = self._rows(
            "SELECT name_norm FROM entities WHERE entity_type = 'product'"
        )
        self.assertEqual([row["name_norm"] for row in rows], ["fortinet fortios"])

    def test_a_product_stays_unqualified_when_two_vendors_are_named(self):
        extraction = _extraction(
            entities=[
                _entity(name="Fortinet", entity_type="vendor"),
                _entity(name="Cisco", entity_type="vendor"),
                _entity(name="FortiOS", entity_type="product"),
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        rows = self._rows(
            "SELECT name_norm FROM entities WHERE entity_type = 'product'"
        )
        self.assertEqual([row["name_norm"] for row in rows], ["fortios"])

    def test_a_nameless_entity_does_not_stop_the_article(self):
        extraction = _extraction(
            entities=[
                _entity(name="Ltd.", entity_type="vendor"),
                _entity(name="Fortinet", entity_type="vendor"),
            ]
        )

        event_id = self._resolve(_Client(), extraction=extraction)

        self.assertIsNotNone(event_id)
        rows = self._rows(
            "SELECT canonical_name FROM entities WHERE entity_type = 'vendor'"
        )
        self.assertEqual([row["canonical_name"] for row in rows], ["Fortinet"])

    def test_an_entity_of_an_unresolvable_type_is_skipped(self):
        extraction = _extraction(
            entities=[
                _entity(name="Some event", entity_type="event"),
                _entity(name="Fortinet", entity_type="vendor"),
            ]
        )

        event_id = self._resolve(_Client(), extraction=extraction)

        self.assertIsNotNone(event_id)
        rows = self._rows(
            "SELECT entity_type FROM entities WHERE entity_type <> 'event'"
        )
        self.assertEqual([row["entity_type"] for row in rows], ["vendor"])

    def test_a_novel_fact_makes_the_development_material(self):
        event_id = self._resolve(_Client())

        entry = self._timeline(event_id)[0]
        self.assertEqual(entry["materiality"], "material")
        self.assertEqual(entry["development_type"], "patch_or_mitigation")
        facts = self._rows("SELECT fact_key, fact_value FROM event_facts")
        self.assertEqual(
            [(row["fact_key"], row["fact_value"]) for row in facts],
            [("patch_status", "patch_available")],
        )

    def test_a_conditional_development_asserting_nothing_new_is_absorbed(self):
        extraction = _extraction(development_type="official_advisory")
        first = self._resolve(_Client(), extraction=extraction)
        second = self._resolve(
            _Client(_adjudication(verdict="MATCH", event_id=first, confidence=0.99)),
            article=self._article("a2", source="Other", title="Fortinet ships the fix"),
            extraction=extraction,
        )

        self.assertEqual(second, first)
        self.assertEqual(
            [row["materiality"] for row in self._timeline(first)],
            ["material", "absorbed"],
        )

    def test_one_novel_fact_among_known_ones_still_makes_it_material(self):
        extraction = _extraction(development_type="official_advisory")
        first = self._resolve(_Client(), extraction=extraction)
        follow_up = _extraction(
            development_type="official_advisory",
            facts=[
                _fact(),
                _fact(
                    key="victim_org",
                    value="Acme BV",
                    evidence="Fortinet has released FortiOS 7.4.7",
                ),
            ],
        )

        second = self._resolve(
            _Client(_adjudication(verdict="MATCH", event_id=first, confidence=0.99)),
            article=self._article("a2", source="Other", title="Fortinet ships the fix"),
            extraction=follow_up,
        )

        self.assertEqual(second, first)
        self.assertEqual(
            [row["materiality"] for row in self._timeline(first)],
            ["material", "material"],
        )

    def test_the_entry_records_when_the_article_was_published(self):
        published = (NOW - timedelta(days=1)).isoformat()

        event_id = self._resolve(
            _Client(), article=self._article("a1", published_at=published)
        )

        self.assertEqual(self._timeline(event_id)[0]["occurred_at"], published)

    def test_the_entry_carries_the_delta_summary_and_an_evidence_span(self):
        event_id = self._resolve(_Client())

        entry = self._timeline(event_id)[0]
        self.assertEqual(entry["delta_summary"], "Fortinet shipped a fix.")
        self.assertEqual(entry["evidence"], "Fortinet has released FortiOS 7.4.7")

    def test_the_entry_falls_back_to_an_entity_span_without_a_fact(self):
        event_id = self._resolve(_Client(), extraction=_extraction(facts=[]))

        self.assertEqual(
            self._timeline(event_id)[0]["evidence"],
            "Fortinet has released FortiOS 7.4.7",
        )

    def test_an_extraction_asserting_nothing_still_records_the_article(self):
        event_id = self._resolve(
            _Client(), extraction=_extraction(entities=[], facts=[])
        )

        self.assertEqual(len(self._timeline(event_id)), 1)
        self.assertIsNone(self._timeline(event_id)[0]["evidence"])

    def test_re_resolving_the_same_article_adds_no_second_entry(self):
        first = self._resolve(_Client())
        second = self._resolve(_Client())

        self.assertEqual(second, first)
        self.assertEqual(len(self._timeline(first)), 1)

    def test_nothing_is_written_without_an_extraction(self):
        event_id = self._resolve(_Client(), extraction=None)

        self.assertIsNone(event_id)
        self.assertEqual(self._events(), [])
        self.assertEqual(self._decisions(), [])

    def test_a_configured_generic_vendor_is_flagged_on_sight(self):
        self._resolve(
            _Client(), cfg={"knowledge_base": {"generic_vendors": ["Fortinet"]}}
        )

        rows = self._rows(
            "SELECT is_generic FROM entities WHERE entity_type = 'vendor'"
        )
        self.assertEqual(rows[0]["is_generic"], 1)


class TestEvidenceReachesTheLedger(_ResolveTest):
    """Commitment 5: a span extraction verified is what the ledger cites."""

    def _stored_facts(self):
        return self._rows(
            "SELECT fact_key, fact_value, evidence FROM event_facts ORDER BY fact_id"
        )

    def test_a_verified_span_is_written_beside_the_fact_it_proves(self):
        self._resolve(_Client())

        self.assertEqual(
            [(row["fact_key"], row["evidence"]) for row in self._stored_facts()],
            [("patch_status", "Fortinet has released FortiOS 7.4.7")],
        )

    def test_each_fact_carries_the_span_that_proves_it_and_no_other(self):
        extraction = _extraction(
            facts=[
                _fact(evidence="Fortinet has released FortiOS 7.4.7"),
                _fact(
                    key="victim_org",
                    value="Acme BV",
                    evidence="Attackers exploited the bug before the fix landed.",
                ),
            ]
        )

        self._resolve(_Client(), extraction=extraction)

        self.assertEqual(
            [(row["fact_value"], row["evidence"]) for row in self._stored_facts()],
            [
                ("patch_available", "Fortinet has released FortiOS 7.4.7"),
                ("Acme BV", "Attackers exploited the bug before the fix landed."),
            ],
        )

    def test_a_fact_the_model_never_quoted_is_recorded_without_a_span(self):
        self._resolve(_Client(), extraction=_extraction(facts=[_fact(evidence="")]))

        self.assertIsNone(self._stored_facts()[0]["evidence"])

    def test_a_span_travels_from_extraction_to_the_rendered_dossier(self):
        article = self._article()
        extraction = extract.extract(_Client(_extraction()), article)

        event_id = self._resolve(_Client(), article=article, extraction=extraction)

        rendered = dossier.render(dossier.load(self.con, event_id), "text")
        self.assertIn(
            'patch_status = patch_available — "Fortinet has released FortiOS 7.4.7"',
            rendered,
        )

    def test_a_span_the_article_does_not_contain_never_reaches_the_dossier(self):
        article = self._article()
        invented = _extraction(facts=[_fact(evidence="Fortinet denied everything")])

        event_id = self._resolve(
            _Client(),
            article=article,
            extraction=extract.extract(_Client(invented), article),
        )

        rendered = dossier.render(dossier.load(self.con, event_id), "text")
        self.assertEqual(self._stored_facts(), [])
        self.assertNotIn("Fortinet denied everything", rendered)


class TestRunningABatch(_ResolveTest):

    def _articles(self, count=2):
        return [
            self._article(
                f"a{index}",
                title=f"Story number {index}",
                snippet=f"Fortinet has released FortiOS 7.4.7 today, item {index}.",
            )
            for index in range(count)
        ]

    def _run(self, client, articles=None, **kwargs):
        fields = {
            "articles": articles if articles is not None else self._articles(),
            "run_id": self.run_id,
            "now": NOW,
            "cfg": {},
        }
        fields.update(kwargs)

        return resolve.run(self.con, client, **fields)

    def test_a_batch_extracts_and_resolves_each_article(self):
        client = _Client(_extraction(), _extraction())

        stats = self._run(client)

        self.assertEqual(stats.articles, 2)
        self.assertEqual(stats.events_created, 2)
        self.assertEqual(stats.failed, 0)
        self.assertEqual(stats.facts_recorded, 2)
        self.assertEqual(stats.adjudicated, 0)
        stamped = self._rows("SELECT extracted_at FROM articles ORDER BY article_id")
        self.assertEqual(
            [row["extracted_at"] for row in stamped], [NOW.isoformat()] * 2
        )

    def test_one_articles_failure_does_not_abort_the_batch(self):
        client = _Client(_extraction(), _extraction(), _extraction())
        articles = self._articles()
        articles.insert(0, {"id": "missing", "title": "Never stored"})

        stats = self._run(client, articles)

        self.assertEqual(stats.failed, 1)
        self.assertEqual(stats.articles, 3)
        self.assertEqual(stats.events_created, 2)
        self.assertEqual(len(self._events()), 2)

    def test_a_failed_article_leaves_the_connection_clean(self):
        client = _Client(_extraction(), _extraction())
        articles = [{"id": "missing"}, self._article("a0")]
        self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('vendor', 'Uncommitted',"
            " 'uncommitted', ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )

        stats = self._run(client, articles)

        self.assertEqual(stats.events_created, 1)
        self.assertEqual(
            self._rows("SELECT 1 FROM entities WHERE name_norm = 'uncommitted'"), []
        )

    def test_an_article_the_database_does_not_hold_is_refused(self):
        with self.assertRaises(LookupError):
            self._resolve(_Client(), article={"id": "missing", "title": "x"})

        self.assertEqual(self._events(), [])

    def test_a_failed_extraction_counts_as_a_failure_and_is_retried_later(self):
        client = _Client(_refused())

        stats = self._run(client, [self._article("a0")])

        self.assertEqual(stats.failed, 1)
        self.assertEqual(self._events(), [])
        stamped = self._rows("SELECT extracted_at FROM articles")
        self.assertIsNone(stamped[0]["extracted_at"])

    def test_the_adjudication_budget_is_shared_across_the_batch(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(kind="breach", links=[vuln])
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )
        client = _Client(extraction, _adjudication(verdict="NEW"), extraction)

        stats = self._run(
            client,
            self._articles(),
            cfg={"knowledge_base": {"adjudication_budget": 1}},
        )

        self.assertEqual(stats.adjudicated, 1)
        self.assertEqual(len(client.calls), 3)
        methods = [row["method"] for row in self._decisions()]
        self.assertEqual(sorted(methods), ["adjudicated", "cap_exceeded"])

    def test_a_matched_article_is_counted_as_a_match(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln])
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )
        client = _Client(extraction)

        stats = self._run(client, [self._article("a0")])

        self.assertEqual(stats.matched, 1)
        self.assertEqual(stats.events_created, 0)

    def test_a_duplicate_article_is_counted_as_a_duplicate(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        self._event(article=first, links=[vuln])
        extraction = _extraction(
            event_kind="breach",
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ],
        )
        client = _Client(extraction)

        stats = self._run(
            client,
            [self._article("a0", title="Fortinet patches SSL-VPN flaw")],
        )

        self.assertEqual(stats.duplicates, 1)
        self.assertEqual(stats.matched, 0)

    def test_a_fact_already_in_force_is_not_counted_again(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(links=[vuln])
        events.record_facts(
            self.con,
            event_id=event_id,
            facts=[novelty.Fact("patch_status", "patch_available")],
            article_id=None,
            entry_id=None,
            now=NOW,
        )
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )

        stats = self._run(_Client(extraction), [self._article("a0")])

        self.assertEqual(stats.matched, 1)
        self.assertEqual(stats.facts_recorded, 0)

    def test_the_batch_reports_the_events_whose_dossier_moved(self):
        client = _Client(_extraction(), _extraction())

        stats = self._run(client)

        self.assertEqual(
            sorted(stats.changed_event_ids),
            sorted(row["event_id"] for row in self._events()),
        )

    def test_an_event_is_reported_once_however_many_articles_moved_it(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        event_id = self._event(links=[vuln])
        extraction = _extraction(
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ]
        )

        stats = self._run(_Client(extraction, extraction), self._articles())

        self.assertEqual(stats.matched, 2)
        self.assertEqual(stats.changed_event_ids, (event_id,))

    def test_a_duplicate_moves_no_dossier_and_earns_no_derivation(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        first = self._article("old", title="Fortinet patches SSL-VPN flaw")
        self._event(article=first, links=[vuln])
        extraction = _extraction(
            event_kind="breach",
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ],
        )

        stats = self._run(
            _Client(extraction),
            [self._article("a0", title="Fortinet patches SSL-VPN flaw")],
        )

        self.assertEqual(stats.duplicates, 1)
        self.assertEqual(stats.changed_event_ids, ())

    def test_an_absorbed_development_moves_no_dossier(self):
        vuln = self._entity("CVE-2026-1111", "vulnerability")
        self._event(links=[vuln])
        extraction = _extraction(
            development_type="analysis",
            facts=[],
            entities=[
                _entity(
                    name="CVE-2026-1111", entity_type="vulnerability", role="subject"
                )
            ],
        )

        stats = self._run(_Client(extraction), [self._article("a0")])

        self.assertEqual(stats.matched, 1)
        self.assertEqual(stats.changed_event_ids, ())

    def test_an_empty_batch_does_nothing(self):
        stats = self._run(_Client(), [])

        self.assertEqual(stats, resolve.ResolveStats())

    def test_token_use_is_tracked_across_the_batch(self):
        usage = llm.UsageTracker()

        self._run(_Client(_extraction()), [self._article("a0")], usage=usage)

        self.assertEqual(usage.total.calls, 1)


class TestFactsCarryEntityIdentity(_ResolveTest):
    """A fact value that names an entity is stored as that entity, not as free text.

    The live run of 2026-09-07 recorded "Google" and "Google Cloud" as two affected
    vendors and "Progress" and "Progress Software" as two advisory issuers, because
    `event_facts.entity_id` was never written and Gate 1's set difference dedupes on
    text. Identity is resolved here, where the article's entities already are.
    """

    def _ledger(self):
        rows = self._rows(
            "SELECT fact_key, fact_value, entity_id FROM event_facts ORDER BY fact_id"
        )

        return [(row["fact_key"], row["fact_value"], row["entity_id"]) for row in rows]

    def _entity_id(self, name):
        return self._rows(
            "SELECT entity_id FROM entities WHERE canonical_name = ?", name
        )[0]["entity_id"]

    def _named(self, name, entity_type, *, role="affected", article_id="a1"):
        span = f"{name} was named in the advisory."

        return {
            "article": self._article(article_id, snippet=span),
            "entity": _entity(
                name=name,
                entity_type=entity_type,
                role=role,
                mention_text=name,
                evidence=span,
            ),
            "span": span,
        }

    def test_a_value_naming_an_entity_of_this_article_carries_its_id(self):
        cases = (
            ("affected_vendor", "Fortinet", "vendor", "affected"),
            ("affected_product", "FortiOS", "product", "affected"),
            ("victim_org", "Acme BV", "vendor", "victim"),
            ("advisory_issuer", "CISA", "vendor", "advisory_issuer"),
            ("confirmed_by", "Nationaal Cyber Security Centrum", "vendor", "subject"),
            ("attribution", "Volt Typhoon", "actor", "attributed_actor"),
        )

        for index, (key, value, entity_type, role) in enumerate(cases):
            built = self._named(value, entity_type, role=role, article_id=f"a{index}")
            self._resolve(
                _Client(),
                article=built["article"],
                extraction=_extraction(
                    entities=[built["entity"]],
                    facts=[_fact(key=key, value=value, evidence=built["span"])],
                ),
            )

        self.assertEqual(
            self._ledger(),
            [(key, value, self._entity_id(value)) for key, value, _, _ in cases],
        )

    def test_a_value_that_names_no_entity_is_never_linked(self):
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(
                    key="patch_status", value="patch_available", evidence=built["span"]
                ),
                _fact(key="regulator_action", value="Fortinet", evidence=built["span"]),
                _fact(
                    key="cvss_base", value="9.8", numeric=9.8, evidence=built["span"]
                ),
                _fact(
                    key="record_count",
                    value="40000",
                    numeric=40000.0,
                    evidence=built["span"],
                ),
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            [entity_id for _, _, entity_id in self._ledger()], [None, None, None, None]
        )

    def test_a_value_naming_an_entity_of_another_article_is_not_linked(self):
        first = self._named("Fortinet", "vendor", article_id="a1")
        self._resolve(
            _Client(),
            article=first["article"],
            extraction=_extraction(entities=[first["entity"]], facts=[]),
        )
        later = self._article("a2", snippet="The advisory named nobody in particular.")

        self._resolve(
            _Client(),
            article=later,
            extraction=_extraction(
                entities=[],
                facts=[
                    _fact(
                        key="affected_vendor",
                        value="Fortinet",
                        evidence="The advisory named nobody in particular.",
                    )
                ],
            ),
        )

        self.assertEqual(self._ledger(), [("affected_vendor", "Fortinet", None)])

    def test_a_value_matching_a_confirmed_alias_carries_that_entitys_id(self):
        vendor = self._entity("Progress Software", "vendor")
        entities.add_alias(
            self.con,
            entity_id=vendor,
            alias="Progress",
            provenance="manual",
            now=NOW,
            status="confirmed",
        )
        built = self._named("Progress Software", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="advisory_issuer", value="Progress", evidence=built["span"])
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            self._ledger(), [("advisory_issuer", "Progress Software", vendor)]
        )

    def test_a_value_spelling_the_canonical_name_is_linked_to_it(self):
        """The live run's other pair: the article said "Progress", the fact said more."""
        vendor = self._entity("Progress Software", "vendor")
        entities.add_alias(
            self.con,
            entity_id=vendor,
            alias="Progress",
            provenance="manual",
            now=NOW,
            status="confirmed",
        )
        built = self._named("Progress", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(
                    key="advisory_issuer",
                    value="Progress Software",
                    evidence=built["span"],
                )
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            self._ledger(), [("advisory_issuer", "Progress Software", vendor)]
        )

    def test_a_value_matching_a_provisional_alias_is_not_linked(self):
        vendor = self._entity("Progress Software", "vendor")
        entities.add_alias(
            self.con,
            entity_id=vendor,
            alias="Progress",
            provenance="llm",
            now=NOW,
        )
        built = self._named("Progress Software", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="advisory_issuer", value="Progress", evidence=built["span"])
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(self._ledger(), [("advisory_issuer", "Progress", None)])

    def test_a_linked_value_is_rewritten_to_the_entitys_canonical_name(self):
        vendor = self._entity("Fortinet, Inc.", "vendor")
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="affected_vendor", value="Fortinet", evidence=built["span"])
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            self._ledger(), [("affected_vendor", "Fortinet, Inc.", vendor)]
        )

    def test_the_article_wording_of_a_rewritten_value_survives_as_its_span(self):
        self._entity("Fortinet, Inc.", "vendor")
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="affected_vendor", value="Fortinet", evidence=built["span"])
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        stored = self._rows("SELECT evidence FROM event_facts")[0]

        self.assertEqual(stored["evidence"], built["span"])

    def test_a_value_matching_the_name_this_article_used_is_linked(self):
        vendor = self._entity("Fortinet", "vendor")
        product = self._entity("Fortinet FortiOS", "product")
        self.con.execute(
            "UPDATE products SET vendor_id = ? WHERE entity_id = ?", (vendor, product)
        )
        self.con.commit()
        span = "FortiOS was named in the advisory."
        article = self._article("a1", snippet=span)
        extraction = _extraction(
            entities=[
                _entity(
                    name="FortiOS",
                    entity_type="product",
                    role="affected",
                    mention_text="FortiOS",
                    evidence=span,
                )
            ],
            facts=[_fact(key="affected_product", value="FortiOS", evidence=span)],
        )

        self._resolve(_Client(), article=article, extraction=extraction)

        self.assertEqual(
            self._ledger(), [("affected_product", "Fortinet FortiOS", product)]
        )

    def test_a_value_of_the_wrong_type_for_its_key_is_not_linked(self):
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="affected_product", value="Fortinet", evidence=built["span"])
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(self._ledger(), [("affected_product", "Fortinet", None)])

    def test_a_value_no_entity_answers_to_keeps_its_own_words_and_no_id(self):
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(
                    key="victim_org",
                    value="more than six million customers of the telecom provider",
                    evidence=built["span"],
                )
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            self._ledger(),
            [
                (
                    "victim_org",
                    "more than six million customers of the telecom provider",
                    None,
                )
            ],
        )

    def test_a_value_no_entity_answers_to_mints_no_entity(self):
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(
                    key="victim_org",
                    value="more than six million customers",
                    evidence=built["span"],
                )
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        vendors = self._rows(
            "SELECT canonical_name FROM entities WHERE entity_type = 'vendor'"
        )

        self.assertEqual([row["canonical_name"] for row in vendors], ["Fortinet"])

    def test_the_google_and_google_cloud_spellings_collapse_to_one_ledger_row(self):
        """Regression, live run 2026-09-07: two spellings, two affected vendors."""
        google = self._entity("Google", "vendor")
        entities.add_alias(
            self.con,
            entity_id=google,
            alias="Google Cloud",
            provenance="manual",
            now=NOW,
            status="confirmed",
        )
        built = self._named("Google", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="affected_vendor", value="Google", evidence=built["span"]),
                _fact(
                    key="affected_vendor", value="Google Cloud", evidence=built["span"]
                ),
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(self._ledger(), [("affected_vendor", "Google", google)])

    def test_a_key_two_entities_answer_to_is_linked_to_neither(self):
        first = self._entity("Progress Software", "vendor")
        second = self._entity("Progress Residential", "vendor")
        stamp = NOW.isoformat()

        for entity_id in (first, second):
            self.con.execute(
                "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance,"
                " status, created_at, confirmed_at) VALUES (?, 'Progress', 'progress',"
                " 'manual', 'confirmed', ?, ?)",
                (entity_id, stamp, stamp),
            )

        self.con.commit()
        span = "Progress Software and Progress Residential were both named."
        article = self._article("a1", snippet=span)
        extraction = _extraction(
            entities=[
                _entity(
                    name="Progress Software",
                    entity_type="vendor",
                    mention_text="Progress Software",
                    evidence=span,
                ),
                _entity(
                    name="Progress Residential",
                    entity_type="vendor",
                    mention_text="Progress Residential",
                    evidence=span,
                ),
            ],
            facts=[_fact(key="advisory_issuer", value="Progress", evidence=span)],
        )

        self._resolve(_Client(), article=article, extraction=extraction)

        self.assertEqual(self._ledger(), [("advisory_issuer", "Progress", None)])

    def test_an_alias_of_an_absorbed_entity_still_names_the_survivor(self):
        absorbed = self._entity("Progress", "vendor")
        survivor = self._entity("Progress Software", "vendor")
        entities.add_alias(
            self.con,
            entity_id=absorbed,
            alias="Progress Sitefinity",
            provenance="manual",
            now=NOW,
            status="confirmed",
        )
        self._merge(absorbed, survivor)
        built = self._named("Progress Software", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(
                    key="advisory_issuer",
                    value="Progress Sitefinity",
                    evidence=built["span"],
                )
            ],
        )

        self._resolve(_Client(), article=built["article"], extraction=extraction)

        self.assertEqual(
            self._ledger(), [("advisory_issuer", "Progress Software", survivor)]
        )

    def test_a_fact_linked_before_a_merge_grounds_the_surviving_entity(self):
        built = self._named("Fortinet", "vendor")
        extraction = _extraction(
            entities=[built["entity"]],
            facts=[
                _fact(key="affected_vendor", value="Fortinet", evidence=built["span"])
            ],
        )

        event_id = self._resolve(
            _Client(), article=built["article"], extraction=extraction
        )
        absorbed = self._entity_id("Fortinet")
        survivor = self._entity("Fortinet Security", "vendor")
        self._merge(absorbed, survivor)

        self.assertEqual(events.fact_entity_ids(self.con, event_id), {survivor})

    def test_an_entity_id_does_not_change_what_gate_one_judges_new(self):
        vuln = _entity(
            name="CVE-2026-1111",
            entity_type="vulnerability",
            role="subject",
            mention_text="CVE-2026-1111",
            evidence="CVE-2026-1111 affects Fortinet devices.",
        )
        span = "CVE-2026-1111 affects Fortinet devices."
        linked = _extraction(
            entities=[
                vuln,
                _entity(
                    name="Fortinet",
                    entity_type="vendor",
                    mention_text="Fortinet",
                    evidence=span,
                ),
            ],
            facts=[_fact(key="affected_vendor", value="Fortinet", evidence=span)],
        )
        bare = _extraction(
            entities=[vuln],
            facts=[_fact(key="affected_vendor", value="Fortinet", evidence=span)],
        )

        first = self._resolve(
            _Client(), article=self._article("a1", snippet=span), extraction=linked
        )
        second = self._resolve(
            _Client(), article=self._article("a2", snippet=span), extraction=bare
        )

        self.assertEqual(second, first)
        self.assertEqual(
            self._ledger(),
            [("affected_vendor", "Fortinet", self._entity_id("Fortinet"))],
        )


if __name__ == "__main__":
    unittest.main()
