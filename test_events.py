"""Tests for events.py — event creation, the timeline and the Gate 1 fact ledger."""

import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import entities
import events
import extract
import llm
import novelty
import store
import urgency

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
EARLIER = NOW - timedelta(days=2)
LATER = NOW + timedelta(hours=6)

_UNSET = object()

SPAN = "Acme BV confirmed the breach"
OTHER_SPAN = "Globex NV was hit in the same campaign"


class _EventsTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        self.run_id = store.start_run(self.con, NOW)

    def _article(
        self,
        article_id="a1",
        *,
        source="Dark Reading",
        title="A flaw",
        published_at=None,
        now=NOW,
    ):
        article = {
            "id": article_id,
            "url": f"https://example.com/{article_id}",
            "title": title,
            "source": source,
            "snippet": "snippet",
        }

        if published_at is not None:
            article["published_at"] = published_at

        store.upsert_article(self.con, article, self.run_id, now)

        return article

    def _create(self, article=None, **overrides):
        if article is None:
            article = self._article()

        fields = {
            "title": "FortiOS SSL-VPN pre-auth flaw",
            "kind": "vulnerability",
            "severity": "high",
        }
        fields.update(overrides)

        return events.create(
            self.con, article=article, run_id=self.run_id, now=NOW, **fields
        )

    def _append(self, event_id, article_id="a1", **overrides):
        fields = {
            "occurred_at": NOW,
            "development_type": "initial_report",
            "materiality": "material",
            "delta_summary": "First report of the flaw",
            "evidence": "pre-auth remote code execution",
            "confidence": 0.9,
        }
        fields.update(overrides)

        return events.append(
            self.con,
            event_id=event_id,
            article_id=article_id,
            run_id=self.run_id,
            now=NOW,
            **fields,
        )

    def _event(self, event_id):
        return self.con.execute(
            "SELECT * FROM events WHERE event_id = ?", (event_id,)
        ).fetchone()

    def _entity(self, entity_id):
        return self.con.execute(
            "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()

    def _entries(self, event_id):
        return self.con.execute(
            "SELECT * FROM event_timeline WHERE event_id = ? ORDER BY entry_id",
            (event_id,),
        ).fetchall()

    def _facts(self, event_id):
        return self.con.execute(
            "SELECT * FROM event_facts WHERE event_id = ? ORDER BY fact_id",
            (event_id,),
        ).fetchall()

    def _count(self, table):
        statement = f"SELECT COUNT(*) FROM {table}"  # nosec B608

        return self.con.execute(statement).fetchone()[0]

    def _vendor(self, name="Fortinet"):
        cur = self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('vendor', ?, ?, ?, ?)",
            (name, name.lower(), NOW.isoformat(), NOW.isoformat()),
        )
        self.con.execute("INSERT INTO vendors (entity_id) VALUES (?)", (cur.lastrowid,))
        self.con.commit()

        return cur.lastrowid

    def _merge(self, losing_id, surviving_id):
        self.con.execute(
            "UPDATE entities SET merged_into = ?, merged_at = ? WHERE entity_id = ?",
            (surviving_id, NOW.isoformat(), losing_id),
        )
        self.con.commit()


class TestCreate(_EventsTest):

    def test_an_event_is_both_an_entity_and_an_event_row(self):
        event_id = self._create()

        entity = self._entity(event_id)
        self.assertEqual(entity["entity_type"], "event")
        self.assertEqual(entity["canonical_name"], "FortiOS SSL-VPN pre-auth flaw")

        row = self._event(event_id)
        self.assertEqual(row["title"], "FortiOS SSL-VPN pre-auth flaw")
        self.assertEqual(row["kind"], "vulnerability")
        self.assertEqual(row["severity"], "high")
        self.assertEqual(row["created_at"], NOW.isoformat())
        self.assertEqual(row["created_run_id"], self.run_id)

    def test_an_event_entity_carries_no_name_so_two_events_can_share_a_title(self):
        first = self._create(self._article("a1"))
        second = self._create(self._article("a2"))

        self.assertIsNone(self._entity(first)["name_norm"])
        self.assertNotEqual(first, second)

    def test_activity_starts_at_the_articles_publication_date(self):
        published = "2026-09-05T08:30:00+00:00"

        event_id = self._create(self._article(published_at=published))

        row = self._event(event_id)
        self.assertEqual(row["first_activity_at"], published)
        self.assertEqual(row["last_activity_at"], published)

    def test_activity_falls_back_to_now_when_the_article_has_no_publication_date(self):
        event_id = self._create(self._article())

        row = self._event(event_id)
        self.assertEqual(row["first_activity_at"], NOW.isoformat())
        self.assertEqual(row["last_activity_at"], NOW.isoformat())

    def test_an_empty_publication_date_is_not_a_publication_date(self):
        event_id = self._create(self._article(published_at=""))

        self.assertEqual(self._event(event_id)["first_activity_at"], NOW.isoformat())

    def test_creation_confidence_is_recorded_when_given(self):
        event_id = self._create(confidence=0.62)

        self.assertAlmostEqual(self._event(event_id)["creation_confidence"], 0.62)

    def test_creation_confidence_is_absent_by_default(self):
        event_id = self._create()

        self.assertIsNone(self._event(event_id)["creation_confidence"])

    def test_a_naive_moment_is_stamped_as_utc(self):
        event_id = self._create()

        events.create(
            self.con,
            title="Second event",
            kind="other",
            severity="unknown",
            article={"id": "a1"},
            run_id=self.run_id,
            now=datetime(2026, 9, 7, 12, 0),
        )

        self.assertEqual(
            self._event(event_id + 1)["created_at"], "2026-09-07T12:00:00+00:00"
        )

    def test_a_new_event_has_counted_nothing_yet(self):
        row = self._event(self._create())

        self.assertEqual(row["article_count"], 0)
        self.assertEqual(row["material_count"], 0)
        self.assertEqual(row["source_count"], 0)
        self.assertIsNone(row["last_material_at"])

    def test_a_rejected_kind_leaves_no_half_created_event_behind(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self._create(kind="gossip")

        self.con.commit()

        self.assertEqual(self._count("entities"), 0)
        self.assertEqual(self._count("events"), 0)

    def test_a_rejected_severity_leaves_no_half_created_event_behind(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self._create(severity="apocalyptic")

        self.con.commit()

        self.assertEqual(self._count("entities"), 0)


class TestAppend(_EventsTest):

    def test_an_entry_records_what_the_article_added(self):
        event_id = self._create()

        entry_id = self._append(event_id, suppress_reason=None)

        entry = self._entries(event_id)[0]
        self.assertEqual(entry["entry_id"], entry_id)
        self.assertEqual(entry["article_id"], "a1")
        self.assertEqual(entry["occurred_at"], NOW.isoformat())
        self.assertEqual(entry["development_type"], "initial_report")
        self.assertEqual(entry["materiality"], "material")
        self.assertEqual(entry["delta_summary"], "First report of the flaw")
        self.assertEqual(entry["evidence"], "pre-auth remote code execution")
        self.assertAlmostEqual(entry["confidence"], 0.9)
        self.assertEqual(entry["created_at"], NOW.isoformat())
        self.assertEqual(entry["run_id"], self.run_id)

    def test_an_occurrence_date_may_be_given_as_a_stored_string(self):
        event_id = self._create()

        self._append(event_id, occurred_at="2026-09-05T08:30:00+00:00")

        self.assertEqual(
            self._entries(event_id)[0]["occurred_at"], "2026-09-05T08:30:00+00:00"
        )

    def test_an_undated_development_occurred_when_it_was_ingested(self):
        event_id = self._create()

        self._append(event_id, occurred_at=None)

        self.assertEqual(self._entries(event_id)[0]["occurred_at"], NOW.isoformat())

    def test_replaying_an_article_onto_an_event_is_a_no_op(self):
        event_id = self._create()
        self._append(event_id)

        again = self._append(event_id, delta_summary="different words")

        self.assertIsNone(again)
        self.assertEqual(len(self._entries(event_id)), 1)
        self.assertEqual(
            self._entries(event_id)[0]["delta_summary"], "First report of the flaw"
        )

    def test_one_article_may_sit_on_two_events(self):
        first = self._create()
        second = self._create(self._article("a2"))

        entry_id = self._append(second, "a1")

        self.assertIsNotNone(entry_id)
        self.assertEqual(len(self._entries(first)), 0)
        self.assertEqual(len(self._entries(second)), 1)

    def test_an_absorbed_entry_is_still_written_and_retrievable(self):
        event_id = self._create()
        self._append(event_id)
        self._article("a2", source="The Register")

        self._append(
            event_id,
            "a2",
            materiality="absorbed",
            development_type="syndicated_duplicate",
            suppress_reason="same report, later outlet",
        )

        absorbed = events.timeline(self.con, event_id, materiality="absorbed")
        self.assertEqual(len(absorbed), 1)
        self.assertEqual(absorbed[0]["suppress_reason"], "same report, later outlet")
        self.assertEqual(absorbed[0]["source"], "The Register")

    def test_every_entry_counts_as_an_article(self):
        event_id = self._create()
        self._append(event_id)
        self._article("a2", source="The Register")

        self._append(event_id, "a2", materiality="absorbed")

        self.assertEqual(self._event(event_id)["article_count"], 2)

    def test_only_material_entries_count_as_material(self):
        event_id = self._create()
        self._article("a2", source="The Register")

        self._append(event_id, "a2", materiality="absorbed", occurred_at=LATER)

        row = self._event(event_id)
        self.assertEqual(row["material_count"], 0)
        self.assertIsNone(row["last_material_at"])

    def test_a_material_entry_stamps_the_last_material_moment(self):
        event_id = self._create()
        self._append(event_id)
        self._article("a2", source="The Register")

        self._append(event_id, "a2", materiality="material", occurred_at=LATER)

        row = self._event(event_id)
        self.assertEqual(row["material_count"], 2)
        self.assertEqual(row["last_material_at"], LATER.isoformat())

    def test_an_absorbed_entry_still_counts_as_activity(self):
        event_id = self._create()
        self._article("a2", source="The Register")

        self._append(event_id, "a2", materiality="absorbed", occurred_at=LATER)

        self.assertEqual(self._event(event_id)["last_activity_at"], LATER.isoformat())

    def test_an_article_older_than_the_event_does_not_rewind_activity(self):
        event_id = self._create(self._article(published_at=LATER.isoformat()))
        self._article("a2", source="The Register")

        self._append(event_id, "a2", occurred_at=EARLIER)

        self.assertEqual(self._event(event_id)["last_activity_at"], LATER.isoformat())

    def test_a_late_arriving_older_article_does_not_rewind_activity(self):
        event_id = self._create()
        self._append(event_id, occurred_at=LATER)
        self._article("a2", source="The Register")

        self._append(event_id, "a2", occurred_at=EARLIER)

        self.assertEqual(self._event(event_id)["last_activity_at"], LATER.isoformat())

    def test_sources_are_counted_once_each(self):
        event_id = self._create()
        self._append(event_id)
        self._article("a2", source="Dark Reading")
        self._article("a3", source="The Register")

        self._append(event_id, "a2")
        self._append(event_id, "a3")

        self.assertEqual(self._event(event_id)["article_count"], 3)
        self.assertEqual(self._event(event_id)["source_count"], 2)

    def test_an_article_without_a_source_is_not_a_source(self):
        event_id = self._create()
        self._append(event_id)
        self._article("a2", source="")

        self._append(event_id, "a2")

        self.assertEqual(self._event(event_id)["source_count"], 1)

    def test_an_entry_for_an_unknown_event_is_refused(self):
        self._create()

        with self.assertRaises(sqlite3.IntegrityError):
            self._append(9999)

    def test_an_entry_for_an_unknown_article_is_refused(self):
        event_id = self._create()

        with self.assertRaises(sqlite3.IntegrityError):
            self._append(event_id, "never-fetched")

    def test_an_entry_for_an_entity_that_is_not_an_event_is_refused(self):
        self._create()
        cur = self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('vendor', 'Fortinet', 'fortinet',"
            " ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )
        self.con.commit()

        with self.assertRaises(sqlite3.IntegrityError):
            self._append(cur.lastrowid)

    def test_an_unknown_development_type_is_refused(self):
        event_id = self._create()

        with self.assertRaises(sqlite3.IntegrityError):
            self._append(event_id, development_type="vibes")

    def test_an_entry_on_a_merged_event_lands_on_the_survivor(self):
        losing = self._create()
        surviving = self._create(self._article("a2"))
        self._merge(losing, surviving)

        entry_id = self._append(losing)

        self.assertIsNotNone(entry_id)
        self.assertEqual(len(self._entries(losing)), 0)
        self.assertEqual(self._entries(surviving)[0]["entry_id"], entry_id)

    def test_an_article_already_on_the_survivor_is_not_appended_again(self):
        losing = self._create()
        surviving = self._create(self._article("a2"))
        self._merge(losing, surviving)
        self._append(surviving)

        self.assertIsNone(self._append(losing))
        self.assertEqual(len(self._entries(surviving)), 1)


class _LedgerTest(_EventsTest):

    def setUp(self):
        super().setUp()
        self.event_id = self._create()
        self.entry_id = self._append(self.event_id)

    def _record(self, *facts, article_id="a1", entry_id=_UNSET, now=NOW):
        return events.record_facts(
            self.con,
            event_id=self.event_id,
            facts=list(facts),
            article_id=article_id,
            entry_id=self.entry_id if entry_id is _UNSET else entry_id,
            now=now,
        )

    def _fact_row(self, fact_id):
        return self.con.execute(
            "SELECT * FROM event_facts WHERE fact_id = ?", (fact_id,)
        ).fetchone()


class TestFactLedger(_LedgerTest):

    def test_a_first_assertion_is_novel_and_is_written_with_its_citation(self):
        fact = novelty.Fact("victim_org", "Acme BV")

        verdicts = self._record(fact)

        self.assertEqual(len(verdicts), 1)
        self.assertEqual(verdicts[0].fact, fact)
        self.assertTrue(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "first_assertion")

        row = self._fact_row(verdicts[0].fact_id)
        self.assertEqual(row["event_id"], self.event_id)
        self.assertEqual(row["fact_key"], "victim_org")
        self.assertEqual(row["fact_value"], "Acme BV")
        self.assertIsNone(row["numeric_value"])
        self.assertEqual(row["first_article_id"], "a1")
        self.assertEqual(row["first_entry_id"], self.entry_id)
        self.assertEqual(row["first_seen_at"], NOW.isoformat())
        self.assertIsNone(row["superseded_at"])

    def test_a_numeric_fact_keeps_its_magnitude(self):
        verdicts = self._record(novelty.Fact("record_count", "40000", 40000.0))

        self.assertAlmostEqual(
            self._fact_row(verdicts[0].fact_id)["numeric_value"], 40000.0
        )

    def test_a_fact_already_in_the_ledger_is_not_written_again(self):
        self._record(novelty.Fact("victim_org", "Acme BV"))

        verdicts = self._record(novelty.Fact("victim_org", "Acme BV"))

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "duplicate")
        self.assertIsNone(verdicts[0].fact_id)
        self.assertEqual(len(self._facts(self.event_id)), 1)

    def test_one_batch_asserting_a_victim_twice_records_it_once(self):
        verdicts = self._record(
            novelty.Fact("victim_org", "Acme BV"),
            novelty.Fact("victim_org", "Acme BV"),
        )

        self.assertEqual([v.novel for v in verdicts], [True, False])
        self.assertEqual(len(self._facts(self.event_id)), 1)

    def test_a_fact_gate_one_cannot_judge_is_not_written(self):
        verdicts = self._record(novelty.Fact("mood", "grim"))

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "unknown_key")
        self.assertEqual(self._facts(self.event_id), [])

    def test_set_valued_facts_accumulate(self):
        self._record(novelty.Fact("victim_org", "Acme BV"))
        self._record(novelty.Fact("victim_org", "Globex NV"))

        in_force = events.existing_facts(self.con, self.event_id)
        self.assertEqual([f.value for f in in_force], ["Acme BV", "Globex NV"])

    def test_a_new_patch_status_supersedes_the_one_it_replaces(self):
        first = self._record(novelty.Fact("patch_status", "no_patch"))[0]

        second = self._record(novelty.Fact("patch_status", "patch_available"))[0]

        superseded = self._fact_row(first.fact_id)
        self.assertEqual(superseded["superseded_at"], NOW.isoformat())
        self.assertEqual(superseded["superseded_by"], second.fact_id)

        in_force = events.existing_facts(self.con, self.event_id)
        self.assertEqual(in_force, [novelty.Fact("patch_status", "patch_available")])

    def test_a_new_exploitation_status_supersedes_the_one_it_replaces(self):
        first = self._record(novelty.Fact("exploitation_status", "poc_public"))[0]

        self._record(novelty.Fact("exploitation_status", "exploited_in_wild"))

        self.assertIsNotNone(self._fact_row(first.fact_id)["superseded_at"])
        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("exploitation_status", "exploited_in_wild")],
        )

    def test_a_current_fact_does_not_supersede_itself(self):
        verdict = self._record(novelty.Fact("patch_status", "no_patch"))[0]

        self.assertIsNone(self._fact_row(verdict.fact_id)["superseded_at"])

    def test_superseding_does_not_rewrite_an_older_supersession(self):
        first = self._record(novelty.Fact("patch_status", "no_patch"))[0]
        second = self._record(novelty.Fact("patch_status", "workaround_only"))[0]

        third = self._record(
            novelty.Fact("patch_status", "patch_available"), now=LATER
        )[0]

        oldest = self._fact_row(first.fact_id)
        self.assertEqual(oldest["superseded_by"], second.fact_id)
        self.assertEqual(oldest["superseded_at"], NOW.isoformat())
        self.assertEqual(self._fact_row(second.fact_id)["superseded_by"], third.fact_id)

    def test_superseding_one_key_leaves_the_other_keys_alone(self):
        victim = self._record(novelty.Fact("victim_org", "Acme BV"))[0]
        self._record(novelty.Fact("patch_status", "no_patch"))

        self._record(novelty.Fact("patch_status", "patch_available"))

        self.assertIsNone(self._fact_row(victim.fact_id)["superseded_at"])

    def test_superseding_on_one_event_leaves_another_events_ledger_alone(self):
        elsewhere = self._create(self._article("a2"))
        events.record_facts(
            self.con,
            event_id=elsewhere,
            facts=[novelty.Fact("patch_status", "no_patch")],
            article_id="a2",
            entry_id=None,
            now=NOW,
        )
        self._record(novelty.Fact("patch_status", "no_patch"))

        self._record(novelty.Fact("patch_status", "patch_available"))

        self.assertEqual(
            events.existing_facts(self.con, elsewhere),
            [novelty.Fact("patch_status", "no_patch")],
        )

    def test_a_reverted_patch_brings_its_earlier_row_back_into_force(self):
        first = self._record(novelty.Fact("patch_status", "no_patch"))[0]
        second = self._record(novelty.Fact("patch_status", "patch_available"))[0]

        again = self._record(novelty.Fact("patch_status", "no_patch"), now=LATER)[0]

        self.assertTrue(again.novel)
        self.assertEqual(again.fact_id, first.fact_id)
        self.assertEqual(len(self._facts(self.event_id)), 2)
        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("patch_status", "no_patch")],
        )
        self.assertEqual(self._fact_row(second.fact_id)["superseded_by"], first.fact_id)

    def test_a_score_that_swings_back_reuses_its_row_rather_than_failing(self):
        medium = self._record(novelty.Fact("cvss_base", "5.0", 5.0))[0]
        self._record(novelty.Fact("cvss_base", "9.8", 9.8))

        again = self._record(novelty.Fact("cvss_base", "5.0", 5.0), now=LATER)[0]

        self.assertTrue(again.novel)
        self.assertEqual(again.reason, "band_crossing")
        self.assertEqual(again.fact_id, medium.fact_id)
        self.assertEqual(len(self._facts(self.event_id)), 2)
        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("cvss_base", "5.0", 5.0)],
        )

    def test_a_count_that_swings_back_reuses_its_row_rather_than_failing(self):
        small = self._record(novelty.Fact("record_count", "100", 100.0))[0]
        self._record(novelty.Fact("record_count", "10000", 10000.0))

        again = self._record(novelty.Fact("record_count", "100", 100.0), now=LATER)[0]

        self.assertTrue(again.novel)
        self.assertEqual(again.fact_id, small.fact_id)
        self.assertEqual(len(self._facts(self.event_id)), 2)

    def test_a_ledger_row_reused_by_a_bigger_number_carries_that_number(self):
        first = self._record(
            novelty.Fact("record_count", "tens of thousands", 40000.0)
        )[0]

        again = self._record(
            novelty.Fact("record_count", "tens of thousands", 400000.0), now=LATER
        )[0]

        self.assertTrue(again.novel)
        self.assertEqual(again.fact_id, first.fact_id)
        self.assertEqual(
            self._fact_row(first.fact_id)["numeric_value"],
            400000.0,
        )
        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("record_count", "tens of thousands", 400000.0)],
        )

    def test_a_number_asserted_a_third_time_is_no_longer_new(self):
        self._record(novelty.Fact("record_count", "tens of thousands", 40000.0))
        self._record(novelty.Fact("record_count", "tens of thousands", 400000.0))

        again = self._record(
            novelty.Fact("record_count", "tens of thousands", 400000.0), now=LATER
        )[0]

        self.assertFalse(again.novel)

    def test_a_count_that_swings_back_settles_rather_than_recurring(self):
        self._record(novelty.Fact("record_count", "100", 100.0))
        self._record(novelty.Fact("record_count", "10000", 10000.0))
        self._record(novelty.Fact("record_count", "100", 100.0), now=LATER)

        again = self._record(novelty.Fact("record_count", "100", 100.0), now=LATER)[0]

        self.assertFalse(again.novel)
        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("record_count", "100", 100.0)],
        )

    def test_one_event_holds_one_base_score(self):
        self._record(novelty.Fact("cvss_base", "5.0", 5.0))
        self._record(novelty.Fact("cvss_base", "9.8", 9.8))

        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("cvss_base", "9.8", 9.8)],
        )

    def test_a_score_that_swings_back_settles_rather_than_recurring(self):
        self._record(novelty.Fact("cvss_base", "5.0", 5.0))
        self._record(novelty.Fact("cvss_base", "9.8", 9.8))
        self._record(novelty.Fact("cvss_base", "5.0", 5.0), now=LATER)

        again = self._record(novelty.Fact("cvss_base", "5.0", 5.0), now=LATER)[0]

        self.assertFalse(again.novel)
        self.assertEqual(again.reason, "insignificant_change")

    def test_facts_are_judged_against_the_facts_already_in_force(self):
        self._record(novelty.Fact("exploitation_status", "exploited_in_wild"))

        verdicts = self._record(novelty.Fact("exploitation_status", "poc_public"))

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "backward_transition")

    def test_facts_for_an_unknown_event_are_refused(self):
        with self.assertRaises(sqlite3.IntegrityError):
            events.record_facts(
                self.con,
                event_id=9999,
                facts=[novelty.Fact("victim_org", "Acme BV")],
                article_id="a1",
                entry_id=self.entry_id,
                now=NOW,
            )

    def test_facts_citing_an_unknown_entry_are_refused(self):
        with self.assertRaises(sqlite3.IntegrityError):
            self._record(novelty.Fact("victim_org", "Acme BV"), entry_id=9999)

    def test_facts_may_be_recorded_without_an_entry_to_cite(self):
        verdicts = self._record(novelty.Fact("victim_org", "Acme BV"), entry_id=None)

        self.assertIsNone(self._fact_row(verdicts[0].fact_id)["first_entry_id"])

    def test_recording_nothing_asserts_nothing(self):
        self.assertEqual(self._record(), [])

    def test_facts_land_on_the_surviving_event_after_a_merge(self):
        surviving = self._create(self._article("a2"))
        self._merge(self.event_id, surviving)

        verdict = self._record(novelty.Fact("victim_org", "Acme BV"))[0]

        self.assertEqual(self._fact_row(verdict.fact_id)["event_id"], surviving)

    def test_a_superseded_fact_is_no_longer_in_force(self):
        self._record(novelty.Fact("patch_status", "no_patch"))
        self._record(novelty.Fact("patch_status", "patch_available"))

        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("patch_status", "patch_available")],
        )

    def test_facts_in_force_are_returned_oldest_first(self):
        self._record(novelty.Fact("victim_org", "Acme BV"), now=EARLIER)
        self._record(novelty.Fact("victim_org", "Globex NV"), now=NOW)

        self.assertEqual(
            [f.value for f in events.existing_facts(self.con, self.event_id)],
            ["Acme BV", "Globex NV"],
        )

    def test_an_event_with_no_facts_has_nothing_in_force(self):
        self.assertEqual(events.existing_facts(self.con, self.event_id), [])

    def test_facts_in_force_carry_their_numeric_value(self):
        self._record(novelty.Fact("record_count", "40000", 40000.0))

        self.assertEqual(
            events.existing_facts(self.con, self.event_id),
            [novelty.Fact("record_count", "40000", 40000.0)],
        )


class TestFactEvidence(_LedgerTest):
    """Commitment 5: the span extraction verified travels into the ledger."""

    def test_a_novel_fact_records_the_span_that_proved_it(self):
        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), SPAN)
        )

        self.assertEqual(self._fact_row(verdicts[0].fact_id)["evidence"], SPAN)

    def test_a_verdict_carries_the_bare_fact_gate_one_judged(self):
        fact = novelty.Fact("victim_org", "Acme BV")

        verdicts = self._record(events.AssertedFact(fact, SPAN))

        self.assertEqual(verdicts[0].fact, fact)

    def test_a_fact_asserted_as_a_bare_claim_records_no_span(self):
        verdicts = self._record(novelty.Fact("victim_org", "Acme BV"))

        self.assertIsNone(self._fact_row(verdicts[0].fact_id)["evidence"])

    def test_a_fact_asserted_with_no_span_records_no_span(self):
        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"))
        )

        self.assertIsNone(self._fact_row(verdicts[0].fact_id)["evidence"])

    def test_a_blank_span_is_no_span_rather_than_an_empty_quotation(self):
        for index, blank in enumerate(("", "   ", "\n\t")):
            with self.subTest(blank=blank):
                verdicts = self._record(
                    events.AssertedFact(
                        novelty.Fact("victim_org", f"Acme {index}"), blank
                    )
                )

                self.assertIsNone(self._fact_row(verdicts[0].fact_id)["evidence"])

    def test_a_span_is_stored_exactly_as_it_was_verified(self):
        padded = "  Acme BV confirmed the breach  "

        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), padded)
        )

        self.assertEqual(self._fact_row(verdicts[0].fact_id)["evidence"], padded)

    def test_two_facts_on_one_event_keep_their_own_spans(self):
        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), SPAN),
            events.AssertedFact(novelty.Fact("victim_org", "Globex NV"), OTHER_SPAN),
        )

        self.assertEqual(
            [self._fact_row(verdict.fact_id)["evidence"] for verdict in verdicts],
            [SPAN, OTHER_SPAN],
        )

    def test_a_batch_may_mix_spanned_and_bare_facts(self):
        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), SPAN),
            novelty.Fact("victim_org", "Globex NV"),
        )

        self.assertEqual(
            [self._fact_row(verdict.fact_id)["evidence"] for verdict in verdicts],
            [SPAN, None],
        )

    def test_a_later_duplicate_does_not_rewrite_the_first_assertions_span(self):
        first = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), SPAN)
        )[0]

        verdicts = self._record(
            events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), OTHER_SPAN)
        )

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(self._fact_row(first.fact_id)["evidence"], SPAN)

    def test_a_revived_row_keeps_the_span_of_the_assertion_that_created_it(self):
        first = self._record(
            events.AssertedFact(novelty.Fact("patch_status", "no_patch"), SPAN)
        )[0]
        self._record(novelty.Fact("patch_status", "patch_available"))

        revived = self._record(
            events.AssertedFact(novelty.Fact("patch_status", "no_patch"), OTHER_SPAN)
        )[0]

        self.assertTrue(revived.novel)
        self.assertEqual(revived.fact_id, first.fact_id)
        self.assertEqual(self._fact_row(first.fact_id)["evidence"], SPAN)

    def test_a_refreshed_number_is_quoted_by_the_span_that_proves_it(self):
        first = self._record(
            events.AssertedFact(
                novelty.Fact("affected_count", "customers", 50000.0),
                "about 50,000 customers were affected",
            )
        )[0]
        self._article("a2")
        later = self._append(self.event_id, article_id="a2")

        refreshed = self._record(
            events.AssertedFact(
                novelty.Fact("affected_count", "customers", 2600000.0),
                "the total now stands at 2.6 million customers",
            ),
            article_id="a2",
            entry_id=later,
        )[0]

        self.assertTrue(refreshed.novel)
        self.assertEqual(first.fact_id, refreshed.fact_id)
        row = self._fact_row(first.fact_id)
        self.assertEqual(row["numeric_value"], 2600000.0)
        self.assertEqual(
            row["evidence"], "the total now stands at 2.6 million customers"
        )
        self.assertEqual(row["first_article_id"], "a2")
        self.assertEqual(row["first_entry_id"], later)

    def test_a_refreshed_number_asserted_bare_carries_no_quotation_at_all(self):
        first = self._record(
            events.AssertedFact(
                novelty.Fact("affected_count", "customers", 50000.0),
                "about 50,000 customers were affected",
            )
        )[0]
        self._article("a2")

        self._record(
            novelty.Fact("affected_count", "customers", 2600000.0),
            article_id="a2",
            entry_id=None,
        )

        row = self._fact_row(first.fact_id)
        self.assertEqual(row["numeric_value"], 2600000.0)
        self.assertIsNone(row["evidence"])
        self.assertEqual(row["first_article_id"], "a2")
        self.assertIsNone(row["first_entry_id"])

    def test_a_revival_that_changes_no_number_keeps_its_first_citation(self):
        first = self._record(
            events.AssertedFact(
                novelty.Fact("affected_count", "customers", 50000.0), SPAN
            )
        )[0]
        self.con.execute(
            "UPDATE event_facts SET superseded_at = ? WHERE fact_id = ?",
            (NOW.isoformat(), first.fact_id),
        )
        self.con.commit()
        self._article("a2")

        self._record(
            events.AssertedFact(
                novelty.Fact("affected_count", "customers", 50000.0), OTHER_SPAN
            ),
            article_id="a2",
            entry_id=None,
        )

        row = self._fact_row(first.fact_id)
        self.assertIsNone(row["superseded_at"])
        self.assertEqual(row["evidence"], SPAN)
        self.assertEqual(row["first_article_id"], "a1")
        self.assertEqual(row["first_entry_id"], self.entry_id)

    def test_gate_one_reaches_the_same_verdicts_with_and_without_spans(self):
        script = [
            novelty.Fact("patch_status", "no_patch"),
            novelty.Fact("patch_status", "no_patch"),
            novelty.Fact("victim_org", "Acme BV"),
            novelty.Fact("exploitation_status", "poc_public"),
            novelty.Fact("exploitation_status", "theoretical"),
            novelty.Fact("record_count", "40000", 40000.0),
            novelty.Fact("record_count", "41000", 41000.0),
            novelty.Fact("mood", "grim"),
        ]
        bare = self._record(*script)

        spanned = events.record_facts(
            self.con,
            event_id=self._create(self._article("a2")),
            facts=[events.AssertedFact(fact, SPAN) for fact in script],
            article_id="a2",
            entry_id=None,
            now=NOW,
        )

        self.assertEqual(
            [(verdict.novel, verdict.reason) for verdict in spanned],
            [(verdict.novel, verdict.reason) for verdict in bare],
        )


class TestAnyNovel(unittest.TestCase):

    def _verdict(self, novel):
        return events.FactVerdict(novelty.Fact("victim_org", "Acme BV"), novel, "r", 1)

    def test_one_novel_fact_is_enough(self):
        verdicts = [self._verdict(False), self._verdict(True)]

        self.assertTrue(events.any_novel(verdicts))

    def test_nothing_novel_is_nothing_new(self):
        self.assertFalse(events.any_novel([self._verdict(False)]))

    def test_no_facts_at_all_is_nothing_new(self):
        self.assertFalse(events.any_novel([]))


class TestFactsInForce(_LedgerTest):

    def test_a_fact_in_force_carries_the_article_that_first_said_it(self):
        self._record(novelty.Fact("victim_org", "Acme BV"))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["fact_key"], "victim_org")
        self.assertEqual(rows[0]["fact_value"], "Acme BV")
        self.assertEqual(rows[0]["first_article_id"], "a1")
        self.assertEqual(rows[0]["title"], "A flaw")
        self.assertEqual(rows[0]["url"], "https://example.com/a1")
        self.assertEqual(rows[0]["source"], "Dark Reading")

    def test_a_fact_in_force_carries_the_span_that_proved_it(self):
        self._record(events.AssertedFact(novelty.Fact("victim_org", "Acme BV"), SPAN))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual(rows[0]["evidence"], SPAN)

    def test_a_fact_in_force_asserted_without_a_span_carries_none(self):
        self._record(novelty.Fact("victim_org", "Acme BV"))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertIsNone(rows[0]["evidence"])

    def test_a_superseded_fact_is_not_in_the_dossier(self):
        self._record(novelty.Fact("patch_status", "no_patch"))
        self._record(novelty.Fact("patch_status", "patch_available"))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual([row["fact_value"] for row in rows], ["patch_available"])

    def test_facts_in_the_dossier_read_oldest_first(self):
        self._record(novelty.Fact("victim_org", "Acme BV"), now=EARLIER)
        self._record(novelty.Fact("victim_org", "Globex NV"), now=NOW)

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual([row["fact_value"] for row in rows], ["Acme BV", "Globex NV"])

    def test_the_dossier_of_a_merged_event_is_the_survivors(self):
        surviving = self._create(self._article("a2"))
        self._merge(self.event_id, surviving)
        self._record(novelty.Fact("victim_org", "Acme BV"))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual([row["fact_value"] for row in rows], ["Acme BV"])


class TestEventRow(_EventsTest):

    def test_an_event_reads_back_by_id(self):
        event_id = self._create()

        row = events.event_row(self.con, event_id)

        self.assertEqual(row["event_id"], event_id)
        self.assertEqual(row["title"], "FortiOS SSL-VPN pre-auth flaw")
        self.assertEqual(row["state"], "emerging")

    def test_an_unknown_event_reads_back_as_nothing(self):
        self.assertIsNone(events.event_row(self.con, 9999))

    def test_an_entity_that_is_not_an_event_reads_back_as_nothing(self):
        cur = self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('vendor', 'Fortinet', 'fortinet',"
            " ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )
        self.con.commit()

        self.assertIsNone(events.event_row(self.con, cur.lastrowid))

    def test_a_merged_event_reads_back_as_its_survivor(self):
        losing = self._create()
        surviving = self._create(self._article("a2"), title="The surviving event")
        self._merge(losing, surviving)

        row = events.event_row(self.con, losing)

        self.assertEqual(row["event_id"], surviving)
        self.assertEqual(row["title"], "The surviving event")


class TestTimeline(_EventsTest):

    def _three_entries(self):
        event_id = self._create()
        self._article("a2", source="The Register", title="Second look")
        self._article("a3", source="Security.nl", title="Third look")
        self._append(event_id, "a1", occurred_at=EARLIER)
        self._append(event_id, "a2", occurred_at=NOW, materiality="absorbed")
        self._append(event_id, "a3", occurred_at=LATER)

        return event_id

    def test_the_timeline_reads_newest_first(self):
        event_id = self._three_entries()

        rows = events.timeline(self.con, event_id)

        self.assertEqual([row["article_id"] for row in rows], ["a3", "a2", "a1"])

    def test_the_timeline_carries_the_citation_of_each_article(self):
        event_id = self._three_entries()

        newest = events.timeline(self.con, event_id)[0]

        self.assertEqual(newest["title"], "Third look")
        self.assertEqual(newest["url"], "https://example.com/a3")
        self.assertEqual(newest["source"], "Security.nl")
        self.assertEqual(newest["delta_summary"], "First report of the flaw")

    def test_the_timeline_can_be_capped(self):
        event_id = self._three_entries()

        rows = events.timeline(self.con, event_id, limit=2)

        self.assertEqual([row["article_id"] for row in rows], ["a3", "a2"])

    def test_the_timeline_can_be_read_by_materiality(self):
        event_id = self._three_entries()

        rows = events.timeline(self.con, event_id, materiality="material")

        self.assertEqual([row["article_id"] for row in rows], ["a3", "a1"])

    def test_the_timeline_of_a_merged_event_is_the_survivors(self):
        losing = self._create()
        surviving = self._create(self._article("a2"))
        self._merge(losing, surviving)
        self._append(surviving, "a1")

        self.assertEqual(len(events.timeline(self.con, losing)), 1)

    def test_an_event_nobody_reported_has_an_empty_timeline(self):
        self.assertEqual(events.timeline(self.con, self._create()), [])


class TestActiveEvents(_EventsTest):

    def _event_at(self, moment, article_id, **overrides):
        article = self._article(
            article_id, source=f"src-{article_id}", published_at=moment.isoformat()
        )
        event_id = self._create(article, **overrides)
        self._append(event_id, article_id, occurred_at=moment)

        return event_id

    def _state(self, event_id, state):
        self.con.execute(
            "UPDATE events SET state = ? WHERE event_id = ?", (state, event_id)
        )
        self.con.commit()

    def test_an_event_that_moved_inside_the_window_is_active(self):
        event_id = self._event_at(NOW, "a1")

        rows = events.active_events(self.con, since=EARLIER)

        self.assertEqual([row["event_id"] for row in rows], [event_id])

    def test_an_event_that_has_not_moved_since_the_cutoff_is_not_active(self):
        self._event_at(EARLIER, "a1")

        self.assertEqual(events.active_events(self.con, since=NOW), [])

    def test_an_event_that_moved_exactly_at_the_cutoff_is_active(self):
        event_id = self._event_at(NOW, "a1")

        rows = events.active_events(self.con, since=NOW)

        self.assertEqual([row["event_id"] for row in rows], [event_id])

    def test_the_cutoff_may_be_given_in_another_timezone(self):
        event_id = self._event_at(NOW, "a1")
        amsterdam = datetime(2026, 9, 7, 13, 0, tzinfo=timezone(timedelta(hours=2)))

        rows = events.active_events(self.con, since=amsterdam)

        self.assertEqual([row["event_id"] for row in rows], [event_id])

    def test_a_naive_cutoff_is_read_as_utc(self):
        self._event_at(NOW, "a1")
        naive = datetime(2026, 9, 7, 13, 0)

        self.assertEqual(events.active_events(self.con, since=naive), [])

    def test_an_archived_event_is_not_a_candidate(self):
        event_id = self._event_at(NOW, "a1")
        self._state(event_id, "archived")

        self.assertEqual(events.active_events(self.con, since=EARLIER), [])

    def test_an_event_marked_merged_is_not_a_candidate(self):
        event_id = self._event_at(NOW, "a1")
        self._state(event_id, "merged")

        self.assertEqual(events.active_events(self.con, since=EARLIER), [])

    def test_an_event_pointed_at_a_survivor_is_not_a_candidate(self):
        losing = self._event_at(NOW, "a1")
        surviving = self._event_at(NOW, "a2")
        self._merge(losing, surviving)

        rows = events.active_events(self.con, since=EARLIER)

        self.assertEqual([row["event_id"] for row in rows], [surviving])

    def test_a_confirmed_event_is_still_a_candidate(self):
        event_id = self._event_at(NOW, "a1")
        self._state(event_id, "confirmed")

        rows = events.active_events(self.con, since=EARLIER)

        self.assertEqual([row["event_id"] for row in rows], [event_id])

    def test_candidates_can_be_narrowed_to_the_kinds_that_could_match(self):
        vulnerability = self._event_at(NOW, "a1")
        self._event_at(NOW, "a2", kind="breach")
        ransomware = self._event_at(NOW, "a3", kind="ransomware")

        rows = events.active_events(
            self.con, since=EARLIER, kinds=("vulnerability", "ransomware")
        )

        self.assertEqual(
            sorted(row["event_id"] for row in rows), sorted([vulnerability, ransomware])
        )

    def test_candidates_read_most_recently_active_first(self):
        older = self._event_at(EARLIER, "a1")
        newer = self._event_at(LATER, "a2")

        rows = events.active_events(self.con, since=EARLIER)

        self.assertEqual([row["event_id"] for row in rows], [newer, older])

    def test_candidates_can_be_capped(self):
        self._event_at(EARLIER, "a1")
        newer = self._event_at(LATER, "a2")

        rows = events.active_events(self.con, since=EARLIER, limit=1)

        self.assertEqual([row["event_id"] for row in rows], [newer])

    def test_no_events_at_all_is_no_candidates(self):
        self.assertEqual(events.active_events(self.con, since=EARLIER), [])


class TestEventsForArticles(_EventsTest):

    def test_an_article_maps_to_the_event_it_sits_on(self):
        event_id = self._create()
        self._append(event_id)

        self.assertEqual(events.events_for_articles(self.con, ["a1"]), {"a1": event_id})

    def test_an_article_on_no_event_maps_to_nothing(self):
        self._create()

        self.assertEqual(events.events_for_articles(self.con, ["a1", "a2"]), {})

    def test_asking_about_no_articles_answers_nothing(self):
        self.assertEqual(events.events_for_articles(self.con, []), {})

    def test_an_article_on_two_events_maps_to_the_most_recently_appended(self):
        first = self._create()
        second = self._create(self._article("a2"))
        self._append(first, "a1")
        self._append(second, "a1")

        self.assertEqual(events.events_for_articles(self.con, ["a1"]), {"a1": second})

    def test_an_article_on_a_merged_event_maps_to_the_survivor(self):
        losing = self._create()
        surviving = self._create(self._article("a2"))
        self._append(losing, "a1")
        self._merge(losing, surviving)

        self.assertEqual(
            events.events_for_articles(self.con, ["a1"]), {"a1": surviving}
        )

    def test_more_articles_than_sqlite_takes_parameters_are_still_answered(self):
        event_id = self._create()
        self._append(event_id)
        self.con.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)

        asked = [f"missing-{index}" for index in range(1500)] + ["a1"]

        self.assertEqual(events.events_for_articles(self.con, asked), {"a1": event_id})


class TestReadingWhatAMergeAbsorbed(_EventsTest):
    """Rows written before a merge stay on the absorbed id; readers must still see them."""

    def _absorbed(self, *, sources=("Dark Reading", "The Register", "Security.nl")):
        losing = self._create()
        surviving = self._create(self._article("survivor", source="Wired"))

        for index, source in enumerate(sources, start=1):
            if index > 1:
                self._article(f"a{index}", source=source)

            self._append(
                losing,
                f"a{index}",
                materiality="material" if index != 2 else "absorbed",
            )

        return losing, surviving

    def test_the_timeline_written_before_a_merge_reaches_the_survivor(self):
        losing, surviving = self._absorbed()
        self._merge(losing, surviving)

        rows = events.timeline(self.con, surviving)

        self.assertEqual(sorted(row["article_id"] for row in rows), ["a1", "a2", "a3"])

    def test_the_timeline_of_an_absorbed_event_reads_through_the_survivor(self):
        losing, surviving = self._absorbed()
        self._merge(losing, surviving)

        self.assertEqual(len(events.timeline(self.con, losing)), 3)

    def test_a_materiality_filter_still_applies_across_a_merge(self):
        losing, surviving = self._absorbed()
        self._merge(losing, surviving)

        rows = events.timeline(self.con, surviving, materiality="material")

        self.assertEqual(sorted(row["article_id"] for row in rows), ["a1", "a3"])

    def test_facts_written_before_a_merge_stay_in_force_on_the_survivor(self):
        losing, surviving = self._absorbed()
        events.record_facts(
            self.con,
            event_id=losing,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )
        self._merge(losing, surviving)

        self.assertEqual(
            events.existing_facts(self.con, surviving),
            [novelty.Fact("victim_org", "Acme BV")],
        )

    def test_the_dossier_of_the_survivor_carries_the_absorbed_ledger(self):
        losing, surviving = self._absorbed()
        events.record_facts(
            self.con,
            event_id=losing,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )
        self._merge(losing, surviving)

        rows = events.facts_in_force(self.con, surviving)

        self.assertEqual([row["fact_value"] for row in rows], ["Acme BV"])

    def test_a_fact_absorbed_by_a_merge_is_no_longer_novel(self):
        losing, surviving = self._absorbed()
        events.record_facts(
            self.con,
            event_id=losing,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )
        self._merge(losing, surviving)

        verdicts = events.record_facts(
            self.con,
            event_id=surviving,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="survivor",
            entry_id=None,
            now=NOW,
        )

        self.assertFalse(events.any_novel(verdicts))
        self.assertEqual(verdicts[0].reason, "duplicate")

    def test_a_single_valued_fact_supersedes_the_one_a_merge_absorbed(self):
        losing, surviving = self._absorbed()
        events.record_facts(
            self.con,
            event_id=losing,
            facts=[novelty.Fact("exploitation_status", "poc_public")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )
        self._merge(losing, surviving)

        events.record_facts(
            self.con,
            event_id=surviving,
            facts=[novelty.Fact("exploitation_status", "exploited_in_wild")],
            article_id="survivor",
            entry_id=None,
            now=NOW,
        )

        self.assertEqual(
            events.existing_facts(self.con, surviving),
            [novelty.Fact("exploitation_status", "exploited_in_wild")],
        )

    def test_an_article_on_an_absorbed_event_is_not_appended_twice(self):
        losing, surviving = self._absorbed()
        self._merge(losing, surviving)

        self.assertIsNone(self._append(surviving, "a1"))

    def test_the_counters_count_what_the_merge_absorbed(self):
        losing, surviving = self._absorbed()
        self._merge(losing, surviving)

        self._append(surviving, "survivor")

        row = events.event_row(self.con, surviving)
        self.assertEqual(row["article_count"], 4)
        self.assertEqual(row["material_count"], 3)
        self.assertEqual(row["source_count"], 4)


class TestWritesSurviveTheProcess(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = os.path.join(self.directory.name, "kb.db")
        self.con = store.connect(self.path)
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        store.upsert_article(
            self.con,
            {
                "id": "a1",
                "url": "https://example.com/a1",
                "title": "A flaw",
                "source": "Dark Reading",
                "snippet": "snippet",
            },
            None,
            NOW,
        )

    def _reread(self, statement, *values):
        other = store.connect(self.path)
        self.addCleanup(other.close)

        return other.execute(statement, values).fetchall()

    def _event(self):
        return events.create(
            self.con,
            title="FortiOS SSL-VPN pre-auth flaw",
            kind="vulnerability",
            severity="high",
            article={"id": "a1"},
            run_id=None,
            now=NOW,
        )

    def test_a_created_event_is_readable_by_another_connection(self):
        event_id = self._event()

        rows = self._reread("SELECT title FROM events WHERE event_id = ?", event_id)

        self.assertEqual(rows[0]["title"], "FortiOS SSL-VPN pre-auth flaw")

    def test_an_appended_entry_is_readable_by_another_connection(self):
        event_id = self._event()

        events.append(
            self.con,
            event_id=event_id,
            article_id="a1",
            occurred_at=NOW,
            development_type="initial_report",
            materiality="material",
            delta_summary="First report",
            evidence=None,
            confidence=None,
            run_id=None,
            now=NOW,
        )

        rows = self._reread(
            "SELECT article_count FROM events WHERE event_id = ?", event_id
        )
        self.assertEqual(rows[0]["article_count"], 1)

    def test_a_recorded_fact_is_readable_by_another_connection(self):
        event_id = self._event()

        events.record_facts(
            self.con,
            event_id=event_id,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )

        rows = self._reread(
            "SELECT fact_value FROM event_facts WHERE event_id = ?", event_id
        )
        self.assertEqual(rows[0]["fact_value"], "Acme BV")


class TestFactIdentity(_LedgerTest):
    """A fact value that names an entity carries that entity's id, not just its text."""

    def test_an_asserted_fact_records_the_entity_its_value_names(self):
        vendor = self._vendor("Fortinet")

        verdicts = self._record(
            events.AssertedFact(
                novelty.Fact("affected_vendor", "Fortinet"), SPAN, entity_id=vendor
            )
        )

        self.assertEqual(self._fact_row(verdicts[0].fact_id)["entity_id"], vendor)

    def test_a_fact_asserted_without_an_entity_is_linked_to_nothing(self):
        verdicts = self._record(
            events.AssertedFact(novelty.Fact("affected_vendor", "Fortinet"), SPAN)
        )

        self.assertIsNone(self._fact_row(verdicts[0].fact_id)["entity_id"])

    def test_a_bare_fact_is_still_accepted_and_is_linked_to_nothing(self):
        verdicts = self._record(novelty.Fact("affected_vendor", "Fortinet"))

        self.assertIsNone(self._fact_row(verdicts[0].fact_id)["entity_id"])

    def test_gate_one_reaches_the_same_verdicts_with_and_without_an_entity_id(self):
        vendor = self._vendor("Fortinet")
        script = [
            novelty.Fact("affected_vendor", "Fortinet"),
            novelty.Fact("affected_vendor", "Fortinet"),
            novelty.Fact("attribution", "Volt Typhoon"),
            novelty.Fact("victim_org", "Acme BV"),
        ]
        bare = self._record(*script)

        linked = events.record_facts(
            self.con,
            event_id=self._create(self._article("a2")),
            facts=[
                events.AssertedFact(fact, SPAN, entity_id=vendor) for fact in script
            ],
            article_id="a2",
            entry_id=None,
            now=NOW,
        )

        self.assertEqual(
            [(verdict.novel, verdict.reason) for verdict in linked],
            [(verdict.novel, verdict.reason) for verdict in bare],
        )

    def test_a_fact_in_force_carries_the_entity_it_names(self):
        vendor = self._vendor("Fortinet")
        self._record(
            events.AssertedFact(
                novelty.Fact("affected_vendor", "Fortinet"), SPAN, entity_id=vendor
            )
        )

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual(rows[0]["entity_id"], vendor)

    def test_a_fact_in_force_naming_nothing_carries_no_entity(self):
        self._record(novelty.Fact("affected_vendor", "Fortinet"))

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertIsNone(rows[0]["entity_id"])

    def test_a_fact_linked_before_a_merge_reads_back_as_the_survivor(self):
        absorbed = self._vendor("Fortinet")
        survivor = self._vendor("Fortinet Inc")
        self._record(
            events.AssertedFact(
                novelty.Fact("affected_vendor", "Fortinet"), SPAN, entity_id=absorbed
            )
        )
        self._merge(absorbed, survivor)

        rows = events.facts_in_force(self.con, self.event_id)

        self.assertEqual(rows[0]["entity_id"], survivor)
        self.assertEqual(
            self._facts(self.event_id)[0]["entity_id"],
            absorbed,
            "the stored row keeps the id it was written with",
        )


class TestARenamedEntity(_LedgerTest):
    """A canonical name is mutable; the identity behind it is not.

    The live run of 2026-09-07 recorded "Progress" and "Progress Software" as two
    advisory issuers of one event. Carrying `entity_id` fixed the resolution of the
    name, but Gate 1 still compared spellings, so an entity merge that renames a
    vendor made the next identical article read as a first assertion.
    """

    def _under(self, name, entity_id, *, key="affected_vendor"):
        return self._record(
            events.AssertedFact(novelty.Fact(key, name), SPAN, entity_id=entity_id)
        )

    def test_a_claim_on_an_entity_already_in_force_adds_no_second_row(self):
        absorbed = self._vendor("Progress")
        survivor = self._vendor("Progress Software")
        self._under("Progress", absorbed)
        self._merge(absorbed, survivor)

        verdicts = self._under("Progress Software", survivor)

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "same_entity")
        self.assertEqual(len(events.facts_in_force(self.con, self.event_id)), 1)

    def test_the_row_takes_the_name_the_entity_now_answers_to(self):
        absorbed = self._vendor("Progress")
        survivor = self._vendor("Progress Software")
        self._under("Progress", absorbed)
        self._merge(absorbed, survivor)

        self._under("Progress Software", survivor)

        rows = events.facts_in_force(self.con, self.event_id)
        self.assertEqual(rows[0]["fact_value"], "Progress Software")
        self.assertEqual(rows[0]["entity_id"], survivor)

    def test_a_rename_the_event_already_holds_leaves_both_rows_alone(self):
        absorbed = self._vendor("Progress")
        survivor = self._vendor("Progress Software")
        self._record(novelty.Fact("affected_vendor", "Progress Software"))
        self._under("Progress", absorbed)
        self._merge(absorbed, survivor)

        verdicts = self._under("Progress Software", survivor)

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(
            [
                row["fact_value"]
                for row in events.facts_in_force(self.con, self.event_id)
            ],
            ["Progress Software", "Progress"],
        )

    def test_two_different_vendors_are_still_two_facts(self):
        fortinet = self._vendor("Fortinet")
        ivanti = self._vendor("Ivanti")
        self._under("Fortinet", fortinet)

        verdicts = self._under("Ivanti", ivanti)

        self.assertTrue(verdicts[0].novel)
        self.assertEqual(len(events.facts_in_force(self.con, self.event_id)), 2)

    def test_a_claim_naming_no_entity_is_judged_on_its_text_as_before(self):
        self._record(novelty.Fact("affected_vendor", "Progress"))

        verdicts = self._record(novelty.Fact("affected_vendor", "Progress Software"))

        self.assertTrue(verdicts[0].novel)
        self.assertEqual(len(events.facts_in_force(self.con, self.event_id)), 2)

    def test_a_renamed_attribution_no_longer_reads_as_a_contradiction(self):
        absorbed = self._vendor("Volt Typhoon")
        survivor = self._vendor("BRONZE SILHOUETTE")
        self._under("Volt Typhoon", absorbed, key="attribution")
        self._merge(absorbed, survivor)

        verdicts = self._under("BRONZE SILHOUETTE", survivor, key="attribution")

        self.assertFalse(verdicts[0].novel)
        self.assertEqual(verdicts[0].reason, "same_entity")


class TestFactsByKey(_LedgerTest):
    """The facts in force in the flat shape urgency.derive_urgency reads."""

    def test_each_key_in_force_answers_with_its_value(self):
        self._record(
            novelty.Fact("patch_status", "patch_available"),
            novelty.Fact("victim_org", "Acme BV"),
        )

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id),
            {"patch_status": "patch_available", "victim_org": "Acme BV"},
        )

    def test_an_event_with_no_facts_answers_with_nothing(self):
        self.assertEqual(events.facts_by_key(self.con, self.event_id), {})

    def test_a_superseded_value_is_not_the_one_in_force(self):
        self._record(novelty.Fact("patch_status", "no_patch"))
        self._record(novelty.Fact("patch_status", "patch_available"))

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id)["patch_status"],
            "patch_available",
        )

    def test_the_three_keys_the_urgency_ladder_reads_arrive_verbatim(self):
        self._record(
            novelty.Fact("exploitation_status", "exploited_in_wild"),
            novelty.Fact("patch_status", "patch_available"),
        )

        facts = events.facts_by_key(self.con, self.event_id)

        self.assertEqual(facts["exploitation_status"], "exploited_in_wild")
        self.assertEqual(facts["patch_status"], "patch_available")
        self.assertNotIn("kev_listed", facts)

    def test_the_derived_urgency_reads_straight_off_the_ledger(self):
        self._record(novelty.Fact("exploitation_status", "exploited_in_wild"))

        self.assertEqual(
            urgency.derive_urgency(
                events.facts_by_key(self.con, self.event_id), "high", None, NOW.date()
            ),
            "now",
        )

    def test_a_set_valued_key_answers_with_its_most_recent_value(self):
        self._record(novelty.Fact("victim_org", "Acme BV"), now=EARLIER)
        self._record(novelty.Fact("victim_org", "Globex NV"), now=NOW)

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id)["victim_org"], "Globex NV"
        )

    def _two_ledgers(self, *, mine, theirs):
        """Two events that each recorded a status of their own, then merged.

        Both are written before the merge, which is the only way two values of one
        single-valued key are ever in force at once: afterwards Gate 1 sees one
        ledger and refuses the weaker of the two outright.
        """
        absorbed = self._create(self._article("a2"))
        events.record_facts(
            self.con,
            event_id=absorbed,
            facts=[novelty.Fact("exploitation_status", theirs)],
            article_id="a2",
            entry_id=None,
            now=NOW,
        )
        self._record(novelty.Fact("exploitation_status", mine))
        self._merge(absorbed, self.event_id)

    def test_a_merge_cannot_derate_an_exploited_flaw_to_the_weaker_reading(self):
        self._two_ledgers(mine="poc_public", theirs="exploited_in_wild")

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id)["exploitation_status"],
            "exploited_in_wild",
        )

    def test_the_stronger_reading_survives_a_merge_in_either_order(self):
        self._two_ledgers(mine="exploited_in_wild", theirs="poc_public")

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id)["exploitation_status"],
            "exploited_in_wild",
        )

    def test_a_derated_merge_no_longer_lowers_the_derived_urgency(self):
        self._two_ledgers(mine="poc_public", theirs="exploited_in_wild")

        self.assertEqual(
            urgency.derive_urgency(
                events.facts_by_key(self.con, self.event_id), "high", None, NOW.date()
            ),
            "now",
        )

    def test_facts_on_an_absorbed_event_answer_through_the_survivor(self):
        absorbed = self._create(self._article("a2"))
        events.record_facts(
            self.con,
            event_id=absorbed,
            facts=[novelty.Fact("patch_status", "no_patch")],
            article_id="a2",
            entry_id=None,
            now=NOW,
        )
        self._merge(absorbed, self.event_id)

        self.assertEqual(
            events.facts_by_key(self.con, self.event_id)["patch_status"], "no_patch"
        )


class TestFactEntityIds(_LedgerTest):
    """The grounding allowlist: the entities the facts in force actually point at."""

    def test_the_entities_the_facts_name_are_the_allowlist(self):
        fortinet = self._vendor("Fortinet")
        acme = self._vendor("Acme BV")
        self._record(
            events.AssertedFact(
                novelty.Fact("affected_vendor", "Fortinet"), SPAN, entity_id=fortinet
            ),
            events.AssertedFact(
                novelty.Fact("victim_org", "Acme BV"), SPAN, entity_id=acme
            ),
        )

        self.assertEqual(
            events.fact_entity_ids(self.con, self.event_id), {fortinet, acme}
        )

    def test_a_fact_naming_nothing_adds_nothing_to_the_allowlist(self):
        self._record(novelty.Fact("affected_vendor", "Fortinet"))

        self.assertEqual(events.fact_entity_ids(self.con, self.event_id), set())

    def test_an_event_with_no_facts_grounds_nothing(self):
        self.assertEqual(events.fact_entity_ids(self.con, self.event_id), set())

    def test_a_superseded_fact_no_longer_grounds_anything(self):
        fortinet = self._vendor("Fortinet")
        self._record(
            events.AssertedFact(
                novelty.Fact("patch_status", "no_patch"), SPAN, entity_id=fortinet
            )
        )
        self._record(novelty.Fact("patch_status", "patch_available"))

        self.assertEqual(events.fact_entity_ids(self.con, self.event_id), set())

    def test_an_id_linked_before_a_merge_grounds_the_survivor(self):
        absorbed = self._vendor("Fortinet")
        survivor = self._vendor("Fortinet Inc")
        self._record(
            events.AssertedFact(
                novelty.Fact("affected_vendor", "Fortinet"), SPAN, entity_id=absorbed
            )
        )
        self._merge(absorbed, survivor)

        self.assertEqual(events.fact_entity_ids(self.con, self.event_id), {survivor})


_ALL_STATES = (
    "emerging",
    "developing",
    "confirmed",
    "mitigated",
    "disputed",
    "dormant",
    "resolved",
    "retracted",
    "archived",
    "merged",
)


class TestStateVocabulary(_EventsTest):

    def test_the_machine_partitions_every_state_the_schema_allows(self):
        named = (
            *events.ACTIVE_STATES,
            events.DORMANT_STATE,
            *events.TERMINAL_STATES,
        )

        self.assertEqual(sorted(named), sorted(_ALL_STATES))
        self.assertEqual(len(set(named)), len(named))

    def test_every_named_state_is_one_the_events_table_accepts(self):
        for state in _ALL_STATES:
            with self.subTest(state=state):
                event_id = self._create()
                self.con.execute(
                    "UPDATE events SET state = ? WHERE event_id = ?", (state, event_id)
                )

                self.assertEqual(self._event(event_id)["state"], state)

    def test_the_progress_ladder_is_the_active_states_a_story_climbs(self):
        self.assertEqual(
            events.PROGRESS_ORDER,
            ("emerging", "developing", "confirmed", "mitigated"),
        )


class TestNextState(unittest.TestCase):
    """The transition table, exhaustively: no database, no mocking, one screen."""

    def _next(self, current, **overrides):
        fields = {
            "development_type": "minor_update",
            "facts": {},
            "material_count": 1,
        }
        fields.update(overrides)

        return events.next_state(current, **fields)

    def test_a_closed_state_is_never_left_by_a_development(self):
        for state in events.TERMINAL_STATES:
            for development in ("correction", "patch_or_mitigation", "initial_report"):
                with self.subTest(state=state, development=development):
                    self.assertEqual(
                        self._next(
                            state,
                            development_type=development,
                            facts={"patch_status": "patch_available"},
                            material_count=9,
                            contradicted=True,
                        ),
                        state,
                    )

    def test_a_dormant_event_is_not_moved_by_the_pure_machine(self):
        self.assertEqual(
            self._next(
                "dormant",
                development_type="patch_or_mitigation",
                facts={"patch_status": "patch_available"},
                material_count=4,
            ),
            "dormant",
        )

    def test_a_correction_retracts_the_event_from_any_active_state(self):
        for state in events.ACTIVE_STATES:
            with self.subTest(state=state):
                self.assertEqual(
                    self._next(state, development_type="correction"), "retracted"
                )

    def test_a_correction_outranks_a_contradiction(self):
        self.assertEqual(
            self._next("developing", development_type="correction", contradicted=True),
            "retracted",
        )

    def test_a_contradiction_disputes_the_event_from_any_active_state(self):
        for state in events.ACTIVE_STATES:
            with self.subTest(state=state):
                self.assertEqual(
                    self._next(
                        state,
                        development_type="actor_attribution",
                        facts={"attribution": "Sandworm"},
                        contradicted=True,
                    ),
                    "disputed",
                )

    def test_an_available_patch_mitigates_the_event(self):
        for state in ("emerging", "developing", "confirmed"):
            with self.subTest(state=state):
                self.assertEqual(
                    self._next(
                        state,
                        development_type="patch_or_mitigation",
                        facts={"patch_status": "patch_available"},
                    ),
                    "mitigated",
                )

    def test_a_second_available_patch_leaves_a_mitigated_event_alone(self):
        self.assertEqual(
            self._next(
                "mitigated",
                development_type="patch_or_mitigation",
                facts={"patch_status": "patch_available"},
            ),
            "mitigated",
        )

    def test_an_incomplete_patch_puts_the_event_back_in_play(self):
        for state in ("emerging", "confirmed", "mitigated"):
            with self.subTest(state=state):
                self.assertEqual(
                    self._next(
                        state,
                        development_type="patch_or_mitigation",
                        facts={"patch_status": "patch_incomplete"},
                    ),
                    "developing",
                )

    def test_a_workaround_is_neither_a_mitigation_nor_a_reopening(self):
        self.assertEqual(
            self._next(
                "confirmed",
                development_type="patch_or_mitigation",
                facts={"patch_status": "workaround_only"},
                material_count=5,
            ),
            "confirmed",
        )

    def test_a_patch_development_asserting_no_patch_status_only_promotes(self):
        self.assertEqual(
            self._next(
                "emerging",
                development_type="patch_or_mitigation",
                facts={},
                material_count=2,
            ),
            "developing",
        )

    def test_new_exploitation_reopens_the_event_from_every_settled_state(self):
        for state in ("emerging", "developing", "confirmed", "mitigated"):
            for status in novelty.EXPLOITATION_SCALE:
                with self.subTest(state=state, status=status):
                    self.assertEqual(
                        self._next(
                            state,
                            development_type="exploitation_status_change",
                            facts={"exploitation_status": status},
                        ),
                        "developing",
                    )

    def test_an_exploitation_status_off_the_scale_moves_nothing(self):
        self.assertEqual(
            self._next(
                "mitigated",
                development_type="exploitation_status_change",
                facts={"exploitation_status": "rumoured"},
                material_count=6,
            ),
            "mitigated",
        )

    def test_an_official_source_confirms_the_event(self):
        for development in ("official_confirmation", "official_advisory"):
            for state in ("emerging", "developing"):
                with self.subTest(development=development, state=state):
                    self.assertEqual(
                        self._next(state, development_type=development),
                        "confirmed",
                    )

    def test_confirming_a_mitigated_event_does_not_walk_it_backwards(self):
        self.assertEqual(
            self._next("mitigated", development_type="official_confirmation"),
            "mitigated",
        )

    def test_a_disputed_event_stays_disputed_until_someone_settles_it(self):
        for development in (
            "new_affected_party",
            "scale_change",
            "exploitation_status_change",
            "patch_or_mitigation",
        ):
            with self.subTest(development=development):
                self.assertEqual(
                    self._next(
                        "disputed",
                        development_type=development,
                        facts={
                            "exploitation_status": "mass_exploitation",
                            "patch_status": "patch_available",
                        },
                        material_count=9,
                    ),
                    "disputed",
                )

    def test_an_official_confirmation_settles_a_dispute(self):
        self.assertEqual(
            self._next("disputed", development_type="official_confirmation"),
            "confirmed",
        )

    def test_a_development_that_never_reaches_the_reader_moves_nothing(self):
        for development in sorted(extract.NEVER_MATERIAL):
            with self.subTest(development=development):
                self.assertEqual(
                    self._next(
                        "emerging", development_type=development, material_count=9
                    ),
                    "emerging",
                )

    def test_an_unknown_development_type_never_changes_state(self):
        for development in ("", "escalation", "MINOR_UPDATE", "state transition"):
            with self.subTest(development=development):
                self.assertEqual(
                    self._next(
                        "emerging", development_type=development, material_count=9
                    ),
                    "emerging",
                )

    def test_a_second_material_development_makes_an_event_developing(self):
        self.assertEqual(
            self._next(
                "emerging", development_type="new_affected_party", material_count=2
            ),
            "developing",
        )

    def test_the_first_material_development_leaves_the_event_emerging(self):
        self.assertEqual(
            self._next("emerging", development_type="initial_report", material_count=1),
            "emerging",
        )

    def test_accumulating_developments_promotes_no_further_than_developing(self):
        self.assertEqual(
            self._next(
                "developing", development_type="technical_detail", material_count=40
            ),
            "developing",
        )

    def test_a_contradiction_is_not_assumed_of_a_caller_that_says_nothing(self):
        self.assertEqual(
            self._next("developing", development_type="actor_attribution"),
            "developing",
        )

    def test_every_answer_is_a_state_the_schema_allows(self):
        for state in _ALL_STATES:
            for development in (*extract.DEVELOPMENT_TYPES, "nonsense"):
                for contradicted in (False, True):
                    with self.subTest(
                        state=state,
                        development=development,
                        contradicted=contradicted,
                    ):
                        self.assertIn(
                            self._next(
                                state,
                                development_type=development,
                                facts={
                                    "patch_status": "patch_incomplete",
                                    "exploitation_status": "poc_public",
                                },
                                material_count=3,
                                contradicted=contradicted,
                            ),
                            _ALL_STATES,
                        )


class _LifecycleTest(_EventsTest):

    def _append(self, event_id, article_id="a1", **overrides):
        """Append an entry, storing the article it cites first."""
        self._article(article_id)

        return super()._append(event_id, article_id, **overrides)

    def _apply(self, event_id, entry_id, **overrides):
        fields = {"development_type": "initial_report", "facts": {}}
        fields.update(overrides)

        return events.apply_state(
            self.con, event_id=event_id, entry_id=entry_id, now=NOW, **fields
        )

    def _reported(self, article_id="a1", **overrides):
        """An event carrying one stamped initial report, at its schema default."""
        event_id = self._create(self._article(article_id))
        entry_id = self._append(event_id, article_id)
        self._apply(event_id, entry_id)

        return event_id

    def _entry(self, entry_id):
        return self.con.execute(
            "SELECT * FROM event_timeline WHERE entry_id = ?", (entry_id,)
        ).fetchone()

    def _set_state(self, event_id, state, **columns):
        assignments = ", ".join(f"{name} = ?" for name in ("state", *columns))
        values = [state, *columns.values(), event_id]
        self.con.execute(
            f"UPDATE events SET {assignments} WHERE event_id = ?", values  # nosec B608
        )
        self.con.commit()


class TestApplyState(_LifecycleTest):

    def test_a_transition_moves_the_event_and_stamps_the_entry(self):
        event_id = self._reported()
        entry_id = self._append(event_id, "a2", development_type="official_advisory")

        before, after = self._apply(
            event_id, entry_id, development_type="official_advisory"
        )

        self.assertEqual((before, after), ("emerging", "confirmed"))
        self.assertEqual(self._event(event_id)["state"], "confirmed")
        entry = self._entry(entry_id)
        self.assertEqual(entry["state_before"], "emerging")
        self.assertEqual(entry["state_after"], "confirmed")

    def test_an_entry_that_moved_nothing_is_stamped_all_the_same(self):
        event_id = self._create()
        entry_id = self._append(event_id)

        before, after = self._apply(event_id, entry_id)

        self.assertEqual((before, after), ("emerging", "emerging"))
        entry = self._entry(entry_id)
        self.assertEqual(entry["state_before"], "emerging")
        self.assertEqual(entry["state_after"], "emerging")

    def test_the_machine_counts_the_material_developments_the_event_holds(self):
        event_id = self._reported()
        entry_id = self._append(event_id, "a2", development_type="new_affected_party")

        self.assertEqual(
            self._apply(event_id, entry_id, development_type="new_affected_party"),
            ("emerging", "developing"),
        )

    def test_an_absorbed_second_report_does_not_promote_the_event(self):
        event_id = self._reported()
        entry_id = self._append(
            event_id, "a2", development_type="analysis", materiality="absorbed"
        )

        self.assertEqual(
            self._apply(event_id, entry_id, development_type="analysis"),
            ("emerging", "emerging"),
        )

    def test_a_development_with_no_entry_still_moves_the_event(self):
        event_id = self._reported()

        self.assertEqual(
            self._apply(event_id, None, development_type="correction"),
            ("emerging", "retracted"),
        )
        self.assertEqual(self._event(event_id)["state"], "retracted")

    def test_reaching_a_closed_state_stamps_the_moment_it_closed(self):
        event_id = self._reported()

        self._apply(event_id, None, development_type="correction")

        self.assertEqual(self._event(event_id)["closed_at"], NOW.isoformat())

    def test_an_event_still_in_play_has_not_closed(self):
        event_id = self._reported()

        self._apply(event_id, None, development_type="official_advisory")

        self.assertIsNone(self._event(event_id)["closed_at"])

    def test_a_development_on_a_merged_event_moves_the_survivor(self):
        survivor = self._reported()
        absorbed = self._create(self._article("a2"))
        entry_id = self._append(absorbed, "a2")
        self._merge(absorbed, survivor)

        before, after = self._apply(
            absorbed, entry_id, development_type="official_advisory"
        )

        self.assertEqual((before, after), ("emerging", "confirmed"))
        self.assertEqual(self._event(survivor)["state"], "confirmed")
        self.assertEqual(self._event(absorbed)["state"], "emerging")

    def test_a_development_on_an_unknown_event_is_refused(self):
        with self.assertRaises(LookupError):
            self._apply(9999, None)

    def test_a_closed_event_is_left_where_it_is(self):
        event_id = self._reported()
        self._set_state(event_id, "resolved")

        self.assertEqual(
            self._apply(event_id, None, development_type="correction"),
            ("resolved", "resolved"),
        )
        self.assertEqual(self._event(event_id)["state"], "resolved")


class TestApplyStateContradiction(_LifecycleTest):

    def _attributed(self, actor="Sandworm"):
        event_id = self._reported()
        events.record_facts(
            self.con,
            event_id=event_id,
            facts=[novelty.Fact("attribution", actor)],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )

        return event_id

    def test_a_second_attribution_disputes_the_event(self):
        event_id = self._attributed()

        self.assertEqual(
            self._apply(
                event_id,
                None,
                development_type="actor_attribution",
                facts={"attribution": "Lazarus"},
            ),
            ("emerging", "disputed"),
        )

    def test_the_dispute_is_found_whether_or_not_the_ledger_was_written_first(self):
        event_id = self._attributed()
        entry_id = self._append(event_id, "a2", development_type="actor_attribution")
        events.record_facts(
            self.con,
            event_id=event_id,
            facts=[novelty.Fact("attribution", "Lazarus")],
            article_id="a2",
            entry_id=entry_id,
            now=NOW,
        )

        self.assertEqual(
            self._apply(
                event_id,
                entry_id,
                development_type="actor_attribution",
                facts={"attribution": "Lazarus"},
            ),
            ("emerging", "disputed"),
        )

    def test_repeating_the_attribution_already_on_file_disputes_nothing(self):
        event_id = self._attributed()

        self.assertEqual(
            self._apply(
                event_id,
                None,
                development_type="actor_attribution",
                facts={"attribution": "Sandworm"},
            ),
            ("emerging", "emerging"),
        )

    def test_a_first_attribution_disputes_nothing(self):
        event_id = self._reported()

        self.assertEqual(
            self._apply(
                event_id,
                None,
                development_type="actor_attribution",
                facts={"attribution": "Sandworm"},
            ),
            ("emerging", "emerging"),
        )

    def test_a_fact_of_another_key_never_reads_as_a_dispute(self):
        event_id = self._attributed()
        events.record_facts(
            self.con,
            event_id=event_id,
            facts=[novelty.Fact("victim_org", "Acme BV")],
            article_id="a1",
            entry_id=None,
            now=NOW,
        )

        self.assertEqual(
            self._apply(
                event_id,
                None,
                development_type="new_affected_party",
                facts={"victim_org": "Globex NV"},
            ),
            ("emerging", "emerging"),
        )


class TestWake(_LifecycleTest):

    def _dormant(self, state="developing", **columns):
        event_id = self._reported()
        entry_id = self._append(event_id, "a2", development_type="official_advisory")
        self.con.execute(
            "UPDATE event_timeline SET state_before = 'emerging', state_after = ?"
            " WHERE entry_id = ?",
            (state, entry_id),
        )
        fields = {"dormant_since": (NOW - timedelta(days=30)).isoformat()}
        fields.update(columns)
        self._set_state(event_id, "dormant", **fields)

        return event_id

    def test_waking_restores_the_state_the_event_slept_in(self):
        event_id = self._dormant("confirmed")

        slept = events.wake(self.con, event_id=event_id, now=NOW)

        self.assertEqual(slept, 30)
        self.assertEqual(self._event(event_id)["state"], "confirmed")

    def test_waking_clears_the_moment_it_went_quiet(self):
        event_id = self._dormant()

        events.wake(self.con, event_id=event_id, now=NOW)

        self.assertIsNone(self._event(event_id)["dormant_since"])

    def test_an_event_that_is_not_asleep_is_not_woken(self):
        event_id = self._reported()

        self.assertIsNone(events.wake(self.con, event_id=event_id, now=NOW))
        self.assertEqual(self._event(event_id)["state"], "emerging")

    def test_an_unknown_event_is_not_woken(self):
        self.assertIsNone(events.wake(self.con, event_id=9999, now=NOW))

    def test_waking_a_merged_event_wakes_the_survivor(self):
        survivor = self._dormant("confirmed")
        absorbed = self._create(self._article("a3"))
        self._merge(absorbed, survivor)

        self.assertEqual(events.wake(self.con, event_id=absorbed, now=NOW), 30)
        self.assertEqual(self._event(survivor)["state"], "confirmed")

    def test_an_event_the_machine_never_stamped_wakes_where_it_started(self):
        event_id = self._reported()
        self.con.execute("UPDATE event_timeline SET state_after = NULL")
        self._set_state(
            event_id,
            "dormant",
            dormant_since=(NOW - timedelta(days=25)).isoformat(),
        )

        self.assertEqual(events.wake(self.con, event_id=event_id, now=NOW), 25)
        self.assertEqual(self._event(event_id)["state"], "emerging")

    def test_the_latest_stamp_is_the_state_the_event_slept_in(self):
        event_id = self._dormant("confirmed")
        later = self._append(
            event_id, "a3", development_type="patch_or_mitigation", occurred_at=LATER
        )
        self.con.execute(
            "UPDATE event_timeline SET state_before = 'confirmed',"
            " state_after = 'mitigated' WHERE entry_id = ?",
            (later,),
        )

        events.wake(self.con, event_id=event_id, now=NOW)

        self.assertEqual(self._event(event_id)["state"], "mitigated")

    def test_an_event_asleep_without_a_recorded_moment_sleeps_from_its_last_activity(
        self,
    ):
        event_id = self._dormant("developing", dormant_since=None)

        self.assertEqual(events.wake(self.con, event_id=event_id, now=NOW), 0)


class TestApplyStateWaking(_LifecycleTest):

    def _asleep(self, days=30):
        event_id = self._reported()
        entry_id = self._append(event_id, "a2", development_type="official_advisory")
        self._apply(event_id, entry_id, development_type="official_advisory")
        self._set_state(
            event_id,
            "dormant",
            dormant_since=(NOW - timedelta(days=days)).isoformat(),
        )

        return event_id

    def test_a_material_development_wakes_the_event_and_moves_it_on(self):
        event_id = self._asleep()
        entry_id = self._append(
            event_id, "a3", development_type="exploitation_status_change"
        )

        before, after = self._apply(
            event_id,
            entry_id,
            development_type="exploitation_status_change",
            facts={"exploitation_status": "exploited_in_wild"},
        )

        self.assertEqual((before, after), ("dormant", "developing"))
        self.assertEqual(self._event(event_id)["state"], "developing")
        self.assertIsNone(self._event(event_id)["dormant_since"])

    def test_the_entry_records_that_the_event_had_been_asleep(self):
        event_id = self._asleep()
        entry_id = self._append(event_id, "a3", development_type="technical_detail")

        self._apply(
            event_id,
            entry_id,
            development_type="technical_detail",
            facts={"cvss_base": "9.8"},
        )

        entry = self._entry(entry_id)
        self.assertEqual(entry["state_before"], "dormant")
        self.assertEqual(entry["state_after"], "confirmed")

    def test_an_immaterial_development_leaves_the_event_asleep(self):
        event_id = self._asleep()
        entry_id = self._append(
            event_id, "a3", development_type="roundup", materiality="absorbed"
        )

        before, after = self._apply(event_id, entry_id, development_type="roundup")

        self.assertEqual((before, after), ("dormant", "dormant"))
        self.assertEqual(self._event(event_id)["state"], "dormant")
        self.assertEqual(self._entry(entry_id)["state_after"], "dormant")

    def test_a_conditional_development_asserting_nothing_leaves_it_asleep(self):
        event_id = self._asleep()

        self.assertEqual(
            self._apply(event_id, None, development_type="new_affected_party"),
            ("dormant", "dormant"),
        )

    def test_a_roundup_while_asleep_does_not_bury_the_event_in_dormancy(self):
        event_id = self._asleep()
        quiet = self._append(
            event_id, "a3", development_type="roundup", materiality="absorbed"
        )
        self._apply(event_id, quiet, development_type="roundup")
        entry_id = self._append(
            event_id, "a4", development_type="exploitation_status_change"
        )

        before, after = self._apply(
            event_id,
            entry_id,
            development_type="exploitation_status_change",
            facts={"exploitation_status": "exploited_in_wild"},
        )

        self.assertEqual((before, after), ("dormant", "developing"))
        self.assertEqual(self._event(event_id)["state"], "developing")
        self.assertIsNone(self._event(event_id)["dormant_since"])

    def test_waking_restores_the_last_state_the_event_was_really_in(self):
        event_id = self._asleep()
        quiet = self._append(
            event_id, "a3", development_type="roundup", materiality="absorbed"
        )
        self._apply(event_id, quiet, development_type="roundup")

        events.wake(self.con, event_id=event_id, now=NOW)

        self.assertEqual(self._event(event_id)["state"], "confirmed")


class TestSweepDormant(_LifecycleTest):

    def _quiet_for(self, days, state="developing"):
        event_id = self._reported()
        moment = (NOW - timedelta(days=days)).isoformat()
        self.con.execute(
            "UPDATE event_timeline SET occurred_at = ? WHERE event_id = ?",
            (moment, event_id),
        )
        self._set_state(
            event_id, state, last_material_at=moment, last_activity_at=moment
        )

        return event_id

    def test_an_event_nobody_has_moved_for_three_weeks_goes_quiet(self):
        event_id = self._quiet_for(21)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (1, 0))
        row = self._event(event_id)
        self.assertEqual(row["state"], "dormant")
        self.assertEqual(row["dormant_since"], NOW.isoformat())

    def test_an_event_that_moved_a_day_inside_the_window_is_left_alone(self):
        event_id = self._quiet_for(20)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 0))
        self.assertEqual(self._event(event_id)["state"], "developing")

    def test_every_active_state_is_swept(self):
        for state in events.ACTIVE_STATES:
            with self.subTest(state=state):
                self._quiet_for(40, state)

        self.assertEqual(
            events.sweep_dormant(self.con, NOW), (len(events.ACTIVE_STATES), 0)
        )

    def test_a_closed_event_is_never_retired(self):
        for state in events.TERMINAL_STATES:
            with self.subTest(state=state):
                self._quiet_for(40, state)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 0))

    def test_an_event_with_no_material_development_is_timed_from_its_first(self):
        event_id = self._create(
            self._article("a1", published_at=(NOW - timedelta(days=40)).isoformat())
        )
        self._set_state(event_id, "emerging")

        self.assertEqual(events.sweep_dormant(self.con, NOW), (1, 0))

    def test_a_long_sleep_archives_the_event(self):
        event_id = self._quiet_for(200)
        self._set_state(
            event_id,
            "dormant",
            dormant_since=(NOW - timedelta(days=180)).isoformat(),
        )

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 1))
        row = self._event(event_id)
        self.assertEqual(row["state"], "archived")
        self.assertEqual(row["closed_at"], NOW.isoformat())

    def test_a_sleep_a_day_short_of_the_limit_is_not_archived(self):
        event_id = self._quiet_for(200)
        self._set_state(
            event_id,
            "dormant",
            dormant_since=(NOW - timedelta(days=179)).isoformat(),
        )

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 0))
        self.assertEqual(self._event(event_id)["state"], "dormant")

    def test_an_event_retired_by_this_sweep_is_not_archived_by_it_too(self):
        self._quiet_for(500)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (1, 0))

    def test_a_dormant_event_with_no_recorded_moment_is_not_archived(self):
        event_id = self._quiet_for(500)
        self._set_state(event_id, "dormant", dormant_since=None)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 0))
        self.assertEqual(self._event(event_id)["state"], "dormant")

    def test_a_merged_event_is_retired_only_through_its_survivor(self):
        survivor = self._quiet_for(40)
        absorbed = self._quiet_for(40)
        self._merge(absorbed, survivor)

        self.assertEqual(events.sweep_dormant(self.con, NOW), (1, 0))
        self.assertEqual(self._event(absorbed)["state"], "developing")

    def test_a_quiet_run_changes_nothing(self):
        self._reported()

        self.assertEqual(events.sweep_dormant(self.con, NOW), (0, 0))

    def test_the_sweep_leaves_no_transaction_open_behind_it(self):
        self._quiet_for(40)

        events.sweep_dormant(self.con, NOW)

        self.assertFalse(self.con.in_transaction)


_REL_BY_TYPE = {
    "vulnerability": "event_involves_vuln",
    "vendor": "event_affects_vendor",
    "product": "event_affects_product",
    "actor": "event_attributed_to",
}


class _Usage:

    def __init__(self, input_tokens=11, output_tokens=3):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _Message:

    def __init__(self, parsed_output):
        self.parsed_output = parsed_output
        self.usage = _Usage()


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


def _proposal(**overrides) -> events.MergeProposal:
    fields = {
        "same_story": True,
        "confidence": 0.95,
        "reasoning": "Both extracts describe the same pre-auth flaw.",
        "evidence": "facts in force",
    }
    fields.update(overrides)

    return events.MergeProposal(**fields)


class _ReconcileTest(_LifecycleTest):

    def _linked_event(
        self,
        article_id,
        *,
        names=(("CVE-2026-1111", "vulnerability"),),
        kind="vulnerability",
        started=NOW,
        state="developing",
        generic=(),
    ):
        """An open event, one article on its timeline, linked to the named entities."""
        article = self._article(article_id, published_at=started.isoformat())
        event_id = self._create(article, kind=kind, title=f"Story {article_id}")
        self._append(event_id, article_id)
        self._set_state(event_id, state)

        for name, entity_type in names:
            resolution = entities.resolve(
                self.con,
                name=name,
                entity_type=entity_type,
                article_id=article_id,
                run_id=self.run_id,
                now=started,
                generic_names=frozenset(generic),
            )
            entities.upsert_relationship(
                self.con,
                src_id=event_id,
                dst_id=resolution.entity_id,
                rel_type=_REL_BY_TYPE[entity_type],
                now=started,
            )

        return event_id

    def _decisions(self):
        return store.decisions(self.con, scope="event_merge")


class TestMergeCandidates(_ReconcileTest):

    def test_two_events_sharing_a_cve_are_a_candidate_pair(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")

        self.assertEqual(events.merge_candidates(self.con, NOW), [(first, second)])

    def test_the_older_story_survives_however_the_ids_fell(self):
        recent = self._linked_event("a1")
        older = self._linked_event("a2", started=NOW - timedelta(days=5))

        self.assertEqual(events.merge_candidates(self.con, NOW), [(older, recent)])

    def test_events_that_began_together_are_ordered_by_id(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")

        self.assertLess(first, second)
        self.assertEqual(events.merge_candidates(self.con, NOW), [(first, second)])

    def test_one_shared_vendor_is_not_enough(self):
        self._linked_event("a1", names=(("Fortinet", "vendor"),))
        self._linked_event("a2", names=(("Fortinet", "vendor"),))

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_two_shared_entities_are_enough(self):
        shared = (("Fortinet", "vendor"), ("FortiOS", "product"))
        first = self._linked_event("a1", names=shared)
        second = self._linked_event("a2", names=shared)

        self.assertEqual(events.merge_candidates(self.con, NOW), [(first, second)])

    def test_a_generic_vendor_does_not_count_towards_the_two(self):
        shared = (("Cloud", "vendor"), ("FortiOS", "product"))
        self._linked_event("a1", names=shared, generic=("Cloud",))
        self._linked_event("a2", names=shared, generic=("Cloud",))

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_entities_neither_event_shares_do_not_count(self):
        self._linked_event("a1", names=(("Fortinet", "vendor"), ("FortiOS", "product")))
        self._linked_event(
            "a2", names=(("Fortinet", "vendor"), ("FortiProxy", "product"))
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_a_shared_cve_outside_the_kinds_window_is_not_a_candidate(self):
        self._linked_event("a1")
        self._linked_event("a2", started=NOW - timedelta(days=60))

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_a_pair_exactly_on_the_window_is_still_a_candidate(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2", started=NOW - timedelta(days=21))

        self.assertEqual(events.merge_candidates(self.con, NOW), [(second, first)])

    def test_a_slower_kind_keeps_a_longer_window(self):
        first = self._linked_event("a1", kind="regulatory")
        second = self._linked_event(
            "a2", kind="regulatory", started=NOW - timedelta(days=60)
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [(second, first)])

    def test_the_narrower_of_two_kinds_decides_the_window(self):
        self._linked_event("a1", kind="regulatory")
        self._linked_event("a2", kind="vulnerability", started=NOW - timedelta(days=60))

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_an_unknown_kind_falls_back_to_the_default_window(self):
        first = self._linked_event("a1", kind="other")
        second = self._linked_event(
            "a2", kind="other", started=NOW - timedelta(days=29)
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [(second, first)])

    def test_a_merged_event_is_never_a_candidate_again(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")
        self._merge(second, first)

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_only_events_still_in_play_are_reconciled(self):
        self._linked_event("a1")

        for state in (*events.TERMINAL_STATES, events.DORMANT_STATE):
            with self.subTest(state=state):
                event_id = self._linked_event(f"b{state}", state=state)

                self.assertEqual(events.merge_candidates(self.con, NOW), [])

                self.con.execute("DELETE FROM events WHERE event_id = ?", (event_id,))

    def test_an_event_nobody_has_mentioned_lately_is_not_worth_a_call(self):
        self._linked_event("a1")
        quiet = self._linked_event("a2")
        self.con.execute(
            "UPDATE events SET last_activity_at = ? WHERE event_id = ?",
            ((NOW - timedelta(days=events.DORMANT_AFTER_DAYS + 1)).isoformat(), quiet),
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_a_retracted_link_is_not_shared_evidence(self):
        first = self._linked_event("a1")
        self._linked_event("a2")
        self.con.execute(
            "UPDATE relationships SET retracted_at = ? WHERE src_id = ?",
            (NOW.isoformat(), first),
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_an_edge_between_two_events_is_not_shared_evidence(self):
        first = self._linked_event("a1", names=())
        second = self._linked_event("a2", names=())
        entities.upsert_relationship(
            self.con,
            src_id=first,
            dst_id=second,
            rel_type="possible_duplicate_of",
            now=NOW,
        )

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_an_entity_that_was_merged_away_is_still_shared(self):
        first = self._linked_event("a1", names=(("CVE-2026-1111", "vulnerability"),))
        second = self._linked_event("a2", names=(("CVE-2026-2222", "vulnerability"),))
        duplicate = self.con.execute(
            "SELECT entity_id FROM entities WHERE canonical_name = 'CVE-2026-2222'"
        ).fetchone()[0]
        original = self.con.execute(
            "SELECT entity_id FROM entities WHERE canonical_name = 'CVE-2026-1111'"
        ).fetchone()[0]
        self._merge(duplicate, original)

        self.assertEqual(events.merge_candidates(self.con, NOW), [(first, second)])

    def test_a_survivor_inherits_the_absorbed_events_shared_vulnerability(self):
        survivor = self._linked_event("a1", names=())
        absorbed = self._linked_event("a2")
        third = self._linked_event("a3")
        events._absorb(self.con, winner=survivor, loser=absorbed, now=NOW)

        self.assertEqual(events.merge_candidates(self.con, NOW), [(survivor, third)])

    def test_an_empty_knowledge_base_proposes_nothing(self):
        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_a_single_event_has_nothing_to_be_reconciled_with(self):
        self._linked_event("a1")

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_events_flagged_against_the_same_events_are_not_thereby_duplicates(self):
        first = self._linked_event("a1", names=())
        second = self._linked_event("a2", names=())

        for target in ("a3", "a4"):
            flagged = self._linked_event(target, names=())

            for source in (first, second):
                entities.upsert_relationship(
                    self.con,
                    src_id=source,
                    dst_id=flagged,
                    rel_type="possible_duplicate_of",
                    now=NOW,
                )

        self.assertEqual(events.merge_candidates(self.con, NOW), [])

    def test_the_shortlist_is_ordered_by_survivor_not_by_the_order_walked(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2", started=NOW - timedelta(days=5))
        third = self._linked_event("a3")

        self.assertEqual(
            events.merge_candidates(self.con, NOW),
            [(first, third), (second, first), (second, third)],
        )

    def test_three_events_on_one_cve_make_three_pairs_in_a_stable_order(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")
        third = self._linked_event("a3")

        self.assertEqual(
            events.merge_candidates(self.con, NOW),
            [(first, second), (first, third), (second, third)],
        )


class TestReconcileEvents(_ReconcileTest):

    def _reconcile(self, *outcomes, **overrides):
        client = _Client(*outcomes)
        fields = {"run_id": self.run_id, "now": NOW}
        fields.update(overrides)

        return events.reconcile_events(self.con, client, **fields), client

    def _pair(self):
        return self._linked_event("a1"), self._linked_event("a2")

    def test_a_confident_proposal_merges_the_younger_event_away(self):
        survivor, absorbed = self._pair()

        merged, _ = self._reconcile(_proposal())

        self.assertEqual(merged, 1)
        row = self._entity(absorbed)
        self.assertEqual(row["merged_into"], survivor)
        self.assertEqual(row["merged_at"], NOW.isoformat())
        self.assertEqual(row["status"], "merged")
        self.assertEqual(self._event(absorbed)["state"], "merged")

    def test_the_survivor_is_left_exactly_as_it_was(self):
        survivor, _ = self._pair()

        self._reconcile(_proposal())

        self.assertIsNone(self._entity(survivor)["merged_into"])
        self.assertEqual(self._event(survivor)["state"], "developing")

    def test_a_merge_moves_nothing_and_deletes_nothing(self):
        survivor, absorbed = self._pair()

        self._reconcile(_proposal())

        self.assertEqual(
            [entry["event_id"] for entry in self._entries(absorbed)], [absorbed]
        )
        self.assertEqual(
            sorted(
                entry["article_id"] for entry in events.timeline(self.con, survivor)
            ),
            ["a1", "a2"],
        )

    def test_a_merge_is_undone_by_the_one_update_that_made_it(self):
        survivor, absorbed = self._pair()
        self._reconcile(_proposal())

        self.con.execute(
            "UPDATE entities SET merged_into = NULL, merged_at = NULL,"
            " status = 'provisional' WHERE entity_id = ?",
            (absorbed,),
        )

        self.assertEqual(store.canonical_entity_id(self.con, absorbed), absorbed)
        self.assertEqual(
            [entry["article_id"] for entry in events.timeline(self.con, survivor)],
            ["a1"],
        )

    def test_the_merge_is_logged_with_everything_an_auditor_needs(self):
        survivor, absorbed = self._pair()

        self._reconcile(_proposal())

        decision = self._decisions()[0]
        self.assertEqual(decision["scope"], "event_merge")
        self.assertEqual(decision["decision"], "merge")
        self.assertEqual(decision["method"], "reconciled")
        self.assertEqual(decision["chosen_id"], survivor)
        self.assertEqual(decision["confidence"], 0.95)
        self.assertEqual(decision["threshold"], events.RECONCILE_CONFIDENCE)
        self.assertEqual(decision["evidence_verified"], 1)
        self.assertEqual(decision["model"], llm.OPUS)
        self.assertEqual(decision["entity_type"], "event")
        self.assertEqual(decision["run_id"], self.run_id)
        self.assertIn("same pre-auth flaw", decision["reasoning"])
        self.assertEqual(
            decision["candidates"],
            [
                {
                    "entity_id": absorbed,
                    "method": "reconciled",
                    "prior_status": "provisional",
                    "prior_state": "developing",
                }
            ],
        )

    def test_a_refused_merge_is_logged_just_as_loudly(self):
        _, absorbed = self._pair()

        merged, _ = self._reconcile(_proposal(same_story=False, confidence=0.99))

        self.assertEqual(merged, 0)
        self.assertIsNone(self._entity(absorbed)["merged_into"])
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "reject")
        self.assertEqual(decision["method"], "reconciled")

    def test_confidence_just_short_of_the_bar_does_not_merge(self):
        _, absorbed = self._pair()

        merged, _ = self._reconcile(_proposal(confidence=0.89))

        self.assertEqual(merged, 0)
        self.assertIsNone(self._entity(absorbed)["merged_into"])
        self.assertEqual(self._decisions()[0]["decision"], "reject")

    def test_confidence_exactly_at_the_bar_merges(self):
        survivor, absorbed = self._pair()

        merged, _ = self._reconcile(_proposal(confidence=0.90))

        self.assertEqual(merged, 1)
        self.assertEqual(self._entity(absorbed)["merged_into"], survivor)

    def test_an_unquotable_answer_is_not_honoured(self):
        _, absorbed = self._pair()

        merged, _ = self._reconcile(_proposal(evidence="a sentence nobody wrote"))

        self.assertEqual(merged, 0)
        self.assertIsNone(self._entity(absorbed)["merged_into"])
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "reject")
        self.assertEqual(decision["evidence_verified"], 0)

    def test_a_quotation_is_matched_past_whitespace_and_case(self):
        self._pair()

        merged, _ = self._reconcile(
            _proposal(
                evidence="SEVERITY high, first activity"
                " 2026-09-07T12:00:00+00:00\n   event: Story a1"
            )
        )

        self.assertEqual(merged, 1)
        self.assertEqual(self._decisions()[0]["evidence_verified"], 1)

    def test_an_empty_span_is_not_a_quotation(self):
        self._pair()

        merged, _ = self._reconcile(_proposal(evidence="   "))

        self.assertEqual(merged, 0)
        self.assertEqual(self._decisions()[0]["evidence_verified"], 0)

    def test_a_response_the_schema_could_not_parse_merges_nothing(self):
        _, absorbed = self._pair()

        merged, _ = self._reconcile(None)

        self.assertEqual(merged, 0)
        self.assertIsNone(self._entity(absorbed)["merged_into"])
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "abstain")
        self.assertEqual(decision["method"], "fallback_split")
        self.assertIsNone(decision["confidence"])

    def test_the_model_sees_two_dossier_extracts_and_no_article_text(self):
        self._pair()

        _, client = self._reconcile(_proposal())

        call = client.calls[0]
        self.assertEqual(call["system"], events.RECONCILE_SYSTEM)
        self.assertEqual(call["model"], llm.OPUS)
        self.assertEqual(call["output_format"], events.MergeProposal)
        prompt = call["messages"][0]["content"]
        self.assertIn("Story a1", prompt)
        self.assertIn("Story a2", prompt)
        self.assertIn("facts in force", prompt)
        self.assertNotIn("snippet", prompt)

    def test_the_run_is_charged_for_the_call(self):
        self._pair()
        usage = llm.UsageTracker()

        self._reconcile(_proposal(), usage=usage)

        self.assertEqual(usage.total.calls, 1)

    def test_nothing_to_reconcile_asks_nothing(self):
        self._linked_event("a1")

        merged, client = self._reconcile()

        self.assertEqual(merged, 0)
        self.assertEqual(client.calls, [])
        self.assertEqual(self._decisions(), [])

    def test_the_budget_caps_the_calls_one_run_may_spend(self):
        self._linked_event("a1")
        self._linked_event("a2")
        self._linked_event("a3")

        merged, client = self._reconcile(_proposal(same_story=False), limit=1)

        self.assertEqual(merged, 0)
        self.assertEqual(len(client.calls), 1)

    def test_an_event_merged_by_an_earlier_run_is_never_proposed_again(self):
        self._pair()
        self._reconcile(_proposal())

        merged, client = self._reconcile()

        self.assertEqual(merged, 0)
        self.assertEqual(client.calls, [])

    def test_a_pair_whose_survivor_was_merged_earlier_in_the_run_is_dropped(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")
        self._linked_event("a3")

        merged, client = self._reconcile(_proposal(), _proposal(same_story=False))

        self.assertEqual(merged, 1)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(self._entity(second)["merged_into"], first)

    def test_a_pair_whose_loser_was_merged_earlier_in_the_run_is_dropped(self):
        first = self._linked_event("a1")
        self._linked_event("a2")
        third = self._linked_event("a3")

        merged, client = self._reconcile(_proposal(same_story=False), _proposal())

        self.assertEqual(merged, 1)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(self._entity(third)["merged_into"], first)

    def test_a_merge_never_puts_an_event_out_of_the_readers_reach(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")
        below = second

        for index in range(store.MAX_MERGE_DEPTH):
            absorbed = self._create(self._article(f"c{index}"))
            self.con.execute(
                "UPDATE entities SET merged_into = ?, merged_at = ?,"
                " status = 'merged' WHERE entity_id = ?",
                (below, NOW.isoformat(), absorbed),
            )
            below = absorbed

        self.con.commit()

        merged, client = self._reconcile()

        self.assertEqual(merged, 0)
        self.assertEqual(client.calls, [])
        decision = self._decisions()[0]
        self.assertEqual(decision["decision"], "reject")
        self.assertEqual(decision["method"], "chain_too_deep")
        self.assertEqual(store.canonical_entity_id(self.con, below), second)
        self.assertEqual(store.canonical_entity_id(self.con, second), second)
        self.assertEqual(first, min(first, second))

    def test_two_merges_in_one_run_leave_a_chain_the_store_can_still_follow(self):
        first = self._linked_event("a1")
        second = self._linked_event("a2")
        third = self._linked_event("a3")

        merged, _ = self._reconcile(_proposal(), _proposal())

        self.assertEqual(merged, 2)
        self.assertEqual(store.canonical_entity_id(self.con, second), first)
        self.assertEqual(store.canonical_entity_id(self.con, third), first)


if __name__ == "__main__":
    unittest.main()
