"""Tests for events.py — event creation, the timeline and the Gate 1 fact ledger."""

import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import events
import novelty
import store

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


if __name__ == "__main__":
    unittest.main()
