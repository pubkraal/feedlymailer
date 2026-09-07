"""Tests for dossier.py — assembling, narrating and rendering an entity's dossier."""

import json
import socket
import tempfile
import unittest
from datetime import datetime, timedelta, timezone

import anthropic
import httpx

import dossier
import entities
import llm
import naming
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
ISO = NOW.isoformat()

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


class _DossierTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        self.run_id = store.start_run(self.con, NOW)

    def _insert(self, table, fields):
        # The column names come from this fixture's own literal dicts, never from data
        # under test, so the interpolation cannot carry anything a test did not write.
        columns = ", ".join(fields)
        placeholders = ", ".join("?" * len(fields))
        cur = self.con.execute(
            f"INSERT INTO {table} ({columns}) VALUES ({placeholders})",  # nosec B608
            list(fields.values()),
        )
        self.con.commit()

        return cur.lastrowid

    def _entity(self, entity_type="actor", name="APT29", **columns):
        fields = {
            "entity_type": entity_type,
            "canonical_name": name,
            "name_norm": None if entity_type == "event" else naming.name_norm(name),
            "first_seen_at": ISO,
            "last_seen_at": ISO,
        }
        fields.update(columns)

        return self._insert("entities", fields)

    def _event(self, title="FortiOS SSL-VPN flaw", **columns):
        event_id = self._entity("event", title)
        fields = {
            "event_id": event_id,
            "title": title,
            "kind": "vulnerability",
            "state": "developing",
            "severity": "high",
            "created_at": ISO,
            "first_activity_at": ISO,
            "last_activity_at": ISO,
        }
        fields.update(columns)
        self._insert("events", fields)

        return event_id

    def _article(self, article_id="a1", **columns):
        article = {
            "id": article_id,
            "url": f"https://example.com/{article_id}",
            "title": f"Report {article_id}",
            "source": "BleepingComputer",
            "category": "Security",
            "published_at": "2026-09-06T09:00:00+00:00",
            "snippet": "snippet",
        }
        article.update(columns)
        store.upsert_article(self.con, article, self.run_id, NOW)

        return article_id

    def _fact(self, event_id, key="patch_status", value="patch_available", **columns):
        fields = {
            "event_id": event_id,
            "fact_key": key,
            "fact_value": value,
            "first_seen_at": ISO,
        }
        fields.update(columns)

        return self._insert("event_facts", fields)

    def _entry(self, event_id, **columns):
        fields = {
            "event_id": event_id,
            "occurred_at": ISO,
            "development_type": "patch_or_mitigation",
            "materiality": "material",
            "delta_summary": "Fortinet shipped a fix.",
            "created_at": ISO,
        }
        fields.update(columns)

        return self._insert("event_timeline", fields)

    def _action(self, event_id, **columns):
        fields = {
            "event_id": event_id,
            "condition": "If you run FortiGate with SSL-VPN exposed",
            "text": "Apply FortiOS 7.4.7 or later",
            "fingerprint": "fp1",
            "action_class": "patch",
            "created_at": ISO,
            "expires_at": ISO,
        }
        fields.update(columns)

        return self._insert("actions", fields)

    def _rel(self, src_id, dst_id, rel_type="event_attributed_to", **columns):
        entities.upsert_relationship(
            self.con,
            src_id=src_id,
            dst_id=dst_id,
            rel_type=rel_type,
            now=NOW,
            **columns,
        )

    def _retract(self, src_id, dst_id):
        self.con.execute(
            "UPDATE relationships SET retracted_at = ? WHERE src_id = ? AND dst_id = ?",
            (ISO, src_id, dst_id),
        )
        self.con.commit()

    def _alias(self, entity_id, alias, provenance="llm", status="provisional"):
        return entities.add_alias(
            self.con,
            entity_id=entity_id,
            alias=alias,
            provenance=provenance,
            now=NOW,
            status=status,
        )

    def _mention(self, entity_id, article_id, role="subject"):
        entities.record_mention(
            self.con,
            article_id=article_id,
            entity_id=entity_id,
            role=role,
            mention_text="APT29",
            evidence="APT29 was named",
            confidence=0.9,
            method="llm",
            run_id=self.run_id,
            now=NOW,
        )

    def _merge(self, loser, winner):
        self.con.execute(
            "UPDATE entities SET merged_into = ?, merged_at = ?, status = 'merged'"
            " WHERE entity_id = ?",
            (winner, ISO, loser),
        )
        self.con.commit()


class ParseRefTest(unittest.TestCase):

    def test_a_ref_splits_into_its_type_and_its_value(self):
        self.assertEqual(dossier.parse_ref("actor:APT29"), ("actor", "APT29"))

    def test_an_event_ref_keeps_its_id_as_text(self):
        self.assertEqual(dossier.parse_ref("event:42"), ("event", "42"))

    def test_cve_is_an_accepted_spelling_of_vulnerability(self):
        self.assertEqual(
            dossier.parse_ref("cve:CVE-2026-1234"), ("vulnerability", "CVE-2026-1234")
        )

    def test_the_type_is_case_insensitive_and_surrounding_space_is_ignored(self):
        self.assertEqual(dossier.parse_ref("  Actor : APT29 "), ("actor", "APT29"))

    def test_a_value_may_contain_a_colon(self):
        self.assertEqual(
            dossier.parse_ref("vendor:Acme: the sequel"), ("vendor", "Acme: the sequel")
        )

    def test_a_ref_without_a_type_separator_names_the_offending_value(self):
        with self.assertRaises(ValueError) as caught:
            dossier.parse_ref("APT29")

        self.assertIn("APT29", str(caught.exception))

    def test_an_unknown_ref_type_names_the_offending_value(self):
        with self.assertRaises(ValueError) as caught:
            dossier.parse_ref("actorr:APT29")

        self.assertIn("actorr:APT29", str(caught.exception))

    def test_a_ref_with_an_empty_value_names_the_offending_value(self):
        with self.assertRaises(ValueError) as caught:
            dossier.parse_ref("actor:   ")

        self.assertIn("actor:", str(caught.exception))


class ResolveRefTest(_DossierTest):

    def test_a_named_entity_resolves_through_its_normalised_name(self):
        entity_id = self._entity("vendor", "Fortinet")

        self.assertEqual(
            dossier.resolve_ref(self.con, "vendor:fortinet, inc."), entity_id
        )

    def test_a_cve_ref_resolves_to_the_vulnerability_of_that_name(self):
        entity_id = self._entity("vulnerability", "CVE-2026-1234")

        self.assertEqual(dossier.resolve_ref(self.con, "cve:cve-2026-1234"), entity_id)

    def test_an_event_resolves_by_id(self):
        event_id = self._event()

        self.assertEqual(dossier.resolve_ref(self.con, f"event:{event_id}"), event_id)

    def test_a_ref_to_a_merged_entity_lands_on_the_survivor(self):
        survivor = self._entity("actor", "Cozy Bear")
        loser = self._entity("actor", "APT29")
        self._merge(loser, survivor)

        self.assertEqual(dossier.resolve_ref(self.con, "actor:APT29"), survivor)

    def test_a_name_that_matches_nothing_raises(self):
        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "actor:APT29")

    def test_an_entity_of_another_type_does_not_answer_the_ref(self):
        self._entity("actor", "Fortinet")

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "vendor:Fortinet")

    def test_an_id_belonging_to_another_kind_of_entity_is_not_an_event(self):
        actor = self._entity("actor", "APT29")

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, f"event:{actor}")

    def test_a_ref_to_a_merged_event_lands_on_the_survivor(self):
        survivor = self._event(title="Fortinet breach")
        loser = self._event(title="Fortinet incident")
        self._merge(loser, survivor)

        self.assertEqual(dossier.resolve_ref(self.con, f"event:{loser}"), survivor)

    def test_an_unknown_event_id_raises(self):
        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "event:404")

    def test_a_non_numeric_event_id_matches_nothing(self):
        self._event()

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "event:latest")

    def test_an_entity_resolves_through_an_alias_when_no_name_matches(self):
        entity_id = self._entity("actor", "Cozy Bear")
        self._alias(entity_id, "APT29")

        self.assertEqual(dossier.resolve_ref(self.con, "actor:APT29"), entity_id)

    def test_a_rejected_alias_does_not_answer_the_ref(self):
        entity_id = self._entity("actor", "Cozy Bear")
        self._alias(entity_id, "APT29", status="rejected")

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "actor:APT29")

    def test_an_alias_held_by_another_kind_of_entity_does_not_answer_the_ref(self):
        vendor = self._entity("vendor", "Fortinet")
        self._alias(vendor, "APT29")

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "actor:APT29")

    def test_an_alias_shared_by_two_entities_is_ambiguous_and_lists_them(self):
        first = self._entity("actor", "Cozy Bear")
        second = self._entity("actor", "Midnight Blizzard")
        self._alias(first, "APT29")
        self._alias(second, "APT29")

        with self.assertRaises(dossier.AmbiguousRefError) as caught:
            dossier.resolve_ref(self.con, "actor:APT29")

        message = str(caught.exception)
        self.assertIn("Cozy Bear", message)
        self.assertIn("Midnight Blizzard", message)

    def test_two_entities_whose_alias_merged_onto_one_are_not_ambiguous(self):
        survivor = self._entity("actor", "Cozy Bear")
        loser = self._entity("actor", "Midnight Blizzard")
        self._alias(survivor, "APT29")
        self._alias(loser, "APT29")
        self._merge(loser, survivor)

        self.assertEqual(dossier.resolve_ref(self.con, "actor:APT29"), survivor)

    def test_a_name_match_beats_an_alias_held_by_another_entity(self):
        named = self._entity("actor", "APT29")
        other = self._entity("actor", "Cozy Bear")
        self._alias(other, "APT29")

        self.assertEqual(dossier.resolve_ref(self.con, "actor:APT29"), named)

    def test_an_ambiguous_ref_is_reported_as_a_failure_to_look_up(self):
        first = self._entity("actor", "Cozy Bear")
        second = self._entity("actor", "Midnight Blizzard")
        self._alias(first, "APT29")
        self._alias(second, "APT29")

        with self.assertRaises(LookupError):
            dossier.resolve_ref(self.con, "actor:APT29")


class LoadIdentityTest(_DossierTest):

    def test_an_entity_with_nothing_attached_loads_as_an_empty_dossier(self):
        entity_id = self._entity("actor", "APT29")

        loaded = dossier.load(self.con, entity_id)

        self.assertEqual(loaded.entity_id, entity_id)
        self.assertEqual(loaded.entity_type, "actor")
        self.assertEqual(loaded.canonical_name, "APT29")
        self.assertEqual(loaded.status, "provisional")
        self.assertFalse(loaded.is_generic)
        self.assertEqual(loaded.aliases, [])
        self.assertEqual(loaded.attributes, {})
        self.assertEqual(loaded.facts, [])
        self.assertEqual(loaded.relationships, [])
        self.assertEqual(loaded.timeline, [])
        self.assertEqual(loaded.citations, [])
        self.assertEqual(loaded.actions, [])
        self.assertIsNone(loaded.narrative)
        self.assertIsNone(loaded.narrative_facts_hash)

    def test_an_unknown_entity_raises(self):
        with self.assertRaises(LookupError):
            dossier.load(self.con, 404)

    def test_loading_a_merged_entity_returns_the_survivors_dossier(self):
        survivor = self._entity("actor", "Cozy Bear")
        loser = self._entity("actor", "APT29")
        self._merge(loser, survivor)

        loaded = dossier.load(self.con, loser)

        self.assertEqual(loaded.entity_id, survivor)
        self.assertEqual(loaded.canonical_name, "Cozy Bear")

    def test_a_generic_flag_survives_as_a_boolean(self):
        entity_id = self._entity("vendor", "Microsoft", is_generic=1)

        self.assertIs(dossier.load(self.con, entity_id).is_generic, True)

    def test_aliases_carry_their_provenance_and_status(self):
        entity_id = self._entity("actor", "Cozy Bear")
        self._alias(entity_id, "APT29", provenance="config", status="confirmed")
        self._alias(entity_id, "Nobelium")

        aliases = dossier.load(self.con, entity_id).aliases

        self.assertEqual([a["alias"] for a in aliases], ["APT29", "Nobelium"])
        self.assertEqual(aliases[0]["provenance"], "config")
        self.assertEqual(aliases[0]["status"], "confirmed")
        self.assertEqual(aliases[1]["status"], "provisional")

    def test_a_rejected_alias_is_not_part_of_the_dossier(self):
        entity_id = self._entity("actor", "Cozy Bear")
        self._alias(entity_id, "APT29", status="rejected")

        self.assertEqual(dossier.load(self.con, entity_id).aliases, [])

    def test_the_subtype_row_is_the_dossiers_attributes(self):
        entity_id = self._entity("vulnerability", "CVE-2026-1234")
        self.con.execute(
            "INSERT INTO vulnerabilities (entity_id, cve_id, cvss_base,"
            " exploitation_status) VALUES (?, ?, ?, ?)",
            (entity_id, "CVE-2026-1234", 9.8, "exploited_in_wild"),
        )
        self.con.commit()

        attributes = dossier.load(self.con, entity_id).attributes

        self.assertEqual(attributes["cve_id"], "CVE-2026-1234")
        self.assertEqual(attributes["cvss_base"], 9.8)
        self.assertEqual(attributes["exploitation_status"], "exploited_in_wild")

    def test_the_attributes_do_not_repeat_the_entity_id(self):
        entity_id = self._entity("vendor", "Fortinet")
        self.con.execute(
            "INSERT INTO vendors (entity_id, sector) VALUES (?, ?)",
            (entity_id, "technology"),
        )
        self.con.commit()

        self.assertEqual(
            dossier.load(self.con, entity_id).attributes,
            {"sector": "technology", "country": None, "homepage": None},
        )

    def test_an_entity_whose_subtype_row_was_never_written_has_no_attributes(self):
        entity_id = self._entity("product", "FortiOS")

        self.assertEqual(dossier.load(self.con, entity_id).attributes, {})

    def test_an_events_attributes_are_its_event_row(self):
        event_id = self._event(title="FortiOS SSL-VPN flaw", severity="critical")

        attributes = dossier.load(self.con, event_id).attributes

        self.assertEqual(attributes["title"], "FortiOS SSL-VPN flaw")
        self.assertEqual(attributes["kind"], "vulnerability")
        self.assertEqual(attributes["severity"], "critical")
        self.assertNotIn("event_id", attributes)


class LoadEventContentTest(_DossierTest):

    def test_an_events_facts_come_from_its_own_ledger(self):
        event_id = self._event()
        self._fact(event_id, "exploitation_status", "exploited_in_wild")

        facts = dossier.load(self.con, event_id).facts

        self.assertEqual([f["fact_key"] for f in facts], ["exploitation_status"])
        self.assertEqual(facts[0]["fact_value"], "exploited_in_wild")
        self.assertEqual(facts[0]["event_id"], event_id)

    def test_a_superseded_fact_is_not_in_force(self):
        event_id = self._event()
        self._fact(event_id, "patch_status", "no_patch", superseded_at=ISO)
        self._fact(event_id, "patch_status", "patch_available")

        facts = dossier.load(self.con, event_id).facts

        self.assertEqual([f["fact_value"] for f in facts], ["patch_available"])

    def test_a_fact_carries_the_article_it_came_from(self):
        event_id = self._event()
        article_id = self._article("a1", title="Fortinet patches flaw")
        self._fact(event_id, first_article_id=article_id, evidence="released 7.4.7")

        fact = dossier.load(self.con, event_id).facts[0]

        self.assertEqual(fact["article_id"], article_id)
        self.assertEqual(fact["article_title"], "Fortinet patches flaw")
        self.assertEqual(fact["article_source"], "BleepingComputer")
        self.assertEqual(fact["article_url"], "https://example.com/a1")
        self.assertEqual(fact["evidence"], "released 7.4.7")

    def test_a_fact_without_an_article_still_loads(self):
        event_id = self._event()
        self._fact(event_id)

        fact = dossier.load(self.con, event_id).facts[0]

        self.assertIsNone(fact["article_id"])
        self.assertIsNone(fact["article_title"])

    def test_the_timeline_carries_material_and_absorbed_entries_newest_first(self):
        event_id = self._event()
        older = (NOW - timedelta(days=2)).isoformat()
        self._entry(event_id, occurred_at=older, delta_summary="First report.")
        self._entry(event_id, materiality="absorbed", delta_summary="Rehash.")

        timeline = dossier.load(self.con, event_id).timeline

        self.assertEqual(
            [e["delta_summary"] for e in timeline], ["Rehash.", "First report."]
        )
        self.assertEqual([e["materiality"] for e in timeline], ["absorbed", "material"])

    def test_a_duplicate_entry_is_not_part_of_the_timeline(self):
        event_id = self._event()
        self._entry(event_id, materiality="duplicate", delta_summary="Syndicated.")

        self.assertEqual(dossier.load(self.con, event_id).timeline, [])

    def test_a_timeline_entry_carries_its_article_and_development(self):
        event_id = self._event()
        article_id = self._article("a1")
        self._entry(
            event_id, article_id=article_id, development_type="official_advisory"
        )

        entry = dossier.load(self.con, event_id).timeline[0]

        self.assertEqual(entry["article_id"], article_id)
        self.assertEqual(entry["article_title"], "Report a1")
        self.assertEqual(entry["development_type"], "official_advisory")
        self.assertEqual(entry["event_id"], event_id)

    def test_the_articles_on_the_timeline_are_the_dossiers_citations(self):
        event_id = self._event()
        self._article(
            "a1", title="First report", published_at="2026-09-05T09:00:00+00:00"
        )
        self._article("a2", title="Follow-up", published_at="2026-09-06T09:00:00+00:00")
        self._entry(event_id, article_id="a1")
        self._entry(event_id, article_id="a2")

        citations = dossier.load(self.con, event_id).citations

        self.assertEqual([c["article_id"] for c in citations], ["a2", "a1"])
        self.assertEqual(citations[0]["title"], "Follow-up")
        self.assertEqual(citations[0]["url"], "https://example.com/a2")
        self.assertEqual(citations[0]["source"], "BleepingComputer")
        self.assertEqual(citations[0]["published_at"], "2026-09-06T09:00:00+00:00")

    def test_an_article_cited_only_by_a_fact_is_still_a_citation(self):
        event_id = self._event()
        self._article("a1")
        self._fact(event_id, first_article_id="a1")

        citations = dossier.load(self.con, event_id).citations

        self.assertEqual([c["article_id"] for c in citations], ["a1"])

    def test_an_article_is_cited_once_however_many_rows_name_it(self):
        event_id = self._event()
        self._article("a1")
        self._entry(event_id, article_id="a1")
        self._fact(event_id, first_article_id="a1")
        self._mention(event_id, "a1")

        citations = dossier.load(self.con, event_id).citations

        self.assertEqual([c["article_id"] for c in citations], ["a1"])

    def test_an_article_without_a_publication_date_sorts_after_dated_ones(self):
        event_id = self._event()
        self._article("a1", published_at=None)
        self._article("a2")
        self._entry(event_id, article_id="a1")
        self._entry(event_id, article_id="a2")

        citations = dossier.load(self.con, event_id).citations

        self.assertEqual([c["article_id"] for c in citations], ["a2", "a1"])

    def test_the_actions_of_the_event_are_read(self):
        event_id = self._event()
        self._action(event_id, text="Apply FortiOS 7.4.7 or later")

        actions = dossier.load(self.con, event_id).actions

        self.assertEqual([a["text"] for a in actions], ["Apply FortiOS 7.4.7 or later"])
        self.assertEqual(actions[0]["urgency"], "watch")


class LoadLinkedEventsTest(_DossierTest):

    def test_an_actors_facts_are_the_union_of_the_events_attributed_to_it(self):
        actor = self._entity("actor", "APT29")
        first = self._event(title="Fortinet breach")
        second = self._event(title="Ivanti exploitation")
        self._rel(first, actor, "event_attributed_to")
        self._rel(second, actor, "event_attributed_to")
        self._fact(first, "victim_org", "Acme")
        self._fact(second, "victim_org", "Globex")

        facts = dossier.load(self.con, actor).facts

        self.assertEqual(sorted(f["fact_value"] for f in facts), ["Acme", "Globex"])

    def test_a_fact_names_the_event_that_asserted_it(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event(title="Fortinet breach")
        self._rel(event_id, actor, "event_attributed_to")
        self._fact(event_id, "victim_org", "Acme")

        fact = dossier.load(self.con, actor).facts[0]

        self.assertEqual(fact["event_id"], event_id)
        self.assertEqual(fact["event_title"], "Fortinet breach")

    def test_an_event_linked_in_either_direction_contributes(self):
        product = self._entity("product", "FortiOS")
        event_id = self._event()
        self._rel(product, event_id, "possible_duplicate_of")
        self._fact(event_id, "affected_product", "FortiOS")

        self.assertEqual(len(dossier.load(self.con, product).facts), 1)

    def test_a_retracted_link_contributes_nothing(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event()
        self._rel(event_id, actor, "event_attributed_to")
        self._fact(event_id, "victim_org", "Acme")
        self._retract(event_id, actor)

        loaded = dossier.load(self.con, actor)

        self.assertEqual(loaded.facts, [])
        self.assertEqual(loaded.timeline, [])
        self.assertEqual(loaded.relationships, [])

    def test_a_retracted_link_the_entity_owns_contributes_nothing(self):
        product = self._entity("product", "FortiOS")
        event_id = self._event()
        self._rel(product, event_id, "possible_duplicate_of")
        self._fact(event_id, "affected_product", "FortiOS")
        self._retract(product, event_id)

        loaded = dossier.load(self.con, product)

        self.assertEqual(loaded.facts, [])
        self.assertEqual(loaded.relationships, [])

    def test_a_link_to_a_non_event_contributes_no_facts(self):
        vendor = self._entity("vendor", "Fortinet")
        product = self._entity("product", "FortiOS")
        self._rel(product, vendor, "product_of_vendor")

        self.assertEqual(dossier.load(self.con, vendor).facts, [])

    def test_an_entitys_timeline_is_the_timeline_of_its_events(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event()
        self._rel(event_id, actor, "event_attributed_to")
        self._entry(event_id, delta_summary="Attributed to APT29.")

        timeline = dossier.load(self.con, actor).timeline

        self.assertEqual(
            [e["delta_summary"] for e in timeline], ["Attributed to APT29."]
        )

    def test_relationships_are_listed_in_both_directions_with_the_other_end_named(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event(title="Fortinet breach")
        vuln = self._entity("vulnerability", "CVE-2026-1234")
        self._rel(event_id, actor, "event_attributed_to")
        self._rel(actor, vuln, "actor_uses_vuln")

        relationships = dossier.load(self.con, actor).relationships

        by_type = {r["rel_type"]: r for r in relationships}
        self.assertEqual(sorted(by_type), ["actor_uses_vuln", "event_attributed_to"])
        self.assertEqual(by_type["event_attributed_to"]["direction"], "in")
        self.assertEqual(by_type["event_attributed_to"]["other_id"], event_id)
        self.assertEqual(
            by_type["event_attributed_to"]["other_name"], "Fortinet breach"
        )
        self.assertEqual(by_type["event_attributed_to"]["other_type"], "event")
        self.assertEqual(by_type["actor_uses_vuln"]["direction"], "out")
        self.assertEqual(by_type["actor_uses_vuln"]["other_name"], "CVE-2026-1234")

    def test_a_retracted_relationship_is_not_listed(self):
        actor = self._entity("actor", "APT29")
        vuln = self._entity("vulnerability", "CVE-2026-1234")
        self._rel(actor, vuln, "actor_uses_vuln")
        self._retract(actor, vuln)

        self.assertEqual(dossier.load(self.con, actor).relationships, [])

    def test_an_article_mentioning_the_entity_is_a_citation_without_any_event(self):
        actor = self._entity("actor", "APT29")
        self._article("a1", title="APT29 profile")
        self._mention(actor, "a1")

        citations = dossier.load(self.con, actor).citations

        self.assertEqual([c["title"] for c in citations], ["APT29 profile"])

    def test_a_link_to_an_event_merged_since_reaches_the_survivors_story(self):
        actor = self._entity("actor", "APT29")
        survivor = self._event(title="Fortinet breach")
        loser = self._event(title="Fortinet incident")
        self._rel(loser, actor, "event_attributed_to")
        self._fact(survivor, "victim_org", "Acme")
        self._entry(survivor, delta_summary="Attributed to APT29.")
        self._merge(loser, survivor)

        loaded = dossier.load(self.con, actor)

        self.assertEqual([f["fact_value"] for f in loaded.facts], ["Acme"])
        self.assertEqual(
            [e["delta_summary"] for e in loaded.timeline], ["Attributed to APT29."]
        )

    def test_two_links_that_became_one_event_give_that_events_story(self):
        actor = self._entity("actor", "APT29")
        survivor = self._event(title="Fortinet breach")
        loser = self._event(title="Fortinet incident")
        self._rel(survivor, actor, "event_attributed_to")
        self._rel(loser, actor, "event_victim")
        self._fact(survivor, "victim_org", "Acme")
        self._entry(survivor, delta_summary="Attributed to APT29.")
        self._merge(loser, survivor)

        loaded = dossier.load(self.con, actor)

        self.assertEqual([f["fact_value"] for f in loaded.facts], ["Acme"])
        self.assertEqual(
            [e["delta_summary"] for e in loaded.timeline], ["Attributed to APT29."]
        )


class WhatAMergeAbsorbedTest(_DossierTest):
    """Rows written before a merge keep the absorbed id; the survivor must still show them."""

    def _absorbed_vendor(self):
        survivor = self._entity("vendor", "Fortinet")
        loser = self._entity("vendor", "Fortinet Systems")
        event_id = self._event()
        self._fact(event_id, "affected_vendor", "Fortinet")
        self._rel(event_id, loser, "event_affects_vendor")
        self._alias(loser, "FortiNet BV")
        self._mention(loser, self._article("a1"))
        self._merge(loser, survivor)

        return survivor, loser, event_id

    def test_the_survivor_keeps_the_aliases_of_what_it_absorbed(self):
        survivor, _, _ = self._absorbed_vendor()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual([a["alias"] for a in loaded.aliases], ["FortiNet BV"])

    def test_the_survivor_keeps_the_edges_of_what_it_absorbed(self):
        survivor, _, event_id = self._absorbed_vendor()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual(
            [(r["rel_type"], r["other_id"]) for r in loaded.relationships],
            [("event_affects_vendor", event_id)],
        )

    def test_the_survivor_keeps_the_linked_events_of_what_it_absorbed(self):
        survivor, _, _ = self._absorbed_vendor()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual([f["fact_value"] for f in loaded.facts], ["Fortinet"])

    def test_the_survivor_keeps_the_citations_of_what_it_absorbed(self):
        survivor, _, _ = self._absorbed_vendor()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual([c["article_id"] for c in loaded.citations], ["a1"])

    def test_asking_the_absorbed_id_reads_the_same_dossier(self):
        survivor, loser, _ = self._absorbed_vendor()

        self.assertEqual(
            dossier.load(self.con, loser), dossier.load(self.con, survivor)
        )

    def test_an_attribute_the_survivor_lacks_is_taken_from_what_it_absorbed(self):
        survivor = self._entity("vendor", "Fortinet")
        loser = self._entity("vendor", "Fortinet Systems")
        self._insert("vendors", {"entity_id": survivor, "country": "US"})
        self._insert("vendors", {"entity_id": loser, "sector": "networking"})
        self._merge(loser, survivor)

        attributes = dossier.load(self.con, survivor).attributes

        self.assertEqual(attributes["country"], "US")
        self.assertEqual(attributes["sector"], "networking")

    def test_the_survivors_own_attribute_wins(self):
        survivor = self._entity("vendor", "Fortinet")
        loser = self._entity("vendor", "Fortinet Systems")
        self._insert("vendors", {"entity_id": survivor, "sector": "security"})
        self._insert("vendors", {"entity_id": loser, "sector": "networking"})
        self._merge(loser, survivor)

        self.assertEqual(
            dossier.load(self.con, survivor).attributes["sector"], "security"
        )

    def test_an_entity_with_no_subtype_row_still_has_no_attributes(self):
        survivor = self._entity("vendor", "Fortinet")
        loser = self._entity("vendor", "Fortinet Systems")
        self._merge(loser, survivor)

        self.assertEqual(dossier.load(self.con, survivor).attributes, {})

    def _absorbed_event(self):
        survivor = self._event("FortiOS SSL-VPN flaw")
        loser = self._event("FortiOS VPN bug")
        self._fact(survivor, "patch_status", "patch_available")
        self._fact(loser, "exploitation_status", "exploited_in_wild")
        self._entry(survivor, article_id=self._article("a1"))
        self._entry(loser, article_id=self._article("a2"))
        self._action(loser, fingerprint="fp2")
        self._merge(loser, survivor)

        return survivor, loser

    def test_the_survivor_keeps_the_timeline_of_the_event_it_absorbed(self):
        survivor, _ = self._absorbed_event()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual(
            sorted(entry["article_id"] for entry in loaded.timeline), ["a1", "a2"]
        )

    def test_the_survivor_keeps_the_facts_of_the_event_it_absorbed(self):
        survivor, _ = self._absorbed_event()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual(
            sorted(fact["fact_key"] for fact in loaded.facts),
            ["exploitation_status", "patch_status"],
        )

    def test_the_survivor_keeps_the_citations_of_the_event_it_absorbed(self):
        survivor, _ = self._absorbed_event()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual(
            sorted(c["article_id"] for c in loaded.citations), ["a1", "a2"]
        )

    def test_the_survivor_keeps_the_actions_of_the_event_it_absorbed(self):
        survivor, _ = self._absorbed_event()

        loaded = dossier.load(self.con, survivor)

        self.assertEqual([a["fingerprint"] for a in loaded.actions], ["fp2"])


class LedgerWinsOverSubtypeColumnsTest(_DossierTest):
    """A dossier must not state a property twice with two different answers."""

    def _vuln_with_a_contradicting_ledger(self, **columns):
        entity_id = self._entity("vulnerability", "CVE-2026-1234")
        fields = {"entity_id": entity_id, "cve_id": "CVE-2026-1234"}
        fields.update(columns)
        self._insert("vulnerabilities", fields)
        event_id = self._event()
        self._rel(event_id, entity_id, "event_involves_vuln")
        self._fact(event_id, "exploitation_status", "exploited_in_wild")

        return entity_id

    def test_a_column_the_ledger_also_answers_is_not_shown(self):
        entity_id = self._vuln_with_a_contradicting_ledger()

        loaded = dossier.load(self.con, entity_id)

        self.assertNotIn("exploitation_status", loaded.attributes)
        self.assertEqual([f["fact_value"] for f in loaded.facts], ["exploited_in_wild"])

    def test_a_column_the_ledger_is_silent_about_is_still_shown(self):
        entity_id = self._vuln_with_a_contradicting_ledger(patch_status="eol")

        attributes = dossier.load(self.con, entity_id).attributes

        self.assertEqual(attributes["patch_status"], "eol")
        self.assertEqual(attributes["cve_id"], "CVE-2026-1234")

    def test_a_ledger_value_beats_a_column_that_was_actually_set(self):
        entity_id = self._vuln_with_a_contradicting_ledger(
            exploitation_status="theoretical"
        )

        self.assertNotIn(
            "exploitation_status", dossier.load(self.con, entity_id).attributes
        )

    def test_an_event_keeps_every_column_it_has(self):
        event_id = self._event()
        self._fact(event_id, "exploitation_status", "exploited_in_wild")

        attributes = dossier.load(self.con, event_id).attributes

        self.assertEqual(attributes["kind"], "vulnerability")
        self.assertEqual(attributes["severity"], "high")


class LinkedEventsTest(_DossierTest):

    def test_the_actions_of_a_linked_event_reach_the_entity(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event()
        self._rel(event_id, actor, "event_attributed_to")
        self._action(event_id)

        self.assertEqual(len(dossier.load(self.con, actor).actions), 1)


class _Usage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _Block:
    def __init__(self, text):
        self.text = text


class _Message:
    def __init__(self, text, input_tokens=11, output_tokens=7):
        self.content = [_Block(text)]
        self.usage = _Usage(input_tokens, output_tokens)


class _Messages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.outcomes:
            raise AssertionError("unexpected extra API call")

        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome

        return _Message(outcome)


class _Client:
    """Stands in for anthropic.Anthropic; every call goes through the real llm."""

    def __init__(self, *outcomes):
        self.messages = _Messages(outcomes)

    @property
    def calls(self):
        return self.messages.calls


def _refusal() -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request)

    return anthropic.APIStatusError("boom", response=response, body=None)


def _facts(*triples) -> list[dict]:
    return [
        {"fact_key": key, "fact_value": value, "numeric_value": numeric}
        for key, value, numeric in triples
    ]


class FactsHashTest(unittest.TestCase):

    def test_the_same_facts_in_another_row_order_hash_the_same(self):
        one = _facts(
            ("patch_status", "patch_available", None), ("victim_org", "Acme", None)
        )
        other = list(reversed(one))

        self.assertEqual(dossier.facts_hash(one), dossier.facts_hash(other))

    def test_a_changed_value_changes_the_hash(self):
        before = _facts(("patch_status", "no_patch", None))
        after = _facts(("patch_status", "patch_available", None))

        self.assertNotEqual(dossier.facts_hash(before), dossier.facts_hash(after))

    def test_a_changed_key_changes_the_hash(self):
        before = _facts(("victim_org", "Acme", None))
        after = _facts(("affected_vendor", "Acme", None))

        self.assertNotEqual(dossier.facts_hash(before), dossier.facts_hash(after))

    def test_a_changed_number_changes_the_hash(self):
        before = _facts(("cvss_base", "9.8", 9.8))
        after = _facts(("cvss_base", "9.8", 7.5))

        self.assertNotEqual(dossier.facts_hash(before), dossier.facts_hash(after))

    def test_an_added_fact_changes_the_hash(self):
        before = _facts(("victim_org", "Acme", None))
        after = _facts(("victim_org", "Acme", None), ("victim_org", "Globex", None))

        self.assertNotEqual(dossier.facts_hash(before), dossier.facts_hash(after))

    def test_the_same_fact_asserted_by_two_events_is_counted_once(self):
        once = _facts(("victim_org", "Acme", None))
        twice = _facts(("victim_org", "Acme", None), ("victim_org", "Acme", None))

        self.assertEqual(dossier.facts_hash(once), dossier.facts_hash(twice))

    def test_an_empty_fact_set_hashes_stably_and_differently(self):
        empty = dossier.facts_hash([])

        self.assertEqual(empty, dossier.facts_hash([]))
        self.assertNotEqual(
            empty, dossier.facts_hash(_facts(("victim_org", "Acme", None)))
        )


class RefreshNarrativeTest(_DossierTest):

    def _linked_event(self):
        event_id = self._event()
        self._fact(event_id, "victim_org", "Acme")

        return event_id

    def _stored(self, entity_id):
        row = self.con.execute(
            "SELECT narrative, narrative_facts_hash FROM entities WHERE entity_id = ?",
            (entity_id,),
        ).fetchone()

        return row["narrative"], row["narrative_facts_hash"]

    def test_a_changed_fact_set_writes_a_narrative_and_its_hash(self):
        event_id = self._linked_event()
        client = _Client("Acme was breached; no patch has shipped.")

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), True)

        narrative, digest = self._stored(event_id)
        self.assertEqual(narrative, "Acme was breached; no patch has shipped.")
        self.assertEqual(
            digest, dossier.facts_hash(dossier.load(self.con, event_id).facts)
        )

    def test_an_unchanged_fact_set_costs_no_api_call(self):
        event_id = self._linked_event()
        digest = dossier.facts_hash(dossier.load(self.con, event_id).facts)
        self.con.execute(
            "UPDATE entities SET narrative = ?, narrative_facts_hash = ?"
            " WHERE entity_id = ?",
            ("Already understood.", digest, event_id),
        )
        self.con.commit()
        client = _Client()

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), False)

        self.assertEqual(client.calls, [])
        self.assertEqual(self._stored(event_id), ("Already understood.", digest))

    def test_a_second_run_over_an_unchanged_dossier_costs_no_api_call(self):
        event_id = self._linked_event()
        client = _Client("Acme was breached.")

        dossier.refresh_narrative(self.con, client, event_id)

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), False)
        self.assertEqual(len(client.calls), 1)

    def test_a_new_fact_regenerates_the_narrative(self):
        event_id = self._linked_event()
        client = _Client("Acme was breached.", "Globex was breached too.")
        dossier.refresh_narrative(self.con, client, event_id)
        self._fact(event_id, "victim_org", "Globex")

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), True)
        self.assertEqual(self._stored(event_id)[0], "Globex was breached too.")

    def test_a_failed_call_leaves_the_stored_narrative_and_hash_untouched(self):
        event_id = self._linked_event()
        self.con.execute(
            "UPDATE entities SET narrative = ?, narrative_facts_hash = ?"
            " WHERE entity_id = ?",
            ("Stale but true.", "stale-hash", event_id),
        )
        self.con.commit()
        client = _Client(_refusal())

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), False)

        self.assertEqual(self._stored(event_id), ("Stale but true.", "stale-hash"))

    def test_an_empty_answer_is_treated_as_a_failed_call(self):
        event_id = self._linked_event()
        client = _Client("   ")

        self.assertIs(dossier.refresh_narrative(self.con, client, event_id), False)

        self.assertEqual(self._stored(event_id), (None, None))

    def test_the_narrative_is_stored_without_surrounding_whitespace(self):
        event_id = self._linked_event()
        client = _Client("\n  Acme was breached.\n")

        dossier.refresh_narrative(self.con, client, event_id)

        self.assertEqual(self._stored(event_id)[0], "Acme was breached.")

    def test_the_prompt_carries_the_facts_in_force(self):
        event_id = self._linked_event()
        client = _Client("Understood.")

        dossier.refresh_narrative(self.con, client, event_id)

        prompt = client.calls[0]["messages"][0]["content"]
        self.assertIn("victim_org", prompt)
        self.assertIn("Acme", prompt)

    def test_the_prompt_never_carries_article_text_or_the_full_timeline(self):
        event_id = self._event()
        article_id = self._article(
            "a1", body="SECRET BODY TEXT", snippet="SNIPPET TEXT"
        )
        self._fact(event_id, "victim_org", "Acme", first_article_id=article_id)

        for index in range(dossier.PROMPT_TIMELINE_ENTRIES + 3):
            self._entry(
                event_id,
                occurred_at=(NOW - timedelta(days=index)).isoformat(),
                delta_summary=f"development {index}",
            )

        client = _Client("Understood.")
        dossier.refresh_narrative(self.con, client, event_id)

        prompt = client.calls[0]["messages"][0]["content"]
        self.assertNotIn("SECRET BODY TEXT", prompt)
        self.assertNotIn("SNIPPET TEXT", prompt)
        self.assertIn("development 0", prompt)
        self.assertNotIn(f"development {dossier.PROMPT_TIMELINE_ENTRIES}", prompt)

    def test_the_narrative_is_written_by_the_prose_model_by_default(self):
        event_id = self._linked_event()
        client = _Client("Understood.")

        dossier.refresh_narrative(self.con, client, event_id)

        self.assertEqual(client.calls[0]["model"], llm.OPUS)

    def test_the_model_can_be_overridden(self):
        event_id = self._linked_event()
        client = _Client("Understood.")

        dossier.refresh_narrative(self.con, client, event_id, model=llm.SONNET)

        self.assertEqual(client.calls[0]["model"], llm.SONNET)

    def test_the_call_is_counted_against_the_runs_usage(self):
        event_id = self._linked_event()
        usage = llm.UsageTracker()

        dossier.refresh_narrative(
            self.con, _Client("Understood."), event_id, usage=usage
        )

        self.assertEqual(usage.total.calls, 1)
        self.assertEqual(usage.total.input_tokens, 11)

    def test_refreshing_a_merged_entity_writes_to_the_survivor(self):
        survivor = self._entity("actor", "Cozy Bear")
        loser = self._entity("actor", "APT29")
        self._merge(loser, survivor)

        dossier.refresh_narrative(self.con, _Client("Understood."), loser)

        self.assertEqual(self._stored(survivor)[0], "Understood.")
        self.assertIsNone(self._stored(loser)[0])

    def test_an_unknown_entity_raises(self):
        with self.assertRaises(LookupError):
            dossier.refresh_narrative(self.con, _Client(), 404)

    def test_a_written_narrative_survives_the_process_that_wrote_it(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = f"{directory.name}/durable.db"
        writer = store.connect(path)
        self.addCleanup(writer.close)
        store.migrate(writer)
        writer.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('actor', 'APT29', 'apt29', ?, ?)",
            (ISO, ISO),
        )
        writer.commit()
        entity_id = writer.execute("SELECT entity_id FROM entities").fetchone()[0]

        dossier.refresh_narrative(writer, _Client("Understood."), entity_id)

        reader = store.connect(path)
        self.addCleanup(reader.close)
        stored = reader.execute(
            "SELECT narrative FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()[0]

        self.assertEqual(stored, "Understood.")


class _RenderTest(_DossierTest):

    def _rich(self):
        actor = self._entity(
            "actor",
            "APT29",
            status="confirmed",
            narrative="A Russian state actor with a standing interest in edge devices.",
            narrative_facts_hash="stored-hash",
        )
        self.con.execute(
            "INSERT INTO actors (entity_id, actor_type, attributed_country)"
            " VALUES (?, ?, ?)",
            (actor, "apt", "RU"),
        )
        self.con.commit()
        self._alias(actor, "Cozy Bear", provenance="config", status="confirmed")
        event_id = self._event(title="Fortinet SSL-VPN exploitation")
        self._rel(event_id, actor, "event_attributed_to")
        article_id = self._article("a1", title="Fortinet patches SSL-VPN flaw")
        self._fact(
            event_id,
            "exploitation_status",
            "exploited_in_wild",
            numeric_value=None,
            first_article_id=article_id,
            evidence="actively exploited",
        )
        self._entry(
            event_id, article_id=article_id, delta_summary="Fortinet shipped 7.4.7."
        )
        self._action(event_id, text="Apply FortiOS 7.4.7 or later")

        return dossier.load(self.con, actor)

    def _entries(self, event_id, count):
        self.con.executemany(
            "INSERT INTO event_timeline (event_id, occurred_at, development_type,"
            " materiality, delta_summary, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    event_id,
                    (NOW - timedelta(days=index)).isoformat(),
                    "minor_update",
                    "material",
                    f"development {index:03d}",
                    ISO,
                )
                for index in range(count)
            ],
        )
        self.con.commit()


class RenderTest(_RenderTest):

    def test_json_round_trips_through_json_loads(self):
        loaded = json.loads(dossier.render(self._rich(), "json"))

        self.assertEqual(loaded["canonical_name"], "APT29")
        self.assertEqual(loaded["entity_type"], "actor")
        self.assertIs(loaded["is_generic"], False)
        self.assertEqual(loaded["facts"][0]["fact_value"], "exploited_in_wild")
        self.assertEqual(
            loaded["citations"][0]["title"], "Fortinet patches SSL-VPN flaw"
        )

    def test_json_carries_every_field_the_dossier_assembles(self):
        loaded = json.loads(dossier.render(self._rich(), "json"))

        for field in dossier.Dossier.__dataclass_fields__:
            self.assertIn(field, loaded)

    def test_json_is_indented_for_reading(self):
        self.assertIn("\n  ", dossier.render(self._rich(), "json"))

    def test_text_shows_the_identity_the_narrative_and_every_section(self):
        rendered = dossier.render(self._rich(), "text")

        self.assertIn("APT29", rendered)
        self.assertIn("actor", rendered)
        self.assertIn("confirmed", rendered)
        self.assertIn("Cozy Bear", rendered)
        self.assertIn("attributed_country", rendered)
        self.assertIn("standing interest in edge devices", rendered)
        self.assertIn("exploitation_status", rendered)
        self.assertIn("exploited_in_wild", rendered)
        self.assertIn("event_attributed_to", rendered)
        self.assertIn("Fortinet SSL-VPN exploitation", rendered)
        self.assertIn("Fortinet shipped 7.4.7.", rendered)
        self.assertIn("https://example.com/a1", rendered)
        self.assertIn("Apply FortiOS 7.4.7 or later", rendered)

    def test_text_names_the_article_behind_a_fact(self):
        self.assertIn("a1", dossier.render(self._rich(), "text"))

    def test_markdown_carries_the_same_content_under_headings(self):
        rendered = dossier.render(self._rich(), "md")

        self.assertIn("# APT29", rendered)
        self.assertIn("## Facts", rendered)
        self.assertIn("## Timeline", rendered)
        self.assertIn("## Citations", rendered)
        self.assertIn("- ", rendered)
        self.assertIn("exploited_in_wild", rendered)
        self.assertIn("Apply FortiOS 7.4.7 or later", rendered)

    def test_an_unknown_format_names_the_offending_value(self):
        with self.assertRaises(ValueError) as caught:
            dossier.render(self._rich(), "yaml")

        self.assertIn("yaml", str(caught.exception))

    def test_an_empty_dossier_renders_in_every_format(self):
        entity_id = self._entity("vendor", "Acme")
        empty = dossier.load(self.con, entity_id)

        for fmt in ("text", "md", "json"):
            with self.subTest(fmt=fmt):
                rendered = dossier.render(empty, fmt)

                self.assertIn("Acme", rendered)

    def test_a_section_with_nothing_in_it_still_reports_its_count(self):
        entity_id = self._entity("vendor", "Acme")
        rendered = dossier.render(dossier.load(self.con, entity_id), "text")

        self.assertIn("facts (0)", rendered)
        self.assertIn("actions (0)", rendered)

    def test_a_generic_entity_is_marked_as_one(self):
        entity_id = self._entity("vendor", "Microsoft", is_generic=1)
        rendered = dossier.render(dossier.load(self.con, entity_id), "text")

        self.assertIn("generic", rendered)

    def test_an_entity_that_is_not_generic_is_not_marked_as_one(self):
        entity_id = self._entity("vendor", "Fortinet")
        rendered = dossier.render(dossier.load(self.con, entity_id), "text")

        self.assertNotIn("generic", rendered)

    def test_an_attribute_the_knowledge_base_does_not_hold_is_not_rendered(self):
        entity_id = self._entity("vendor", "Fortinet")
        self.con.execute(
            "INSERT INTO vendors (entity_id, sector) VALUES (?, ?)",
            (entity_id, "technology"),
        )
        self.con.commit()

        rendered = dossier.render(dossier.load(self.con, entity_id), "text")

        self.assertIn("sector = technology", rendered)
        self.assertNotIn("country", rendered)

    def test_an_inbound_relationship_is_rendered_as_one(self):
        actor = self._entity("actor", "APT29")
        event_id = self._event(title="Fortinet breach")
        self._rel(event_id, actor, "event_attributed_to")

        rendered = dossier.render(dossier.load(self.con, actor), "text")

        self.assertIn("<- event_attributed_to Fortinet breach", rendered)

    def test_an_outbound_relationship_is_rendered_as_one(self):
        actor = self._entity("actor", "APT29")
        vuln = self._entity("vulnerability", "CVE-2026-1234")
        self._rel(actor, vuln, "actor_uses_vuln")

        rendered = dossier.render(dossier.load(self.con, actor), "text")

        self.assertIn("-> actor_uses_vuln CVE-2026-1234", rendered)

    def test_a_fact_with_no_article_and_no_evidence_renders_as_the_bare_claim(self):
        event_id = self._event(title="Fortinet breach")
        self._fact(event_id, "victim_org", "Acme")

        rendered = dossier.render(dossier.load(self.con, event_id), "text")

        self.assertIn("victim_org = Acme (Fortinet breach)", rendered)
        self.assertNotIn("[", rendered)
        self.assertNotIn('"', rendered)

    def test_a_fact_is_rendered_with_the_span_that_proved_it(self):
        event_id = self._event(title="Fortinet breach")
        article_id = self._article("a1", title="Acme confirms intrusion")
        self._fact(
            event_id,
            "victim_org",
            "Acme",
            first_article_id=article_id,
            evidence="Acme BV confirmed the breach",
        )

        rendered = dossier.render(dossier.load(self.con, event_id), "text")

        self.assertIn(
            'victim_org = Acme — "Acme BV confirmed the breach"'
            " [a1 Acme confirms intrusion] (Fortinet breach)",
            rendered,
        )

    def test_a_fact_without_a_span_is_not_quoted_at_all(self):
        event_id = self._event(title="Fortinet breach")
        article_id = self._article("a1", title="Acme confirms intrusion")
        self._fact(event_id, "victim_org", "Acme", first_article_id=article_id)

        rendered = dossier.render(dossier.load(self.con, event_id), "text")

        self.assertIn(
            "victim_org = Acme [a1 Acme confirms intrusion] (Fortinet breach)", rendered
        )
        self.assertNotIn("—", rendered.split("facts (1):")[1].split("\n")[1])

    def test_the_event_title_never_stands_in_for_a_missing_span(self):
        event_id = self._event(title="Fortinet breach")
        self._fact(event_id, "victim_org", "Acme")

        rendered = dossier.render(dossier.load(self.con, event_id), "text")

        self.assertNotIn("— Fortinet breach", rendered)

    def test_a_span_is_quoted_in_markdown_too(self):
        event_id = self._event(title="Fortinet breach")
        self._fact(
            event_id, "victim_org", "Acme", evidence="Acme BV confirmed the breach"
        )

        rendered = dossier.render(dossier.load(self.con, event_id), "md")

        self.assertIn('- victim_org = Acme — "Acme BV confirmed the breach"', rendered)

    def test_facts_on_different_events_still_name_the_event_each_belongs_to(self):
        actor = self._entity("actor", "APT29")
        first = self._event(title="Fortinet breach")
        second = self._event(title="Citrix breach")
        self._rel(first, actor, "event_attributed_to")
        self._rel(second, actor, "event_attributed_to")
        self._fact(first, "victim_org", "Acme", evidence="Acme BV was breached")
        self._fact(second, "victim_org", "Globex", evidence="Globex NV was breached")

        rendered = dossier.render(dossier.load(self.con, actor), "text")

        self.assertIn(
            'victim_org = Acme — "Acme BV was breached" (Fortinet breach)', rendered
        )
        self.assertIn(
            'victim_org = Globex — "Globex NV was breached" (Citrix breach)', rendered
        )

    def test_an_untitled_article_is_cited_by_its_id_alone(self):
        event_id = self._event()
        self._article("a1", title="")
        self._entry(event_id, article_id="a1")

        rendered = dossier.render(dossier.load(self.con, event_id), "text")

        self.assertIn("[a1]", rendered)
        self.assertNotIn("[a1 ]", rendered)

    def test_a_dossier_without_a_narrative_says_so(self):
        entity_id = self._entity("vendor", "Acme")
        rendered = dossier.render(dossier.load(self.con, entity_id), "text")

        self.assertIn("no narrative", rendered)


class PromptBlockTest(_RenderTest):

    def test_the_block_names_the_entity_its_type_and_its_status(self):
        block = dossier.prompt_block(self._rich())

        self.assertIn("APT29", block)
        self.assertIn("actor", block)
        self.assertIn("confirmed", block)

    def test_the_block_carries_the_facts_in_force(self):
        block = dossier.prompt_block(self._rich())

        self.assertIn("exploitation_status = exploited_in_wild", block)

    def test_a_numeric_fact_carries_its_number_alongside_the_claim(self):
        event_id = self._event()
        self._fact(event_id, "record_count", "tens of thousands", numeric_value=40000.0)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertIn("tens of thousands", block)
        self.assertIn("40000", block)

    def test_a_long_timeline_yields_only_its_newest_entries(self):
        event_id = self._event()
        self._entries(event_id, 500)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertIn("development 000", block)
        self.assertIn("development 004", block)
        self.assertNotIn("development 005", block)

    def test_a_five_hundred_entry_timeline_stays_a_small_block(self):
        event_id = self._event()
        self._entries(event_id, 500)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertLess(len(block), 1000)

    def test_the_block_says_how_many_entries_it_left_out(self):
        event_id = self._event()
        self._entries(event_id, 12)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertIn("+7", block)

    def test_the_timeline_bound_is_adjustable(self):
        event_id = self._event()
        self._entries(event_id, 10)

        block = dossier.prompt_block(dossier.load(self.con, event_id), max_timeline=2)

        self.assertIn("development 001", block)
        self.assertNotIn("development 002", block)

    def test_the_fact_bound_is_honoured(self):
        event_id = self._event()
        for index in range(6):
            self._fact(event_id, "victim_org", f"victim {index}")

        block = dossier.prompt_block(dossier.load(self.con, event_id), max_facts=2)

        self.assertIn("victim 0", block)
        self.assertNotIn("victim 2", block)
        self.assertIn("+4", block)

    def test_a_timeline_that_exactly_fills_the_bound_leaves_nothing_out(self):
        event_id = self._event()
        self._entries(event_id, dossier.PROMPT_TIMELINE_ENTRIES)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertNotIn("further", block)

    def test_the_default_fact_bound_applies_without_being_asked_for(self):
        event_id = self._event()
        for index in range(dossier.PROMPT_FACT_LIMIT + 1):
            self._fact(event_id, "victim_org", f"victim {index:03d}")

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertIn("(+1 further facts not shown)", block)

    def test_a_summary_that_exactly_fills_the_bound_is_not_clipped(self):
        event_id = self._event()
        self._entry(event_id, delta_summary="x" * dossier.PROMPT_SUMMARY_CHARS)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertNotIn("…", block)

    def test_an_overlong_summary_is_clipped(self):
        event_id = self._event()
        self._entry(event_id, delta_summary="x" * 400)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertNotIn("x" * (dossier.PROMPT_SUMMARY_CHARS + 1), block)
        self.assertIn("…", block)

    def test_an_empty_dossier_still_produces_a_usable_block(self):
        entity_id = self._entity("vendor", "Acme")

        block = dossier.prompt_block(dossier.load(self.con, entity_id))

        self.assertIn("Acme", block)
        self.assertIn("none recorded", block)

    def test_the_block_never_carries_an_articles_snippet_or_body(self):
        event_id = self._event()
        article_id = self._article("a1", snippet="SNIPPET TEXT", body="BODY TEXT")
        self._entry(event_id, article_id=article_id)
        self._fact(event_id, first_article_id=article_id)

        block = dossier.prompt_block(dossier.load(self.con, event_id))

        self.assertNotIn("SNIPPET TEXT", block)
        self.assertNotIn("BODY TEXT", block)


if __name__ == "__main__":
    unittest.main()
