"""Tests for entities.py — the deterministic entity resolution ladder."""

import json
import unittest
from datetime import datetime, timedelta, timezone

import entities
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)


class _EntitiesTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        self.run_id = store.start_run(self.con, NOW)

    def _article(self, article_id="a1", source="Dark Reading", title="A flaw", now=NOW):
        store.upsert_article(
            self.con,
            {
                "id": article_id,
                "url": f"https://example.com/{article_id}",
                "title": title,
                "source": source,
                "snippet": "snippet",
            },
            self.run_id,
            now,
        )

        return article_id

    def _resolve(self, name, entity_type="vendor", article_id=None, **kwargs):
        if article_id is None:
            article_id = self._article()

        return entities.resolve(
            self.con,
            name=name,
            entity_type=entity_type,
            article_id=article_id,
            run_id=self.run_id,
            now=NOW,
            **kwargs,
        )

    def _row(self, entity_id):
        return self.con.execute(
            "SELECT * FROM entities WHERE entity_id = ?", (entity_id,)
        ).fetchone()

    def _decisions(self):
        return self.con.execute(
            "SELECT * FROM decision_log ORDER BY decision_id"
        ).fetchall()

    def _merge(self, loser, winner):
        self.con.execute(
            "UPDATE entities SET merged_into = ?, merged_at = ?, status = 'merged'"
            " WHERE entity_id = ?",
            (winner, NOW.isoformat(), loser),
        )
        self.con.commit()

    def _mention(self, entity_id, article_id, role="mentions"):
        entities.record_mention(
            self.con,
            article_id=article_id,
            entity_id=entity_id,
            role=role,
            mention_text="Acme",
            evidence="Acme said so",
            confidence=0.9,
            method="llm",
            run_id=self.run_id,
            now=NOW,
        )


class ResolveLadderTest(_EntitiesTest):

    def test_a_cve_creates_a_vulnerability_with_its_subtype_row(self):
        result = self._resolve("CVE-2024-1234", "vulnerability")

        self.assertTrue(result.created)
        self.assertEqual("created", result.method)

        row = self._row(result.entity_id)
        self.assertEqual("CVE-2024-1234", row["canonical_name"])
        self.assertEqual("provisional", row["status"])

        cve_id = self.con.execute(
            "SELECT cve_id FROM vulnerabilities WHERE entity_id = ?",
            (result.entity_id,),
        ).fetchone()[0]
        self.assertEqual("CVE-2024-1234", cve_id)

    def test_a_cve_differing_only_in_case_resolves_to_the_same_entity(self):
        first = self._resolve("CVE-2024-1234", "vulnerability")
        second = self._resolve("cve-2024-1234", "vulnerability")

        self.assertEqual(first.entity_id, second.entity_id)
        self.assertEqual("regex_cve", second.method)
        self.assertFalse(second.created)

    def test_a_cve_embedded_in_a_longer_mention_is_still_matched(self):
        first = self._resolve("CVE-2024-1234", "vulnerability")
        second = self._resolve("the FortiOS bug CVE-2024-1234", "vulnerability")

        self.assertEqual(first.entity_id, second.entity_id)
        self.assertEqual("regex_cve", second.method)

    def test_only_a_vulnerability_is_identified_by_an_embedded_cve(self):
        result = self._resolve("FortiOS 7.4.6 (CVE-2024-1234)", "product")

        row = self._row(result.entity_id)
        self.assertEqual("FortiOS 7.4.6 (CVE-2024-1234)", row["canonical_name"])
        self.assertEqual("fortios 7 4 6 cve 2024 1234", row["name_norm"])
        self.assertEqual(
            [],
            self.con.execute("SELECT entity_id FROM vulnerabilities").fetchall(),
        )

    def test_a_vulnerability_without_a_cve_falls_through_to_the_name(self):
        first = self._resolve("Log4Shell", "vulnerability")
        second = self._resolve("log4shell", "vulnerability")

        self.assertEqual(first.entity_id, second.entity_id)
        self.assertEqual("name_exact", second.method)

    def test_a_confirmed_alias_resolves_before_the_name(self):
        actor = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=actor.entity_id,
            alias="APT29",
            provenance="config",
            now=NOW,
        )
        entities.confirm_alias(self.con, alias_id, NOW)

        result = self._resolve("APT29", "actor")

        self.assertEqual(actor.entity_id, result.entity_id)
        self.assertEqual("alias_exact", result.method)

    def test_a_provisional_alias_does_not_resolve(self):
        actor = self._resolve("Cozy Bear", "actor")
        entities.add_alias(
            self.con,
            entity_id=actor.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )

        result = self._resolve("APT29", "actor")

        self.assertNotEqual(actor.entity_id, result.entity_id)
        self.assertTrue(result.created)

    def test_an_alias_confirmed_for_another_type_does_not_resolve(self):
        vendor = self._resolve("Acme", "vendor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=vendor.entity_id,
            alias="Widget",
            provenance="llm",
            now=NOW,
        )
        entities.confirm_alias(self.con, alias_id, NOW)

        result = self._resolve("Widget", "product")

        self.assertNotEqual(vendor.entity_id, result.entity_id)
        self.assertTrue(result.created)

    def test_the_normalised_name_matches_a_legal_suffix_variant(self):
        first = self._resolve("Fortinet, Inc.", "vendor")
        second = self._resolve("fortinet", "vendor")

        self.assertEqual(first.entity_id, second.entity_id)
        self.assertEqual("name_exact", second.method)
        self.assertEqual("fortinet", self._row(first.entity_id)["name_norm"])

    def test_the_same_name_under_two_types_is_two_entities(self):
        vendor = self._resolve("Apple", "vendor")
        product = self._resolve("Apple", "product")

        self.assertNotEqual(vendor.entity_id, product.entity_id)
        self.assertEqual("apple", self._row(product.entity_id)["name_norm"])

    def test_a_product_is_disambiguated_by_its_vendor(self):
        microsoft = self._resolve("Microsoft", "vendor")
        acme = self._resolve("Acme", "vendor")

        mine = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        theirs = self._resolve("Access", "product", vendor_id=acme.entity_id)

        self.assertNotEqual(mine.entity_id, theirs.entity_id)

        again = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        self.assertEqual(mine.entity_id, again.entity_id)
        self.assertEqual("product_by_vendor", again.method)

        vendor_id = self.con.execute(
            "SELECT vendor_id FROM products WHERE entity_id = ?", (mine.entity_id,)
        ).fetchone()[0]
        self.assertEqual(microsoft.entity_id, vendor_id)

    def test_a_product_named_for_its_vendor_is_not_doubly_qualified(self):
        microsoft = self._resolve("Microsoft", "vendor")
        short = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        long = self._resolve(
            "Microsoft Access", "product", vendor_id=microsoft.entity_id
        )

        self.assertEqual(short.entity_id, long.entity_id)
        self.assertEqual("microsoft access", self._row(short.entity_id)["name_norm"])

    def test_a_product_named_exactly_for_its_vendor_keeps_the_plain_key(self):
        vendor = self._resolve("Fortinet", "vendor")
        product = self._resolve("Fortinet", "product", vendor_id=vendor.entity_id)

        self.assertEqual("fortinet", self._row(product.entity_id)["name_norm"])

    def test_a_product_without_a_vendor_uses_the_plain_name(self):
        loose = self._resolve("Access", "product")

        self.assertEqual("access", self._row(loose.entity_id)["name_norm"])
        self.assertIsNone(
            self.con.execute(
                "SELECT vendor_id FROM products WHERE entity_id = ?",
                (loose.entity_id,),
            ).fetchone()[0]
        )

    def test_the_vendor_argument_must_name_a_vendor(self):
        actor = self._resolve("Cozy Bear", "actor")

        with self.assertRaises(entities.EntityError):
            self._resolve("Access", "product", vendor_id=actor.entity_id)

    def test_an_unknown_vendor_id_is_refused(self):
        with self.assertRaises(LookupError):
            self._resolve("Access", "product", vendor_id=9999)

    def test_a_merged_entity_resolves_to_its_survivor(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        self._merge(loser.entity_id, winner.entity_id)

        result = self._resolve("Acme", "vendor")

        self.assertEqual(winner.entity_id, result.entity_id)
        self.assertEqual("name_exact", result.method)

    def test_a_merged_alias_target_resolves_to_its_survivor(self):
        loser = self._resolve("Cozy Bear", "actor")
        winner = self._resolve("Nobelium", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=loser.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )
        entities.confirm_alias(self.con, alias_id, NOW)
        self._merge(loser.entity_id, winner.entity_id)

        result = self._resolve("APT29", "actor")

        self.assertEqual(winner.entity_id, result.entity_id)
        self.assertEqual("alias_exact", result.method)

    def test_a_merged_cve_resolves_to_its_survivor(self):
        loser = self._resolve("CVE-2024-1234", "vulnerability")
        winner = self._resolve("CVE-2024-9999", "vulnerability")
        self._merge(loser.entity_id, winner.entity_id)

        result = self._resolve("CVE-2024-1234", "vulnerability")

        self.assertEqual(winner.entity_id, result.entity_id)

    def test_a_generic_name_is_flagged_when_it_is_created(self):
        result = self._resolve(
            "Microsoft", "vendor", generic_names=frozenset({"Microsoft, Inc."})
        )

        self.assertEqual(1, self._row(result.entity_id)["is_generic"])

    def test_a_name_outside_the_generic_list_is_not_flagged(self):
        result = self._resolve(
            "Fortinet", "vendor", generic_names=frozenset({"microsoft"})
        )

        self.assertEqual(0, self._row(result.entity_id)["is_generic"])

    def test_a_name_that_normalises_to_nothing_is_rejected(self):
        article_id = self._article()

        with self.assertRaises(entities.EmptyNameError):
            self._resolve("Corp", "vendor", article_id=article_id)

        self.assertEqual(
            [],
            self.con.execute("SELECT entity_id FROM entities").fetchall(),
        )

        logged = self._decisions()
        self.assertEqual(1, len(logged))
        self.assertEqual("reject", logged[0]["decision"])
        self.assertEqual("Corp", logged[0]["mention_text"])

    def test_events_are_not_created_here(self):
        with self.assertRaises(entities.EntityError):
            self._resolve("Some incident", "event")

    def test_an_unknown_entity_type_is_refused(self):
        with self.assertRaises(entities.EntityError):
            self._resolve("Acme", "spaceship")


class DecisionLogTest(_EntitiesTest):

    def test_a_creation_logs_exactly_one_new_decision(self):
        article_id = self._article("a1", source="Dark Reading")
        result = self._resolve("Fortinet", "vendor", article_id=article_id)

        logged = self._decisions()
        self.assertEqual(1, len(logged))
        row = logged[0]
        self.assertEqual("entity", row["scope"])
        self.assertEqual("new", row["decision"])
        self.assertEqual("created", row["method"])
        self.assertEqual(result.entity_id, row["created_id"])
        self.assertIsNone(row["chosen_id"])
        self.assertEqual("vendor", row["entity_type"])
        self.assertEqual("Fortinet", row["mention_text"])
        self.assertEqual(article_id, row["article_id"])
        self.assertEqual(self.run_id, row["run_id"])

    def test_a_match_logs_exactly_one_match_decision(self):
        first = self._resolve("Fortinet", "vendor")
        self._resolve("fortinet", "vendor")

        logged = self._decisions()
        self.assertEqual(2, len(logged))
        self.assertEqual("match", logged[1]["decision"])
        self.assertEqual("name_exact", logged[1]["method"])
        self.assertEqual(first.entity_id, logged[1]["chosen_id"])
        self.assertIsNone(logged[1]["created_id"])
        self.assertEqual(
            [{"entity_id": first.entity_id, "method": "name_exact"}],
            json.loads(logged[1]["candidates"]),
        )
        self.assertEqual([], json.loads(logged[0]["candidates"]))


class PromotionTest(_EntitiesTest):

    def test_two_distinct_sources_promote_a_provisional_entity(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="The Register"))

        self.assertTrue(entities.promote(self.con, entity.entity_id, NOW))
        self.assertEqual("confirmed", self._row(entity.entity_id)["status"])

    def test_one_source_twice_does_not_promote(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="Dark Reading"))

        self.assertFalse(entities.promote(self.con, entity.entity_id, NOW))
        self.assertEqual("provisional", self._row(entity.entity_id)["status"])

    def test_a_config_alias_promotes_on_sight(self):
        entity = self._resolve("Acme", "vendor")
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="Acme Corporation Global",
            provenance="config",
            now=NOW,
        )

        self.assertTrue(entities.promote(self.con, entity.entity_id, NOW))

    def test_an_llm_alias_does_not_promote(self):
        entity = self._resolve("Acme", "vendor")
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="Acme Corporation Global",
            provenance="llm",
            now=NOW,
        )

        self.assertFalse(entities.promote(self.con, entity.entity_id, NOW))

    def test_promoting_twice_reports_only_the_transition(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="The Register"))

        self.assertTrue(entities.promote(self.con, entity.entity_id, NOW))
        self.assertFalse(entities.promote(self.con, entity.entity_id, NOW))

    def test_promotion_stamps_the_moment_in_the_notes(self):
        entity = self._resolve("Acme", "vendor")
        self.con.execute(
            "UPDATE entities SET notes = 'seeded' WHERE entity_id = ?",
            (entity.entity_id,),
        )
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="The Register"))

        entities.promote(self.con, entity.entity_id, NOW)

        notes = self._row(entity.entity_id)["notes"]
        self.assertIn("seeded", notes)
        self.assertIn(NOW.isoformat(), notes)

    def test_a_rejected_entity_is_not_promoted(self):
        entity = self._resolve("Acme", "vendor")
        self.con.execute(
            "UPDATE entities SET status = 'rejected' WHERE entity_id = ?",
            (entity.entity_id,),
        )
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="The Register"))

        self.assertFalse(entities.promote(self.con, entity.entity_id, NOW))
        self.assertEqual("rejected", self._row(entity.entity_id)["status"])

    def test_promotion_follows_a_merged_entity(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        self._mention(winner.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(winner.entity_id, self._article("a2", source="The Register"))
        self._merge(loser.entity_id, winner.entity_id)

        self.assertTrue(entities.promote(self.con, loser.entity_id, NOW))
        self.assertEqual("confirmed", self._row(winner.entity_id)["status"])


class RecordMentionTest(_EntitiesTest):

    def test_a_rerun_is_idempotent(self):
        entity = self._resolve("Acme", "vendor")
        article_id = self._article("a1")

        self._mention(entity.entity_id, article_id)
        self._mention(entity.entity_id, article_id)

        rows = self.con.execute(
            "SELECT * FROM article_entities WHERE entity_id = ?", (entity.entity_id,)
        ).fetchall()
        self.assertEqual(1, len(rows))
        self.assertEqual(1, self._row(entity.entity_id)["mention_count"])
        self.assertEqual(1, self._row(entity.entity_id)["source_count"])

    def test_two_roles_in_one_article_are_two_mentions(self):
        entity = self._resolve("Acme", "vendor")
        article_id = self._article("a1")

        self._mention(entity.entity_id, article_id, role="affected_vendor")
        self._mention(entity.entity_id, article_id, role="advisory_issuer")

        self.assertEqual(2, self._row(entity.entity_id)["mention_count"])
        self.assertEqual(1, self._row(entity.entity_id)["source_count"])

    def test_distinct_sources_raise_the_source_count(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(entity.entity_id, self._article("a2", source="The Register"))
        self._mention(entity.entity_id, self._article("a3", source="The Register"))

        self.assertEqual(3, self._row(entity.entity_id)["mention_count"])
        self.assertEqual(2, self._row(entity.entity_id)["source_count"])

    def test_an_article_without_a_stored_source_names_no_source(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source=""))
        self._mention(entity.entity_id, self._article("a2", source=""))

        self.assertEqual(0, self._row(entity.entity_id)["source_count"])

    def test_the_source_count_does_not_depend_on_the_order_of_the_articles(self):
        forwards = self._resolve("Acme", "vendor")
        backwards = self._resolve("Globex", "vendor")
        unnamed = self._article("a1", source="")
        named = self._article("a2", source="Dark Reading")

        self._mention(forwards.entity_id, unnamed)
        self._mention(forwards.entity_id, named)
        self._mention(backwards.entity_id, named)
        self._mention(backwards.entity_id, unnamed)

        self.assertEqual(1, self._row(forwards.entity_id)["source_count"])
        self.assertEqual(1, self._row(backwards.entity_id)["source_count"])

    def test_an_entity_only_unnamed_feeds_back_is_not_promoted(self):
        entity = self._resolve("Acme", "vendor")
        self._mention(entity.entity_id, self._article("a1", source=""))
        self._mention(entity.entity_id, self._article("a2", source=""))

        self.assertFalse(entities.promote(self.con, entity.entity_id, NOW))

    def test_a_mention_refreshes_last_seen_at(self):
        entity = self._resolve("Acme", "vendor")
        later = NOW + timedelta(days=3)
        entities.record_mention(
            self.con,
            article_id=self._article("a1"),
            entity_id=entity.entity_id,
            role="mentions",
            mention_text="Acme",
            evidence="Acme said so",
            confidence=0.9,
            method="llm",
            run_id=self.run_id,
            now=later,
        )

        row = self._row(entity.entity_id)
        self.assertEqual(later.isoformat(), row["last_seen_at"])
        self.assertEqual(NOW.isoformat(), row["first_seen_at"])

    def test_a_rerun_keeps_the_original_created_at_and_updates_the_evidence(self):
        entity = self._resolve("Acme", "vendor")
        article_id = self._article("a1")
        self._mention(entity.entity_id, article_id)

        entities.record_mention(
            self.con,
            article_id=article_id,
            entity_id=entity.entity_id,
            role="mentions",
            mention_text="Acme Systems",
            evidence="fresh evidence",
            confidence=0.5,
            method="regex",
            run_id=self.run_id,
            now=NOW + timedelta(days=1),
        )

        row = self.con.execute(
            "SELECT * FROM article_entities WHERE entity_id = ?", (entity.entity_id,)
        ).fetchone()
        self.assertEqual(NOW.isoformat(), row["created_at"])
        self.assertEqual("fresh evidence", row["evidence"])
        self.assertEqual("Acme Systems", row["mention_text"])
        self.assertEqual("regex", row["method"])

    def test_a_mention_is_recorded_against_the_surviving_entity(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        self._merge(loser.entity_id, winner.entity_id)

        self._mention(loser.entity_id, self._article("a1"))

        stored = self.con.execute("SELECT entity_id FROM article_entities").fetchall()
        self.assertEqual([winner.entity_id], [row[0] for row in stored])


class AliasTest(_EntitiesTest):

    def test_an_alias_stores_its_normalised_form(self):
        entity = self._resolve("Cozy Bear", "actor")

        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT 29, Inc.",
            provenance="llm",
            now=NOW,
            confidence=0.7,
            evidence="also known as APT 29",
        )

        row = self.con.execute(
            "SELECT * FROM entity_aliases WHERE alias_id = ?", (alias_id,)
        ).fetchone()
        self.assertEqual("apt 29", row["alias_norm"])
        self.assertEqual("APT 29, Inc.", row["alias"])
        self.assertEqual("provisional", row["status"])
        self.assertEqual(0.7, row["confidence"])
        self.assertIsNone(row["confirmed_at"])

    def test_adding_the_same_alias_twice_keeps_one_row(self):
        entity = self._resolve("Cozy Bear", "actor")
        first = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
            confidence=0.4,
            evidence="also known as APT29",
        )
        second = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="apt29",
            provenance="llm",
            now=NOW,
            confidence=0.9,
        )

        self.assertEqual(first, second)
        row = self.con.execute(
            "SELECT confidence, evidence FROM entity_aliases WHERE alias_id = ?",
            (first,),
        ).fetchone()
        self.assertEqual(0.9, row["confidence"])
        self.assertEqual("also known as APT29", row["evidence"])

    def test_a_weaker_confidence_does_not_lower_a_stored_alias(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
            confidence=0.9,
        )
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
            confidence=0.1,
        )

        row = self.con.execute(
            "SELECT confidence FROM entity_aliases WHERE alias_id = ?", (alias_id,)
        ).fetchone()
        self.assertEqual(0.9, row["confidence"])

    def test_a_confirmed_alias_is_not_downgraded_by_a_later_provisional_one(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="config",
            now=NOW,
            status="confirmed",
        )
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )

        row = self.con.execute(
            "SELECT status, confirmed_at FROM entity_aliases WHERE alias_id = ?",
            (alias_id,),
        ).fetchone()
        self.assertEqual("confirmed", row["status"])
        self.assertEqual(NOW.isoformat(), row["confirmed_at"])

    def test_an_alias_added_as_confirmed_is_stamped(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="config",
            now=NOW,
            status="confirmed",
        )

        row = self.con.execute(
            "SELECT status, confirmed_at FROM entity_aliases WHERE alias_id = ?",
            (alias_id,),
        ).fetchone()
        self.assertEqual("confirmed", row["status"])
        self.assertEqual(NOW.isoformat(), row["confirmed_at"])

    def test_an_alias_that_normalises_to_nothing_is_refused(self):
        entity = self._resolve("Cozy Bear", "actor")

        with self.assertRaises(entities.EmptyNameError):
            entities.add_alias(
                self.con,
                entity_id=entity.entity_id,
                alias="Ltd",
                provenance="llm",
                now=NOW,
            )

    def test_an_alias_attaches_to_the_surviving_entity(self):
        loser = self._resolve("Cozy Bear", "actor")
        winner = self._resolve("Nobelium", "actor")
        self._merge(loser.entity_id, winner.entity_id)

        alias_id = entities.add_alias(
            self.con,
            entity_id=loser.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )

        row = self.con.execute(
            "SELECT entity_id FROM entity_aliases WHERE alias_id = ?", (alias_id,)
        ).fetchone()
        self.assertEqual(winner.entity_id, row["entity_id"])

    def test_two_confidence_free_adds_leave_the_confidence_unset(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )

        row = self.con.execute(
            "SELECT confidence FROM entity_aliases WHERE alias_id = ?", (alias_id,)
        ).fetchone()
        self.assertIsNone(row["confidence"])

    def test_a_stored_confidence_survives_a_confidence_free_add(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
            confidence=0.7,
        )
        entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )

        row = self.con.execute(
            "SELECT confidence FROM entity_aliases WHERE alias_id = ?", (alias_id,)
        ).fetchone()
        self.assertEqual(0.7, row["confidence"])

    def test_confirm_alias_stamps_the_moment(self):
        entity = self._resolve("Cozy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=entity.entity_id,
            alias="APT29",
            provenance="llm",
            now=NOW,
        )
        later = NOW + timedelta(days=1)

        entities.confirm_alias(self.con, alias_id, later)

        row = self.con.execute(
            "SELECT status, confirmed_at FROM entity_aliases WHERE alias_id = ?",
            (alias_id,),
        ).fetchone()
        self.assertEqual("confirmed", row["status"])
        self.assertEqual(later.isoformat(), row["confirmed_at"])

    def test_confirming_an_unknown_alias_is_refused(self):
        with self.assertRaises(LookupError):
            entities.confirm_alias(self.con, 4242, NOW)


class VulnerabilityAliasTest(_EntitiesTest):
    """Log4Shell, ProxyShell, CitrixBleed: a named flaw is the commonest alias here."""

    def test_a_confirmed_alias_resolves_a_named_vulnerability_to_its_cve(self):
        cve = self._resolve("CVE-2021-44228", "vulnerability")
        entities.add_alias(
            self.con,
            entity_id=cve.entity_id,
            alias="Log4Shell",
            provenance="config",
            now=NOW,
            status="confirmed",
        )

        found = self._resolve("Log4Shell", "vulnerability")

        self.assertEqual(cve.entity_id, found.entity_id)
        self.assertEqual("alias_exact", found.method)
        self.assertFalse(found.created)

    def test_a_mention_carrying_a_cve_is_still_matched_by_its_id(self):
        cve = self._resolve("CVE-2021-44228", "vulnerability")
        entities.add_alias(
            self.con,
            entity_id=cve.entity_id,
            alias="Log4Shell",
            provenance="config",
            now=NOW,
            status="confirmed",
        )

        found = self._resolve("CVE-2021-44228", "vulnerability")

        self.assertEqual(cve.entity_id, found.entity_id)
        self.assertEqual("regex_cve", found.method)


class AmbiguousAliasTest(_EntitiesTest):
    """An alias two entities both claim is a tie, and a tie resolves toward a split."""

    def _confirmed(self, entity_id, alias="APT28"):
        return entities.add_alias(
            self.con,
            entity_id=entity_id,
            alias=alias,
            provenance="config",
            now=NOW,
            status="confirmed",
        )

    def test_an_alias_a_second_entity_already_claims_is_refused(self):
        first = self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")
        self._confirmed(first.entity_id)

        with self.assertRaises(entities.AmbiguousAliasError):
            self._confirmed(second.entity_id)

    def test_the_refused_alias_is_not_stored(self):
        first = self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")
        self._confirmed(first.entity_id)

        with self.assertRaises(entities.AmbiguousAliasError):
            self._confirmed(second.entity_id)

        stored = self.con.execute(
            "SELECT entity_id FROM entity_aliases WHERE alias_norm = 'apt28'"
        ).fetchall()
        self.assertEqual([first.entity_id], [row[0] for row in stored])

    def test_an_alias_shadowing_another_entitys_name_is_refused(self):
        acme = self._resolve("Acme", "vendor")
        systems = self._resolve("Acme Systems", "vendor")

        with self.assertRaises(entities.AmbiguousAliasError):
            self._confirmed(systems.entity_id, alias="Acme")

        self.assertEqual(acme.entity_id, self._resolve("Acme", "vendor").entity_id)

    def test_an_alias_matching_its_own_entitys_name_is_allowed(self):
        acme = self._resolve("Acme", "vendor")

        alias_id = self._confirmed(acme.entity_id, alias="Acme, Inc.")

        self.assertIsNotNone(alias_id)

    def test_the_same_alias_on_another_type_is_left_alone(self):
        actor = self._resolve("Sandworm", "actor")
        vendor = self._resolve("Fortinet", "vendor")
        self._confirmed(actor.entity_id)

        self.assertIsNotNone(self._confirmed(vendor.entity_id))

    def test_re_adding_an_entitys_own_alias_is_still_allowed(self):
        actor = self._resolve("Sandworm", "actor")
        first = self._confirmed(actor.entity_id)

        self.assertEqual(first, self._confirmed(actor.entity_id))

    def test_an_alias_pointing_at_a_merged_entity_is_the_survivors(self):
        loser = self._resolve("Sandworm", "actor")
        winner = self._resolve("Nobelium", "actor")
        self._confirmed(loser.entity_id)
        self._merge(loser.entity_id, winner.entity_id)

        self.assertIsNotNone(self._confirmed(winner.entity_id))

    def test_a_provisional_alias_may_still_collide(self):
        self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")

        alias_id = entities.add_alias(
            self.con,
            entity_id=second.entity_id,
            alias="Sandworm",
            provenance="llm",
            now=NOW,
        )

        self.assertIsNotNone(alias_id)

    def test_confirming_a_colliding_alias_is_refused(self):
        first = self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")
        alias_id = entities.add_alias(
            self.con,
            entity_id=second.entity_id,
            alias="Sandworm",
            provenance="llm",
            now=NOW,
        )

        with self.assertRaises(entities.AmbiguousAliasError):
            entities.confirm_alias(self.con, alias_id, NOW)

        self.assertEqual(first.entity_id, self._resolve("Sandworm", "actor").entity_id)

    def test_an_alias_two_live_entities_claim_resolves_to_neither(self):
        first = self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")
        self._confirmed(first.entity_id)
        self.con.execute(
            "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance,"
            " status, created_at) VALUES (?, 'APT28', 'apt28', 'manual', 'confirmed',"
            " ?)",
            (second.entity_id, NOW.isoformat()),
        )
        self.con.commit()

        found = self._resolve("APT28", "actor")

        self.assertTrue(found.created)
        self.assertEqual("created", found.method)

    def test_the_ambiguous_lookup_is_still_one_decision(self):
        first = self._resolve("Sandworm", "actor")
        second = self._resolve("Fancy Bear", "actor")
        self._confirmed(first.entity_id)
        self.con.execute(
            "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance,"
            " status, created_at) VALUES (?, 'APT28', 'apt28', 'manual', 'confirmed',"
            " ?)",
            (second.entity_id, NOW.isoformat()),
        )
        self.con.commit()
        before = len(self._decisions())

        self._resolve("APT28", "actor")

        self.assertEqual(before + 1, len(self._decisions()))

    def test_two_alias_rows_that_are_the_same_entity_still_resolve(self):
        loser = self._resolve("Sandworm", "actor")
        winner = self._resolve("Nobelium", "actor")
        self._confirmed(loser.entity_id)
        self.con.execute(
            "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance,"
            " status, created_at) VALUES (?, 'APT28', 'apt28', 'manual', 'confirmed',"
            " ?)",
            (winner.entity_id, NOW.isoformat()),
        )
        self._merge(loser.entity_id, winner.entity_id)

        found = self._resolve("APT28", "actor")

        self.assertEqual(winner.entity_id, found.entity_id)
        self.assertEqual("alias_exact", found.method)


class RelationshipTest(_EntitiesTest):

    def _upsert(self, src, dst, rel_type="product_of_vendor", **kwargs):
        return entities.upsert_relationship(
            self.con, src_id=src, dst_id=dst, rel_type=rel_type, now=NOW, **kwargs
        )

    def test_a_new_edge_starts_at_one_mention(self):
        vendor = self._resolve("Acme", "vendor")
        product = self._resolve("Widget", "product")

        rel_id = self._upsert(
            product.entity_id, vendor.entity_id, evidence="a Widget by Acme"
        )

        row = self.con.execute(
            "SELECT * FROM relationships WHERE rel_id = ?", (rel_id,)
        ).fetchone()
        self.assertEqual(1, row["mention_count"])
        self.assertEqual(1.0, row["confidence"])
        self.assertEqual("llm", row["provenance"])
        self.assertEqual("a Widget by Acme", row["evidence"])
        self.assertEqual(NOW.isoformat(), row["first_seen_at"])

    def test_a_repeat_bumps_the_count_and_keeps_the_higher_confidence(self):
        vendor = self._resolve("Acme", "vendor")
        product = self._resolve("Widget", "product")
        later = NOW + timedelta(days=2)

        rel_id = self._upsert(product.entity_id, vendor.entity_id, confidence=0.9)
        entities.upsert_relationship(
            self.con,
            src_id=product.entity_id,
            dst_id=vendor.entity_id,
            rel_type="product_of_vendor",
            now=later,
            confidence=0.2,
        )

        row = self.con.execute(
            "SELECT * FROM relationships WHERE rel_id = ?", (rel_id,)
        ).fetchone()
        self.assertEqual(2, row["mention_count"])
        self.assertEqual(0.9, row["confidence"])
        self.assertEqual(NOW.isoformat(), row["first_seen_at"])
        self.assertEqual(later.isoformat(), row["last_seen_at"])

    def test_a_stronger_confidence_replaces_the_stored_one(self):
        vendor = self._resolve("Acme", "vendor")
        product = self._resolve("Widget", "product")

        rel_id = self._upsert(product.entity_id, vendor.entity_id, confidence=0.2)
        self._upsert(product.entity_id, vendor.entity_id, confidence=0.8)

        row = self.con.execute(
            "SELECT confidence FROM relationships WHERE rel_id = ?", (rel_id,)
        ).fetchone()
        self.assertEqual(0.8, row["confidence"])

    def test_a_repeat_without_evidence_keeps_the_stored_evidence(self):
        vendor = self._resolve("Acme", "vendor")
        product = self._resolve("Widget", "product")

        rel_id = self._upsert(product.entity_id, vendor.entity_id, evidence="original")
        self._upsert(product.entity_id, vendor.entity_id)

        row = self.con.execute(
            "SELECT evidence FROM relationships WHERE rel_id = ?", (rel_id,)
        ).fetchone()
        self.assertEqual("original", row["evidence"])

    def test_an_entity_may_not_relate_to_itself(self):
        vendor = self._resolve("Acme", "vendor")

        with self.assertRaises(entities.SelfRelationshipError):
            self._upsert(vendor.entity_id, vendor.entity_id)

    def test_two_ends_that_merged_together_may_not_relate(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        self._merge(loser.entity_id, winner.entity_id)

        with self.assertRaises(entities.SelfRelationshipError):
            self._upsert(loser.entity_id, winner.entity_id)

    def test_both_ends_are_recorded_against_the_survivor(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        product = self._resolve("Widget", "product")
        self._merge(loser.entity_id, winner.entity_id)

        rel_id = self._upsert(product.entity_id, loser.entity_id)

        row = self.con.execute(
            "SELECT src_id, dst_id FROM relationships WHERE rel_id = ?", (rel_id,)
        ).fetchone()
        self.assertEqual(product.entity_id, row["src_id"])
        self.assertEqual(winner.entity_id, row["dst_id"])


class ReadersTest(_EntitiesTest):

    def test_entity_row_carries_the_subtype_columns(self):
        result = self._resolve("CVE-2024-1234", "vulnerability")

        row = entities.entity_row(self.con, result.entity_id)

        self.assertEqual("CVE-2024-1234", row["canonical_name"])
        self.assertEqual("CVE-2024-1234", row["cve_id"])
        self.assertEqual("unknown", row["exploitation_status"])

    def test_entity_row_of_an_unknown_entity_is_none(self):
        self.assertIsNone(entities.entity_row(self.con, 4242))

    def test_entity_row_follows_a_merge(self):
        loser = self._resolve("Acme", "vendor")
        winner = self._resolve("Acme Systems", "vendor")
        self._merge(loser.entity_id, winner.entity_id)

        row = entities.entity_row(self.con, loser.entity_id)

        self.assertEqual(winner.entity_id, row["entity_id"])

    def test_entity_row_of_an_event_has_no_subtype_columns(self):
        self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('event', 'An incident', NULL, ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )
        self.con.commit()
        event_id = self.con.execute(
            "SELECT entity_id FROM entities WHERE entity_type = 'event'"
        ).fetchone()[0]

        row = entities.entity_row(self.con, event_id)

        self.assertEqual("An incident", row["canonical_name"])
        self.assertNotIn("cve_id", row)

    def test_entities_of_type_orders_by_mentions_and_honours_the_limit(self):
        quiet = self._resolve("Quiet", "vendor")
        loud = self._resolve("Loud", "vendor")
        self._mention(loud.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(loud.entity_id, self._article("a2", source="The Register"))
        self._mention(quiet.entity_id, self._article("a1", source="Dark Reading"))

        rows = entities.entities_of_type(self.con, "vendor")
        self.assertEqual(
            [loud.entity_id, quiet.entity_id], [r["entity_id"] for r in rows]
        )

        rows = entities.entities_of_type(self.con, "vendor", limit=1)
        self.assertEqual([loud.entity_id], [r["entity_id"] for r in rows])

    def test_entities_of_type_filters_by_status(self):
        confirmed = self._resolve("Loud", "vendor")
        self._resolve("Quiet", "vendor")
        self._mention(confirmed.entity_id, self._article("a1", source="Dark Reading"))
        self._mention(confirmed.entity_id, self._article("a2", source="The Register"))
        entities.promote(self.con, confirmed.entity_id, NOW)

        rows = entities.entities_of_type(self.con, "vendor", status="confirmed")

        self.assertEqual([confirmed.entity_id], [r["entity_id"] for r in rows])

    def test_entities_of_type_refuses_an_unknown_type(self):
        with self.assertRaises(entities.EntityError):
            entities.entities_of_type(self.con, "spaceship")

    def test_entity_ids_for_article_groups_by_type(self):
        article_id = self._article("a1")
        vendor = self._resolve("Acme", "vendor", article_id=article_id)
        vuln = self._resolve("CVE-2024-1234", "vulnerability", article_id=article_id)
        self._mention(vendor.entity_id, article_id, role="affected_vendor")
        self._mention(vuln.entity_id, article_id, role="exploits")

        grouped = entities.entity_ids_for_article(self.con, article_id)

        self.assertEqual(
            {"vendor": [vendor.entity_id], "vulnerability": [vuln.entity_id]}, grouped
        )

    def test_entity_ids_for_article_deduplicates_merged_entities(self):
        article_id = self._article("a1")
        loser = self._resolve("Acme", "vendor", article_id=article_id)
        winner = self._resolve("Acme Systems", "vendor", article_id=article_id)
        self._mention(loser.entity_id, article_id, role="affected_vendor")
        self._mention(winner.entity_id, article_id, role="advisory_issuer")
        self._merge(loser.entity_id, winner.entity_id)

        grouped = entities.entity_ids_for_article(self.con, article_id)

        self.assertEqual({"vendor": [winner.entity_id]}, grouped)

    def test_entity_ids_for_article_ignores_other_articles(self):
        mine = self._article("a1")
        theirs = self._article("a2")
        vendor = self._resolve("Acme", "vendor", article_id=mine)
        other = self._resolve("Fortinet", "vendor", article_id=theirs)
        self._mention(vendor.entity_id, mine, role="affected_vendor")
        self._mention(other.entity_id, theirs, role="affected_vendor")

        grouped = entities.entity_ids_for_article(self.con, mine)

        self.assertEqual({"vendor": [vendor.entity_id]}, grouped)

    def test_entity_ids_for_an_unmentioned_article_is_empty(self):
        self.assertEqual({}, entities.entity_ids_for_article(self.con, "nope"))


class GenericVendorTest(_EntitiesTest):

    def _vendor_with_articles(self, name, count, offset=0, now=NOW):
        vendor = self._resolve(name, "vendor")
        for index in range(count):
            article_id = self._article(f"{name}-{index + offset}", now=now)
            self._mention(vendor.entity_id, article_id)

        return vendor.entity_id

    def _filler(self, count, now=NOW):
        for index in range(count):
            self._article(f"filler-{index}", now=now)

    def test_a_vendor_over_the_share_is_flagged(self):
        vendor = self._vendor_with_articles("Microsoft", 3)
        self._filler(10)

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(1, changed)
        self.assertEqual(1, self._row(vendor)["is_generic"])

    def test_a_vendor_under_the_share_is_not_flagged(self):
        vendor = self._vendor_with_articles("Microsoft", 1)
        self._filler(20)

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(0, changed)
        self.assertEqual(0, self._row(vendor)["is_generic"])

    def test_a_configured_name_is_always_generic(self):
        vendor = self._vendor_with_articles("Microsoft", 1)
        self._filler(20)

        changed = entities.refresh_generic(
            self.con, NOW, frozenset({"Microsoft, Inc."})
        )

        self.assertEqual(1, changed)
        self.assertEqual(1, self._row(vendor)["is_generic"])

    def test_the_flag_clears_when_the_share_falls(self):
        vendor = self._vendor_with_articles("Microsoft", 3)
        self._filler(10)
        entities.refresh_generic(self.con, NOW, frozenset())

        self._filler(40, now=NOW)
        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(1, changed)
        self.assertEqual(0, self._row(vendor)["is_generic"])

    def test_articles_outside_the_window_do_not_count(self):
        stale = NOW - timedelta(days=entities.GENERIC_WINDOW_DAYS + 1)
        vendor = self._vendor_with_articles("Microsoft", 3, now=stale)
        self._filler(10)

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(0, changed)
        self.assertEqual(0, self._row(vendor)["is_generic"])

    def test_the_window_is_the_trailing_quarter(self):
        vendor = self._vendor_with_articles(
            "Microsoft", 3, now=NOW - timedelta(days=100)
        )
        self._filler(10)

        entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(0, self._row(vendor)["is_generic"])

    def test_an_empty_window_flags_only_configured_names(self):
        vendor = self._resolve("Microsoft", "vendor").entity_id
        other = self._resolve("Fortinet", "vendor").entity_id
        later = NOW + timedelta(days=entities.GENERIC_WINDOW_DAYS + 1)

        changed = entities.refresh_generic(self.con, later, frozenset({"microsoft"}))

        self.assertEqual(1, changed)
        self.assertEqual(1, self._row(vendor)["is_generic"])
        self.assertEqual(0, self._row(other)["is_generic"])

    def test_a_non_vendor_is_never_flagged_generic_on_creation(self):
        actor = self._resolve("Hackers", "actor", generic_names=frozenset({"Hackers"}))
        product = self._resolve(
            "Windows", "product", generic_names=frozenset({"Windows"})
        )

        self.assertEqual(0, self._row(actor.entity_id)["is_generic"])
        self.assertEqual(0, self._row(product.entity_id)["is_generic"])

    def test_a_vendor_is_still_flagged_generic_on_creation(self):
        vendor = self._resolve(
            "Microsoft", "vendor", generic_names=frozenset({"Microsoft"})
        )

        self.assertEqual(1, self._row(vendor.entity_id)["is_generic"])

    def test_a_share_of_exactly_the_threshold_is_not_generic(self):
        # 3 mentions among 20 in-window articles — the vendor's own three, the one
        # `_resolve` ingests, and 16 filler — is a share of exactly GENERIC_SHARE.
        vendor = self._vendor_with_articles("Microsoft", 3)
        self._filler(16)

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(0, changed)
        self.assertEqual(0, self._row(vendor)["is_generic"])

    def test_the_denominator_counts_only_the_window(self):
        vendor = self._vendor_with_articles("Microsoft", 3)
        self._filler(10)
        self._filler(200, now=NOW - timedelta(days=entities.GENERIC_WINDOW_DAYS + 1))

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(1, changed)
        self.assertEqual(1, self._row(vendor)["is_generic"])

    def test_a_merged_vendors_share_lands_on_its_survivor(self):
        loser = self._vendor_with_articles("Microsft", 3)
        winner = self._resolve("Microsoft", "vendor").entity_id
        self._filler(10)
        self._merge(loser, winner)

        changed = entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(1, changed)
        self.assertEqual(1, self._row(winner)["is_generic"])

    def test_a_merged_away_vendor_is_left_alone(self):
        loser = self._vendor_with_articles("Microsft", 3)
        winner = self._resolve("Microsoft", "vendor").entity_id
        self._filler(10)
        entities.refresh_generic(self.con, NOW, frozenset())
        self._merge(loser, winner)

        entities.refresh_generic(self.con, NOW, frozenset())

        self.assertEqual(1, self._row(loser)["is_generic"])
        self.assertEqual(1, self._row(winner)["is_generic"])

    def test_only_vendors_are_considered(self):
        actor = self._resolve("Hackers", "actor")
        article_id = self._article("a1")
        self._mention(actor.entity_id, article_id)

        changed = entities.refresh_generic(self.con, NOW, frozenset({"hackers"}))

        self.assertEqual(0, changed)
        self.assertEqual(0, self._row(actor.entity_id)["is_generic"])


class ProductNameFallbackTest(_EntitiesTest):

    def _products(self):
        return self.con.execute(
            "SELECT p.entity_id AS entity_id, e.name_norm AS name_norm,"
            " p.vendor_id AS vendor_id FROM products p"
            " JOIN entities e ON e.entity_id = p.entity_id ORDER BY p.entity_id"
        ).fetchall()

    def _edges(self, rel_type="possible_alias_of"):
        return self.con.execute(
            "SELECT * FROM relationships WHERE rel_type = ? ORDER BY rel_id",
            (rel_type,),
        ).fetchall()

    def _event(self):
        self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('event', 'An incident', NULL, ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        )
        self.con.commit()

        return self.con.execute(
            "SELECT entity_id FROM entities WHERE entity_type = 'event'"
        ).fetchone()[0]

    def test_a_bare_name_resolves_to_the_only_vendor_qualified_product(self):
        fortinet = self._resolve("Fortinet", "vendor")
        owned = self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        loose = self._resolve("FortiOS", "product")

        self.assertEqual(owned.entity_id, loose.entity_id)
        self.assertEqual("product_by_name", loose.method)
        self.assertFalse(loose.created)
        self.assertEqual(1, len(self._products()))
        self.assertEqual(fortinet.entity_id, self._products()[0]["vendor_id"])
        self.assertEqual([], self._edges())

    def test_the_bare_match_is_logged_as_its_own_method(self):
        fortinet = self._resolve("Fortinet", "vendor")
        owned = self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)
        before = len(self._decisions())

        self._resolve("FortiOS", "product")

        logged = self._decisions()
        self.assertEqual(before + 1, len(logged))
        row = logged[-1]
        self.assertEqual("match", row["decision"])
        self.assertEqual("product_by_name", row["method"])
        self.assertEqual(owned.entity_id, row["chosen_id"])
        self.assertEqual("product", row["entity_type"])
        self.assertEqual("FortiOS", row["mention_text"])
        self.assertEqual(
            [{"entity_id": owned.entity_id, "method": "product_by_name"}],
            json.loads(row["candidates"]),
        )

    def test_a_vendor_qualified_mention_adopts_the_bare_product_that_came_first(self):
        loose = self._resolve("FortiOS", "product")
        fortinet = self._resolve("Fortinet", "vendor")

        owned = self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        self.assertEqual(loose.entity_id, owned.entity_id)
        self.assertEqual("product_by_name", owned.method)
        self.assertFalse(owned.created)

        products = self._products()
        self.assertEqual(1, len(products))
        self.assertEqual("fortios", products[0]["name_norm"])

    def test_adopting_a_bare_product_records_the_vendor_it_was_missing(self):
        loose = self._resolve("FortiOS", "product")
        fortinet = self._resolve("Fortinet", "vendor")

        self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        self.assertEqual(fortinet.entity_id, self._products()[0]["vendor_id"])
        self.assertEqual(
            loose.entity_id,
            self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id).entity_id,
        )

    def test_a_qualified_match_records_the_vendor_the_mention_named(self):
        fortinet = self._resolve("Fortinet", "vendor")
        named = self._resolve("Fortinet FortiOS", "product")

        owned = self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        self.assertEqual(named.entity_id, owned.entity_id)
        self.assertEqual("product_by_vendor", owned.method)
        self.assertEqual(fortinet.entity_id, self._products()[0]["vendor_id"])

    def test_a_bare_mention_joins_the_product_a_qualified_one_taught_its_vendor(self):
        fortinet = self._resolve("Fortinet", "vendor")
        named = self._resolve("Fortinet FortiOS", "product")
        self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        loose = self._resolve("FortiOS", "product")

        self.assertEqual(named.entity_id, loose.entity_id)
        self.assertEqual("product_by_name", loose.method)
        self.assertEqual(1, len(self._products()))

    def test_a_qualified_match_never_overwrites_the_vendor_already_recorded(self):
        acme = self._resolve("Acme", "vendor")
        systems = self._resolve("Acme Systems", "vendor")
        widget = self._resolve("Widget", "product", vendor_id=acme.entity_id)
        self._merge(acme.entity_id, systems.entity_id)

        self._resolve("Widget", "product", vendor_id=systems.entity_id)

        self.assertEqual(acme.entity_id, self._products()[0]["vendor_id"])
        self.assertEqual(widget.entity_id, self._products()[0]["entity_id"])

    def test_a_bare_name_two_products_claim_creates_its_own_entity(self):
        microsoft = self._resolve("Microsoft", "vendor")
        acme = self._resolve("Acme", "vendor")
        theirs = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        ours = self._resolve("Access", "product", vendor_id=acme.entity_id)

        loose = self._resolve("Access", "product")

        self.assertTrue(loose.created)
        self.assertNotIn(loose.entity_id, (theirs.entity_id, ours.entity_id))
        self.assertEqual("access", self._row(loose.entity_id)["name_norm"])
        self.assertEqual(
            [(loose.entity_id, theirs.entity_id), (loose.entity_id, ours.entity_id)],
            [(row["src_id"], row["dst_id"]) for row in self._edges()],
        )
        self.assertEqual(
            ["derived", "derived"], [r["provenance"] for r in self._edges()]
        )

    def test_the_ambiguous_split_logs_its_candidates(self):
        microsoft = self._resolve("Microsoft", "vendor")
        acme = self._resolve("Acme", "vendor")
        theirs = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        ours = self._resolve("Access", "product", vendor_id=acme.entity_id)
        before = len(self._decisions())

        loose = self._resolve("Access", "product")

        logged = self._decisions()
        self.assertEqual(before + 1, len(logged))
        row = logged[-1]
        self.assertEqual("new", row["decision"])
        self.assertEqual("created", row["method"])
        self.assertEqual(loose.entity_id, row["created_id"])
        self.assertEqual(
            [
                {"entity_id": theirs.entity_id, "method": "product_by_name"},
                {"entity_id": ours.entity_id, "method": "product_by_name"},
            ],
            json.loads(row["candidates"]),
        )
        self.assertIn("possible_alias_of", row["reasoning"])

    def test_a_bare_name_that_matches_nothing_creates_a_product(self):
        self._resolve("Fortinet", "vendor")

        loose = self._resolve("FortiOS", "product")

        self.assertTrue(loose.created)
        self.assertEqual("fortios", self._row(loose.entity_id)["name_norm"])
        self.assertIsNone(self._products()[0]["vendor_id"])
        self.assertEqual([], self._edges())
        self.assertEqual([], json.loads(self._decisions()[-1]["candidates"]))
        self.assertIsNone(self._decisions()[-1]["reasoning"])

    def test_a_later_bare_mention_does_not_clear_the_adopted_vendor(self):
        self._resolve("FortiOS", "product")
        fortinet = self._resolve("Fortinet", "vendor")
        self._resolve("FortiOS", "product", vendor_id=fortinet.entity_id)

        self._resolve("FortiOS", "product")

        self.assertEqual(fortinet.entity_id, self._products()[0]["vendor_id"])

    def test_a_mention_qualified_by_a_merged_vendors_survivor_still_matches(self):
        acme = self._resolve("Acme", "vendor")
        systems = self._resolve("Acme Systems", "vendor")
        widget = self._resolve("Widget", "product", vendor_id=acme.entity_id)
        self._merge(acme.entity_id, systems.entity_id)

        again = self._resolve("Widget", "product", vendor_id=systems.entity_id)

        self.assertEqual(widget.entity_id, again.entity_id)
        self.assertEqual("product_by_name", again.method)
        self.assertEqual(1, len(self._products()))

    def test_a_third_vendor_does_not_adopt_the_product_already_split_as_ambiguous(self):
        cisco = self._resolve("Cisco", "vendor")
        microsoft = self._resolve("Microsoft", "vendor")
        juniper = self._resolve("Juniper", "vendor")
        self._resolve("Access", "product", vendor_id=cisco.entity_id)
        self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        placeholder = self._resolve("Access", "product")

        theirs = self._resolve("Access", "product", vendor_id=juniper.entity_id)

        self.assertTrue(theirs.created)
        self.assertNotEqual(placeholder.entity_id, theirs.entity_id)
        self.assertEqual("juniper access", self._row(theirs.entity_id)["name_norm"])

    def test_the_ambiguous_placeholder_keeps_the_unknown_vendor_it_was_filed_with(self):
        cisco = self._resolve("Cisco", "vendor")
        microsoft = self._resolve("Microsoft", "vendor")
        juniper = self._resolve("Juniper", "vendor")
        self._resolve("Access", "product", vendor_id=cisco.entity_id)
        self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        placeholder = self._resolve("Access", "product")

        self._resolve("Access", "product", vendor_id=juniper.entity_id)

        vendors = {row["entity_id"]: row["vendor_id"] for row in self._products()}
        self.assertIsNone(vendors[placeholder.entity_id])

    def test_a_bare_mention_still_reaches_the_ambiguous_placeholder_by_name(self):
        cisco = self._resolve("Cisco", "vendor")
        microsoft = self._resolve("Microsoft", "vendor")
        self._resolve("Access", "product", vendor_id=cisco.entity_id)
        self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        placeholder = self._resolve("Access", "product")

        again = self._resolve("Access", "product")

        self.assertEqual(placeholder.entity_id, again.entity_id)
        self.assertEqual("name_exact", again.method)

    def test_a_retracted_ambiguity_edge_makes_the_product_adoptable_again(self):
        cisco = self._resolve("Cisco", "vendor")
        microsoft = self._resolve("Microsoft", "vendor")
        juniper = self._resolve("Juniper", "vendor")
        self._resolve("Access", "product", vendor_id=cisco.entity_id)
        self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        placeholder = self._resolve("Access", "product")
        self.con.execute(
            "UPDATE relationships SET retracted_at = ? WHERE rel_type ="
            " 'possible_alias_of'",
            (NOW.isoformat(),),
        )
        self.con.commit()

        theirs = self._resolve("Access", "product", vendor_id=juniper.entity_id)

        self.assertEqual(placeholder.entity_id, theirs.entity_id)
        self.assertEqual("product_by_name", theirs.method)

    def test_a_product_of_another_vendor_is_not_adopted(self):
        apple = self._resolve("Apple", "vendor")
        google = self._resolve("Google", "vendor")
        theirs = self._resolve("Safari", "product", vendor_id=apple.entity_id)

        ours = self._resolve("Safari", "product", vendor_id=google.entity_id)

        self.assertNotEqual(theirs.entity_id, ours.entity_id)
        self.assertTrue(ours.created)
        self.assertEqual("google safari", self._row(ours.entity_id)["name_norm"])
        self.assertEqual([], self._edges())

    def test_only_the_vendors_own_name_is_stripped_from_a_product(self):
        microsoft = self._resolve("Microsoft", "vendor")
        office = self._resolve(
            "Office Access", "product", vendor_id=microsoft.entity_id
        )

        loose = self._resolve("Access", "product")

        self.assertNotEqual(office.entity_id, loose.entity_id)
        self.assertTrue(loose.created)
        self.assertEqual([], self._edges())

    def test_the_bare_fallback_looks_only_at_products(self):
        microsoft = self._resolve("Microsoft", "vendor")
        product = self._resolve("Access", "product", vendor_id=microsoft.entity_id)

        vendor = self._resolve("Access", "vendor")

        self.assertNotEqual(product.entity_id, vendor.entity_id)
        self.assertTrue(vendor.created)
        self.assertEqual("vendor", self._row(vendor.entity_id)["entity_type"])

    def test_the_bare_fallback_resolves_a_merged_candidate_to_its_survivor(self):
        microsoft = self._resolve("Microsoft", "vendor")
        acme = self._resolve("Acme", "vendor")
        winner = self._resolve("Access", "product", vendor_id=microsoft.entity_id)
        loser = self._resolve("Access", "product", vendor_id=acme.entity_id)
        self._merge(loser.entity_id, winner.entity_id)

        loose = self._resolve("Access", "product")

        self.assertEqual(winner.entity_id, loose.entity_id)
        self.assertEqual("product_by_name", loose.method)
        self.assertEqual([], self._edges())

    def test_one_product_and_one_link_when_the_vendor_is_named_first(self):
        event_id = self._event()
        first = self._article("a1")
        second = self._article("a2")
        fortinet = self._resolve("Fortinet", "vendor", article_id=first)
        owned = self._resolve(
            "FortiOS", "product", article_id=first, vendor_id=fortinet.entity_id
        )
        loose = self._resolve("FortiOS", "product", article_id=second)

        for product_id in (owned.entity_id, loose.entity_id):
            entities.upsert_relationship(
                self.con,
                src_id=event_id,
                dst_id=product_id,
                rel_type="event_affects_product",
                now=NOW,
            )

        self.assertEqual(1, len(self._products()))
        self.assertEqual(1, len(self._edges("event_affects_product")))

    def test_one_product_and_one_link_when_the_bare_name_comes_first(self):
        event_id = self._event()
        first = self._article("a1")
        second = self._article("a2")
        loose = self._resolve("FortiOS", "product", article_id=first)
        fortinet = self._resolve("Fortinet", "vendor", article_id=second)
        owned = self._resolve(
            "FortiOS", "product", article_id=second, vendor_id=fortinet.entity_id
        )

        for product_id in (loose.entity_id, owned.entity_id):
            entities.upsert_relationship(
                self.con,
                src_id=event_id,
                dst_id=product_id,
                rel_type="event_affects_product",
                now=NOW,
            )

        self.assertEqual(1, len(self._products()))
        self.assertEqual(1, len(self._edges("event_affects_product")))


if __name__ == "__main__":
    unittest.main()
