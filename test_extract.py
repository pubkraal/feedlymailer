import socket
import unittest

import anthropic
import httpx

import extract
import llm
import novelty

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


def _article(**overrides) -> dict:
    article = {
        "title": "Fortinet patches SSL-VPN flaw",
        "source": "BleepingComputer",
        "published_at": "2026-09-06T09:00:00+00:00",
        "snippet": "Fortinet has released FortiOS 7.4.7 to address the flaw.",
        "body": "Attackers exploited the bug before the fix landed.",
    }
    article.update(overrides)

    return article


class _Usage:
    def __init__(self, input_tokens: int, output_tokens: int):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _Message:
    def __init__(self, parsed_output, input_tokens=11, output_tokens=7):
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


def _refusal() -> anthropic.APIStatusError:
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(400, request=request)

    return anthropic.APIStatusError("boom", response=response, body=None)


class VocabularyTest(unittest.TestCase):
    def test_development_types_are_the_eighteen_timeline_values(self):
        self.assertEqual(len(extract.DEVELOPMENT_TYPES), 18)
        self.assertIn("syndicated_duplicate", extract.DEVELOPMENT_TYPES)
        self.assertIn("correction", extract.DEVELOPMENT_TYPES)

    def test_event_kinds_and_severities_match_the_event_table(self):
        self.assertEqual(len(extract.EVENT_KINDS), 12)
        self.assertIn("exploitation_campaign", extract.EVENT_KINDS)
        self.assertEqual(
            extract.SEVERITIES,
            ("unknown", "info", "low", "medium", "high", "critical"),
        )

    def test_entity_types_exclude_event(self):
        self.assertEqual(
            extract.ENTITY_TYPES, ("actor", "vulnerability", "vendor", "product")
        )

    def test_materiality_classes_partition_the_development_types(self):
        classes = (
            extract.ALWAYS_MATERIAL,
            extract.CONDITIONAL,
            extract.GATED,
            extract.NEVER_MATERIAL,
        )
        union = set().union(*classes)
        total = sum(len(cls) for cls in classes)

        self.assertEqual(union, set(extract.DEVELOPMENT_TYPES))
        self.assertEqual(total, len(extract.DEVELOPMENT_TYPES))

    def test_every_fact_key_is_one_novelty_can_judge(self):
        values = {
            "exploitation_status": ("exploited_in_wild", None),
            "patch_status": ("patch_available", None),
            "attribution": ("APT29", None),
            "cvss_base": ("9.8", 9.8),
        }

        for key in extract.FACT_KEYS:
            value, numeric = values.get(key, ("something", 100.0))
            novel, reason = novelty.is_novel(
                novelty.Fact(key=key, value=value, numeric=numeric), []
            )

            self.assertTrue(novel, key)
            self.assertNotEqual(reason, "unknown_key", key)

    def test_a_key_outside_the_vocabulary_is_worthless_to_novelty(self):
        self.assertNotIn("vendor_mood", extract.FACT_KEYS)
        self.assertEqual(
            novelty.is_novel(novelty.Fact(key="vendor_mood", value="grim"), []),
            (False, "unknown_key"),
        )


class EntityValuedFactKeysTest(unittest.TestCase):
    """A fact key that names something the entity graph can hold, and what type."""

    def test_the_entity_valued_keys_are_the_six_that_name_an_organisation_or_actor(
        self,
    ):
        self.assertEqual(
            extract.ENTITY_VALUED_FACT_KEYS,
            frozenset(
                {
                    "affected_vendor",
                    "affected_product",
                    "victim_org",
                    "advisory_issuer",
                    "confirmed_by",
                    "attribution",
                }
            ),
        )

    def test_every_entity_valued_key_is_a_fact_key_the_model_may_assert(self):
        self.assertTrue(extract.ENTITY_VALUED_FACT_KEYS <= set(extract.FACT_KEYS))

    def test_each_entity_valued_key_implies_the_type_its_value_would_resolve_as(self):
        self.assertEqual(
            {
                key: extract.entity_type_of(key)
                for key in extract.ENTITY_VALUED_FACT_KEYS
            },
            {
                "affected_vendor": "vendor",
                "affected_product": "product",
                "victim_org": "vendor",
                "advisory_issuer": "vendor",
                "confirmed_by": "vendor",
                "attribution": "actor",
            },
        )

    def test_every_implied_type_is_one_extraction_produces(self):
        for key in extract.ENTITY_VALUED_FACT_KEYS:
            with self.subTest(key=key):
                self.assertIn(extract.entity_type_of(key), extract.ENTITY_TYPES)

    def test_a_measurement_or_a_status_names_no_entity(self):
        for key in (
            "exploitation_status",
            "patch_status",
            "cvss_base",
            "regulator_action",
            *novelty.MAGNITUDE_KEYS,
        ):
            with self.subTest(key=key):
                self.assertIsNone(extract.entity_type_of(key))

    def test_every_fact_key_either_names_an_entity_or_does_not(self):
        named = {
            key for key in extract.FACT_KEYS if extract.entity_type_of(key) is not None
        }

        self.assertEqual(named, set(extract.ENTITY_VALUED_FACT_KEYS))

    def test_a_key_outside_the_vocabulary_names_no_entity(self):
        self.assertIsNone(extract.entity_type_of("vendor_mood"))


class PatchStatusVocabularyTest(unittest.TestCase):
    """patch_status is enum-valued downstream: urgency.derive_urgency matches it exactly."""

    def verify(self, value):
        source = "Progress shipped a hotfix for the flaw"
        extraction = _extraction(
            facts=[
                extract.ExtractedFact(
                    key="patch_status", value=value, numeric=None, evidence=source
                )
            ]
        )

        return extract.verify(extraction, source).facts

    def test_every_value_on_the_scale_survives(self):
        for value in extract.PATCH_STATUS_SCALE:
            with self.subTest(value=value):
                self.assertEqual([f.value for f in self.verify(value)], [value])

    def test_a_value_off_the_scale_is_dropped(self):
        for value in (
            "patched",
            "hotfix released",
            "mitigation_available",
            "unpatched",
        ):
            with self.subTest(value=value):
                self.assertEqual(self.verify(value), [])

    def test_the_scale_is_the_one_urgency_reads(self):
        self.assertIn("patch_available", extract.PATCH_STATUS_SCALE)

    def test_the_prompt_states_the_scale(self):
        for value in extract.PATCH_STATUS_SCALE:
            with self.subTest(value=value):
                self.assertIn(value, extract.EXTRACT_SYSTEM)


class MaterialityTest(unittest.TestCase):
    def test_always_material_types_are_material_without_a_novel_fact(self):
        for development_type in extract.ALWAYS_MATERIAL:
            self.assertEqual(
                extract.materiality_of(development_type, False), "material"
            )

    def test_conditional_types_need_a_novel_fact(self):
        for development_type in extract.CONDITIONAL:
            self.assertEqual(extract.materiality_of(development_type, True), "material")
            self.assertEqual(
                extract.materiality_of(development_type, False), "absorbed"
            )

    def test_gated_types_need_a_novel_fact(self):
        for development_type in extract.GATED:
            self.assertEqual(extract.materiality_of(development_type, True), "material")
            self.assertEqual(
                extract.materiality_of(development_type, False), "absorbed"
            )

    def test_never_material_types_stay_absorbed_even_with_a_novel_fact(self):
        for development_type in extract.NEVER_MATERIAL:
            self.assertEqual(extract.materiality_of(development_type, True), "absorbed")

    def test_an_unknown_development_type_is_absorbed(self):
        self.assertEqual(extract.materiality_of("editorialising", True), "absorbed")


class SourceTextTest(unittest.TestCase):
    def test_joins_title_snippet_and_body(self):
        source = extract.source_text(
            {"title": "T", "snippet": "S", "body": "B", "url": "u"}
        )

        self.assertIn("T", source)
        self.assertIn("S", source)
        self.assertIn("B", source)
        self.assertNotIn("u", source)

    def test_skips_missing_and_empty_parts(self):
        self.assertEqual(extract.source_text({"title": "T", "body": None}), "T")
        self.assertEqual(extract.source_text({}), "")


class VerifyTest(unittest.TestCase):
    def test_keeps_a_claim_whose_span_occurs_in_the_source(self):
        source = "Fortinet has released FortiOS 7.4.7 to address the flaw."

        verified = extract.verify(_extraction(), source)

        self.assertEqual([e.name for e in verified.entities], ["Fortinet"])
        self.assertEqual([f.key for f in verified.facts], ["patch_status"])

    def test_drops_an_entity_whose_span_is_absent(self):
        extraction = _extraction(
            entities=[_entity(), _entity(name="Cisco", evidence="Cisco was breached")]
        )

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([e.name for e in verified.entities], ["Fortinet"])

    def test_drops_a_fact_whose_span_is_absent(self):
        extraction = _extraction(
            facts=[
                _fact(),
                _fact(
                    key="victim_org",
                    value="Acme",
                    evidence="Acme confirmed the intrusion",
                ),
            ]
        )

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([f.key for f in verified.facts], ["patch_status"])

    def test_logs_a_warning_naming_the_dropped_claim_and_its_span(self):
        extraction = _extraction(
            entities=[_entity(name="Cisco", evidence="Cisco was breached")],
            facts=[_fact(key="victim_org", value="Acme", evidence="Acme was hit")],
        )

        with self.assertLogs("extract", level="WARNING") as captured:
            extract.verify(extraction, "Fortinet released a patch.")

        joined = "\n".join(captured.output)
        self.assertIn("Cisco was breached", joined)
        self.assertIn("Acme was hit", joined)
        self.assertIn("victim_org", joined)

    def test_matching_ignores_case_and_collapses_whitespace(self):
        extraction = _extraction(
            entities=[_entity(evidence="  FORTINET   has\n released  ")],
            facts=[_fact(evidence="RELEASED\t\tFortiOS 7.4.7")],
        )

        verified = extract.verify(
            extraction, "Fortinet has\n\n  released FortiOS 7.4.7 today."
        )

        self.assertEqual(len(verified.entities), 1)
        self.assertEqual(len(verified.facts), 1)

    def test_a_version_string_must_match_exactly(self):
        extraction = _extraction(
            facts=[_fact(value="7.4.9", evidence="upgrade to FortiOS 7.4.9")]
        )

        verified = extract.verify(extraction, "Upgrade to FortiOS 7.4.7 immediately.")

        self.assertEqual(verified.facts, [])

    def test_an_empty_span_never_verifies(self):
        extraction = _extraction(
            entities=[_entity(evidence="")], facts=[_fact(evidence="   \n ")]
        )

        verified = extract.verify(extraction, "Fortinet released a patch.")

        self.assertEqual(verified.entities, [])
        self.assertEqual(verified.facts, [])

    def test_drops_an_entity_type_outside_the_vocabulary(self):
        extraction = _extraction(
            entities=[
                _entity(),
                _entity(name="The incident", entity_type="event"),
                _entity(name="Somewhere", entity_type="country"),
            ]
        )

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([e.name for e in verified.entities], ["Fortinet"])

    def test_drops_a_fact_key_outside_the_vocabulary(self):
        extraction = _extraction(
            facts=[_fact(), _fact(key="vendor_mood", value="grim")]
        )

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([f.key for f in verified.facts], ["patch_status"])

    def test_an_unknown_role_falls_back_to_mentioned_and_keeps_the_entity(self):
        extraction = _extraction(entities=[_entity(role="perpetrator")])

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([e.role for e in verified.entities], ["mentioned"])
        self.assertEqual([e.name for e in verified.entities], ["Fortinet"])

    def test_a_known_role_survives(self):
        extraction = _extraction(entities=[_entity(role="advisory_issuer")])

        verified = extract.verify(
            extraction, "Fortinet has released FortiOS 7.4.7 to address the flaw."
        )

        self.assertEqual([e.role for e in verified.entities], ["advisory_issuer"])

    def test_out_of_vocabulary_classifications_fall_back(self):
        extraction = _extraction(
            event_kind="hullabaloo",
            severity="apocalyptic",
            development_type="editorialising",
            entities=[],
            facts=[],
        )

        verified = extract.verify(extraction, "anything")

        self.assertEqual(verified.event_kind, "other")
        self.assertEqual(verified.severity, "unknown")
        self.assertEqual(verified.development_type, "minor_update")
        self.assertEqual(
            extract.materiality_of(verified.development_type, True), "absorbed"
        )

    def test_in_vocabulary_classifications_survive(self):
        verified = extract.verify(
            _extraction(entities=[], facts=[]), "Fortinet released a patch."
        )

        self.assertEqual(verified.event_kind, "vulnerability")
        self.assertEqual(verified.severity, "high")
        self.assertEqual(verified.development_type, "patch_or_mitigation")

    def test_model_authored_prose_carries_no_span_and_survives(self):
        verified = extract.verify(
            _extraction(
                event_title="A title nobody wrote in the article",
                delta_summary="A summary nobody wrote either",
                entities=[],
                facts=[],
            ),
            "Fortinet released a patch.",
        )

        self.assertEqual(verified.event_title, "A title nobody wrote in the article")
        self.assertEqual(verified.delta_summary, "A summary nobody wrote either")

    def test_leaves_the_original_extraction_untouched(self):
        extraction = _extraction(
            entities=[_entity(evidence="never said"), _entity()],
            facts=[_fact(evidence="never said")],
        )

        extract.verify(extraction, "Fortinet has released FortiOS 7.4.7.")

        self.assertEqual(len(extraction.entities), 2)
        self.assertEqual(len(extraction.facts), 1)


class FactPayloadTest(unittest.TestCase):
    """Gate 1 answers "unknown_key" to a payload it cannot judge; drop those here."""

    _SOURCE = (
        "The flaw carries a CVSS base score of 9.8 and is being exploited in the wild;"
        " roughly 2.5 million records were taken."
    )

    def _kept(self, *facts):
        verified = extract.verify(_extraction(facts=list(facts)), self._SOURCE)

        return [(f.key, f.value) for f in verified.facts]

    def test_a_score_without_a_number_is_dropped(self):
        fact = _fact(
            key="cvss_base",
            value="9.8",
            numeric=None,
            evidence="carries a CVSS base score of 9.8",
        )

        self.assertEqual(self._kept(fact), [])

    def test_a_score_with_a_number_survives(self):
        fact = _fact(
            key="cvss_base",
            value="9.8",
            numeric=9.8,
            evidence="carries a CVSS base score of 9.8",
        )

        self.assertEqual(self._kept(fact), [("cvss_base", "9.8")])

    def test_a_count_without_a_number_is_dropped(self):
        for key in novelty.MAGNITUDE_KEYS:
            with self.subTest(key=key):
                fact = _fact(
                    key=key,
                    value="2.5 million",
                    numeric=None,
                    evidence="roughly 2.5 million records were taken",
                )

                self.assertEqual(self._kept(fact), [])

    def test_a_count_with_a_number_survives(self):
        for key in novelty.MAGNITUDE_KEYS:
            with self.subTest(key=key):
                fact = _fact(
                    key=key,
                    value="2.5 million",
                    numeric=2500000.0,
                    evidence="roughly 2.5 million records were taken",
                )

                self.assertEqual(self._kept(fact), [(key, "2.5 million")])

    def test_a_number_that_is_not_finite_is_dropped(self):
        for numeric in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(numeric=numeric):
                fact = _fact(
                    key="record_count",
                    value="lots",
                    numeric=numeric,
                    evidence="roughly 2.5 million records were taken",
                )

                self.assertEqual(self._kept(fact), [])

    def test_an_exploitation_status_off_the_scale_is_dropped(self):
        fact = _fact(
            key="exploitation_status",
            value="exploited in the wild",
            evidence="is being exploited in the wild",
        )

        self.assertEqual(self._kept(fact), [])

    def test_an_exploitation_status_on_the_scale_survives(self):
        fact = _fact(
            key="exploitation_status",
            value="exploited_in_wild",
            evidence="is being exploited in the wild",
        )

        self.assertEqual(
            self._kept(fact), [("exploitation_status", "exploited_in_wild")]
        )

    def test_a_dropped_payload_is_logged_with_its_key_and_value(self):
        facts = [
            _fact(
                key="cvss_base",
                value="9.8",
                numeric=None,
                evidence="carries a CVSS base score of 9.8",
            ),
            _fact(
                key="exploitation_status",
                value="exploited in the wild",
                evidence="is being exploited in the wild",
            ),
        ]

        with self.assertLogs("extract", level="WARNING") as captured:
            extract.verify(_extraction(facts=facts), self._SOURCE)

        joined = "\n".join(captured.output)
        self.assertIn("cvss_base", joined)
        self.assertIn("exploitation_status", joined)
        self.assertIn("exploited in the wild", joined)

    def test_everything_verify_keeps_is_something_novelty_can_judge(self):
        payloads = {
            "exploitation_status": ("exploited_in_wild", None),
            "patch_status": ("patch_available", None),
            "attribution": ("APT29", None),
        }

        for key in extract.FACT_KEYS:
            with self.subTest(key=key):
                value, numeric = payloads.get(key, ("something", None))
                kept = extract.verify(
                    _extraction(
                        facts=[
                            _fact(
                                key=key,
                                value=value,
                                numeric=numeric,
                                evidence="carries a CVSS base score of 9.8",
                            )
                        ]
                    ),
                    self._SOURCE,
                ).facts

                for fact in kept:
                    _, reason = novelty.is_novel(
                        novelty.Fact(fact.key, fact.value, fact.numeric), []
                    )
                    self.assertNotEqual(reason, "unknown_key", key)


class MentionInsideItsSpanTest(unittest.TestCase):
    _SOURCE = "Fortinet has released FortiOS 7.4.7 to address the flaw."

    def _kept(self, entity):
        verified = extract.verify(_extraction(entities=[entity]), self._SOURCE)

        return [e.name for e in verified.entities]

    def test_a_mention_inside_its_own_span_survives(self):
        entity = _entity(
            name="Fortinet, Inc.",
            mention_text="Fortinet",
            evidence="Fortinet has released FortiOS 7.4.7",
        )

        self.assertEqual(self._kept(entity), ["Fortinet, Inc."])

    def test_a_mention_absent_from_its_own_span_is_dropped(self):
        entity = _entity(
            name="Volt Typhoon",
            entity_type="actor",
            role="attributed_actor",
            mention_text="Volt Typhoon",
            evidence="Fortinet has released FortiOS 7.4.7",
        )

        self.assertEqual(self._kept(entity), [])

    def test_an_empty_mention_is_dropped(self):
        self.assertEqual(self._kept(_entity(mention_text="  ")), [])

    def test_the_drop_names_the_mention_and_the_span(self):
        entity = _entity(
            name="Volt Typhoon",
            entity_type="actor",
            mention_text="Volt Typhoon",
            evidence="Fortinet has released FortiOS 7.4.7",
        )

        with self.assertLogs("extract", level="WARNING") as captured:
            extract.verify(_extraction(entities=[entity]), self._SOURCE)

        joined = "\n".join(captured.output)
        self.assertIn("Volt Typhoon", joined)
        self.assertIn("Fortinet has released FortiOS 7.4.7", joined)


class TypographyTest(unittest.TestCase):
    """News copy is typeset; a model that retypes it in ASCII must still verify."""

    def _verifies(self, source, span):
        verified = extract.verify(
            _extraction(
                entities=[_entity(mention_text="Fortinet", evidence=span)], facts=[]
            ),
            source,
        )

        return len(verified.entities) == 1

    def test_a_curly_apostrophe_matches_a_straight_one(self):
        self.assertTrue(
            self._verifies(
                "Fortinet\u2019s advisory names the flaw.",
                "Fortinet's advisory names the flaw.",
            )
        )

    def test_curly_single_quotes_match_straight_ones(self):
        self.assertTrue(
            self._verifies(
                "Fortinet called it \u2018critical\u2019 today.",
                "Fortinet called it 'critical' today.",
            )
        )

    def test_curly_double_quotes_match_straight_ones(self):
        self.assertTrue(
            self._verifies(
                "Fortinet called it \u201ccritical\u201d today.",
                'Fortinet called it "critical" today.',
            )
        )

    def test_an_en_dash_matches_a_hyphen(self):
        self.assertTrue(
            self._verifies(
                "Fortinet says CVE\u20132026\u20131234 is exploited.",
                "Fortinet says CVE-2026-1234 is exploited.",
            )
        )

    def test_an_em_dash_matches_a_hyphen(self):
        self.assertTrue(
            self._verifies(
                "Fortinet \u2014 the vendor \u2014 shipped a fix.",
                "Fortinet - the vendor - shipped a fix.",
            )
        )

    def test_a_soft_hyphen_in_the_source_is_ignored(self):
        self.assertTrue(
            self._verifies("Forti\u00adnet ships 7.4.7.", "Fortinet ships 7.4.7.")
        )

    def test_a_decomposed_accent_matches_its_composed_form(self):
        self.assertTrue(
            self._verifies(
                "Fortinet and Sopho\u0301s both replied.",
                "Fortinet and Soph\u00f3s both replied.",
            )
        )

    def test_folding_does_not_make_an_unrelated_span_match(self):
        self.assertFalse(
            self._verifies(
                "Fortinet\u2019s advisory names the flaw.",
                "Fortinet's advisory names a different flaw.",
            )
        )


class ExtractTest(unittest.TestCase):
    def test_returns_the_verified_extraction(self):
        client = _Client(
            _extraction(
                entities=[_entity(), _entity(name="Cisco", evidence="Cisco was named")]
            )
        )

        result = extract.extract(client, _article())

        self.assertEqual([e.name for e in result.entities], ["Fortinet"])
        self.assertEqual(result.event_title, "FortiOS SSL-VPN flaw exploited")

    def test_prompt_carries_the_article_metadata_and_source_text(self):
        client = _Client(_extraction())

        extract.extract(client, _article())

        prompt = client.messages.calls[0]["messages"][0]["content"]
        self.assertIn("Fortinet patches SSL-VPN flaw", prompt)
        self.assertIn("BleepingComputer", prompt)
        self.assertIn("2026-09-06T09:00:00+00:00", prompt)
        self.assertIn("Attackers exploited the bug before the fix landed.", prompt)

    def test_system_prompt_demands_a_verbatim_span(self):
        client = _Client(_extraction())

        extract.extract(client, _article())

        system = client.messages.calls[0]["system"]
        self.assertEqual(system, extract.EXTRACT_SYSTEM)
        self.assertIn("verbatim", system)
        self.assertIn("discarded", system)

    def test_defaults_to_sonnet_and_honours_an_explicit_model(self):
        default_client = _Client(_extraction())
        opus_client = _Client(_extraction())

        extract.extract(default_client, _article())
        extract.extract(opus_client, _article(), model=llm.OPUS)

        self.assertEqual(default_client.messages.calls[0]["model"], llm.SONNET)
        self.assertEqual(opus_client.messages.calls[0]["model"], llm.OPUS)

    def test_accumulates_usage(self):
        tracker = llm.UsageTracker()
        client = _Client(_extraction(), _extraction())

        extract.extract(client, _article(), usage=tracker)
        extract.extract(client, _article(), usage=tracker)

        self.assertEqual(tracker.total.calls, 2)
        self.assertEqual(tracker.total.input_tokens, 22)
        self.assertEqual(tracker.total.output_tokens, 14)

    def test_returns_none_when_the_api_call_fails(self):
        client = _Client(_refusal())

        self.assertIsNone(extract.extract(client, _article()))

    def test_returns_none_when_nothing_parsed(self):
        client = _Client(None)

        self.assertIsNone(extract.extract(client, _article()))


if __name__ == "__main__":
    unittest.main()
