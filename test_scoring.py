"""Tests for scoring.py — deterministic entity-resolution candidate generation."""

import math
import unittest

from scoring import (
    SHORTLIST_FLOOR,
    SHORTLIST_SIZE,
    TITLE_DUP_THRESHOLD,
    Candidate,
    Signals,
    classify,
    score,
    shortlist,
)


def _signals(
    shared_cve=False,
    shared_product=False,
    shared_actor=False,
    shared_vendor=False,
    vendor_is_generic=False,
    fts_score=0.0,
    title_similarity=0.0,
    days_since_activity=0.0,
    same_kind=True,
    conflicting_vendor=False,
):
    return Signals(
        shared_cve=shared_cve,
        shared_product=shared_product,
        shared_actor=shared_actor,
        shared_vendor=shared_vendor,
        vendor_is_generic=vendor_is_generic,
        fts_score=fts_score,
        title_similarity=title_similarity,
        days_since_activity=days_since_activity,
        same_kind=same_kind,
        conflicting_vendor=conflicting_vendor,
    )


def _candidate(event_id=1, **signal_overrides):
    return Candidate(event_id=event_id, signals=_signals(**signal_overrides))


class TestScore(unittest.TestCase):

    def test_no_signals_scores_zero(self):
        self.assertEqual(score(_signals()), 0.0)

    def test_shared_cve_survives_six_months_of_decay(self):
        self.assertGreaterEqual(
            score(_signals(shared_cve=True, days_since_activity=200.0)), 1.0
        )

    def test_shared_actor_alone_decays_below_floor_after_200_days(self):
        self.assertLess(
            score(_signals(shared_actor=True, days_since_activity=200.0)),
            SHORTLIST_FLOOR,
        )

    def test_zero_days_applies_decay_factor_of_exactly_one(self):
        self.assertEqual(
            score(_signals(shared_actor=True, days_since_activity=0.0)), 0.40
        )

    def test_each_weight_contributes_its_documented_amount(self):
        cases = [
            ("product", _signals(shared_product=True), 0.45),
            ("actor", _signals(shared_actor=True), 0.40),
            ("vendor", _signals(shared_vendor=True), 0.30),
            (
                "generic vendor",
                _signals(shared_vendor=True, vendor_is_generic=True),
                0.05,
            ),
            ("fts full", _signals(fts_score=1.0), 0.35),
            ("fts half", _signals(fts_score=0.5), 0.175),
            ("title duplicate", _signals(title_similarity=1.0), 0.50),
        ]
        for name, signals, want in cases:
            with self.subTest(name):
                self.assertAlmostEqual(score(signals), want, places=9)

    def test_generic_vendor_alone_never_reaches_the_shortlist_floor(self):
        self.assertLess(
            score(_signals(shared_vendor=True, vendor_is_generic=True)), SHORTLIST_FLOOR
        )

    def test_title_similarity_contributes_only_at_or_above_threshold(self):
        cases = [
            ("exactly at threshold", TITLE_DUP_THRESHOLD, 0.50),
            ("just below threshold", 0.7999, 0.0),
            ("well above threshold", 0.95, 0.50),
        ]
        for name, similarity, want in cases:
            with self.subTest(name):
                self.assertAlmostEqual(
                    score(_signals(title_similarity=similarity)), want, places=9
                )

    def test_non_cve_signals_decay_exponentially_with_a_14_day_constant(self):
        got = score(_signals(shared_product=True, days_since_activity=14.0))
        self.assertAlmostEqual(got, 0.45 * math.exp(-1.0), places=9)

    def test_cve_arm_is_added_after_the_other_signals_decay(self):
        got = score(
            _signals(shared_cve=True, shared_actor=True, days_since_activity=1000.0)
        )
        self.assertAlmostEqual(got, 1.0, places=9)

    def test_combined_signals_are_capped_at_one(self):
        got = score(_signals(shared_cve=True, shared_product=True, shared_actor=True))
        self.assertEqual(got, 1.0)

    def test_uncapped_combination_below_one_is_left_alone(self):
        got = score(_signals(shared_product=True, shared_actor=True))
        self.assertAlmostEqual(got, 0.85, places=9)

    def test_negative_fts_score_never_produces_a_negative_score(self):
        self.assertEqual(score(_signals(fts_score=-1.0)), 0.0)

    def test_every_non_cve_arm_decays_at_the_same_rate(self):
        cases = [
            ("vendor", _signals(shared_vendor=True, days_since_activity=14.0), 0.30),
            (
                "generic vendor",
                _signals(
                    shared_vendor=True, vendor_is_generic=True, days_since_activity=14.0
                ),
                0.05,
            ),
            ("product", _signals(shared_product=True, days_since_activity=14.0), 0.45),
            ("actor", _signals(shared_actor=True, days_since_activity=14.0), 0.40),
            ("fts", _signals(fts_score=1.0, days_since_activity=14.0), 0.35),
            (
                "title duplicate",
                _signals(title_similarity=1.0, days_since_activity=14.0),
                0.50,
            ),
        ]
        for name, signals, fresh_weight in cases:
            with self.subTest(name):
                self.assertAlmostEqual(
                    score(signals), fresh_weight * math.exp(-1.0), places=9
                )

    def test_the_whole_non_cve_subtotal_decays_as_a_single_unit(self):
        signals = _signals(
            shared_vendor=True,
            shared_product=True,
            shared_actor=True,
            fts_score=1.0,
            title_similarity=1.0,
            days_since_activity=14.0,
        )

        self.assertAlmostEqual(score(signals), 2.00 * math.exp(-1.0), places=9)

    def test_the_duplicate_bonus_switches_on_at_exactly_eighty_percent(self):
        self.assertAlmostEqual(score(_signals(title_similarity=0.80)), 0.50, places=9)
        self.assertAlmostEqual(score(_signals(title_similarity=0.79)), 0.00, places=9)


class TestShortlist(unittest.TestCase):

    def test_no_candidates_yields_an_empty_shortlist(self):
        self.assertEqual(shortlist([]), [])

    def test_candidate_exactly_at_the_floor_is_included(self):
        got = shortlist([_candidate(event_id=7, shared_vendor=True)])

        self.assertEqual([c.event_id for c in got], [7])
        self.assertEqual(got[0].score, SHORTLIST_FLOOR)

    def test_candidate_just_below_the_floor_is_dropped(self):
        got = shortlist(
            [_candidate(event_id=7, shared_vendor=True, days_since_activity=0.01)]
        )

        self.assertEqual(got, [])

    def test_weak_candidates_are_dropped_while_strong_ones_survive(self):
        got = shortlist(
            [
                _candidate(event_id=1, shared_vendor=True, vendor_is_generic=True),
                _candidate(event_id=2, shared_product=True),
            ]
        )

        self.assertEqual([c.event_id for c in got], [2])

    def test_candidates_are_ordered_by_descending_score(self):
        got = shortlist(
            [
                _candidate(event_id=1, shared_vendor=True),
                _candidate(event_id=2, shared_cve=True),
                _candidate(event_id=3, shared_product=True),
            ]
        )

        self.assertEqual([c.event_id for c in got], [2, 3, 1])

    def test_equal_scores_are_ordered_by_ascending_event_id(self):
        got = shortlist(
            [
                _candidate(event_id=9, shared_product=True),
                _candidate(event_id=2, shared_product=True),
            ]
        )

        self.assertEqual([c.event_id for c in got], [2, 9])

    def test_shortlist_is_truncated_to_the_highest_scoring_five(self):
        candidates = [
            _candidate(event_id=i, shared_product=True, fts_score=i / 10)
            for i in range(7)
        ]

        got = shortlist(candidates)

        self.assertEqual(len(got), SHORTLIST_SIZE)
        self.assertEqual([c.event_id for c in got], [6, 5, 4, 3, 2])

    def test_returned_candidates_carry_their_computed_score(self):
        got = shortlist([_candidate(event_id=4, shared_product=True)])

        self.assertAlmostEqual(got[0].score, 0.45, places=9)
        self.assertEqual(got[0].signals, _signals(shared_product=True))

    def test_a_stale_prescored_candidate_is_rescored_from_its_signals(self):
        stale = Candidate(event_id=1, signals=_signals(shared_product=True), score=0.99)

        got = shortlist([stale])

        self.assertAlmostEqual(got[0].score, 0.45, places=9)


class TestClassify(unittest.TestCase):

    def test_no_candidates_at_all_means_a_new_event(self):
        self.assertEqual(classify([]), ("auto_new", None))

    def test_only_implausible_candidates_means_a_new_event(self):
        candidates = [
            _candidate(event_id=1, shared_vendor=True, vendor_is_generic=True)
        ]

        self.assertEqual(classify(candidates), ("auto_new", None))

    def test_a_lone_shared_cve_candidate_auto_matches(self):
        candidate = _candidate(event_id=3, shared_cve=True)

        decision, matched = classify([candidate])

        self.assertEqual(decision, "auto_match")
        self.assertEqual(matched.event_id, 3)
        self.assertEqual(matched.score, 1.0)

    def test_an_implausible_rival_does_not_block_auto_match(self):
        candidates = [
            _candidate(event_id=3, shared_cve=True),
            _candidate(event_id=4, shared_vendor=True, vendor_is_generic=True),
        ]

        decision, matched = classify(candidates)

        self.assertEqual(decision, "auto_match")
        self.assertEqual(matched.event_id, 3)

    def test_shared_cve_with_a_different_kind_is_adjudicated(self):
        candidate = _candidate(event_id=3, shared_cve=True, same_kind=False)

        decision, matched = classify([candidate])

        self.assertEqual(decision, "adjudicate")
        self.assertEqual(matched.event_id, 3)

    def test_shared_cve_with_a_conflicting_vendor_is_adjudicated(self):
        candidate = _candidate(event_id=3, shared_cve=True, conflicting_vendor=True)

        self.assertEqual(classify([candidate])[0], "adjudicate")

    def test_two_shared_cve_candidates_are_adjudicated(self):
        candidates = [
            _candidate(event_id=3, shared_cve=True),
            _candidate(event_id=4, shared_cve=True),
        ]

        decision, matched = classify(candidates)

        self.assertEqual(decision, "adjudicate")
        self.assertEqual(matched.event_id, 3)

    def test_a_lone_plausible_candidate_without_a_cve_is_adjudicated(self):
        decision, matched = classify([_candidate(event_id=5, shared_product=True)])

        self.assertEqual(decision, "adjudicate")
        self.assertEqual(matched.event_id, 5)

    def test_a_near_identical_title_marks_a_duplicate(self):
        candidate = _candidate(event_id=8, title_similarity=TITLE_DUP_THRESHOLD)

        decision, matched = classify([candidate])

        self.assertEqual(decision, "auto_duplicate")
        self.assertEqual(matched.event_id, 8)

    def test_a_title_just_below_the_duplicate_threshold_is_adjudicated(self):
        candidate = _candidate(event_id=8, shared_product=True, title_similarity=0.7999)

        self.assertEqual(classify([candidate])[0], "adjudicate")

    def test_auto_match_takes_precedence_over_auto_duplicate(self):
        candidate = _candidate(event_id=8, shared_cve=True, title_similarity=0.95)

        self.assertEqual(classify([candidate])[0], "auto_match")

    def test_duplicate_detection_looks_only_at_the_top_candidate(self):
        candidates = [
            _candidate(event_id=1, shared_product=True, shared_actor=True),
            _candidate(event_id=2, title_similarity=0.95),
        ]

        decision, matched = classify(candidates)

        self.assertEqual(decision, "adjudicate")
        self.assertEqual(matched.event_id, 1)

    def test_a_title_at_exactly_eighty_percent_is_a_duplicate(self):
        decision, matched = classify([_candidate(event_id=8, title_similarity=0.80)])

        self.assertEqual(decision, "auto_duplicate")
        self.assertEqual(matched.event_id, 8)

    def test_a_duplicate_title_is_judged_on_similarity_alone(self):
        cases = [
            ("different kind", {"same_kind": False}),
            ("conflicting vendor", {"conflicting_vendor": True}),
            ("every blocker at once", {"same_kind": False, "conflicting_vendor": True}),
            (
                "a shared cve that cannot auto-match",
                {"shared_cve": True, "same_kind": False},
            ),
            (
                "a shared cve blocked by its vendor",
                {"shared_cve": True, "conflicting_vendor": True},
            ),
        ]
        for name, blockers in cases:
            with self.subTest(name):
                candidate = _candidate(event_id=8, title_similarity=0.95, **blockers)

                self.assertEqual(classify([candidate])[0], "auto_duplicate")

    def test_a_stale_duplicate_title_drops_out_of_the_shortlist(self):
        candidate = _candidate(
            event_id=8, title_similarity=1.0, days_since_activity=60.0
        )

        self.assertEqual(classify([candidate]), ("auto_new", None))

    def test_the_adjudication_candidate_is_the_highest_scoring_one(self):
        candidates = [
            _candidate(event_id=1, shared_vendor=True),
            _candidate(event_id=2, shared_product=True, shared_actor=True),
            _candidate(event_id=3, shared_product=True),
        ]

        decision, matched = classify(candidates)

        self.assertEqual(decision, "adjudicate")
        self.assertEqual(matched.event_id, 2)


class TestPublishedContract(unittest.TestCase):

    def test_signals_default_to_no_evidence_of_a_link(self):
        self.assertEqual(
            Signals(),
            Signals(
                shared_cve=False,
                shared_product=False,
                shared_actor=False,
                shared_vendor=False,
                vendor_is_generic=False,
                fts_score=0.0,
                title_similarity=0.0,
                days_since_activity=0.0,
                same_kind=True,
                conflicting_vendor=False,
            ),
        )

    def test_a_freshly_built_candidate_is_unscored(self):
        self.assertEqual(Candidate(event_id=1, signals=Signals()).score, 0.0)

    def test_the_documented_thresholds_hold_their_published_values(self):
        self.assertEqual(SHORTLIST_FLOOR, 0.30)
        self.assertEqual(SHORTLIST_SIZE, 5)
        self.assertEqual(TITLE_DUP_THRESHOLD, 0.80)


if __name__ == "__main__":
    unittest.main()
