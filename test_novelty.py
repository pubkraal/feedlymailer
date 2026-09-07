"""Tests for novelty.py — gate 1 fact novelty rules."""

import dataclasses
import unittest

from novelty import Fact, is_novel


def _fact(key="exploitation_status", value="theoretical", numeric=None):
    return Fact(key=key, value=value, numeric=numeric)


class TestExploitationStatus(unittest.TestCase):

    def test_no_prior_value_is_first_assertion(self):
        self.assertEqual(
            is_novel(_fact(value="poc_public"), []),
            (True, "first_assertion"),
        )

    def test_forward_move_along_scale_is_novel(self):
        existing = [_fact(value="theoretical")]

        self.assertEqual(
            is_novel(_fact(value="poc_public"), existing),
            (True, "forward_transition"),
        )

    def test_backward_move_along_scale_is_not_novel(self):
        existing = [_fact(value="mass_exploitation")]

        self.assertEqual(
            is_novel(_fact(value="exploited_in_wild"), existing),
            (False, "backward_transition"),
        )

    def test_same_position_on_scale_is_duplicate(self):
        existing = [_fact(value="exploited_in_wild")]

        self.assertEqual(
            is_novel(_fact(value="exploited_in_wild"), existing),
            (False, "duplicate"),
        )

    def test_value_outside_the_scale_is_unknown_key(self):
        self.assertEqual(
            is_novel(_fact(value="rumoured"), []),
            (False, "unknown_key"),
        )

    def test_off_scale_existing_values_are_ignored(self):
        existing = [_fact(value="rumoured")]

        self.assertEqual(
            is_novel(_fact(value="theoretical"), existing),
            (True, "first_assertion"),
        )

    def test_highest_prior_position_is_the_comparison_basis(self):
        existing = [_fact(value="mass_exploitation"), _fact(value="theoretical")]

        self.assertEqual(
            is_novel(_fact(value="exploited_in_wild"), existing),
            (False, "backward_transition"),
        )

    def test_highest_prior_position_wins_when_it_is_not_the_most_recent(self):
        existing = [_fact(value="mass_exploitation"), _fact(value="poc_public")]

        self.assertEqual(
            is_novel(_fact(value="exploited_in_wild"), existing),
            (False, "backward_transition"),
        )

    def test_highest_prior_position_wins_when_it_is_not_the_first(self):
        existing = [_fact(value="theoretical"), _fact(value="mass_exploitation")]

        self.assertEqual(
            is_novel(_fact(value="exploited_in_wild"), existing),
            (False, "backward_transition"),
        )

    def test_value_outside_the_scale_is_unknown_key_despite_prior_values(self):
        existing = [_fact(value="poc_public")]

        self.assertEqual(
            is_novel(_fact(value="rumoured"), existing),
            (False, "unknown_key"),
        )

    def test_facts_under_other_keys_are_ignored(self):
        existing = [_fact(key="patch_status", value="mass_exploitation")]

        self.assertEqual(
            is_novel(_fact(value="poc_public"), existing),
            (True, "first_assertion"),
        )

    def test_each_forward_step_of_the_scale_is_novel(self):
        steps = [
            ("theoretical", "poc_public"),
            ("poc_public", "exploited_in_wild"),
            ("exploited_in_wild", "mass_exploitation"),
        ]

        for old, new in steps:
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    is_novel(_fact(value=new), [_fact(value=old)]),
                    (True, "forward_transition"),
                )


class TestPatchStatus(unittest.TestCase):

    def test_no_prior_value_is_first_assertion(self):
        self.assertEqual(
            is_novel(_fact(key="patch_status", value="unpatched"), []),
            (True, "first_assertion"),
        )

    def test_changed_value_is_novel(self):
        existing = [_fact(key="patch_status", value="unpatched")]

        self.assertEqual(
            is_novel(_fact(key="patch_status", value="patch_available"), existing),
            (True, "value_changed"),
        )

    def test_unchanged_value_is_duplicate(self):
        existing = [_fact(key="patch_status", value="patch_available")]

        self.assertEqual(
            is_novel(_fact(key="patch_status", value="patch_available"), existing),
            (False, "duplicate"),
        )

    def test_most_recent_value_is_the_comparison_basis(self):
        existing = [
            _fact(key="patch_status", value="patch_available"),
            _fact(key="patch_status", value="patch_withdrawn"),
        ]

        self.assertEqual(
            is_novel(_fact(key="patch_status", value="patch_available"), existing),
            (True, "value_changed"),
        )

    def test_reverting_to_the_current_value_is_a_duplicate(self):
        existing = [
            _fact(key="patch_status", value="patch_withdrawn"),
            _fact(key="patch_status", value="patch_available"),
        ]

        self.assertEqual(
            is_novel(_fact(key="patch_status", value="patch_available"), existing),
            (False, "duplicate"),
        )


class TestAttribution(unittest.TestCase):

    def test_no_prior_attribution_is_first_assertion(self):
        self.assertEqual(
            is_novel(_fact(key="attribution", value="APT29"), []),
            (True, "first_assertion"),
        )

    def test_competing_attribution_is_a_contradiction(self):
        existing = [_fact(key="attribution", value="APT29")]

        self.assertEqual(
            is_novel(_fact(key="attribution", value="Lazarus"), existing),
            (True, "contradiction"),
        )

    def test_repeated_attribution_is_a_duplicate(self):
        existing = [_fact(key="attribution", value="APT29")]

        self.assertEqual(
            is_novel(_fact(key="attribution", value="APT29"), existing),
            (False, "duplicate"),
        )

    def test_already_recorded_attribution_stays_duplicate_beside_a_competing_one(self):
        existing = [
            _fact(key="attribution", value="Lazarus"),
            _fact(key="attribution", value="APT29"),
        ]

        self.assertEqual(
            is_novel(_fact(key="attribution", value="APT29"), existing),
            (False, "duplicate"),
        )

    def test_attribution_matching_an_earlier_entry_is_a_duplicate(self):
        existing = [
            _fact(key="attribution", value="APT29"),
            _fact(key="attribution", value="Lazarus"),
        ]

        self.assertEqual(
            is_novel(_fact(key="attribution", value="APT29"), existing),
            (False, "duplicate"),
        )


SET_KEYS = (
    "affected_vendor",
    "affected_product",
    "victim_org",
    "advisory_issuer",
    "confirmed_by",
    "regulator_action",
)


class TestSetDifferenceKeys(unittest.TestCase):

    def test_unseen_value_is_first_assertion(self):
        for key in SET_KEYS:
            with self.subTest(key=key):
                existing = [_fact(key=key, value="known")]

                self.assertEqual(
                    is_novel(_fact(key=key, value="new"), existing),
                    (True, "first_assertion"),
                )

    def test_seen_value_is_duplicate(self):
        for key in SET_KEYS:
            with self.subTest(key=key):
                existing = [_fact(key=key, value="seen")]

                self.assertEqual(
                    is_novel(_fact(key=key, value="seen"), existing),
                    (False, "duplicate"),
                )

    def test_empty_knowledge_base_is_first_assertion(self):
        self.assertEqual(
            is_novel(_fact(key="victim_org", value="Acme"), []),
            (True, "first_assertion"),
        )

    def test_same_value_under_another_key_does_not_suppress(self):
        existing = [_fact(key="affected_vendor", value="Acme")]

        self.assertEqual(
            is_novel(_fact(key="victim_org", value="Acme"), existing),
            (True, "first_assertion"),
        )

    def test_match_anywhere_in_the_existing_values_is_duplicate(self):
        existing = [
            _fact(key="confirmed_by", value="CISA"),
            _fact(key="confirmed_by", value="NCSC"),
        ]

        self.assertEqual(
            is_novel(_fact(key="confirmed_by", value="CISA"), existing),
            (False, "duplicate"),
        )


class TestUnknownKeys(unittest.TestCase):

    def test_unrecognised_key_is_never_novel(self):
        self.assertEqual(
            is_novel(_fact(key="mood", value="tense"), []),
            (False, "unknown_key"),
        )


MAGNITUDE_KEYS = ("affected_count", "record_count", "ransom_amount")


def _count(value="1000", numeric=1000.0, key="affected_count"):
    return Fact(key=key, value=value, numeric=numeric)


class TestNumericMagnitudeKeys(unittest.TestCase):

    def test_no_prior_numeric_is_first_assertion(self):
        for key in MAGNITUDE_KEYS:
            with self.subTest(key=key):
                self.assertEqual(
                    is_novel(_count(key=key), []),
                    (True, "first_assertion"),
                )

    def test_missing_numeric_is_unknown_key(self):
        for key in MAGNITUDE_KEYS:
            with self.subTest(key=key):
                self.assertEqual(
                    is_novel(_count(key=key, numeric=None), []),
                    (False, "unknown_key"),
                )

    def test_existing_facts_without_a_numeric_are_ignored(self):
        existing = [_count(numeric=None)]

        self.assertEqual(
            is_novel(_count(numeric=5000.0), existing),
            (True, "first_assertion"),
        )

    def test_doubling_exactly_is_novel(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=2000.0), existing),
            (True, "magnitude_change"),
        )

    def test_just_under_doubling_is_insignificant(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=1999.0), existing),
            (False, "insignificant_change"),
        )

    def test_halving_exactly_is_novel(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=500.0), existing),
            (True, "magnitude_change"),
        )

    def test_just_over_halving_is_insignificant(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=501.0), existing),
            (False, "insignificant_change"),
        )

    def test_crossing_an_order_of_magnitude_upward_is_novel(self):
        existing = [_count(numeric=999.0)]

        self.assertEqual(
            is_novel(_count(numeric=1001.0), existing),
            (True, "magnitude_change"),
        )

    def test_largest_existing_numeric_is_the_comparison_basis(self):
        existing = [_count(numeric=100.0), _count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=1500.0), existing),
            (False, "insignificant_change"),
        )

    def test_largest_existing_numeric_wins_when_it_is_not_the_most_recent(self):
        existing = [_count(numeric=1000.0), _count(numeric=100.0)]

        self.assertEqual(
            is_novel(_count(numeric=1500.0), existing),
            (False, "insignificant_change"),
        )

    def test_repeating_the_same_count_is_insignificant(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=1000.0), existing),
            (False, "insignificant_change"),
        )

    def test_small_downward_move_across_an_order_of_magnitude_is_insignificant(self):
        existing = [_count(numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(numeric=999.0), existing),
            (False, "insignificant_change"),
        )

    def test_growth_from_zero_is_novel(self):
        existing = [_count(numeric=0.0)]

        self.assertEqual(
            is_novel(_count(numeric=1.0), existing),
            (True, "magnitude_change"),
        )

    def test_zero_repeated_is_insignificant(self):
        existing = [_count(numeric=0.0)]

        self.assertEqual(
            is_novel(_count(numeric=0.0), existing),
            (False, "insignificant_change"),
        )

    def test_collapse_to_zero_is_novel(self):
        existing = [_count(numeric=400.0)]

        self.assertEqual(
            is_novel(_count(numeric=0.0), existing),
            (True, "magnitude_change"),
        )

    def test_numerics_under_another_key_are_ignored(self):
        existing = [_count(key="record_count", numeric=1000.0)]

        self.assertEqual(
            is_novel(_count(key="ransom_amount", numeric=1500.0), existing),
            (True, "first_assertion"),
        )


def _cvss(numeric=7.0):
    return Fact(key="cvss_base", value=str(numeric), numeric=numeric)


class TestCVSSBase(unittest.TestCase):

    def test_no_prior_score_is_first_assertion(self):
        self.assertEqual(is_novel(_cvss(5.0), []), (True, "first_assertion"))

    def test_missing_numeric_is_unknown_key(self):
        fact = Fact(key="cvss_base", value="high", numeric=None)

        self.assertEqual(is_novel(fact, []), (False, "unknown_key"))

    def test_band_crossing_wins_over_a_small_delta(self):
        self.assertEqual(
            is_novel(_cvss(7.0), [_cvss(6.9)]),
            (True, "band_crossing"),
        )

    def test_band_crossing_is_reported_ahead_of_a_large_delta(self):
        self.assertEqual(
            is_novel(_cvss(8.0), [_cvss(6.5)]),
            (True, "band_crossing"),
        )

    def test_small_move_inside_a_band_is_insignificant(self):
        self.assertEqual(
            is_novel(_cvss(7.5), [_cvss(7.0)]),
            (False, "insignificant_change"),
        )

    def test_large_move_inside_a_band_is_a_magnitude_change(self):
        self.assertEqual(
            is_novel(_cvss(8.5), [_cvss(7.0)]),
            (True, "magnitude_change"),
        )

    def test_delta_of_exactly_one_is_a_magnitude_change(self):
        self.assertEqual(
            is_novel(_cvss(8.0), [_cvss(7.0)]),
            (True, "magnitude_change"),
        )

    def test_delta_just_under_one_is_insignificant(self):
        self.assertEqual(
            is_novel(_cvss(7.9), [_cvss(7.0)]),
            (False, "insignificant_change"),
        )

    def test_downward_magnitude_change_is_novel(self):
        self.assertEqual(
            is_novel(_cvss(7.2), [_cvss(8.9)]),
            (True, "magnitude_change"),
        )

    def test_band_edges_separate_neighbouring_scores(self):
        edges = [(0.0, 0.1), (3.9, 4.0), (6.9, 7.0), (8.9, 9.0)]

        for old, new in edges:
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    is_novel(_cvss(new), [_cvss(old)]),
                    (True, "band_crossing"),
                )

    def test_scores_inside_one_band_do_not_cross(self):
        pairs = [(0.1, 3.9), (4.0, 6.9), (7.0, 8.9), (9.0, 10.0)]

        for old, new in pairs:
            with self.subTest(old=old, new=new):
                self.assertEqual(
                    is_novel(_cvss(new), [_cvss(old)]),
                    (True, "magnitude_change"),
                )

    def test_identical_score_is_insignificant(self):
        self.assertEqual(
            is_novel(_cvss(9.8), [_cvss(9.8)]),
            (False, "insignificant_change"),
        )

    def test_largest_existing_score_is_the_comparison_basis(self):
        existing = [_cvss(3.0), _cvss(7.5)]

        self.assertEqual(
            is_novel(_cvss(7.6), existing),
            (False, "insignificant_change"),
        )

    def test_largest_existing_score_wins_when_it_is_not_the_most_recent(self):
        existing = [_cvss(7.5), _cvss(3.0)]

        self.assertEqual(
            is_novel(_cvss(7.6), existing),
            (False, "insignificant_change"),
        )

    def test_downward_band_crossing_is_novel(self):
        self.assertEqual(
            is_novel(_cvss(6.9), [_cvss(7.0)]),
            (True, "band_crossing"),
        )

    def test_existing_scores_without_a_numeric_are_ignored(self):
        existing = [Fact(key="cvss_base", value="unrated", numeric=None)]

        self.assertEqual(is_novel(_cvss(7.0), existing), (True, "first_assertion"))


class TestFact(unittest.TestCase):

    def test_numeric_defaults_to_none(self):
        self.assertIsNone(Fact(key="victim_org", value="Acme").numeric)

    def test_fact_is_immutable(self):
        fact = Fact(key="victim_org", value="Acme")

        with self.assertRaises(dataclasses.FrozenInstanceError):
            fact.value = "Other"


if __name__ == "__main__":
    unittest.main()
