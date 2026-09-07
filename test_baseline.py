"""Tests for baseline.py — robust volume baselines."""

import unittest

from baseline import (
    MIN_HISTORY_DAYS,
    mad,
    median,
    render_facts_block,
    robust_z,
    verdict,
)

_SYMMETRIC = [-1.349] * 7 + [1.349] * 7

_ZERO_MAD_ODD = [0.0, 0.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0, 9.0]
_ZERO_MAD_EVEN = [0.0, 1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0]
_ZERO_MAD_FOURTEEN = [0.0, 1.0, 2.0, 3.0] + [5.0] * 8 + [9.0, 10.0]


class TestMedian(unittest.TestCase):
    def test_odd_length_returns_middle_value(self):
        self.assertEqual(median([5.0, 1.0, 3.0]), 3.0)

    def test_even_length_averages_the_two_middle_values(self):
        self.assertEqual(median([1.0, 2.0, 3.0, 6.0]), 2.5)

    def test_empty_history_has_no_median(self):
        self.assertIsNone(median([]))

    def test_single_element_is_its_own_median(self):
        self.assertEqual(median([7.0]), 7.0)

    def test_one_huge_outlier_barely_moves_the_median(self):
        calm = [3.0, 4.0, 5.0, 6.0, 7.0]
        spiked = [3.0, 4.0, 5.0, 6.0, 900.0]
        self.assertEqual(median(calm), 5.0)
        self.assertEqual(median(spiked), 5.0)
        self.assertEqual(sum(spiked) / len(spiked), 183.6)


class TestMad(unittest.TestCase):
    def test_mad_is_the_median_of_absolute_deviations_from_the_median(self):
        self.assertEqual(mad([1.0, 2.0, 3.0, 4.0, 100.0]), 1.0)

    def test_empty_history_has_no_mad(self):
        self.assertIsNone(mad([]))

    def test_identical_values_have_zero_spread(self):
        self.assertEqual(mad([4.0, 4.0, 4.0]), 0.0)

    def test_even_length_averages_the_two_middle_deviations(self):
        self.assertEqual(mad([0.0, 4.0, 6.0, 10.0]), 3.0)

    def test_deviations_are_absolute_so_sign_does_not_cancel(self):
        self.assertEqual(mad([-10.0, 0.0, 10.0]), 10.0)


class TestRobustZ(unittest.TestCase):
    def test_positive_deviation_scaled_by_mad(self):
        self.assertAlmostEqual(robust_z(10.0, [1.0, 2.0, 3.0, 4.0, 5.0]), 4.7215)

    def test_negative_deviation_gives_negative_z(self):
        self.assertAlmostEqual(robust_z(0.0, [4.0, 5.0, 6.0, 7.0, 8.0]), -4.047)

    def test_z_is_divided_by_the_mad_not_by_one(self):
        self.assertAlmostEqual(robust_z(9.0, [1.0, 3.0, 5.0, 7.0, 9.0]), 1.349)

    def test_today_at_the_median_is_zero(self):
        self.assertEqual(robust_z(5.0, [1.0, 3.0, 5.0, 7.0, 9.0]), 0.0)

    def test_empty_history_has_no_z(self):
        self.assertIsNone(robust_z(10.0, []))

    def test_zero_mad_falls_back_to_the_interquartile_range(self):
        history = [1.0, 5.0, 5.0, 5.0, 5.0, 5.0, 9.0, 9.0]
        self.assertEqual(mad(history), 0.0)
        self.assertAlmostEqual(robust_z(10.0, history), 2.27475125)

    def test_identical_history_gives_undefined_z_rather_than_raising(self):
        self.assertIsNone(robust_z(10.0, [4.0, 4.0, 4.0, 4.0]))

    def test_single_historical_value_gives_undefined_z(self):
        self.assertIsNone(robust_z(10.0, [4.0]))

    def test_quartiles_split_an_odd_history_around_the_excluded_middle(self):
        self.assertEqual(mad(_ZERO_MAD_ODD), 0.0)
        self.assertEqual(median(_ZERO_MAD_ODD), 5.0)
        self.assertAlmostEqual(robust_z(10.0, _ZERO_MAD_ODD), 1.0110005555)

    def test_iqr_fallback_keeps_its_sign_below_the_median(self):
        self.assertAlmostEqual(robust_z(0.0, _ZERO_MAD_ODD), -1.0110005555)

    def test_quartiles_average_the_two_middle_values_of_each_half(self):
        self.assertEqual(mad(_ZERO_MAD_EVEN), 0.0)
        self.assertEqual(median(_ZERO_MAD_EVEN), 5.0)
        self.assertAlmostEqual(robust_z(10.0, _ZERO_MAD_EVEN), 2.27475125)


class TestVerdictSufficiency(unittest.TestCase):
    def test_thirteen_days_is_not_enough_history(self):
        result = verdict("articles", 100.0, [float(n) for n in range(1, 14)])
        self.assertEqual(result.label, "insufficient_history")
        self.assertFalse(result.sufficient)

    def test_z_is_still_computed_when_history_is_short(self):
        result = verdict("articles", 100.0, [float(n) for n in range(1, 14)])
        self.assertAlmostEqual(result.robust_z, 20.9095)

    def test_fourteen_days_is_enough_history(self):
        result = verdict("articles", 100.0, [float(n) for n in range(1, 15)])
        self.assertTrue(result.sufficient)
        self.assertEqual(result.label, "exceptional")

    def test_minimum_history_days_is_fourteen(self):
        self.assertEqual(MIN_HISTORY_DAYS, 14)

    def test_empty_history_reports_no_statistics(self):
        result = verdict("articles", 5.0, [])
        self.assertIsNone(result.median)
        self.assertIsNone(result.mad)
        self.assertIsNone(result.robust_z)
        self.assertEqual(result.label, "insufficient_history")
        self.assertFalse(result.sufficient)

    def test_identical_history_is_undefined_not_normal(self):
        result = verdict("articles", 9.0, [4.0] * 14)
        self.assertIsNone(result.robust_z)
        self.assertEqual(result.label, "undefined")
        self.assertTrue(result.sufficient)

    def test_verdict_carries_the_metric_and_todays_value(self):
        result = verdict("cve_mentions", 2.0, _SYMMETRIC)
        self.assertEqual(result.metric, "cve_mentions")
        self.assertEqual(result.today, 2.0)
        self.assertEqual(result.median, 0.0)
        self.assertEqual(result.mad, 1.349)

    def test_zero_mad_verdict_reports_the_mad_not_the_fallback_scale(self):
        result = verdict("articles", 10.0, _ZERO_MAD_FOURTEEN)
        self.assertEqual(result.median, 5.0)
        self.assertEqual(result.mad, 0.0)
        self.assertAlmostEqual(result.robust_z, 2.27475125)
        self.assertEqual(result.label, "exceptional")
        self.assertTrue(result.sufficient)

    def test_zero_mad_verdict_labels_a_quiet_day_below_the_median(self):
        result = verdict("articles", 0.0, _ZERO_MAD_FOURTEEN)
        self.assertAlmostEqual(result.robust_z, -2.27475125)
        self.assertEqual(result.label, "very_quiet")

    def test_undefined_verdict_still_reports_median_and_mad(self):
        result = verdict("articles", 9.0, [4.0] * 14)
        self.assertEqual(result.median, 4.0)
        self.assertEqual(result.mad, 0.0)

    def test_verdict_is_immutable(self):
        result = verdict("articles", 2.0, _SYMMETRIC)
        with self.assertRaises(Exception):
            result.label = "normal"


class TestVerdictLabels(unittest.TestCase):
    def test_labels_by_magnitude_and_direction(self):
        cases = [
            (0.0, "normal"),
            (1.9, "normal"),
            (-1.9, "normal"),
            (2.0, "elevated"),
            (3.0, "elevated"),
            (3.9, "elevated"),
            (-2.0, "subdued"),
            (-3.9, "subdued"),
            (4.0, "exceptional"),
            (20.0, "exceptional"),
            (-4.0, "very_quiet"),
            (-20.0, "very_quiet"),
        ]
        for today, want in cases:
            with self.subTest(today=today):
                self.assertEqual(verdict("m", today, _SYMMETRIC).label, want)

    def test_elevated_boundary_sits_exactly_at_z_one(self):
        self.assertEqual(verdict("m", 2.0, _SYMMETRIC).robust_z, 1.0)
        self.assertEqual(verdict("m", -2.0, _SYMMETRIC).robust_z, -1.0)

    def test_exceptional_boundary_sits_exactly_at_z_two(self):
        self.assertEqual(verdict("m", 4.0, _SYMMETRIC).robust_z, 2.0)
        self.assertEqual(verdict("m", -4.0, _SYMMETRIC).robust_z, -2.0)


class TestRenderFactsBlock(unittest.TestCase):
    def test_exact_output_for_a_fixed_input(self):
        verdicts = [
            verdict("articles", 12.0, [4.0] * 7 + [6.0] * 7),
            verdict("cves", 1.0, []),
        ]
        want = (
            "baseline metrics=2 sufficient=no\n"
            "articles today=12.0 median=5.0 mad=1.0 z=4.7 exceptional\n"
            "cves today=1.0 median=n/a mad=n/a z=n/a insufficient_history"
        )
        self.assertEqual(render_facts_block(verdicts), want)

    def test_header_reports_sufficient_when_every_metric_has_a_baseline(self):
        block = render_facts_block([verdict("articles", 0.0, _SYMMETRIC)])
        self.assertEqual(
            block,
            "baseline metrics=1 sufficient=yes\n"
            "articles today=0.0 median=0.0 mad=1.3 z=0.0 normal",
        )

    def test_no_verdicts_renders_only_the_header(self):
        self.assertEqual(render_facts_block([]), "baseline metrics=0 sufficient=no")

    def test_z_is_rounded_to_one_decimal(self):
        block = render_facts_block([verdict("articles", 3.36, _SYMMETRIC)])
        self.assertIn("z=1.7 elevated", block)

    def test_header_is_insufficient_when_the_last_metric_alone_has_a_baseline(self):
        verdicts = [
            verdict("cves", 1.0, []),
            verdict("articles", 0.0, _SYMMETRIC),
        ]
        want = (
            "baseline metrics=2 sufficient=no\n"
            "cves today=1.0 median=n/a mad=n/a z=n/a insufficient_history\n"
            "articles today=0.0 median=0.0 mad=1.3 z=0.0 normal"
        )
        self.assertEqual(render_facts_block(verdicts), want)

    def test_undefined_verdict_renders_a_zero_mad_and_no_z(self):
        block = render_facts_block([verdict("articles", 9.0, [4.0] * 14)])
        self.assertEqual(
            block,
            "baseline metrics=1 sufficient=yes\n"
            "articles today=9.0 median=4.0 mad=0.0 z=n/a undefined",
        )

    def test_iqr_fallback_verdict_renders_a_zero_mad_with_a_finite_z(self):
        block = render_facts_block([verdict("articles", 10.0, _ZERO_MAD_FOURTEEN)])
        self.assertEqual(
            block,
            "baseline metrics=1 sufficient=yes\n"
            "articles today=10.0 median=5.0 mad=0.0 z=2.3 exceptional",
        )

    def test_negative_z_keeps_its_sign(self):
        block = render_facts_block([verdict("articles", -4.0, _SYMMETRIC)])
        self.assertIn("z=-2.0 very_quiet", block)


if __name__ == "__main__":
    unittest.main()
