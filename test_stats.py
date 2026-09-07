"""Tests for stats.py — the daily rollup that makes "busy week" falsifiable."""

import unittest
from datetime import date, datetime, timedelta, timezone

import baseline
import stats
import store

DAY = date(2026, 9, 7)
NOW = datetime(2026, 9, 7, 6, 0, tzinfo=timezone.utc)

_VARIED = [4, 5, 6, 5, 4, 5, 6, 5, 4, 5, 6, 5, 4, 5]
_IDENTICAL = [5] * 14
_ZERO_MAD = [0, 1, 2, 3] + [5] * 8 + [9, 10]


class _StatsTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)

    def _record(self, day=DAY, category="", now=NOW, **counters):
        stats.record_day(self.con, day, category=category, now=now, **counters)

    def _seed_history(self, values, *, metric="articles_new", day=DAY, category=""):
        for offset, value in enumerate(reversed(values), start=1):
            self._record(
                day=day - timedelta(days=offset), category=category, **{metric: value}
            )

    def _row(self, category, day=DAY):
        return self.con.execute(
            "SELECT * FROM daily_metrics WHERE day = ? AND category = ?",
            (day.isoformat(), category),
        ).fetchone()


class TestMetricNames(_StatsTest):
    def test_every_metric_is_a_column_of_daily_metrics(self):
        columns = {
            row[1] for row in self.con.execute("PRAGMA table_info(daily_metrics)")
        }
        self.assertEqual(set(stats.METRICS) - columns, set())

    def test_the_aggregate_category_is_not_a_metric(self):
        self.assertNotIn(stats.AGGREGATE_CATEGORY, stats.METRICS)


class TestRecordDay(_StatsTest):
    def test_an_unknown_counter_is_refused_by_name(self):
        with self.assertRaises(ValueError) as caught:
            self._record(articles_fetchd=3)

        self.assertIn("articles_fetchd", str(caught.exception))

    def test_an_unknown_counter_is_refused_before_anything_is_written(self):
        with self.assertRaises(ValueError):
            self._record(articles_fetched=3, nonsense=1)

        self.assertIsNone(self._row(""))

    def test_the_reserved_aggregate_category_cannot_be_recorded_directly(self):
        with self.assertRaises(ValueError) as caught:
            self._record(category=stats.AGGREGATE_CATEGORY, articles_fetched=3)

        self.assertIn(stats.AGGREGATE_CATEGORY, str(caught.exception))

    def test_given_counters_are_stored_against_the_day_and_category(self):
        self._record(category="Security", articles_fetched=12, actions_opened=2)

        row = self._row("Security")
        self.assertEqual(row["articles_fetched"], 12)
        self.assertEqual(row["actions_opened"], 2)

    def test_counters_that_were_not_given_stay_zero(self):
        self._record(articles_fetched=12)

        self.assertEqual(self._row("")["actions_opened"], 0)

    def test_a_rerun_replaces_the_counter_rather_than_adding_to_it(self):
        self._record(articles_fetched=12)
        self._record(articles_fetched=12)

        self.assertEqual(self._row("")["articles_fetched"], 12)

    def test_a_rerun_keeps_counters_it_does_not_mention(self):
        self._record(articles_fetched=12, actions_opened=2)
        self._record(actions_opened=5)

        row = self._row("")
        self.assertEqual(row["articles_fetched"], 12)
        self.assertEqual(row["actions_opened"], 5)

    def test_a_later_day_does_not_disturb_an_earlier_one(self):
        self._record(day=DAY - timedelta(days=1), articles_fetched=3)
        self._record(articles_fetched=9)

        self.assertEqual(self._row("", DAY - timedelta(days=1))["articles_fetched"], 3)

    def test_computed_at_records_the_given_time(self):
        self._record(articles_fetched=1)

        self.assertEqual(self._row("")["computed_at"], NOW.isoformat())

    def test_a_rerun_refreshes_computed_at(self):
        later = NOW + timedelta(hours=4)
        self._record(articles_fetched=1)
        self._record(now=later, articles_fetched=2)

        self.assertEqual(self._row("")["computed_at"], later.isoformat())

    def test_computed_at_defaults_to_the_current_time(self):
        stats.record_day(self.con, DAY, articles_fetched=1)

        stamped = datetime.fromisoformat(self._row("")["computed_at"])
        self.assertLess(abs((datetime.now(timezone.utc) - stamped).total_seconds()), 60)

    def test_the_write_is_committed(self):
        self._record(articles_fetched=4)
        self.con.rollback()

        self.assertEqual(self._row("")["articles_fetched"], 4)


class TestAggregateRow(_StatsTest):
    def test_a_single_category_is_mirrored_into_the_aggregate(self):
        self._record(category="Security", articles_fetched=12)

        self.assertEqual(self._row(stats.AGGREGATE_CATEGORY)["articles_fetched"], 12)

    def test_the_aggregate_sums_across_categories(self):
        self._record(category="Security", articles_fetched=12, actions_opened=2)
        self._record(category="AI", articles_fetched=5, actions_opened=1)

        row = self._row(stats.AGGREGATE_CATEGORY)
        self.assertEqual(row["articles_fetched"], 17)
        self.assertEqual(row["actions_opened"], 3)

    def test_rerunning_a_day_does_not_double_the_aggregate(self):
        self._record(category="Security", articles_fetched=12)
        self._record(category="AI", articles_fetched=5)
        self._record(category="Security", articles_fetched=12)

        self.assertEqual(self._row(stats.AGGREGATE_CATEGORY)["articles_fetched"], 17)

    def test_a_corrected_category_lowers_the_aggregate(self):
        self._record(category="Security", articles_fetched=12)
        self._record(category="Security", articles_fetched=4)

        self.assertEqual(self._row(stats.AGGREGATE_CATEGORY)["articles_fetched"], 4)

    def test_the_aggregate_covers_only_its_own_day(self):
        self._record(day=DAY - timedelta(days=1), articles_fetched=3)
        self._record(articles_fetched=9)

        self.assertEqual(self._row(stats.AGGREGATE_CATEGORY)["articles_fetched"], 9)

    def test_the_aggregate_carries_the_same_timestamp(self):
        self._record(articles_fetched=1)

        self.assertEqual(
            self._row(stats.AGGREGATE_CATEGORY)["computed_at"], NOW.isoformat()
        )

    def test_every_metric_is_summed(self):
        counters = {metric: index + 1 for index, metric in enumerate(stats.METRICS)}
        self._record(category="Security", **counters)
        self._record(category="AI", **counters)

        row = self._row(stats.AGGREGATE_CATEGORY)
        self.assertEqual(
            {metric: row[metric] for metric in stats.METRICS},
            {metric: value * 2 for metric, value in counters.items()},
        )


class TestCountsFor(_StatsTest):
    def test_a_day_with_nothing_recorded_is_empty(self):
        self.assertEqual(stats.counts_for(self.con, DAY), {})

    def test_each_category_reports_every_metric(self):
        self._record(category="Security", articles_fetched=12)

        counts = stats.counts_for(self.con, DAY)
        self.assertEqual(set(counts), {"Security", stats.AGGREGATE_CATEGORY})
        self.assertEqual(set(counts["Security"]), set(stats.METRICS))
        self.assertEqual(counts["Security"]["articles_fetched"], 12)
        self.assertEqual(counts["Security"]["actions_closed"], 0)

    def test_a_later_day_is_not_folded_into_the_requested_one(self):
        self._record(
            day=DAY + timedelta(days=1), category="Tomorrow", articles_fetched=3
        )
        self._record(category="AI", articles_fetched=9)

        self.assertEqual(
            set(stats.counts_for(self.con, DAY)), {"AI", stats.AGGREGATE_CATEGORY}
        )

    def test_only_the_requested_day_is_returned(self):
        self._record(
            day=DAY - timedelta(days=1), category="Security", articles_fetched=3
        )
        self._record(category="AI", articles_fetched=9)

        self.assertEqual(
            set(stats.counts_for(self.con, DAY)), {"AI", stats.AGGREGATE_CATEGORY}
        )


class TestHistory(_StatsTest):
    def _history(self, **kwargs):
        return stats.history(self.con, "articles_new", day=DAY, **kwargs)

    def test_an_unknown_metric_is_refused_by_name(self):
        with self.assertRaises(ValueError) as caught:
            stats.history(self.con, "articles_new; DROP TABLE events", day=DAY)

        self.assertIn("articles_new; DROP TABLE events", str(caught.exception))

    def test_no_rows_means_no_history(self):
        self.assertEqual(self._history(), [])

    def test_the_day_is_absent_from_its_own_history(self):
        self._record(articles_new=99)
        self._record(day=DAY - timedelta(days=1), articles_new=4)

        self.assertEqual(self._history(), [4.0])

    def test_values_are_ordered_oldest_first(self):
        self._record(day=DAY - timedelta(days=1), articles_new=1)
        self._record(day=DAY - timedelta(days=3), articles_new=3)
        self._record(day=DAY - timedelta(days=2), articles_new=2)

        self.assertEqual(self._history(), [3.0, 2.0, 1.0])

    def test_a_day_that_never_ran_is_a_missing_sample_not_a_zero(self):
        self._record(day=DAY - timedelta(days=1), articles_new=4)
        self._record(day=DAY - timedelta(days=3), articles_new=6)

        self.assertEqual(self._history(), [6.0, 4.0])

    def test_values_are_floats_so_the_baseline_never_divides_as_integers(self):
        self._record(day=DAY - timedelta(days=1), articles_new=4)

        self.assertIsInstance(self._history()[0], float)

    def test_a_recorded_zero_is_a_real_sample(self):
        self._record(day=DAY - timedelta(days=1), articles_new=0)

        self.assertEqual(self._history(), [0.0])

    def test_the_default_window_reaches_twenty_eight_days_back(self):
        self._record(day=DAY - timedelta(days=28), articles_new=7)

        self.assertEqual(self._history(), [7.0])

    def test_the_default_window_stops_short_of_twenty_nine_days_back(self):
        self._record(day=DAY - timedelta(days=29), articles_new=7)

        self.assertEqual(self._history(), [])

    def test_a_shorter_window_can_be_asked_for(self):
        self._record(day=DAY - timedelta(days=1), articles_new=1)
        self._record(day=DAY - timedelta(days=5), articles_new=5)

        self.assertEqual(self._history(days=3), [1.0])

    def test_the_aggregate_category_is_the_default(self):
        self._record(day=DAY - timedelta(days=1), category="Security", articles_new=4)
        self._record(day=DAY - timedelta(days=1), category="AI", articles_new=6)

        self.assertEqual(self._history(), [10.0])

    def test_a_single_category_can_be_asked_for(self):
        self._record(day=DAY - timedelta(days=1), category="Security", articles_new=4)
        self._record(day=DAY - timedelta(days=1), category="AI", articles_new=6)

        self.assertEqual(self._history(category="Security"), [4.0])

    def test_metrics_do_not_bleed_into_each_other(self):
        self._record(day=DAY - timedelta(days=1), articles_new=4, articles_fetched=90)

        self.assertEqual(self._history(), [4.0])


class TestVerdicts(_StatsTest):
    def _label(self, history, today, *, metric="articles_new"):
        self._seed_history(history, metric=metric)
        self._record(**{metric: today})

        return stats.verdicts(self.con, DAY, metrics=(metric,))[0].label

    def test_labels_for_each_shape_of_history(self):
        cases = [
            ("spike against a varied history", _VARIED, 20, "exceptional"),
            ("an ordinary day against a varied history", _VARIED, 5, "normal"),
            ("a mild dip against a varied history", _VARIED, 4, "subdued"),
            (
                "thirteen days is not enough to compare",
                _VARIED[:13],
                20,
                "insufficient_history",
            ),
            ("fourteen days is enough to compare", _VARIED, 20, "exceptional"),
            (
                "an identical history has no spread to measure",
                _IDENTICAL,
                9,
                "undefined",
            ),
            ("a zero mad history falls back to the iqr", _ZERO_MAD, 10, "exceptional"),
            (
                "a single sample cannot support a comparison",
                [5],
                20,
                "insufficient_history",
            ),
            (
                "no history at all cannot support a comparison",
                [],
                20,
                "insufficient_history",
            ),
        ]

        for name, history, today, expected in cases:
            with self.subTest(name):
                self.setUp()
                self.assertEqual(self._label(history, today), expected)

    def test_a_verdict_carries_the_metric_and_todays_value(self):
        self._seed_history(_VARIED)
        self._record(articles_new=20)

        result = stats.verdicts(self.con, DAY, metrics=("articles_new",))[0]
        self.assertEqual(result.metric, "articles_new")
        self.assertEqual(result.today, 20.0)
        self.assertEqual(result.median, 5.0)

    def test_every_metric_is_reported_in_order_by_default(self):
        self._record(articles_new=20)

        self.assertEqual(
            [item.metric for item in stats.verdicts(self.con, DAY)], list(stats.METRICS)
        )

    def test_a_day_whose_rollup_was_never_written_is_not_a_quiet_day(self):
        self._seed_history(_VARIED)

        result = stats.verdicts(self.con, DAY, metrics=("articles_new",))[0]

        self.assertIsNone(result.today)
        self.assertFalse(result.sufficient)
        self.assertEqual(result.label, "insufficient_history")

    def test_a_stored_day_of_zeros_still_reads_as_the_quiet_day_it_was(self):
        self._seed_history(_VARIED)
        self._record(articles_new=0)

        result = stats.verdicts(self.con, DAY, metrics=("articles_new",))[0]

        self.assertEqual(result.today, 0.0)
        self.assertTrue(result.sufficient)
        self.assertEqual(result.label, "very_quiet")

    def test_a_missing_rollup_says_so_in_the_block_a_prompt_reads(self):
        self._seed_history(_VARIED)

        block = stats.facts_block(self.con, DAY, metrics=("articles_new",))

        self.assertEqual(
            block,
            "baseline metrics=1 sufficient=no\n"
            "articles_new today=n/a median=n/a mad=n/a z=n/a insufficient_history",
        )

    def test_todays_value_is_read_from_the_requested_category(self):
        self._record(category="Security", articles_new=3)
        self._record(category="AI", articles_new=9)

        result = stats.verdicts(
            self.con, DAY, metrics=("articles_new",), category="Security"
        )
        self.assertEqual(result[0].today, 3.0)

    def test_the_history_is_read_from_the_requested_category(self):
        self._seed_history(_VARIED, category="Security")
        self._seed_history([99] * 14, category="AI")
        self._record(category="Security", articles_new=5)

        result = stats.verdicts(
            self.con, DAY, metrics=("articles_new",), category="Security"
        )
        self.assertEqual(result[0].median, 5.0)

    def test_verdicts_are_baseline_verdicts(self):
        self.assertIsInstance(
            stats.verdicts(self.con, DAY, metrics=("articles_new",))[0],
            baseline.Verdict,
        )


class TestFactsBlock(_StatsTest):
    def test_the_block_reports_one_line_per_metric_under_a_header(self):
        self._seed_history(_VARIED)
        self._record(articles_new=20)

        block = stats.facts_block(self.con, DAY, metrics=("articles_new",))
        self.assertEqual(
            block,
            "baseline metrics=1 sufficient=yes\narticles_new today=20.0 median=5.0 mad=0.5 z=20.2 exceptional",
        )

    def test_a_cold_start_reports_insufficient_history(self):
        self._record(articles_new=20)

        block = stats.facts_block(self.con, DAY, metrics=("articles_new",))
        self.assertIn("sufficient=no", block)
        self.assertIn("insufficient_history", block)

    def test_every_metric_is_reported_by_default(self):
        self._record(articles_new=20)

        block = stats.facts_block(self.con, DAY)
        self.assertIn(f"baseline metrics={len(stats.METRICS)}", block)
        for metric in stats.METRICS:
            self.assertIn(f"{metric} today=", block)

    def test_the_category_is_passed_through(self):
        self._record(category="Security", articles_new=3)
        self._record(category="AI", articles_new=9)

        block = stats.facts_block(
            self.con, DAY, metrics=("articles_new",), category="Security"
        )
        self.assertIn("articles_new today=3.0", block)


class TestBaselineRules(_StatsTest):
    def test_volume_claims_must_be_grounded_in_the_baseline_block(self):
        self.assertIn(
            "Any claim about volume or intensity must be grounded in the BASELINE block above; "
            "no adjective may be reached for that the numbers do not support.",
            stats.BASELINE_RULES,
        )

    def test_normal_is_neither_busy_nor_quiet(self):
        self.assertIn(
            'If a metric\'s verdict is "normal", the period is neither busy nor quiet for that metric '
            "and must not be described as either.",
            stats.BASELINE_RULES,
        )

    def test_insufficient_history_forbids_any_comparative_claim(self):
        self.assertIn(
            'If the verdicts say "insufficient_history", make no comparative claim at all: '
            "report the counts and say the baseline is not yet established.",
            stats.BASELINE_RULES,
        )


if __name__ == "__main__":
    unittest.main()
