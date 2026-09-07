"""Tests for schedule.py — daily digest emission windowing."""

import unittest
from datetime import datetime, time, timedelta, timezone

from schedule import DEFAULT_WINDOW, EmitWindow, should_emit


def _utc(day=2, hour=0, minute=0, second=0):
    return datetime(2026, 3, day, hour, minute, second, tzinfo=timezone.utc)


class TestInWindow(unittest.TestCase):

    def test_lower_bound_inclusive(self):
        decision, reason = should_emit(_utc(day=2, hour=4), _utc(day=1, hour=12))

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_upper_bound_inclusive(self):
        decision, reason = should_emit(_utc(day=2, hour=8), _utc(day=1, hour=12))

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_one_second_past_upper_bound_does_not_emit(self):
        decision, reason = should_emit(
            _utc(day=2, hour=8, second=1), _utc(day=1, hour=12)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")

    def test_upper_bound_excludes_the_first_microsecond_past_it(self):
        now = datetime(2026, 3, 2, 8, 0, 0, 1, tzinfo=timezone.utc)
        decision, reason = should_emit(now, _utc(day=1, hour=12))

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")

    def test_lower_bound_includes_the_first_microsecond_of_it(self):
        now = datetime(2026, 3, 2, 4, 0, 0, 1, tzinfo=timezone.utc)
        decision, reason = should_emit(now, _utc(day=1, hour=12))

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_one_second_before_lower_bound_does_not_emit(self):
        decision, reason = should_emit(
            _utc(day=2, hour=3, minute=59, second=59), _utc(day=1, hour=12)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")


class TestAlreadySentToday(unittest.TestCase):

    def test_same_day_emission_blocks_a_later_run(self):
        decision, reason = should_emit(_utc(day=2, hour=12), _utc(day=2, hour=7))

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")

    def test_same_day_emission_beats_the_window(self):
        decision, reason = should_emit(
            _utc(day=2, hour=4), _utc(day=2, hour=0, minute=30)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")

    def test_same_day_emission_beats_max_silence_recovery(self):
        window = EmitWindow(
            start=time(4, 0), end=time(8, 0), max_silence=timedelta(hours=1)
        )
        decision, reason = should_emit(
            _utc(day=2, hour=23), _utc(day=2, hour=0), window
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")

    def test_same_day_of_month_in_a_previous_month_does_not_block(self):
        decision, reason = should_emit(
            _utc(day=2, hour=12), datetime(2026, 2, 2, 12, 0, tzinfo=timezone.utc)
        )

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")

    def test_same_calendar_day_in_a_previous_year_does_not_block(self):
        decision, reason = should_emit(
            _utc(day=2, hour=12), datetime(2025, 3, 2, 12, 0, tzinfo=timezone.utc)
        )

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")

    def test_emission_dated_after_today_does_not_count_as_sent_today(self):
        decision, reason = should_emit(
            _utc(day=2, hour=12), datetime(2026, 3, 3, 12, 0, tzinfo=timezone.utc)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")

    def test_emission_yesterday_does_not_block(self):
        decision, reason = should_emit(_utc(day=2, hour=4), _utc(day=1, hour=4))

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")


class TestRecovery(unittest.TestCase):

    def test_thirty_hours_of_silence_recovers_outside_the_window(self):
        decision, reason = should_emit(_utc(day=2, hour=12), _utc(day=1, hour=6))

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")

    def test_silence_exactly_at_max_does_not_recover(self):
        decision, reason = should_emit(_utc(day=2, hour=12), _utc(day=1, hour=10))

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")

    def test_silence_one_second_past_max_recovers(self):
        decision, reason = should_emit(
            _utc(day=2, hour=12), _utc(day=1, hour=9, minute=59, second=59)
        )

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")

    def test_never_emitted_recovers_outside_the_window(self):
        decision, reason = should_emit(_utc(day=2, hour=12), None)

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")

    def test_never_emitted_reports_the_window_when_inside_it(self):
        decision, reason = should_emit(_utc(day=2, hour=4), None)

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_never_emitted_always_emits(self):
        for hour in range(0, 24, 4):
            with self.subTest(hour=hour):
                decision, _ = should_emit(_utc(day=2, hour=hour), None)

                self.assertTrue(decision)

    def test_window_beats_recovery_when_silence_also_exceeds_the_max(self):
        decision, reason = should_emit(_utc(day=3, hour=4), _utc(day=1, hour=1))

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_just_after_midnight_shortly_after_an_evening_send(self):
        decision, reason = should_emit(
            _utc(day=2, hour=0, minute=30), _utc(day=1, hour=23)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "outside_window")


class TestAwarenessRequired(unittest.TestCase):

    def test_naive_now_raises(self):
        with self.assertRaises(ValueError):
            should_emit(datetime(2026, 3, 2, 4, 0), _utc(day=1, hour=4))

    def test_naive_last_emission_raises(self):
        with self.assertRaises(ValueError):
            should_emit(_utc(day=2, hour=4), datetime(2026, 3, 1, 4, 0))

    def test_naive_now_error_names_the_offending_argument(self):
        with self.assertRaises(ValueError) as caught:
            should_emit(datetime(2026, 3, 2, 4, 0), _utc(day=1, hour=4))

        self.assertIn("now", str(caught.exception))

    def test_naive_last_emission_error_names_the_offending_argument(self):
        with self.assertRaises(ValueError) as caught:
            should_emit(_utc(day=2, hour=4), datetime(2026, 3, 1, 4, 0))

        self.assertIn("last_emission", str(caught.exception))

    def test_offset_input_is_judged_on_its_utc_instant(self):
        berlin = timezone(timedelta(hours=2))
        decision, reason = should_emit(
            datetime(2026, 3, 2, 9, 0, tzinfo=berlin), _utc(day=1, hour=4)
        )

        self.assertTrue(decision)
        self.assertEqual(reason, "in_window")

    def test_offset_input_is_dated_on_its_utc_calendar_day(self):
        karachi = timezone(timedelta(hours=5))
        decision, reason = should_emit(
            datetime(2026, 3, 3, 1, 30, tzinfo=karachi), _utc(day=2, hour=7)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")

    def test_offset_last_emission_is_dated_on_its_utc_calendar_day(self):
        karachi = timezone(timedelta(hours=5))
        decision, reason = should_emit(
            _utc(day=2, hour=22), datetime(2026, 3, 3, 1, 30, tzinfo=karachi)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")

    def test_negative_offset_last_emission_rolls_forward_a_utc_day(self):
        honolulu = timezone(timedelta(hours=-10))
        decision, reason = should_emit(
            _utc(day=3, hour=5), datetime(2026, 3, 2, 18, 0, tzinfo=honolulu)
        )

        self.assertFalse(decision)
        self.assertEqual(reason, "already_sent_today")


class TestEmitWindow(unittest.TestCase):

    def test_default_window_values(self):
        self.assertEqual(DEFAULT_WINDOW.start, time(4, 0))
        self.assertEqual(DEFAULT_WINDOW.end, time(8, 0))
        self.assertEqual(DEFAULT_WINDOW.max_silence, timedelta(hours=26))

    def test_window_is_frozen(self):
        with self.assertRaises(Exception):
            DEFAULT_WINDOW.start = time(5, 0)

    def test_custom_window_bounds_are_honoured(self):
        window = EmitWindow(
            start=time(18, 0), end=time(19, 0), max_silence=timedelta(days=7)
        )

        inside, inside_reason = should_emit(
            _utc(day=2, hour=18, minute=30), _utc(day=1, hour=4), window
        )
        outside, outside_reason = should_emit(
            _utc(day=2, hour=4), _utc(day=1, hour=4), window
        )

        self.assertTrue(inside)
        self.assertEqual(inside_reason, "in_window")
        self.assertFalse(outside)
        self.assertEqual(outside_reason, "outside_window")

    def test_window_fields_are_positional_in_declared_order(self):
        window = EmitWindow(time(18, 0), time(19, 0), timedelta(hours=3))

        self.assertEqual(window.start, time(18, 0))
        self.assertEqual(window.end, time(19, 0))
        self.assertEqual(window.max_silence, timedelta(hours=3))

    def test_custom_max_silence_is_honoured(self):
        window = EmitWindow(max_silence=timedelta(hours=2))
        decision, reason = should_emit(
            _utc(day=2, hour=12), _utc(day=1, hour=9), window
        )

        self.assertTrue(decision)
        self.assertEqual(reason, "recovery_max_silence")


if __name__ == "__main__":
    unittest.main()
