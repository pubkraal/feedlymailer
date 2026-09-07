"""Tests for urgency.py — derived urgency of recommended actions."""

import unittest
from datetime import date, timedelta

from urgency import URGENCY_ORDER, derive_urgency, is_escalation, rank

TODAY = date(2026, 3, 4)


def _urgency(facts=None, severity="unknown", deadline=None, today=TODAY):
    return derive_urgency(facts if facts is not None else {}, severity, deadline, today)


def _in_days(days):
    return TODAY + timedelta(days=days)


class TestUrgencyOrder(unittest.TestCase):
    def test_order_runs_from_least_to_most_urgent(self):
        self.assertEqual(URGENCY_ORDER, ("watch", "this_month", "this_week", "now"))


class TestRank(unittest.TestCase):
    def test_rank_increases_with_urgency(self):
        cases = [("watch", 0), ("this_month", 1), ("this_week", 2), ("now", 3)]
        for urgency, expected in cases:
            with self.subTest(urgency=urgency):
                self.assertEqual(rank(urgency), expected)

    def test_rank_rejects_an_unknown_urgency(self):
        with self.assertRaises(ValueError):
            rank("yesterday")


class TestIsEscalation(unittest.TestCase):
    def test_escalation_only_when_urgency_increases(self):
        cases = [
            ("watch", "now", True),
            ("watch", "this_month", True),
            ("this_month", "this_week", True),
            ("now", "watch", False),
            ("this_week", "this_month", False),
            ("now", "now", False),
            ("watch", "watch", False),
        ]
        for old, new, expected in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(is_escalation(old, new), expected)

    def test_escalation_rejects_an_unknown_urgency(self):
        with self.assertRaises(ValueError):
            is_escalation("watch", "yesterday")


class TestDeriveUrgencyFallback(unittest.TestCase):
    def test_no_facts_and_no_deadline_is_watch(self):
        self.assertEqual(_urgency(), "watch")

    def test_unrecognised_fact_values_fall_through_to_watch(self):
        facts = {
            "exploitation_status": "garbage",
            "kev_listed": "maybe",
            "patch_status": "vendor_silent",
        }
        self.assertEqual(_urgency(facts=facts, severity="critical"), "watch")


class TestDeriveUrgencyThisMonth(unittest.TestCase):
    def test_patch_available_below_critical_is_this_month(self):
        for severity in ("unknown", "info", "low", "medium", "high"):
            with self.subTest(severity=severity):
                self.assertEqual(
                    _urgency(
                        facts={"patch_status": "patch_available"}, severity=severity
                    ),
                    "this_month",
                )

    def test_deadline_at_the_ninety_day_edge_is_this_month(self):
        self.assertEqual(_urgency(deadline=_in_days(90)), "this_month")

    def test_deadline_beyond_ninety_days_is_watch(self):
        self.assertEqual(_urgency(deadline=_in_days(91)), "watch")

    def test_deadline_just_past_the_now_window_is_this_month(self):
        self.assertEqual(_urgency(deadline=_in_days(8)), "this_month")

    def test_deadline_already_past_does_not_produce_this_month(self):
        self.assertEqual(_urgency(deadline=_in_days(-1)), "watch")


class TestDeriveUrgencyThisWeek(unittest.TestCase):
    def test_public_proof_of_concept_is_this_week(self):
        self.assertEqual(
            _urgency(facts={"exploitation_status": "poc_public"}), "this_week"
        )

    def test_public_proof_of_concept_outranks_an_available_patch(self):
        facts = {"exploitation_status": "poc_public", "patch_status": "patch_available"}
        self.assertEqual(_urgency(facts=facts), "this_week")

    def test_patch_available_for_a_critical_is_this_week(self):
        self.assertEqual(
            _urgency(facts={"patch_status": "patch_available"}, severity="critical"),
            "this_week",
        )

    def test_critical_severity_alone_is_not_this_week(self):
        self.assertEqual(_urgency(severity="critical"), "watch")

    def test_this_week_outranks_a_ninety_day_deadline(self):
        self.assertEqual(
            _urgency(
                facts={"exploitation_status": "poc_public"}, deadline=_in_days(90)
            ),
            "this_week",
        )

    def test_patch_available_for_a_critical_outranks_a_ninety_day_deadline(self):
        self.assertEqual(
            _urgency(
                facts={"patch_status": "patch_available"},
                severity="critical",
                deadline=_in_days(90),
            ),
            "this_week",
        )


class TestDeriveUrgencyNow(unittest.TestCase):
    def test_active_exploitation_is_now(self):
        for status in ("exploited_in_wild", "mass_exploitation"):
            with self.subTest(status=status):
                self.assertEqual(_urgency(facts={"exploitation_status": status}), "now")

    def test_kev_listing_is_now(self):
        self.assertEqual(_urgency(facts={"kev_listed": "true"}), "now")

    def test_kev_not_listed_is_not_now(self):
        self.assertEqual(_urgency(facts={"kev_listed": "false"}), "watch")

    def test_exploitation_in_the_wild_outranks_an_available_patch(self):
        facts = {
            "exploitation_status": "exploited_in_wild",
            "patch_status": "patch_available",
        }
        self.assertEqual(_urgency(facts=facts), "now")

    def test_deadline_today_is_now(self):
        self.assertEqual(_urgency(deadline=TODAY), "now")

    def test_deadline_at_the_seven_day_edge_is_now(self):
        self.assertEqual(_urgency(deadline=_in_days(7)), "now")

    def test_deadline_eight_days_out_is_not_now(self):
        self.assertEqual(_urgency(deadline=_in_days(8)), "this_month")

    def test_deadline_already_past_does_not_produce_now(self):
        facts = {"patch_status": "patch_available"}
        self.assertEqual(_urgency(facts=facts, deadline=_in_days(-1)), "this_month")

    def test_imminent_deadline_outranks_a_public_proof_of_concept(self):
        self.assertEqual(
            _urgency(facts={"exploitation_status": "poc_public"}, deadline=_in_days(3)),
            "now",
        )

    def test_imminent_deadline_outranks_an_available_patch(self):
        self.assertEqual(
            _urgency(
                facts={"patch_status": "patch_available"},
                severity="critical",
                deadline=_in_days(3),
            ),
            "now",
        )

    def test_kev_listing_outranks_an_available_patch(self):
        facts = {"kev_listed": "true", "patch_status": "patch_available"}
        self.assertEqual(_urgency(facts=facts, severity="critical"), "now")

    def test_kev_listing_outranks_a_public_proof_of_concept(self):
        facts = {"kev_listed": "true", "exploitation_status": "poc_public"}
        self.assertEqual(_urgency(facts=facts), "now")

    def test_kev_listing_outranks_a_ninety_day_deadline(self):
        self.assertEqual(
            _urgency(facts={"kev_listed": "true"}, deadline=_in_days(90)), "now"
        )

    def test_active_exploitation_outranks_a_patch_for_a_critical(self):
        facts = {
            "exploitation_status": "exploited_in_wild",
            "patch_status": "patch_available",
        }
        self.assertEqual(_urgency(facts=facts, severity="critical"), "now")


if __name__ == "__main__":
    unittest.main()
