"""Tests for emission.py — gate 2: only action-changing events reach the email."""

import unittest
from datetime import datetime, timedelta

from emission import ActionState, Change, action_delta, next_checkpoint, should_send

NOW = datetime(2026, 3, 4, 9, 0, 0)


def _action(
    action_id=1,
    fingerprint="fp-1",
    urgency="watch",
    state="open",
    created_at=NOW,
    last_emitted_at=None,
    emit_count=0,
    next_surface_at=None,
    superseded_by=None,
):
    return ActionState(
        action_id=action_id,
        fingerprint=fingerprint,
        urgency=urgency,
        state=state,
        created_at=created_at,
        last_emitted_at=last_emitted_at,
        emit_count=emit_count,
        next_surface_at=next_surface_at,
        superseded_by=superseded_by,
    )


class TestShouldSend(unittest.TestCase):
    def test_no_changes_means_no_email(self):
        self.assertFalse(should_send([]))

    def test_any_change_means_email(self):
        self.assertTrue(should_send([Change(action_id=1, kind="created", detail="x")]))


class TestActionDeltaEmpty(unittest.TestCase):
    def test_empty_before_and_after_yields_nothing(self):
        self.assertEqual(action_delta([], [], NOW), [])


class TestActionDeltaCreated(unittest.TestCase):
    def test_action_only_in_after_is_created(self):
        changes = action_delta([], [_action(action_id=7, urgency="now")], NOW)

        self.assertEqual([c.action_id for c in changes], [7])
        self.assertEqual(changes[0].kind, "created")
        self.assertIn("now", changes[0].detail)

    def test_action_only_in_before_is_ignored(self):
        self.assertEqual(action_delta([_action(action_id=7)], [], NOW), [])

    def test_a_new_action_that_is_live_is_created_whatever_live_means(self):
        for state in ("open", "snoozed"):
            with self.subTest(state=state):
                arrival = _action(
                    action_id=7,
                    state=state,
                    superseded_by=11,
                    next_surface_at=NOW,
                )

                changes = action_delta([], [arrival], NOW)

                self.assertEqual(
                    [(c.action_id, c.kind) for c in changes], [(7, "created")]
                )

    def test_an_action_nobody_ever_saw_live_is_no_change_at_all(self):
        for state in ("superseded", "completed", "expired", "dismissed"):
            with self.subTest(state=state):
                arrival = _action(
                    action_id=7,
                    state=state,
                    superseded_by=11,
                    next_surface_at=NOW,
                )

                self.assertEqual(action_delta([], [arrival], NOW), [])

    def test_changes_are_sorted_by_action_id(self):
        after = [_action(action_id=9), _action(action_id=2), _action(action_id=5)]

        changes = action_delta([], after, NOW)

        self.assertEqual([c.action_id for c in changes], [2, 5, 9])


class TestActionDeltaEscalation(unittest.TestCase):
    def test_every_rising_step_of_the_ladder_escalates(self):
        ladder = ["watch", "this_month", "this_week", "now"]

        for lower, higher in zip(ladder, ladder[1:]):
            with self.subTest(lower=lower, higher=higher):
                changes = action_delta(
                    [_action(urgency=lower)], [_action(urgency=higher)], NOW
                )

                self.assertEqual([c.kind for c in changes], ["escalated"])
                self.assertIn(higher, changes[0].detail)

    def test_skipping_rungs_still_escalates(self):
        changes = action_delta(
            [_action(urgency="watch")], [_action(urgency="now")], NOW
        )

        self.assertEqual([c.kind for c in changes], ["escalated"])

    def test_escalation_detail_reads_from_the_old_urgency_to_the_new(self):
        changes = action_delta(
            [_action(urgency="this_month")], [_action(urgency="this_week")], NOW
        )

        self.assertIn("this_month -> this_week", changes[0].detail)

    def test_falling_urgency_is_not_emitted(self):
        ladder = ["watch", "this_month", "this_week", "now"]

        for lower, higher in zip(ladder, ladder[1:]):
            with self.subTest(lower=lower, higher=higher):
                changes = action_delta(
                    [_action(urgency=higher)], [_action(urgency=lower)], NOW
                )

                self.assertEqual(changes, [])

    def test_unchanged_urgency_is_not_emitted(self):
        changes = action_delta(
            [_action(urgency="this_week")], [_action(urgency="this_week")], NOW
        )

        self.assertEqual(changes, [])


class TestActionDeltaSuperseded(unittest.TestCase):
    def test_newly_superseded_names_the_superseding_action(self):
        changes = action_delta(
            [_action(action_id=4)],
            [_action(action_id=4, state="superseded", superseded_by=11)],
            NOW,
        )

        self.assertEqual([c.kind for c in changes], ["superseded"])
        self.assertIn("11", changes[0].detail)

    def test_superseded_without_a_named_successor_still_reports(self):
        changes = action_delta(
            [_action()], [_action(state="superseded", superseded_by=None)], NOW
        )

        self.assertEqual([c.kind for c in changes], ["superseded"])
        self.assertNotIn("None", changes[0].detail)
        self.assertNotRegex(changes[0].detail, r"action\s*$")

    def test_supersession_reports_from_any_previously_unsuperseded_state(self):
        for state in ("open", "snoozed", "dismissed", "completed", "expired"):
            with self.subTest(state=state):
                changes = action_delta(
                    [_action(state=state)],
                    [_action(state="superseded", superseded_by=11)],
                    NOW,
                )

                self.assertEqual([c.kind for c in changes], ["superseded"])

    def test_already_superseded_is_not_re_emitted(self):
        changes = action_delta(
            [_action(state="superseded", superseded_by=11)],
            [_action(state="superseded", superseded_by=11)],
            NOW,
        )

        self.assertEqual(changes, [])

    def test_escalation_wins_over_supersession(self):
        changes = action_delta(
            [_action(urgency="watch")],
            [
                _action(
                    urgency="now",
                    state="superseded",
                    superseded_by=11,
                )
            ],
            NOW,
        )

        self.assertEqual(len(changes), 1)
        self.assertEqual(changes[0].kind, "escalated")


class TestActionDeltaClosed(unittest.TestCase):
    def test_open_action_reaching_a_terminal_state_is_closed(self):
        for state in ("completed", "expired"):
            with self.subTest(state=state):
                changes = action_delta(
                    [_action(state="open")], [_action(state=state)], NOW
                )

                self.assertEqual([c.kind for c in changes], ["closed"])
                self.assertIn(state, changes[0].detail)

    def test_dismissed_is_not_a_closure(self):
        """Only `kb.py actions dismiss` writes it, so it is the reader's own verdict.

        Telling them tomorrow that they can stop watching something they struck off
        themselves is not news. A completion is reported whatever wrote it, because
        `actions.close_for_event` writes that one too.
        """
        changes = action_delta(
            [_action(state="open")], [_action(state="dismissed")], NOW
        )

        self.assertEqual(changes, [])

    def test_closure_from_any_live_state_is_emitted(self):
        for state in ("open", "snoozed"):
            with self.subTest(state=state):
                changes = action_delta(
                    [_action(state=state)], [_action(state="completed")], NOW
                )

                self.assertEqual([c.kind for c in changes], ["closed"])

    def test_an_action_closed_before_this_run_is_not_reported_again(self):
        changes = action_delta(
            [_action(state="completed")], [_action(state="completed")], NOW
        )

        self.assertEqual(changes, [])

    def test_escalation_wins_over_closure(self):
        for state in ("completed", "expired"):
            with self.subTest(state=state):
                changes = action_delta(
                    [_action(urgency="watch", state="open")],
                    [_action(urgency="now", state=state)],
                    NOW,
                )

                self.assertEqual(len(changes), 1)
                self.assertEqual(changes[0].kind, "escalated")

    def test_supersession_wins_over_closure(self):
        changes = action_delta(
            [_action(state="open")],
            [_action(state="superseded", superseded_by=3)],
            NOW,
        )

        self.assertEqual([c.kind for c in changes], ["superseded"])


class TestActionDeltaAgeing(unittest.TestCase):
    def test_checkpoint_exactly_at_now_ages(self):
        state = _action(next_surface_at=NOW)

        changes = action_delta([state], [state], NOW)

        self.assertEqual([c.kind for c in changes], ["ageing"])

    def test_checkpoint_one_second_in_the_past_ages(self):
        state = _action(next_surface_at=NOW - timedelta(seconds=1))

        changes = action_delta([state], [state], NOW)

        self.assertEqual([c.kind for c in changes], ["ageing"])

    def test_checkpoint_one_second_in_the_future_does_not_age(self):
        state = _action(next_surface_at=NOW + timedelta(seconds=1))

        self.assertEqual(action_delta([state], [state], NOW), [])

    def test_action_without_a_checkpoint_does_not_age(self):
        state = _action(next_surface_at=None)

        self.assertEqual(action_delta([state], [state], NOW), [])

    def test_every_live_action_ages(self):
        for state_name in ("open", "snoozed"):
            with self.subTest(state=state_name):
                state = _action(state=state_name, next_surface_at=NOW)

                self.assertEqual(
                    [c.kind for c in action_delta([state], [state], NOW)], ["ageing"]
                )

    def test_an_action_out_of_play_does_not_age(self):
        for state_name in ("dismissed", "superseded", "completed", "expired"):
            with self.subTest(state=state_name):
                state = _action(state=state_name, next_surface_at=NOW)

                self.assertEqual(action_delta([state], [state], NOW), [])

    def test_ageing_detail_names_the_checkpoint_not_the_current_time(self):
        due = NOW - timedelta(days=2)
        state = _action(next_surface_at=due)

        changes = action_delta([state], [state], NOW)

        self.assertIn(due.isoformat(), changes[0].detail)
        self.assertNotIn(NOW.isoformat(), changes[0].detail)

    def test_an_action_that_reopens_while_already_due_ages(self):
        before = _action(state="snoozed", next_surface_at=NOW)
        after = _action(state="open", next_surface_at=NOW)

        changes = action_delta([before], [after], NOW)

        self.assertEqual([c.kind for c in changes], ["ageing"])

    def test_closure_wins_over_ageing(self):
        before = _action(state="open", next_surface_at=NOW)
        after = _action(state="completed", next_surface_at=NOW)

        changes = action_delta([before], [after], NOW)

        self.assertEqual([c.kind for c in changes], ["closed"])

    def test_falling_urgency_suppresses_ageing(self):
        before = _action(urgency="now", next_surface_at=NOW)
        after = _action(urgency="watch", next_surface_at=NOW)

        self.assertEqual(action_delta([before], [after], NOW), [])


class TestActionDeltaMixedSnapshots(unittest.TestCase):
    def test_each_action_contributes_at_most_one_change(self):
        before = [
            _action(action_id=3, urgency="watch"),
            _action(action_id=1, state="open"),
            _action(action_id=8),
        ]
        after = [
            _action(action_id=8, state="expired"),
            _action(action_id=3, urgency="now", state="superseded", superseded_by=9),
            _action(action_id=1, next_surface_at=NOW),
            _action(action_id=9, urgency="now"),
        ]

        changes = action_delta(before, after, NOW)

        self.assertEqual(
            [(c.action_id, c.kind) for c in changes],
            [(1, "ageing"), (3, "escalated"), (8, "closed"), (9, "created")],
        )
        self.assertTrue(should_send(changes))


class TestNextCheckpoint(unittest.TestCase):
    def test_never_emitted_has_no_checkpoint(self):
        for emit_count in (0, -1):
            with self.subTest(emit_count=emit_count):
                action = _action(emit_count=emit_count)

                self.assertIsNone(next_checkpoint(action, NOW))

    def test_ladder_widens_from_creation_for_the_first_two_emissions(self):
        cases = ((1, 3), (2, 7))

        for emit_count, days in cases:
            with self.subTest(emit_count=emit_count):
                action = _action(
                    emit_count=emit_count,
                    created_at=NOW,
                    last_emitted_at=NOW + timedelta(days=1),
                )

                self.assertEqual(
                    next_checkpoint(action, NOW), NOW + timedelta(days=days)
                )

    def test_from_the_third_emission_the_ladder_follows_the_last_emission(self):
        for emit_count in (3, 9):
            with self.subTest(emit_count=emit_count):
                action = _action(
                    emit_count=emit_count,
                    created_at=NOW,
                    last_emitted_at=NOW + timedelta(days=30),
                )

                self.assertEqual(next_checkpoint(action, NOW), NOW + timedelta(days=37))

    def test_missing_emission_timestamp_falls_back_to_creation(self):
        cases = ((3, 14), (4, 21))

        for emit_count, days in cases:
            with self.subTest(emit_count=emit_count):
                action = _action(
                    emit_count=emit_count, created_at=NOW, last_emitted_at=None
                )

                self.assertEqual(
                    next_checkpoint(action, NOW), NOW + timedelta(days=days)
                )

    def test_snoozed_actions_keep_a_checkpoint(self):
        action = _action(state="snoozed", emit_count=1, created_at=NOW)

        self.assertEqual(next_checkpoint(action, NOW), NOW + timedelta(days=3))

    def test_snoozed_actions_share_the_open_fallback_ladder(self):
        action = _action(
            state="snoozed", emit_count=3, created_at=NOW, last_emitted_at=None
        )

        self.assertEqual(next_checkpoint(action, NOW), NOW + timedelta(days=14))

    def test_actions_out_of_play_have_no_checkpoint(self):
        for state in ("superseded", "completed", "expired", "dismissed"):
            with self.subTest(state=state):
                action = _action(state=state, emit_count=1, created_at=NOW)

                self.assertIsNone(next_checkpoint(action, NOW))

    def test_a_late_first_emission_is_never_already_overdue(self):
        action = _action(emit_count=1, created_at=NOW)

        checkpoint = next_checkpoint(action, NOW + timedelta(days=30))

        self.assertEqual(checkpoint, NOW + timedelta(days=33))

    def test_a_late_second_emission_keeps_the_week_it_is_owed(self):
        action = _action(emit_count=2, created_at=NOW)

        checkpoint = next_checkpoint(action, NOW + timedelta(days=30))

        self.assertEqual(checkpoint, NOW + timedelta(days=37))

    def test_an_action_emitted_late_does_not_age_the_next_day(self):
        action = _action(emit_count=1, created_at=NOW)
        late = NOW + timedelta(days=8)
        emitted = _action(
            emit_count=1,
            created_at=NOW,
            last_emitted_at=late,
            next_surface_at=next_checkpoint(action, late),
        )

        changes = action_delta([emitted], [emitted], late + timedelta(days=1))

        self.assertEqual(changes, [])


if __name__ == "__main__":
    unittest.main()
