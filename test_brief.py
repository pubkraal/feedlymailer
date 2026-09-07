"""Tests for brief.py — the action-led shadow brief.

The brief answers one question: what should the reader do? Every test here is
either about *placement* (the emission ladder deciding where an action lands, or
that it lands nowhere) or about *restraint* (no invented urgency, no invented
verification, no volume claim the baseline has not earned).
"""

import unittest
from datetime import date, datetime, timedelta, timezone

import actions
import brief
import emission
import events
import store

NOW = datetime(2026, 9, 7, 12, 0, tzinfo=timezone.utc)
DAY = date(2026, 9, 15)

SPAN = "Fortinet has released FortiOS 7.4.7 to address the flaw"
CONDITION = "If you run Fortinet FortiGate with SSL-VPN exposed"
TEXT = "Apply FortiOS 7.4.7 or later"
VERIFICATION = "Confirm your build is >= 7.4.7"
WHY = "RATIONALE-MARKER a pre-auth flaw is fixed in 7.4.7"

# Words a brief may only reach for once the baseline has earned them, plus the
# alarm vocabulary a quiet morning must never invent.
VOLUME_WORDS = (
    "busy",
    "quiet",
    "surge",
    "spike",
    "unprecedented",
    "wave",
    "flurry",
    "escalating",
    "critical",
    "urgent",
    "alarming",
)


class _BriefTest(unittest.TestCase):

    def setUp(self):
        self.con = store.connect(":memory:")
        self.addCleanup(self.con.close)
        store.migrate(self.con)
        self.run_id = store.start_run(self.con, NOW)
        self.next_id = 0

    def _article(self, article_id="a1"):
        article = {
            "id": article_id,
            "url": f"https://example.com/{article_id}",
            "title": "A flaw",
            "source": "Dark Reading",
            "snippet": "snippet",
        }
        store.upsert_article(self.con, article, self.run_id, NOW)

        return article

    def _event(self, title="FortiOS SSL-VPN pre-auth flaw", article_id="a1"):
        return events.create(
            self.con,
            title=title,
            kind="vulnerability",
            severity="high",
            article=self._article(article_id),
            run_id=self.run_id,
            now=NOW,
        )

    def _action(
        self,
        *,
        event_id=None,
        condition=CONDITION,
        text=TEXT,
        verification=VERIFICATION,
        why=WHY,
        urgency="now",
        state="open",
        created_at=NOW,
        action_class="patch",
    ):
        self.next_id += 1
        self.con.execute(
            "INSERT INTO actions (action_id, event_id, condition, text, verification,"
            " why, fingerprint, action_class, urgency, state, created_at, expires_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                self.next_id,
                event_id,
                condition,
                text,
                verification,
                why,
                f"fp-{self.next_id}",
                action_class,
                urgency,
                state,
                created_at.isoformat(),
                (created_at + timedelta(days=30)).isoformat(),
            ),
        )
        self.con.commit()

        return self.next_id

    def _change(self, action_id, kind, detail="detail"):
        return emission.Change(action_id=action_id, kind=kind, detail=detail)

    def _assemble(
        self, changes=(), expired=(), day=DAY, baseline_block="", degraded=False
    ):
        return brief.assemble(
            self.con,
            changes=list(changes),
            expired=list(expired),
            day=day,
            baseline_block=baseline_block,
            degraded=degraded,
        )


class TestPlacement(_BriefTest):

    def test_a_created_action_lands_in_its_own_urgency_block(self):
        for urgency in ("now", "this_week", "this_month", "watch"):
            with self.subTest(urgency=urgency):
                action_id = self._action(urgency=urgency)
                assembled = self._assemble([self._change(action_id, "created")])

                self.assertEqual(
                    [item.action["action_id"] for item in getattr(assembled, urgency)],
                    [action_id],
                )

    def test_an_escalated_action_lands_in_its_new_urgency_block(self):
        action_id = self._action(urgency="this_week")

        assembled = self._assemble([self._change(action_id, "escalated")])

        self.assertEqual(
            [item.action["action_id"] for item in assembled.this_week], [action_id]
        )
        self.assertEqual(assembled.now, [])

    def test_an_ageing_action_lands_in_still_open_and_not_in_an_urgency_block(self):
        action_id = self._action(urgency="now")

        assembled = self._assemble([self._change(action_id, "ageing")])

        self.assertEqual(
            [item.action["action_id"] for item in assembled.still_open], [action_id]
        )
        self.assertEqual(assembled.now, [])

    def test_a_closed_or_superseded_action_lands_in_closed(self):
        for kind in ("closed", "superseded"):
            with self.subTest(kind=kind):
                action_id = self._action(state="completed")
                assembled = self._assemble([self._change(action_id, kind)])

                self.assertEqual(
                    [item.action["action_id"] for item in assembled.closed], [action_id]
                )

    def test_an_action_that_escalated_and_died_in_one_run_is_not_a_live_instruction(
        self,
    ):
        """One run can lift an action's urgency and then kill it.

        `actions._apply` escalates before it lands a supersession, and `close_for_event`
        runs after both; Gate 2 ranks an escalation above either, so the brief is handed
        an `escalated` change for a row the reader can no longer act on. Rendering that
        in the Now block puts a dead instruction above its own replacement.
        """
        for state in ("superseded", "completed", "expired", "dismissed"):
            with self.subTest(state=state):
                action_id = self._action(urgency="now", state=state)

                assembled = self._assemble([self._change(action_id, "escalated")])

                self.assertEqual(assembled.now, [])
                self.assertEqual(
                    [item.action["action_id"] for item in assembled.closed], [action_id]
                )

    def test_a_dead_action_is_never_reported_as_still_open(self):
        action_id = self._action(urgency="now", state="expired")

        assembled = self._assemble([self._change(action_id, "ageing")])

        self.assertEqual(assembled.still_open, [])
        self.assertEqual(
            [item.action["action_id"] for item in assembled.closed], [action_id]
        )

    def test_the_closed_line_says_what_ended_it_not_how_its_urgency_moved(self):
        action_id = self._action(urgency="now", state="superseded")
        successor = self._action(urgency="now", text="Apply FortiOS 7.4.8 or later")
        self.con.execute(
            "UPDATE actions SET superseded_by = ? WHERE action_id = ?",
            (successor, action_id),
        )
        self.con.commit()

        assembled = self._assemble(
            [self._change(action_id, "escalated", "urgency watch -> now")]
        )
        rendered = brief.render_text(assembled)

        self.assertIn(f"superseded by action {successor}", rendered)
        self.assertNotIn("urgency watch -> now", rendered)
        self.assertNotIn(brief.ESCALATED_PREFIX, rendered)

    def test_a_dead_action_with_no_successor_is_reported_by_its_state(self):
        action_id = self._action(urgency="now", state="completed")

        assembled = self._assemble([self._change(action_id, "escalated")])

        self.assertIn("closed as completed", brief.render_text(assembled))

    def test_an_open_action_with_no_change_appears_nowhere(self):
        self._action(urgency="now")

        assembled = self._assemble([])

        self.assertEqual(
            (assembled.now, assembled.still_open, assembled.closed),
            ([], [], []),
        )
        self.assertNotIn(TEXT, brief.render_text(assembled))

    def test_a_change_kind_the_ladder_does_not_know_is_rendered_nowhere(self):
        action_id = self._action(urgency="now")

        assembled = self._assemble([self._change(action_id, "reworded")])

        self.assertEqual(
            (assembled.now, assembled.still_open, assembled.closed),
            ([], [], []),
        )

    def test_a_change_naming_an_action_that_is_gone_is_skipped(self):
        assembled = self._assemble([self._change(4242, "created")])

        self.assertEqual(assembled.now, [])

    def test_each_item_carries_its_change(self):
        action_id = self._action()
        change = self._change(action_id, "created")

        assembled = self._assemble([change])

        self.assertEqual(assembled.now[0].change, change)

    def test_an_item_carries_its_event_row_as_the_citation(self):
        event_id = self._event()
        action_id = self._action(event_id=event_id)

        assembled = self._assemble([self._change(action_id, "created")])

        self.assertEqual(
            assembled.now[0].event["title"], "FortiOS SSL-VPN pre-auth flaw"
        )

    def test_an_action_with_no_event_carries_an_empty_citation(self):
        action_id = self._action(event_id=None)

        assembled = self._assemble([self._change(action_id, "created")])

        self.assertEqual(assembled.now[0].event, {})

    def test_an_item_knows_how_many_days_old_its_action_is(self):
        action_id = self._action()

        assembled = self._assemble([self._change(action_id, "created")])

        self.assertEqual(assembled.now[0].action["age_days"], 8)

    def test_the_expired_rows_are_carried_through_untouched(self):
        expired = [{"action_id": 9, "text": TEXT}]

        self.assertEqual(self._assemble(expired=expired).expired, expired)

    def test_the_baseline_block_is_carried_through_untouched(self):
        self.assertEqual(self._assemble(baseline_block="numbers").baseline, "numbers")

    def test_the_day_may_be_a_datetime(self):
        action_id = self._action()

        assembled = self._assemble(
            [self._change(action_id, "created")],
            day=datetime(2026, 9, 15, 4, 0, tzinfo=timezone.utc),
        )

        self.assertEqual(assembled.now[0].action["age_days"], 8)


class TestQuiet(_BriefTest):

    def test_nothing_at_all_is_a_quiet_brief(self):
        self.assertTrue(self._assemble().quiet)

    def test_an_ageing_reminder_alone_is_still_quiet(self):
        action_id = self._action()

        assembled = self._assemble([self._change(action_id, "ageing")])

        self.assertTrue(assembled.quiet)
        self.assertEqual(len(assembled.still_open), 1)

    def test_a_created_escalated_closed_or_superseded_action_is_not_quiet(self):
        for kind in ("created", "escalated", "closed", "superseded"):
            with self.subTest(kind=kind):
                action_id = self._action()
                self.assertFalse(self._assemble([self._change(action_id, kind)]).quiet)

    def test_an_expired_action_alone_is_not_quiet(self):
        self.assertFalse(self._assemble(expired=[{"text": TEXT}]).quiet)

    def test_a_change_that_lands_nowhere_leaves_the_brief_quiet(self):
        action_id = self._action()

        self.assertTrue(self._assemble([self._change(action_id, "reworded")]).quiet)


class TestDegraded(_BriefTest):
    """A brief about a run whose action stage died says so instead of claiming quiet."""

    def test_a_degraded_brief_is_never_quiet(self):
        self.assertFalse(self._assemble(degraded=True).quiet)

    def test_a_degraded_brief_leads_with_the_warning_not_the_quiet_line(self):
        rendered = brief.render_text(self._assemble(degraded=True))

        self.assertIn(brief.DEGRADED_LINE, rendered)
        self.assertNotIn(brief.QUIET_LINE, rendered)

    def test_the_warning_survives_a_brief_that_has_content(self):
        action_id = self._action()

        assembled = self._assemble([self._change(action_id, "created")], degraded=True)

        self.assertIn(brief.DEGRADED_LINE, brief.render_text(assembled))
        self.assertIn(brief.DEGRADED_LINE, brief.render_html(assembled, {}))

    def test_the_subject_of_a_degraded_brief_says_it_is_incomplete(self):
        self.assertIn(
            brief.DEGRADED_MARK, brief.subject(self._assemble(degraded=True), DAY)
        )

    def test_an_ordinary_brief_says_nothing_about_being_incomplete(self):
        assembled = self._assemble()

        self.assertNotIn(brief.DEGRADED_MARK, brief.subject(assembled, DAY))
        self.assertNotIn(brief.DEGRADED_LINE, brief.render_html(assembled, {}))


class TestRenderText(_BriefTest):

    def _rendered(self, changes=(), **kwargs):
        return brief.render_text(self._assemble(changes, **kwargs))

    def test_an_action_renders_its_four_parts_and_its_citation(self):
        event_id = self._event()
        action_id = self._action(event_id=event_id)

        text = self._rendered([self._change(action_id, "created")])

        for part in (CONDITION, TEXT, VERIFICATION, WHY):
            self.assertIn(part, text)

        self.assertIn(f"FortiOS SSL-VPN pre-auth flaw (event {event_id})", text)

    def test_an_action_with_no_verification_renders_no_verification_line(self):
        action_id = self._action(verification=None)

        text = self._rendered([self._change(action_id, "created")])

        self.assertIn(TEXT, text)
        self.assertNotIn("Verification", text)
        self.assertNotIn("no verification", text.lower())

    def test_an_action_with_no_why_renders_no_rationale_line(self):
        action_id = self._action(why=None)

        text = self._rendered([self._change(action_id, "created")])

        self.assertIn(TEXT, text)
        self.assertNotIn("Why:", text)

    def test_an_action_with_no_event_renders_no_citation_line(self):
        action_id = self._action(event_id=None)

        text = self._rendered([self._change(action_id, "created")])

        self.assertNotIn("Event:", text)

    def test_an_escalation_is_prefixed_and_a_first_emission_is_not(self):
        escalated = self._action(urgency="now")
        created = self._action(urgency="this_week")

        text = self._rendered(
            [
                self._change(escalated, "escalated"),
                self._change(created, "created"),
            ]
        )

        self.assertIn(f"{brief.ESCALATED_PREFIX}{TEXT}", text)
        self.assertEqual(text.count(brief.ESCALATED_PREFIX), 1)

    def test_only_the_blocks_that_have_something_in_them_are_rendered(self):
        action_id = self._action(urgency="this_month")

        text = self._rendered([self._change(action_id, "created")])

        self.assertIn("This month", text)
        for absent in ("Now", "This week", "Watch", "Still open", "Closed", "Expired"):
            with self.subTest(block=absent):
                self.assertNotIn(absent, text)

    def test_a_still_open_action_renders_compactly_with_its_age_and_state(self):
        action_id = self._action(urgency="this_week", state="snoozed")

        text = self._rendered([self._change(action_id, "ageing")])

        self.assertIn(TEXT, text)
        self.assertIn("8 days", text)
        self.assertIn("snoozed", text)
        self.assertIn("this_week", text)

    def test_a_still_open_action_renders_no_rationale(self):
        action_id = self._action()

        text = self._rendered([self._change(action_id, "ageing")])

        self.assertNotIn(WHY, text)
        self.assertNotIn(CONDITION, text)

    def test_a_closed_action_tells_the_reader_to_stop_watching_it(self):
        action_id = self._action(state="completed")

        text = self._rendered(
            [self._change(action_id, "closed", "closed as completed")]
        )

        self.assertIn("stop watching", text.lower())
        self.assertIn(TEXT, text)
        self.assertIn("closed as completed", text)

    def test_a_closed_item_with_no_change_still_renders(self):
        item = brief.Item(
            action={
                "text": TEXT,
                "age_days": 1,
                "state": "completed",
                "superseded_by": None,
            },
            event={},
            change=None,
        )
        assembled = brief.Brief(
            now=[],
            this_week=[],
            this_month=[],
            watch=[],
            still_open=[],
            closed=[item],
            expired=[],
            quiet=False,
            baseline="",
        )

        self.assertIn(TEXT, brief.render_text(assembled))
        self.assertIn("closed as completed", brief.render_text(assembled))

    def test_an_expired_action_is_named_as_unactioned(self):
        text = self._rendered(
            expired=[{"text": TEXT, "urgency": "this_week", "emit_count": 2}]
        )

        self.assertIn(TEXT, text)
        self.assertIn("unactioned", text.lower())
        self.assertIn("nobody acted on it", text)

    def test_an_expiry_the_reader_never_saw_is_not_blamed_on_the_reader(self):
        """`actions.expire` selects on state and date only, so an action the flag was
        off for — or one every brief failed to deliver — expires having never been
        shown. Calling that "nobody acted on it" reports a system silence as a reader
        silence, in the one window whose whole purpose is to tell them apart."""
        text = self._rendered(
            expired=[{"text": TEXT, "urgency": "this_week", "emit_count": 0}]
        )

        self.assertIn(TEXT, text)
        self.assertIn("expired before it was ever briefed", text)
        self.assertNotIn("nobody acted on it", text)

    def test_a_brief_with_something_in_it_never_says_the_quiet_line(self):
        action_id = self._action()

        text = self._rendered([self._change(action_id, "created")])

        self.assertNotIn(brief.QUIET_LINE, text)

    def test_the_baseline_is_rendered_as_the_numbers_it_is(self):
        block = "baseline metrics=1 sufficient=no\narticles_new today=4.0 median=n/a"

        text = self._rendered(baseline_block=block)

        self.assertIn(block, text)

    def test_no_block_claims_volume_in_prose(self):
        event_id = self._event()
        action_id = self._action(event_id=event_id)
        ageing_id = self._action(text="Watch for a patch", why=None)

        text = self._rendered(
            [
                self._change(action_id, "created"),
                self._change(ageing_id, "ageing"),
            ],
            baseline_block="baseline metrics=1 sufficient=no",
        )
        frame = text.replace(CONDITION, "").replace(WHY, "")

        for word in VOLUME_WORDS:
            with self.subTest(word=word):
                self.assertNotIn(word, frame.lower())


class TestQuietRender(_BriefTest):

    def _quiet_text(self, changes=()):
        assembled = self._assemble(changes)
        self.assertTrue(assembled.quiet)

        return brief.render_text(assembled)

    def test_a_quiet_brief_says_so_in_one_line_and_stops(self):
        text = self._quiet_text()

        self.assertEqual(text.strip(), brief.QUIET_LINE)

    def test_a_quiet_brief_still_lists_what_is_open(self):
        action_id = self._action(text="Watch for a patch", why=None, condition="")

        text = self._quiet_text([self._change(action_id, "ageing")])

        self.assertIn(brief.QUIET_LINE, text)
        self.assertIn("Watch for a patch", text)
        self.assertLess(len(text), 500)

    def test_a_quiet_brief_invents_no_urgency_and_nothing_alarming(self):
        action_id = self._action(text="Watch for a patch", why=None, condition="")

        text = self._quiet_text([self._change(action_id, "ageing")]).lower()

        for word in VOLUME_WORDS:
            with self.subTest(word=word):
                self.assertNotIn(word, text)

    def test_a_quiet_brief_names_no_urgency_block(self):
        text = self._quiet_text()

        for block in ("Now", "This week", "This month", "Watch"):
            with self.subTest(block=block):
                self.assertNotIn(block, text)


class TestSubject(_BriefTest):

    def test_the_shadow_prefix_is_always_there(self):
        action_id = self._action()

        self.assertEqual(brief.SHADOW_PREFIX, "[SHADOW] ")

        for changes in ([], [self._change(action_id, "created")]):
            with self.subTest(changes=len(changes)):
                line = brief.subject(self._assemble(changes), DAY)

                self.assertTrue(line.startswith("[SHADOW] "))

    def test_the_subject_names_the_day(self):
        self.assertIn("2026-09-15", brief.subject(self._assemble(), DAY))

    def test_the_subject_counts_every_urgency(self):
        first = self._action(urgency="now")
        second = self._action(urgency="this_month")
        third = self._action(urgency="this_month")

        line = brief.subject(
            self._assemble(
                [
                    self._change(first, "created"),
                    self._change(second, "created"),
                    self._change(third, "escalated"),
                ]
            ),
            DAY,
        )

        self.assertIn("1 now", line)
        self.assertIn("0 this week", line)
        self.assertIn("2 this month", line)
        self.assertIn("0 watch", line)

    def test_an_ageing_action_is_not_counted_as_a_change(self):
        action_id = self._action(urgency="now")

        line = brief.subject(self._assemble([self._change(action_id, "ageing")]), DAY)

        self.assertIn("0 now", line)

    def test_the_day_may_be_a_datetime(self):
        line = brief.subject(
            self._assemble(), datetime(2026, 9, 15, 4, 0, tzinfo=timezone.utc)
        )

        self.assertIn("2026-09-15", line)


class TestRenderHTML(_BriefTest):

    def _html(self, changes=(), cfg=None, **kwargs):
        return brief.render_html(self._assemble(changes, **kwargs), cfg or {})

    def test_the_brief_is_a_whole_html_document(self):
        html = self._html()

        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertTrue(html.rstrip().endswith("</html>"))

    def test_every_part_of_an_action_reaches_the_html(self):
        event_id = self._event()
        action_id = self._action(event_id=event_id)

        html = self._html([self._change(action_id, "created")])

        # The verification carries a ">", so it may only appear escaped.
        for part in (CONDITION, TEXT, "Confirm your build is &gt;= 7.4.7", WHY):
            with self.subTest(part=part):
                self.assertIn(part, html)

        self.assertIn("FortiOS SSL-VPN pre-auth flaw", html)

    def test_an_action_with_no_verification_renders_no_verification_line(self):
        action_id = self._action(verification=None)

        html = self._html([self._change(action_id, "created")])

        self.assertNotIn("Verification", html)
        self.assertNotIn("no verification", html.lower())

    def test_every_urgency_block_renders_under_its_own_heading(self):
        for urgency, heading in (
            ("now", "Now"),
            ("this_week", "This week"),
            ("this_month", "This month"),
            ("watch", "Watch"),
        ):
            with self.subTest(urgency=urgency):
                action_id = self._action(urgency=urgency)
                html = self._html([self._change(action_id, "created")])

                self.assertIn(heading, html)

    def test_every_urgency_block_carries_its_own_colour_and_count(self):
        seen = set()

        for urgency in ("now", "this_week", "this_month", "watch"):
            with self.subTest(urgency=urgency):
                action_id = self._action(urgency=urgency)
                html = self._html([self._change(action_id, "created")])
                colour = brief._ACCENTS[urgency]  # noqa: SLF001

                self.assertIn(colour, html)
                self.assertIn("(1)", html)
                seen.add(colour)

        self.assertEqual(len(seen), 4)

    def test_the_header_counts_the_actions_and_says_it_is_not_for_clients(self):
        first = self._action()
        second = self._action(urgency="watch")

        self.assertIn("1 action\n", self._html([self._change(first, "created")]))
        self.assertIn(
            "2 actions",
            self._html(
                [self._change(first, "created"), self._change(second, "created")]
            ),
        )
        self.assertIn("Not for clients", self._html())

    def test_a_brief_with_something_in_it_never_says_the_quiet_line(self):
        action_id = self._action()

        html = self._html([self._change(action_id, "created")])

        self.assertNotIn(brief.QUIET_LINE, html)

    def test_an_escalation_is_prefixed_in_the_html_too(self):
        action_id = self._action()

        html = self._html([self._change(action_id, "escalated")])

        self.assertIn(brief.ESCALATED_PREFIX, html)

    def test_the_ageing_closed_and_expired_blocks_reach_the_html(self):
        ageing = self._action(text="Ageing action", why=None)
        closed = self._action(text="Closed action", state="completed")

        html = self._html(
            [
                self._change(ageing, "ageing"),
                self._change(closed, "closed", "closed as completed"),
            ],
            expired=[{"text": "Expired action", "urgency": "watch", "emit_count": 1}],
        )

        self.assertIn("Ageing action", html)
        self.assertIn("Closed action", html)
        self.assertIn("Expired action", html)

    def test_an_empty_block_renders_no_heading(self):
        html = self._html()

        for heading in ("Still open", "Closed", "Expired", "Now", "This week", "Watch"):
            with self.subTest(heading=heading):
                self.assertNotIn(heading, html)

    def test_an_empty_urgency_block_is_not_named_beside_a_full_one(self):
        action_id = self._action(urgency="this_month")

        html = self._html([self._change(action_id, "created")])

        self.assertIn("This month", html)
        for heading in ("Now", "This week", "Watch"):
            with self.subTest(heading=heading):
                self.assertNotIn(heading, html)

    def test_a_quiet_brief_says_so(self):
        html = self._html()

        self.assertIn(brief.QUIET_LINE, html)

    def test_the_baseline_numbers_reach_the_html(self):
        html = self._html(baseline_block="articles_new today=4.0 median=3.0 normal")

        self.assertIn("articles_new today=4.0 median=3.0 normal", html)

    def test_the_heading_comes_from_the_config_and_is_escaped(self):
        html = self._html(cfg={"digest": {"brief_heading": "Acme <b>brief</b>"}})

        self.assertIn("Acme &lt;b&gt;brief&lt;/b&gt;", html)
        self.assertNotIn("<b>brief</b>", html)

    def test_a_config_without_a_heading_still_renders(self):
        self.assertIn(brief.DEFAULT_HEADING, self._html(cfg={"digest": {}}))
        self.assertIn(brief.DEFAULT_HEADING, self._html(cfg={}))

    def test_it_shares_the_visual_language_of_the_client_email(self):
        html = self._html()

        self.assertIn("#0078FF", html)
        self.assertIn("'Inter'", html)

    def test_no_recipient_from_the_config_reaches_the_rendered_brief(self):
        """The brief renders content; who receives it is the caller's business.

        `email.to` is the client list. A renderer that put a recipient in the
        output would be one edit away from putting the shadow brief in front of
        the people it must never reach.
        """
        action_id = self._action()
        cfg = {
            "email": {
                "to": ["client@example.com"],
                "urgent_to": ["owner@example.com"],
                "from": "digest@example.com",
            }
        }

        html = brief.render_html(
            self._assemble([self._change(action_id, "created")]), cfg
        )

        for address in ("client@example.com", "owner@example.com", "@example.com"):
            with self.subTest(address=address):
                self.assertNotIn(address, html)

    def test_hostile_text_in_every_field_is_escaped(self):
        hostile = "<script>&\"'"
        event_id = self._event(title=hostile)
        action_id = self._action(
            event_id=event_id,
            condition=hostile,
            text=hostile,
            verification=hostile,
            why=hostile,
        )
        expired = {"text": hostile, "urgency": "watch", "emit_count": 1}

        html = self._html(
            [self._change(action_id, "created")],
            cfg={"digest": {"brief_heading": hostile}},
            expired=[expired],
            baseline_block=hostile,
        )

        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("&amp;", html)
        self.assertIn("&quot;", html)
        self.assertIn("&#39;", html)


class TestCounts(_BriefTest):

    def test_the_counts_are_the_urgency_blocks(self):
        first = self._action(urgency="watch")
        second = self._action(urgency="watch")

        counted = brief.counts(
            self._assemble(
                [self._change(first, "created"), self._change(second, "created")]
            )
        )

        self.assertEqual(
            counted, {"now": 0, "this_week": 0, "this_month": 0, "watch": 2}
        )


class TestAcrossTwoRuns(_BriefTest):
    """The ladder, driven through the real action engine rather than fixtures."""

    def _prepared(self):
        event_id = self._event()
        entity_id = self.con.execute(
            "INSERT INTO entities (entity_type, canonical_name, name_norm,"
            " first_seen_at, last_seen_at) VALUES ('vendor', 'Fortinet', 'fortinet',"
            " ?, ?)",
            (NOW.isoformat(), NOW.isoformat()),
        ).lastrowid
        self.con.execute(
            "INSERT INTO relationships (src_id, dst_id, rel_type, first_seen_at,"
            " last_seen_at) VALUES (?, ?, 'event_affects_vendor', ?, ?)",
            (event_id, entity_id, NOW.isoformat(), NOW.isoformat()),
        )
        self.con.commit()
        events.append(
            self.con,
            event_id=event_id,
            article_id="a1",
            run_id=self.run_id,
            now=NOW,
            occurred_at=NOW,
            development_type="initial_report",
            materiality="material",
            delta_summary="First report",
            evidence=SPAN,
            confidence=0.9,
        )

        return event_id

    def _proposal(self):
        return actions.ProposedAction(
            disposition="ADD",
            supersedes=None,
            condition=CONDITION,
            text=TEXT,
            verification=SPAN,
            why=WHY,
            action_class="patch",
            evidence=SPAN,
        )

    def test_a_second_run_that_changed_nothing_produces_a_quiet_brief(self):
        event_id = self._prepared()
        before = actions.snapshot(self.con)
        created = actions.apply(
            self.con,
            event_id=event_id,
            proposals=[self._proposal()],
            facts={"patch_status": "patch_available"},
            severity="high",
            run_id=self.run_id,
            now=NOW,
        )
        first = brief.assemble(
            self.con,
            changes=emission.action_delta(before, actions.snapshot(self.con), NOW),
            expired=[],
            day=NOW.date(),
        )

        self.assertFalse(first.quiet)
        self.assertIn(TEXT, brief.render_text(first))

        actions.touch_emitted(self.con, created, NOW)
        later = NOW + timedelta(days=1)
        settled = actions.snapshot(self.con)
        second = brief.assemble(
            self.con,
            changes=emission.action_delta(settled, actions.snapshot(self.con), later),
            expired=[],
            day=later.date(),
        )

        self.assertTrue(second.quiet)
        self.assertNotIn(TEXT, brief.render_text(second))
        self.assertNotIn(TEXT, brief.render_html(second, {}))
        self.assertEqual(brief.render_text(second).strip(), brief.QUIET_LINE)


if __name__ == "__main__":
    unittest.main()
