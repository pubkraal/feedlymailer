#!/usr/bin/env python3
"""Digest entry point: ingest every run, email only when the schedule allows it.

Ingest is unconditional and cheap; the LLM stages run only when a digest is
actually going out, and every verdict is persisted before the email is sent so
a failed delivery is retried without paying to score the same articles again.

The knowledge-base step sits between ingest and the emission gate, so a run that
falls outside the window still builds knowledge and an emitting run's dossiers
already hold everything ingested since the last email. It is wrapped: a
knowledge base that can take down the digest is worse than no knowledge base.

The action stage follows it on the same terms — age the ledgers, derive what the
events that moved now demand, and run Gate 2 over the before and after snapshots.
Under `--shadow` its verdict is rendered as an owner-only `[SHADOW]` brief sent to
`email.urgent_to` and nowhere else, alongside the ordinary client digest, which is
byte-identical whether or not any of this ran. That is the Phase 3 validation
window: the reader's email is the product, and everything after it is on trial.
"""

import argparse
import logging
import sys
from dataclasses import dataclass, field, fields
from datetime import datetime, timedelta, timezone
from pathlib import Path

import actions
import brief
import emission
import events
import llm
import relevance
import resolve
import schedule
import stats
import store
from config import load_config
from feeds import fetch_rss_articles
from fetcher import FetchPolicy, Fetcher
from mailer import SendError, send_digest
from templates import render_email

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "state.db"

DEFAULT_SECURITY_CATEGORY = "Security"

_DEFAULT_MAX_RELEVANT = 5

# How often the duplicate-event reconciliation sweep is worth paying for. It is a
# weekly sweep by design: a four-hourly cron that ran it every time would spend six
# days of merge calls a week to be told the same thing.
DEFAULT_RECONCILE_DAYS = 7

# The audit row that records a sweep happened. The decision log has no key/value
# corner and the schema is not migrated here, so the marker is a decision in its own
# right: the sweep looked, and this is when. It is written whether or not anything
# merged, because a sweep that found nothing is exactly the one that must not be
# repeated four hours later.
RECONCILE_METHOD = "reconcile_sweep"

# The audit row that records a brief actually reached the owner. The emission
# schedule cannot stand in for it: `_emit` records nothing on a day with no pending
# articles, so `last_emission` never moves, `should_emit` answers in_window twice and
# recovery_max_silence three more times, and every later cron tick of a quiet day
# mailed the owner the same brief again. One a day, and a brief that failed to send
# is still owed — the marker is written only after Mailgun accepted it.
BRIEF_METHOD = "shadow_brief"

# The decision log's scopes are closed — entity, event, alias, event_merge — and none
# of them is "brief". The marker is logged under "event", the thing every action in it
# hangs off, for the same reason `kb.py` logs a hand-closed action under "entity": a
# migration nobody asked for, or no marker at all, were the alternatives.
_BRIEF_SCOPE = "event"

# The one fetch status that means no request was made at all.
_NOT_ATTEMPTED = "rate_capped"

# Every fetch limit is a tuning knob except robots.txt, which is a promise to the
# servers we read: a config may tighten the others but may not switch that off.
_POLICY_FIELDS = frozenset(field.name for field in fields(FetchPolicy)) - {
    "respect_robots"
}


@dataclass(frozen=True)
class _KnowledgeBase:
    """What the knowledge-base step achieved, and whether it survived at all."""

    stats: resolve.ResolveStats = resolve.ResolveStats()
    ok: bool = True

    @property
    def extracted(self) -> int:
        """Articles actually parsed: the batch less the ones that failed."""
        return self.stats.articles - self.stats.failed


@dataclass(frozen=True)
class _Actions:
    """What the action stage produced, and whether it survived at all."""

    changes: list = field(default_factory=list)
    result: actions.ActionRun = actions.ActionRun()
    ok: bool = True

    @property
    def escalated(self) -> int:
        """How many standing actions Gate 2 saw move up the urgency scale."""
        return sum(1 for change in self.changes if change.kind == "escalated")


def setup_logging(debug: bool = False) -> None:
    """Configure logging for a run."""
    logging.basicConfig(
        level=logging.DEBUG if debug else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def main(argv: list[str] | None = None) -> int:
    """Run one digest cycle and return the process exit code."""
    args = _parse_args(argv)
    cfg = load_config()
    setup_logging(cfg.get("debug", False))

    con = _open_database(args.db)
    if con is None:
        return 1

    now = _utc_now()
    usage = llm.UsageTracker()
    run_id = None

    try:
        run_id = store.start_run(con, now)
        fetched = fetch_rss_articles(cfg)
        new = store.filter_unseen(con, fetched)
        for article in new:
            store.upsert_article(con, article, run_id, now)

        log.info("Fetched %d articles, %d new", len(fetched), len(new))

        client = llm.build_client(cfg["anthropic"]["api_key"])
        kb = _knowledge_base(con, cfg, client, run_id, now, usage)
        acts = _action_stage(
            con,
            cfg,
            client,
            run_id,
            now,
            usage,
            changed_event_ids=kb.stats.changed_event_ids,
        )

        emit, reason = schedule.should_emit(now, store.last_emission(con))
        log.info("Emission decision: emit=%s reason=%s", emit, reason)

        emitted = False
        shadow_ok = True
        if emit:
            emitted = _emit(
                con,
                cfg,
                client,
                run_id,
                now,
                usage,
                dry_run=args.dry_run,
                render_to=args.render_to,
            )

        # Before the brief, not after it: the brief renders today's row of the very
        # rollup this writes, and a day with no row is unmeasured rather than empty —
        # every metric would answer `insufficient_history` in a brief about a day the
        # system had in fact measured. After the digest, because the count of articles
        # that reached the reader is one of the numbers being recorded.
        rolled_up = _record_metrics(
            con,
            now,
            run_id,
            fetched=len(fetched),
            new=len(new),
            events_created=kb.stats.events_created,
            escalated=acts.escalated,
        )

        if emit and args.shadow:
            shadow_ok = _shadow(con, cfg, acts, run_id, now, dry_run=args.dry_run)

        store.prune_bodies(con, now)
        closed = _close_run(
            con,
            run_id,
            "ok" if kb.ok and acts.ok and shadow_ok and rolled_up else "partial",
            usage,
            emitted=int(emitted),
            articles_fetched=len(fetched),
            articles_new=len(new),
            articles_extracted=kb.extracted,
            events_created=kb.stats.events_created,
            actions_changed=len(acts.changes),
        )

        return 0 if closed else 1
    except Exception as exc:
        log.exception("Digest run failed")

        if run_id is not None:
            _close_run(con, run_id, "failed", usage, error=str(exc))

        return 1
    finally:
        con.close()


def _close_run(con, run_id: int, outcome: str, usage, **counters) -> bool:
    """Close the run row, reporting whether that worked, and never raising.

    The one call site for both outcomes. Letting a failed `finish_run` fall into
    the handler that closes the run row would call it a second time, fail the
    same way, and throw out of `main` — which owes its caller an exit code, and
    whose caller is cron. An unclosed row with a non-zero exit is a run an
    operator can see; a traceback with the digest already delivered is not.
    """
    try:
        store.finish_run(
            con, run_id, outcome, _utc_now(), **counters, **_usage_counters(usage)
        )

        return True
    except Exception:
        log.exception("Could not close run %s as %s", run_id, outcome)

        return False


def _open_database(path: Path):
    """Open and migrate the state database, or None when that could not be done."""
    con = None
    try:
        con = store.connect(path)
        store.migrate(con)
        _repair_aggregates(con)

        return con
    except Exception:
        log.exception("Could not open the state database at %s", path)
        if con is not None:
            con.close()

        return None


def _repair_aggregates(con) -> None:
    """Give every seeded day the '*' row `stats.history` reads, and never raise.

    A database that reached schema v2 before the migration learned to seed the
    aggregate has per-category rows and no totals, and `stats.history` reads the
    totals: a month of real history answers `insufficient_history` for a fortnight,
    which is the one verdict that silences the comparison entirely. The repair adds
    only the days that have no aggregate at all, so it is a no-op the second time and
    it never overwrites a total something else computed.
    """
    columns = ", ".join(stats.METRICS)
    sums = ", ".join(f"COALESCE(SUM({name}), 0)" for name in stats.METRICS)
    try:
        con.execute(
            f"INSERT INTO daily_metrics (day, category, {columns}, computed_at)"  # nosec B608
            f" SELECT day, ?, {sums}, ? FROM daily_metrics"  # nosec B608
            " WHERE category <> ? AND day NOT IN"
            " (SELECT day FROM daily_metrics WHERE category = ?)"
            " GROUP BY day",
            (
                stats.AGGREGATE_CATEGORY,
                _utc_now().isoformat(),
                stats.AGGREGATE_CATEGORY,
                stats.AGGREGATE_CATEGORY,
            ),
        )
        con.commit()
    except Exception:
        log.exception("Could not backfill the daily_metrics aggregate rows")
        con.rollback()


def _record_metrics(
    con,
    now: datetime,
    run_id: int,
    *,
    fetched: int,
    new: int,
    events_created: int,
    escalated: int,
) -> bool:
    """Roll the day up for the baseline, and never raise. False when it did not.

    Every run records, not only the emitting one: a baseline built from one run a day
    would compare this morning's four-hourly slice against a whole day's history.

    The day's totals are read back out of the database rather than accumulated, so a
    second run of the same day corrects the row instead of doubling it — the same
    property `stats.record_day` was built for. This run's own counters are added by
    hand because its `runs` row is not closed yet.
    """
    day = now.date()
    try:
        stats.record_day(
            con,
            day,
            now=now,
            **_day_counters(
                con,
                day,
                run_id,
                fetched=fetched,
                new=new,
                events_created=events_created,
                escalated=escalated,
            ),
        )

        return True
    except Exception:
        log.exception("Could not record the day's metrics; the digest is unaffected")
        con.rollback()

        return False


def _day_counters(
    con,
    day,
    run_id: int,
    *,
    fetched: int,
    new: int,
    events_created: int,
    escalated: int,
) -> dict:
    stamp = day.isoformat()
    earlier = con.execute(
        "SELECT COALESCE(SUM(articles_fetched), 0), COALESCE(SUM(articles_new), 0),"
        " COALESCE(SUM(events_created), 0) FROM runs"
        " WHERE substr(started_at, 1, 10) = ? AND run_id <> ?",
        (stamp, run_id),
    ).fetchone()
    live = ", ".join("?" * len(actions.LIVE_STATES))

    return {
        "articles_fetched": earlier[0] + fetched,
        "articles_new": earlier[1] + new,
        "events_created": earlier[2] + events_created,
        "articles_relevant": _count(
            con, "SELECT COUNT(*) FROM articles WHERE substr(sent_at, 1, 10) = ?", stamp
        ),
        "developments_material": _count(
            con,
            "SELECT COUNT(*) FROM event_timeline WHERE materiality = 'material'"
            " AND substr(created_at, 1, 10) = ?",
            stamp,
        ),
        "actions_opened": _count(
            con,
            "SELECT COUNT(*) FROM actions WHERE substr(created_at, 1, 10) = ?",
            stamp,
        ),
        "actions_closed": _count(
            con,
            "SELECT COUNT(*) FROM actions WHERE substr(closed_at, 1, 10) = ?",
            stamp,
        ),
        "actions_open_total": _count(
            con,
            f"SELECT COUNT(*) FROM actions WHERE state IN ({live})",  # nosec B608
            *actions.LIVE_STATES,
        ),
        # The one counter the ledger cannot answer for itself: an escalation moves a
        # column and leaves no dated row behind, so the day accumulates what Gate 2
        # reported. Gate 2 reports each escalation exactly once — the next run's
        # BEFORE snapshot already carries the new urgency.
        "actions_escalated": _stored_escalations(con, day) + escalated,
    }


def _stored_escalations(con, day) -> int:
    return stats.counts_for(con, day).get("", {}).get("actions_escalated", 0)


def _count(con, sql: str, *values) -> int:
    return con.execute(sql, values).fetchone()[0]


def _knowledge_base(
    con, cfg: dict, client, run_id: int, now: datetime, usage
) -> _KnowledgeBase:
    """Extract and place every article due for extraction, and never raise.

    Any failure here is logged and reported as a degraded run: the digest is the
    product, the knowledge base is not allowed to cost the reader an email.
    """
    try:
        due = _for_extraction(con, cfg, now)
        stats = resolve.run(
            con,
            client,
            articles=_with_bodies(con, cfg, due, run_id, now),
            run_id=run_id,
            now=now,
            cfg=cfg,
            usage=usage,
        )
        log.info(
            "Knowledge base: %d articles, %d events created, %d matched,"
            " %d facts recorded, %d failed",
            stats.articles,
            stats.events_created,
            stats.matched,
            stats.facts_recorded,
            stats.failed,
        )

        return _KnowledgeBase(stats=stats)
    except Exception:
        log.exception("Knowledge-base step failed; the digest continues without it")
        # An abandoned transaction here would otherwise be committed by the
        # emission that follows, writing half a knowledge base into the record.
        con.rollback()

        return _KnowledgeBase(ok=False)


def _for_extraction(con, cfg: dict, now: datetime) -> list[dict]:
    """Return the articles due for extraction, oldest first.

    Every security article is parsed whether or not it was interesting enough to
    email — the first report of an event is often not the one the reader wants —
    while another category earns extraction only by passing relevance.
    """
    security = _kb_cfg(cfg).get("security_category", DEFAULT_SECURITY_CATEGORY)

    return [
        article
        for article in store.articles_for_extraction(con, now)
        if article["category"] == security or article["relevant"] == 1
    ]


def _with_bodies(
    con, cfg: dict, articles: list[dict], run_id: int, now: datetime
) -> list[dict]:
    """Return the articles carrying any body this run could fetch.

    A URL is tried once, ever: the attempt is stamped whatever it returned, so a
    paywalled or robots-denied article is not retried every four hours forever.

    A fetch the run's own per-run limit refused is not an attempt — nothing was
    requested — so it is neither stamped nor extracted here. Extracting it now
    would stamp `extracted_at` off the RSS snippet, and the article would never
    be due again: the body it never got would never be asked for. Held back, it
    is simply the head of the next run's batch.
    """
    wanted = [article for article in articles if not article["body_fetched_at"]]
    if not wanted:
        return articles

    fetcher = Fetcher(policy=_fetch_policy(cfg))
    fetched = {article["id"]: _body(fetcher, article) for article in wanted}
    untried = {
        article_id
        for article_id, (_, status) in fetched.items()
        if status == _NOT_ATTEMPTED
    }

    for article in wanted:
        if article["id"] in untried:
            continue

        store.upsert_article(
            con,
            {
                "id": article["id"],
                "url": article["url"],
                "body": fetched[article["id"]][0] or None,
                "body_fetched_at": now.isoformat(),
            },
            run_id,
            now,
        )

    return [
        {**article, "body": _fetched_body(fetched, article)}
        for article in articles
        if article["id"] not in untried
    ]


def _fetched_body(fetched: dict, article: dict) -> str:
    """This run's text for an article, or the body already stored for it."""
    text = fetched.get(article["id"], ("", ""))[0]

    return text or article["body"]


def _body(fetcher, article: dict) -> tuple[str, str]:
    """Return the fetched article text and the status it came back with.

    The text is "" whenever this fetch produced none; a fetch failure is never
    fatal, because extraction falls back to the RSS snippet. The status travels
    with it because the caller has to tell a URL that was tried and gave nothing
    from one the run never got round to asking for.
    """
    try:
        result = fetcher.fetch(article["url"])
    except Exception:
        log.exception("Body fetch raised for %s", article["id"])

        return "", "raised"

    if result.body is None:
        log.info("No body for %s: %s %s", article["id"], result.status, result.detail)

        return "", result.status

    return result.body, result.status


def _fetch_policy(cfg: dict) -> FetchPolicy:
    """Build the fetch policy from config, on top of FetchPolicy's own defaults."""
    settings = _kb_cfg(cfg).get("fetch") or {}
    ignored = sorted(set(settings) - _POLICY_FIELDS)
    if ignored:
        log.warning(
            "Ignoring fetch settings that may not be configured: %s", ", ".join(ignored)
        )

    return FetchPolicy(
        **{name: value for name, value in settings.items() if name in _POLICY_FIELDS}
    )


def _kb_cfg(cfg: dict) -> dict:
    return cfg.get("knowledge_base") or {}


def _action_stage(
    con,
    cfg: dict,
    client,
    run_id: int,
    now: datetime,
    usage,
    *,
    changed_event_ids,
) -> _Actions:
    """Age the event and action ledgers, derive what moved, and run Gate 2.

    Wrapped exactly as the knowledge base is: any failure here is logged, the run is
    recorded as degraded, and the ordinary digest goes out regardless. The reader's
    email is the product; the action engine is not allowed to cost them one.
    """
    try:
        dormant, archived = events.sweep_dormant(con, now)
        expired = actions.expire(con, now)
        # The BEFORE snapshot: after the ledger has been aged, before this run can
        # create, escalate or close anything. Taken any earlier it hides an expiry;
        # any later it hides the derivation, and Gate 2 then reports either nothing
        # at all or everything as new. Expiries are carried to the brief in their own
        # list instead, because a patch action nobody acted on is not a closure the
        # reader made — it is silence, and the brief has to be able to say so.
        before = _last_seen(actions.snapshot(con))
        result = actions.run(
            con,
            client,
            changed_event_ids=changed_event_ids,
            run_id=run_id,
            now=now,
            cfg=cfg,
            usage=usage,
        )
        merged = _reconcile(con, cfg, client, run_id, now, usage)
        changes = emission.action_delta(before, actions.snapshot(con), now)

        log.info(
            "Actions: %d derived, %d created, %d superseded, %d closed, %d expired,"
            " %d failed; %d events dormant, %d archived, %d merged; %d changes",
            result.derived,
            result.created,
            result.superseded,
            result.closed,
            len(expired),
            result.failed,
            dormant,
            archived,
            merged,
            len(changes),
        )

        return _Actions(changes=changes, result=result)
    except Exception:
        log.exception("Action stage failed; the digest continues without it")
        # The same reasoning as the knowledge base: an abandoned transaction left
        # here would be committed by the emission that follows it.
        con.rollback()

        return _Actions(ok=False)


def _last_seen(snapshot: list) -> list:
    """The snapshot as the reader last saw it, not as the database held it.

    Gate 2 compares two moments and calls an action it has not seen before "created".
    Taken literally against the database that means the moment four hours ago, and an
    action opened by a run outside the morning window would be old news by the time a
    brief was due — reported to nobody, ever, because `next_surface_at` is only set
    once an action has actually been emitted.

    An action with `emit_count` of zero has never stood in front of the reader,
    whichever run opened it, so it is left out of the BEFORE snapshot and Gate 2 says
    "created" — including on the run that opens it, which is the same answer as
    before. One that was opened and closed without ever being emitted stays absent
    and silent, which is the case `emission._classify` already reasons about.

    A state that is not `open` is kept whatever the emit count says. Only the reader
    and the lifecycle write those, and a `kb.py actions snooze` on an action created
    outside the window left a row nobody had emitted in a state a human had chosen:
    dropped from BEFORE, Gate 2 called it created and the brief printed it under Now
    the morning after the reader deferred it for a month. An action somebody moved by
    hand is by definition not one nobody has seen.

    What this does not recover is an escalation or a closure of an already-emitted
    action on a run that sends no brief: the reader's last-seen urgency and state are
    not stored anywhere. An escalation survives it by another route — `actions._escalate`
    pulls the checkpoint back to now, so the lift reaches the next brief as a "still
    open" line at its new urgency rather than as a full escalation block.
    """
    return [
        action for action in snapshot if action.emit_count > 0 or action.state != "open"
    ]


def _reconcile(con, cfg: dict, client, run_id: int, now: datetime, usage) -> int:
    """Run the duplicate-event sweep if it is due, returning the merges it made."""
    if not _reconcile_due(con, cfg, now):
        return 0

    merged = events.reconcile_events(
        con, client, run_id=run_id, now=now, model=llm.deep_model(cfg), usage=usage
    )
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope="event_merge",
        decision="abstain",
        method=RECONCILE_METHOD,
        reasoning=f"reconciliation sweep ran, {merged} merge(s)",
    )

    return merged


def _reconcile_due(con, cfg: dict, now: datetime) -> bool:
    last = _last_reconcile(con)

    if last is None:
        return True

    days = _kb_cfg(cfg).get("reconcile_days", DEFAULT_RECONCILE_DAYS)

    return now - last >= timedelta(days=days)


def _last_reconcile(con) -> datetime | None:
    ran_at = con.execute(
        "SELECT MAX(created_at) FROM decision_log WHERE method = ?",
        (RECONCILE_METHOD,),
    ).fetchone()[0]

    if ran_at is None:
        return None

    return datetime.fromisoformat(ran_at)


def _emit(
    con,
    cfg: dict,
    client,
    run_id: int,
    now: datetime,
    usage,
    *,
    dry_run: bool = False,
    render_to: Path | None = None,
) -> bool:
    """Score, summarise and email the pending articles. True when mail went out."""
    pending = store.pending_articles(con, now)
    if not pending:
        log.info("No pending articles — nothing to send.")

        return False

    model = llm.fast_model(cfg)

    unscored = [a for a in pending if a["relevant"] is None]
    if unscored:
        relevant, non_relevant = relevance.score_relevance(
            client, cfg, unscored, model=model, usage=usage
        )
        _persist_relevance(con, relevant, 1, run_id, now)
        _persist_relevance(con, non_relevant, 0, run_id, now)
        pending = store.pending_articles(con, now)

    selected = _select(pending, cfg)

    needs_summary = [a for a in selected if not a["summary"]]
    if needs_summary:
        _persist_summaries(
            con,
            relevance.summarize_articles(
                client, needs_summary, model=model, usage=usage
            ),
            run_id,
            now,
        )
        pending = store.pending_articles(con, now)
        selected = _select(pending, cfg)

    with_summary = [
        a for a in selected if a["summary"] and a["summary"] != relevance.NO_SUMMARY
    ]
    if not with_summary:
        log.info("No summarised content — skipping email.")

        return False

    non_relevant = [a for a in pending if a["relevant"] == 0]
    action_items = relevance.generate_actions_and_briefs(
        client, with_summary, non_relevant, model=model, usage=usage
    )
    intro = relevance.generate_intro(client, with_summary, model=model, usage=usage)
    html = render_email(with_summary, cfg, intro=intro, action_items=action_items)
    subject = f"📰 Feed Digest — {datetime.now().strftime('%d %b %Y, %H:%M')}"

    if render_to is not None:
        render_to.write_text(html, encoding="utf-8")
        log.info("Digest HTML written to %s", render_to)

    if dry_run:
        log.info(
            "Dry run: %d articles would have been emailed, nothing sent or recorded.",
            len(with_summary),
        )

        return False

    try:
        send_digest(cfg, subject, html)
    except SendError as exc:
        log.error("Digest not delivered, state left untouched: %s", exc)

        return False

    store.record_delivery(con, run_id, [a["id"] for a in with_summary], now)
    log.info("Digest email sent with %d articles.", len(with_summary))

    return True


def _shadow(
    con, cfg: dict, acts: _Actions, run_id: int, now: datetime, *, dry_run: bool
) -> bool:
    """Send the owner-only action brief. True unless something unexpected broke.

    The brief goes out whether or not Gate 2 found anything: a quiet brief says the
    ledger did not move, and silence that cannot be told from a broken cron is worth
    nothing during a validation window. Once a day, though — a brief repeated at
    every cron tick teaches the reader to stop opening it, which costs more than any
    single morning of it could be worth.
    """
    try:
        recipients = _urgent_recipients(cfg)

        if not recipients:
            log.warning(
                "Shadow mode is on but email.urgent_to is empty; no brief was sent."
                " A brief is never sent to email.to."
            )

            return True

        if _briefed_today(con, now):
            log.info("A shadow brief already went out today; not sending another.")

            return True

        return _send_brief(con, cfg, acts, run_id, now, recipients, dry_run=dry_run)
    except Exception:
        log.exception("Shadow brief failed; the ordinary digest is unaffected")
        con.rollback()

        return False


def _briefed_today(con, now: datetime) -> bool:
    """Whether a brief has already been delivered on this calendar day."""
    sent_at = con.execute(
        "SELECT MAX(created_at) FROM decision_log WHERE method = ?",
        (BRIEF_METHOD,),
    ).fetchone()[0]

    if sent_at is None:
        return False

    return datetime.fromisoformat(sent_at).date() == now.date()


def _send_brief(
    con,
    cfg: dict,
    acts: _Actions,
    run_id: int,
    now: datetime,
    recipients: list[str],
    *,
    dry_run: bool,
) -> bool:
    day = now.date()
    # Read back from the ledger, not from this run's own sweep: an expiry on a run
    # that sent no brief is still owed to the reader, and the list `actions.expire`
    # returns holds only what today happened to expire.
    expired = actions.unreported_expiries(con)
    assembled = brief.assemble(
        con,
        changes=acts.changes,
        expired=expired,
        day=day,
        baseline_block=stats.facts_block(con, day),
        degraded=not acts.ok,
    )
    subject = brief.subject(assembled, day)
    html = brief.render_html(assembled, cfg)

    if dry_run:
        log.info("Dry run: the shadow brief was composed and not sent — %s", subject)

        return True

    try:
        send_digest(_owner_only(cfg, recipients), subject, html)
    except SendError as exc:
        log.error("Shadow brief not delivered, nothing recorded as emitted: %s", exc)

        return True

    # Only now: an action the owner never received must come back tomorrow, and it is
    # this stamp that both takes it off the "created" list and puts it on the ageing
    # ladder. Recording it before the send would lose an undelivered brief for good.
    actions.touch_emitted(
        con,
        [change.action_id for change in acts.changes]
        + [row["action_id"] for row in expired],
        now,
    )
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope=_BRIEF_SCOPE,
        decision="abstain",
        method=BRIEF_METHOD,
        reasoning=subject,
    )
    log.info("Shadow brief sent to %d recipient(s): %s", len(recipients), subject)

    return True


def _urgent_recipients(cfg: dict) -> list[str]:
    """The owner-only recipients, as a list. Never falls back to email.to."""
    urgent = (cfg.get("email") or {}).get("urgent_to") or []

    if isinstance(urgent, str):
        return [urgent]

    return list(urgent)


def _owner_only(cfg: dict, recipients: list[str]) -> dict:
    """The config the brief is allowed to be sent with, and nothing else.

    `mailer.send_digest` reads `email.to`, and the one guarantee this phase makes is
    that a client never receives a brief. Rather than trust a call site to pass the
    right list, the object handed to the mailer is built here from the two keys the
    send needs: the client list is not narrowed or filtered, it is simply not present
    in the dictionary the mailer is given, so there is nothing there to leak.

    The from-address is copied only when there is one to copy. Writing the key with
    a value of None is not the same as leaving it out: `send_digest` defaults an
    absent key to `digest@<domain>` and a present one to whatever it holds, so the
    brief would have gone to Mailgun with no sender at all and been refused.
    """
    sender = (cfg.get("email") or {}).get("from")

    return {
        "mailgun": cfg["mailgun"],
        "email": {"to": recipients, **({"from": sender} if sender else {})},
    }


def _select(pending: list[dict], cfg: dict) -> list[dict]:
    """Return the relevant articles, capped per category, newest first."""
    cap = cfg.get("feeds", {}).get("max_relevant_per_category", _DEFAULT_MAX_RELEVANT)

    groups: dict[str, list[dict]] = {}
    for article in pending:
        if article["relevant"] != 1:
            continue

        groups.setdefault(article["category"], []).append(article)

    selected: list[dict] = []
    for category, items in groups.items():
        if len(items) > cap:
            log.warning(
                "Category '%s' has %d relevant articles, keeping the %d most recent",
                category,
                len(items),
                cap,
            )

        selected.extend(_newest_first(items)[:cap])

    return selected


def _newest_first(articles: list[dict]) -> list[dict]:
    dated = sorted((a for a in articles if a["published_at"]), key=lambda a: a["id"])
    dated.sort(key=lambda a: a["published_at"], reverse=True)

    return dated + sorted(
        (a for a in articles if not a["published_at"]), key=lambda a: a["id"]
    )


def _persist_relevance(
    con, articles: list[dict], relevant: int, run_id: int, now: datetime
) -> None:
    for article in articles:
        store.upsert_article(
            con,
            {
                "id": article["id"],
                "url": article["url"],
                "relevant": relevant,
                "reason": article.get("reason", ""),
            },
            run_id,
            now,
        )


def _persist_summaries(con, articles: list[dict], run_id: int, now: datetime) -> None:
    for article in articles:
        if article["summary"] == relevance.NO_SUMMARY:
            continue

        store.upsert_article(
            con,
            {"id": article["id"], "url": article["url"], "summary": article["summary"]},
            run_id,
            now,
        )


def _usage_counters(usage) -> dict:
    total = usage.total

    return {
        "llm_calls": total.calls,
        "input_tokens": total.input_tokens,
        "output_tokens": total.output_tokens,
    }


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fetch feeds and email the digest.")
    parser.add_argument(
        "--db",
        type=Path,
        default=DB_PATH,
        help="path to the state database (default: %(default)s)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run the whole pipeline but never send email or record an emission",
    )
    parser.add_argument(
        "--shadow",
        action="store_true",
        help="also send the owner-only [SHADOW] action brief to email.urgent_to",
    )
    parser.add_argument(
        "--render-to",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the digest HTML that would have been sent to this file",
    )

    return parser.parse_args(argv)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
