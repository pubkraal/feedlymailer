#!/usr/bin/env python3
"""Digest entry point: ingest every run, email only when the schedule allows it.

Ingest is unconditional and cheap; the LLM stages run only when a digest is
actually going out, and every verdict is persisted before the email is sent so
a failed delivery is retried without paying to score the same articles again.

The knowledge-base step sits between ingest and the emission gate, so a run that
falls outside the window still builds knowledge and an emitting run's dossiers
already hold everything ingested since the last email. It is wrapped: a
knowledge base that can take down the digest is worse than no knowledge base.
"""

import argparse
import logging
import sys
from dataclasses import dataclass, fields
from datetime import datetime, timezone
from pathlib import Path

import llm
import relevance
import resolve
import schedule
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

        emit, reason = schedule.should_emit(now, store.last_emission(con))
        log.info("Emission decision: emit=%s reason=%s", emit, reason)

        emitted = False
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

        store.prune_bodies(con, now)
        closed = _close_run(
            con,
            run_id,
            "ok" if kb.ok else "partial",
            usage,
            emitted=int(emitted),
            articles_fetched=len(fetched),
            articles_new=len(new),
            articles_extracted=kb.extracted,
            events_created=kb.stats.events_created,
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

        return con
    except Exception:
        log.exception("Could not open the state database at %s", path)
        if con is not None:
            con.close()

        return None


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

    model = cfg.get("anthropic", {}).get("model", llm.SONNET)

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
        "--render-to",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the digest HTML that would have been sent to this file",
    )

    return parser.parse_args(argv)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
