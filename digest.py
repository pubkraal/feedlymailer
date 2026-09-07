#!/usr/bin/env python3
"""Digest entry point: ingest every run, email only when the schedule allows it.

Ingest is unconditional and cheap; the LLM stages run only when a digest is
actually going out, and every verdict is persisted before the email is sent so
a failed delivery is retried without paying to score the same articles again.
"""

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import llm
import relevance
import schedule
import store
from config import load_config
from feeds import fetch_rss_articles
from mailer import SendError, send_digest
from templates import render_email

log = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / "state.db"

_DEFAULT_MAX_RELEVANT = 5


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
    run_id = store.start_run(con, now)
    usage = llm.UsageTracker()

    try:
        fetched = fetch_rss_articles(cfg)
        new = store.filter_unseen(con, fetched)
        for article in new:
            store.upsert_article(con, article, run_id, now)

        log.info("Fetched %d articles, %d new", len(fetched), len(new))

        emit, reason = schedule.should_emit(now, store.last_emission(con))
        log.info("Emission decision: emit=%s reason=%s", emit, reason)

        emitted = False
        if emit:
            client = llm.build_client(cfg["anthropic"]["api_key"])
            emitted = _emit(con, cfg, client, run_id, now, usage)

        store.prune_bodies(con, now)
        store.finish_run(
            con,
            run_id,
            "ok",
            _utc_now(),
            emitted=int(emitted),
            articles_fetched=len(fetched),
            articles_new=len(new),
            **_usage_counters(usage),
        )

        return 0
    except Exception as exc:
        log.exception("Digest run failed")
        store.finish_run(
            con, run_id, "failed", _utc_now(), error=str(exc), **_usage_counters(usage)
        )

        return 1
    finally:
        con.close()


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


def _emit(con, cfg: dict, client, run_id: int, now: datetime, usage) -> bool:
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

    return parser.parse_args(argv)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
