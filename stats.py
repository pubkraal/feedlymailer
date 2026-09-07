"""The daily rollup that makes "busy week" falsifiable.

The old intro prompt asked the model to characterise the news with no baseline,
so "it is a busy week" was the only reachable answer. This module stores one row
per (day, category) and hands a prompt the numbers instead of an adjective.

The rollup is stored rather than derived on demand: the baseline is then one
indexed scan over `daily_metrics`, and it cannot drift when someone edits the
query that counts articles.
"""

import sqlite3
from datetime import date, datetime, timedelta, timezone

import baseline

METRICS = (
    "articles_fetched",
    "articles_new",
    "articles_relevant",
    "events_created",
    "developments_material",
    "actions_opened",
    "actions_escalated",
    "actions_closed",
    "actions_open_total",
)

AGGREGATE_CATEGORY = "*"
HISTORY_DAYS = 28

BASELINE_RULES = (
    "Any claim about volume or intensity must be grounded in the BASELINE block above; "
    "no adjective may be reached for that the numbers do not support.\n"
    'If a metric\'s verdict is "normal", the period is neither busy nor quiet for that metric '
    "and must not be described as either.\n"
    'If the verdicts say "insufficient_history", make no comparative claim at all: '
    "report the counts and say the baseline is not yet established."
)


def record_day(
    con: sqlite3.Connection,
    day: date,
    *,
    category: str = "",
    now: datetime | None = None,
    **counters,
) -> None:
    """Upsert one (day, category) row, and the '*' aggregate alongside it.

    Counters that are not named keep the value they already had, so a partial
    re-run corrects one metric without erasing the rest. The aggregate is
    recomputed from the stored category rows rather than accumulated, which is
    what makes re-running a day idempotent instead of doubling it.
    """
    unknown = sorted(set(counters) - set(METRICS))
    if unknown:
        raise ValueError(f"unknown metrics: {unknown}")

    if category == AGGREGATE_CATEGORY:
        raise ValueError(
            f"category {AGGREGATE_CATEGORY!r} is derived from the other categories, not recorded"
        )

    stamp = (now if now is not None else datetime.now(timezone.utc)).isoformat()
    names = [name for name in METRICS if name in counters]

    _upsert(
        con, day.isoformat(), category, stamp, names, [counters[name] for name in names]
    )
    _recompute_aggregate(con, day.isoformat(), stamp)
    con.commit()


def _upsert(
    con: sqlite3.Connection,
    day: str,
    category: str,
    stamp: str,
    names: list[str],
    values: list[int],
) -> None:
    columns = ", ".join(["day", "category", "computed_at", *names])
    placeholders = ", ".join(["?"] * (3 + len(names)))
    assignments = ", ".join(
        f"{name} = excluded.{name}" for name in ["computed_at", *names]
    )

    con.execute(
        f"INSERT INTO daily_metrics ({columns}) VALUES ({placeholders})"  # nosec B608
        f" ON CONFLICT(day, category) DO UPDATE SET {assignments}",
        [day, category, stamp, *values],
    )


def _recompute_aggregate(con: sqlite3.Connection, day: str, stamp: str) -> None:
    totals = con.execute(
        f"SELECT {', '.join(f'SUM({name})' for name in METRICS)} FROM daily_metrics"  # nosec B608
        " WHERE day = ? AND category <> ?",
        (day, AGGREGATE_CATEGORY),
    ).fetchone()

    _upsert(con, day, AGGREGATE_CATEGORY, stamp, list(METRICS), list(totals))


def counts_for(con: sqlite3.Connection, day: date) -> dict[str, dict[str, int]]:
    """Return {category: {metric: value}} for one day, aggregate row included."""
    rows = con.execute(
        f"SELECT category, {', '.join(METRICS)} FROM daily_metrics WHERE day = ?",  # nosec B608
        (day.isoformat(),),
    ).fetchall()

    return {row["category"]: {name: row[name] for name in METRICS} for row in rows}


def history(
    con: sqlite3.Connection,
    metric: str,
    *,
    day: date,
    category: str = AGGREGATE_CATEGORY,
    days: int = HISTORY_DAYS,
) -> list[float]:
    """Return the trailing values for a metric, EXCLUDING the given day itself.

    A day is a sample only if it has a stored row. A cron that did not run must
    not enter the history as a zero, which would drag the median down and make
    the next ordinary day look exceptional. Excluding the day itself matters for
    the same reason in reverse: a spike that is in its own history drags its own
    median up and reports itself as normal.

    Values come back oldest first. The primary-key index already yields that
    order, so the ORDER BY costs nothing; it is there so the contract does not
    depend on which index the planner happens to pick.
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric: {metric!r}")

    rows = con.execute(
        f"SELECT {metric} FROM daily_metrics"  # nosec B608
        " WHERE category = ? AND day >= ? AND day < ? ORDER BY day",
        (category, (day - timedelta(days=days)).isoformat(), day.isoformat()),
    ).fetchall()

    return [float(row[0]) for row in rows]


def verdicts(
    con: sqlite3.Connection,
    day: date,
    *,
    metrics: tuple[str, ...] = METRICS,
    category: str = AGGREGATE_CATEGORY,
) -> list[baseline.Verdict]:
    """Compare each metric on the given day against its own trailing history.

    A day with no stored row for the category is unmeasured, not empty: `record_day`
    may not have run yet, or the run may have failed before it. Every metric then
    answers `baseline.unmeasured`, which is what stops a missing rollup reading as
    an exceptionally quiet day.
    """
    today = counts_for(con, day).get(category)

    if today is None:
        return [baseline.unmeasured(metric) for metric in metrics]

    return [
        baseline.verdict(
            metric,
            float(today[metric]),
            history(con, metric, day=day, category=category),
        )
        for metric in metrics
    ]


def facts_block(con: sqlite3.Connection, day: date, **kwargs) -> str:
    """Render the numbers-only block a prompt is allowed to reason from."""
    return baseline.render_facts_block(verdicts(con, day, **kwargs))
