#!/usr/bin/env python3
"""kb.py — read-only inspection of the digest knowledge base.

Never migrates or otherwise mutates the database: the connection is opened
`mode=ro`, so a stale schema is reported rather than fixed, a WAL pragma is
never written into the file header, and a mistyped path is an error instead
of a new empty database.
"""

import argparse
import json
import re
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

import store

DB_PATH = Path(__file__).parent / "state.db"

_DURATION = re.compile(r"(\d+)([mhdw])")

_DURATION_UNITS = {
    "m": "minutes",
    "h": "hours",
    "d": "days",
    "w": "weeks",
}

_ARTICLE_KEYS = (
    "id",
    "title",
    "url",
    "source",
    "category",
    "published_at",
    "first_seen_at",
    "relevant",
    "sent_at",
)

_SELECT_ARTICLES = (
    "SELECT article_id AS id, title, url, source, category, published_at,"
    " first_seen_at, relevant, sent_at FROM articles"
    " WHERE first_seen_at >= ? ORDER BY first_seen_at DESC, article_id"
)


def parse_since(value: str, now: datetime) -> datetime:
    """Resolve a --since value: a duration such as 7d, or an ISO 8601 date or datetime."""
    duration = _DURATION.fullmatch(value)

    if duration is not None:
        amount, unit = duration.groups()

        try:
            return now - timedelta(**{_DURATION_UNITS[unit]: int(amount)})
        except OverflowError:
            raise ValueError(
                f"--since value {value!r} reaches further back than a date can go"
            ) from None

    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        raise ValueError(
            f"unrecognised --since value {value!r}: expected a duration like 7d,"
            " 24h, 30m or 2w, or an ISO 8601 date"
        ) from None

    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)

    return moment


def articles_since(con, since: datetime) -> list[dict]:
    """Return the articles first seen at or after the given moment, newest first.

    `first_seen_at` is stored as a UTC ISO string and compared as text, so the
    cutoff is normalised to UTC first: an offset-carrying `since` would
    otherwise select by wall clock rather than by instant.
    """
    rows = con.execute(
        _SELECT_ARTICLES, (since.astimezone(timezone.utc).isoformat(),)
    ).fetchall()

    return [dict(zip(_ARTICLE_KEYS, row)) for row in rows]


def _marker(row: dict) -> str:
    if row["relevant"] is None:
        return "unscored"

    if not row["relevant"]:
        return "not-relevant"

    if row["sent_at"]:
        return "sent"

    return "relevant"


def _text_line(row: dict) -> str:
    return (
        f"{row['first_seen_at'][:10]}  {_marker(row):<12}"
        f"  {(row['category'] or '-'):<14}  {(row['source'] or '-'):<22}  {row['title']}"
    )


def render_articles(rows: list[dict], fmt: str) -> str:
    """Render article rows as scannable text or as JSON."""
    if fmt == "json":
        return json.dumps(rows, indent=2)

    return "\n".join([*(_text_line(row) for row in rows), f"{len(rows)} articles"])


def _connect_readonly(path) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)


def _articles_command(args) -> int:
    try:
        since = parse_since(args.since, datetime.now(timezone.utc))
    except ValueError as exc:
        print(exc, file=sys.stderr)

        return 2

    try:
        con = _connect_readonly(args.db)
    except sqlite3.OperationalError as exc:
        print(f"cannot open {args.db}: {exc}", file=sys.stderr)

        return 2

    try:
        version = con.execute("PRAGMA user_version").fetchone()[0]

        if version < store.SCHEMA_VERSION:
            print(
                f"{args.db} is at schema v{version}, but v{store.SCHEMA_VERSION} is"
                " required; run digest.py to migrate it",
                file=sys.stderr,
            )

            return 2

        print(render_articles(articles_since(con, since), args.format))
    finally:
        con.close()

    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kb.py", description="Inspect the digest knowledge base."
    )
    subcommands = parser.add_subparsers(dest="command", required=True)

    articles = subcommands.add_parser(
        "articles", help="list articles first seen since a given moment"
    )
    articles.add_argument(
        "--since", required=True, help="duration (7d, 24h, 30m, 2w) or ISO 8601 date"
    )
    articles.add_argument("--db", type=Path, default=DB_PATH, help="database path")
    articles.add_argument("--format", choices=("text", "json"), default="text")
    articles.set_defaults(handler=_articles_command)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the kb CLI, returning the process exit code."""
    args = _build_parser().parse_args(argv)

    return args.handler(args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
