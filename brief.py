"""Render the action-led brief: what the reader should do, with news as evidence.

The client digest (`templates.py`) reports articles. This reports *actions*, and an
event reaches it only because Gate 2 (`emission.py`) says an action changed. The
ladder in `assemble` is the whole mechanism that stops the brief becoming a
newsletter: an open action nobody's Gate 2 delta mentions is rendered nowhere at
all, however interesting the story behind it still is.

Nothing here characterises the period in prose. The one legitimate source for a
claim about volume is `stats.facts_block`, and this module renders those numbers
verbatim rather than reaching for an adjective they have not earned.
"""

import logging
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime

import actions
import emission
import events

log = logging.getLogger(__name__)

# Most urgent first; also the order the blocks are rendered in.
URGENCY_BLOCKS: tuple[str, ...] = ("now", "this_week", "this_month", "watch")

ESCALATED_PREFIX = "ESCALATED — "
SHADOW_PREFIX = "[SHADOW] "
DEFAULT_HEADING = "Action brief"

# The quiet brief states what the delta found and stops. It says nothing about how
# much news there was, because this module has not looked.
QUIET_LINE = "No action was created, escalated, superseded or closed today."

# What a brief says instead when the action stage did not finish. `actions.run` commits
# after each proposal lands, so rows survive a later failure inside the stage, and the
# empty change list a failed stage hands over is not evidence that nothing happened.
# Claiming a still ledger there is worse than saying nothing at all: it is the one
# reading a validation window must never be given by mistake.
DEGRADED_LINE = (
    "The action stage did not finish, so this brief is incomplete:"
    " the ledger may have moved in ways it does not show."
)
DEGRADED_MARK = "incomplete"

# Where each Gate 2 change kind lands. A kind that is in neither map is rendered
# nowhere: a brief that guesses at an unknown change would be asserting something
# the emission ladder never said.
_FULL_BLOCK_KINDS = frozenset({"created", "escalated"})
_STILL_OPEN_KINDS = frozenset({"ageing"})
_CLOSED_KINDS = frozenset({"closed", "superseded"})

_HEADINGS = {
    "now": "Now",
    "this_week": "This week",
    "this_month": "This month",
    "watch": "Watch",
}

_ACCENTS = {
    "now": "#b91c1c",
    "this_week": "#b45309",
    "this_month": "#0078FF",
    "watch": "#64748b",
}

_STILL_OPEN_HEADING = "Still open"
_CLOSED_HEADING = "Closed"
_EXPIRED_HEADING = "Expired unactioned"
_BASELINE_HEADING = "Baseline"


@dataclass(frozen=True)
class Item:
    """One action, the event it cites, and the change that earned it a place."""

    action: dict
    event: dict
    change: emission.Change | None


@dataclass(frozen=True)
class Brief:
    """Everything one morning's brief says, before it is rendered."""

    now: list[Item]
    this_week: list[Item]
    this_month: list[Item]
    watch: list[Item]
    still_open: list[Item]
    closed: list[Item]
    expired: list[dict]
    quiet: bool
    baseline: str
    degraded: bool = False


def assemble(
    con: sqlite3.Connection,
    *,
    changes: list[emission.Change],
    expired: list[dict],
    day: date | datetime,
    baseline_block: str = "",
    degraded: bool = False,
) -> Brief:
    """Place each Gate 2 change on the emission ladder and return the brief.

    `quiet` ignores the ageing block on purpose. A checkpoint reminder repeats
    something the reader was already told; it is not news that their to-do list
    changed, because it did not.

    A degraded brief is never quiet, whatever the delta held: `quiet` is a positive
    claim about the ledger, and a stage that did not finish has not earned it.
    """
    on = _as_date(day)
    blocks: dict[str, list[Item]] = {name: [] for name in URGENCY_BLOCKS}
    still_open: list[Item] = []
    closed: list[Item] = []

    for change in changes:
        item = _item(con, change, on)

        if item is None:
            continue

        _place(item, change, blocks=blocks, still_open=still_open, closed=closed)

    changed = any(blocks.values()) or bool(closed) or bool(expired)

    return Brief(
        now=blocks["now"],
        this_week=blocks["this_week"],
        this_month=blocks["this_month"],
        watch=blocks["watch"],
        still_open=still_open,
        closed=closed,
        expired=list(expired),
        quiet=not changed and not degraded,
        baseline=baseline_block,
        degraded=degraded,
    )


def _place(
    item: Item,
    change: emission.Change,
    *,
    blocks: dict[str, list[Item]],
    still_open: list[Item],
    closed: list[Item],
) -> None:
    # The row, not the change kind, decides whether the reader can still act. One run
    # can lift an action's urgency and then kill it — `actions._apply` escalates
    # before it lands a supersession, and `close_for_event` runs after both — and
    # `emission._classify` ranks the escalation above either, deliberately. Placing
    # that by kind alone printed a dead instruction in the Now block, above its own
    # replacement, and left the Closed block silent about it.
    if item.action["state"] not in actions.LIVE_STATES:
        closed.append(item)

        return

    if change.kind in _FULL_BLOCK_KINDS:
        blocks[item.action["urgency"]].append(item)

        return

    if change.kind in _STILL_OPEN_KINDS:
        still_open.append(item)

        return

    if change.kind in _CLOSED_KINDS:
        closed.append(item)

        return

    log.warning("Brief does not know where to put a %s change", change.kind)


def _item(con: sqlite3.Connection, change: emission.Change, day: date) -> Item | None:
    row = con.execute(
        "SELECT * FROM actions WHERE action_id = ?", (change.action_id,)
    ).fetchone()

    if row is None:
        log.warning("Brief skips a change to unknown action %s", change.action_id)

        return None

    action = dict(row)
    action["age_days"] = _age_days(action["created_at"], day)
    event = (
        None
        if action["event_id"] is None
        else events.event_row(con, action["event_id"])
    )

    return Item(action=action, event=event or {}, change=change)


def _age_days(created_at: str, day: date) -> int:
    return (day - datetime.fromisoformat(created_at).date()).days


def _as_date(day: date | datetime) -> date:
    if isinstance(day, datetime):
        return day.date()

    return day


def counts(brief: Brief) -> dict[str, int]:
    """How many actions the brief puts at each urgency."""
    return {name: len(getattr(brief, name)) for name in URGENCY_BLOCKS}


def subject(brief: Brief, day: date | datetime) -> str:
    """The subject line, always marked [SHADOW] so the owner can filter it."""
    tally = counts(brief)
    counted = ", ".join(
        f"{tally[name]} {_HEADINGS[name].lower()}" for name in URGENCY_BLOCKS
    )
    mark = f"{DEGRADED_MARK} — " if brief.degraded else ""

    return f"{SHADOW_PREFIX}{_as_date(day).isoformat()} — {mark}{counted}"


def render_text(brief: Brief) -> str:
    """Render the brief as plain text, one block per section that has content."""
    blocks: list[str] = []
    notice = _notice(brief)

    if notice:
        blocks.append(notice)

    for name in URGENCY_BLOCKS:
        items = getattr(brief, name)

        if items:
            blocks.append(
                "\n\n".join([_HEADINGS[name]] + [_text_item(item) for item in items])
            )

    blocks.extend(_text_list(_STILL_OPEN_HEADING, brief.still_open, _still_open_line))
    blocks.extend(_text_list(_CLOSED_HEADING, brief.closed, _closed_line))
    blocks.extend(_text_list(_EXPIRED_HEADING, brief.expired, _expired_line))

    if brief.baseline:
        blocks.append(f"{_BASELINE_HEADING}\n{brief.baseline}")

    return "\n\n".join(blocks)


def _notice(brief: Brief) -> str:
    """The one line a brief leads with when it cannot lead with an action."""
    if brief.degraded:
        return DEGRADED_LINE

    if brief.quiet:
        return QUIET_LINE

    return ""


def _text_list(heading: str, rows: list, line) -> list[str]:
    if not rows:
        return []

    return ["\n".join([heading] + [f"- {line(row)}" for row in rows])]


def _text_item(item: Item) -> str:
    action = item.action
    lines = [line for line in [action["condition"]] if line]
    lines.append(f"{_prefix(item)}{action['text']}")

    if action["verification"]:
        lines.append(f"Verification: {action['verification']}")

    if action["why"]:
        lines.append(f"Why: {action['why']}")

    citation = _citation(item)

    if citation:
        lines.append(f"Event: {citation}")

    return "\n".join(lines)


def _prefix(item: Item) -> str:
    if item.change is not None and item.change.kind == "escalated":
        return ESCALATED_PREFIX

    return ""


def _citation(item: Item) -> str:
    if not item.event:
        return ""

    return f"{item.event['title']} (event {item.event['event_id']})"


def _still_open_line(item: Item) -> str:
    action = item.action

    return (
        f"{action['text']} — {action['age_days']} days old,"
        f" {action['state']}, {action['urgency']}"
    )


def _closed_line(item: Item) -> str:
    return f"You can stop watching: {item.action['text']} — {_closed_detail(item)}"


def _closed_detail(item: Item) -> str:
    """Why the reader can stop watching, from the row when the change is about something else.

    An action that escalated and died in the same run arrives here as an `escalated`
    change whose detail is the urgency move — true, and no account at all of what
    ended it.
    """
    if item.change is not None and item.change.kind in _CLOSED_KINDS:
        return item.change.detail

    successor = item.action["superseded_by"]

    if successor is not None:
        return f"superseded by action {successor}"

    return f"closed as {item.action['state']}"


def _expired_line(row: dict) -> str:
    """What an expiry means, which depends on whether the reader ever saw the advice.

    An expiry with no emission behind it is the system's silence, not the reader's:
    the flag was off, or every brief that would have carried it failed to send. In a
    window whose whole purpose is to tell those two apart, blaming the reader for
    advice they were never given is the one reading that must not be printed.
    """
    if row["emit_count"]:
        return f"{row['text']} — nobody acted on it before it expired"

    return f"{row['text']} — expired before it was ever briefed"


def render_html(brief: Brief, cfg: dict) -> str:
    """Render the brief as an email, in the client digest's visual language."""
    heading = cfg.get("digest", {}).get("brief_heading", DEFAULT_HEADING)
    sections = "".join(
        [
            _html_notice(brief),
            *[_html_block(name, getattr(brief, name)) for name in URGENCY_BLOCKS],
            _html_list(_STILL_OPEN_HEADING, brief.still_open, _still_open_line),
            _html_list(_CLOSED_HEADING, brief.closed, _closed_line),
            _html_list(_EXPIRED_HEADING, brief.expired, _expired_line),
            _html_baseline(brief),
        ]
    )

    return _document(heading=heading, brief=brief, sections=sections)


def _document(*, heading: str, brief: Brief, sections: str) -> str:
    tally = counts(brief)
    total = sum(tally.values())

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>{_esc(heading)}</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"
        rel="stylesheet">
</head>
<body style="margin:0;padding:0;background:#f1f5f9;font-family:'Inter',-apple-system,
             BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif;">
  <table width="100%" cellpadding="0" cellspacing="0" role="presentation">
    <tr><td align="center" style="padding:40px 16px;">
      <table width="600" cellpadding="0" cellspacing="0" role="presentation"
             style="max-width:600px;width:100%;">

        <tr><td style="background:#ffffff;border-radius:12px 12px 0 0;
                        padding:32px 32px 24px;border-top:3px solid #0078FF;">
          <table width="100%" cellpadding="0" cellspacing="0" role="presentation">
            <tr>
              <td>
                <p style="margin:0 0 4px;font-size:13px;font-weight:600;letter-spacing:.08em;
                          text-transform:uppercase;color:#94a3b8;">{_esc(heading)}</p>
                <p style="margin:0;font-size:12px;color:#94a3b8;">
                  What to do, and why. Not for clients.
                </p>
              </td>
              <td align="right" valign="top">
                <span style="display:inline-block;background:#f0f7ff;color:#0078FF;
                             font-size:12px;font-weight:600;padding:5px 12px;
                             border-radius:20px;">
                  {total} action{'s' if total != 1 else ''}
                </span>
              </td>
            </tr>
          </table>
        </td></tr>
{sections}
        <tr><td style="background:#ffffff;border-radius:0 0 12px 12px;
                        padding:24px 32px;text-align:center;
                        border-top:1px solid #e2e8f0;">
          <p style="margin:0 0 6px;font-size:11px;color:#94a3b8;letter-spacing:.04em;">
            Curated by John Kraal
          </p>
          <p style="margin:0;font-size:14px;">
            <span style="color:#0f172a;font-weight:600;">caas</span><span style="color:#0078FF;font-weight:600;">&nbsp;&#9679; consultancy</span>
          </p>
        </td></tr>

      </table>
    </td></tr>
  </table>
</body>
</html>"""


def _html_notice(brief: Brief) -> str:
    notice = _notice(brief)

    if not notice:
        return ""

    return f"""
        <tr><td style="background:#ffffff;padding:0 32px 24px;">
          <p style="margin:0;font-size:15px;line-height:1.65;color:#475569;
                    border-top:1px solid #e2e8f0;padding-top:20px;">
            {_esc(notice)}
          </p>
        </td></tr>"""


def _html_block(name: str, items: list[Item]) -> str:
    if not items:
        return ""

    cards = "".join(_html_card(item, _ACCENTS[name]) for item in items)

    return f"""
        <tr><td style="background:#ffffff;padding:20px 32px 4px;">
          {_html_heading(_HEADINGS[name], _ACCENTS[name], len(items))}
        </td></tr>
        <tr><td style="background:#ffffff;padding:0 32px 8px;">{cards}
        </td></tr>"""


def _html_heading(label: str, colour: str, count: int) -> str:
    return f"""<h2 style="margin:0;font-size:13px;font-weight:700;color:{colour};
                      text-transform:uppercase;letter-spacing:.1em;">
            {_esc(label)} <span style="color:#94a3b8;">({count})</span>
          </h2>
          <div style="width:32px;height:2px;background:{colour};margin-top:8px;"></div>"""


def _html_card(item: Item, colour: str) -> str:
    action = item.action
    parts = [
        _html_line(
            action["condition"],
            "font-size:13px;line-height:1.6;color:#64748b;margin:0 0 6px;",
        ),
        f"""
            <h3 style="margin:0 0 10px;font-size:17px;font-weight:600;line-height:1.4;
                       color:#0f172a;">{_esc(_prefix(item))}{_esc(action['text'])}</h3>""",
        _html_labelled("Verification", action["verification"], colour),
        _html_line(
            f"Why: {action['why']}" if action["why"] else "",
            "font-size:13px;line-height:1.6;color:#475569;margin:0 0 6px;",
        ),
        _html_line(
            f"Event: {_citation(item)}" if _citation(item) else "",
            "font-size:12px;line-height:1.6;color:#94a3b8;margin:0;",
        ),
    ]

    return f"""
          <div style="background:#ffffff;border:1px solid #e2e8f0;
                      border-left:3px solid {colour};border-radius:10px;
                      padding:22px 26px;margin-bottom:14px;">{''.join(parts)}
          </div>"""


def _html_labelled(label: str, value: str | None, colour: str) -> str:
    if not value:
        return ""

    return f"""
            <div style="background:#f8fafc;border-left:2px solid {colour};
                        padding:10px 14px;margin:0 0 10px;border-radius:0 6px 6px 0;">
              <span style="font-size:10px;font-weight:600;color:{colour};
                           text-transform:uppercase;letter-spacing:.08em;">{_esc(label)}</span>
              <p style="margin:4px 0 0;font-size:13px;line-height:1.55;color:#334155;">
                {_esc(value)}
              </p>
            </div>"""


def _html_line(value: str, style: str) -> str:
    if not value:
        return ""

    return f"""
            <p style="{style}">{_esc(value)}</p>"""


def _html_list(heading: str, rows: list, line) -> str:
    if not rows:
        return ""

    items = "".join(f"""
              <li style="margin-bottom:6px;font-size:13px;line-height:1.55;color:#334155;">
                {_esc(line(row))}
              </li>""" for row in rows)

    return f"""
        <tr><td style="background:#ffffff;padding:8px 32px 12px;">
          <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                      padding:18px 24px;">
            <h2 style="margin:0 0 10px;font-size:12px;font-weight:700;color:#94a3b8;
                        text-transform:uppercase;letter-spacing:.1em;">{_esc(heading)}</h2>
            <ul style="margin:0;padding-left:20px;">{items}
            </ul>
          </div>
        </td></tr>"""


def _html_baseline(brief: Brief) -> str:
    if not brief.baseline:
        return ""

    return f"""
        <tr><td style="background:#ffffff;padding:8px 32px 20px;">
          <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;
                      padding:18px 24px;">
            <h2 style="margin:0 0 10px;font-size:12px;font-weight:700;color:#94a3b8;
                        text-transform:uppercase;letter-spacing:.1em;">{_esc(_BASELINE_HEADING)}</h2>
            <pre style="margin:0;font-size:12px;line-height:1.6;color:#475569;
                        white-space:pre-wrap;font-family:ui-monospace,Menlo,Consolas,monospace;">{_esc(brief.baseline)}</pre>
          </div>
        </td></tr>"""


def _esc(value: str) -> str:
    return (
        (value or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )
