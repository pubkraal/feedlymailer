"""Gate 2 of the digest pipeline: decide which action changes are worth emitting."""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

_URGENCY_RANK = {"watch": 0, "this_month": 1, "this_week": 2, "now": 3}
_WEEK = timedelta(days=7)

# The widening ladder, as the gap each emission earns: day 3, day 7, then weekly.
_WIDTHS = {1: timedelta(days=3), 2: _WEEK}
# The two closures the system makes: `actions.close_for_event` when an event answers
# the advice, and `actions.expire` when the advice runs out of life. 'dismissed' is
# missing on purpose, and 'superseded' has a branch of its own. Only `kb.py actions
# dismiss` ever writes 'dismissed', so it is the reader's own verdict on their own
# estate — telling them tomorrow that they can stop watching something they struck off
# themselves is not news. 'completed' has to be reported whatever wrote it, because
# `close_for_event` writes it too, and that one is news.
_CLOSED_STATES = frozenset({"completed", "expired"})

# Live means open or snoozed in every rule in this module, not in some of them.
# `kb.py actions snooze` is the first writer of 'snoozed', and it defers an action
# by moving `next_surface_at`, not by taking it out of play: a snoozed action ages
# when its checkpoint falls due, and its closure is reported like any other. Rules
# that read 'open' where the rest of the module reads live left a snoozed action
# that could never come back and could never be seen to end.
_LIVE_STATES = frozenset({"open", "snoozed"})


@dataclass(frozen=True)
class ActionState:
    action_id: int
    fingerprint: str
    urgency: str
    state: str
    created_at: datetime
    last_emitted_at: datetime | None
    emit_count: int
    next_surface_at: datetime | None
    superseded_by: int | None = None


@dataclass(frozen=True)
class Change:
    action_id: int
    kind: str
    detail: str


def action_delta(
    before: list[ActionState],
    after: list[ActionState],
    now: datetime,
) -> list[Change]:
    """Return the emission-worthy changes between two snapshots, by action_id."""
    previous = {action.action_id: action for action in before}
    changes = []

    for action in after:
        change = _classify(previous.get(action.action_id), action, now)
        if change is not None:
            changes.append(change)

    return sorted(changes, key=lambda change: change.action_id)


def _classify(
    before: ActionState | None,
    after: ActionState,
    now: datetime,
) -> Change | None:
    if before is None:
        # An action that was already closed the first time Gate 2 saw it never stood
        # in front of anyone: it was created and answered inside one run — a monitor
        # opened on an event that reached `mitigated` the same day. Reporting it as
        # new tells the reader to do something the system has already recorded as
        # done, which is the failure this gate exists to prevent.
        if after.state not in _LIVE_STATES:
            return None

        return Change(
            action_id=after.action_id,
            kind="created",
            detail=f"new action at urgency {after.urgency}",
        )

    if _URGENCY_RANK[after.urgency] > _URGENCY_RANK[before.urgency]:
        return Change(
            action_id=after.action_id,
            kind="escalated",
            detail=f"urgency {before.urgency} -> {after.urgency}",
        )

    if after.state == "superseded" and before.state != "superseded":
        successor = (
            after.superseded_by if after.superseded_by is not None else "unknown"
        )

        return Change(
            action_id=after.action_id,
            kind="superseded",
            detail=f"superseded by action {successor}",
        )

    if after.state in _CLOSED_STATES and before.state in _LIVE_STATES:
        return Change(
            action_id=after.action_id,
            kind="closed",
            detail=f"closed as {after.state}",
        )

    if _is_ageing(before, after, now):
        return Change(
            action_id=after.action_id,
            kind="ageing",
            detail=f"due for review since {after.next_surface_at.isoformat()}",
        )

    return None


def _utc(moment: datetime) -> datetime:
    """Read a naive timestamp as the UTC it is, so two of them can be compared.

    Every timestamp this module is handed is UTC; only whether it says so varies,
    and it varies within one caller — actions.py stores an aware stamp and reads it
    back aware, while the clock the caller passes in may be naive. Comparing the two
    raised TypeError, and only on an action's second run, because the first has no
    checkpoint to compare against.
    """
    if moment.tzinfo is None:
        return moment.replace(tzinfo=timezone.utc)

    return moment


def _is_ageing(before: ActionState, after: ActionState, now: datetime) -> bool:
    if after.state not in _LIVE_STATES:
        return False

    if after.urgency != before.urgency:
        return False

    if after.next_surface_at is None:
        return False

    return _utc(after.next_surface_at) <= _utc(now)


def should_send(changes: list[Change]) -> bool:
    """Report whether any change justifies sending a digest email."""
    return bool(changes)


def next_checkpoint(action: ActionState, now: datetime) -> datetime | None:
    """Return when an action should re-surface on the widening ageing ladder.

    The first two rungs are measured from creation, which is what makes the ladder
    widen — day 3, day 7, then weekly. `now` is what keeps it a ladder rather than a
    fixed timetable: an action first emitted eight days after it was created would
    otherwise be written with a rung already five days in the past, read back as due
    on the very next run, and repeated in the brief on three consecutive days.
    """
    if action.state not in _LIVE_STATES:
        return None

    if action.emit_count <= 0:
        return None

    rung = _rung(action)
    floor = now + _WIDTHS.get(action.emit_count, _WEEK)

    return rung if _utc(rung) >= _utc(floor) else floor


def _rung(action: ActionState) -> datetime:
    if action.emit_count in _WIDTHS:
        return action.created_at + _WIDTHS[action.emit_count]

    if action.last_emitted_at is None:
        return action.created_at + _WEEK * (action.emit_count - 1)

    return action.last_emitted_at + _WEEK
