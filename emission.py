"""Gate 2 of the digest pipeline: decide which action changes are worth emitting."""

from dataclasses import dataclass
from datetime import datetime, timedelta

_URGENCY_RANK = {"watch": 0, "this_month": 1, "this_week": 2, "now": 3}
_CLOSED_STATES = frozenset({"completed", "expired"})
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

    if after.state in _CLOSED_STATES and before.state == "open":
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


def _is_ageing(before: ActionState, after: ActionState, now: datetime) -> bool:
    if after.state != "open":
        return False

    if after.urgency != before.urgency:
        return False

    return after.next_surface_at is not None and after.next_surface_at <= now


def should_send(changes: list[Change]) -> bool:
    """Report whether any change justifies sending a digest email."""
    return bool(changes)


def next_checkpoint(action: ActionState, now: datetime) -> datetime | None:
    """Return when an action should re-surface on the widening ageing ladder."""
    del now

    if action.state not in _LIVE_STATES:
        return None

    if action.emit_count <= 0:
        return None

    if action.emit_count == 1:
        return action.created_at + timedelta(days=3)

    if action.emit_count == 2:
        return action.created_at + timedelta(days=7)

    if action.last_emitted_at is None:
        return action.created_at + timedelta(days=7 * (action.emit_count - 1))

    return action.last_emitted_at + timedelta(days=7)
