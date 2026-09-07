"""Derive the urgency of a recommended action from vulnerability facts."""

from datetime import date

URGENCY_ORDER: tuple[str, ...] = ("watch", "this_month", "this_week", "now")

_ACTIVE_EXPLOITATION = frozenset({"exploited_in_wild", "mass_exploitation"})


def rank(urgency: str) -> int:
    """Return the position of an urgency in URGENCY_ORDER."""
    return URGENCY_ORDER.index(urgency)


def is_escalation(old: str, new: str) -> bool:
    """Report whether the urgency moved up the scale."""
    return rank(new) > rank(old)


def _deadline_within(deadline: date | None, today: date, days: int) -> bool:
    if deadline is None:
        return False

    return 0 <= (deadline - today).days <= days


def derive_urgency(
    facts: dict[str, str],
    severity: str,
    deadline: date | None,
    today: date,
) -> str:
    """Return the urgency implied by the facts, severity and any deadline."""
    if facts.get("exploitation_status") in _ACTIVE_EXPLOITATION:
        return "now"

    if facts.get("kev_listed") == "true":
        return "now"

    if _deadline_within(deadline, today, 7):
        return "now"

    if facts.get("exploitation_status") == "poc_public":
        return "this_week"

    patch_available = facts.get("patch_status") == "patch_available"

    if patch_available and severity == "critical":
        return "this_week"

    if patch_available:
        return "this_month"

    if _deadline_within(deadline, today, 90):
        return "this_month"

    return "watch"
