"""Decides whether the digest should be emailed at a given moment."""

from dataclasses import dataclass
from datetime import datetime, time, timedelta, timezone


@dataclass(frozen=True)
class EmitWindow:
    """Daily window, inclusive at both ends, plus the recovery silence budget."""

    start: time = time(4, 0)
    end: time = time(8, 0)
    max_silence: timedelta = timedelta(hours=26)


DEFAULT_WINDOW = EmitWindow()


def _as_utc(value: datetime | None, label: str) -> datetime | None:
    if value is None:
        return None

    if value.tzinfo is None:
        raise ValueError(f"{label} must be timezone-aware")

    return value.astimezone(timezone.utc)


def should_emit(
    now: datetime,
    last_emission: datetime | None,
    window: EmitWindow = DEFAULT_WINDOW,
) -> tuple[bool, str]:
    """Decide whether to send the digest now, with a machine-readable reason."""
    now = _as_utc(now, "now")
    last_emission = _as_utc(last_emission, "last_emission")

    if last_emission is not None and last_emission.date() == now.date():
        return False, "already_sent_today"

    if window.start <= now.time() <= window.end:
        return True, "in_window"

    if last_emission is None or now - last_emission > window.max_silence:
        return True, "recovery_max_silence"

    return False, "outside_window"
