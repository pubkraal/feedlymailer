"""Robust baselines that make volume claims falsifiable."""

from dataclasses import dataclass

MIN_HISTORY_DAYS = 14

_MAD_CONSTANT = 0.6745
_IQR_CONSTANT = 1.349
_ELEVATED_AT = 1.0
_EXCEPTIONAL_AT = 2.0


@dataclass(frozen=True)
class Verdict:
    """A falsifiable statement about how today compares with its baseline."""

    metric: str
    today: float | None
    median: float | None
    mad: float | None
    robust_z: float | None
    label: str
    sufficient: bool


def median(values: list[float]) -> float | None:
    """Return the median of values, or None when there are no values."""
    if not values:
        return None

    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2 == 1:
        return float(ordered[mid])

    return (ordered[mid - 1] + ordered[mid]) / 2


def mad(values: list[float]) -> float | None:
    """Return the median absolute deviation of values, or None when empty."""
    centre = median(values)
    if centre is None:
        return None

    return median([abs(value - centre) for value in values])


def robust_z(today: float, values: list[float]) -> float | None:
    """Return the MAD-scaled deviation of today from the history, or None."""
    centre = median(values)
    if centre is None:
        return None

    scale = _spread(values)
    if not scale:
        return None

    return _MAD_CONSTANT * (today - centre) / scale


def _spread(values: list[float]) -> float:
    deviation = mad(values)
    if deviation:
        return deviation

    return _iqr_scale(values)


def _iqr_scale(values: list[float]) -> float:
    ordered = sorted(values)
    half = len(ordered) // 2
    if half == 0:
        return 0.0

    low = median(ordered[:half])
    high = median(ordered[len(ordered) - half :])

    return (high - low) / _IQR_CONSTANT


def verdict(metric: str, today: float, history: list[float]) -> Verdict:
    """Compare today against its history and label the result."""
    score = robust_z(today, history)
    sufficient = len(history) >= MIN_HISTORY_DAYS

    return Verdict(
        metric=metric,
        today=today,
        median=median(history),
        mad=mad(history),
        robust_z=score,
        label=_label(score, sufficient=sufficient),
        sufficient=sufficient,
    )


def unmeasured(metric: str) -> Verdict:
    """The verdict for a metric whose day was never counted at all.

    Distinct from a day of zeros, which is a real observation. A rollup that was
    never written is not evidence of a quiet day, and reading its absence as zero
    once told a client the period was exceptionally quiet on the strength of a
    counter that never ran — the same confusion `history` refuses for the trailing
    days, and it must not come back in through today.
    """
    return Verdict(
        metric=metric,
        today=None,
        median=None,
        mad=None,
        robust_z=None,
        label=_label(None, sufficient=False),
        sufficient=False,
    )


def _label(score: float | None, *, sufficient: bool) -> str:
    if not sufficient:
        return "insufficient_history"

    if score is None:
        return "undefined"

    magnitude = abs(score)
    if magnitude < _ELEVATED_AT:
        return "normal"

    if magnitude < _EXCEPTIONAL_AT:
        return "elevated" if score > 0 else "subdued"

    return "exceptional" if score > 0 else "very_quiet"


def render_facts_block(verdicts: list[Verdict]) -> str:
    """Render verdicts as a deterministic numbers-only block for a prompt."""
    sufficient = bool(verdicts) and all(item.sufficient for item in verdicts)
    header = f"baseline metrics={len(verdicts)} sufficient={_yes_no(sufficient)}"

    return "\n".join([header] + [_render_line(item) for item in verdicts])


def _render_line(item: Verdict) -> str:
    return (
        f"{item.metric} today={_number(item.today)} median={_number(item.median)} "
        f"mad={_number(item.mad)} z={_number(item.robust_z)} {item.label}"
    )


def _number(value: float | None) -> str:
    if value is None:
        return "n/a"

    return f"{value:.1f}"


def _yes_no(value: bool) -> str:
    return "yes" if value else "no"
