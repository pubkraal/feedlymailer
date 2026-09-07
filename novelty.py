"""Gate 1: decide whether an asserted fact adds anything to the knowledge base."""

import math
from dataclasses import dataclass

EXPLOITATION_SCALE = (
    "theoretical",
    "poc_public",
    "exploited_in_wild",
    "mass_exploitation",
)


SET_DIFFERENCE_KEYS = (
    "affected_vendor",
    "affected_product",
    "victim_org",
    "advisory_issuer",
    "confirmed_by",
    "regulator_action",
)


MAGNITUDE_KEYS = ("affected_count", "record_count", "ransom_amount")


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    numeric: float | None = None


def _exploitation_status(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if fact.value not in EXPLOITATION_SCALE:
        return False, "unknown_key"

    indexes = [
        EXPLOITATION_SCALE.index(f.value)
        for f in prior
        if f.value in EXPLOITATION_SCALE
    ]
    if not indexes:
        return True, "first_assertion"

    highest = max(indexes)
    new = EXPLOITATION_SCALE.index(fact.value)
    if new > highest:
        return True, "forward_transition"
    if new == highest:
        return False, "duplicate"

    return False, "backward_transition"


def _patch_status(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if not prior:
        return True, "first_assertion"
    if prior[-1].value == fact.value:
        return False, "duplicate"

    return True, "value_changed"


def _attribution(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if not prior:
        return True, "first_assertion"
    if any(f.value == fact.value for f in prior):
        return False, "duplicate"

    return True, "contradiction"


def _set_difference(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if any(f.value == fact.value for f in prior):
        return False, "duplicate"

    return True, "first_assertion"


def _crosses_order_of_magnitude(new: float, old: float) -> bool:
    if new <= old:
        return False

    return math.floor(math.log10(new)) != math.floor(math.log10(old))


def _magnitude(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if fact.numeric is None:
        return False, "unknown_key"

    numerics = [f.numeric for f in prior if f.numeric is not None]
    if not numerics:
        return True, "first_assertion"

    old = max(numerics)
    new = fact.numeric
    if old == 0:
        if new > 0:
            return True, "magnitude_change"

        return False, "insignificant_change"

    if new >= 2 * old or new <= 0.5 * old:
        return True, "magnitude_change"

    if _crosses_order_of_magnitude(new, old):
        return True, "magnitude_change"

    return False, "insignificant_change"


def _band(score: float) -> str:
    if score <= 0:
        return "none"
    if score < 4:
        return "low"
    if score < 7:
        return "medium"
    if score < 9:
        return "high"

    return "critical"


def _cvss_base(fact: Fact, prior: list[Fact]) -> tuple[bool, str]:
    if fact.numeric is None:
        return False, "unknown_key"

    numerics = [f.numeric for f in prior if f.numeric is not None]
    if not numerics:
        return True, "first_assertion"

    old = max(numerics)
    new = fact.numeric
    if _band(new) != _band(old):
        return True, "band_crossing"

    if abs(new - old) >= 1.0:
        return True, "magnitude_change"

    return False, "insignificant_change"


def is_novel(fact: Fact, existing: list[Fact]) -> tuple[bool, str]:
    """Report whether the fact adds knowledge, with the reason slug for the verdict."""
    prior = [f for f in existing if f.key == fact.key]

    if fact.key == "exploitation_status":
        return _exploitation_status(fact, prior)

    if fact.key == "patch_status":
        return _patch_status(fact, prior)

    if fact.key == "attribution":
        return _attribution(fact, prior)

    if fact.key in SET_DIFFERENCE_KEYS:
        return _set_difference(fact, prior)

    if fact.key in MAGNITUDE_KEYS:
        return _magnitude(fact, prior)

    if fact.key == "cvss_base":
        return _cvss_base(fact, prior)

    return False, "unknown_key"
