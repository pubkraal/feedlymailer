"""Deterministic candidate scoring for entity resolution, ahead of any LLM adjudication.

The bias is asymmetric on purpose: a wrong merge hides news from the reader, a wrong
split only reproduces today's behaviour. When in doubt, do not merge.
"""

import math
from dataclasses import dataclass, replace

WEIGHTS = {
    "shared_cve": 1.00,
    "shared_product": 0.45,
    "shared_actor": 0.40,
    "shared_vendor": 0.30,
    "generic_vendor": 0.05,
    "fts_score": 0.35,
    "title_duplicate": 0.50,
}

RECENCY_DECAY_DAYS = 14.0
SHORTLIST_FLOOR = 0.30
SHORTLIST_SIZE = 5
TITLE_DUP_THRESHOLD = 0.80


@dataclass(frozen=True)
class Signals:
    """Evidence linking an incoming article to one existing event."""

    shared_cve: bool = False
    shared_product: bool = False
    shared_actor: bool = False
    shared_vendor: bool = False
    vendor_is_generic: bool = False
    fts_score: float = 0.0
    title_similarity: float = 0.0
    days_since_activity: float = 0.0
    same_kind: bool = True
    conflicting_vendor: bool = False


@dataclass(frozen=True)
class Candidate:
    """One existing event an article could plausibly belong to."""

    event_id: int
    signals: Signals
    score: float = 0.0


def _vendor_weight(signals: Signals) -> float:
    if not signals.shared_vendor:
        return 0.0

    if signals.vendor_is_generic:
        return WEIGHTS["generic_vendor"]

    return WEIGHTS["shared_vendor"]


def _perishable_subtotal(signals: Signals) -> float:
    subtotal = _vendor_weight(signals)

    if signals.shared_product:
        subtotal += WEIGHTS["shared_product"]

    if signals.shared_actor:
        subtotal += WEIGHTS["shared_actor"]

    subtotal += signals.fts_score * WEIGHTS["fts_score"]

    if signals.title_similarity >= TITLE_DUP_THRESHOLD:
        subtotal += WEIGHTS["title_duplicate"]

    return subtotal


def score(signals: Signals) -> float:
    """Return the 0..1 confidence that an article belongs to this candidate's event."""
    decay = math.exp(-signals.days_since_activity / RECENCY_DECAY_DAYS)
    total = _perishable_subtotal(signals) * decay

    if signals.shared_cve:
        total += WEIGHTS["shared_cve"]

    return min(1.0, max(0.0, total))


def shortlist(candidates: list[Candidate]) -> list[Candidate]:
    """Return the plausible candidates, best first, rescored from their signals."""
    scored = [replace(c, score=score(c.signals)) for c in candidates]
    qualifying = [c for c in scored if c.score >= SHORTLIST_FLOOR]
    qualifying.sort(key=lambda c: (-c.score, c.event_id))

    return qualifying[:SHORTLIST_SIZE]


def _is_certain_match(candidates: list[Candidate]) -> bool:
    if len(candidates) != 1:
        return False

    signals = candidates[0].signals

    return signals.shared_cve and signals.same_kind and not signals.conflicting_vendor


def classify(candidates: list[Candidate]) -> tuple[str, Candidate | None]:
    """Decide how an article relates to its candidate events without consulting an LLM."""
    ranked = shortlist(candidates)
    if not ranked:
        return "auto_new", None

    if _is_certain_match(ranked):
        return "auto_match", ranked[0]

    top = ranked[0]
    if top.signals.title_similarity >= TITLE_DUP_THRESHOLD:
        return "auto_duplicate", top

    return "adjudicate", top
