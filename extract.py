"""Parse one article into structured claims, once.

Commitment 1 of the design stance: an article is read by the model exactly once and
turned into entities and facts; every downstream stage reads those, never the prose.
Commitment 5 is enforced here — each claim must quote a verbatim span of the article,
and Python drops any claim whose span does not literally occur in the source. This
module has no database access: it takes an article dict and a client, and returns
verified structure.
"""

import logging
import math
import re
import unicodedata

import anthropic
from pydantic import BaseModel

import llm
import novelty

log = logging.getLogger(__name__)

DEVELOPMENT_TYPES = (
    "initial_report",
    "state_transition",
    "exploitation_status_change",
    "patch_or_mitigation",
    "official_advisory",
    "actor_attribution",
    "new_affected_party",
    "scale_change",
    "regulatory_action",
    "legal_action",
    "official_confirmation",
    "technical_detail",
    "reader_context",
    "analysis",
    "roundup",
    "syndicated_duplicate",
    "minor_update",
    "correction",
)

EVENT_KINDS = (
    "vulnerability",
    "exploitation_campaign",
    "breach",
    "ransomware",
    "outage",
    "regulatory",
    "legal",
    "geopolitical",
    "research",
    "product_release",
    "corporate",
    "other",
)

SEVERITIES = ("unknown", "info", "low", "medium", "high", "critical")

ENTITY_TYPES = ("actor", "vulnerability", "vendor", "product")

ENTITY_ROLES = (
    "subject",
    "affected",
    "attributed_actor",
    "victim",
    "advisory_issuer",
    "researcher",
    "mentioned",
)

# A key novelty.is_novel cannot judge always answers "unknown_key", so a fact carrying
# one could never be new and is worthless in the ledger. The vocabulary is taken from
# novelty rather than retyped, so the two cannot drift apart.
# The vocabulary of vulnerabilities.patch_status in store.py's schema. It is closed for
# the same reason novelty.EXPLOITATION_SCALE is: urgency.derive_urgency compares
# patch_status to "patch_available" exactly, so a free-text "hotfix released" reads as
# "no patch exists" and silently costs the reader an urgency step. Gate 1 also treats any
# change of value as a development, so restatements of one patch would re-report forever.
PATCH_STATUS_SCALE = (
    "unknown",
    "no_patch",
    "workaround_only",
    "patch_available",
    "patch_incomplete",
    "eol",
)

FACT_KEYS = (
    "exploitation_status",
    "patch_status",
    "attribution",
    "cvss_base",
    *novelty.SET_DIFFERENCE_KEYS,
    *novelty.MAGNITUDE_KEYS,
)

# The entity type each entity-valued fact key would resolve as. A vendor and a
# victim organisation are the same shape — a named company — so victim_org resolves
# as a vendor rather than gaining a type of its own; the reader needs "is this the
# company we buy from", and the role that distinguishes victim from supplier is
# already carried by the relationship, not by the entity. advisory_issuer and
# confirmed_by name organisations too (CISA, Fortinet, a national CERT), so they take
# the same type. attribution names a threat actor, and affected_product a product.
_ENTITY_TYPE_BY_FACT_KEY = {
    "affected_vendor": "vendor",
    "affected_product": "product",
    "victim_org": "vendor",
    "advisory_issuer": "vendor",
    "confirmed_by": "vendor",
    "attribution": "actor",
}

ENTITY_VALUED_FACT_KEYS = frozenset(_ENTITY_TYPE_BY_FACT_KEY)


def entity_type_of(fact_key: str) -> str | None:
    """The entity type a fact key's value names, or None when it names no entity.

    Only a key whose value is a name may be linked to the entity graph. A status
    (exploitation_status, patch_status), a score (cvss_base), a count
    (novelty.MAGNITUDE_KEYS) and regulator_action all describe the event rather than
    naming a party to it, so they answer None and are never linked: minting an entity
    from "more than six million customers" would fill the graph with junk that then
    acts as a merge magnet.
    """
    return _ENTITY_TYPE_BY_FACT_KEY.get(fact_key)


ALWAYS_MATERIAL = frozenset(
    {
        "initial_report",
        "state_transition",
        "exploitation_status_change",
        "patch_or_mitigation",
        "regulatory_action",
        "legal_action",
        "correction",
    }
)

CONDITIONAL = frozenset(
    {
        "official_advisory",
        "actor_attribution",
        "new_affected_party",
        "scale_change",
        "official_confirmation",
        "reader_context",
    }
)

GATED = frozenset({"technical_detail"})

NEVER_MATERIAL = frozenset(
    {"analysis", "roundup", "syndicated_duplicate", "minor_update"}
)

DEFAULT_EVENT_KIND = "other"
DEFAULT_SEVERITY = "unknown"
DEFAULT_DEVELOPMENT_TYPE = "minor_update"
DEFAULT_ROLE = "mentioned"

# A key alone is not enough: novelty also answers "unknown_key" to a score or a count
# with no number, and to an exploitation status off its closed scale.
NUMERIC_FACT_KEYS = ("cvss_base", *novelty.MAGNITUDE_KEYS)

_SOURCE_PARTS = ("title", "snippet", "body")
_WHITESPACE = re.compile(r"\s+")

# News copy is typeset and the model retypes it. NFKC settles the compatibility and
# accent forms; the rest are the punctuation NFKC deliberately leaves alone.
_TYPOGRAPHY = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u00ad": "",
    }
)

EXTRACT_SYSTEM = f"""You are a threat-intelligence analyst turning one news article into structured
claims for a knowledge base. Assert only what this article states. Never infer, never
generalise, never carry in knowledge from outside the article.

Every entity and every fact MUST carry an `evidence` field holding the shortest verbatim
substring of the article that supports it. Copy it character for character — do not
paraphrase, do not correct spelling, do not normalise version numbers or dates. A claim
whose evidence span does not literally occur in the article is discarded by the caller,
so an unquotable claim is wasted output. If you cannot quote it, do not assert it.
An entity's `mention_text` must itself appear inside that entity's own `evidence` span:
quote the sentence that names the entity, not some other sentence.

Use these closed vocabularies exactly; a value outside them is discarded or downgraded.

event_kind: {", ".join(EVENT_KINDS)}
severity: {", ".join(SEVERITIES)}
development_type: {", ".join(DEVELOPMENT_TYPES)}
entity_type: {", ".join(ENTITY_TYPES)} (never "event" — the event is the article's subject,
  described by event_title, not listed as an entity)
role: {", ".join(ENTITY_ROLES)}
fact key: {", ".join(FACT_KEYS)}

Facts: `value` is a short canonical string. exploitation_status is one of
{", ".join(novelty.EXPLOITATION_SCALE)}; patch_status is one of
{", ".join(PATCH_STATUS_SCALE)}. Use those words, not the article's — a hotfix, a patch and a
fixed build are all patch_available. Set `numeric` for cvss_base and for the count keys
({", ".join(novelty.MAGNITUDE_KEYS)}); leave it null otherwise.

development_type is how this article moves the story on, not how interesting it is. An
article that repeats an ongoing story without adding anything must say so — use analysis,
roundup, syndicated_duplicate or minor_update and return an empty facts list. Do not invent
facts to fill the list.

event_title and delta_summary are your own prose: event_title names the underlying event as
it would be titled across every outlet covering it; delta_summary is one sentence on what
this article adds."""


class ExtractedEntity(BaseModel):
    """One entity the article mentions, with the span that supports it."""

    name: str
    entity_type: str
    role: str
    mention_text: str
    evidence: str


class ExtractedFact(BaseModel):
    """One asserted fact against the closed vocabulary, with the span that supports it."""

    key: str
    value: str
    numeric: float | None
    evidence: str


class Extraction(BaseModel):
    """Everything one article asserts about one event."""

    event_title: str
    event_kind: str
    severity: str
    development_type: str
    delta_summary: str
    entities: list[ExtractedEntity]
    facts: list[ExtractedFact]


def materiality_of(development_type: str, any_fact_novel: bool) -> str:
    """Classify a development as "material" or "absorbed" for the timeline.

    An unrecognised development type is absorbed: an unparseable development must not
    be able to reach the reader.
    """
    if development_type in ALWAYS_MATERIAL:
        return "material"

    if development_type in CONDITIONAL or development_type in GATED:
        return "material" if any_fact_novel else "absorbed"

    return "absorbed"


def source_text(article: dict) -> str:
    """Return the article's title, snippet and body joined, for span checking."""
    parts = [article.get(name) or "" for name in _SOURCE_PARTS]

    return "\n\n".join(part for part in parts if part)


def verify(extraction: Extraction, source: str) -> Extraction:
    """Return a copy carrying only the claims whose evidence span occurs in the source.

    A claim that fails is dropped outright, never repaired or kept with a flag.
    `event_title` and `delta_summary` are model-authored prose rather than quotations,
    so they carry no span and are passed through unverified.
    """
    haystack = _collapse(source)

    return Extraction(
        event_title=extraction.event_title,
        event_kind=_in_vocabulary(
            extraction.event_kind, EVENT_KINDS, DEFAULT_EVENT_KIND
        ),
        severity=_in_vocabulary(extraction.severity, SEVERITIES, DEFAULT_SEVERITY),
        development_type=_in_vocabulary(
            extraction.development_type, DEVELOPMENT_TYPES, DEFAULT_DEVELOPMENT_TYPE
        ),
        delta_summary=extraction.delta_summary,
        entities=[
            _with_known_role(entity)
            for entity in extraction.entities
            if _keep_entity(entity, haystack)
        ],
        facts=[fact for fact in extraction.facts if _keep_fact(fact, haystack)],
    )


def extract(
    client: anthropic.Anthropic,
    article: dict,
    *,
    model: str = llm.SONNET,
    usage: llm.UsageTracker | None = None,
) -> Extraction | None:
    """Extract one article's verified claims, or None if the call gave nothing usable."""
    source = source_text(article)
    parsed = llm.ask(
        client,
        system=EXTRACT_SYSTEM,
        prompt=_prompt(article, source),
        schema=Extraction,
        model=model,
        usage=usage,
    )
    if parsed is None:
        return None

    return verify(parsed, source)


def _prompt(article: dict, source: str) -> str:
    return "\n".join(
        [
            f"Title: {article.get('title') or ''}",
            f"Source: {article.get('source') or ''}",
            f"Published: {article.get('published_at') or 'unknown'}",
            "",
            "Article text:",
            source,
        ]
    )


def _collapse(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY)

    return _WHITESPACE.sub(" ", folded).strip().casefold()


def _verbatim(evidence: str, haystack: str) -> bool:
    needle = _collapse(evidence)
    # "" in haystack is True, which would wave every unevidenced claim through.
    if not needle:
        return False

    return needle in haystack


def _keep_entity(entity: ExtractedEntity, haystack: str) -> bool:
    if entity.entity_type not in ENTITY_TYPES:
        log.warning(
            "Dropping entity %r: entity_type %r is outside the vocabulary",
            entity.name,
            entity.entity_type,
        )

        return False

    if not _verbatim(entity.evidence, haystack):
        log.warning(
            "Dropping entity %r: evidence span not found in source: %r",
            entity.name,
            entity.evidence,
        )

        return False

    mention = _collapse(entity.mention_text)

    # The span proves the sentence was written; only this proves it was written about
    # this entity. `name` stays free so "Fortinet, Inc." may canonicalise "Fortinet".
    if not mention or mention not in _collapse(entity.evidence):
        log.warning(
            "Dropping entity %r: mention %r does not occur in its own span %r",
            entity.name,
            entity.mention_text,
            entity.evidence,
        )

        return False

    return True


def _judgeable(fact: ExtractedFact) -> bool:
    if fact.key in NUMERIC_FACT_KEYS and not _finite(fact.numeric):
        log.warning(
            "Dropping fact %s=%r: %s needs a finite number, got %r",
            fact.key,
            fact.value,
            fact.key,
            fact.numeric,
        )

        return False

    scale = _SCALED_FACT_KEYS.get(fact.key)

    if scale is not None and fact.value not in scale:
        log.warning(
            "Dropping fact %s=%r: value is off the closed scale",
            fact.key,
            fact.value,
        )

        return False

    return True


_SCALED_FACT_KEYS = {
    "exploitation_status": novelty.EXPLOITATION_SCALE,
    "patch_status": PATCH_STATUS_SCALE,
}


def _finite(numeric: float | None) -> bool:
    return numeric is not None and math.isfinite(numeric)


def _keep_fact(fact: ExtractedFact, haystack: str) -> bool:
    if fact.key not in FACT_KEYS:
        log.warning("Dropping fact %r: key is outside the vocabulary", fact.key)

        return False

    if not _judgeable(fact):
        return False

    if not _verbatim(fact.evidence, haystack):
        log.warning(
            "Dropping fact %s=%r: evidence span not found in source: %r",
            fact.key,
            fact.value,
            fact.evidence,
        )

        return False

    return True


def _with_known_role(entity: ExtractedEntity) -> ExtractedEntity:
    if entity.role in ENTITY_ROLES:
        return entity

    # The role is a label, not a claim: a verified entity is not thrown away over it.
    log.warning(
        "Entity %r has unknown role %r, recording as %s",
        entity.name,
        entity.role,
        DEFAULT_ROLE,
    )

    return entity.model_copy(update={"role": DEFAULT_ROLE})


def _in_vocabulary(value: str, vocabulary: tuple[str, ...], fallback: str) -> str:
    if value in vocabulary:
        return value

    log.warning("Value %r is outside its vocabulary, using %r", value, fallback)

    return fallback
