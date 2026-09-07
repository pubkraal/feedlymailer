"""Deterministic entity resolution: mentions to entity ids, with no LLM in the loop.

Every write to `entities`, `entity_aliases`, the four subtype tables,
`article_entities` and `relationships` goes through this module, so the resolution
ladder and the decision log can never be bypassed.
"""

import logging as logging_module
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta

import naming
import store

log = logging_module.getLogger(__name__)

PROMOTION_SOURCE_COUNT = 2
GENERIC_SHARE = 0.15
GENERIC_WINDOW_DAYS = 90

CVE_PATTERN = re.compile(r"CVE-\d{4}-\d{4,7}", re.IGNORECASE)

RESOLVABLE_TYPES = ("actor", "vulnerability", "vendor", "product")
ENTITY_TYPES = ("event", *RESOLVABLE_TYPES)

# Log4Shell, ProxyShell, CitrixBleed: a named flaw is the commonest alias in this
# domain. The CVE arm of the ladder returns before the alias lookup, so a mention
# that carries its own CVE is unaffected.
_ALIASED_TYPES = frozenset({"actor", "vulnerability", "vendor", "product"})

_SUBTYPE_INSERT = {
    "actor": "INSERT INTO actors (entity_id) VALUES (?)",
    "vendor": "INSERT INTO vendors (entity_id) VALUES (?)",
}

_SUBTYPE_SELECT = {
    "actor": "SELECT * FROM actors WHERE entity_id = ?",
    "vulnerability": "SELECT * FROM vulnerabilities WHERE entity_id = ?",
    "vendor": "SELECT * FROM vendors WHERE entity_id = ?",
    "product": "SELECT * FROM products WHERE entity_id = ?",
}


class EntityError(ValueError):
    """Raised when a mention cannot be turned into an entity of the asked-for kind."""


class EmptyNameError(EntityError):
    """Raised when a name normalises to nothing and so carries no identity."""


class SelfRelationshipError(EntityError):
    """Raised when both ends of a relationship are the same entity."""


class AmbiguousAliasError(EntityError):
    """Raised when an alias would name a second entity of the same kind."""


@dataclass(frozen=True)
class Resolution:
    """One mention placed on an entity, and how it got there."""

    entity_id: int
    method: str
    created: bool


def _stamp(now: datetime) -> str:
    return now.isoformat()


def _cve_id(name: str) -> str | None:
    found = CVE_PATTERN.search(name)

    return found.group().upper() if found else None


def _qualified(name_key: str, vendor_key: str) -> str:
    if name_key == vendor_key or name_key.startswith(f"{vendor_key} "):
        return name_key

    return f"{vendor_key} {name_key}"


def _normalised(names) -> frozenset[str]:
    return frozenset(key for key in (naming.name_norm(n) for n in names) if key)


def _log(con: sqlite3.Connection, *, run_id, now, decision, method, **fields) -> None:
    store.log_decision(
        con,
        run_id=run_id,
        now=now,
        scope="entity",
        decision=decision,
        method=method,
        **fields,
    )


def _lookup_cve(con: sqlite3.Connection, cve_id: str) -> int | None:
    row = con.execute(
        "SELECT entity_id FROM vulnerabilities WHERE cve_id = ?", (cve_id,)
    ).fetchone()

    if row is None:
        return None

    return store.canonical_entity_id(con, row[0])


def _alias_claimants(con: sqlite3.Connection, entity_type: str, key: str) -> list[int]:
    rows = con.execute(
        "SELECT a.entity_id FROM entity_aliases a"
        " JOIN entities e ON e.entity_id = a.entity_id"
        " WHERE a.alias_norm = ? AND a.status = 'confirmed' AND e.entity_type = ?"
        " ORDER BY a.entity_id",
        (key, entity_type),
    ).fetchall()
    found = []

    for row in rows:
        canonical = store.canonical_entity_id(con, row[0])

        if canonical not in found:
            found.append(canonical)

    return found


def _lookup_alias(con: sqlite3.Connection, entity_type: str, key: str) -> int | None:
    """The one entity this confirmed alias names, or None when more than one claims it.

    Picking the lowest id would be a coin-flip merge of two entities. A tie splits.
    """
    found = _alias_claimants(con, entity_type, key)

    if not found:
        return None

    if len(found) > 1:
        log.warning(
            "Alias %r is claimed by %s %ss (%s); resolving it to none of them",
            key,
            len(found),
            entity_type,
            ", ".join(str(entity_id) for entity_id in found),
        )

        return None

    return found[0]


def _lookup_name(con: sqlite3.Connection, entity_type: str, key: str) -> int | None:
    row = con.execute(
        "SELECT entity_id FROM entities WHERE entity_type = ? AND name_norm = ?",
        (entity_type, key),
    ).fetchone()

    if row is None:
        return None

    return store.canonical_entity_id(con, row[0])


def _stored_key(con: sqlite3.Connection, entity_id: int) -> str:
    return con.execute(
        "SELECT name_norm FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()[0]


def _unqualified(name_key: str, vendor_key: str | None) -> str:
    """The product key with the prefix its vendor contributed taken back off."""
    prefix = f"{vendor_key} "

    if vendor_key and name_key.startswith(prefix):
        return name_key[len(prefix) :]

    return name_key


def _owner_key(con: sqlite3.Connection, vendor_id: int | None) -> str | None:
    return None if vendor_id is None else _stored_key(con, vendor_id)


def _other_vendors(
    con: sqlite3.Connection, owner_id: int | None, vendor_id: int | None
) -> bool:
    """Whether a candidate's vendor and the mention's are both known and different."""
    if owner_id is None or vendor_id is None:
        return False

    return store.canonical_entity_id(con, owner_id) != vendor_id


def _already_ambiguous(con: sqlite3.Connection, entity_id: int) -> bool:
    """Whether this product is one the ladder has already declared it cannot place."""
    row = con.execute(
        "SELECT 1 FROM relationships WHERE src_id = ?"
        " AND rel_type = 'possible_alias_of' AND retracted_at IS NULL",
        (entity_id,),
    ).fetchone()

    return row is not None


def _products_named(
    con: sqlite3.Connection, key: str, vendor_id: int | None
) -> list[int]:
    """Canonical products whose own name, with their vendor's taken off, is `key`.

    A product already bound to a *different* vendor is not a candidate: two vendors
    both ship an "Access", and a mention that named one of them said which. Vendors
    are compared as canonical ids, but the prefix is stripped with the name the
    qualifying row actually carried — a vendor merged since then renamed nothing.

    Neither is a product the ladder already split off as ambiguous. It stands for
    "somebody's Access, and we could not say whose", so adopting it onto the next
    vendor to name that word would silently attribute every mention filed against
    it — the wrong merge commitment 3 exists to refuse, logged at confidence 1.0
    where no audit would show it. Retracting the edge makes it a candidate again.
    """
    rows = con.execute(
        "SELECT p.entity_id AS entity_id, p.vendor_id AS vendor_id,"
        " e.name_norm AS name_norm FROM products p"
        " JOIN entities e ON e.entity_id = p.entity_id"
        " WHERE e.name_norm = ? OR e.name_norm LIKE ?"
        " ORDER BY p.entity_id",
        (key, f"% {key}"),
    ).fetchall()
    found: list[int] = []

    for row in rows:
        owner = row["vendor_id"]

        if _unqualified(row["name_norm"], _owner_key(con, owner)) != key:
            continue

        if _other_vendors(con, owner, vendor_id):
            continue

        canonical = store.canonical_entity_id(con, row["entity_id"])

        if _already_ambiguous(con, canonical):
            continue

        if canonical not in found:
            found.append(canonical)

    return found


def _vendor_context(con: sqlite3.Connection, vendor_id: int) -> tuple[int, str]:
    canonical = store.canonical_entity_id(con, vendor_id)
    row = con.execute(
        "SELECT entity_type, name_norm FROM entities WHERE entity_id = ?", (canonical,)
    ).fetchone()

    if row["entity_type"] != "vendor":
        raise EntityError(f"entity {canonical} is a {row['entity_type']}, not a vendor")

    return canonical, row["name_norm"]


def _create(
    con: sqlite3.Connection,
    *,
    entity_type: str,
    canonical_name: str,
    key: str,
    now: datetime,
    is_generic: bool,
    cve_id: str | None,
    vendor_id: int | None,
) -> int:
    stamp = _stamp(now)
    cur = con.execute(
        "INSERT INTO entities (entity_type, canonical_name, name_norm, is_generic,"
        " first_seen_at, last_seen_at) VALUES (?, ?, ?, ?, ?, ?)",
        (entity_type, canonical_name, key, int(is_generic), stamp, stamp),
    )
    entity_id = cur.lastrowid

    if entity_type == "vulnerability":
        con.execute(
            "INSERT INTO vulnerabilities (entity_id, cve_id) VALUES (?, ?)",
            (entity_id, cve_id),
        )
    elif entity_type == "product":
        con.execute(
            "INSERT INTO products (entity_id, vendor_id) VALUES (?, ?)",
            (entity_id, vendor_id),
        )
    else:
        con.execute(_SUBTYPE_INSERT[entity_type], (entity_id,))

    return entity_id


def _reject(con, *, name, entity_type, article_id, run_id, now) -> None:
    _log(
        con,
        run_id=run_id,
        now=now,
        decision="reject",
        method="empty_norm",
        article_id=article_id,
        mention_text=name,
        entity_type=entity_type,
        reasoning="name normalises to an empty identity key",
    )
    con.commit()

    raise EmptyNameError(f"{name!r} normalises to an empty {entity_type} key")


def _matched(con, entity_id, method, *, name, entity_type, article_id, run_id, now):
    _log(
        con,
        run_id=run_id,
        now=now,
        decision="match",
        method=method,
        article_id=article_id,
        mention_text=name,
        entity_type=entity_type,
        candidates=[{"entity_id": entity_id, "method": method}],
        chosen_id=entity_id,
        confidence=1.0,
    )
    con.commit()

    return Resolution(entity_id=entity_id, method=method, created=False)


def _adopt_vendor(
    con: sqlite3.Connection, entity_id: int, vendor_id: int | None
) -> None:
    """Give a bare product the vendor a later article named, never overwriting one."""
    con.execute(
        "UPDATE products SET vendor_id = ? WHERE entity_id = ? AND vendor_id IS NULL",
        (vendor_id, entity_id),
    )


def _split_reason(kin: list[int]) -> str | None:
    if not kin:
        return None

    return (
        f"{len(kin)} products answer to this name;"
        " splitting and filing possible_alias_of to each"
    )


def _flag_possible_aliases(
    con: sqlite3.Connection, entity_id: int, kin: list[int], now: datetime
) -> None:
    for candidate in kin:
        upsert_relationship(
            con,
            src_id=entity_id,
            dst_id=candidate,
            rel_type="possible_alias_of",
            now=now,
            provenance="derived",
        )


def resolve(
    con: sqlite3.Connection,
    *,
    name: str,
    entity_type: str,
    article_id: str,
    run_id: int | None,
    now: datetime,
    vendor_id: int | None = None,
    generic_names: frozenset[str] = frozenset(),
) -> Resolution:
    """Place a mention on an entity, creating a provisional one when nothing matches.

    The ladder is CVE id, then confirmed alias, then the normalised name — vendor
    qualified for a product whose vendor is known — then, for a product only, the
    unqualified name, and finally creation. Exactly one `decision_log` row is written
    per call.

    The unqualified rung exists because a vendor named in the same article is context,
    not identity: "FortiOS" and Fortinet's "FortiOS" are one product, and splitting
    them costs `scoring.shared_product` its strongest non-CVE signal. It works in both
    directions, so the knowledge base does not depend on which article arrived first —
    a bare mention joins the sole vendor-qualified product of that name, and a
    vendor-qualified mention joins the sole bare product of that name, keeping the
    identity key the first arrival set and filling in the vendor it lacked. A product
    already bound to another vendor is never joined.

    Two or more products answering to the name is the case commitment 3 is about: the
    mention gets its own entity and a `possible_alias_of` edge to each candidate, so
    reconciliation has a worklist instead of a coin-flip merge. A product split off
    that way is never adopted afterwards either, or the next vendor to use the word
    would quietly inherit every mention filed against "we could not say whose".
    """
    if entity_type not in RESOLVABLE_TYPES:
        raise EntityError(f"cannot resolve entity type {entity_type!r}")

    logging = {
        "name": name,
        "entity_type": entity_type,
        "article_id": article_id,
        "run_id": run_id,
        "now": now,
    }
    cve_id = _cve_id(name) if entity_type == "vulnerability" else None

    if cve_id is not None:
        found = _lookup_cve(con, cve_id)
        if found is not None:
            return _matched(con, found, "regex_cve", **logging)

        canonical_name, key = cve_id, naming.name_norm(cve_id)
    else:
        canonical_name, key = name.strip(), naming.name_norm(name)

        if not key:
            _reject(con, **logging)

        if entity_type in _ALIASED_TYPES:
            found = _lookup_alias(con, entity_type, key)
            if found is not None:
                return _matched(con, found, "alias_exact", **logging)

    method = "name_exact"
    bare_key = key
    vendor_canonical = None

    if entity_type == "product" and vendor_id is not None:
        vendor_canonical, vendor_key = _vendor_context(con, vendor_id)
        key = _qualified(key, vendor_key)
        method = "product_by_vendor"

    found = _lookup_name(con, entity_type, key)
    if found is not None:
        # The article that named the vendor is the one that can teach it: without
        # this a product first stored under its full "Fortinet FortiOS" name keeps
        # a null vendor, and the prefix a later bare "FortiOS" needs stripped stays
        # part of its identity key, splitting one product into two.
        _adopt_vendor(con, found, vendor_canonical)

        return _matched(con, found, method, **logging)

    kin = (
        _products_named(con, bare_key, vendor_canonical)
        if entity_type == "product"
        else []
    )

    if len(kin) == 1:
        _adopt_vendor(con, kin[0], vendor_canonical)

        return _matched(con, kin[0], "product_by_name", **logging)

    entity_id = _create(
        con,
        entity_type=entity_type,
        canonical_name=canonical_name,
        key=key,
        now=now,
        is_generic=entity_type == "vendor" and key in _normalised(generic_names),
        cve_id=cve_id,
        vendor_id=vendor_canonical,
    )
    _log(
        con,
        run_id=run_id,
        now=now,
        decision="new",
        method="created",
        article_id=article_id,
        mention_text=name,
        entity_type=entity_type,
        created_id=entity_id,
        confidence=1.0,
        candidates=[{"entity_id": found, "method": "product_by_name"} for found in kin],
        reasoning=_split_reason(kin),
    )
    _flag_possible_aliases(con, entity_id, kin, now)
    con.commit()

    return Resolution(entity_id=entity_id, method="created", created=True)


def promote(con: sqlite3.Connection, entity_id: int, now: datetime) -> bool:
    """Confirm a provisional entity once two distinct sources back it, reporting the change.

    A config-seeded alias promotes on sight: the name came from a human, so it needs
    no corroboration. Anything else stays provisional, and a provisional entity must
    not take part in event candidate generation — a misread name that reaches the
    candidate pool welds unrelated stories into one event.
    """
    entity_id = store.canonical_entity_id(con, entity_id)
    cur = con.execute(
        "UPDATE entities SET status = 'confirmed',"
        " notes = TRIM(COALESCE(notes || char(10), '') || 'confirmed ' || ?)"
        " WHERE entity_id = ? AND status = 'provisional'"
        " AND (source_count >= ? OR EXISTS (SELECT 1 FROM entity_aliases"
        "     WHERE entity_id = entities.entity_id AND provenance = 'config'))",
        (_stamp(now), entity_id, PROMOTION_SOURCE_COUNT),
    )
    con.commit()

    return cur.rowcount == 1


def _generic_counts(con: sqlite3.Connection, cutoff: str) -> tuple[int, dict[int, int]]:
    """The window's article count, and how many of them named each surviving entity.

    Mentions are counted against the survivor of any merge: a share left behind on a
    dead row is a share nothing reads, and the survivor inherits the mentions.
    """
    total = con.execute(
        "SELECT COUNT(*) FROM articles WHERE first_seen_at >= ?", (cutoff,)
    ).fetchone()[0]
    rows = con.execute(
        "SELECT ae.entity_id AS entity_id, ae.article_id AS article_id"
        " FROM article_entities ae JOIN articles a ON a.article_id = ae.article_id"
        " WHERE a.first_seen_at >= ?",
        (cutoff,),
    ).fetchall()
    seen: dict[int, set[str]] = {}

    for row in rows:
        canonical = store.canonical_entity_id(con, row["entity_id"])
        seen.setdefault(canonical, set()).add(row["article_id"])

    return total, {entity_id: len(articles) for entity_id, articles in seen.items()}


def refresh_generic(
    con: sqlite3.Connection, now: datetime, configured: frozenset[str]
) -> int:
    """Flag the vendors that carry no discriminating power, returning how many changed.

    A vendor named in more than `GENERIC_SHARE` of the trailing window's articles
    matches almost any story, so scoring must not treat it as evidence. The flag
    clears again when a busy quarter passes out of the window.
    """
    cutoff = _stamp(now - timedelta(days=GENERIC_WINDOW_DAYS))
    total, counts = _generic_counts(con, cutoff)
    always = _normalised(configured)
    changed = 0

    for row in con.execute(
        "SELECT entity_id, name_norm, is_generic FROM entities"
        " WHERE entity_type = 'vendor' AND merged_into IS NULL"
    ).fetchall():
        share = counts.get(row["entity_id"], 0) / total if total else 0.0
        generic = int(row["name_norm"] in always or share > GENERIC_SHARE)

        if generic != row["is_generic"]:
            con.execute(
                "UPDATE entities SET is_generic = ? WHERE entity_id = ?",
                (generic, row["entity_id"]),
            )
            changed += 1

    con.commit()

    return changed


def record_mention(
    con: sqlite3.Connection,
    *,
    article_id: str,
    entity_id: int,
    role: str,
    mention_text: str,
    evidence: str | None,
    confidence: float | None,
    method: str,
    run_id: int | None,
    now: datetime,
) -> None:
    """Record that an article named an entity in a role, refreshing the entity's counters.

    `source_count` is recomputed from the articles behind the mentions rather than
    incremented per mention, because promotion turns on distinct feeds agreeing. An
    article whose feed named no source counts as no source rather than as one more:
    corroboration nobody can attribute is not corroboration.
    """
    entity_id = store.canonical_entity_id(con, entity_id)
    con.execute(
        "INSERT INTO article_entities (article_id, entity_id, role, mention_text,"
        " evidence, confidence, method, run_id, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (article_id, entity_id, role) DO UPDATE SET"
        " mention_text = excluded.mention_text, evidence = excluded.evidence,"
        " confidence = excluded.confidence, method = excluded.method,"
        " run_id = excluded.run_id",
        (
            article_id,
            entity_id,
            role,
            mention_text,
            evidence,
            confidence,
            method,
            run_id,
            _stamp(now),
        ),
    )
    con.execute(
        "UPDATE entities SET"
        " mention_count = (SELECT COUNT(*) FROM article_entities"
        "     WHERE entity_id = ?),"
        " source_count = (SELECT COUNT(DISTINCT a.source)"
        "     FROM article_entities ae JOIN articles a"
        "     ON a.article_id = ae.article_id"
        "     WHERE ae.entity_id = ? AND a.source <> ''),"
        " last_seen_at = ? WHERE entity_id = ?",
        (entity_id, entity_id, _stamp(now), entity_id),
    )
    con.commit()


def add_alias(
    con: sqlite3.Connection,
    *,
    entity_id: int,
    alias: str,
    provenance: str,
    now: datetime,
    status: str = "provisional",
    confidence: float | None = None,
    evidence: str | None = None,
) -> int:
    """Attach an alias to an entity, returning its id. Re-adding never weakens it.

    A *confirmed* alias another entity of the same kind already answers to — by its
    own name or by a confirmed alias of its own — is refused rather than stored.
    Storing it would either shadow the schema's exact-match resolver or leave the
    ladder picking one of two entities by row id, and both are silent merges. A
    provisional alias asserts nothing the ladder reads, so it is allowed to collide;
    `confirm_alias` is where it must earn its uniqueness.
    """
    entity_id = store.canonical_entity_id(con, entity_id)
    key = naming.name_norm(alias)

    if not key:
        raise EmptyNameError(f"alias {alias!r} normalises to an empty key")

    if status == "confirmed":
        _refuse_if_claimed(con, entity_id, key)

    stamp = _stamp(now)
    row = con.execute(
        "INSERT INTO entity_aliases (entity_id, alias, alias_norm, provenance, status,"
        " confidence, evidence, created_at, confirmed_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (alias_norm, entity_id) DO UPDATE SET"
        " alias = excluded.alias, evidence = COALESCE(excluded.evidence, evidence),"
        " confidence = NULLIF(MAX(COALESCE(excluded.confidence, -1.0),"
        "     COALESCE(confidence, -1.0)), -1.0),"
        " status = CASE WHEN status = 'confirmed' THEN status ELSE excluded.status END,"
        " confirmed_at = COALESCE(confirmed_at, excluded.confirmed_at)"
        " RETURNING alias_id",
        (
            entity_id,
            alias,
            key,
            provenance,
            status,
            confidence,
            evidence,
            stamp,
            stamp if status == "confirmed" else None,
        ),
    ).fetchone()
    con.commit()

    return row[0]


def _refuse_if_claimed(con: sqlite3.Connection, entity_id: int, key: str) -> None:
    entity_type = con.execute(
        "SELECT entity_type FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()[0]
    claimants = set(_alias_claimants(con, entity_type, key))
    by_name = _lookup_name(con, entity_type, key)

    if by_name is not None:
        claimants.add(by_name)

    other = claimants - {entity_id}

    if other:
        raise AmbiguousAliasError(
            f"alias {key!r} already names {entity_type}"
            f" {', '.join(str(found) for found in sorted(other))}"
        )


def confirm_alias(con: sqlite3.Connection, alias_id: int, now: datetime) -> None:
    """Promote a stored alias to confirmed so the resolution ladder will honour it.

    Refused when another entity of the same kind already answers to the name: this
    is the moment a harmless proposal would start shadowing a real identity.
    """
    row = con.execute(
        "SELECT entity_id, alias_norm FROM entity_aliases WHERE alias_id = ?",
        (alias_id,),
    ).fetchone()

    if row is None:
        raise LookupError(f"unknown alias {alias_id}")

    _refuse_if_claimed(con, row["entity_id"], row["alias_norm"])
    con.execute(
        "UPDATE entity_aliases SET status = 'confirmed', confirmed_at = ?"
        " WHERE alias_id = ?",
        (_stamp(now), alias_id),
    )
    con.commit()


def upsert_relationship(
    con: sqlite3.Connection,
    *,
    src_id: int,
    dst_id: int,
    rel_type: str,
    now: datetime,
    confidence: float = 1.0,
    provenance: str = "llm",
    evidence: str | None = None,
) -> int:
    """Assert an edge between two entities, returning its id.

    Both ends are canonicalised first, so an edge asserted against a merged entity
    lands on the survivor — and an edge that collapses onto one entity is refused
    here rather than surfacing as an integrity error deep in a caller's loop.
    """
    src_id = store.canonical_entity_id(con, src_id)
    dst_id = store.canonical_entity_id(con, dst_id)

    if src_id == dst_id:
        raise SelfRelationshipError(f"entity {src_id} cannot {rel_type} itself")

    stamp = _stamp(now)
    row = con.execute(
        "INSERT INTO relationships (src_id, dst_id, rel_type, confidence, provenance,"
        " first_seen_at, last_seen_at, evidence) VALUES (?, ?, ?, ?, ?, ?, ?, ?)"
        " ON CONFLICT (src_id, dst_id, rel_type) DO UPDATE SET"
        " mention_count = mention_count + 1, last_seen_at = excluded.last_seen_at,"
        " confidence = MAX(confidence, excluded.confidence),"
        " evidence = COALESCE(excluded.evidence, evidence)"
        " RETURNING rel_id",
        (src_id, dst_id, rel_type, confidence, provenance, stamp, stamp, evidence),
    ).fetchone()
    con.commit()

    return row[0]


def entity_row(con: sqlite3.Connection, entity_id: int) -> dict | None:
    """Return the surviving entity's columns merged with its subtype's, or None."""
    known = con.execute(
        "SELECT 1 FROM entities WHERE entity_id = ?", (entity_id,)
    ).fetchone()

    if known is None:
        return None

    row = con.execute(
        "SELECT * FROM entities WHERE entity_id = ?",
        (store.canonical_entity_id(con, entity_id),),
    ).fetchone()
    merged = dict(row)
    statement = _SUBTYPE_SELECT.get(row["entity_type"])

    if statement is None:
        return merged

    subtype = con.execute(statement, (row["entity_id"],)).fetchone()
    merged.update(
        {name: value for name, value in dict(subtype).items() if name != "entity_id"}
    )

    return merged


def entities_of_type(
    con: sqlite3.Connection,
    entity_type: str,
    *,
    status: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Return entities of one type, most mentioned first."""
    if entity_type not in ENTITY_TYPES:
        raise EntityError(f"unknown entity type {entity_type!r}")

    rows = con.execute(
        "SELECT * FROM entities WHERE entity_type = ?"
        " AND (? IS NULL OR status = ?)"
        " ORDER BY mention_count DESC, entity_id"
        " LIMIT ?",
        (entity_type, status, status, -1 if limit is None else limit),
    ).fetchall()

    return [dict(row) for row in rows]


def entity_ids_for_article(
    con: sqlite3.Connection, article_id: str
) -> dict[str, list[int]]:
    """Return the article's canonical entity ids grouped by entity type."""
    grouped: dict[str, set[int]] = {}

    for row in con.execute(
        "SELECT DISTINCT e.entity_id AS entity_id, e.entity_type AS entity_type"
        " FROM article_entities ae JOIN entities e ON e.entity_id = ae.entity_id"
        " WHERE ae.article_id = ?",
        (article_id,),
    ).fetchall():
        canonical = store.canonical_entity_id(con, row["entity_id"])
        kind = con.execute(
            "SELECT entity_type FROM entities WHERE entity_id = ?", (canonical,)
        ).fetchone()[0]
        grouped.setdefault(kind, set()).add(canonical)

    return {kind: sorted(ids) for kind, ids in sorted(grouped.items())}
