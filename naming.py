"""Pure text normalisation used as deterministic join keys."""

import hashlib
import re
import unicodedata
from urllib.parse import SplitResult, parse_qsl, urlencode, urlsplit, urlunsplit

_LEGAL_SUFFIXES = frozenset(
    {
        "inc",
        "corp",
        "corporation",
        "ltd",
        "limited",
        "llc",
        "plc",
        "gmbh",
        "bv",
        "nv",
        "sa",
        "ag",
        "co",
        "company",
        "oy",
        "ab",
        "as",
    }
)

_STOPWORDS = frozenset(
    (
        "a an and are as at be by for from has in is it its of on or "
        "that the to was were will with"
    ).split()
)

_TRACKING_PARAMS = frozenset({"fbclid", "gclid", "mc_cid", "mc_eid", "ref", "source"})

_DEFAULT_PORTS = {"http": 80, "https": 443}

_DOTTED_ACRONYM = re.compile(r"\b(?:[^\W\d_]\.)+[^\W\d_]?\b")
_NON_ALNUM = re.compile(r"[\W_]+")
_WHITESPACE = re.compile(r"\s+")

_SNIPPET_LIMIT = 400
_FIELD_SEPARATOR = "\x1f"


def _strip_marks(s: str) -> str:
    decomposed = unicodedata.normalize("NFKD", s)

    return "".join(c for c in decomposed if not unicodedata.combining(c))


def _undot_acronyms(s: str) -> str:
    return _DOTTED_ACRONYM.sub(lambda m: m.group().replace(".", ""), s)


def name_norm(s: str) -> str:
    """Return the entity identity key for a company or product name."""
    folded = _strip_marks(s).lower()
    tokens = [t for t in _NON_ALNUM.split(_undot_acronyms(folded)) if t]

    while tokens and tokens[-1] in _LEGAL_SUFFIXES:
        tokens.pop()

    return " ".join(tokens)


def title_norm(s: str) -> str:
    """Return the near-duplicate detection key for an article headline."""
    tokens = {t for t in _NON_ALNUM.split(s.lower()) if t and t not in _STOPWORDS}

    return " ".join(sorted(tokens))


def _is_tracking_param(name: str) -> bool:
    lowered = name.lower()

    return lowered.startswith("utm_") or lowered in _TRACKING_PARAMS


def _canonical_netloc(parts: SplitResult) -> str:
    host = parts.hostname or ""

    if ":" in host:
        host = f"[{host}]"

    if parts.port is not None and parts.port != _DEFAULT_PORTS.get(parts.scheme):
        host = f"{host}:{parts.port}"

    userinfo = parts.netloc.rpartition("@")[0]

    return f"{userinfo}@{host}" if userinfo else host


def _canonical_path(path: str) -> str:
    if len(path) > 1 and path.endswith("/"):
        return path[:-1]

    return path


def _canonical_query(query: str) -> str:
    pairs = [
        (name, value)
        for name, value in parse_qsl(query, keep_blank_values=True)
        if not _is_tracking_param(name)
    ]

    return urlencode(sorted(pairs, key=lambda pair: pair[0]))


def url_norm(u: str) -> str:
    """Return the article identity key for a URL."""
    parts = urlsplit(u)

    return urlunsplit(
        (
            parts.scheme,
            _canonical_netloc(parts),
            _canonical_path(parts.path),
            _canonical_query(parts.query),
            "",
        )
    )


def content_hash(title: str, snippet: str) -> str:
    """Return the sha256 hex digest identifying an article's content."""
    collapsed = _WHITESPACE.sub(" ", snippet).strip()
    payload = f"{title_norm(title)}{_FIELD_SEPARATOR}{collapsed[:_SNIPPET_LIMIT]}"

    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def jaccard(a: str, b: str) -> float:
    """Return the token-set Jaccard similarity of two headlines, 0.0..1.0."""
    tokens_a = set(title_norm(a).split())
    tokens_b = set(title_norm(b).split())
    union = tokens_a | tokens_b

    if not union:
        return 0.0

    return len(tokens_a & tokens_b) / len(union)


def token_subset(a: str, b: str) -> bool:
    """Report whether a's name tokens are a strict, non-empty subset of b's."""
    tokens_a = set(name_norm(a).split())
    tokens_b = set(name_norm(b).split())

    return bool(tokens_a) and tokens_a < tokens_b
