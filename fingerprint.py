"""
fingerprint.py — Stable deduplication keys for remediation actions.
"""

import hashlib

_VERB_GROUPS = {
    "apply": (
        "apply applies applied deploy deploys deployed "
        "install installs installed patch patches patched"
    ),
    "verify": (
        "check checks checked verify verifies verified "
        "confirm confirms confirmed validate validates"
    ),
    "monitor": "monitor monitors monitored watch watches watched",
    "assess": "review reviews reviewed assess assesses assessed audit audits audited",
    "disable": "disable disables disabled block blocks blocked restrict restricts restricted",
    "rotate": "rotate rotates rotated reset resets",
}

_CANONICAL = {
    variant: canonical
    for canonical, variants in _VERB_GROUPS.items()
    for variant in variants.split()
}

_STOPWORDS = frozenset(
    "a an and any are as at be by for from if immediately in is it its now "
    "of on or please should that the their to you your with".split()
)


def _is_version_dot(text: str, index: int) -> bool:
    if index == 0 or index + 1 >= len(text):
        return False

    return text[index - 1].isdigit() and text[index + 1].isdigit()


def _tokenise(text: str) -> list[str]:
    chars = []
    for index, char in enumerate(text):
        if char.isalnum() or (char == "." and _is_version_dot(text, index)):
            chars.append(char)
            continue

        chars.append(" ")

    return "".join(chars).split()


def normalize_action(text: str) -> str:
    """Reduce an action sentence to a canonical, order-independent token string."""
    tokens = (_CANONICAL.get(token, token) for token in _tokenise(text.lower()))
    kept = {token for token in tokens if token not in _STOPWORDS}

    return " ".join(sorted(kept))


def fingerprint(text: str) -> str:
    """Return the sha256 hex digest of the normalised form of an action."""
    return hashlib.sha256(normalize_action(text).encode("utf-8")).hexdigest()
