"""
mailer.py — Send digest via Mailgun.
"""

import logging

import requests

log = logging.getLogger(__name__)

MAILGUN_EU_BASE = "https://api.eu.mailgun.net/v3"
TIMEOUT = 15


class SendError(Exception):
    """Raised when a digest could not be delivered to every recipient."""


def send_digest(cfg: dict, subject: str, html: str) -> None:
    """Send the digest to every configured recipient.

    Attempts every recipient even after one fails, then raises SendError naming
    the failures. Callers must not record digest state unless this returns
    normally: a partially delivered digest is retried whole on the next run,
    which is recoverable, whereas silently marking it sent is not.
    """
    mg = cfg["mailgun"]
    api_key = mg["api_key"]
    domain = mg["domain"]
    to_raw = cfg["email"]["to"]
    recipients = to_raw if isinstance(to_raw, list) else [to_raw]
    # `or`, not a `.get` default: a bare `from:` line in YAML is a present key
    # holding None, requests drops a None form field, and Mailgun refuses a
    # message with no sender — so the default has to survive an explicit null.
    from_addr = cfg["email"].get("from") or f"digest@{domain}"

    failures = []
    for recipient in recipients:
        try:
            send_one(api_key, domain, from_addr, recipient, subject, html)
        except SendError as exc:
            log.error("Delivery failed for %s: %s", recipient, exc)
            failures.append(recipient)

    if failures:
        raise SendError(
            f"delivery failed for {len(failures)} recipient(s): {', '.join(failures)}"
        )


def send_one(
    api_key: str, domain: str, from_addr: str, to_addr: str, subject: str, html: str
) -> None:
    """POST one message to Mailgun. Raises SendError on any non-200 response."""
    try:
        resp = requests.post(
            f"{MAILGUN_EU_BASE}/{domain}/messages",
            auth=("api", api_key),
            data={
                "from": from_addr,
                "to": to_addr,
                "subject": subject,
                "html": html,
            },
            timeout=TIMEOUT,
        )
    except OSError as exc:
        raise SendError(f"request to Mailgun for {to_addr} failed: {exc}") from exc

    if resp.status_code != 200:
        raise SendError(
            f"Mailgun returned {resp.status_code} for {to_addr}: {resp.text}"
        )

    log.info("Mailgun accepted message to %s (id=%s)", to_addr, resp.json().get("id"))
