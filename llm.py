"""Typed entry point to the Claude API.

Every prompt in the digest goes through `ask` (structured output, validated
against a pydantic schema) or `ask_text` (prose). Both swallow API failures and
return an empty result, so one dead stage never crashes a digest run. The SDK
validates a structured response inside `messages.parse`, so a 200 carrying
schema-invalid output arrives here as a pydantic ValidationError rather than an
APIError; it is swallowed the same way and never retried, since replaying the
same prompt would only buy the same invalid answer.
"""

import logging
import math
import time
from dataclasses import dataclass

import anthropic
import httpx
from pydantic import ValidationError

log = logging.getLogger(__name__)

SONNET = "claude-sonnet-5"
OPUS = "claude-opus-4-8"
DEFAULT_MAX_TOKENS = 16000

# Upper bound on any single retry wait. The digest runs from cron every 4 hours;
# a server-supplied retry-after larger than this would hold the process open past
# the next scheduled run instead of letting that run recover.
MAX_RETRY_WAIT = 60.0

_BASE_BACKOFF_S = 0.5
_API_FAILURES = (anthropic.APIError, httpx.TimeoutException, httpx.TransportError)


@dataclass(frozen=True)
class Usage:
    """Token and call totals for a run. Frozen: read it, never mutate it."""

    input_tokens: int = 0
    output_tokens: int = 0
    calls: int = 0


class LLMError(Exception):
    """Raised for caller mistakes. API failures never raise — they return None."""


class UsageTracker:
    """Mutable accumulator handed to `ask`/`ask_text` via their `usage` argument.

    `Usage` is frozen, so the tracker holds the running total and hands out
    immutable snapshots through `total`. `calls` counts every API attempt,
    failed retries included, since those cost latency and sometimes money.
    """

    def __init__(self) -> None:
        self._total = Usage()

    @property
    def total(self) -> Usage:
        """Snapshot of the totals accumulated so far."""
        return self._total

    def record(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        """Add one API attempt; a failed attempt contributes no tokens."""
        self._total = Usage(
            self._total.input_tokens + input_tokens,
            self._total.output_tokens + output_tokens,
            self._total.calls + 1,
        )


def _configured(cfg: dict, key: str, fallback: str) -> str:
    section = cfg.get("anthropic") or {}
    chosen = (section.get(key) or "").strip()

    return chosen or fallback


def fast_model(cfg: dict) -> str:
    """The model for the high-volume stages: per-article extraction and relevance."""
    return _configured(cfg, "model", SONNET)


def deep_model(cfg: dict) -> str:
    """The model for the judgement stages: adjudication, reconciliation, actions, prose.

    Split from `fast_model` because these calls are rare and expensive to get wrong:
    a bad adjudication merges two stories permanently, and a bad action reaches a
    client. The volume stages are the opposite trade.
    """
    return _configured(cfg, "reasoning_model", OPUS)


def build_client(api_key: str, timeout_s: float = 120.0) -> anthropic.Anthropic:
    """Return an Anthropic client with an explicit request timeout."""
    if not api_key:
        raise LLMError("missing Anthropic API key")

    return anthropic.Anthropic(
        api_key=api_key,
        timeout=httpx.Timeout(timeout_s, connect=10.0),
    )


def first_text(msg) -> str:
    """Return the first text block of a message, or "" if it has none.

    Claude can return an empty content list (stop_reason 'pause_turn') or lead
    with thinking or tool_use blocks; indexing [0].text crashes in both cases.
    """
    for block in msg.content:
        text = getattr(block, "text", None)
        if isinstance(text, str):
            return text

    return ""


def ask(
    client: anthropic.Anthropic,
    *,
    system: str,
    prompt: str,
    schema: type,
    model: str = SONNET,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    retries: int = 2,
    usage: UsageTracker | None = None,
    sleep=time.sleep,
) -> object | None:
    """Ask Claude for an instance of `schema`, or None if the call failed.

    `schema` is a pydantic BaseModel subclass. Retryable failures (429, 5xx,
    timeouts, connection errors) are retried `retries` times with exponential
    backoff; any other 4xx returns immediately. `sleep` is injectable for tests.
    """
    msg = _send(
        client.messages.parse,
        kwargs={
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
            "output_format": schema,
        },
        retries=retries,
        sleep=sleep,
        usage=usage,
    )
    if msg is None:
        return None

    if msg.parsed_output is None:
        log.warning("Claude returned nothing parseable as %s", schema.__name__)

        return None

    return msg.parsed_output


def ask_text(
    client: anthropic.Anthropic,
    *,
    system: str,
    prompt: str,
    model: str = OPUS,
    max_tokens: int = 1024,
    retries: int = 2,
    usage: UsageTracker | None = None,
    sleep=time.sleep,
) -> str:
    """Ask Claude for prose, returning "" if the call failed."""
    msg = _send(
        client.messages.create,
        kwargs={
            "model": model,
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": prompt}],
        },
        retries=retries,
        sleep=sleep,
        usage=usage,
    )
    if msg is None:
        return ""

    return first_text(msg)


def _send(send, *, kwargs, retries, sleep, usage):
    attempt = 0
    backoff = _BASE_BACKOFF_S

    while True:
        try:
            msg = send(**kwargs)
        except ValidationError as exc:
            _record(usage)
            log.warning("Claude returned output that does not validate: %s", exc)

            return None
        except _API_FAILURES as exc:
            _record(usage)
            wait = _wait_for(exc, attempt=attempt, retries=retries, backoff=backoff)
            if wait is None:
                return None

            sleep(wait)
            backoff *= 2
            attempt += 1

            continue

        _record(usage, msg=msg)

        return msg


def _wait_for(exc, *, attempt, retries, backoff):
    if not _is_retryable(exc):
        log.warning("Claude call failed with status %s, not retrying", _status_of(exc))

        return None

    if attempt >= retries:
        log.warning("Claude call failed after %d attempts: %s", attempt + 1, exc)

        return None

    return _retry_after(exc) or backoff


def _is_retryable(exc) -> bool:
    status = _status_of(exc)
    if status is None:
        return True

    return status == 429 or status >= 500


def _status_of(exc):
    return getattr(exc, "status_code", None)


def _retry_after(exc):
    """Seconds from a usable `retry-after` header, else None.

    The header is server-controlled, so a negative, NaN, infinite or
    non-numeric value is discarded rather than handed to sleep: time.sleep
    rejects all three, and an uncaught raise here would kill the digest run.
    A usable value is capped at MAX_RETRY_WAIT so a large one cannot park the
    run past its next scheduled invocation.
    """
    response = getattr(exc, "response", None)
    if response is None:
        return None

    raw = response.headers.get("retry-after")
    if raw is None:
        return None

    try:
        seconds = float(raw)
    except ValueError:
        return None

    if not math.isfinite(seconds) or seconds <= 0:
        return None

    return min(seconds, MAX_RETRY_WAIT)


def _record(usage, msg=None):
    if usage is None:
        return

    if msg is None:
        usage.record()

        return

    usage.record(msg.usage.input_tokens, msg.usage.output_tokens)
