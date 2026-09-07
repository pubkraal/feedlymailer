"""Fetches article bodies from other people's servers, politely."""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import requests

USER_AGENT = "feed-digest/1.0 (+https://caasconsultancy.com; security news digest)"

_ALLOWED_CONTENT_TYPES = frozenset({"text/html", "application/xhtml+xml", "text/plain"})

_DROPPED_TAGS = frozenset(
    {"script", "style", "nav", "header", "footer", "aside", "form", "noscript"}
)

_BLOCK_TAGS = frozenset(
    (
        "address article blockquote br dd div dl dt figcaption figure h1 h2 h3 h4 h5 h6 "
        "hr li main ol p pre section table tbody td th tr ul"
    ).split()
)

_BREAKING_TAGS = _BLOCK_TAGS | _DROPPED_TAGS

_CHUNK_BYTES = 16384

_WHITESPACE = re.compile(r"\s+")


@dataclass
class FetchPolicy:
    """Politeness limits applied to every outbound request."""

    min_host_interval_s: float = 2.0
    timeout_s: float = 10.0
    max_bytes: int = 2_000_000
    max_fetches_per_run: int = 80
    respect_robots: bool = True


@dataclass(frozen=True)
class FetchResult:
    """Outcome of one fetch attempt; `body` is only set when status is ok."""

    url: str
    body: str | None
    status: str
    detail: str = ""


class _TextExtractor(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self._parts = []
        self._dropped_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in _BREAKING_TAGS:
            self._parts.append("\n")

        if tag in _DROPPED_TAGS:
            self._dropped_depth += 1

    def handle_endtag(self, tag):
        if tag in _BREAKING_TAGS:
            self._parts.append("\n")

        if tag in _DROPPED_TAGS and self._dropped_depth > 0:
            self._dropped_depth -= 1

    def handle_data(self, data):
        if self._dropped_depth > 0:
            return

        self._parts.append(_WHITESPACE.sub(" ", data))

    def text(self):
        lines = (
            _WHITESPACE.sub(" ", part).strip()
            for part in "".join(self._parts).split("\n")
        )

        return "\n".join(line for line in lines if line)


def extract_text(html: str) -> str:
    """Return the readable text of an HTML document, without navigation or scripts."""
    extractor = _TextExtractor()
    extractor.feed(html)
    extractor.close()

    return extractor.text()


def _status_for(error: BaseException) -> str:
    if isinstance(error, (requests.Timeout, TimeoutError)):
        return "timeout"

    return "http_error"


def _allow_everything() -> RobotFileParser:
    parser = RobotFileParser()
    parser.parse([])

    return parser


class Fetcher:
    """Retrieves article bodies within robots.txt, per-host and per-run limits."""

    def __init__(
        self,
        policy: FetchPolicy | None = None,
        session: object | None = None,
        sleep: Callable[[float], object] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._policy = policy if policy is not None else FetchPolicy()
        self._session = session if session is not None else requests.Session()
        self._sleep = sleep
        self._clock = clock
        self._robots: dict[str, RobotFileParser] = {}
        self._last_request: dict[str, float] = {}
        self._fetches = 0

    def fetch(self, url: str) -> FetchResult:
        """Fetch one article body, reporting every failure as a status."""
        if self._fetches >= self._policy.max_fetches_per_run:
            return FetchResult(url, None, "rate_capped", "per-run fetch limit reached")

        parts = urlsplit(url)
        if self._policy.respect_robots and not self._robots_allow(parts, url):
            return FetchResult(url, None, "robots_denied", "disallowed by robots.txt")

        self._wait_for(parts.netloc)
        self._fetches += 1

        return self._request_body(url)

    def fetch_many(self, urls: list[str]) -> list[FetchResult]:
        """Fetch each URL in order, sharing the politeness limits across the batch."""
        return [self.fetch(url) for url in urls]

    def _robots_allow(self, parts, url: str) -> bool:
        parser = self._robots.get(parts.netloc)
        if parser is None:
            parser = self._read_robots(f"{parts.scheme}://{parts.netloc}/robots.txt")
            self._robots[parts.netloc] = parser

        return parser.can_fetch(USER_AGENT, url)

    def _read_robots(self, robots_url: str) -> RobotFileParser:
        try:
            response = self._session.get(
                robots_url,
                headers={"User-Agent": USER_AGENT},
                timeout=self._policy.timeout_s,
            )
        except Exception:
            return _allow_everything()

        if response.status_code != 200:
            return _allow_everything()

        parser = RobotFileParser()
        parser.parse(response.text.splitlines())

        return parser

    def _wait_for(self, host: str) -> None:
        now = self._clock()
        last = self._last_request.get(host)
        if last is not None:
            wait = self._policy.min_host_interval_s - (now - last)
            if wait > 0:
                self._sleep(wait)
                now += wait

        self._last_request[host] = now

    def _request_body(self, url: str) -> FetchResult:
        response = None
        try:
            response = self._session.get(
                url,
                headers={"User-Agent": USER_AGENT},
                timeout=self._policy.timeout_s,
                stream=True,
            )

            return self._read(url, response)
        except Exception as error:
            return FetchResult(
                url, None, _status_for(error), f"{type(error).__name__}: {error}"
            )
        finally:
            if response is not None:
                response.close()

    def _read(self, url: str, response) -> FetchResult:
        if response.status_code != 200:
            return FetchResult(url, None, "http_error", f"HTTP {response.status_code}")

        content_type = (
            response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        )
        if content_type not in _ALLOWED_CONTENT_TYPES:
            return FetchResult(url, None, "skipped_non_html", content_type)

        payload = bytearray()
        for chunk in response.iter_content(chunk_size=_CHUNK_BYTES):
            payload += chunk
            if len(payload) > self._policy.max_bytes:
                return FetchResult(
                    url, None, "too_large", f"over {self._policy.max_bytes} bytes"
                )

        return FetchResult(url, extract_text(payload.decode("utf-8", "replace")), "ok")
