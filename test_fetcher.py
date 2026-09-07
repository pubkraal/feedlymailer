"""Tests for fetcher.py — polite fetching of article bodies."""

import dataclasses
import unittest

import requests

from fetcher import USER_AGENT, FetchPolicy, FetchResult, Fetcher, extract_text

_HTML = "text/html; charset=utf-8"
_PAGE = "https://example.com/article"
_ROBOTS = "https://example.com/robots.txt"


class _Response:

    def __init__(
        self,
        *,
        status_code=200,
        content_type="text/html",
        chunks=(b"<p>Body</p>",),
        text="",
    ):
        self.status_code = status_code
        self.headers = {} if content_type is None else {"Content-Type": content_type}
        self.text = text
        self._chunks = list(chunks)
        self.chunks_read = 0
        self.closed = False

    def iter_content(self, chunk_size=None):
        self.chunk_size = chunk_size
        for chunk in self._chunks:
            self.chunks_read += 1
            yield chunk

    def close(self):
        self.closed = True


class _ChunkedResponse(_Response):
    """A body large enough that reading it in one gulp would be visible."""

    def __init__(self, *, total_bytes, status_code=200, content_type="text/html"):
        super().__init__(status_code=status_code, content_type=content_type)
        self._total = total_bytes
        self.largest_chunk = 0
        self.bytes_delivered = 0

    def iter_content(self, chunk_size=None):
        self.chunk_size = chunk_size
        step = chunk_size if chunk_size else self._total
        for start in range(0, self._total, step):
            chunk = b"x" * min(step, self._total - start)
            self.chunks_read += 1
            self.largest_chunk = max(self.largest_chunk, len(chunk))
            self.bytes_delivered += len(chunk)
            yield chunk


class _Session:

    def __init__(self, *, pages=None, robots=None):
        self._pages = dict(pages or {})
        self._robots = dict(robots or {})
        self.calls = []

    @property
    def urls(self):
        return [url for url, _ in self.calls]

    def kwargs_for(self, url):
        return [kwargs for called, kwargs in self.calls if called == url][0]

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if url.endswith("/robots.txt"):
            outcome = self._robots.get(url, _Response(status_code=404))
        else:
            outcome = self._pages.get(url, _Response())

        if isinstance(outcome, Exception):
            raise outcome

        return outcome


def _robots_response(rules):
    return _Response(status_code=200, content_type="text/plain", text=rules)


def _clock(times):
    values = iter(times)

    return lambda: next(values)


def _fetcher(*, session=None, policy=None, times=None):
    session = session if session is not None else _Session()
    sleeps = []
    fetcher = Fetcher(
        policy=policy,
        session=session,
        sleep=sleeps.append,
        clock=_clock(times) if times is not None else (lambda: 0.0),
    )

    return fetcher, session, sleeps


class TestModuleSurface(unittest.TestCase):

    def test_user_agent_identifies_the_project_and_a_contact_url(self):
        self.assertEqual(
            USER_AGENT,
            "feed-digest/1.0 (+https://caasconsultancy.com; security news digest)",
        )

    def test_policy_defaults(self):
        policy = FetchPolicy()
        self.assertEqual(policy.min_host_interval_s, 2.0)
        self.assertEqual(policy.timeout_s, 10.0)
        self.assertEqual(policy.max_bytes, 2_000_000)
        self.assertEqual(policy.max_fetches_per_run, 80)
        self.assertTrue(policy.respect_robots)

    def test_result_detail_defaults_to_empty(self):
        self.assertEqual(FetchResult(url=_PAGE, body=None, status="ok").detail, "")

    def test_fetcher_without_a_session_builds_its_own(self):
        fetcher = Fetcher()
        self.assertIsInstance(fetcher._session, requests.Session)


class TestRobots(unittest.TestCase):

    def test_disallowed_path_is_never_requested(self):
        session = _Session(
            robots={_ROBOTS: _robots_response("User-agent: *\nDisallow: /article")}
        )
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "robots_denied")
        self.assertIsNone(result.body)
        self.assertNotIn(_PAGE, session.urls)
        self.assertEqual(session.urls, [_ROBOTS])

    def test_allowed_path_on_a_host_with_other_rules_is_fetched(self):
        session = _Session(
            robots={_ROBOTS: _robots_response("User-agent: *\nDisallow: /private")}
        )
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")
        self.assertIn(_PAGE, session.urls)

    def test_rules_naming_our_user_agent_are_obeyed(self):
        session = _Session(
            robots={_ROBOTS: _robots_response("User-agent: feed-digest\nDisallow: /")}
        )
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "robots_denied")

    def test_unreachable_robots_allows_fetching(self):
        session = _Session(robots={_ROBOTS: requests.ConnectionError("no route")})
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")

    def test_robots_error_statuses_allow_fetching(self):
        for status in (403, 404, 500, 503):
            with self.subTest(status=status):
                blocking = "User-agent: *\nDisallow: /"
                session = _Session(
                    robots={_ROBOTS: _Response(status_code=status, text=blocking)}
                )
                fetcher, session, _ = _fetcher(session=session)

                self.assertEqual(fetcher.fetch(_PAGE).status, "ok")

    def test_robots_is_fetched_once_per_host(self):
        fetcher, session, _ = _fetcher()

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://example.com/second")

        self.assertEqual(session.urls.count(_ROBOTS), 1)

    def test_each_host_gets_its_own_robots(self):
        session = _Session(
            robots={
                "https://blocked.test/robots.txt": _robots_response(
                    "User-agent: *\nDisallow: /"
                )
            }
        )
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(
            fetcher.fetch("https://blocked.test/a").status, "robots_denied"
        )
        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")

    def test_robots_request_is_bounded_by_the_timeout(self):
        fetcher, session, _ = _fetcher(policy=FetchPolicy(timeout_s=3.5))

        fetcher.fetch(_PAGE)

        self.assertEqual(session.kwargs_for(_ROBOTS)["timeout"], 3.5)
        self.assertEqual(
            session.kwargs_for(_ROBOTS)["headers"]["User-Agent"], USER_AGENT
        )

    def test_robots_can_be_switched_off(self):
        session = _Session(
            robots={_ROBOTS: _robots_response("User-agent: *\nDisallow: /")}
        )
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(respect_robots=False)
        )

        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")
        self.assertNotIn(_ROBOTS, session.urls)


class TestHostRateLimiting(unittest.TestCase):

    def test_first_fetch_to_a_host_does_not_sleep(self):
        fetcher, _, sleeps = _fetcher(times=[100.0])

        fetcher.fetch(_PAGE)

        self.assertEqual(sleeps, [])

    def test_second_fetch_to_the_same_host_sleeps_the_remainder(self):
        fetcher, _, sleeps = _fetcher(times=[100.0, 100.5])

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://example.com/second")

        self.assertEqual(sleeps, [1.5])

    def test_sleeping_advances_the_recorded_host_time(self):
        fetcher, _, sleeps = _fetcher(times=[100.0, 100.5, 103.0])

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://example.com/second")
        fetcher.fetch("https://example.com/third")

        self.assertEqual(sleeps, [1.5, 1.0])

    def test_no_sleep_once_the_interval_has_elapsed(self):
        fetcher, _, sleeps = _fetcher(times=[100.0, 102.0])

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://example.com/second")

        self.assertEqual(sleeps, [])

    def test_different_hosts_do_not_sleep(self):
        fetcher, _, sleeps = _fetcher(times=[100.0, 100.0])

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://other.test/article")

        self.assertEqual(sleeps, [])

    def test_the_configured_interval_is_used(self):
        fetcher, _, sleeps = _fetcher(
            policy=FetchPolicy(min_host_interval_s=5.0), times=[0.0, 1.0]
        )

        fetcher.fetch(_PAGE)
        fetcher.fetch("https://example.com/second")

        self.assertEqual(sleeps, [4.0])

    def test_ports_separate_hosts(self):
        fetcher, _, sleeps = _fetcher(times=[100.0, 100.0])

        fetcher.fetch("https://example.com/a")
        fetcher.fetch("https://example.com:8443/b")

        self.assertEqual(sleeps, [])


class TestRunCap(unittest.TestCase):

    def test_cap_stops_all_network_calls(self):
        fetcher, session, _ = _fetcher(policy=FetchPolicy(max_fetches_per_run=1))

        first = fetcher.fetch(_PAGE)
        second = fetcher.fetch("https://other.test/article")

        self.assertEqual(first.status, "ok")
        self.assertEqual(second.status, "rate_capped")
        self.assertIsNone(second.body)
        self.assertNotIn("https://other.test/article", session.urls)
        self.assertNotIn("https://other.test/robots.txt", session.urls)

    def test_a_zero_cap_makes_no_calls_at_all(self):
        fetcher, session, _ = _fetcher(policy=FetchPolicy(max_fetches_per_run=0))

        self.assertEqual(fetcher.fetch(_PAGE).status, "rate_capped")
        self.assertEqual(session.urls, [])

    def test_failed_requests_count_towards_the_cap(self):
        session = _Session(pages={_PAGE: _Response(status_code=500)})
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(max_fetches_per_run=1)
        )

        self.assertEqual(fetcher.fetch(_PAGE).status, "http_error")
        self.assertEqual(
            fetcher.fetch("https://example.com/second").status, "rate_capped"
        )

    def test_robots_denials_do_not_count_towards_the_cap(self):
        session = _Session(
            robots={
                "https://blocked.test/robots.txt": _robots_response(
                    "User-agent: *\nDisallow: /"
                )
            }
        )
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(max_fetches_per_run=1)
        )

        self.assertEqual(
            fetcher.fetch("https://blocked.test/a").status, "robots_denied"
        )
        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")


class TestResponseHandling(unittest.TestCase):

    def test_successful_fetch_returns_extracted_text(self):
        session = _Session(
            pages={
                _PAGE: _Response(
                    content_type=_HTML,
                    chunks=[
                        b"<html><body><script>evil()</script><p>Real body</p></body></html>"
                    ],
                )
            }
        )
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.body, "Real body")
        self.assertEqual(result.url, _PAGE)
        self.assertEqual(result.detail, "")

    def test_request_is_streamed_with_a_timeout_and_our_user_agent(self):
        fetcher, session, _ = _fetcher(policy=FetchPolicy(timeout_s=7.0))

        fetcher.fetch(_PAGE)
        kwargs = session.kwargs_for(_PAGE)

        self.assertTrue(kwargs["stream"])
        self.assertEqual(kwargs["timeout"], 7.0)
        self.assertEqual(kwargs["headers"]["User-Agent"], USER_AGENT)

    def test_non_200_returns_http_error(self):
        for status in (301, 404, 500):
            with self.subTest(status=status):
                session = _Session(pages={_PAGE: _Response(status_code=status)})
                fetcher, session, _ = _fetcher(session=session)

                result = fetcher.fetch(_PAGE)

                self.assertEqual(result.status, "http_error")
                self.assertIsNone(result.body)
                self.assertEqual(result.detail, f"HTTP {status}")

    def test_timeout_returns_timeout_status(self):
        for error in (requests.Timeout("slow"), TimeoutError("slow")):
            with self.subTest(error=type(error).__name__):
                session = _Session(pages={_PAGE: error})
                fetcher, session, _ = _fetcher(session=session)

                result = fetcher.fetch(_PAGE)

                self.assertEqual(result.status, "timeout")
                self.assertIsNone(result.body)

    def test_connection_failure_returns_http_error_without_raising(self):
        session = _Session(pages={_PAGE: requests.ConnectionError("reset")})
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "http_error")
        self.assertIn("reset", result.detail)

    def test_mid_stream_failure_is_reported_not_raised(self):
        class _Exploding(_Response):

            def iter_content(self, chunk_size=None):
                yield b"<p>partial"
                raise requests.Timeout("stalled")

        session = _Session(pages={_PAGE: _Exploding()})
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "timeout")

    def test_oversized_response_stops_reading(self):
        page = _Response(chunks=[b"x" * 100] * 10)
        session = _Session(pages={_PAGE: page})
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(max_bytes=150)
        )

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "too_large")
        self.assertIsNone(result.body)
        self.assertEqual(page.chunks_read, 2)

    def test_response_exactly_at_the_limit_is_kept(self):
        session = _Session(pages={_PAGE: _Response(chunks=[b"<p>abcdefg</p>"])})
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(max_bytes=14)
        )

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.body, "abcdefg")

    def test_readable_content_types_are_accepted(self):
        for content_type in (
            "text/html",
            _HTML,
            "application/xhtml+xml",
            "text/plain",
            "TEXT/HTML",
        ):
            with self.subTest(content_type=content_type):
                session = _Session(pages={_PAGE: _Response(content_type=content_type)})
                fetcher, session, _ = _fetcher(session=session)

                self.assertEqual(fetcher.fetch(_PAGE).status, "ok")

    def test_other_content_types_are_skipped(self):
        for content_type in (
            "application/pdf",
            "image/png",
            "application/json",
            "video/mp4",
        ):
            with self.subTest(content_type=content_type):
                session = _Session(pages={_PAGE: _Response(content_type=content_type)})
                fetcher, session, _ = _fetcher(session=session)

                result = fetcher.fetch(_PAGE)

                self.assertEqual(result.status, "skipped_non_html")
                self.assertIsNone(result.body)
                self.assertEqual(result.detail, content_type)

    def test_other_readable_text_formats_are_still_skipped(self):
        for content_type in ("text/css", "text/csv", "text/xml", "text/javascript"):
            with self.subTest(content_type=content_type):
                session = _Session(pages={_PAGE: _Response(content_type=content_type)})
                fetcher, session, _ = _fetcher(session=session)

                self.assertEqual(fetcher.fetch(_PAGE).status, "skipped_non_html")

    def test_content_type_padded_with_whitespace_is_accepted(self):
        session = _Session(
            pages={_PAGE: _Response(content_type="  text/html ; charset=utf-8 ")}
        )
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "ok")

    def test_missing_content_type_is_skipped(self):
        session = _Session(pages={_PAGE: _Response(content_type=None)})
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).status, "skipped_non_html")

    def test_multibyte_characters_split_across_chunks_are_decoded(self):
        session = _Session(
            pages={_PAGE: _Response(chunks=[b"<p>caf\xc3", b"\xa9</p>"])}
        )
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(fetcher.fetch(_PAGE).body, "café")

    def test_undecodable_bytes_do_not_raise(self):
        session = _Session(pages={_PAGE: _Response(chunks=[b"<p>bad \xff byte</p>"])})
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "ok")
        self.assertIn("�", result.body)

    def test_the_response_is_always_closed(self):
        cases = {
            "ok": _Response(),
            "http_error": _Response(status_code=500),
            "skipped_non_html": _Response(content_type="application/pdf"),
            "too_large": _Response(chunks=[b"x" * 4_000_000]),
        }
        for status, page in cases.items():
            with self.subTest(status=status):
                session = _Session(pages={_PAGE: page})
                fetcher, session, _ = _fetcher(session=session)

                self.assertEqual(fetcher.fetch(_PAGE).status, status)
                self.assertTrue(page.closed)


class TestPolitenessGuarantees(unittest.TestCase):
    """The three promises we make to other people's servers."""

    def test_reading_is_chunked_so_a_huge_body_is_never_materialised(self):
        page = _ChunkedResponse(total_bytes=5_000_000)
        session = _Session(pages={_PAGE: page})
        fetcher, session, _ = _fetcher(
            session=session, policy=FetchPolicy(max_bytes=200_000)
        )

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "too_large")
        self.assertGreater(page.largest_chunk, 0)
        self.assertLessEqual(page.largest_chunk, 200_000)
        self.assertLessEqual(page.bytes_delivered, 200_000 + page.largest_chunk)

    def test_a_malformed_url_is_reported_not_raised(self):
        session = _Session(pages={"not-a-url": requests.exceptions.MissingSchema("no")})
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch("not-a-url")

        self.assertEqual(result.status, "http_error")
        self.assertEqual(result.url, "not-a-url")
        self.assertIsNone(result.body)

    def test_robots_rules_are_matched_against_the_query_string(self):
        rules = "User-agent: *\nDisallow: /article?share=1"
        session = _Session(robots={_ROBOTS: _robots_response(rules)})
        fetcher, session, _ = _fetcher(session=session)

        self.assertEqual(
            fetcher.fetch("https://example.com/article?share=1").status, "robots_denied"
        )
        self.assertEqual(
            fetcher.fetch("https://example.com/article?share=2").status, "ok"
        )


class TestResultShape(unittest.TestCase):

    def test_a_result_cannot_be_mutated_after_it_is_returned(self):
        result = FetchResult(url=_PAGE, body=None, status="ok")

        with self.assertRaises(dataclasses.FrozenInstanceError):
            result.status = "http_error"

    def test_every_outcome_echoes_the_url_and_explains_itself(self):
        blocking = "User-agent: *\nDisallow: /"
        cases = {
            "rate_capped": _fetcher(policy=FetchPolicy(max_fetches_per_run=0)),
            "robots_denied": _fetcher(
                session=_Session(robots={_ROBOTS: _robots_response(blocking)})
            ),
            "too_large": _fetcher(
                session=_Session(pages={_PAGE: _Response(chunks=[b"x" * 50])}),
                policy=FetchPolicy(max_bytes=10),
            ),
        }
        for status, (fetcher, _, _) in cases.items():
            with self.subTest(status=status):
                result = fetcher.fetch(_PAGE)

                self.assertEqual(result.status, status)
                self.assertEqual(result.url, _PAGE)
                self.assertIsNone(result.body)
                self.assertNotEqual(result.detail, "")

    def test_a_page_with_no_readable_text_is_ok_with_an_empty_body(self):
        page = _Response(chunks=[b"<html><body><nav>Menu</nav></body></html>"])
        session = _Session(pages={_PAGE: page})
        fetcher, session, _ = _fetcher(session=session)

        result = fetcher.fetch(_PAGE)

        self.assertEqual(result.status, "ok")
        self.assertEqual(result.body, "")


class TestFetchMany(unittest.TestCase):

    def test_returns_one_result_per_url_in_order(self):
        urls = [_PAGE, "https://example.com/second", "https://other.test/third"]
        fetcher, _, _ = _fetcher()

        results = fetcher.fetch_many(urls)

        self.assertEqual([r.url for r in results], urls)
        self.assertEqual([r.status for r in results], ["ok", "ok", "ok"])

    def test_a_failure_does_not_stop_the_batch(self):
        session = _Session(pages={_PAGE: requests.ConnectionError("down")})
        fetcher, session, _ = _fetcher(session=session)

        results = fetcher.fetch_many([_PAGE, "https://other.test/next"])

        self.assertEqual([r.status for r in results], ["http_error", "ok"])

    def test_the_run_cap_applies_across_the_batch(self):
        fetcher, _, _ = _fetcher(policy=FetchPolicy(max_fetches_per_run=2))

        results = fetcher.fetch_many(
            ["https://a.test/1", "https://b.test/2", "https://c.test/3"]
        )

        self.assertEqual([r.status for r in results], ["ok", "ok", "rate_capped"])

    def test_an_empty_batch_returns_nothing(self):
        fetcher, _, _ = _fetcher()

        self.assertEqual(fetcher.fetch_many([]), [])


class TestExtractText(unittest.TestCase):

    def test_returns_visible_text(self):
        self.assertEqual(extract_text("<p>Hello world</p>"), "Hello world")

    def test_drops_non_content_elements(self):
        for tag in (
            "script",
            "style",
            "nav",
            "header",
            "footer",
            "aside",
            "form",
            "noscript",
        ):
            with self.subTest(tag=tag):
                html = f"<p>Keep</p><{tag}>Drop</{tag}>"
                self.assertEqual(extract_text(html), "Keep")

    def test_dropped_elements_do_not_glue_neighbours_together(self):
        self.assertEqual(extract_text("Intro<nav>Menu</nav>Body"), "Intro\nBody")

    def test_a_block_start_breaks_the_preceding_line(self):
        self.assertEqual(extract_text("Lead-in<p>Body</p>"), "Lead-in\nBody")

    def test_a_block_end_breaks_the_following_line(self):
        self.assertEqual(extract_text("<p>Body</p>Trailing"), "Body\nTrailing")

    def test_a_later_dropped_element_is_still_dropped_after_a_stray_close(self):
        html = "</script><p>A</p><script>evil()</script><p>B</p>"
        self.assertEqual(extract_text(html), "A\nB")

    def test_nested_dropped_elements_resume_correctly(self):
        html = "<form><script>a()</script>label</form><p>Body</p>"
        self.assertEqual(extract_text(html), "Body")

    def test_stray_closing_tag_does_not_hide_the_rest(self):
        self.assertEqual(extract_text("</script><p>Body</p>"), "Body")

    def test_entities_are_unescaped(self):
        self.assertEqual(
            extract_text("<p>AT&amp;T &lt;3 caf&eacute;</p>"), "AT&T <3 café"
        )

    def test_whitespace_runs_collapse_to_one_space(self):
        self.assertEqual(extract_text("<p>a   \t  b\n\n c</p>"), "a b c")

    def test_whitespace_runs_spanning_inline_tags_collapse(self):
        self.assertEqual(extract_text("<p>a <b> b </b> c</p>"), "a b c")

    def test_blocks_are_separated_by_a_single_newline(self):
        self.assertEqual(extract_text("<p>One</p><p>Two</p>"), "One\nTwo")

    def test_repeated_block_boundaries_do_not_stack_blank_lines(self):
        html = "<div><p>One</p></div>\n\n<div><p>Two</p></div>"
        self.assertEqual(extract_text(html), "One\nTwo")

    def test_line_breaks_split_lines(self):
        self.assertEqual(extract_text("a<br/>b"), "a\nb")

    def test_inline_markup_stays_on_one_line(self):
        self.assertEqual(extract_text("<p>a <b>bold</b> c</p>"), "a bold c")

    def test_result_is_stripped(self):
        self.assertEqual(extract_text("\n  <p>  Body  </p>  \n"), "Body")

    def test_malformed_markup_does_not_raise(self):
        cases = [
            ("<p>Hello <b>world", "Hello world"),
            ("<p class=unquoted>Body</p", "Body"),
            ("<<>><p>Body</p>", "<<>>\nBody"),
            ("<p>a</p></div></p>", "a"),
        ]
        for html, want in cases:
            with self.subTest(html=html):
                self.assertEqual(extract_text(html), want)

    def test_markup_truncated_mid_entity_keeps_the_trailing_text(self):
        self.assertEqual(extract_text("<p>Body</p>Tail &amp"), "Body\nTail &")
        self.assertEqual(extract_text("<p>Body</p>Tail <"), "Body\nTail <")

    def test_empty_and_tagless_input(self):
        self.assertEqual(extract_text(""), "")
        self.assertEqual(extract_text("   "), "")
        self.assertEqual(extract_text("bare text"), "bare text")

    def test_comments_and_doctype_are_ignored(self):
        html = "<!DOCTYPE html><!-- note --><p>Body</p>"
        self.assertEqual(extract_text(html), "Body")


if __name__ == "__main__":
    unittest.main()
