import dataclasses
import socket
import unittest

import anthropic
import httpx
from pydantic import BaseModel, ValidationError

import llm

_REAL_CONNECT = socket.socket.connect
_REAL_CONNECT_EX = socket.socket.connect_ex
_REAL_CREATE_CONNECTION = socket.create_connection


def _no_network(*_args, **_kwargs):
    raise AssertionError("test attempted real network I/O")


def setUpModule():
    socket.socket.connect = _no_network
    socket.socket.connect_ex = _no_network
    socket.create_connection = _no_network


def tearDownModule():
    socket.socket.connect = _REAL_CONNECT
    socket.socket.connect_ex = _REAL_CONNECT_EX
    socket.create_connection = _REAL_CREATE_CONNECTION


class Extraction(BaseModel):
    title: str
    score: int


def _usage(*, input_tokens: int = 10, output_tokens: int = 5):
    class _U:
        pass

    u = _U()
    u.input_tokens = input_tokens
    u.output_tokens = output_tokens

    return u


def _block(*, text=None):
    class _B:
        pass

    b = _B()
    if text is not None:
        b.text = text

    return b


def _message(*, parsed_output=None, content=None, input_tokens=10, output_tokens=5):
    class _M:
        pass

    m = _M()
    m.parsed_output = parsed_output
    m.content = [] if content is None else content
    m.usage = _usage(input_tokens=input_tokens, output_tokens=output_tokens)

    return m


def _validation_error():
    """A real pydantic ValidationError, as messages.parse raises for invalid output."""
    try:
        Extraction.model_validate({"title": "t"})
    except ValidationError as exc:
        return exc


def _status_error(status: int, *, headers=None):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, headers=headers or {}, request=request)

    return anthropic.APIStatusError("boom", response=response, body=None)


def _connection_error():
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

    return anthropic.APIConnectionError(request=request)


class _Messages:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def _next(self, kwargs):
        self.calls.append(kwargs)
        if not self.outcomes:
            raise AssertionError("unexpected extra API call")

        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome

        return outcome

    def parse(self, **kwargs):
        return self._next(kwargs)

    def create(self, **kwargs):
        return self._next(kwargs)


class _Client:
    def __init__(self, *outcomes):
        self.messages = _Messages(outcomes)


class _Sleeper:
    """Records delays, rejecting anything the real time.sleep would reject.

    A recorder that swallows any argument would hide the crash a hostile
    `retry-after` header causes, so this mirrors time.sleep's own contract.
    """

    def __init__(self):
        self.delays = []

    def __call__(self, seconds):
        if seconds != seconds:
            raise ValueError("Invalid value NaN (not a number)")

        if seconds in (float("inf"), float("-inf")):
            raise OverflowError("timestamp out of range for platform time_t")

        if seconds < 0:
            raise ValueError("sleep length must be non-negative")

        self.delays.append(seconds)


class AskTest(unittest.TestCase):
    def test_returns_parsed_output_on_success(self):
        parsed = Extraction(title="cve", score=3)
        client = _Client(_message(parsed_output=parsed))

        got = llm.ask(client, system="s", prompt="p", schema=Extraction)

        self.assertEqual(got, parsed)

    def test_sends_model_system_prompt_and_schema(self):
        client = _Client(_message(parsed_output=Extraction(title="a", score=1)))

        llm.ask(
            client,
            system="be terse",
            prompt="find things",
            schema=Extraction,
            model="claude-opus-4-8",
            max_tokens=99,
        )

        sent = client.messages.calls[0]
        self.assertEqual(sent["model"], "claude-opus-4-8")
        self.assertEqual(sent["system"], "be terse")
        self.assertEqual(sent["max_tokens"], 99)
        self.assertEqual(sent["output_format"], Extraction)
        self.assertEqual(sent["messages"], [{"role": "user", "content": "find things"}])

    def test_defaults_to_sonnet_and_default_max_tokens(self):
        client = _Client(_message(parsed_output=Extraction(title="a", score=1)))

        llm.ask(client, system="s", prompt="p", schema=Extraction)

        sent = client.messages.calls[0]
        self.assertEqual(sent["model"], llm.SONNET)
        self.assertEqual(sent["max_tokens"], llm.DEFAULT_MAX_TOKENS)

    def test_returns_none_and_logs_when_nothing_parsed(self):
        client = _Client(_message(parsed_output=None))
        sleeper = _Sleeper()

        with self.assertLogs("llm", level="WARNING") as logs:
            got = llm.ask(
                client, system="s", prompt="p", schema=Extraction, sleep=sleeper
            )

        self.assertIsNone(got)
        self.assertEqual(len(client.messages.calls), 1)
        self.assertEqual(sleeper.delays, [])
        self.assertIn("Extraction", logs.output[0])

    def test_retries_each_retryable_error_then_gives_up(self):
        cases = {
            "server error": lambda: _status_error(503),
            "rate limit": lambda: _status_error(429),
            "timeout": lambda: httpx.TimeoutException("slow"),
            "connection": _connection_error,
        }

        for name, make in cases.items():
            with self.subTest(name):
                client = _Client(make(), make(), make())
                sleeper = _Sleeper()

                got = llm.ask(
                    client,
                    system="s",
                    prompt="p",
                    schema=Extraction,
                    retries=2,
                    sleep=sleeper,
                )

                self.assertIsNone(got)
                self.assertEqual(len(client.messages.calls), 3)

    def test_recovers_when_a_retry_succeeds(self):
        parsed = Extraction(title="ok", score=7)
        client = _Client(_status_error(500), _message(parsed_output=parsed))
        sleeper = _Sleeper()

        got = llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(got, parsed)
        self.assertEqual(len(client.messages.calls), 2)

    def test_backs_off_exponentially_between_attempts(self):
        for retries, want in ((2, [0.5, 1.0]), (3, [0.5, 1.0, 2.0])):
            with self.subTest(retries=retries):
                client = _Client(*[_status_error(500) for _ in range(retries + 1)])
                sleeper = _Sleeper()

                llm.ask(
                    client,
                    system="s",
                    prompt="p",
                    schema=Extraction,
                    retries=retries,
                    sleep=sleeper,
                )

                self.assertEqual(sleeper.delays, want)

    def test_honours_retry_after_header_on_rate_limit(self):
        client = _Client(
            _status_error(429, headers={"retry-after": "30"}),
            _message(parsed_output=Extraction(title="a", score=1)),
        )
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [30.0])

    def test_caps_an_absurd_retry_after(self):
        """A server-controlled header must never park the cron run for hours.

        The digest runs from cron every 4 hours. Sleeping on an unbounded
        retry-after would hold the process open past the next scheduled run
        and pile overlapping runs on top of each other.
        """
        client = _Client(
            _status_error(429, headers={"retry-after": "99999999"}),
            _message(parsed_output=Extraction(title="a", score=1)),
        )
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [llm.MAX_RETRY_WAIT])

    def test_retry_after_just_under_the_cap_is_honoured(self):
        client = _Client(
            _status_error(429, headers={"retry-after": str(llm.MAX_RETRY_WAIT - 1)}),
            _message(parsed_output=Extraction(title="a", score=1)),
        )
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [llm.MAX_RETRY_WAIT - 1])

    def test_falls_back_to_backoff_when_retry_after_is_unparseable(self):
        client = _Client(
            _status_error(429, headers={"retry-after": "soon"}),
            _message(parsed_output=Extraction(title="a", score=1)),
        )
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [0.5])

    def test_does_not_retry_non_429_client_errors(self):
        for status in (400, 404, 422):
            with self.subTest(status=status):
                client = _Client(_status_error(status))
                sleeper = _Sleeper()

                with self.assertLogs("llm", level="WARNING") as logs:
                    got = llm.ask(
                        client,
                        system="s",
                        prompt="p",
                        schema=Extraction,
                        sleep=sleeper,
                    )

                self.assertIsNone(got)
                self.assertEqual(len(client.messages.calls), 1)
                self.assertEqual(sleeper.delays, [])
                self.assertIn(str(status), logs.output[0])


class SchemaViolationTest(unittest.TestCase):
    """The model can answer 200 OK with output that does not fit the schema."""

    def test_ask_returns_none_instead_of_raising(self):
        client = _Client(_validation_error())

        with self.assertLogs("llm", level="WARNING") as captured:
            got = llm.ask(client, system="s", prompt="p", schema=Extraction)

        self.assertIsNone(got)
        self.assertIn("does not validate", "\n".join(captured.output))

    def test_a_schema_violation_is_not_retried(self):
        client = _Client(_validation_error())
        sleeper = _Sleeper()

        with self.assertLogs("llm", level="WARNING"):
            llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(len(client.messages.calls), 1)
        self.assertEqual(sleeper.delays, [])

    def test_a_schema_violation_still_counts_as_an_attempt(self):
        client = _Client(_validation_error())
        usage = llm.UsageTracker()

        with self.assertLogs("llm", level="WARNING"):
            llm.ask(client, system="s", prompt="p", schema=Extraction, usage=usage)

        self.assertEqual(usage.total.calls, 1)
        self.assertEqual(usage.total.input_tokens, 0)


class ConstantsTest(unittest.TestCase):
    def test_model_ids_and_token_budget_are_the_agreed_values(self):
        self.assertEqual(llm.SONNET, "claude-sonnet-5")
        self.assertEqual(llm.OPUS, "claude-opus-4-8")
        self.assertEqual(llm.DEFAULT_MAX_TOKENS, 16000)


class NoNetworkTest(unittest.TestCase):
    def test_the_module_guard_blocks_outbound_connections(self):
        with self.assertRaises(AssertionError):
            socket.create_connection(("127.0.0.1", 9))

        with self.assertRaises(AssertionError):
            socket.socket().connect(("127.0.0.1", 9))

    def test_building_a_client_opens_no_connection(self):
        llm.build_client("sk-test")


class RetryableFailureTest(unittest.TestCase):
    """Every failure the SDK or its transport can raise must be swallowed."""

    def _failures(self):
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        hostile = ("-5", "inf", "nan", "", "Wed, 21 Oct 2015 07:28:00 GMT", "1e400")

        cases = {
            "httpx connect error": lambda: httpx.ConnectError("refused"),
            "httpx read error": lambda: httpx.ReadError("reset"),
            "httpx remote protocol error": lambda: httpx.RemoteProtocolError("eof"),
            "httpx read timeout": lambda: httpx.ReadTimeout("slow"),
            "httpx pool timeout": lambda: httpx.PoolTimeout("full"),
            "anthropic timeout": lambda: anthropic.APITimeoutError(request=request),
            "anthropic connection": _connection_error,
        }
        for status in (429, 500, 502, 503, 529):
            cases[f"status {status}"] = lambda status=status: _status_error(status)
        for raw in hostile:
            cases[f"retry-after {raw!r}"] = lambda raw=raw: _status_error(
                429, headers={"retry-after": raw}
            )

        return cases

    def test_retries_then_returns_none_without_raising(self):
        for name, make in self._failures().items():
            with self.subTest(name):
                client = _Client(make(), make(), make())
                sleeper = _Sleeper()

                got = llm.ask(
                    client,
                    system="s",
                    prompt="p",
                    schema=Extraction,
                    retries=2,
                    sleep=sleeper,
                )

                self.assertIsNone(got)
                self.assertEqual(len(client.messages.calls), 3)
                self.assertEqual(sleeper.delays, [0.5, 1.0])

    def test_ask_text_returns_empty_string_without_raising(self):
        for name, make in self._failures().items():
            with self.subTest(name):
                client = _Client(make(), make(), make())

                got = llm.ask_text(
                    client, system="s", prompt="p", retries=2, sleep=_Sleeper()
                )

                self.assertEqual(got, "")

    def test_logs_the_real_attempt_count_when_retries_are_exhausted(self):
        client = _Client(_status_error(500), _status_error(500), _status_error(500))

        with self.assertLogs("llm", level="WARNING") as logs:
            llm.ask(
                client,
                system="s",
                prompt="p",
                schema=Extraction,
                retries=2,
                sleep=_Sleeper(),
            )

        self.assertIn("3 attempts", logs.output[0])

    def test_treats_500_as_retryable_and_499_as_fatal(self):
        for status, want_calls in ((499, 1), (500, 3)):
            with self.subTest(status=status):
                client = _Client(*[_status_error(status) for _ in range(3)])

                llm.ask(
                    client,
                    system="s",
                    prompt="p",
                    schema=Extraction,
                    retries=2,
                    sleep=_Sleeper(),
                )

                self.assertEqual(len(client.messages.calls), want_calls)

    def test_zero_retries_makes_exactly_one_attempt(self):
        client = _Client(_status_error(503))
        sleeper = _Sleeper()

        got = llm.ask(
            client, system="s", prompt="p", schema=Extraction, retries=0, sleep=sleeper
        )

        self.assertIsNone(got)
        self.assertEqual(len(client.messages.calls), 1)
        self.assertEqual(sleeper.delays, [])

    def test_ask_text_does_not_retry_a_non_429_client_error(self):
        client = _Client(_status_error(400))
        sleeper = _Sleeper()

        llm.ask_text(client, system="s", prompt="p", sleep=sleeper)

        self.assertEqual(len(client.messages.calls), 1)
        self.assertEqual(sleeper.delays, [])


class RetryAfterTest(unittest.TestCase):
    def test_falls_back_to_backoff_for_an_unusable_header(self):
        for raw in ("-5", "inf", "nan", "", "0", "later", "1e400"):
            with self.subTest(raw=raw):
                client = _Client(
                    _status_error(429, headers={"retry-after": raw}),
                    _message(parsed_output=Extraction(title="a", score=1)),
                )
                sleeper = _Sleeper()

                llm.ask(
                    client, system="s", prompt="p", schema=Extraction, sleep=sleeper
                )

                self.assertEqual(sleeper.delays, [0.5])

    def test_honours_a_fractional_retry_after(self):
        client = _Client(
            _status_error(429, headers={"retry-after": "2.5"}),
            _message(parsed_output=Extraction(title="a", score=1)),
        )
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [2.5])

    def test_ignores_a_retry_after_on_a_non_retryable_status(self):
        client = _Client(_status_error(400, headers={"retry-after": "30"}))
        sleeper = _Sleeper()

        llm.ask(client, system="s", prompt="p", schema=Extraction, sleep=sleeper)

        self.assertEqual(sleeper.delays, [])
        self.assertEqual(len(client.messages.calls), 1)


class UsageTest(unittest.TestCase):
    def test_counts_tokens_and_calls_of_a_successful_ask(self):
        client = _Client(
            _message(
                parsed_output=Extraction(title="a", score=1),
                input_tokens=120,
                output_tokens=40,
            )
        )
        tracker = llm.UsageTracker()

        llm.ask(client, system="s", prompt="p", schema=Extraction, usage=tracker)

        self.assertEqual(tracker.total, llm.Usage(120, 40, 1))

    def test_counts_every_attempt_including_failed_retries(self):
        client = _Client(
            _status_error(500),
            _status_error(500),
            _message(
                parsed_output=Extraction(title="a", score=1),
                input_tokens=7,
                output_tokens=3,
            ),
        )
        tracker = llm.UsageTracker()

        llm.ask(
            client,
            system="s",
            prompt="p",
            schema=Extraction,
            usage=tracker,
            sleep=_Sleeper(),
        )

        self.assertEqual(tracker.total, llm.Usage(7, 3, 3))

    def test_accumulates_across_separate_asks(self):
        tracker = llm.UsageTracker()

        for _ in range(2):
            client = _Client(
                _message(
                    parsed_output=Extraction(title="a", score=1),
                    input_tokens=10,
                    output_tokens=2,
                )
            )
            llm.ask(client, system="s", prompt="p", schema=Extraction, usage=tracker)

        self.assertEqual(tracker.total, llm.Usage(20, 4, 2))

    def test_starts_empty(self):
        self.assertEqual(llm.UsageTracker().total, llm.Usage(0, 0, 0))

    def test_usage_snapshot_is_frozen(self):
        total = llm.UsageTracker().total

        with self.assertRaises(dataclasses.FrozenInstanceError):
            total.calls = 99


class AskTextTest(unittest.TestCase):
    def test_returns_first_text_block(self):
        client = _Client(_message(content=[_block(text="hello")]))

        got = llm.ask_text(client, system="s", prompt="p")

        self.assertEqual(got, "hello")

    def test_defaults_to_opus(self):
        client = _Client(_message(content=[_block(text="hello")]))

        llm.ask_text(client, system="s", prompt="p")

        sent = client.messages.calls[0]
        self.assertEqual(sent["model"], llm.OPUS)
        self.assertEqual(sent["max_tokens"], 1024)
        self.assertNotIn("output_format", sent)

    def test_returns_empty_string_on_failure(self):
        client = _Client(_status_error(400))

        got = llm.ask_text(client, system="s", prompt="p", sleep=_Sleeper())

        self.assertEqual(got, "")

    def test_retries_then_returns_empty_string(self):
        client = _Client(_status_error(500), _status_error(500), _status_error(500))
        sleeper = _Sleeper()

        got = llm.ask_text(client, system="s", prompt="p", retries=2, sleep=sleeper)

        self.assertEqual(got, "")
        self.assertEqual(len(client.messages.calls), 3)

    def test_defaults_to_two_retries(self):
        client = _Client(_status_error(500), _status_error(500), _status_error(500))
        sleeper = _Sleeper()

        got = llm.ask_text(client, system="s", prompt="p", sleep=sleeper)

        self.assertEqual(got, "")
        self.assertEqual(len(client.messages.calls), 3)
        self.assertEqual(sleeper.delays, [0.5, 1.0])

    def test_returns_empty_string_for_an_empty_content_list(self):
        client = _Client(_message(content=[]))

        got = llm.ask_text(client, system="s", prompt="p")

        self.assertEqual(got, "")

    def test_skips_a_leading_non_text_block(self):
        client = _Client(_message(content=[_block(), _block(text="prose")]))

        got = llm.ask_text(client, system="s", prompt="p")

        self.assertEqual(got, "prose")

    def test_records_usage(self):
        client = _Client(
            _message(content=[_block(text="hi")], input_tokens=4, output_tokens=1)
        )
        tracker = llm.UsageTracker()

        llm.ask_text(client, system="s", prompt="p", usage=tracker)

        self.assertEqual(tracker.total, llm.Usage(4, 1, 1))


class FirstTextTest(unittest.TestCase):
    def test_empty_content_list_yields_empty_string(self):
        self.assertEqual(llm.first_text(_message(content=[])), "")

    def test_skips_leading_non_text_block(self):
        msg = _message(content=[_block(), _block(text="second")])

        self.assertEqual(llm.first_text(msg), "second")

    def test_skips_block_whose_text_is_not_a_string(self):
        odd = _block()
        odd.text = {"partial_json": "{"}
        msg = _message(content=[odd, _block(text="real")])

        self.assertEqual(llm.first_text(msg), "real")

    def test_returns_empty_string_when_no_block_has_text(self):
        self.assertEqual(llm.first_text(_message(content=[_block()])), "")


class BuildClientTest(unittest.TestCase):
    def test_builds_a_client_with_the_given_timeout(self):
        client = llm.build_client("sk-test", timeout_s=7.0)

        self.assertTrue(isinstance(client, anthropic.Anthropic))
        self.assertEqual(client.timeout.read, 7.0)
        self.assertEqual(client.timeout.connect, 10.0)

    def test_defaults_to_a_two_minute_request_timeout(self):
        client = llm.build_client("sk-test")

        self.assertEqual(client.timeout.read, 120.0)
        self.assertEqual(client.timeout.connect, 10.0)

    def test_rejects_a_missing_api_key(self):
        with self.assertRaises(llm.LLMError):
            llm.build_client("")


if __name__ == "__main__":
    unittest.main()


class ModelSelectionTest(unittest.TestCase):
    """The dual split is a decision in PLAN.md section 2; it must be configurable."""

    def test_the_defaults_are_the_documented_split(self):
        self.assertEqual(llm.fast_model({}), llm.SONNET)
        self.assertEqual(llm.deep_model({}), llm.OPUS)

    def test_each_model_is_configured_separately(self):
        cfg = {"anthropic": {"model": "fast-1", "reasoning_model": "deep-1"}}

        self.assertEqual(llm.fast_model(cfg), "fast-1")
        self.assertEqual(llm.deep_model(cfg), "deep-1")

    def test_configuring_one_does_not_change_the_other(self):
        cfg = {"anthropic": {"model": "fast-1"}}

        self.assertEqual(llm.fast_model(cfg), "fast-1")
        self.assertEqual(llm.deep_model(cfg), llm.OPUS)

    def test_a_blank_or_absent_section_falls_back(self):
        for cfg in ({}, {"anthropic": {}}, {"anthropic": None}):
            with self.subTest(cfg=cfg):
                self.assertEqual(llm.fast_model(cfg), llm.SONNET)
                self.assertEqual(llm.deep_model(cfg), llm.OPUS)

    def test_an_empty_string_is_not_a_model(self):
        cfg = {"anthropic": {"model": "", "reasoning_model": "   "}}

        self.assertEqual(llm.fast_model(cfg), llm.SONNET)
        self.assertEqual(llm.deep_model(cfg), llm.OPUS)
