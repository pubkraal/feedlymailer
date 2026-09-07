import socket
import unittest

import anthropic
import httpx
from pydantic import ValidationError

import llm
import relevance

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


_ROUTE_HEADS = {
    "relevance": relevance.RELEVANCE_SYSTEM.split("\n", 1)[0],
    "summary": relevance.SUMMARY_SYSTEM.split("\n", 1)[0],
    "intro": relevance.INTRO_SYSTEM.split("\n", 1)[0],
    "actions": relevance.ACTIONS_SYSTEM.split("\n", 1)[0],
}


def _route_of(system: str) -> str:
    head = system.split("\n", 1)[0]
    for route, known in _ROUTE_HEADS.items():
        if head == known:
            return route

    raise AssertionError(f"unroutable system prompt: {head!r}")


class _Usage:
    def __init__(self, input_tokens, output_tokens):
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens


class _ParsedMessage:
    def __init__(self, parsed_output, input_tokens=10, output_tokens=5):
        self.parsed_output = parsed_output
        self.usage = _Usage(input_tokens, output_tokens)


class _Block:
    def __init__(self, text):
        self.text = text


class _TextMessage:
    def __init__(self, text, input_tokens=10, output_tokens=5):
        self.content = [] if text is None else [_Block(text)]
        self.usage = _Usage(input_tokens, output_tokens)


class _FakeMessages:
    def __init__(self, client):
        self._client = client

    def parse(self, **kwargs):
        return self._client.respond(kwargs)

    def create(self, **kwargs):
        return self._client.respond(kwargs)


class _FakeClient:
    """Fake Anthropic client keyed by which system prompt the call carried.

    A route with no canned response is a test failure, so "the summary call was
    never made" is assertable both by omitting the route and by calls_for().
    """

    def __init__(self, **routes):
        self.routes = routes
        self.calls = []
        self.messages = _FakeMessages(self)

    def respond(self, kwargs):
        route = _route_of(kwargs["system"])
        self.calls.append((route, kwargs))
        if route not in self.routes:
            raise AssertionError(f"unexpected {route} call")

        outcome = self.routes[route]
        if isinstance(outcome, list):
            if not outcome:
                raise AssertionError(f"more {route} calls than canned responses")
            outcome = outcome.pop(0)

        if isinstance(outcome, BaseException):
            raise outcome

        return outcome

    def calls_for(self, route):
        return [kwargs for name, kwargs in self.calls if name == route]


def _api_error(status: int = 400):
    request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    response = httpx.Response(status, request=request)

    return anthropic.APIStatusError("boom", response=response, body=None)


def _schema_violation():
    """A real pydantic ValidationError, as messages.parse raises for invalid output."""
    try:
        relevance.RelevanceItem.model_validate({"id": "a1", "relevant": True})
    except ValidationError as exc:
        return exc


def _article(**over):
    article = {
        "id": "a1",
        "title": "Breach at Acme",
        "url": "https://example.test/1",
        "source": "Example",
        "category": "Security",
        "snippet": "something happened",
    }
    article.update(over)

    return article


def _scores(*items):
    return _ParsedMessage(
        relevance.RelevanceScores(
            scores=[
                relevance.RelevanceItem(id=i, relevant=r, reason=reason)
                for i, r, reason in items
            ]
        )
    )


def _summaries(*items):
    return _ParsedMessage(
        relevance.Summaries(
            summaries=[relevance.SummaryItem(id=i, summary=s) for i, s in items]
        )
    )


def _actions(*items):
    return _ParsedMessage(
        relevance.ActionItems(
            action_items=[
                relevance.ActionItem(action=a, source_url=u, source_title=t)
                for a, u, t in items
            ]
        )
    )


class ScoreRelevanceTest(unittest.TestCase):
    def test_splits_articles_and_attaches_reasons(self):
        client = _FakeClient(
            relevance=_scores(
                ("a1", True, "hits your CVE beat"), ("a2", False, "marketing")
            )
        )
        articles = [_article(), _article(id="a2", title="Vendor blog")]

        rel, non_rel = relevance.score_relevance(
            client, {"interests": "security"}, articles
        )

        self.assertEqual([a["id"] for a in rel], ["a1"])
        self.assertEqual([a["id"] for a in non_rel], ["a2"])
        self.assertEqual(rel[0]["reason"], "hits your CVE beat")
        self.assertEqual(non_rel[0]["reason"], "marketing")
        self.assertEqual(rel[0]["title"], "Breach at Acme")
        self.assertEqual(client.calls_for("summary"), [])

    def test_the_cap_is_prompt_guidance_not_a_post_hoc_truncation(self):
        client = _FakeClient(
            relevance=_scores(
                ("a1", True, "r1"), ("a2", True, "r2"), ("a3", True, "r3")
            )
        )
        articles = [_article(), _article(id="a2"), _article(id="a3")]
        cfg = {"interests": "security", "feeds": {"max_relevant_per_category": 2}}

        rel, non_rel = relevance.score_relevance(client, cfg, articles)

        self.assertEqual([a["id"] for a in rel], ["a1", "a2", "a3"])
        self.assertEqual(non_rel, [])

    def test_a_surplus_article_is_never_reported_as_not_relevant(self):
        client = _FakeClient(
            relevance=_scores(("a1", True, "keeper"), ("a2", True, "also a keeper"))
        )
        articles = [_article(), _article(id="a2")]
        cfg = {"interests": "security", "feeds": {"max_relevant_per_category": 1}}

        _, non_rel = relevance.score_relevance(client, cfg, articles)

        self.assertEqual(non_rel, [])

    def test_duplicate_scores_take_the_first_verdict_and_its_reason(self):
        client = _FakeClient(
            relevance=_scores(
                ("a1", True, "hits your CVE beat"),
                ("a1", False, "vendor marketing, skip"),
            )
        )

        rel, non_rel = relevance.score_relevance(
            client, {"interests": "x"}, [_article()]
        )

        self.assertEqual([a["id"] for a in rel], ["a1"])
        self.assertEqual(rel[0]["reason"], "hits your CVE beat")
        self.assertEqual(non_rel, [])

    def test_a_duplicate_cannot_promote_a_rejected_article(self):
        client = _FakeClient(
            relevance=_scores(
                ("a1", False, "vendor marketing, skip"),
                ("a1", True, "hits your CVE beat"),
            )
        )

        rel, non_rel = relevance.score_relevance(
            client, {"interests": "x"}, [_article()]
        )

        self.assertEqual(rel, [])
        self.assertEqual([a["id"] for a in non_rel], ["a1"])
        self.assertEqual(non_rel[0]["reason"], "vendor marketing, skip")

    def test_configured_cap_reaches_the_prompt(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))
        cfg = {"interests": "security", "feeds": {"max_relevant_per_category": 3}}

        relevance.score_relevance(client, cfg, [_article()])

        self.assertIn("at most 3 articles", client.calls_for("relevance")[0]["system"])

    def test_cap_defaults_to_five(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))

        relevance.score_relevance(client, {"interests": "security"}, [_article()])

        self.assertIn("at most 5 articles", client.calls_for("relevance")[0]["system"])

    def test_score_for_unknown_id_is_ignored(self):
        client = _FakeClient(
            relevance=_scores(("ghost", True, "not ours"), ("a1", True, "yours"))
        )

        rel, non_rel = relevance.score_relevance(
            client, {"interests": "x"}, [_article()]
        )

        self.assertEqual([a["id"] for a in rel], ["a1"])
        self.assertEqual(non_rel, [])

    def test_article_the_model_omitted_lands_in_non_relevant_without_reason(self):
        client = _FakeClient(relevance=_scores(("a1", True, "yours")))
        articles = [_article(), _article(id="a2")]

        rel, non_rel = relevance.score_relevance(client, {"interests": "x"}, articles)

        self.assertEqual([a["id"] for a in rel], ["a1"])
        self.assertEqual([a["id"] for a in non_rel], ["a2"])
        self.assertEqual(non_rel[0]["reason"], "")

    def test_one_call_per_category_in_insertion_order(self):
        client = _FakeClient(
            relevance=[_scores(("a1", True, "r1")), _scores(("a2", True, "r2"))]
        )
        articles = [
            _article(),
            _article(id="a2", category="Privacy"),
            _article(id="a3", category="Security"),
        ]

        rel, non_rel = relevance.score_relevance(client, {"interests": "x"}, articles)

        calls = client.calls_for("relevance")
        self.assertEqual(len(calls), 2)
        self.assertIn("'a3'", calls[0]["messages"][0]["content"])
        self.assertNotIn("'a3'", calls[1]["messages"][0]["content"])
        self.assertEqual([a["id"] for a in rel], ["a1", "a2"])
        self.assertEqual([a["id"] for a in non_rel], ["a3"])

    def test_uncategorised_articles_are_batched_together(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))
        articles = [
            {"id": "a1", "title": "T", "url": "u", "source": "S", "snippet": "s"}
        ]

        rel, _ = relevance.score_relevance(client, {"interests": "x"}, articles)

        self.assertEqual(len(client.calls_for("relevance")), 1)
        self.assertEqual([a["id"] for a in rel], ["a1"])

    def test_api_failure_drops_only_that_batch(self):
        client = _FakeClient(relevance=[_api_error(), _scores(("a2", True, "r2"))])
        articles = [_article(), _article(id="a2", category="Privacy")]

        rel, non_rel = relevance.score_relevance(client, {"interests": "x"}, articles)

        self.assertEqual([a["id"] for a in rel], ["a2"])
        self.assertEqual(non_rel, [])

    def test_unparseable_response_drops_the_batch(self):
        client = _FakeClient(relevance=_ParsedMessage(None))

        rel, non_rel = relevance.score_relevance(
            client, {"interests": "x"}, [_article()]
        )

        self.assertEqual((rel, non_rel), ([], []))

    def test_preference_blocks_are_included_when_present(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))
        cfg = {
            "interests": "supply chain security",
            "preferences": {
                "positive_examples": ["deep CVE writeups"],
                "negative_examples": ["vendor puff pieces"],
                "high_priority_topics": ["ransomware"],
                "low_priority_topics": ["crypto prices"],
            },
        }

        relevance.score_relevance(client, cfg, [_article()])

        prompt = client.calls_for("relevance")[0]["messages"][0]["content"]
        self.assertIn("Reader interests:\nsupply chain security", prompt)
        self.assertIn(
            "Examples of articles this reader LIKED:\n- deep CVE writeups", prompt
        )
        self.assertIn(
            "Examples of articles this reader DID NOT like:\n- vendor puff pieces",
            prompt,
        )
        self.assertIn(
            "High-priority topics (always include if relevant):\n- ransomware", prompt
        )
        self.assertIn(
            "Low-priority topics (include only if exceptionally insightful):\n- crypto prices",
            prompt,
        )

    def test_absent_preferences_leave_only_interests(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))

        relevance.score_relevance(client, {"interests": "security"}, [_article()])

        prompt = client.calls_for("relevance")[0]["messages"][0]["content"]
        self.assertIn("Reader interests:\nsecurity", prompt)
        self.assertNotIn("LIKED", prompt)
        self.assertNotIn("DID NOT like", prompt)
        self.assertNotIn("High-priority topics", prompt)
        self.assertNotIn("Low-priority topics", prompt)

    def test_empty_preference_lists_add_no_blocks(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))
        cfg = {
            "interests": "security",
            "preferences": {
                "positive_examples": [],
                "negative_examples": [],
                "high_priority_topics": [],
                "low_priority_topics": [],
            },
        }

        relevance.score_relevance(client, cfg, [_article()])

        self.assertNotIn(
            "LIKED", client.calls_for("relevance")[0]["messages"][0]["content"]
        )

    def test_usage_accumulates_across_batches(self):
        client = _FakeClient(
            relevance=[
                _ParsedMessage(
                    relevance.RelevanceScores(scores=[]),
                    input_tokens=100,
                    output_tokens=7,
                ),
                _ParsedMessage(
                    relevance.RelevanceScores(scores=[]),
                    input_tokens=50,
                    output_tokens=3,
                ),
            ]
        )
        usage = llm.UsageTracker()
        articles = [_article(), _article(id="a2", category="Privacy")]

        relevance.score_relevance(client, {"interests": "x"}, articles, usage=usage)

        self.assertEqual(usage.total.calls, 2)
        self.assertEqual(usage.total.input_tokens, 150)
        self.assertEqual(usage.total.output_tokens, 10)

    def test_long_snippets_are_truncated_in_the_prompt(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))

        relevance.score_relevance(
            client, {"interests": "x"}, [_article(snippet="s" * 400)]
        )

        prompt = client.calls_for("relevance")[0]["messages"][0]["content"]
        self.assertIn("s" * 300, prompt)
        self.assertNotIn("s" * 301, prompt)

    def test_model_is_passed_through(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))

        relevance.score_relevance(
            client, {"interests": "x"}, [_article()], model=llm.OPUS
        )

        self.assertEqual(client.calls_for("relevance")[0]["model"], llm.OPUS)

    def test_default_model_is_sonnet(self):
        client = _FakeClient(relevance=_scores(("a1", True, "r")))

        relevance.score_relevance(client, {"interests": "x"}, [_article()])

        self.assertEqual(client.calls_for("relevance")[0]["model"], llm.SONNET)


class SchemaViolationTest(unittest.TestCase):
    """A 200 whose output breaks the schema must cost only its own batch."""

    def test_relevance_keeps_the_categories_that_answered_properly(self):
        client = _FakeClient(
            relevance=[_schema_violation(), _scores(("a2", True, "r2"))]
        )
        articles = [_article(), _article(id="a2", category="Privacy")]

        rel, non_rel = relevance.score_relevance(client, {"interests": "x"}, articles)

        self.assertEqual([a["id"] for a in rel], ["a2"])
        self.assertEqual(non_rel, [])

    def test_summaries_keep_the_categories_that_answered_properly(self):
        client = _FakeClient(summary=[_schema_violation(), _summaries(("a2", "two"))])
        articles = [_article(), _article(id="a2", category="Privacy")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual([a["summary"] for a in got], [relevance.NO_SUMMARY, "two"])

    def test_actions_degrade_to_an_empty_list(self):
        client = _FakeClient(actions=_schema_violation())

        self.assertEqual(
            relevance.generate_actions_and_briefs(client, [_article()], []), []
        )


class SummarizeArticlesTest(unittest.TestCase):
    def test_attaches_summaries(self):
        client = _FakeClient(
            summary=_summaries(("a1", "It broke."), ("a2", "It was fixed."))
        )
        articles = [_article(), _article(id="a2")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual([a["summary"] for a in got], ["It broke.", "It was fixed."])
        self.assertEqual([a["id"] for a in got], ["a1", "a2"])

    def test_missing_summary_falls_back(self):
        client = _FakeClient(summary=_summaries(("a1", "It broke.")))
        articles = [_article(), _article(id="a2")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual(got[1]["summary"], relevance.NO_SUMMARY)

    def test_an_empty_summary_falls_back(self):
        client = _FakeClient(summary=_summaries(("a1", "")))

        got = relevance.summarize_articles(client, [_article()])

        self.assertEqual(got[0]["summary"], relevance.NO_SUMMARY)

    def test_a_whitespace_only_summary_falls_back(self):
        client = _FakeClient(summary=_summaries(("a1", "   \n ")))

        got = relevance.summarize_articles(client, [_article()])

        self.assertEqual(got[0]["summary"], relevance.NO_SUMMARY)

    def test_summary_for_unknown_id_is_ignored(self):
        client = _FakeClient(summary=_summaries(("ghost", "not ours")))

        got = relevance.summarize_articles(client, [_article()])

        self.assertEqual(got[0]["summary"], relevance.NO_SUMMARY)

    def test_a_summary_for_another_categorys_article_does_not_leak(self):
        client = _FakeClient(
            summary=[
                _summaries(("a1", "real one"), ("a2", "hallucinated elsewhere")),
                _ParsedMessage(None),
            ]
        )
        articles = [_article(), _article(id="a2", category="Privacy")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual(
            [a["summary"] for a in got], ["real one", relevance.NO_SUMMARY]
        )

    def test_one_call_per_category(self):
        client = _FakeClient(
            summary=[_summaries(("a1", "one")), _summaries(("a2", "two"))]
        )
        articles = [_article(), _article(id="a2", category="Privacy")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual(len(client.calls_for("summary")), 2)
        self.assertEqual([a["summary"] for a in got], ["one", "two"])

    def test_api_failure_falls_back_for_that_batch(self):
        client = _FakeClient(summary=[_api_error(), _summaries(("a2", "two"))])
        articles = [_article(), _article(id="a2", category="Privacy")]

        got = relevance.summarize_articles(client, articles)

        self.assertEqual([a["summary"] for a in got], [relevance.NO_SUMMARY, "two"])

    def test_unparseable_response_falls_back(self):
        client = _FakeClient(summary=_ParsedMessage(None))

        got = relevance.summarize_articles(client, [_article()])

        self.assertEqual(got[0]["summary"], relevance.NO_SUMMARY)

    def test_usage_and_model_are_passed_through(self):
        client = _FakeClient(summary=_summaries(("a1", "one")))
        usage = llm.UsageTracker()

        relevance.summarize_articles(client, [_article()], model=llm.OPUS, usage=usage)

        self.assertEqual(client.calls_for("summary")[0]["model"], llm.OPUS)
        self.assertEqual(usage.total.calls, 1)


class GenerateIntroTest(unittest.TestCase):
    def test_returns_stripped_text(self):
        client = _FakeClient(intro=_TextMessage("  Two breaches today.\n"))

        got = relevance.generate_intro(client, [_article(summary="It broke.")])

        self.assertEqual(got, "Two breaches today.")

    def test_prompt_lists_category_title_and_summary(self):
        client = _FakeClient(intro=_TextMessage("x"))

        relevance.generate_intro(client, [_article(summary="It broke.")])

        call = client.calls_for("intro")[0]
        self.assertEqual(
            call["messages"][0]["content"], "- [Security] Breach at Acme: It broke."
        )
        self.assertEqual(call["max_tokens"], 256)
        self.assertEqual(call["model"], llm.SONNET)

    def test_long_summaries_are_truncated_in_the_prompt(self):
        client = _FakeClient(intro=_TextMessage("x"))

        relevance.generate_intro(client, [_article(summary="s" * 400)])

        prompt = client.calls_for("intro")[0]["messages"][0]["content"]
        self.assertIn("s" * 200, prompt)
        self.assertNotIn("s" * 201, prompt)

    def test_api_failure_returns_empty_string(self):
        client = _FakeClient(intro=_api_error())

        self.assertEqual(relevance.generate_intro(client, [_article(summary="s")]), "")

    def test_empty_content_returns_empty_string(self):
        client = _FakeClient(intro=_TextMessage(None))

        self.assertEqual(relevance.generate_intro(client, [_article(summary="s")]), "")

    def test_usage_and_model_are_passed_through(self):
        client = _FakeClient(intro=_TextMessage("x"))
        usage = llm.UsageTracker()

        relevance.generate_intro(
            client, [_article(summary="s")], model=llm.OPUS, usage=usage
        )

        self.assertEqual(client.calls_for("intro")[0]["model"], llm.OPUS)
        self.assertEqual(usage.total.calls, 1)


class GenerateActionsTest(unittest.TestCase):
    def test_returns_plain_dicts(self):
        client = _FakeClient(
            actions=_actions(
                ("Patch Acme now", None, None),
                ("Rotate keys", "https://example.test/2", "Key leak"),
            )
        )

        got = relevance.generate_actions_and_briefs(
            client, [_article()], [_article(id="a2", url="https://example.test/2")]
        )

        self.assertEqual(
            got,
            [
                {"action": "Patch Acme now", "source_url": None, "source_title": None},
                {
                    "action": "Rotate keys",
                    "source_url": "https://example.test/2",
                    "source_title": "Key leak",
                },
            ],
        )
        self.assertTrue(all(type(item) is dict for item in got))

    def test_an_action_citing_an_unknown_url_loses_its_link(self):
        client = _FakeClient(
            actions=_actions(
                ("Check the invented one", "https://example.test/nope", "Invented")
            )
        )

        got = relevance.generate_actions_and_briefs(client, [_article()], [])

        self.assertEqual(
            got,
            [
                {
                    "action": "Check the invented one",
                    "source_url": None,
                    "source_title": None,
                }
            ],
        )

    def test_an_action_citing_a_remaining_article_keeps_its_link(self):
        client = _FakeClient(
            actions=_actions(("Read it", "https://example.test/2", "Key leak"))
        )
        remaining = [_article(id="a2", url="https://example.test/2")]

        got = relevance.generate_actions_and_briefs(client, [_article()], remaining)

        self.assertEqual(got[0]["source_url"], "https://example.test/2")
        self.assertEqual(got[0]["source_title"], "Key leak")

    def test_prompt_separates_selected_from_remaining(self):
        client = _FakeClient(actions=_actions(("do it", None, None)))
        selected = [_article(title="Selected")]
        remaining = [_article(id="a2", title="Remaining")]

        relevance.generate_actions_and_briefs(client, selected, remaining)

        prompt = client.calls_for("actions")[0]["messages"][0]["content"]
        self.assertIn("Selected digest articles:\n- title='Selected'", prompt)
        self.assertIn("Remaining articles:\n- title='Remaining'", prompt)

    def test_article_without_snippet_is_still_listed(self):
        client = _FakeClient(actions=_actions(("do it", None, None)))
        bare = {"id": "a9", "title": "Bare", "url": "https://example.test/9"}

        relevance.generate_actions_and_briefs(client, [bare], [])

        self.assertIn(
            "snippet=''", client.calls_for("actions")[0]["messages"][0]["content"]
        )

    def test_long_snippets_are_truncated_in_the_prompt(self):
        client = _FakeClient(actions=_actions(("do it", None, None)))

        relevance.generate_actions_and_briefs(client, [_article(snippet="s" * 400)], [])

        prompt = client.calls_for("actions")[0]["messages"][0]["content"]
        self.assertIn("s" * 200, prompt)
        self.assertNotIn("s" * 201, prompt)

    def test_api_failure_returns_empty_list(self):
        client = _FakeClient(actions=_api_error())

        self.assertEqual(
            relevance.generate_actions_and_briefs(client, [_article()], []), []
        )

    def test_unparseable_response_returns_empty_list(self):
        client = _FakeClient(actions=_ParsedMessage(None))

        self.assertEqual(
            relevance.generate_actions_and_briefs(client, [_article()], []), []
        )

    def test_no_action_items_returns_empty_list(self):
        client = _FakeClient(
            actions=_ParsedMessage(relevance.ActionItems(action_items=[]))
        )

        self.assertEqual(
            relevance.generate_actions_and_briefs(client, [_article()], []), []
        )

    def test_usage_and_model_are_passed_through(self):
        client = _FakeClient(actions=_actions(("do it", None, None)))
        usage = llm.UsageTracker()

        relevance.generate_actions_and_briefs(
            client, [_article()], [], model=llm.OPUS, usage=usage
        )

        self.assertEqual(client.calls_for("actions")[0]["model"], llm.OPUS)
        self.assertEqual(usage.total.calls, 1)


class PromptTextTest(unittest.TestCase):
    def test_structured_prompts_do_not_ask_for_raw_json(self):
        for name, text in (
            ("relevance", relevance.RELEVANCE_SYSTEM),
            ("summary", relevance.SUMMARY_SYSTEM),
            ("actions", relevance.ACTIONS_SYSTEM),
        ):
            with self.subTest(prompt=name):
                self.assertNotIn("JSON", text)
                self.assertNotIn("markdown", text)

    def test_judgement_instructions_survive(self):
        self.assertIn(
            "be specific about WHY this article matters", relevance.RELEVANCE_SYSTEM
        )
        self.assertIn("3–5 sentence", relevance.SUMMARY_SYSTEM)
        self.assertIn("maximum 140 characters", relevance.ACTIONS_SYSTEM)
        self.assertIn(
            "set source_url and source_title to null", relevance.ACTIONS_SYSTEM
        )


if __name__ == "__main__":
    unittest.main()
