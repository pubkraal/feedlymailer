"""Article-centric LLM stages: relevance scoring, summaries, intro and action items.

Every prompt runs through `llm.ask` (structured output validated against a pydantic
schema) or `llm.ask_text` (prose), so a failed or unparseable call degrades to an
empty result for that batch instead of crashing the run.
"""

import logging

import anthropic
from pydantic import BaseModel

import llm

log = logging.getLogger(__name__)

NO_SUMMARY = "No summary available."

_DEFAULT_MAX_RELEVANT = 5
_INTRO_MAX_TOKENS = 256

RELEVANCE_SYSTEM = """You are a research assistant filtering news articles for a specific reader.
The reader's interests, preferences, and example articles they liked/disliked are described below.
For each article, decide if it is relevant and worth reading.
Return at most {max_relevant} articles marked as relevant — pick only the best.

When writing the reason for relevant articles, be specific about WHY this article matters to this
particular reader — connect it to their stated interests, role, or priorities. Do not write generic
reasons like "this is relevant to your interests"."""

SUMMARY_SYSTEM = """You are a concise technical analyst. For each article provided, write a 3–5 sentence
summary that captures: what happened, why it matters, and any action or implication for the reader."""

INTRO_SYSTEM = """You write short, punchy introductions for a daily news digest email.
Given a list of article titles and summaries, write 1–2 sentences that highlight the most
important takeaways for the reader. Adjust your tone to match the news:
- If the news is alarming or involves breaches/threats, be direct and urgent.
- If the news is mostly positive (new tools, regulations progressing), be upbeat and encouraging.
- If it's mixed, strike a balanced tone.
Return ONLY the intro text — no quotes, no labels."""

ACTIONS_SYSTEM = """You are a security advisor generating actionable recommendations from today's news.
Review ALL articles below — both the selected digest articles and the remaining articles.
Generate 3–5 practical, specific security actions the reader should take today based on the news.

Each action MUST be concise — one sentence, maximum 140 characters. Think headline-length.

For each action:
- If the action is based on a NON-SELECTED article (from the "Remaining articles" section),
  include the article's URL and title so the reader can follow up.
- If the action is based on a selected digest article, set source_url and source_title to null
  (the reader already has it in the main digest)."""


class RelevanceItem(BaseModel):
    """One article's relevance verdict, with the reason it matters to this reader."""

    id: str
    relevant: bool
    reason: str


class RelevanceScores(BaseModel):
    """Relevance verdicts for a batch of articles."""

    scores: list[RelevanceItem]


class SummaryItem(BaseModel):
    """One article's summary."""

    id: str
    summary: str


class Summaries(BaseModel):
    """Summaries for a batch of articles."""

    summaries: list[SummaryItem]


class ActionItem(BaseModel):
    """One recommended action, optionally pointing at the article behind it."""

    action: str
    source_url: str | None
    source_title: str | None


class ActionItems(BaseModel):
    """The actions drawn from today's articles."""

    action_items: list[ActionItem]


def score_relevance(
    client: anthropic.Anthropic,
    cfg: dict,
    articles: list[dict],
    *,
    model: str = llm.SONNET,
    usage: llm.UsageTracker | None = None,
) -> tuple[list[dict], list[dict]]:
    """Split articles into (relevant, non_relevant), batched by category.

    Every article appears in exactly one list, enriched with a `reason` key
    ("" when the model returned no score for it). A batch whose call failed
    contributes nothing to either list.

    The configured cap reaches the model as prompt guidance only: truncating
    here would hand the caller an arbitrary subset and let it record the
    surplus as rejected, so the cap is the caller's own recency-ordered call.
    """
    context_parts = _build_relevance_context(cfg)
    max_relevant = cfg.get("feeds", {}).get(
        "max_relevant_per_category", _DEFAULT_MAX_RELEVANT
    )

    all_relevant: list[dict] = []
    all_non_relevant: list[dict] = []
    for category, batch in _group_by_category(articles).items():
        log.info("Scoring %d articles in category '%s'", len(batch), category)
        relevant, non_relevant = _score_batch(
            client,
            context_parts,
            batch,
            category,
            max_relevant=max_relevant,
            model=model,
            usage=usage,
        )
        all_relevant.extend(relevant)
        all_non_relevant.extend(non_relevant)

    return all_relevant, all_non_relevant


def summarize_articles(
    client: anthropic.Anthropic,
    articles: list[dict],
    *,
    model: str = llm.SONNET,
    usage: llm.UsageTracker | None = None,
) -> list[dict]:
    """Return every article with a `summary` key, batched by category."""
    summaries: dict[str, str] = {}
    for category, batch in _group_by_category(articles).items():
        log.info("Summarizing %d articles in category '%s'", len(batch), category)
        summaries.update(
            _summarize_batch(client, batch, category, model=model, usage=usage)
        )

    return [{**a, "summary": summaries.get(a["id"], NO_SUMMARY)} for a in articles]


def generate_intro(
    client: anthropic.Anthropic,
    articles: list[dict],
    *,
    model: str = llm.SONNET,
    usage: llm.UsageTracker | None = None,
) -> str:
    """Return a short intro for the digest email, or "" if the call failed."""
    article_list = "\n".join(
        f'- [{a["category"]}] {a["title"]}: {a.get("summary", "")[:200]}'
        for a in articles
    )

    log.debug("Intro prompt:\n%s", article_list)

    text = llm.ask_text(
        client,
        system=INTRO_SYSTEM,
        prompt=article_list,
        model=model,
        max_tokens=_INTRO_MAX_TOKENS,
        usage=usage,
    ).strip()

    log.debug("Intro response:\n%s", text)

    return text


def generate_actions_and_briefs(
    client: anthropic.Anthropic,
    relevant: list[dict],
    non_relevant: list[dict],
    *,
    model: str = llm.SONNET,
    usage: llm.UsageTracker | None = None,
) -> list[dict]:
    """Return action-item dicts (action / source_url / source_title) drawn from all articles.

    A citation the model invented is stripped back to a bare action: the email
    renders source_url as a live link, and a link to an article that was never
    in the prompt is worse than no link at all.
    """
    prompt = (
        f"Selected digest articles:\n{_action_lines(relevant)}\n\n"
        f"Remaining articles:\n{_action_lines(non_relevant)}"
    )

    log.debug("Actions prompt:\n%s", prompt)

    result = llm.ask(
        client,
        system=ACTIONS_SYSTEM,
        prompt=prompt,
        schema=ActionItems,
        model=model,
        usage=usage,
    )
    if result is None:
        log.warning("No action items generated")

        return []

    log.debug("Actions response:\n%s", result.action_items)

    return _cited(result.action_items, {a["url"] for a in [*relevant, *non_relevant]})


def _cited(items: list[ActionItem], known_urls: set[str]) -> list[dict]:
    validated: list[dict] = []
    for item in items:
        data = item.model_dump()
        if data["source_url"] not in known_urls:
            data["source_url"] = None
            data["source_title"] = None

        validated.append(data)

    return validated


def _group_by_category(articles: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = {}
    for a in articles:
        groups.setdefault(a.get("category", "Uncategorized"), []).append(a)

    return groups


def _build_relevance_context(cfg: dict) -> list[str]:
    prefs = cfg.get("preferences", {})
    parts = [f"Reader interests:\n{cfg['interests']}"]

    if prefs.get("positive_examples"):
        parts.append(
            "Examples of articles this reader LIKED:\n"
            + "\n".join(f"- {ex}" for ex in prefs["positive_examples"])
        )
    if prefs.get("negative_examples"):
        parts.append(
            "Examples of articles this reader DID NOT like:\n"
            + "\n".join(f"- {ex}" for ex in prefs["negative_examples"])
        )
    if prefs.get("high_priority_topics"):
        parts.append(
            "High-priority topics (always include if relevant):\n"
            + "\n".join(f"- {t}" for t in prefs["high_priority_topics"])
        )
    if prefs.get("low_priority_topics"):
        parts.append(
            "Low-priority topics (include only if exceptionally insightful):\n"
            + "\n".join(f"- {t}" for t in prefs["low_priority_topics"])
        )

    return parts


def _score_batch(
    client: anthropic.Anthropic,
    context_parts: list[str],
    articles: list[dict],
    category: str,
    *,
    max_relevant: int,
    model: str,
    usage: llm.UsageTracker | None,
) -> tuple[list[dict], list[dict]]:
    article_list = "\n".join(
        f'- id={a["id"]!r} source={a["source"]!r} title={a["title"]!r} snippet={a["snippet"][:300]!r}'
        for a in articles
    )
    prompt = "\n\n".join([*context_parts, f"Articles to evaluate:\n{article_list}"])

    log.debug("Relevance prompt [%s]:\n%s", category, prompt)

    result = llm.ask(
        client,
        system=RELEVANCE_SYSTEM.format(max_relevant=max_relevant),
        prompt=prompt,
        schema=RelevanceScores,
        model=model,
        usage=usage,
    )
    if result is None:
        log.warning("No relevance scores for category '%s'", category)

        return [], []

    log.debug("Relevance response [%s]:\n%s", category, result.scores)

    verdicts: dict[str, RelevanceItem] = {}
    for score in result.scores:
        verdicts.setdefault(score.id, score)

    relevant: list[dict] = []
    non_relevant: list[dict] = []
    for a in articles:
        verdict = verdicts.get(a["id"])
        if verdict is None:
            non_relevant.append({**a, "reason": ""})

            continue

        enriched = {**a, "reason": verdict.reason}
        if verdict.relevant:
            relevant.append(enriched)

            continue

        non_relevant.append(enriched)

    return relevant, non_relevant


def _summarize_batch(
    client: anthropic.Anthropic,
    articles: list[dict],
    category: str,
    *,
    model: str,
    usage: llm.UsageTracker | None,
) -> dict[str, str]:
    prompt = "\n\n".join(
        f'id={a["id"]!r}\ntitle: {a["title"]}\nsource: {a["source"]}\ncontent: {a["snippet"]}'
        for a in articles
    )

    log.debug("Summary prompt [%s]:\n%s", category, prompt)

    result = llm.ask(
        client,
        system=SUMMARY_SYSTEM,
        prompt=prompt,
        schema=Summaries,
        model=model,
        usage=usage,
    )
    if result is None:
        log.warning("No summaries for category '%s'", category)

        return {}

    log.debug("Summary response [%s]:\n%s", category, result.summaries)

    known = {a["id"] for a in articles}

    return {
        s.id: s.summary for s in result.summaries if s.id in known and s.summary.strip()
    }


def _action_lines(articles: list[dict]) -> str:
    return "\n".join(
        f'- title={a["title"]!r} url={a["url"]!r} snippet={a.get("snippet", "")[:200]!r}'
        for a in articles
    )
