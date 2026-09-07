# feed_digest → actionable threat intelligence

Working plan for the `feat/threat-intelligence` branch. Status is current as of Phase 2
landing complete.

---

## 1. Why

The digest fetches RSS, asks Claude which articles are relevant, summarises each, invents 3–5
action items, and emails the result. It reports news. The product it should be is **threat
intelligence: what the reader must do.** News is only the source material.

Three structural properties caused every complaint:

- **Recurrence blindness.** `article["id"]` *was* the URL. One event produced fifteen articles from
  fifteen outlets; each was a distinct URL, so each survived dedup and each was summarised as
  though it were the first anyone had heard. `cleanup_old_seen(days=7)` then deleted the memory.
- **Salience inflation.** The intro prompt asked Claude to characterise the news with no baseline,
  and told it to be urgent about breaches. There is always a breach, so "busy week" was the only
  reachable answer.
- **Ungrounded actions.** Actions were generated from titles and 200-character snippets, with no
  memory of yesterday, no applicability test, and no lifecycle. The same advice recurred verbatim.

**Outcome:** actions are the product, events are the evidence trail. An article matters only if it
changes what someone should do. If nothing changed anyone's to-do list, the email says so.

---

## 2. Decisions

| Decision | Choice |
| --- | --- |
| Product spine | **Actions.** An event reaches the email only if it creates, escalates, closes or supersedes an action |
| Action shape | Condition + action + urgency + verification |
| Durable substrate | Per-entity **dossiers in SQLite, rendered on demand** via `kb.py show`. Corrections via `kb.py`, never file edits |
| Article retention | Citation (URL, title, source, date, hash) **forever**; body **30 days** as a reprocessing buffer |
| First-class entities | Events, Threat Actors, Vulnerabilities (CVE), Vendors/Products |
| Schedule | Ingest **every 4 hours**; email only in the **04:00–08:00 UTC** window, plus failure recovery |
| Audience | `email.to` includes **clients**; `email.urgent_to` is owner-only |
| Action voice | Conditional — "if you run X, do Y", never "patch your Fortinet" |
| Quiet runs | Still send a short morning note (no action changes + ageing open actions), so silence is never a broken cron |
| Model split | `claude-sonnet-5` extraction/matching; `claude-opus-4-8` adjudication/prose |
| KB coverage | All Security-category articles + relevance-passing articles from other categories |
| LLM failure | Retry 2–3 with backoff; if still failing, do not send — the next 4-hourly run recovers |
| `linkedin.py` | Deleted |
| CISA KEV / NVD | Later phase; schema already accepts it |

> `claude-opus-4-8` and `claude-opus-5` are the same price ($5/$25 per MTok, both 1M context) and
> Opus 5 is a generation newer. 4.8 is used as specified; it is a one-line constant in `llm.py`.

---

## 3. Design stance

These five commitments matter more than any individual table.

1. **The dossier is the substrate; articles are disposable citations.** Extraction parses an
   article once into structured facts. Every downstream stage reads dossiers, never article text.
   This bounds storage, bounds prompt size, and stops the system re-deriving the same
   understanding every run.
2. **Two gates, not one.** *Gate 1* asks "is this fact new?" and updates the dossier. *Gate 2* asks
   "does this change an action?" and decides emission. Separating them is what turns "stop just
   reporting" into a mechanism rather than a prompt instruction.
3. **A wrong MERGE is silent data loss; a wrong SPLIT is a cosmetic regression to today's
   behaviour.** Every threshold resolves toward SPLIT. Merges are soft pointers, never deletes.
4. **Novelty is computed in Python from a fact ledger, not judged by an LLM.** The model asserts
   facts against a closed vocabulary; whether a fact is new is a set difference over rows.
5. **Every LLM claim carries a verbatim evidence span, and Python verifies the span literally
   occurs in the source before honouring it.** Hallucinated entities, conditions and verification
   steps are caught for free.

---

## 4. Module map

| Module | Role | Status |
| --- | --- | --- |
| `config.py` | YAML + env config | untouched |
| `feeds.py` | RSS fetch; emits `published_at` ISO 8601 | **done** |
| `mailer.py` | Mailgun; raises `SendError` on failure | **done** |
| `templates.py` | HTML email | done for now; grows in Phase 3 |
| `naming.py` | `name_norm` / `url_norm` / `title_norm` / `content_hash` / `jaccard` / `token_subset` | **done** |
| `schedule.py` | `should_emit()` — emission window + recovery | **done** |
| `urgency.py` | `derive_urgency` / `is_escalation` / `rank` | **done** |
| `fingerprint.py` | action identity, collapses reworded advice | **done** |
| `novelty.py` | **Gate 1** — is this fact new? | **done** |
| `emission.py` | **Gate 2** — action delta + ageing ladder | **done** |
| `baseline.py` | median/MAD robust z, `insufficient_history` | **done** |
| `scoring.py` | candidate generation, split-biased | **done** |
| `store.py` | schema, migrations, article store, accessors | **done** |
| `llm.py` | typed Claude wrapper, retry policy | **done** |
| `fetcher.py` | polite body fetch (robots, rate limit, size cap) | **done** |
| `extract.py` | per-article entity + fact extraction, evidence-verified | **done** |
| `entities.py` | the deterministic ladder, aliases, promotion, `is_generic` | **done** |
| `resolve.py` | candidate generation + adjudication + decision log | **done** |
| `dossier.py` | assembly, narrative hash guard, rendering, `prompt_block` | **done** |
| `events.py` | event CRUD, timeline, fact ledger **done**; lifecycle + `reconcile_events()` | Phase 3 |
| `actions.py` | derivation, grounding checks, lifecycle | Phase 3 |
| `stats.py` | `daily_metrics` upsert, `baseline()` wiring | Phase 3 |
| `kb.py` | CLI: articles / show / list / audit / merge / split / alias | **done** |
| `relevance.py` | the article-centric pipeline, on typed LLM I/O | **done** (deleted at Phase 4) |
| `digest.py` | argparse + `main()` orchestration only | **done** — 128 statements |

---

## 5. The action model

```
condition     "If you run FortiGate with SSL-VPN exposed to the internet"
action        "Apply FortiOS 7.4.7 or later"
urgency       now | this_week | this_month | watch
verification  "Confirm your build is >= 7.4.7"
why           one line, linked to the event dossier
```

Two grounding rules, both checkable in Python with no API call:

- **The condition must reference at least one entity linked to the event.** A condition naming a
  vendor or product not in the dossier is rejected. This is what stops "review your security
  posture" filler.
- **Verification is either copied verbatim from a stored evidence span, or phrased as a state
  check.** The model may never invent a CLI command that did not appear in a source. A wrong
  verification command is worse than none.

**Urgency is derived, never asked for** (`urgency.py`): exploited-in-wild / KEV / deadline ≤7d →
`now`; PoC public or patch on a critical → `this_week`; patch available or deadline ≤90d →
`this_month`; else `watch`. A rise in urgency is the primary escalation trigger.

**Gate 2** (`emission.py`): emit iff an action was created, escalated, superseded, closed by event
resolution, or hit its ageing checkpoint. Everything else updates the dossier silently. This does
mean some genuinely interesting news is never emailed — it appears only in `kb.py show`. That is
the intended trade.

**Ageing ladder:** first emission full; escalation returns it to the full block prefixed
"ESCALATED —"; then day 3, day 7, then weekly in a compact "Still open" block; nothing in between.

---

## 6. Schema

Authoritative DDL lives in `store.py` (`MIGRATIONS`, migration 1→2). Shape:

- `runs` — one row per invocation; counters, tokens, `emitted`, `email_sent_at`, `error`
- `articles` — permanent citation columns + prunable `snippet`/`body`; FTS5 index with sync triggers
- `entities` — supertype for all five entity types; partial unique index on
  `(entity_type, name_norm) WHERE name_norm IS NOT NULL` **is** the deterministic exact-match
  resolver. Events carry `name_norm = NULL` so they never collide
- `entity_aliases`, `actors`, `vulnerabilities`, `vendors`, `products`
- `events`, `event_timeline` (material *and* absorbed), `event_facts` (the Gate 1 ledger)
- `relationships` — the only edge table, incl. `possible_duplicate_of` / `possible_alias_of`
- `article_entities` — raw mention layer, keeps resolution auditable
- `actions`, `decision_log` (system *and* manual decisions), `daily_metrics`

**Migration discipline.** `PRAGMA user_version` is the marker. 0→1 adopts the legacy schema
unchanged. 1→2 is **purely additive** — it creates the KB and backfills `articles` without
altering or dropping `seen_articles` / `sent_articles`, so a `git revert` leaves the old code
working. 2→3 (drop legacy tables) is deferred ~2 weeks. `migrate()` takes a `VACUUM INTO` backup
first and refuses to overwrite one.

Verified against a copy of the live database: 66 `seen_articles` + 17 `sent_articles` survive
byte-identical, 77 `articles` backfill, `first_seen_at` takes the earlier timestamp, idempotent.

---

## 7. Schedule

```cron
# UTC. Ingest 6x/day; the 04:00 run normally emits, 08:00 recovers a failure.
0 0,4,8,12,16,20 * * * python3 /opt/feed-digest/digest.py >> /var/log/feed-digest.log 2>&1
```

`schedule.should_emit(now, last_emission, window)` returns `(bool, reason)`:

1. same UTC calendar date as last emission → `already_sent_today` (beats everything)
2. `04:00 <= now <= 08:00` inclusive → `in_window`
3. never emitted, or silence > 26h → `recovery_max_silence`
4. else → `outside_window`

> **Ordering constraint, now satisfied.** The cron change had to land *after* `should_emit`
> was wired into `main()`; a 4-hourly cron against the pre-Phase-1 code emailed clients six
> times a day. Both landed together.
>
> **First run after deployment emails immediately.** `runs` is empty, so `last_emission` is
> None and the recovery arm fires whatever the clock says. That is intended — a box that has
> never emitted is indistinguishable from one that has been down — but it means the first
> deploy sends a digest there and then.

---

## 8. Phases

### Phase 0 — repair and harden ✅ complete

| Fixed | Why it mattered |
| --- | --- |
| `anthropic` unpinned, `httpx` undeclared | SDK 1.x swaps `httpx`→`httpx2`; a reinstall broke the cron job |
| `test_digest.py` ended with `main()` | Running it to debug fetched feeds, called Claude, **emailed the recipient list** |
| `templates.py` divided an RSS date string by 1000 | Feedly-era millisecond epoch; always threw into a swallowing `except`, so dates never rendered |
| Mailgun failures logged, not raised | Marked articles sent while delivering nothing, burning the digest |
| LinkedIn generator | Deleted (747 lines); removed the only readers of `sent_articles` |

Plus `Makefile`, `.coveragerc`, and a `.gitignore` that actually covers WAL sidecars, migration
backups and shadow/replay databases.

### Phase 1 — article store and typed LLM I/O ✅ complete

`store.py`, `llm.py`, `fetcher.py`, the eight pure decision modules, and:

- [x] `should_emit` wired into `main()`; `email.urgent_to` in both configs (unread until Phase 3)
- [x] The article pipeline moved to `relevance.py`, all four prompts on `llm.ask` /
      `llm.ask_text` with pydantic schemas
- [x] `strip_code_fences`, `first_text`, `init_db`, `filter_unseen`, `mark_seen`, `record_sent`,
      `cleanup_old_seen` deleted — `store.py` and `llm.py` own these now
- [x] `kb.py articles --since` (read-only, `mode=ro`)
- [x] `DEPLOY.sh` cron → `0 0,4,8,12,16,20 * * *`

`digest.py` is 128 statements of orchestration. 792 tests, 100% coverage, `black` and `bandit`
clean.

**Ingest and emission are now separate.** Every run fetches, dedups against `articles` and
prunes bodies. Only a run the schedule clears runs the LLM stages, and it works from
`store.pending_articles` — everything unsent within a two-day window — so articles ingested at
12:00 are scored and emailed by the 04:00 run. The window exists because migration 1→2
backfills ~60 legacy rows with `sent_at IS NULL`; without it the first digest after deployment
would email five months of archive. Verified against a copy of the live database: 0 pending.

**Order of writes on the emission path.** Relevance verdicts and summaries are persisted
*before* the email is sent, so a Mailgun failure costs nothing to retry. `sent_at` is stamped
only after `send_digest` returns, and only for articles actually in the email, in the same
transaction as `runs.emitted` (`store.record_delivery`). `sent_at` never claims something that
was not delivered.

**Deviation from "byte-for-byte identical".** The per-category cap moved out of
`score_relevance` and into `digest._select`. Capping at scoring time kept whichever articles the
model happened to list first — input order, so oldest-first — and then wrote the surplus off as
`relevant = 0` permanently. The cap is now applied newest-first at emission, and an article that
loses it keeps `relevant = 1` and is reconsidered on the next run inside its window. A busy
category therefore costs slightly more summary tokens over two days. That is the point.

**Deferred deliberately.** `INTRO_SYSTEM` still tells the model to "be direct and urgent" about
breaches — the salience inflation named in §1. It is fixed in Phase 3, when `stats.py` can hand
the prompt a grounded baseline block instead. Removing the instruction without giving the model
something to reason from would only change which ungrounded adjective it reaches for.

### Phase 2 — knowledge base and dossiers, invisible ✅ complete

`extract.py`, `entities.py`, `events.py`, `dossier.py`, `resolve.py`, the `kb.py` subcommands,
and the digest wiring. 1559 tests, 100% coverage.

**Scope change from the original plan.** `events.py` was listed under Phase 3, but Phase 2's own
criterion — `kb.py show event:<id>` rendering facts with citations — cannot be met without event
creation and the fact ledger, so those moved forward. What stayed in Phase 3: the lifecycle state
machine, dormancy and resurfacing, `reconcile_events()`.

**Observable difference:** the email is byte-identical.
`test_a_populated_knowledge_base_produces_the_same_email_as_an_empty_one` asserts exactly that —
one run with two events, one with none, same HTML. `kb.py show cve:CVE-2026-1234` renders a real
dossier with facts, evidence spans and citations.

Pipeline order: ingest → fetch bodies → extract + resolve (wrapped) → emission gate → `_emit` →
prune → finish. The KB step runs before the gate so a non-emitting run still builds knowledge.
A KB failure logs, continues, and closes the run as `partial` rather than `ok` — the email still
goes out (`test_kb_failure_does_not_prevent_digest`).

Verified end to end on five hand-built articles: four reports of one CVE from four sources
collapsed to **one** event with a five-entry timeline and a six-fact ledger, the unrelated story
stayed separate, the syndicated wire copy was absorbed rather than dropped, and **no LLM
adjudication was needed** — every placement was deterministic. The same five articles were five
independent entries under the old digest.

### Phase 2 — what the adversarial passes caught

Forty-three defects across two rounds, all reproduced before being fixed. The ones worth
remembering, because each is a shape that will recur:

- **A merged event's timeline and ledger became invisible.** Readers redirected to the survivor
  while the absorbed rows kept the old id — a merge destroyed the history it was meant to join.
- **A CVE mentioned in passing was a full-strength identity key.** With the CVE time-gate bypass
  and `_is_certain_match`, an aside auto-merged two unrelated events with no LLM call and no
  reversible pointer. Identity now comes only from `subject` / `affected` / `attributed_actor` /
  `victim` roles (`resolve.IDENTITY_ROLES`).
- **Fixing the product split introduced a new wrong merge.** The unqualified-name rung adopted a
  deliberately-split ambiguous placeholder onto the next vendor that named it, at confidence 1.0
  so `kb.py audit` would never show it. A candidate that is the source of a `possible_alias_of`
  edge is now never adopted. **A repair aimed at fragmentation is the most likely way to
  introduce a merge bug** — treat the next one the same way.

Three more were invisible to unit tests because every module was correct in isolation, and only
surfaced by driving the whole pipeline and then the CLI by hand:

- **`event_facts.evidence` was never written.** Spans were verified, then dropped, because
  `novelty.Fact` has nowhere to carry them. The dossier printed the event title where the
  quotation belongs — recording *that* something was believed but not *why*, which is most of
  commitment 5. Fixed with `events.AssertedFact`, which rides alongside Gate 1's input;
  `novelty.py` is untouched and no novelty comparison sees evidence.
- **`dossier._linked_event_ids` returned only the survivor's own id for an event.** Every other
  branch of `load` used the merged set. So `kb.py merge` — the tool built to merge events — lost
  the absorbed event's timeline, facts, citations and actions from the survivor's dossier.
- **The dossier contradicted itself.** The `vulnerabilities` subtype columns are a denormalised
  cache nothing writes, so a CVE rendered `exploitation_status = unknown` directly above
  `exploitation_status = exploited_in_wild`. The ledger now wins: a subtype column the facts also
  answer is not shown. Enrichment in Phase 5 must therefore **assert facts, not write columns.**

**The lesson worth carrying into Phase 3:** every one of the last three lived in the gap *between*
two correct modules. Phase 3 should add end-to-end assertions alongside its unit tests from the
start, and the deliverable should be exercised by hand before it is believed.

### What the first live dry run showed (2026-09-07)

30 articles fetched, 21 extracted, 20 events created, 1 matched, 66 facts, 0 failures.
29 LLM calls, 128k input / 42k output tokens — about **$1 of one day's traffic**, so roughly
**$30/month**, on the plan's estimate. The run took 7½ minutes, most of it the polite per-host
fetch delay.

The one match was the system working exactly as intended: The Hacker News and Security.NL both
covering the N-able N-central RCE, matched deterministically on the shared CVE, no LLM call.
Both adjudications were correctly split, with legible reasoning. **20 of 21 articles created new
events**, which is the cold start §11 predicts and not a fragmentation signal: promotion needs
two distinct sources, so on day one almost nothing is `confirmed` and candidate generation has
nearly nothing to work with. Judge absorption after a fortnight, not after one run.

Three defects the dry run found that the whole test suite could not:

- **`kb.py audit` could not show event candidates.** `resolve.py` logs them as
  `{event_id, score}`, `entities.py` as `{entity_id, method}`, and the renderer only understood
  the second — so every event decision, which is where a wrong merge comes from, printed
  "candidates None via unknown". The one safety net §11 relies on had a hole in exactly the
  place it matters. Fixed.
- **The live `config.yaml` had no `knowledge_base` section**, so `generic_vendors` was empty.
  Microsoft was a full-weight matching signal, and it duly offered "Switzerland adopts an
  open-source alternative to Microsoft 365" as a candidate for a Teams phishing article. The
  adjudicator split correctly, but that is a merge magnet running unguarded and an Opus call
  that should never have been needed. Seeded now.
- **`patch_status` accepted free text.** The run recorded `patched`, `hotfix released`,
  `mitigation_available`, `unpatched` and `patch_available` — five spellings of one property.
  `urgency.derive_urgency` compares to `"patch_available"` exactly, so four of those five read
  as "no patch exists" and cost the reader an urgency step; and because Gate 1 treats any change
  of value as a development, restatements of one patch would have re-reported forever. Its
  sibling `exploitation_status` was already constrained to `novelty.EXPLOITATION_SCALE` — this
  was pure asymmetry. Now closed against `extract.PATCH_STATUS_SCALE`.

**Carried into Phase 3, deliberately not fixed now:**

- **`event_facts.entity_id` is never populated** — 0 of 66 rows. Fact values are free strings, so
  "Google" and "Google Cloud" are two affected vendors and "Progress" and "Progress Software" are
  two advisory issuers. Gate 1's set difference dedupes on text rather than identity. This blocks
  the action grounding rule in §5 ("the condition must reference at least one entity linked to
  the event"), because a string-valued fact cannot be checked against the entity graph. Phase 3
  should populate it during `resolve`, where the entity is already resolved.
- **The mention-in-span rule may be too strict.** It dropped a real entity (`Odido`) because the
  model quoted a sentence saying "de telecomprovider" rather than one naming the company. The
  rule is right — it is what catches a hallucinated entity carrying a real quote — but it costs
  recall when an article names something once and refers to it obliquely after. Watch how often
  it fires before loosening anything.
- **Free-text `affected_count` values** ("meer dan zes miljoen mensen") render badly, though the
  parallel `numeric` is extracted correctly so Gate 1 is unaffected. Cosmetic.
- **Six of twenty events came back `kind='other'`,** two of them DarkReading webinar
  advertisements. Marketing is being modelled as news. Harmless while Phase 2 is invisible;
  Phase 3 must not let an `other`/`unknown` event produce an action.

### Phase 3 — events, actions, shadow email ✅ complete

`events.py` lifecycle, `actions.py`, `stats.py`, `brief.py`, `kb.py actions`, `digest.py
--shadow`. 2162 tests, 100% coverage.

**Observable difference:** two emails each morning — the unchanged client digest, and a
`[SHADOW]` action-led brief to `email.urgent_to` only. Two tests are the acceptance criteria and
both are green: `InvisibilityTest` (a populated knowledge base produces byte-identical client
HTML to an empty one) and `test_shadow_mode_never_reads_email_to` (a sentinel address in
`email.to` appears in no outbound call and no rendered HTML).

Verified by hand on the finished code:

- **The filler is refused.** A proposed action reading "Review your security posture" /
  "Improve your overall security" is rejected `names_nothing_linked` and never lands. That is
  §5's stated purpose working on real input.
- **Urgency is derived, not asked for.** An event asserting `exploited_in_wild` produces an
  action at `now`; the same event with only `patch_available` produces `this_week`.
- **The ladder holds.** Day 0 renders the action in full; days 1 and 2 render *nothing at all*
  and the brief is quiet; day 3 renders one compact "Still open" line with age and state and no
  rationale. An ongoing story no longer produces an entry every day it is in the news — which is
  the complaint this rebuild exists to answer.
- **The baseline refuses to characterise a period it cannot.** On a fresh database every metric
  reads `insufficient_history` and the brief makes no comparative claim. `brief.py` imports no
  LLM client at all, so "busy week" is structurally unreachable rather than prompt-discouraged.

Two design decisions taken during the adversarial pass, both recorded because they will be
questioned later:

- **An escalation consumes a ladder rung** rather than restarting it. The action was shown in
  full on the day it escalated, so it was the loudest item in that brief, not the quietest.
  Restarting the ladder costs either `emit_count` — an audit number `kb.py actions show`
  renders — or a schema column.
- **An escalation that happens on a non-emitting run** reaches the next brief as a "Still open"
  line at its new urgency, not as a full `ESCALATED —` block. Full fidelity needs persisted
  last-shown urgency and state columns, i.e. schema v2→v3. Deliberately deferred.

**Known limit, for Phase 4.** The brief has no size cap: ~1.12 KB per action, crossing the
~100 KB clipping threshold most mail clients apply at around 88 actions. Closed, Expired
unactioned and Baseline render last, so they are what gets clipped. A cap is a product decision
— what N, what happens to the withheld actions, whether ordering changes instead — and
truncating advice is itself a way to hide it.

### The failure that keeps recurring

Three times now, the defect that mattered most lived in the gap *between* two modules that were
each correct and each fully tested:

1. **Phase 2:** `event_facts.evidence` was never written — spans verified, then dropped, because
   `novelty.Fact` had nowhere to carry them.
2. **Phase 2:** `dossier._linked_event_ids` used the survivor's own id while every other branch
   used the merged set, so `kb.py merge` lost what it merged.
3. **Phase 3:** `events.apply_state` had **no production caller at all.** The lifecycle state
   machine was built, tested to 100%, and never invoked — so no event ever left its creation
   state, `close_for_event` could never fire, and Gate 2's `closed` kind was unreachable in the
   live pipeline. Zero existing tests broke when it was wired in, which is the measure of how
   untested that path was.

A related pattern, twice: **a mention is not a claim.** In Phase 2 a CVE in a passing aside
became a full-strength identity key and auto-merged two unrelated events. In Phase 3 every
relationship edge counted as grounding while `resolve` flattened all roles to affects-edges, so
a vendor named in passing asserted an action applied to anyone running it. Every new layer that
reads the graph needs the rule enforced again.

**What to do about it in Phase 4:** unit tests cannot catch these. Write the integration
assertion first — drive the real pipeline and assert on what comes out the far end — and grep
for a production caller of every new public function before believing it is wired.

### Phase 4 — cutover ⬜

`digest.mode: actions`. One line. `relevance.py` and the shadow flag deleted in the next commit.

### Phase 5 — enrichment ⬜

CISA KEV and NVD. Converts "is this being exploited" — the biggest urgency input — from an LLM
inference into a checkable fact.

---

## 9. Conventions

Read this before writing any code here.

- **Flat modules at repo root.** No packages, no `src/`.
- **stdlib `unittest` only.** No pytest fixtures, no `conftest.py`, no assertion libraries.
  Every test file ends with `if __name__ == "__main__": unittest.main()`.
- **TDD.** Failing test first, minimum code to pass, then assess refactoring.
- **100% coverage**, driven by behaviour. A test that cannot fail is not a test — if inverting a
  comparison or deleting a guard leaves the suite green, the case is missing.
- **Pure functions carry the logic.** The LLM decides "is this the same actor" and "what facts does
  this assert"; Python decides what happens as a result. Coverage should be densest in the pure
  modules, which need no mocked API call.
- **Never assert business behaviour against a recorded LLM fixture** — re-recording would silently
  rewrite what the tests demand. Recorded fixtures prove the schema parses; hand-written fixtures
  prove behaviour.
- **Never touch the real `state.db` from a test.** Use `:memory:` or a tempfile.
- Formatting `black`; lint `bandit`. Type hints on public functions; docstrings on public functions
  only; no commentary restating the code.

---

## 10. Verification

```bash
make test     # pytest
make cover    # 100% expected
make lint     # black --check + bandit
make check    # all of it
```

Per phase, end to end:

- **Phase 1** — run against a *copy* of `state.db`; assert rendered HTML is byte-identical to
  pre-migration output, `PRAGMA user_version` is 2, legacy row counts unchanged. Confirm
  `should_emit` is False outside the window and True on recovery.
- **Phase 2** — `digest.py --dry-run`, then `kb.py show event:<id>` renders facts with citations.
  `kb.py audit --days 7` lists every match below 0.95 confidence. **Read that audit by hand for the
  first month** — it is the only thing that catches a confidently-wrong merge.
- **Phase 3** — `--render-to /tmp/brief.html`. Verify a story you know recurred appears once as an
  event with a timeline, not N times. Verify every action carries a condition naming a real linked
  entity and a verification step.

**Metrics to watch after cutover:** absorption rate (target 60–80% of timeline entries absorbed;
below 40% the filter is doing nothing), duplicate pressure (new events sharing ≥2 non-generic
entities with another new event; above ~20% the split bias is over-tuned), the **action-emission
ratio** (actions changed ÷ events updated — the direct measure of whether this stopped being a news
digest), and `runs.input_tokens`.

---

## 11. Known risks

- **A confidently-wrong merge is invisible.** Thresholds bias toward splitting, merges are soft and
  reversible, and every decision is logged with its evidence — but a 0.93-confidence wrong match is
  caught only by a human reading `kb.py audit`. Accept it; read the audit for the first month.
- **Fragmentation is the opposite failure.** If the split bias is over-tuned the digest becomes 15
  "new events" again. `possible_duplicate_of` edges are the worklist; expect to tune the FTS weight
  and the 0.30 shortlist floor in week two.
- **Cold start.** Week one, everything is new and the digest looks like today's. `warmup_state()`
  suppresses single-article events and the baseline returns `insufficient_history` below 14 days
  rather than fabricating a comparison.
- **Replay is bounded to 30 days.** Once bodies are pruned, a changed extraction prompt can only be
  re-run over the recent buffer. Extraction prompt quality matters most in the first month.
