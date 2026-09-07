# feed_digest → actionable threat intelligence

Working plan for the `feat/threat-intelligence` branch. Status is current as of the Phase 1
backbone landing.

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
| `extract.py` | per-article entity + fact extraction | Phase 2 |
| `entities.py` | alias lookup, provisional→confirmed promotion, upserts | Phase 2 |
| `resolve.py` | candidate generation + adjudication + decision log | Phase 2 |
| `dossier.py` | dossier assembly, narrative regeneration, rendering | Phase 2 |
| `events.py` | event CRUD, fact ledger, lifecycle, `reconcile_events()` | Phase 3 |
| `actions.py` | derivation, grounding checks, lifecycle | Phase 3 |
| `stats.py` | `daily_metrics` upsert, `baseline()` wiring | Phase 3 |
| `kb.py` | CLI: show / list / merge / split / alias / fact / actions / audit | Phase 2–3 |
| `relevance.py` | today's article-centric pipeline, moved verbatim | Phase 1, pending |
| `digest.py` | argparse + `main()` orchestration only | shrinks to ~150 lines |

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

> **Ordering constraint.** The cron change must land *after* `should_emit` is wired into `main()`.
> A 4-hourly cron against the current code emails clients six times a day.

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

### Phase 1 — article store and typed LLM I/O 🟡 in progress

Done: `store.py`, `llm.py`, `fetcher.py`, and the eight pure decision modules.

Remaining:
- [ ] Wire `should_emit` into `main()`; add `email.urgent_to` to config
- [ ] Move the article-centric pipeline out of `digest.py` into `relevance.py` (pure move)
- [ ] Convert the four prompts to `llm.ask` with pydantic schemas
- [ ] Delete `strip_code_fences`, `first_text`, `init_db`, `filter_unseen`, `mark_seen`,
      `record_sent`, `cleanup_old_seen` from `digest.py` — `store.py` and `llm.py` own these now
- [ ] `kb.py articles --since`
- [ ] **Then** update the cron in `DEPLOY.sh`

Ship this before Phase 2: the 30-day body buffer is what makes a changed extraction prompt
re-runnable over recent history, and that clock only starts when it lands.

**Observable difference:** the email is byte-for-byte identical. The citation store starts growing.

### Phase 2 — knowledge base and dossiers, invisible ⬜

`extract.py`, `entities.py`, `resolve.py`, `dossier.py`, `kb.py show / merge / split / alias / audit`.

The whole KB step is wrapped so failure logs and continues. `test_kb_failure_does_not_prevent_digest`
is the contract that makes this safe to deploy.

**Observable difference:** email still unchanged. `kb.py show actor:APT29` renders a real dossier.

### Phase 3 — events, actions, shadow email ⬜

`events.py`, `actions.py`, `stats.py`, `digest.py --shadow`.

**Observable difference:** two emails each morning — the normal digest, and a `[SHADOW]`
action-led brief to `email.urgent_to` only. Clients see nothing. Runs 2–4 weeks.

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
