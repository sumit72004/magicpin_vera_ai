# Vera — Merchant & Customer Engagement Composer

Deterministic 4-context message composer, stateful multi-turn handler, and FastAPI service for magicpin's Vera challenge.

## Approach

1. **Composer (`bot.py`)**: `compose(category, merchant, trigger, customer=None)` picks the single highest-priority verifiable signal from `trigger.payload`, `merchant.performance`, `merchant.offers`, and `category.digest`, then renders a concise, category-voiced message (`dentists`, `salons`, `restaurants`, `gyms`, `pharmacies`). Unknown trigger kinds are translated via `_plain_topic_from_payload()` so internal trigger names never appear to merchants, and percentage trends use plain phrasing (`"dipped 10%"`, `"up 40%"`) without `+`/`-` signs or unsupported causal claims.
2. **Multi-Turn Handler (`conversation_handlers.py`)**: `respond(state, message)` handles WhatsApp Business auto-replies (`wait` then `end`), commitment-to-action transitions (`"ok let's do it"` -> immediate concrete next step with no qualifying questions), `"stop"` / hostility (`end`), off-topic redirection, Hinglish switching, and anti-repetition.
3. **HTTP Service (`bot.py`)**: Exposes `GET /v1/healthz`, `GET /v1/metadata`, `POST /v1/context` (atomic versioning, `409 stale_version`, 500 KB cap), `POST /v1/tick` (urgency-ranked, max 20 actions), `POST /v1/reply`, and `POST /v1/teardown`, protected by a re-entrant lock for 10+ RPS concurrency.

## Why Deterministic Rules Over an LLM

- **Latency & reliability**: Responds in `<25ms` locally (`~300–500ms` over HTTPS on Render), avoiding the 30s judge timeout and external LLM `HTTP 429` / outage risk during the 60-minute test window.
- **Reproducibility & zero hallucination**: Identical inputs always produce byte-for-byte identical outputs at `$0` runtime cost, with zero risk of invented prices, dates, or citations.
- **Tradeoff**: Less stylistic variety than a `temperature=0` frontier LLM rewriter, though unseen trigger payloads generalize cleanly from pushed fields.

## Consent, Suppression & Sparse Data

- **Consent**: Customer sends (`send_as="merchant_on_behalf"`) require `reminder_opt_in != False`, a reachable channel (`channel != "none_recorded"`), a non-null `consent.opted_in_at`, and a compatible `consent.scope`. Unconsented customers (e.g., `c_015_anonymous_for_m010`) return empty `body` and are skipped in `/v1/tick`.
- **Suppression**: Tracks `suppression_key` dedup across ticks, suppresses opted-out/hostile merchants, allows at most one action per `(merchant_id, customer_id)` per tick, and blocks verbatim repeats in `/v1/reply`.
- **Sparse data**: Missing `views`/`calls`/`ctr`/`delta` values are omitted rather than defaulted to `0`. When no metrics, offers, digest items, or payload facts exist, `compose()` asks for one concrete missing detail (`locality` / `top service and price`) if the business name is known, or sends nothing (`body=""`).

## State Storage & Render Free Limitation

- Contexts, conversations, suppression keys, opt-outs, and auto-reply counts are cached in memory (keeping `/v1/healthz` pure in-memory) and persisted write-through to **SQLite (`vera_state.db`, WAL mode)**, reloaded on startup and wiped on `POST /v1/teardown`.
- **Render Free limitation**: Render's Free web service (`$0/mo`, single `--workers 1` instance) uses an **ephemeral filesystem** and spins down after 15 minutes of inactivity, which wipes `vera_state.db` on sleep or container restart. A 5-minute **UptimeRobot** ping on `/v1/healthz` keeps the instance awake during evaluation.

## Verification & Scores (Groq `openai/gpt-oss-120b` Judge)

| Check | Local | Live Render (`https://magicpin-vera-ai-5fbk.onrender.com`) |
|---|---|---|
| `test_vera.py` (8 unit, API, 10-RPS & restart tests) | **8/8 PASS** | — |
| `examples/api-call-examples.md` replay (`1.1–2.9`) | **PASS** | **PASS** (`291–1,126ms`) |
| `judge_simulator.py` (`TEST_SCENARIO="all"`) | **4/4 PASS** | **4/4 PASS** |
| `judge_simulator.py` (`full_evaluation`, 14 msgs) | **40/50 (80%) — EXCELLENT** | **34/50 (68%)** — msgs 1–7 scored **40–44/50**; msgs 8–14 hit Groq `HTTP 429` rate limits and fell back to heuristic `30/50` |
| Customer messages (5 consented + 1 unconsented) | **42.2/50 (84%)** | Verified via Ex `2.9` (`c_001_priya`) |
