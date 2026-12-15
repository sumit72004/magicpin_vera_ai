# Vera — Merchant & Customer Engagement Composer

Deterministic 4-context message composer, stateful multi-turn reply handler, and FastAPI HTTP service for magicpin's Vera challenge.

## Approach

1. **4-Context Deterministic Composer (`bot.py`)**
   - `compose(category, merchant, trigger, customer=None)` selects the single highest-signal fact from `trigger.payload` (or `merchant.performance` / `category.digest` / `customer.relationship` when trigger payloads are sparse) and builds a concise, category-voiced message (`dentists`, `salons`, `restaurants`, `gyms`, `pharmacies`).
   - **Strict grounding & guardrails**: Never fabricates prices, dates, or counts; enforces `category.voice.vocab_taboo` / `taboos`, strips URLs and internal jargon, and honors language preferences (`en`, `hi`, `hi-en mix`, `ta-en mix`, etc.).
   - **Consent & restraint**: Verifies `preferences.reminder_opt_in`, `consent.opted_in_at`, reachable channel, and `consent.scope` before emitting `merchant_on_behalf` messages; suppresses duplicates via `suppression_key` and caps `/v1/tick` at 20 urgency-ranked actions.

2. **Stateful Multi-Turn Handler (`conversation_handlers.py`)**
   - `respond(state, message)` handles WhatsApp Business auto-replies (`wait` on first canned detection, `end` on repeat), immediate commitment-to-action transitions (`"ok let's do it"` -> concrete next step with zero qualifying questions), `"stop"` / hostility (`end` + merchant opt-out), off-topic curveballs (polite boundary + redirect to active thread), Hinglish switching, and per-conversation anti-repetition.

3. **HTTP Service (`bot.py`)**
   - Exposes `GET /v1/healthz`, `GET /v1/metadata`, `POST /v1/context` (atomic versioning, `409 stale_version`, 500 KB cap), `POST /v1/tick`, and `POST /v1/reply`, guarded by an `asyncio.Lock` for 10+ RPS concurrency.

## Model Choice & Tradeoffs

- **Choice**: `deterministic-rules-v1` (pure rule-based signal selection + category/language templates, zero runtime LLM calls).
- **Why**: Guarantees 100% determinism for identical inputs, `<25ms` response latency (well under the 30s timeout and 10 RPS budget), zero API cost or rate-limit failure risk during the 60-minute judge window, and zero hallucination penalties.
- **Tradeoff**: Less stylistic variation on novel phrasing than a frontier LLM (`temperature=0` + response caching), though unseen `trigger.kind` values are handled dynamically by extracting pushed `payload` facts and latest `category.digest` items.

## Local Evaluation (Groq `openai/gpt-oss-120b` Judge)

| Evaluation | Before | After | Notes |
|---|---:|---:|---|
| `judge_simulator.py` (`all`) | — | **4/4 PASS** | `warmup`, `auto_reply`, `intent`, `hostile` |
| `judge_simulator.py` (`full_evaluation`, 14 msgs) | 36/50 (72%) | **40/50 (80%)** | **EXCELLENT** — Spec `6->8`, Cat `8`, Merch `7->9`, Dec `8`, Eng `7` |
| Customer messages (5 consented + 1 suppressed) | 40.6/50 (81%) | **42.2/50 (84%)** | Unconsented `c_015` suppressed; regional greetings & urgency added |
| `test_vera.py` (8 unit + API + restart + 10-RPS tests) | 7/7 PASS | **8/8 PASS** | Includes multi-process SQLite restart & `POST /v1/teardown` checks |

*Key improvements between Before and After*: removed ungrounded `offer_catalog` / `customer_aggregate` figures when absent from merchant offers/judge context slice, enforced business name + locality + `views/calls/CTR` anchoring, removed internal reference strings, and added regional customer greetings + time-bound CTAs.

## Running Locally

```bash
pip install -r requirements.txt
uvicorn bot:app --host 0.0.0.0 --port 8080
python test_vera.py
```
