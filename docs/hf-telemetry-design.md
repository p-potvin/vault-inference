# HuggingFace telemetry — vault-monitor AI section

Design for tracking quotas and KPIs across everything HuggingFace: inference
through this gateway, `vaultwares-studio` HF Jobs, and hf-spaces.

Ordered as requested: the vault-monitor surface first, then the spool contract.

## Boundary

Same as every other monitor view: **the browser never reads telemetry directly.**
vault-monitor calls `vaultwares-api`, which owns the adapters and the database.

```
vault-inference ──┐
vaultwares-studio ├─► NDJSON spool ─► drain ─► vaultwares-api ─► DB ─► vault-monitor
hf-spaces ────────┘   (local disk)   (task)    (owns the write)        (read-only)
```

`vaultwares-api` does not run AI. It ingests, stores, and serves telemetry. The
HTTP inference servers stay in `vault-inference`.

## The DB-write question is already settled by precedent

This was flagged as needing confirmation. It does not need a new decision — the
convention exists and is in production:

- `app/routers/telemetry/ai_sessions.py` → `ai_sessions_db.store_session_batch`
- `app/routers/telemetry/input.py` → same shape
- migrations under `vaultwares-api/migrations/telemetry/NNN_*.sql`

The API owns the DB write. HF telemetry should be a third sibling, not a new
pattern. Existing shape, to be matched exactly:

| | |
|---|---|
| Ingest | `POST /api/telemetry/{domain}/batches`, `x-api-key` header |
| Reads | `GET /api/telemetry/{domain}/summary`, `/timeline`, … unauthenticated |
| Model | Pydantic with `extra="allow"` so collectors can gain fields safely |
| Storage | separate `{domain}_db.py` module |

## What one inference request actually yields

Grounded in a live response, not aspiration. Verified captured end to end:

| Field | Source | Example |
|---|---|---|
| `provider` | `x-inference-provider` header | `together` |
| `provider_ms` | `x-api-call-end` − `x-api-call-start` | 169 |
| `queue_ms` | `x-api-call-start` − `x-api-received` | 10 |
| `latency_ms` | our own wall clock | 535 |
| `request_id` | `X-Request-ID` | traceable back to HF |
| `finish_reason` | response body | `stop` / `length` |
| `cached_tokens` | `usage.cached_tokens` | 0 |
| `prompt/completion_tokens` | `usage` | exact |
| `served_model` | response `model` | `…-Turbo` variant |
| `cost_usd` + `priced_exactly` | computed | exact when provider is known |

Two things fall out of this that matter more than they look:

- **`x-inference-provider` makes cost exact.** The guard previously assumed the
  most expensive live provider because the router "does not say in advance". It
  says afterwards, which is enough for accounting. `priced_exactly` flags which
  rows are real versus worst-case.
- **`latency_ms` minus `provider_ms` is our own overhead.** 535 vs 169 above:
  two thirds of the wall clock was not the model. Worth surfacing, because it is
  the part we can actually fix.

## KPI catalogue for the AI page

New section on the existing `/ai-stats` page, below the assistant-session stats
already there. Bilingual EN/QC copy, `KpiCard` + `BarList` + timeline
components, matching `AiStatsPage.tsx`.

### Quota row — the part that answers "am I about to run out"

| KPI | Notes |
|---|---|
| Spend this month vs $2 | with a `priced_exactly` coverage percentage beside it |
| Budget remaining | and projected exhaustion date at the current burn rate |
| Free vs paid call split | the headline number: free work costs nothing |
| ZeroGPU minutes today vs 30 | wall-clock, resets daily, **separate cap** |
| HF Jobs minutes + flavor mix | GPU flavors are the expensive ones |
| Account cap headroom | $1.50 account-side cap, distinct from our own |

### Usage

Calls, tokens in/out, cache-hit rate (`cached_tokens` ÷ prompt tokens), tokens
per call distribution, spend and calls by project, by model, by provider, and
by role. Free-vs-paid split on each.

### Quality and waste — where money leaks

| KPI | Why it earns a tile |
|---|---|
| Truncation rate (`finish_reason == "length"`) | a truncated answer was paid for and thrown away |
| Reasoning overhead | Bonsai spent 1682 completion tokens to emit 108 characters |
| Empty-response rate | reasoning models return valid 200s with no content |
| Retry / fallback count | how often HF failed and the local GPU took over |
| Error rate by status | 4xx is our bug, 5xx is theirs — split them |
| Budget-refusal count | requests the guard turned away, by project |

### Performance

`provider_ms`, `queue_ms`, and gateway overhead (`latency_ms − provider_ms`) as
p50/p95, split by provider and model. Provider reliability over time — the
router silently reroutes, so a provider degrading is otherwise invisible.

### Local models

Once the wrapper below is in place: calls, tokens/sec, VRAM peak, model swap
count, and queue depth on the 12 GB card. Directly comparable to the remote
numbers, which is the point.

## Spool contract

Matching `agent-ledger/scripts/drain-spool.ps1` exactly rather than inventing:

- Spool dir holds `*.jsonl`; **one JSON batch object per line**.
- Drained on a schedule; on full success the file is renamed `*.jsonl.sent`.
- **That rename is the current/historical separation** — `.jsonl` is pending,
  `.jsonl.sent` is shipped. No second mechanism needed.
- Partial failure leaves the file for the next run. Ingest must therefore be
  **idempotent**: dedupe on `request_id`, which HF already gives us.
- `VW_API_URL` + `VW_TELEMETRY_API_KEY`, same env names as the existing drain.

Proposed: `POST /api/telemetry/hf-usage/batches`, flushed every couple of
minutes rather than daily, since quota display wants to be near-live.

```json
{"kind":"inference","ts":"2026-08-09T13:53:42Z","source":"vault-inference",
 "host":"clopeux-desktop","project":"vaultwares-decompile","request_id":"ovWmUhb-…",
 "model":"Qwen/Qwen2.5-7B-Instruct","served_model":"…-Turbo","provider":"together",
 "role":"small","is_free":false,"finish_reason":"stop","prompt_tokens":31,
 "completion_tokens":2,"cached_tokens":0,"cost_usd":9.9e-06,"priced_exactly":true,
 "provider_ms":169,"queue_ms":10,"latency_ms":535}
```

`kind` discriminates `inference` / `zerogpu` / `job` / `space` / `local` so all
HF surfaces share one endpoint and one table.

## The local-model wrapper rule

Every locally-run model gets wrapped in an async method that emits a `local`
record to the same spool: model, backend (`transformers` / `llama.cpp`), tokens,
tokens/sec, VRAM peak, load-vs-generate time, and queue wait. Same NDJSON, same
drain, same table — so local and remote sit in one comparison.

This wants to be one shared helper rather than a convention repeated per repo,
or it will drift. Suggest it lives in `vault-inference` and is imported, since
that repo already owns the ledger schema.

## Deliberately not tracked

- **Real HF billing.** No quota headers, nothing in `whoami-v2`, dashboard lags.
  Everything here is our own arithmetic and will not reconcile exactly.
- **Embedding cost.** No usage reported and likely billed by time, not tokens.
  Recorded as a volume proxy only; the dashboard must label it as unmeasured
  rather than draw a dollar figure nobody should trust.
- **Per-request provider price changes.** Prices are synced periodically; a
  mid-period change is not backfilled onto existing rows.

## Open questions

1. **ZeroGPU and Spaces have no local process to spool from.** They run on HF.
   Either a collector polls the HF API on a schedule (needs approval and a time
   constraint under AUTOMATION_POLICY) or the Space posts its own usage. The
   second is cheaper and loop-free — worth deciding before building.
2. **Flush interval.** Every couple of minutes is near-live but multiplies API
   writes. Batching per flush keeps it to one request per interval per source.
3. **Retention.** Per-request rows are the interesting ones for debugging but
   grow fastest. Roll up to hourly after some window?
