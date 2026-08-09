# vault-inference

A local gateway that spends the monthly HuggingFace inference allowance across
HF's hosted models and fans the results out to VaultWares projects over an
OpenAI-compatible API.

The point is reach, not local compute: the router serves models far larger than
this host could hold (DeepSeek-V4-Flash, Kimi-K3, GLM-5.2, gpt-oss-120b,
Qwen3.6-35B), and the credits are otherwise unspent. The local 12 GB GPU stays
in the picture only as a fallback for when the budget is gone.

**This repo owns the HTTP inference servers.** `vaultwares-api` does not run AI
— it is the gateway to the databases, so only telemetry ingest goes there.

## Architecture

```
VaultWares project                vault-inference                   HuggingFace
------------------                ---------------                   -----------
tech-oracle          \                                          /  Qwen2.5-Coder-32B
vault-raggae          \    OpenAI wire format                  /   DeepSeek-V4-Flash
identity-manager       ---->  role routing  ---->  budget  ---->    DeepSeek-R1
flowwer               /       attribution          guard       \   bge-m3
vaultwares-decompile /                                |         \  (131 models)
vaultwares-toolkit  /                                 |
                                                      v
                                            local RTX 3060 fallback
```

## Verified working

Against the live router, Sat 08 Aug 2026:

| Check | Result |
|---|---|
| Auth | `clopeux`, PRO, prepaid, `canPay: true` |
| Catalogue | 131 models, 110 carrying pricing |
| `code`/`general` → Bonsai (free) | correct rename output, 1682 completion tokens, $0 |
| `code-paid` → Qwen2.5-Coder-32B | correct rename output |
| `general-paid` → DeepSeek-V4-Flash | serves, streaming verified |
| `reasoning` → DeepSeek-R1 | serves (as `deepseek-r1-turbo`) |
| `embed` → bge-m3 | 1024-dim, EN + FR |
| Budget hard stop | 503 non-streaming, refusal frame on streaming |
| Free bypasses the stop | verified — free role still serves once paid budget is gone |
| Cost math | 38in+24out on Coder-32B = $7.08e-6, matches to the digit |
| Tests / lint | 20 passed / ruff clean |

## Setup

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
```

Auth comes from `hf auth login` (already done) or `HF_TOKEN` in `.env`. No token
is stored in this repo.

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000
```

## Using it from a project

Change the base URL and the model name. Nothing else moves.

```python
# before (Ollama)
base_url="http://localhost:11434/v1", model="qwen2.5-coder:7b"
# after
base_url="http://127.0.0.1:8000/v1", model="code"
```

Send `X-VW-Project: <name>` so spend is attributable. Requests without it are
recorded as `unknown` rather than dropped.

## Roles, not model ids

Projects ask for a capability so models can be swapped centrally as HF's warm
set shifts.

| Role | Currently | Cost | For |
|---|---|---|---|
| `free` | prism-ml/Ternary-Bonsai-27B-gguf | **free** | anything it can carry |
| `code` | prism-ml/Ternary-Bonsai-27B-gguf | **free** | decompile, script gen, tech-oracle |
| `general` | prism-ml/Ternary-Bonsai-27B-gguf | **free** | toolkit, flowwer, identities |
| `code-paid` | Qwen/Qwen2.5-Coder-32B-Instruct | $0.06/$0.20 per M | when free is not good enough |
| `general-paid` | deepseek-ai/DeepSeek-V4-Flash | $0.14/$0.28 per M | as above |
| `reasoning` | deepseek-ai/DeepSeek-R1 | $0.70/$2.50 per M | expensive — use sparingly |
| `small` | Qwen/Qwen2.5-7B-Instruct | $0.30/$0.30 per M | high-volume paid |
| `embed` | BAAI/bge-m3 | **unmeasured** | RAG, multilingual |

Raw HF ids still work. Check what is currently warm with:

```bash
hf models list --warm --pipeline-tag text-generation --sort downloads --limit 20
```

## Never loop against HuggingFace

No loops, batches, retry-until-success, or fan-out through this gateway. Any
scheduled task that uses HF needs explicit approval and a time constraint before
it is created. Details in [AGENTS.md](AGENTS.md); the canonical rule is in
VaultWares Docs under REQUEST_RATE_LIMITING and AUTOMATION_POLICY.

## The allowance

| Resource | Allowance | Reachable from here |
|---|---|---|
| Inference credits | **~$2 per MONTH** | yes |
| ZeroGPU | 30 min/day of 96 GB VRAM | no — Gradio Spaces only |
| Free models | unlimited | yes — **prefer these** |

**Per month, not per day.** At Qwen2.5-Coder-32B rates that is ~10M output
tokens for the whole month, and a paid reasoning model burns it far faster:
DeepSeek-R1 at $2.50/M output means roughly 800k output tokens total. Careless
use of paid models will exhaust this.

There is also a **$1.50 cap set on the HF account** as a backstop. Useful, but
slow: the same arrangement on Gemini AI Studio let 18M tokens and $38 through
before the platform cap engaged. The local guard exists to stop things early.

ZeroGPU is separate and genuinely tight — 30 min/day of wall-clock, Gradio
Spaces only, so this gateway cannot reach it. Listed so nobody plans capacity
around it here.

## Use the free model

`prism-ml/Ternary-Bonsai-27B-gguf` is currently **free**, and the `free`, `code`
and `general` roles all point at it. Paid models sit behind explicit `-paid`
roles so reaching for one is a deliberate act.

**Check what is free or cheapest before adding any role:**
<https://huggingface.co/inference/models?asc_sort=pricingInput>

Bonsai is a *reasoning* model with a quirk worth knowing: it writes its chain of
thought to `reasoning_content` and only emits `content` at the very end. Give it
too few tokens and you get a valid `200 OK` containing an empty string. Measured
on a trivial rename: 1290 tokens one run, 1682 the next, so the gateway forces a
floor of 3000 `max_tokens` for it. Free, so the extra tokens cost nothing.

## The budget guard, and why it is only an estimate

**HF publishes no usable real-time spend figure.** No quota headers on the
router response, nothing in `whoami-v2`, and the dashboard lags. The account is
prepaid with `canPay: true`, so an overrun bills rather than failing. The guard
here is therefore the only one.

What is exact and what is not:

- **Token counts are exact** — taken from the provider's own `usage` block.
- **Prices are real, not invented** — synced from the router's `/v1/models`,
  which publishes per-provider rates. 110 of 131 models carry one.
- **The dollar total is an estimate.** Where several live providers serve a
  model, the most expensive is assumed, since the router picks per request and
  does not say in advance. It biases toward stopping early, on purpose.
- **Two known undercounts**, both deliberate and documented in `budget.py`:
  a request is only recorded after it returns, so one in-flight call can cross
  the line; and an abandoned stream never delivers its usage frame.

`monthly_token_cap` is a second guard in tokens, because a model with no published
price would otherwise be counted as free while still burning real credits.

```bash
curl -s http://127.0.0.1:8000/v1/budget
```

## Endpoints

| Endpoint | Notes |
|---|---|
| `GET /health` | Budget, roles, local fallback status |
| `GET /v1/budget` | Spend, per-project attribution, unpriced models |
| `POST /v1/budget/sync-pricing` | Refresh rates from the router |
| `GET /v1/models` | Roles and what they resolve to |
| `POST /v1/chat/completions` | OpenAI-compatible, streaming and not |
| `POST /v1/embeddings` | Routed to feature-extraction, not `/v1/embeddings` |

## Gotchas found the hard way

- **The router substitutes models.** Asking for `Qwen2.5-7B-Instruct` returns
  `Qwen2.5-7B-Instruct-Turbo`; `DeepSeek-R1` comes back as `deepseek-r1-turbo`.
  The response reports what actually ran, not what was asked for.
- **`/v1/embeddings` does not exist on the router** (404). Embeddings go to
  `hf-inference/models/{id}/pipeline/feature-extraction`, which takes `inputs`
  rather than `input` and returns no usage block.
- **`api-inference.huggingface.co` is dead.** Use `router.huggingface.co`.

## Local fallback

`app/engine.py` runs models on the 12 GB RTX 3060 when the budget is spent or HF
is unreachable. Measured there: `qwen2.5-coder-7b` at 4-bit NF4, 6.28 GB, 33.3
tok/s. See [AGENTS.md](AGENTS.md) for the VRAM constraints that govern it.

This path is also the groundwork for running GGUF models locally — see
[ROADMAP.md](ROADMAP.md).
