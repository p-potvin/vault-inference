# AGENTS.md — vault-inference

Global VaultWares protocols live in VaultWares Docs. Read
`vaultwares-docs/instructions/ROUTER.md` first. This file covers only what is
specific to this repo.

## What this repo is (read before changing anything)

**A gateway that spends HF inference credits.** The primary path is remote: HF
Inference Providers, reached through `app/remote.py`, serving models far beyond
this host's capacity. Consumers get an OpenAI-compatible API and address roles,
not model ids.

The local GPU path in `app/engine.py` is a **fallback**, not the product. It
exists so consumers degrade instead of failing when the monthly budget is gone.
Do not reorient the repo around it.

## NEVER loop against HuggingFace

No loops, batches, retry-until-success, polling loops, or fan-out through this
gateway or against HF directly — Inference Providers, Spaces, ZeroGPU, Jobs, Hub
API, `hf` CLI. Not small ones. Not "just to test". One-off calls are fine; a
`for` loop over inputs is not. Retries need a hard attempt cap written in, never
a `while` with a break condition.

Any scheduled or recurring task touching HF needs the user's **explicit approval
before creation**, with an agreed time constraint and a per-run request cap. Do
not create it and then ask.

If a task looks like it needs a loop over HF, stop and ask. Do not design around
this.

## The allowance — PER MONTH

| Resource | Allowance |
|---|---|
| Inference credits | **~$2 per MONTH** (not per day) |
| ZeroGPU | 30 min/day of 96 GB VRAM, **Gradio Spaces only** |
| Free models | unlimited — prefer them |

$2/month is not much. DeepSeek-R1 at $2.50/M output exhausts it in roughly 800k
output tokens. A $1.50 cap is also set on the HF account, but provider caps
engage late — the same setup on Gemini AI Studio allowed 18M tokens and $38
through first.

**Default to the free model.** `prism-ml/Ternary-Bonsai-27B-gguf` is free today
and the `free`/`code`/`general` roles all point at it. Paid models live behind
`-paid` roles so choosing one is deliberate. Before adding or changing a role,
check what is currently free or cheapest:
<https://huggingface.co/inference/models?asc_sort=pricingInput>

Free models bypass both caps by design — blocking them would remove the
fallback that keeps consumers working once the paid budget is gone.

ZeroGPU is wall-clock and genuinely tight, and only applies to Gradio Spaces, so
it is not reachable from this gateway. Listed so nobody plans around capacity
this repo cannot use.

## Reasoning models return empty strings if you starve them

Bonsai and DeepSeek-R1 write to `reasoning_content` and only emit `content` at
the end. Too few tokens gives a valid `200 OK` with an empty string — silent and
awful to debug. Measured on one trivial rename: 1290 completion tokens on one
run, 1682 on the next. Variance is high, so `REASONING_MIN_TOKENS` is 3000 and
`_effective_max_tokens()` enforces it. Do not lower it to "save tokens" on a
free model.

## Fall back only on 5xx

`_local_fallback` must never fire on a 4xx. A 4xx is our request being wrong and
falling back hides the fix — it once started a multi-GB weights download instead
of returning a one-line error. The fallback also refuses to run if the local
weights are not already on disk.

## Money is real here

The account is prepaid with `canPay: true`. Overruns bill; they do not merely
fail. HF exposes no real-time credit figure — no quota headers, nothing in
`whoami-v2`, and the dashboard lags — so `app/budget.py` is the only guard that
exists.

Rules that follow from that:

- Never add a remote call path that skips `budget.check()`.
- Never hardcode prices. They sync from the router's `/v1/models`, which
  publishes real per-provider rates.
- When several live providers serve a model, the guard assumes the **most
  expensive**. Do not "fix" this to the cheapest — undercounting is the
  direction that costs money.
- `monthly_token_cap` is not redundant with the dollar cap. It catches models the
  router prices at nothing, which still burn credits.
- Test scripts that hit the live router (`scripts/probe_hf.py`) spend real
  money. Keep them tiny.

## The local fallback's constraint

The host GPU is an **RTX 3060 with 12 GB of VRAM**. Not 24, not 48. Before
suggesting any local model, check it fits:

- 7-8B at bf16 needs ~15 GB — **it does not fit**
- 7-8B at 4-bit NF4 needs ~6.3 GB measured — fits, ~5.6 GB left for KV cache
- 14B at 4-bit needs ~9 GB — fits only with short contexts

Estimates in the registry ran ~15% low against the one model actually measured.
Treat them as a floor.

Do not add a model to `app/registry.py` without an `est_vram_gb` you actually
computed. Do not raise `GPU_MEMORY_FRACTION` above 0.90 — the desktop compositor
needs the remainder, and starving it hangs the machine rather than erroring.

## Why the engine is serialized

`app/engine.py` holds one model resident and takes a global lock for the whole
generation. This looks like a bottleneck and is instead a hardware consequence:
two 7B models cannot coexist in 12 GB. Do not "optimize" this into concurrent
generation without changing the hardware story or the engine (vLLM's
PagedAttention is the real fix, and it needs WSL2 on this host).

## CUDA / venv rules

- torch is pinned to `2.5.1+cu121` and comes from an explicit uv index in
  `pyproject.toml`. It is not on PyPI. A plain `pip install torch` gets the CPU
  build and silently breaks every GPU path.
- Per global policy: verify existing CUDA installs before touching them. These
  are multi-GB and break other projects.
- This repo's `.venv` is self-contained. Do not install into the global
  interpreter from here.

## Verification expectations

`/health` returns live VRAM from `torch.cuda.mem_get_info` — that is the source
of truth for whether the GPU is actually being used. `cuda_available: false`
means the CPU wheel got installed and nothing below it is trustworthy.

Do not claim a model works because it loaded. Loaded is not generated.

## Router behaviour worth knowing

- It **substitutes models**. `Qwen2.5-7B-Instruct` came back as
  `-Turbo`; `DeepSeek-R1` as `deepseek-r1-turbo`. Always report the served name.
- `/v1/embeddings` **404s**. Embeddings use
  `hf-inference/models/{id}/pipeline/feature-extraction`, with `inputs` (plural)
  and no usage block in the reply.
- `api-inference.huggingface.co` is dead. Use `router.huggingface.co`.
- Warm models change. `scripts/probe_hf.py` tells you whether a role went cold
  before you go debugging the gateway.

## Scope

Local dev only. No deployment, no tailnet entry, no Jira project, no monitoring
integration — all deliberately deferred. If deployment comes up, DEPLOYMENT_POLICY
in VaultWares Docs applies in full and none of its prerequisites are done yet.
