# vault-inference Roadmap

## What this is

A gateway spending the monthly HF inference allowance across HF-hosted models,
distributed to VaultWares projects over an OpenAI-compatible API. The local GPU
is a fallback, not the product.

## Phase 1 status: done

- [x] HF Inference Providers client, OpenAI-compatible passthrough
- [x] Role routing (`code`/`general`/`reasoning`/`small`/`embed`)
- [x] Budget guard with real router-published pricing, hard stop verified
- [x] Per-project attribution via `X-VW-Project`
- [x] Streaming, embeddings, live probe script
- [x] Local GPU fallback when budget is spent

## Next

- [ ] **Response caching.** Identical prompts currently pay twice. The cheapest
      possible saving and not yet built.
- [ ] Per-project sub-budgets, so one runaway loop cannot eat the whole day.
- [ ] Structured/JSON output for identity-manager and toolkit.
- [ ] Migrate consumers one at a time, starting with vaultwares-decompile.

## GGUF / llama.cpp track

Separate from the HF gateway: the local path is groundwork for running GGUF
models (crispASR and friends) on this host. `llama-cpp-python` exposes the full
llama.cpp API surface — sampling, grammars, KV cache, LoRA, embeddings — so the
Python wrapper is not a control bottleneck. The real cost is that GGUF and
`transformers` are separate model formats and loaders, so the engine layer needs
a second backend rather than a tweak. Worth doing when crispASR migration comes
up, not before.

## Hardware Reality (local fallback only)

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 |
| VRAM | 12288 MiB (12 GB) |
| Compute capability | 8.6 (Ampere — bf16 + FlashAttention-2 capable) |
| Driver | 610.62 (CUDA UMD 13.3, backward compatible with cu121 wheels) |
| Torch target | 2.5.1+cu121 |

12 GB is the binding constraint on every decision below. Practical budget after
CUDA context + KV cache headroom is roughly **10.5 GB of weights**.

| Model size | bf16 | 8-bit | 4-bit (NF4) |
|---|---|---|---|
| 1.5B | 3.0 GB | 1.6 GB | 1.0 GB |
| 3B | 6.0 GB | 3.2 GB | 2.0 GB |
| 7-8B | 15 GB — **does not fit** | 8.0 GB (tight) | 4.5-5.5 GB |
| 14B | 28 GB — no | 14 GB — no | 9.0 GB (very tight) |

Conclusion: **4-bit NF4 quantization is the default**, not an optimization.
A 7B model in 4-bit leaves ~5 GB for KV cache, which is the working target.

## Phase 1: Core Inference (Now)

Goal: local FastAPI server that replaces Ollama for the listed consumer projects.

- [x] Project structure, docs, git init
- [ ] `pyproject.toml` pinned to torch 2.5.1+cu121 via explicit uv index
- [ ] Config layer (pydantic-settings, `.env`)
- [ ] Model registry — HF ids + per-model quantization/dtype policy
- [ ] Engine: lazy load, single-model-resident, LRU eviction on VRAM pressure
- [ ] OpenAI-compatible `/v1/chat/completions` (streaming + non-streaming)
- [ ] `/health` reporting live VRAM usage and resident model
- [ ] Verify: real generation on GPU, VRAM measured not assumed

## Phase 2: Serving the Consumer Projects

Goal: each project listed below can drop Ollama and point here.

- [ ] `/v1/embeddings` — for the RAG setup and vault-raggae
- [ ] JSON/schema-constrained output — for vaultwares-identity-manager and
      vaultwares-toolkit, which need structured returns, not prose
- [ ] Request queue with single-flight per model (12 GB cannot hold two 7B models,
      so concurrency is serialized at the model level, not parallel)
- [ ] Per-project model routing (code model vs general model vs embedding model)
- [ ] Request/response logging for audit

## Phase 3: Production Readiness (Deferred)

Not started — user scoped this local-dev-only for now. When it comes up:

- [ ] Containerization
- [ ] Tailnet hostname + dnsmasq entry on greencloud
- [ ] Webhook CI to self-hosted runner
- [ ] vault-monitor registration + Joker probe
- [ ] Auth and rate limiting

## Resolved: transformers is fast enough for now

Measured on this host — `qwen2.5-coder-7b`, 4-bit NF4, 200 tokens, post-warmup:
**33.3 tok/s**, 6.28 GB weights, 6.33 GB peak. That is in the same range Ollama
reaches on a 3060 with a 7B Q4 model, so the engine is not currently the
bottleneck and the migration below is not urgent. Revisit if concurrency (not
single-stream speed) becomes the complaint — that is where PagedAttention wins.

Note the measured 6.28 GB against an estimated 5.5 GB. Estimates in the registry
run low; treat them as a floor, not a budget.

## Open Question: Is transformers the right engine?

This repo uses HF `transformers` + `bitsandbytes` because that is what was asked
for. Two alternatives are genuinely stronger on a 12 GB card, and the choice is
worth revisiting before Phase 2:

- **llama.cpp / GGUF** — what Ollama itself runs underneath. Best quality-per-GB
  at 12 GB, mature Windows support, but not a `torch` stack.
- **vLLM** — far better throughput and KV-cache handling via PagedAttention, but
  Windows support is poor; realistically needs WSL2.

`transformers` is the most flexible and the easiest to run natively on Windows.
It is also the slowest of the three, with no continuous batching. That tradeoff
is accepted for Phase 1 and should be re-examined if throughput becomes the
complaint.

## Storage

Model cache lands in `.cache/huggingface/`. Budget ~5 GB per 7B model in 4-bit,
plus the original fp16 download if the model is quantized on the fly (~15 GB
transient). Pre-quantized checkpoints avoid the transient cost.
