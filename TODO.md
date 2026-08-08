# TODO

## Blocking — must clear before this replaces Ollama anywhere

- [x] Verify a real generation end-to-end on GPU — PASS, 6.28 GB measured
- [x] Measure tokens/sec for qwen2.5-coder-7b at 4-bit — 33.3 tok/s, comparable
      to Ollama on this card, so no engine change needed
- [x] Flash-attention question — settled on `sdpa`, which ships inside torch and
      needs no Windows wheel. The Qwen SWA warning is spurious
      (`use_sliding_window: False`).
- [ ] Measure VRAM for the remaining registry entries. Only the 7B coder has a
      measured number; the rest are calculated and ran ~15% low on the one case
      we checked.
- [ ] Decide whether an idle-eviction timer is needed. A resident 7B holds 6.3 GB
      indefinitely, which matters if ComfyUI or Ollama also want the card.

## Next

- [ ] Schema-constrained JSON output. vaultwares-identity-manager and
      vaultwares-toolkit both need parseable structure, and prompt-only JSON
      coaxing fails often enough to matter at volume.
- [ ] Single-flight request queue with a bounded wait, so a second caller gets a
      queued response rather than an OOM.
- [ ] Per-consumer model routing config, so each project names a role
      ("code", "general", "embed") instead of hardcoding a model alias.
- [ ] `pytest` smoke suite that runs without a GPU (mock the engine) so CI is
      possible later.

## Deferred

- [ ] Pre-quantized checkpoints to skip the transient fp16 download
- [ ] Everything in ROADMAP Phase 3 (deployment) — explicitly out of scope now

## Consumer migration checklist

Each of these currently calls Ollama and would need its base URL repointed at
`http://127.0.0.1:8000/v1`. None have been touched yet — this is a list of
candidates, not completed work.

- [ ] tech-oracle
- [ ] RAG setup / vault-raggae
- [ ] vaultwares-identity-manager
- [ ] flowwer
- [ ] vaultwares-cli / GUI script generation
- [ ] vaultwares-decompile
- [ ] vaultwares-toolkit
