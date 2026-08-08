"""Throughput benchmark.

The smoke test's tok/s is meaningless — a handful of tokens is dominated by
warmup. This generates enough tokens for the steady-state rate to show, which is
the number that decides whether `transformers` is fast enough or whether this
should move to llama.cpp / vLLM (see ROADMAP).

    .\\.venv\\Scripts\\python.exe scripts\\bench.py [alias] [n_tokens]
"""

import sys
import time

import torch

sys.path.insert(0, ".")

from app.engine import engine

alias = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-coder-7b"
n_tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 200

engine.ensure(alias)
free, total = torch.cuda.mem_get_info()
print(f"model={alias} weights_vram={(total - free) / 1024**3:.2f} GB")

prompt = [{"role": "user", "content": "Write a Python function that merges two sorted lists."}]

# Warmup so the timed run measures steady state, not CUDA graph/kernel init.
engine.generate(alias, prompt, max_tokens=16, temperature=0.0, top_p=1.0)

t0 = time.time()
text, p_tok, c_tok = engine.generate(alias, prompt, max_tokens=n_tokens, temperature=0.0, top_p=1.0)
elapsed = time.time() - t0

free, total = torch.cuda.mem_get_info()
print(f"prompt_tokens={p_tok} completion_tokens={c_tok} elapsed={elapsed:.2f}s")
print(f"THROUGHPUT: {c_tok / elapsed:.1f} tok/s")
print(f"peak_vram={(total - free) / 1024**3:.2f} GB of {total / 1024**3:.2f} GB")
print(f"--- first 200 chars ---\n{text[:200]}")
