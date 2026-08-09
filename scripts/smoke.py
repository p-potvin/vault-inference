"""End-to-end smoke test against the real GPU.

Proves the full path: load -> quantize -> chat template -> generate -> decode,
and reports measured VRAM rather than the registry's estimate.

    .\\.venv\\Scripts\\python.exe scripts\\smoke.py [model-alias]
"""

import sys
import time

import torch

sys.path.insert(0, ".")

from app.engine import engine

alias = sys.argv[1] if len(sys.argv) > 1 else "qwen2.5-0.5b"

print(f"== smoke: {alias} ==")
print("before:", engine.status())

t0 = time.time()
engine.ensure(alias)
load_s = time.time() - t0

free, total = torch.cuda.mem_get_info()
print(f"loaded in {load_s:.1f}s | vram used {(total - free) / 1024**3:.2f} GB")

msgs = [{"role": "user", "content": "Reply with exactly the word: pong"}]
t0 = time.time()
text, p_tok, c_tok = engine.generate(alias, msgs, max_tokens=16, temperature=0.0, top_p=1.0)
gen_s = time.time() - t0

print(f"prompt_tokens={p_tok} completion_tokens={c_tok}")
print(f"gen {gen_s:.2f}s -> {c_tok / gen_s if gen_s else 0:.1f} tok/s")
print("output:", repr(text.strip()))

free, total = torch.cuda.mem_get_info()
print(f"peak vram used {(total - free) / 1024**3:.2f} GB of {total / 1024**3:.2f} GB")

assert text.strip(), "model returned empty output"
print("== PASS ==")
