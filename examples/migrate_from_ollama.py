"""How a VaultWares project switches from Ollama to vault-inference.

Change the base URL and the model name to a role. Nothing else moves — both
speak OpenAI wire format.

    # before (Ollama, local 7B)
    base_url="http://localhost:11434/v1",  model="qwen2.5-coder:7b"

    # after (vault-inference -> HF, 32B and up)
    base_url="http://127.0.0.1:8000/v1",   model="code"

Always send X-VW-Project so spend is attributable per project. Without it the
call is recorded as "unknown", which makes a runaway loop hard to trace.

Stdlib only, so this runs anywhere without the `openai` package.
"""

import json
import urllib.request

BASE = "http://127.0.0.1:8000/v1"


def _post(path: str, payload: dict, project: str) -> dict:
    req = urllib.request.Request(
        f"{BASE}{path}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", "X-VW-Project": project},
    )
    with urllib.request.urlopen(req) as r:
        return json.load(r)


def chat(role: str, prompt: str, project: str, max_tokens: int = 256) -> str:
    out = _post(
        "/chat/completions",
        {
            "model": role,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        },
        project,
    )
    return out["choices"][0]["message"]["content"]


def embed(texts: list[str], project: str) -> list[list[float]]:
    out = _post("/embeddings", {"model": "embed", "input": texts}, project)
    return [d["embedding"] for d in out["data"]]


def budget() -> dict:
    with urllib.request.urlopen(f"{BASE}/budget") as r:
        return json.load(r)


if __name__ == "__main__":
    # vaultwares-decompile: recover meaningful names from minified JS
    print(
        chat(
            "code",
            "Rename the variables meaningfully and return only the code:\n"
            "function a(b,c){return b.filter(d=>d.e>c).map(d=>d.f)}",
            project="vaultwares-decompile",
        )
    )

    # vault-raggae: embeddings for retrieval, bilingual corpus
    vecs = embed(["deployment runbook", "guide de déploiement"], project="vault-raggae")
    print(f"\nembeddings: {len(vecs)} x {len(vecs[0])} dims")

    b = budget()
    print(
        f"\nspend today: ~${b['estimated_spend_usd']:.6f} of ${b['daily_budget_usd']:.2f} "
        f"({b['tokens_today']} tokens)"
    )
