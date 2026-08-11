"""HuggingFace Inference Providers client.

The router at `router.huggingface.co/v1` is OpenAI-compatible, so this is mostly
a pass-through. The parts that are not pass-through:

- The router picks a provider and may serve a VARIANT of what was asked for.
  Requesting `Qwen/Qwen2.5-7B-Instruct` came back as
  `Qwen/Qwen2.5-7B-Instruct-Turbo`. The served name is reported separately so
  the caller can see what actually ran.
- Token usage is read off the response and handed to the budget ledger, because
  it is the only reliable usage signal available (see budget.py).
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime

import httpx

from .config import settings

log = logging.getLogger(__name__)


class RemoteError(RuntimeError):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(f"HF router {status}: {detail}")
        self.status = status
        self.detail = detail


@dataclass
class ChatResult:
    """Everything one call tells us, not just the text.

    The router is far more forthcoming than it first appears. `x-inference-provider`
    names the provider that ACTUALLY served the request, which means cost can be
    computed exactly instead of assuming the priciest live provider. The timing
    headers separate provider compute from our own wall clock, so queueing is
    visible rather than folded into latency.
    """

    text: str
    served_model: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int = 0
    provider: str | None = None
    finish_reason: str | None = None
    request_id: str | None = None
    provider_ms: int | None = None
    queue_ms: int | None = None


def _timing(headers) -> tuple[int | None, int | None]:
    """(provider_ms, queue_ms) from the router's timing headers."""

    def parse(name: str):
        raw = headers.get(name)
        if not raw:
            return None
        try:
            # 3.11+ parses the trailing Z directly; no substitution needed.
            return datetime.fromisoformat(raw)
        except ValueError:
            return None

    received, start, end = parse("x-api-received"), parse("x-api-call-start"), parse("x-api-call-end")
    provider_ms = int((end - start).total_seconds() * 1000) if start and end else None
    queue_ms = int((start - received).total_seconds() * 1000) if received and start else None
    return provider_ms, queue_ms


def _token() -> str:
    """Resolve the HF token: env/.env first, then the CLI's stored login."""
    if settings.hf_token:
        return settings.hf_token
    try:
        from huggingface_hub import get_token

        tok = get_token()
    except Exception:  # noqa: BLE001 - hub import/lookup must never hard-fail startup
        tok = None
    if not tok:
        raise RemoteError(401, "no HF token: set HF_TOKEN or run `hf auth login`")
    return tok


def _headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {_token()}", "Content-Type": "application/json"}


async def list_models() -> dict:
    """Router catalogue. Carries per-provider pricing, which budget.py syncs."""
    async with httpx.AsyncClient(timeout=settings.hf_timeout_s) as c:
        r = await c.get(f"{settings.hf_router_url}/models", headers=_headers())
    if r.status_code != 200:
        raise RemoteError(r.status_code, r.text[:500])
    return r.json()


async def chat(
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> ChatResult:
    """One chat completion, with everything the router discloses about it."""
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
    }
    async with httpx.AsyncClient(timeout=settings.hf_timeout_s) as c:
        r = await c.post(
            f"{settings.hf_router_url}/chat/completions", headers=_headers(), json=payload
        )
    if r.status_code != 200:
        raise RemoteError(r.status_code, r.text[:500])
    data = r.json()
    usage = data.get("usage") or {}
    choice = data["choices"][0]
    msg = choice.get("message") or {}
    text = msg.get("content") or ""

    # Reasoning models (Ternary-Bonsai among them) put their chain of thought in
    # `reasoning_content` and only emit `content` at the very end. Run out of
    # max_tokens mid-thought and you get a perfectly valid 200 response with an
    # EMPTY string — silent, and maddening to debug downstream. Bonsai spent
    # 1290 completion tokens to produce 108 characters of answer, so this is the
    # normal case for it, not an edge case.
    if not text and msg.get("reasoning_content"):
        if choice.get("finish_reason") == "length":
            raise RemoteError(
                422,
                f"{model} is a reasoning model and hit max_tokens while still "
                f"thinking, so it returned no answer. Raise max_tokens "
                f"(1500+ works for Bonsai on short tasks).",
            )
        text = msg["reasoning_content"]

    provider_ms, queue_ms = _timing(r.headers)
    return ChatResult(
        text=text,
        served_model=data.get("model"),
        prompt_tokens=int(usage.get("prompt_tokens", 0)),
        completion_tokens=int(usage.get("completion_tokens", 0)),
        cached_tokens=int(usage.get("cached_tokens", 0) or 0),
        provider=r.headers.get("x-inference-provider"),
        finish_reason=choice.get("finish_reason"),
        request_id=r.headers.get("X-Request-ID"),
        provider_ms=provider_ms,
        queue_ms=queue_ms,
    )


async def chat_stream(
    model: str,
    messages: list[dict],
    max_tokens: int,
    temperature: float,
    top_p: float,
) -> AsyncIterator[tuple[str, dict | None]]:
    """Yields (text_delta, usage_or_None).

    The final SSE frame carries `usage`, which the caller must record. Streaming
    responses that are abandoned mid-flight therefore go UNBILLED in our ledger
    even though HF charges for them — a known undercount, noted in budget.py.
    """
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    async with httpx.AsyncClient(timeout=settings.hf_timeout_s) as c, c.stream(
        "POST", f"{settings.hf_router_url}/chat/completions", headers=_headers(), json=payload
    ) as r:
        if r.status_code != 200:
            body = (await r.aread()).decode(errors="replace")
            raise RemoteError(r.status_code, body[:500])
        async for line in r.aiter_lines():
            if not line.startswith("data: "):
                continue
            blob = line[6:].strip()
            if blob == "[DONE]":
                return
            try:
                chunk = json.loads(blob)
            except json.JSONDecodeError:
                continue
            usage = chunk.get("usage")
            choices = chunk.get("choices") or []
            delta = choices[0].get("delta", {}).get("content", "") if choices else ""
            if delta or usage:
                yield delta or "", usage


async def embed(model: str, texts: list[str]) -> tuple[list[list[float]], str | None, int]:
    """Returns (vectors, served_model, prompt_tokens).

    Embeddings do NOT go through the OpenAI-compatible router: `/v1/embeddings`
    returns 404. They use the hf-inference feature-extraction pipeline instead,
    which takes `inputs` (not `input`) and returns a bare nested array.

    That endpoint reports no usage block, so prompt_tokens comes back 0 and
    embedding calls land in the ledger with exact call counts but no token
    count. Budget accounting for embeddings is therefore weaker than for chat.
    """
    url = f"{settings.hf_inference_url}/models/{model}/pipeline/feature-extraction"
    async with httpx.AsyncClient(timeout=settings.hf_timeout_s) as c:
        r = await c.post(url, headers=_headers(), json={"inputs": texts})
    if r.status_code != 200:
        raise RemoteError(r.status_code, r.text[:500])
    vectors = r.json()
    if vectors and not isinstance(vectors[0], list):
        vectors = [vectors]  # single input comes back unnested

    # Locally estimated, because the endpoint reports none. Without this an
    # embedding model with no published price (bge-m3 is one) would be invisible
    # to BOTH guards — zero dollars and zero tokens — and a RAG job could index
    # a whole corpus completely unmetered. ~4 chars/token is crude but bounded,
    # and a rough number in the ledger beats a confident zero.
    est_tokens = sum(len(t) for t in texts) // 4 + len(texts)
    return vectors, model, est_tokens
