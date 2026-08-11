"""vault-inference gateway.

Primary path: HuggingFace Inference Providers, spending the daily credit
allowance across models far larger than this host could run.

Fallback path: the local 12 GB GPU, used when the budget is spent or HF is
unreachable, so consumers degrade instead of failing.

Consumers speak OpenAI wire format and address a ROLE ("code", "general",
"reasoning", "embed") rather than a model id, so models can be swapped centrally.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

from . import remote, run_telemetry
from .budget import BudgetExceeded, budget
from .config import settings
from .registry import (
    REASONING_MIN_TOKENS,
    REASONING_MODELS,
    REMOTE_ROLES,
    resolve_remote,
)
from .schemas import (
    ChatRequest,
    ChatResponse,
    Choice,
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResponse,
    Message,
    Usage,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("vault-inference")


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.budget_db.parent.mkdir(parents=True, exist_ok=True)

    if settings.sync_pricing_on_start:
        try:
            n = budget.sync_pricing(await remote.list_models())
            log.info("synced pricing for %d models from the router", n)
        except Exception as e:  # noqa: BLE001 - stale prices beat refusing to boot
            log.warning("pricing sync failed, using cached prices: %s", e)

    st = budget.status()
    log.info(
        "budget: ~$%.4f of $%.2f used THIS MONTH (%d calls, %d tokens). Free model: %s",
        st["estimated_spend_usd"],
        st["monthly_budget_usd"],
        st["calls"],
        st["tokens_this_month"],
        REMOTE_ROLES.get("free", "none"),
    )
    yield


app = FastAPI(title="vault-inference", version="0.2.0", lifespan=lifespan)


async def auth(x_api_key: str | None = Header(default=None)) -> None:
    if not settings.require_auth:
        return
    if not settings.api_key or x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


# Serialises PAID remote calls. `budget.check()` reads the ledger and
# `budget.record()` writes it only after the response returns, so the two are not
# atomic: without this, N concurrent requests all pass the check against the same
# stale total and collectively blow the cap. Holding paid calls to one in flight
# bounds the overshoot at exactly one request, which is what budget.py claims.
# Free models are deliberately not gated — they cannot overspend, and serialising
# them would throttle the path meant to absorb load once the budget is gone.
_paid_gate = asyncio.Semaphore(1)


def _project(header: str | None) -> str:
    """Which VaultWares project is spending. Enables per-project attribution."""
    return (header or "unknown").strip()[:64]


@asynccontextmanager
async def _spend_gate(model_id: str):
    if budget.is_free(model_id):
        yield
        return
    async with _paid_gate:
        yield


def _effective_max_tokens(model_id: str, requested: int) -> int:
    """Raise max_tokens for reasoning models that would otherwise return nothing.

    These models spend their budget on `reasoning_content` and only emit
    `content` at the end. Asked for 200 tokens, Bonsai returned a valid 200 OK
    with an empty string. Silently answering nothing is worse than quietly
    spending a few more tokens, and the free model is the one most affected.
    """
    if model_id in REASONING_MODELS and requested < REASONING_MIN_TOKENS:
        log.info(
            "raising max_tokens %d -> %d for reasoning model %s",
            requested,
            REASONING_MIN_TOKENS,
            model_id,
        )
        return REASONING_MIN_TOKENS
    return requested


@app.get("/health")
async def health() -> dict:
    out: dict = {"budget": budget.status(), "roles": REMOTE_ROLES}
    if settings.enable_local_fallback:
        try:
            from .engine import engine

            out["local"] = engine.status()
        except Exception as e:  # noqa: BLE001 - local GPU is optional, never fail health
            out["local"] = {"available": False, "error": str(e)[:200]}
    else:
        out["local"] = {"available": False, "reason": "disabled"}
    return out


@app.get("/v1/models")
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [
            {"id": role, "object": "model", "hf_id": hf_id, "backend": "hf-remote"}
            for role, hf_id in REMOTE_ROLES.items()
        ],
    }


@app.get("/v1/budget")
async def get_budget() -> dict:
    return budget.status()


@app.post("/v1/budget/sync-pricing")
async def sync_pricing() -> dict:
    """Refresh prices from the router. Provider pricing changes; this is cheap."""
    try:
        n = budget.sync_pricing(await remote.list_models())
    except remote.RemoteError as e:
        raise HTTPException(status_code=e.status, detail=e.detail) from e
    return {"priced_models": n}


async def _local_fallback(req: ChatRequest, messages: list[dict], why: str, project: str):
    """Serve from the local GPU. Returns None if unavailable."""
    if not settings.enable_local_fallback:
        return None
    try:
        from .engine import engine, run_blocking
        from .registry import REGISTRY, local_weights_present

        alias = req.model if req.model in REGISTRY else "qwen2.5-coder-7b"

        # Never let a fallback trigger a multi-GB download. The caller is
        # already waiting on a failed request; making them wait minutes more
        # for weights is worse than telling them the remote is down.
        if not local_weights_present(alias):
            log.warning("local fallback skipped: %s not downloaded yet", alias)
            return None

        log.warning("falling back to local %s (%s)", alias, why)
        t0 = time.perf_counter()
        result = await run_blocking(
            engine.generate, alias, messages, req.max_tokens, req.temperature, req.top_p
        )
        _, p_tok, c_tok = result
        # Local runs go into the SAME series as remote ones, which is the point:
        # "how often did HF fail and the 3060 cover for it" is only answerable
        # if both sides are recorded. `why` carries the reason across.
        run_telemetry.emit_local_run(
            project=project,
            model=alias,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            latency_ms=int((time.perf_counter() - t0) * 1000),
            backend="transformers",
            why=why,
        )
        return result
    except Exception as e:  # noqa: BLE001 - fallback failing must surface the original cause
        log.error("local fallback failed: %s", e)
        return None


@app.post("/v1/chat/completions", dependencies=[Depends(auth)])
async def chat(req: ChatRequest, x_vw_project: str | None = Header(default=None)):
    messages = [m.model_dump() for m in req.messages]
    project = _project(x_vw_project)
    model_id = resolve_remote(req.model)

    if req.stream:
        return StreamingResponse(
            _sse(req, messages, model_id, project), media_type="text/event-stream"
        )

    budget_error: str | None = None
    max_tokens = _effective_max_tokens(model_id, req.max_tokens)
    try:
        async with _spend_gate(model_id):
            budget.check(model_id)
            t0 = time.perf_counter()
            res = await remote.chat(
                model_id, messages, max_tokens, req.temperature, req.top_p
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            budget.record(
                project=project,
                model=model_id,
                served_model=res.served_model,
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                latency_ms=latency_ms,
                provider=res.provider,
                finish_reason=res.finish_reason,
                request_id=res.request_id,
                provider_ms=res.provider_ms,
                queue_ms=res.queue_ms,
                cached_tokens=res.cached_tokens,
            )
        return ChatResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=res.served_model or model_id,
            choices=[
                Choice(
                    message=Message(role="assistant", content=res.text),
                    finish_reason=res.finish_reason or "stop",
                )
            ],
            usage=Usage(
                prompt_tokens=res.prompt_tokens,
                completion_tokens=res.completion_tokens,
                total_tokens=res.prompt_tokens + res.completion_tokens,
            ),
        )
    except BudgetExceeded as e:
        budget_error = str(e)
        # A refusal is a real outcome for the project that hit it. Without this,
        # "why did my job stop producing" has no answer in the dashboard.
        run_telemetry.emit_rejection(project=project, model=model_id, reason=str(e))
    except remote.RemoteError as e:
        # Only fall back when the REMOTE is genuinely unavailable. A 4xx is our
        # own request being wrong (bad auth, bad model, max_tokens too low for a
        # reasoning model) and falling back hides the fix — it once kicked off a
        # multi-minute model download instead of returning a one-line error.
        if e.status < 500:
            raise HTTPException(status_code=e.status, detail=e.detail) from e
        budget_error = str(e)

    local = await _local_fallback(req, messages, budget_error or "remote failed", project)
    if local is None:
        raise HTTPException(status_code=503, detail=budget_error or "remote and local both failed")
    text, p_tok, c_tok = local
    return ChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model="local-fallback",
        choices=[Choice(message=Message(role="assistant", content=text))],
        usage=Usage(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=p_tok + c_tok),
    )


async def _sse(req: ChatRequest, messages: list[dict], model_id: str, project: str):
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    def frame(delta: dict, finish: str | None = None, model: str = model_id) -> str:
        return "data: " + json.dumps(
            {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            }
        ) + "\n\n"

    try:
        budget.check(model_id)
    except BudgetExceeded as e:
        run_telemetry.emit_rejection(project=project, model=model_id, reason=str(e))
        yield frame({"role": "assistant"})
        yield frame({"content": f"[budget] {e}"}, finish="stop")
        yield "data: [DONE]\n\n"
        return

    yield frame({"role": "assistant"})
    final_usage: dict | None = None
    max_tokens = _effective_max_tokens(model_id, req.max_tokens)
    try:
        async for delta, usage in remote.chat_stream(
            model_id, messages, max_tokens, req.temperature, req.top_p
        ):
            if usage:
                final_usage = usage
            if delta:
                yield frame({"content": delta})
    except remote.RemoteError as e:
        yield frame({"content": f"\n[remote error] {e.detail[:200]}"}, finish="stop")
        yield "data: [DONE]\n\n"
        return
    finally:
        # Record whatever the provider reported. If the client vanished before
        # the usage frame arrived, this undercounts — see budget.py.
        if final_usage:
            budget.record(
                project=project,
                model=model_id,
                served_model=None,
                prompt_tokens=int(final_usage.get("prompt_tokens", 0)),
                completion_tokens=int(final_usage.get("completion_tokens", 0)),
            )

    yield frame({}, finish="stop")
    yield "data: [DONE]\n\n"


@app.post("/v1/embeddings", dependencies=[Depends(auth)])
async def embeddings(
    req: EmbeddingRequest, x_vw_project: str | None = Header(default=None)
) -> EmbeddingResponse:
    texts = [req.input] if isinstance(req.input, str) else req.input
    if not texts:
        raise HTTPException(status_code=400, detail="input must not be empty")

    model_id = resolve_remote(req.model)
    try:
        budget.check(model_id)
        t0 = time.perf_counter()
        vectors, served, p_tok = await remote.embed(model_id, texts)
        budget.record(
            project=_project(x_vw_project),
            model=model_id,
            served_model=served,
            prompt_tokens=p_tok,
            completion_tokens=0,
            kind="embedding",
            latency_ms=int((time.perf_counter() - t0) * 1000),
            # Embeddings are billed by time, which is not knowable now. Recorded
            # at $0 and corrected by the hourly settle pass, rather than guessed.
            cost_state="provisional",
        )
    except BudgetExceeded as e:
        run_telemetry.emit_rejection(
            project=_project(x_vw_project), model=model_id, reason=str(e), kind="embedding"
        )
        raise HTTPException(status_code=503, detail=str(e)) from e
    except remote.RemoteError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    return EmbeddingResponse(
        data=[EmbeddingItem(index=i, embedding=v) for i, v in enumerate(vectors)],
        model=served or model_id,
    )
