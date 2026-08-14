"""Bridge from this gateway's spend ledger to the shared model-run recorder.

Every remote call already funnels through ``budget.record()`` with the full set
of facts — project, served model, the provider that actually answered, timing
split, token counts, exact cost. Emitting the run record from there rather than
from each endpoint means the streaming path, the non-streaming path, and
embeddings are all covered by one call site that cannot drift out of step with
the ledger.

The ADK recorder is imported softly. vault-inference does not vendor
vaultwares-adk as a submodule yet, and an inference gateway must not fail to
start because a telemetry package is missing.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

_record_run = None
_available: bool | None = None


def _disabled() -> bool:
    """Kill switch, checked on every call rather than cached.

    Exists because `budget.record()` emits telemetry, and the budget tests drive
    it with deliberately absurd prices ($1e9/Mtok) to trip the cap. Those runs
    were reaching the production recorder and injecting thousands of fake
    dollars into the real dashboard — the totals read $24,000 against actual
    spend of a fraction of a cent.

    Not cached, so a test can flip it after import without fighting module
    state. `tests/conftest.py` sets it for the whole suite.
    """
    return os.environ.get("VW_TELEMETRY_DISABLED", "").strip().lower() in {"1", "true", "yes"}


def _load() -> bool:
    """Resolve vaultwares_adk.telemetry.record_run once, tolerating absence."""
    global _record_run, _available
    if _disabled():
        return False
    if _available is not None:
        return _available

    # Prefer an installed package; fall back to the sibling checkout so this
    # works before the submodule lands.
    candidates = [
        os.environ.get("VW_ADK_PATH"),
        str(Path(__file__).resolve().parents[2] / "vaultwares-adk"),
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_dir() and candidate not in sys.path:
            sys.path.insert(0, candidate)

    try:
        from vaultwares_adk.telemetry import record_run  # type: ignore

        _record_run = record_run
        _available = True
    except Exception:
        _record_run = None
        _available = False
    return _available


def emit_run(
    *,
    project: str,
    model: str,
    served_model: str | None,
    kind: str,
    prompt_tokens: int,
    completion_tokens: int,
    cached_tokens: int,
    latency_ms: int,
    provider: str | None,
    finish_reason: str | None,
    request_id: str | None,
    provider_ms: int | None,
    queue_ms: int | None,
    cost_usd: float,
    priced_exactly: bool,
    cost_state: str,
    is_free: bool,
    backend: str = "hf-router",
    status: str = "ok",
    error_class: str | None = None,
) -> None:
    """Record one gateway call. Never raises, never blocks."""
    if not _load() or _record_run is None:
        return
    try:
        _record_run(
            provider="huggingface",
            runtime="hf-inference" if backend == "hf-router" else backend,
            model=model,
            served_model=served_model,
            # The HF router names the provider that actually answered
            # (`together`, `fireworks`, …). That is a different axis from
            # `provider` above, which is who we bought it from.
            upstream_provider=provider,
            task="embedding" if kind == "embedding" else "chat",
            project=project,
            duration_ms=float(latency_ms) if latency_ms else None,
            provider_ms=float(provider_ms) if provider_ms is not None else None,
            queue_ms=float(queue_ms) if queue_ms is not None else None,
            input_tokens=prompt_tokens or None,
            output_tokens=completion_tokens or None,
            cached_input_tokens=cached_tokens or None,
            finish_reason=finish_reason,
            request_id=request_id,
            cost_usd=cost_usd,
            priced_exactly=priced_exactly,
            cost_state=cost_state,
            is_free=is_free,
            backend=backend,
            status=status,
            error_class=error_class,
            service="vault-inference",
        )
    except Exception:
        # Telemetry is never allowed to break a served request.
        pass


def emit_local_run(
    *,
    project: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    latency_ms: int,
    backend: str,
    load_ms: float | None = None,
    why: str | None = None,
    status: str = "ok",
    error_class: str | None = None,
) -> None:
    """Record a local-GPU fallback run, so local and remote sit in one series."""
    if not _load() or _record_run is None:
        return
    try:
        _record_run(
            provider="local",
            runtime=backend,
            model=model,
            task="chat",
            project=project,
            service="vault-inference",
            duration_ms=float(latency_ms) if latency_ms else None,
            load_ms=load_ms,
            input_tokens=prompt_tokens or None,
            output_tokens=completion_tokens or None,
            # Local weights cost nothing, and that is a real zero rather than a
            # missing measurement — the free-vs-paid split depends on it.
            cost_usd=0.0,
            priced_exactly=True,
            is_free=True,
            status=status,
            error_class=error_class,
            fallback_reason=why,
        )
    except Exception:
        pass


def settle_costs(*, request_ids: list, cost_usd: float,
                 billing_source: str | None = "hf-embeddings") -> None:
    """Tell the telemetry store a provisional cost has settled.

    Fire-and-forget on a background thread: reconciliation runs on an hourly
    pass and must not block it on a network round-trip, and a failure here is
    recoverable — the rows stay provisional and the next pass retries them.
    """
    if not request_ids:
        return
    if _disabled() or not _load():
        return

    import json
    import threading
    from urllib.request import Request, urlopen

    api = os.environ.get("VW_API_URL") or "https://api.vaultwares.ca"
    key = os.environ.get("VW_TELEMETRY_API_KEY", "")
    body = json.dumps({
        "request_ids": [str(r) for r in request_ids],
        "cost_usd": float(cost_usd),
        "billing_source": billing_source,
    }).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if key:
        headers["x-api-key"] = key

    def _post() -> None:
        try:
            request = Request(
                f"{api.rstrip('/')}/api/telemetry/ai-runs/settle",
                data=body, headers=headers, method="POST",
            )
            with urlopen(request, timeout=10):
                pass
        except Exception:
            pass

    threading.Thread(target=_post, name="vw-settle", daemon=True).start()


def emit_rejection(*, project: str, model: str, reason: str, kind: str = "chat") -> None:
    """Record a request the budget guard turned away.

    Recorded as `rejected`, not `error`: it is a policy outcome, and folding it
    into the failure rate would blame the model for a spending cap.
    """
    if not _load() or _record_run is None:
        return
    try:
        _record_run(
            provider="huggingface",
            runtime="hf-inference",
            model=model,
            task="embedding" if kind == "embedding" else "chat",
            project=project,
            service="vault-inference",
            status="rejected",
            error_class="BudgetExceeded",
            error_message=reason,
            cost_usd=0.0,
        )
    except Exception:
        pass
