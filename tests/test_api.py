"""Gateway tests. No network, no GPU.

`remote` is stubbed so the budget guard, role routing, attribution and wire
format are all checked without spending credits. Live behaviour against the
real router is covered by scripts/probe_hf.py.
"""

import json

import pytest
from fastapi.testclient import TestClient

from app import main
from app.budget import Budget, BudgetExceeded
from app.registry import resolve_remote
from app.remote import ChatResult


@pytest.fixture
def bud(tmp_path, monkeypatch):
    b = Budget(db_path=tmp_path / "b.sqlite")
    monkeypatch.setattr(main, "budget", b)
    return b


@pytest.fixture
def client(monkeypatch, bud):
    async def fake_chat(model, messages, max_tokens, temperature, top_p):
        return ChatResult(
            text="pong",
            served_model=f"{model}-Turbo",
            prompt_tokens=10,
            completion_tokens=5,
            provider="together",
            finish_reason="stop",
        )

    async def fake_embed(model, texts):
        return [[0.0, 1.0]] * len(texts), model, 3

    async def fake_stream(model, messages, max_tokens, temperature, top_p):
        yield "1", None
        yield "2", None
        yield "", {"prompt_tokens": 7, "completion_tokens": 2}

    async def fake_list_models():
        return {"data": []}

    monkeypatch.setattr(main.remote, "chat", fake_chat)
    monkeypatch.setattr(main.remote, "embed", fake_embed)
    monkeypatch.setattr(main.remote, "chat_stream", fake_stream)
    monkeypatch.setattr(main.remote, "list_models", fake_list_models)
    monkeypatch.setattr(main.settings, "sync_pricing_on_start", False)
    with TestClient(main.app) as c:
        yield c


# -- routing ---------------------------------------------------------------


def test_roles_map_to_hf_ids():
    assert "/" in resolve_remote("code")
    assert "/" in resolve_remote("general")


def test_default_roles_point_at_the_free_model():
    """The allowance is $2/month, so routine roles must not default to paid."""
    from app.registry import FREE_MODEL

    assert resolve_remote("code") == FREE_MODEL
    assert resolve_remote("general") == FREE_MODEL
    assert resolve_remote("code-paid") != FREE_MODEL


def test_raw_model_id_passes_through():
    assert resolve_remote("some-org/some-model") == "some-org/some-model"


def test_role_is_resolved_before_the_call(client, bud):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "code", "messages": [{"role": "user", "content": "x"}]},
    )
    assert r.status_code == 200
    # The ledger must record the resolved HF id, not the role string, or
    # per-model pricing can never be applied to it.
    rows = bud._conn.execute("SELECT model FROM spend").fetchall()
    assert rows and all("/" in row[0] for row in rows)
    assert all(row[0] != "code" for row in rows)


# -- wire format -----------------------------------------------------------


def test_chat_returns_served_model_not_requested(client):
    r = client.post(
        "/v1/chat/completions",
        json={"model": "code", "messages": [{"role": "user", "content": "x"}]},
    )
    body = r.json()
    # The router substitutes variants; callers need to see what actually ran.
    assert body["model"].endswith("-Turbo")
    assert body["usage"]["total_tokens"] == 15


def test_streaming_terminates_and_records_usage(client, bud):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "general",
            "messages": [{"role": "user", "content": "x"}],
            "stream": True,
        },
    )
    lines = [ln for ln in r.text.splitlines() if ln.startswith("data: ")]
    assert lines[-1] == "data: [DONE]"
    content = "".join(
        json.loads(ln[6:])["choices"][0]["delta"].get("content", "")
        for ln in lines
        if ln != "data: [DONE]"
    )
    assert content == "12"
    # Usage arrives in the final frame; it must reach the ledger.
    assert bud.status()["tokens_this_month"] == 9


def test_embeddings_shape(client):
    r = client.post("/v1/embeddings", json={"model": "embed", "input": ["a", "b"]})
    assert r.status_code == 200
    assert [d["index"] for d in r.json()["data"]] == [0, 1]


def test_empty_embedding_input_rejected(client):
    assert client.post("/v1/embeddings", json={"model": "embed", "input": []}).status_code == 400


# -- budget ----------------------------------------------------------------


def test_spend_is_attributed_per_project(client, bud):
    for proj in ("tech-oracle", "flowwer", "tech-oracle"):
        client.post(
            "/v1/chat/completions",
            json={"model": "code", "messages": [{"role": "user", "content": "x"}]},
            headers={"X-VW-Project": proj},
        )
    by = {p["project"]: p["calls"] for p in bud.status()["by_project"]}
    assert by == {"tech-oracle": 2, "flowwer": 1}


def test_missing_project_header_is_labelled_not_dropped(client, bud):
    client.post(
        "/v1/chat/completions",
        json={"model": "code", "messages": [{"role": "user", "content": "x"}]},
    )
    assert bud.status()["by_project"][0]["project"] == "unknown"


def test_budget_stop_blocks_paid_requests(client, bud, monkeypatch):
    """Uses a PAID role: the free roles deliberately bypass the guard."""
    monkeypatch.setattr(main.settings, "monthly_budget_usd", 1.0)
    monkeypatch.setattr(main.settings, "enable_local_fallback", False)
    paid = resolve_remote("code-paid")
    bud._pricing = {paid: {"input_per_mtok": 0.0, "output_per_mtok": 1e9, "free": False}}
    payload = {"model": "code-paid", "messages": [{"role": "user", "content": "x"}]}
    client.post("/v1/chat/completions", json=payload)
    # That one call is now priced past the cap; the next must be refused.
    r = client.post("/v1/chat/completions", json=payload)
    assert r.status_code == 503
    assert "budget" in r.json()["detail"].lower()


def test_paid_calls_are_serialised_so_the_cap_cannot_be_raced(client, bud, monkeypatch):
    """check() reads and record() writes only after the response returns.

    Without a gate, concurrent requests all pass the check against the same
    stale total and collectively blow the cap. Flagged by an automated review
    of this very file.
    """
    import asyncio as _asyncio

    monkeypatch.setattr(main.settings, "monthly_budget_usd", 1.0)
    monkeypatch.setattr(main.settings, "enable_local_fallback", False)
    paid = resolve_remote("code-paid")
    bud._pricing = {paid: {"input_per_mtok": 0.0, "output_per_mtok": 1e9, "free": False}}

    concurrent = 0
    peak = 0

    async def slow_chat(model, messages, max_tokens, temperature, top_p):
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        await _asyncio.sleep(0.02)
        concurrent -= 1
        return ChatResult(text="x", served_model=model, prompt_tokens=1, completion_tokens=1)

    monkeypatch.setattr(main.remote, "chat", slow_chat)
    payload = {"model": "code-paid", "messages": [{"role": "user", "content": "x"}]}
    codes = [client.post("/v1/chat/completions", json=payload).status_code for _ in range(3)]

    assert peak == 1, f"paid calls ran {peak} at a time; the cap can be raced"
    # First succeeds and blows the budget; the rest must be refused.
    assert codes[0] == 200
    assert codes[1:] == [503, 503]


def test_free_role_still_served_after_paid_budget_is_gone(client, bud, monkeypatch):
    """The whole point of routing to a free model by default."""
    monkeypatch.setattr(main.settings, "monthly_budget_usd", 1.0)
    monkeypatch.setattr(main.settings, "enable_local_fallback", False)
    paid = resolve_remote("code-paid")
    free = resolve_remote("free")
    bud._pricing = {
        paid: {"input_per_mtok": 0.0, "output_per_mtok": 1e9, "free": False},
        free: {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "free": True},
    }
    client.post(
        "/v1/chat/completions",
        json={"model": "code-paid", "messages": [{"role": "user", "content": "x"}]},
    )
    assert (
        client.post(
            "/v1/chat/completions",
            json={"model": "code-paid", "messages": [{"role": "user", "content": "x"}]},
        ).status_code
        == 503
    )
    ok = client.post(
        "/v1/chat/completions",
        json={"model": "free", "messages": [{"role": "user", "content": "x"}]},
    )
    assert ok.status_code == 200


def test_token_cap_fires_even_when_price_is_zero(bud, monkeypatch):
    """The dollar cap cannot catch an unpriced model. The token cap must."""
    monkeypatch.setattr(main.settings, "monthly_token_cap", 10)
    bud.record(
        project="p", model="m", served_model=None, prompt_tokens=20, completion_tokens=0
    )
    assert bud.spent_this_month() == 0.0  # unpriced -> no dollars recorded
    with pytest.raises(BudgetExceeded):
        bud.check()


def test_pricing_sync_uses_most_expensive_live_provider(bud):
    n = bud.sync_pricing(
        {
            "data": [
                {
                    "id": "org/m",
                    "providers": [
                        {"status": "live", "pricing": {"input": 0.1, "output": 0.2}},
                        {"status": "live", "pricing": {"input": 0.5, "output": 0.9}},
                        {"status": "staging", "pricing": {"input": 99.0, "output": 99.0}},
                    ],
                }
            ]
        }
    )
    assert n == 1
    # Most expensive LIVE provider wins; non-live is ignored. Undercounting is
    # the dangerous direction for a spend guard.
    assert bud._pricing["org/m"]["input_per_mtok"] == 0.5
    assert bud._pricing["org/m"]["output_per_mtok"] == 0.9
    assert bud._pricing["org/m"]["free"] is False


def test_model_is_free_only_when_every_live_provider_is_free(bud):
    bud.sync_pricing(
        {
            "data": [
                {
                    "id": "org/all-free",
                    "providers": [
                        {"status": "live", "is_free": True},
                        {"status": "live", "is_free": True},
                    ],
                },
                {
                    "id": "org/mixed",
                    "providers": [
                        {"status": "live", "is_free": True},
                        {"status": "live", "pricing": {"input": 1.0, "output": 2.0}},
                    ],
                },
            ]
        }
    )
    assert bud.is_free("org/all-free")
    # One paid provider means the router can bill us. Not free.
    assert not bud.is_free("org/mixed")


def test_free_models_bypass_the_budget_stop(bud, monkeypatch):
    """Free usage must survive budget exhaustion, or the fallback is useless."""
    monkeypatch.setattr(main.settings, "monthly_budget_usd", 0.0001)
    bud._pricing = {
        "paid/m": {"input_per_mtok": 1e6, "output_per_mtok": 1e6, "free": False},
        "free/m": {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "free": True},
    }
    bud.record(
        project="p", model="paid/m", served_model=None, prompt_tokens=1000, completion_tokens=0
    )
    with pytest.raises(BudgetExceeded):
        bud.check("paid/m")
    bud.check("free/m")  # must not raise


def test_free_tokens_do_not_count_against_the_token_cap(bud, monkeypatch):
    monkeypatch.setattr(main.settings, "monthly_token_cap", 100)
    bud._pricing = {"free/m": {"input_per_mtok": 0.0, "output_per_mtok": 0.0, "free": True}}
    bud.record(
        project="p", model="free/m", served_model=None, prompt_tokens=5000, completion_tokens=5000
    )
    assert bud.billable_tokens_this_month() == 0
    bud.check("free/m")


def test_cost_math(bud):
    bud._pricing = {"m": {"input_per_mtok": 0.06, "output_per_mtok": 0.20}}
    # 1M input at $0.06 + 1M output at $0.20
    cost, exact = bud.price_of("m", 1_000_000, 1_000_000)
    assert cost == pytest.approx(0.26)
    assert exact is False  # no provider given -> worst-case rate, not exact


def test_actual_provider_prices_exactly_not_worst_case(bud):
    """`x-inference-provider` names who served it, so guessing is unnecessary."""
    bud._pricing = {
        "m": {
            "input_per_mtok": 9.0,  # worst-case across providers
            "output_per_mtok": 9.0,
            "free": False,
            "providers": {
                "cheapo": {"input_per_mtok": 1.0, "output_per_mtok": 1.0},
                "spendy": {"input_per_mtok": 9.0, "output_per_mtok": 9.0},
            },
        }
    }
    cost, exact = bud.price_of("m", 1_000_000, 0, provider="cheapo")
    assert (cost, exact) == (pytest.approx(1.0), True)

    # Unknown provider must NOT silently price at zero — fall back to worst case.
    cost, exact = bud.price_of("m", 1_000_000, 0, provider="never-heard-of-it")
    assert (cost, exact) == (pytest.approx(9.0), False)


def test_unpriced_reporting_reflects_pricing_not_history(bud):
    """A $0 row from before the first sync must not be reported as unpriced."""
    bud.record(project="p", model="m", served_model=None, prompt_tokens=5, completion_tokens=5)
    assert bud.status()["unknown_price_models"] == ["m"]
    bud._pricing = {"m": {"input_per_mtok": 1.0, "output_per_mtok": 1.0}}
    assert bud.status()["unknown_price_models"] == []


# -- provisional cost / hourly settle --------------------------------------


def test_embedding_cost_is_provisional_not_a_guess(client, bud):
    client.post("/v1/embeddings", json={"model": "embed", "input": ["a"]})
    rows = bud.provisional_rows(kind="embedding")
    assert len(rows) == 1
    # Recorded at zero, flagged as unfinished, NOT estimated. Embeddings are
    # billed by time and a guess would be indistinguishable from a real figure.
    assert bud.status()["provisional_rows"] == 1
    assert bud.spent_this_month() == 0.0


def test_settle_replaces_provisional_cost_and_splits_it(bud):
    for rid in ("r1", "r2"):
        bud.record(
            project="vault-raggae", model="BAAI/bge-m3", served_model=None,
            prompt_tokens=10, completion_tokens=0, kind="embedding",
            cost_state="provisional",
        )
        bud._conn.execute("UPDATE spend SET request_id = ? WHERE request_id IS NULL", (rid,))
    bud._conn.commit()

    n = bud.settle(request_ids=["r1", "r2"], cost_usd=0.004)
    assert n == 2
    assert bud.spent_this_month() == pytest.approx(0.004)
    assert bud.status()["provisional_rows"] == 0


def test_settle_never_rewrites_a_settled_row(bud):
    bud.record(
        project="p", model="m", served_model=None, prompt_tokens=1,
        completion_tokens=0, kind="embedding", cost_state="provisional",
    )
    bud._conn.execute("UPDATE spend SET request_id = 'r1'")
    bud._conn.commit()
    assert bud.settle(request_ids=["r1"], cost_usd=0.01) == 1
    # A second pass must be a no-op, or an at-least-once drain double-counts.
    assert bud.settle(request_ids=["r1"], cost_usd=0.01) == 0
    assert bud.spent_this_month() == pytest.approx(0.01)


# -- telemetry privacy ------------------------------------------------------


def test_scrub_drops_anything_not_allowlisted():
    from app.telemetry import scrub

    dirty = {
        "model": "org/m",
        "prompt": "my private prompt",
        "user_ip": "1.2.3.4",
        "hf_username": "someone",
        "cwd": "C:/Users/Administrator/secret",
        "prompt_tokens": 10,
    }
    clean = scrub(dirty)
    assert clean == {"model": "org/m", "prompt_tokens": 10}
    # Explicitly assert the dangerous ones are gone, so a future allowlist edit
    # that re-admits them fails here rather than in production.
    for banned in ("prompt", "user_ip", "hf_username", "cwd"):
        assert banned not in clean


def test_public_surfaces_cannot_report_internal_estate():
    from app.telemetry import scrub

    payload = {"model": "org/m", "host": "clopeux-desktop", "project": "vault-raggae"}
    assert scrub(payload, public_surface=True) == {"model": "org/m"}
    # Internal senders may still report them.
    assert scrub(payload)["host"] == "clopeux-desktop"


def test_record_builder_silently_drops_disallowed_fields():
    from app.telemetry import Record

    r = Record(kind="inference", source="vault-inference").set(
        model="org/m", prompt_tokens=5, prompt="leak me"
    )
    out = r.to_dict()
    assert "prompt" not in out
    assert out["model"] == "org/m"
    assert out["cost_state"] == "settled"


# -- auth ------------------------------------------------------------------


def test_auth_enforced_when_enabled(client, monkeypatch):
    monkeypatch.setattr(main.settings, "require_auth", True)
    monkeypatch.setattr(main.settings, "api_key", "secret")
    payload = {"model": "code", "messages": [{"role": "user", "content": "x"}]}
    assert client.post("/v1/chat/completions", json=payload).status_code == 401
    ok = client.post("/v1/chat/completions", json=payload, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
