"""Monthly spend guard.

The allowance is ~$2 PER MONTH. That is not much: two or three careless
full-context calls to a paid reasoning model can eat a noticeable slice of it.
Prefer free models (see registry.FREE_MODEL) for anything routine.

Why this guard exists at all: HF publishes no usable real-time credit figure.
No quota headers on the router response, nothing in `whoami-v2`, and the
dashboard lags. The account is prepaid with `canPay: true`.

There is also a $1.50 cap set on the HF account itself. That is a real backstop
but a slow one — the identical setup on Gemini AI Studio allowed 18M tokens and
$38 through before the platform cap engaged. Provider-side caps stop the bleeding
late. This guard is meant to stop it early, which is the whole point of it being
local.

Three states a model can be in, kept distinct on purpose:

- **priced** — the router publishes a rate. Dollars are counted exactly from
  token usage.
- **free** — the router reports `is_free`. Exempt from both caps, still fully
  tracked for stats.
- **unknown** — no price and not marked free. Counted against the token cap,
  because "we could not find a price" must never be treated as "it is free".

What is exact and what is not:

- Token counts from chat are EXACT, taken from the provider's `usage` block.
- Prices are REAL, synced from the router's `/v1/models`. Where several live
  providers serve a model the most expensive is assumed, since the router picks
  per request without saying so in advance.
- The dollar total is still an ESTIMATE: it is our arithmetic, not HF billing.
- **Embeddings are the weak spot.** The feature-extraction endpoint reports no
  usage, and embedding models are most likely billed by TIME rather than tokens,
  so a token estimate cannot model their cost at all. What we record for them is
  a volume proxy for spotting runaway jobs, not a cost figure. Treat embedding
  spend as unmeasured and be careful with it.

Two known undercounts, both accepted:

- A request is recorded only AFTER it returns, so one in-flight call can cross
  the line.
- An abandoned stream never delivers its usage frame, so it goes unbilled here
  while HF still charges for it.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from . import run_telemetry
from .config import settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS spend (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    ts            TEXT    NOT NULL,
    day           TEXT    NOT NULL,
    month         TEXT    NOT NULL DEFAULT '',
    project       TEXT    NOT NULL DEFAULT 'unknown',
    model         TEXT    NOT NULL,
    served_model  TEXT,
    kind          TEXT    NOT NULL DEFAULT 'chat',
    is_free       INTEGER NOT NULL DEFAULT 0,
    latency_ms    INTEGER NOT NULL DEFAULT 0,
    provider      TEXT,
    finish_reason TEXT,
    request_id    TEXT,
    provider_ms   INTEGER,
    queue_ms      INTEGER,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    priced_exactly INTEGER NOT NULL DEFAULT 0,
    -- 'settled' or 'provisional'. Embeddings are billed by time and only become
    -- knowable after the fact, so their cost is corrected by a later pass
    -- rather than guessed at write time.
    cost_state    TEXT    NOT NULL DEFAULT 'settled',
    prompt_tokens     INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd      REAL    NOT NULL DEFAULT 0.0
);
"""

# Indexes are created AFTER _migrate(), not in _SCHEMA. On a database written by
# an older version the table already exists without `month`, and indexing a
# column that is not there yet fails the whole script.
_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_spend_day ON spend(day);
CREATE INDEX IF NOT EXISTS idx_spend_month ON spend(month);
"""


class BudgetExceeded(RuntimeError):
    def __init__(self, spent: float, limit: float, reason: str = "") -> None:
        super().__init__(
            f"monthly budget reached: ~${spent:.4f} of ${limit:.2f} estimated "
            f"spent this month{'; ' + reason if reason else ''}. "
            f"Free models are still available."
        )
        self.spent = spent
        self.limit = limit


class Budget:
    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or settings.budget_db
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._conn.executescript(_INDEXES)
        self._conn.commit()
        self._pricing = self._load_pricing()

    def _migrate(self) -> None:
        """Add columns introduced after the first schema. Cheap and idempotent."""
        have = {r[1] for r in self._conn.execute("PRAGMA table_info(spend)")}
        for col, ddl in (
            ("month", "ALTER TABLE spend ADD COLUMN month TEXT NOT NULL DEFAULT ''"),
            ("kind", "ALTER TABLE spend ADD COLUMN kind TEXT NOT NULL DEFAULT 'chat'"),
            ("is_free", "ALTER TABLE spend ADD COLUMN is_free INTEGER NOT NULL DEFAULT 0"),
            ("latency_ms", "ALTER TABLE spend ADD COLUMN latency_ms INTEGER NOT NULL DEFAULT 0"),
            ("provider", "ALTER TABLE spend ADD COLUMN provider TEXT"),
            ("finish_reason", "ALTER TABLE spend ADD COLUMN finish_reason TEXT"),
            ("request_id", "ALTER TABLE spend ADD COLUMN request_id TEXT"),
            ("provider_ms", "ALTER TABLE spend ADD COLUMN provider_ms INTEGER"),
            ("queue_ms", "ALTER TABLE spend ADD COLUMN queue_ms INTEGER"),
            (
                "cached_tokens",
                "ALTER TABLE spend ADD COLUMN cached_tokens INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "priced_exactly",
                "ALTER TABLE spend ADD COLUMN priced_exactly INTEGER NOT NULL DEFAULT 0",
            ),
            (
                "cost_state",
                "ALTER TABLE spend ADD COLUMN cost_state TEXT NOT NULL DEFAULT 'settled'",
            ),
        ):
            if col not in have:
                self._conn.execute(ddl)
        self._conn.execute("UPDATE spend SET month = substr(day, 1, 7) WHERE month = ''")

    # -- pricing -----------------------------------------------------------

    def _load_pricing(self) -> dict:
        path = self.db_path.parent / "pricing.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def sync_pricing(self, models_payload: dict) -> int:
        """Rebuild the price cache from a router /v1/models response.

        Where several live providers serve one model, the MOST EXPENSIVE is
        recorded: the router picks per request and does not say in advance, so
        pricing off the cheapest would systematically undercount. A spend guard
        should err toward stopping early.

        A model counts as free only when every live provider reports `is_free`.
        One paid provider in the list means it can be billed.
        """
        prices: dict[str, dict] = {}
        for entry in models_payload.get("data", []):
            model_id = entry.get("id")
            if not model_id:
                continue
            best_in = best_out = None
            live = [p for p in (entry.get("providers") or []) if p.get("status") == "live"]
            for prov in live:
                p = prov.get("pricing") or {}
                pin, pout = p.get("input"), p.get("output")
                if pin is None and pout is None:
                    continue
                best_in = max(best_in or 0.0, float(pin or 0.0))
                best_out = max(best_out or 0.0, float(pout or 0.0))
            all_free = bool(live) and all(p.get("is_free") for p in live)
            if best_in is None and best_out is None and not all_free:
                continue
            # Per-provider rates too. The response header `x-inference-provider`
            # names who actually served a request, so cost can be computed
            # exactly rather than falling back to the worst-case rate above.
            by_provider = {
                p["provider"]: {
                    "input_per_mtok": float((p.get("pricing") or {}).get("input") or 0.0),
                    "output_per_mtok": float((p.get("pricing") or {}).get("output") or 0.0),
                }
                for p in live
                if p.get("provider") and (p.get("pricing") or p.get("is_free"))
            }
            prices[model_id] = {
                "input_per_mtok": best_in or 0.0,
                "output_per_mtok": best_out or 0.0,
                "free": all_free,
                "providers": by_provider,
            }

        path = self.db_path.parent / "pricing.json"
        manual = {}
        if path.exists():
            try:
                existing = json.loads(path.read_text(encoding="utf-8"))
                manual = {k: v for k, v in existing.items() if v.get("manual")}
            except (json.JSONDecodeError, OSError):
                manual = {}
        prices.update(manual)  # hand-set entries win over synced ones
        path.write_text(json.dumps(prices, indent=2, sort_keys=True), encoding="utf-8")
        self._pricing = prices
        return len(prices)

    def is_free(self, model: str) -> bool:
        return bool((self._pricing.get(model) or {}).get("free"))

    def is_priced(self, model: str) -> bool:
        return model in self._pricing

    def price_of(
        self,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        provider: str | None = None,
    ) -> tuple[float, bool]:
        """Cost in USD, and whether it is exact.

        Exact when the actual provider is known and has a published rate. Falls
        back to the most expensive live provider otherwise, which overstates
        rather than understates — the safe direction for a spend guard.
        """
        entry = self._pricing.get(model)
        if not entry or entry.get("free"):
            return 0.0, bool(entry and entry.get("free"))

        rates = (entry.get("providers") or {}).get(provider) if provider else None
        exact = rates is not None
        if rates is None:
            rates = entry
        cost = (
            prompt_tokens * rates.get("input_per_mtok", 0.0)
            + completion_tokens * rates.get("output_per_mtok", 0.0)
        ) / 1_000_000
        return cost, exact

    # -- accounting --------------------------------------------------------

    @staticmethod
    def _today() -> str:
        return datetime.now(UTC).strftime("%Y-%m-%d")

    @staticmethod
    def _month() -> str:
        return datetime.now(UTC).strftime("%Y-%m")

    def spent_this_month(self) -> float:
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd), 0) FROM spend WHERE month = ?", (self._month(),)
            ).fetchone()
        return float(row[0])

    def billable_tokens_this_month(self) -> int:
        """Tokens on models that are not known-free. Free usage is unlimited."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COALESCE(SUM(prompt_tokens + completion_tokens), 0) "
                "FROM spend WHERE month = ? AND is_free = 0",
                (self._month(),),
            ).fetchone()
        return int(row[0])

    def check(self, model: str | None = None) -> None:
        """Raise if the month's budget is used up.

        A known-free model is always allowed: it cannot contribute to spend, and
        blocking it would remove the fallback that keeps consumers working once
        the paid budget is gone.
        """
        if model and self.is_free(model):
            return

        limit = settings.monthly_budget_usd * settings.budget_stop_fraction
        spent = self.spent_this_month()
        if spent >= limit:
            raise BudgetExceeded(spent, settings.monthly_budget_usd)

        tokens = self.billable_tokens_this_month()
        if tokens >= settings.monthly_token_cap:
            raise BudgetExceeded(
                spent, settings.monthly_budget_usd, f"token cap hit ({tokens:,})"
            )

    def record(
        self,
        *,
        project: str,
        model: str,
        served_model: str | None,
        prompt_tokens: int,
        completion_tokens: int,
        kind: str = "chat",
        latency_ms: int = 0,
        provider: str | None = None,
        finish_reason: str | None = None,
        request_id: str | None = None,
        provider_ms: int | None = None,
        queue_ms: int | None = None,
        cached_tokens: int = 0,
        cost_state: str = "settled",
    ) -> float:
        cost, exact = self.price_of(model, prompt_tokens, completion_tokens, provider)
        if cost_state == "provisional":
            # Cost is not knowable yet; settle() fills it in later. Writing a
            # guess here would be indistinguishable from a real figure.
            cost, exact = 0.0, False
        free = 1 if self.is_free(model) else 0
        with self._lock:
            self._conn.execute(
                "INSERT INTO spend (ts, day, month, project, model, served_model, kind, "
                "is_free, latency_ms, provider, finish_reason, request_id, provider_ms, "
                "queue_ms, cached_tokens, priced_exactly, cost_state, prompt_tokens, "
                "completion_tokens, cost_usd) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    datetime.now(UTC).isoformat(timespec="seconds"),
                    self._today(),
                    self._month(),
                    project,
                    model,
                    served_model,
                    kind,
                    free,
                    latency_ms,
                    provider,
                    finish_reason,
                    request_id,
                    provider_ms,
                    queue_ms,
                    cached_tokens,
                    1 if exact else 0,
                    cost_state,
                    prompt_tokens,
                    completion_tokens,
                    cost,
                ),
            )
            self._conn.commit()

        # Emitted after the ledger commit, and outside the lock: the spend row
        # is the source of truth, and telemetry must never widen the window that
        # serialises paid calls.
        run_telemetry.emit_run(
            project=project,
            model=model,
            served_model=served_model,
            kind=kind,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            latency_ms=latency_ms,
            provider=provider,
            finish_reason=finish_reason,
            request_id=request_id,
            provider_ms=provider_ms,
            queue_ms=queue_ms,
            cost_usd=cost,
            priced_exactly=exact,
            cost_state=cost_state,
            is_free=bool(free),
        )
        return cost

    # -- reconciliation ----------------------------------------------------

    def settle(self, *, request_ids: list[str], cost_usd: float) -> int:
        """Replace the cost of provisional rows once the real figure is known.

        Embeddings are billed by time, which is not knowable when the request
        returns, so they are written provisional at $0 and corrected here by an
        hourly pass. Splitting one settled total across the rows it covers keeps
        per-project attribution intact instead of dumping it in a lump.

        Only provisional rows are touched. A settled row is never rewritten —
        silently mutating history would make the ledger untrustworthy, and a
        double-settle would double-count.
        """
        if not request_ids:
            return 0
        with self._lock:
            placeholders = ",".join("?" * len(request_ids))
            rows = self._conn.execute(
                f"SELECT id FROM spend WHERE request_id IN ({placeholders}) "
                f"AND cost_state = 'provisional'",
                request_ids,
            ).fetchall()
            if not rows:
                return 0
            per_row = cost_usd / len(rows)
            self._conn.executemany(
                "UPDATE spend SET cost_usd = ?, cost_state = 'settled', "
                "priced_exactly = 1 WHERE id = ?",
                [(per_row, r[0]) for r in rows],
            )
            self._conn.commit()
            settled = len(rows)

        # Push the same correction at the telemetry store, outside the lock.
        # The API applies the identical rule (provisional rows only, total split
        # across them), so a replay is a no-op there too — and it recomputes the
        # affected hourly rollup cells, which would otherwise keep showing the
        # provisional figure forever.
        run_telemetry.settle_costs(request_ids=request_ids, cost_usd=cost_usd)
        return settled

    def provisional_rows(self, kind: str | None = None) -> list[dict]:
        """Rows still awaiting a real cost. Input to the hourly settle pass."""
        sql = "SELECT id, ts, kind, model, request_id FROM spend WHERE cost_state = 'provisional'"
        params: list = []
        if kind:
            sql += " AND kind = ?"
            params.append(kind)
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id", params).fetchall()
        return [
            {"id": r[0], "ts": r[1], "kind": r[2], "model": r[3], "request_id": r[4]}
            for r in rows
        ]

    # -- reporting ---------------------------------------------------------

    def status(self) -> dict:
        month = self._month()
        with self._lock:
            totals = self._conn.execute(
                "SELECT COALESCE(SUM(cost_usd),0), COALESCE(SUM(prompt_tokens),0), "
                "COALESCE(SUM(completion_tokens),0), COUNT(*) FROM spend WHERE month = ?",
                (month,),
            ).fetchone()
            by_project = self._conn.execute(
                "SELECT project, COUNT(*), COALESCE(SUM(prompt_tokens+completion_tokens),0), "
                "COALESCE(SUM(cost_usd),0) FROM spend WHERE month = ? GROUP BY project "
                "ORDER BY 4 DESC, 3 DESC",
                (month,),
            ).fetchall()
            by_model = self._conn.execute(
                "SELECT model, COUNT(*), COALESCE(SUM(prompt_tokens+completion_tokens),0), "
                "COALESCE(SUM(cost_usd),0), MAX(is_free) FROM spend WHERE month = ? "
                "GROUP BY model ORDER BY 4 DESC, 3 DESC",
                (month,),
            ).fetchall()
            used = self._conn.execute(
                "SELECT DISTINCT model FROM spend WHERE month = ?", (month,)
            ).fetchall()
            pending = self._conn.execute(
                "SELECT COUNT(*) FROM spend WHERE month = ? AND cost_state = 'provisional'",
                (month,),
            ).fetchone()[0]

        # Checked against current pricing, not against $0 rows: a row can be $0
        # because it predates the first sync, and reporting that as unpriced
        # sends you chasing a problem that is already fixed.
        unknown = [m[0] for m in used if not self.is_priced(m[0])]

        cost, p_tok, c_tok, calls = totals
        limit = settings.monthly_budget_usd * settings.budget_stop_fraction
        return {
            "month_utc": month,
            "estimated_spend_usd": round(float(cost), 6),
            "monthly_budget_usd": settings.monthly_budget_usd,
            "stop_at_usd": round(limit, 4),
            "budget_remaining_usd": round(max(0.0, limit - float(cost)), 6),
            "budget_used_pct": round(100 * float(cost) / limit, 2) if limit else None,
            "calls": calls,
            "tokens_this_month": p_tok + c_tok,
            "billable_tokens_this_month": self.billable_tokens_this_month(),
            "monthly_token_cap": settings.monthly_token_cap,
            "priced_models_known": len(self._pricing),
            # Rows whose cost is not final. Until the hourly settle pass runs,
            # estimated_spend_usd is missing whatever these turn out to cost.
            "provisional_rows": pending,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "by_project": [
                {"project": r[0], "calls": r[1], "tokens": r[2], "estimated_usd": round(r[3], 6)}
                for r in by_project
            ],
            "by_model": [
                {
                    "model": r[0],
                    "calls": r[1],
                    "tokens": r[2],
                    "estimated_usd": round(r[3], 6),
                    "free": bool(r[4]),
                }
                for r in by_model
            ],
            "unknown_price_models": unknown,
            "caveats": {
                "period": "Allowance is ~$2 PER MONTH, not per day.",
                "estimate": (
                    "Dollars are our arithmetic over router-published rates, not "
                    "HF billing, which lags. The two will not match exactly."
                ),
                "embeddings": (
                    "Embedding cost is UNMEASURED. The endpoint reports no usage "
                    "and these models are likely billed by time, not tokens. "
                    "Recorded token counts are a volume proxy only."
                ),
                "account_cap": (
                    "A $1.50 cap is set on the HF account as a backstop, but "
                    "provider-side caps engage late."
                ),
            },
        }


budget = Budget()
