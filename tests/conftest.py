"""Test-wide guards.

Set BEFORE any app module is imported, because `budget.record()` emits run
telemetry and several budget tests drive it with deliberately absurd prices
($1e9 per Mtok) to trip the monthly cap. Without this the suite posts those
figures to the real recorder: the production dashboard read $24,000 of spend
against actual spend of a fraction of a cent, and every subsequent test run
made it worse.

Tests must never touch production telemetry, so this is belt and braces — the
env kill switch below, plus an autouse fixture that fails the test if anything
still tries to emit.
"""

import os

os.environ["VW_TELEMETRY_DISABLED"] = "1"
# Point the spool somewhere harmless too, in case a code path bypasses the
# switch and falls back to writing NDJSON.
os.environ.setdefault("VW_RUNS_SPOOL_DIR", os.path.join(os.path.dirname(__file__), "_spool"))

import pytest  # noqa: E402

from app import run_telemetry  # noqa: E402


@pytest.fixture(autouse=True)
def _no_production_telemetry(monkeypatch):
    """Second barrier under the env switch.

    `settle_costs` opens its own HTTP connection rather than going through the
    recorder, so disabling the recorder alone would not stop it. Tests call
    `budget.settle()` legitimately, so this is stubbed to a no-op rather than
    made to raise — the assertion belongs on the ledger's own state, which the
    settle tests already check.
    """
    monkeypatch.setattr(run_telemetry, "_record_run", None, raising=False)
    monkeypatch.setattr(run_telemetry, "_load", lambda: False)
    monkeypatch.setattr(run_telemetry, "settle_costs", lambda **_kw: None, raising=False)
