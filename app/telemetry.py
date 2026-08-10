"""Spool records for HF telemetry.

Every HF surface — this gateway, HF Jobs, and Spaces — emits records through
here so one privacy rule covers all of them.

WHY AN ALLOWLIST, NOT A DENYLIST
--------------------------------
Most Spaces are public. A public Space emitting telemetry is a data-exfiltration
path pointed at our own API, and the people using it never agreed to that. A
denylist ("strip prompts, strip emails") fails open: the day someone adds a new
field, it ships by default and nobody notices until it is already in the
database.

So this module builds records field by field from a fixed allowlist. Anything
not named here does not leave the process. Adding a field is a deliberate edit
with review attached, which is the point.

WHAT IS BANNED OUTRIGHT
-----------------------
Never emitted, from any surface, for any reason:

- prompt or completion text, or any hash of it (hashes still correlate users
  across records, and short prompts are trivially brute-forced)
- end-user identifiers: IP, session id, HF username, Space visitor info
- file paths and cwd from a Space (they can carry usernames)
- anything from the request body at all

Counts, timings, model names, and cost are enough for every KPI in
docs/hf-telemetry-design.md. If a future KPI seems to need content, it does not
get it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

Kind = Literal["inference", "embedding", "zerogpu", "job", "space", "local"]

# The complete set of keys allowed to leave this process. Adding one is a
# deliberate act — see the module docstring before you do.
ALLOWED_FIELDS: frozenset[str] = frozenset(
    {
        # identity of the call, never of the caller
        "kind", "ts", "source", "host", "project", "request_id",
        # what ran
        "model", "served_model", "provider", "role", "backend", "is_free",
        # volume
        "prompt_tokens", "completion_tokens", "cached_tokens", "n_inputs",
        # outcome
        "finish_reason", "status", "error_class",
        # timing
        "latency_ms", "provider_ms", "queue_ms", "gpu_seconds",
        # money
        "cost_usd", "priced_exactly", "cost_state",
        # local-model extras
        "tokens_per_second", "vram_peak_mb", "load_ms",
    }
)

# Fields a PUBLIC surface may send. Narrower than the above: a public Space has
# no business reporting a host name or project, both of which describe our
# internal estate rather than its own usage.
PUBLIC_SURFACE_FIELDS: frozenset[str] = ALLOWED_FIELDS - {"host", "project", "backend"}

# Cost that may still change. Embeddings are billed by time and only settle
# later, so their first record is provisional and gets corrected by a
# reconciliation pass. Anything reading spend must know which it is looking at.
CostState = Literal["settled", "provisional"]


@dataclass
class Record:
    kind: Kind
    source: str
    ts: str = field(default_factory=lambda: datetime.now(UTC).isoformat(timespec="seconds"))
    cost_state: CostState = "settled"
    _data: dict[str, Any] = field(default_factory=dict)

    def set(self, **fields: Any) -> Record:
        """Add fields, dropping anything not on the allowlist."""
        for k, v in fields.items():
            if k in ALLOWED_FIELDS and v is not None:
                self._data[k] = v
        return self

    def to_dict(self, public_surface: bool = False) -> dict[str, Any]:
        allowed = PUBLIC_SURFACE_FIELDS if public_surface else ALLOWED_FIELDS
        out = {
            "kind": self.kind,
            "ts": self.ts,
            "source": self.source,
            "cost_state": self.cost_state,
        }
        out.update({k: v for k, v in self._data.items() if k in allowed})
        return out


def scrub(payload: dict[str, Any], public_surface: bool = False) -> dict[str, Any]:
    """Filter an arbitrary dict down to the allowlist.

    The API must call this on ingest as well, not only the sender. A public
    Space's posting key can leak — HF Space secrets are not in the repo, but a
    key that escapes lets anyone post arbitrary JSON at the endpoint. Filtering
    only at the sender trusts a client we do not control.
    """
    allowed = PUBLIC_SURFACE_FIELDS if public_surface else ALLOWED_FIELDS
    return {k: v for k, v in payload.items() if k in allowed}
