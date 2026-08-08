"""Model registry.

Every entry carries an explicit VRAM estimate because the 12 GB card cannot
absorb a wrong guess. `est_vram_gb` is weights only — budget another 1-3 GB for
KV cache depending on context length.
"""

from dataclasses import dataclass
from typing import Literal

Quant = Literal["4bit", "8bit", "bf16"]
Kind = Literal["causal", "embedding"]


@dataclass(frozen=True)
class ModelSpec:
    alias: str
    hf_id: str
    kind: Kind
    quant: Quant
    est_vram_gb: float
    notes: str = ""


REGISTRY: dict[str, ModelSpec] = {
    # --- code-oriented: decompile, script generation, bug fixes ---
    "qwen2.5-coder-7b": ModelSpec(
        alias="qwen2.5-coder-7b",
        hf_id="Qwen/Qwen2.5-Coder-7B-Instruct",
        kind="causal",
        quant="4bit",
        est_vram_gb=6.3,
        notes="MEASURED 6.28 GB weights. Default for vaultwares-decompile, "
        "vw-cli/gui scripts, tech-oracle.",
    ),
    "qwen2.5-coder-3b": ModelSpec(
        alias="qwen2.5-coder-3b",
        hf_id="Qwen/Qwen2.5-Coder-3B-Instruct",
        kind="causal",
        quant="4bit",
        est_vram_gb=2.2,
        notes="Faster fallback when the 7B is too slow or VRAM is contended.",
    ),
    # --- general instruct: toolkit questioning, identity generation, flowwer ---
    "qwen2.5-7b": ModelSpec(
        alias="qwen2.5-7b",
        hf_id="Qwen/Qwen2.5-7B-Instruct",
        kind="causal",
        quant="4bit",
        est_vram_gb=5.5,
        notes="General reasoning and structured output.",
    ),
    # --- tiny: smoke tests and pipeline verification, not real work ---
    "qwen2.5-0.5b": ModelSpec(
        alias="qwen2.5-0.5b",
        hf_id="Qwen/Qwen2.5-0.5B-Instruct",
        kind="causal",
        quant="4bit",
        est_vram_gb=0.5,
        notes="Smoke-test model. Fast to download, proves the pipeline end to end.",
    ),
    # --- embeddings: RAG / vault-raggae ---
    "bge-m3": ModelSpec(
        alias="bge-m3",
        hf_id="BAAI/bge-m3",
        kind="embedding",
        quant="bf16",
        est_vram_gb=1.2,
        notes="Multilingual (EN/FR) dense retrieval — matters for bilingual corpora.",
    ),
}


# --- Remote roles (HF Inference Providers) --------------------------------
# Consumer projects ask for a ROLE, not a model id, so models can be swapped
# centrally as HF's warm set and pricing move.
#
# BUDGET REALITY: the allowance is ~$2 PER MONTH, not per day. Prefer free
# models for anything routine and save paid ones for work that needs them.
# Check what is currently free or cheapest before adding a role:
#   https://huggingface.co/inference/models?asc_sort=pricingInput
#
# All ids confirmed live 2026-08-08. Warmth and pricing both change.
FREE_MODEL = "prism-ml/Ternary-Bonsai-27B-gguf"

REMOTE_ROLES: dict[str, str] = {
    # Free at time of writing — the default for as much work as it can carry.
    "free": FREE_MODEL,
    "code": FREE_MODEL,
    "general": FREE_MODEL,
    # Paid fallbacks, for when the free model is not good enough for the task.
    "code-paid": "Qwen/Qwen2.5-Coder-32B-Instruct",
    "general-paid": "deepseek-ai/DeepSeek-V4-Flash",
    "reasoning": "deepseek-ai/DeepSeek-R1",
    "small": "Qwen/Qwen2.5-7B-Instruct",
    "embed": "BAAI/bge-m3",
}

# Models that emit `reasoning_content` and only produce `content` at the end.
# They need generous max_tokens or they return an empty answer: Bonsai burned
# 1290 completion tokens to yield 108 characters on a trivial rename task.
REASONING_MODELS: set[str] = {
    FREE_MODEL,
    "deepseek-ai/DeepSeek-R1",
}

# Floor applied to max_tokens for the models above. Below roughly this they run
# out of budget mid-thought and return nothing at all.
#
# 1500 was measured as barely sufficient on a trivial rename (1290 completion
# tokens) and then failed on the very next identical call — reasoning length
# varies run to run, so a value near the observed mean truncates half the time.
# 3000 buys real headroom. It costs nothing on the free model and only applies
# to reasoning models.
REASONING_MIN_TOKENS = 3000


def resolve_remote(name: str) -> str:
    """Map a role to an HF model id; pass through anything that looks like an id."""
    return REMOTE_ROLES.get(name, name)


def local_weights_present(alias: str) -> bool:
    """Whether a local model's weights are already on disk.

    Used to stop the fallback path from kicking off a multi-GB download while a
    caller waits on an already-failed request.
    """
    from .config import settings

    try:
        spec = resolve(alias)
    except KeyError:
        return False
    cache_name = "models--" + spec.hf_id.replace("/", "--")
    snapshots = settings.model_cache_dir / cache_name / "snapshots"
    if not snapshots.is_dir():
        return False
    return any(
        any(rev.glob("*.safetensors")) or any(rev.glob("*.bin"))
        for rev in snapshots.iterdir()
        if rev.is_dir()
    )


def resolve(name: str) -> ModelSpec:
    """Look up by alias, or fall back to treating `name` as a raw HF id."""
    if name in REGISTRY:
        return REGISTRY[name]
    if "/" in name:
        return ModelSpec(
            alias=name, hf_id=name, kind="causal", quant="4bit", est_vram_gb=0.0,
            notes="Unregistered model — VRAM cost unknown.",
        )
    raise KeyError(f"Unknown model {name!r}. Known aliases: {sorted(REGISTRY)}")
