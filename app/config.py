from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # -- HuggingFace Inference Providers (the primary backend) --------------
    hf_token: str | None = None
    hf_router_url: str = "https://router.huggingface.co/v1"
    # Embeddings are not on the OpenAI-compatible router (/v1/embeddings 404s);
    # they use the hf-inference feature-extraction pipeline under this base.
    hf_inference_url: str = "https://router.huggingface.co/hf-inference"
    hf_timeout_s: float = 120.0

    # -- Budget guard -------------------------------------------------------
    # The allowance is ~$2 PER MONTH, not per day. HF exposes no remaining-credit
    # figure: no quota headers on the router response, nothing in whoami-v2, and
    # the dashboard lags. So the cap is enforced here or not at all.
    #
    # The user has also set a $1.50 hard cap on the HF account itself. That is a
    # real backstop but not a fast one — the same setup on Gemini AI Studio let
    # 18M tokens / $38 through before the platform cap engaged. Provider-side
    # caps stop the bleeding late; this guard is meant to stop it early.
    monthly_budget_usd: float = 2.00
    budget_db: Path = Path(".cache/budget.sqlite")
    # Stop accepting paid remote calls at this fraction of the monthly budget.
    budget_stop_fraction: float = 0.9
    # Secondary guard, in tokens, so it cannot be defeated by a missing price.
    # Applies to PAID models only; free models are exempt (see budget.py).
    monthly_token_cap: int = 20_000_000
    # Refresh prices from the router on startup.
    sync_pricing_on_start: bool = True

    # -- Local GPU fallback -------------------------------------------------
    # Used when the budget is spent or HF is unreachable. See engine.py.
    enable_local_fallback: bool = True
    model_cache_dir: Path = Path(".cache/huggingface")
    gpu_memory_fraction: float = 0.90
    default_model: str = ""

    # -- Server -------------------------------------------------------------
    host: str = "127.0.0.1"
    port: int = 8000
    require_auth: bool = False
    api_key: str = ""


settings = Settings()
