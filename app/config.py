"""Central, typed configuration (architecture.md §9).

Values come from environment variables or a `.env` file in the project root.
Every setting has a safe default except the Groq API key (GROQ_API_KEY, or
LLM_API_KEY as an alias). The key is optional here so data ingestion and tests
run without it; without a key the app serves deterministic fallback results.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root = folder containing this package's parent (…/AIPM_Arpita).
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM (Groq) ---
    groq_api_key: SecretStr | None = Field(
        None, validation_alias=AliasChoices("groq_api_key", "llm_api_key")
    )
    llm_model: str = "openai/gpt-oss-120b"
    llm_temperature: float = Field(0.2, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(4000, ge=256, le=64000)
    # Total time budget for one LLM call, retries included; then the fallback is used.
    llm_timeout_s: float = Field(30.0, gt=0)
    # Retries for connection errors and Groq 5xx. Rate limits (429) are not
    # retried: waiting for the limit to reset can take up to a minute.
    llm_max_retries: int = Field(2, ge=0, le=5)
    # For reasoning models (gpt-oss, qwen3): less hidden reasoning = fewer
    # tokens and lower latency. Leave empty for models without this option.
    llm_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    # Connect over IPv4 only. Turn on where IPv6 to api.groq.com hangs
    # (it adds ~20 s to each new connection on some networks).
    llm_force_ipv4: bool = False

    # --- Recommendation behaviour ---
    candidate_k: int = Field(25, ge=1, le=100)
    default_top_n: int = Field(5, ge=1, le=10)
    enable_fallback: bool = True

    # --- Budget bands (rupees for two) ---
    budget_low_max: int = Field(500, gt=0)
    budget_medium_max: int = Field(1500, gt=0)

    # --- API ---
    # Comma-separated browser origins allowed to call the API (the Streamlit UI).
    cors_origins: str = "http://localhost:8501,http://127.0.0.1:8501"
    # Larger request bodies are rejected with 413. A real request is well under 2 KB.
    max_request_bytes: int = Field(16_384, ge=1024, le=1_048_576)
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    # json = one JSON object per line (for log tools); text = readable, for local work.
    log_format: Literal["json", "text"] = "json"

    # --- Response cache (identical requests within the TTL reuse the AI answer) ---
    cache_size: int = Field(256, ge=0, le=10_000)  # 0 turns the cache off
    cache_ttl_s: float = Field(900.0, ge=0)

    # --- Data ---
    data_path: Path = PROJECT_ROOT / "data" / "processed" / "restaurants.parquet"
    metadata_path: Path = PROJECT_ROOT / "data" / "processed" / "metadata.json"
    raw_data_dir: Path = PROJECT_ROOT / "data" / "raw"

    @field_validator("groq_api_key", mode="before")
    @classmethod
    def _blank_key_is_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None  # GROQ_API_KEY= (empty, as in .env.example) means "no key"
        return v

    @field_validator("llm_reasoning_effort", mode="before")
    @classmethod
    def _blank_effort_is_none(cls, v: object) -> object:
        if isinstance(v, str) and not v.strip():
            return None  # LLM_REASONING_EFFORT= (empty) turns it off
        return v

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, v: object) -> object:
        return v.strip().upper() if isinstance(v, str) else v

    @field_validator("log_format", mode="before")
    @classmethod
    def _lower_log_format(cls, v: object) -> object:
        return v.strip().lower() if isinstance(v, str) else v

    @field_validator("cors_origins")
    @classmethod
    def _no_wildcard_origin(cls, v: str) -> str:
        # The API is meant for one known UI; "*" would let any website call it.
        if any(o.strip() == "*" for o in v.split(",")):
            raise ValueError('CORS_ORIGINS must list exact origins such as "https://my-ui.example"; "*" is not allowed')
        return v

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.cors_origins.split(",") if o.strip()]

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        if self.budget_low_max >= self.budget_medium_max:
            raise ValueError("BUDGET_LOW_MAX must be less than BUDGET_MEDIUM_MAX")
        if self.default_top_n > self.candidate_k:
            raise ValueError("DEFAULT_TOP_N must not exceed CANDIDATE_K")
        # Resolve relative paths from the project root, not the current directory.
        for name in ("data_path", "metadata_path", "raw_data_dir"):
            p: Path = getattr(self, name)
            if not p.is_absolute():
                setattr(self, name, (PROJECT_ROOT / p).resolve())
        return self


@lru_cache
def get_settings() -> Settings:
    """Cached settings instance for the app."""
    return Settings()
