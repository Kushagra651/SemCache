from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel

# Load backend/.env locally if present; never overrides platform env vars in production
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class Settings(BaseModel):
    app_name: str = "SemCache Gateway"
    app_version: str = "1.0.0"

    # API keys (optional: runs in realistic simulation mode if omitted)
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    groq_api_key: str = os.getenv("GROQ_API_KEY", "").strip()

    # Live upstream model identifiers (overrideable via env; auto-heals on 404)
    groq_fast_model: str = os.getenv("GROQ_FAST_MODEL", "qwen/qwen3.8-27b").strip()
    groq_heavy_model: str = os.getenv("GROQ_HEAVY_MODEL", "openai/gpt-oss-120b").strip()
    gemini_fast_model: str = os.getenv("GEMINI_FAST_MODEL", "gemini-3.5-flash-lite").strip()
    gemini_heavy_model: str = os.getenv("GEMINI_HEAVY_MODEL", "gemini-3.5-flash-lite").strip()

    # Cache configuration
    default_similarity_threshold: float = float(os.getenv("DEFAULT_SIMILARITY_THRESHOLD", "0.88"))
    cache_ttl_seconds: int = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    max_cache_entries: int = int(os.getenv("MAX_CACHE_ENTRIES", "2000"))
    sqlite_db_path: str = os.getenv("SQLITE_DB_PATH", "semcache.db")

    # Embedding configuration: "auto" | "gemini" | "local"
    embedding_mode: str = os.getenv("EMBEDDING_MODE", "auto")
    embedding_dim: int = 512

    # Routing & provider timeouts
    complexity_threshold: float = float(os.getenv("COMPLEXITY_THRESHOLD", "0.45"))
    provider_timeout_seconds: float = float(os.getenv("PROVIDER_TIMEOUT_SECONDS", "20.0"))

    # CORS
    cors_origins: list[str] = [
        origin.strip()
        for origin in os.getenv("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]

    # Model pricing per 1M tokens (USD) for savings estimation
    # Baseline = uncached heavy model (e.g. 120B / Pro tier)
    heavy_model_cost_per_1m_tokens: float = 0.79
    fast_model_cost_per_1m_tokens: float = 0.08
    baseline_heavy_latency_ms: float = 680.0


@lru_cache
def get_settings() -> Settings:
    return Settings()
