from __future__ import annotations

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import SemanticCache
from app.config import Settings
from app.embedder import EmbeddingService
from app.guard import has_entity_or_number_mismatch
from app.main import QueryRequest, create_app
from app.providers import CircuitBreaker, LLMResult
from app.router import ComplexityRoutingStrategy


@pytest.fixture()
def tmp_settings(tmp_path: Path) -> Settings:
    return Settings(
        sqlite_db_path=str(tmp_path / "test_semcache.db"),
        embedding_mode="local",
        gemini_api_key="",
        groq_api_key="",
        cache_ttl_seconds=60,
        max_cache_entries=5,
    )


def test_embedder_paraphrase_vs_near_miss(tmp_settings: Settings) -> None:
    embedder = EmbeddingService(tmp_settings)
    v1 = embedder.embed_local("What is semantic caching?")
    v2 = embedder.embed_local("Explain how semantic caching works")
    v_miss = embedder.embed_local("What are Redis eviction policies?")

    assert np.isclose(np.linalg.norm(v1), 1.0, atol=1e-4)
    sim_paraphrase = float(v1 @ v2)
    sim_near_miss = float(v1 @ v_miss)
    assert sim_paraphrase > 0.78
    assert sim_near_miss < 0.55
    assert sim_paraphrase > sim_near_miss + 0.25


def test_complexity_router_strategy() -> None:
    router = ComplexityRoutingStrategy(threshold=0.45)

    simple = router.route("What is the CAP theorem?")
    assert simple.tier == "SIMPLE"
    assert simple.complexity_score < 0.45

    complex_q = router.route(
        "Architect a distributed rate limiter for 1M RPS with Redis Cluster, "
        "comparing token bucket vs sliding window trade-offs and p99 latency constraints."
    )
    assert complex_q.tier == "COMPLEX"
    assert complex_q.complexity_score >= 0.45
    assert len(complex_q.signals) >= 2


def test_cache_ttl_and_lru_persistence(tmp_settings: Settings) -> None:
    async def _run() -> None:
        cache = SemanticCache(tmp_settings)
        embedder = EmbeddingService(tmp_settings)

        for i in range(6):
            p = f"Unique topic number {i} about distributed systems"
            await cache.store(
                prompt=p,
                response=f"Response {i}",
                model="llama-3.1-8b-instant",
                provider="groq-sim",
                route="SIMPLE",
                tokens_used=50,
                embedding=embedder.embed_local(p),
            )
        assert cache.size == 5

        expired_vec = embedder.embed_local("Short lived prompt")
        await cache.store(
            prompt="Short lived prompt",
            response="Ephemeral",
            model="llama-3.1-8b-instant",
            provider="groq-sim",
            route="SIMPLE",
            tokens_used=20,
            embedding=expired_vec,
            ttl_seconds=-1,
        )
        res = await cache.lookup(expired_vec, threshold=0.85)
        assert res.hit is False

        reloaded = SemanticCache(tmp_settings)
        assert reloaded.size == 4

    asyncio.run(_run())


def test_api_query_cache_hit_and_fallback(tmp_settings: Settings) -> None:
    app = create_app(tmp_settings)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    r1 = client.post(
        "/api/v1/query",
        json={"prompt": "What is semantic caching?", "similarity_threshold": 0.85, "cache_enabled": True},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "FAST_ROUTE"
    assert d1["tokens_saved"] == 0

    r2 = client.post(
        "/api/v1/query",
        json={
            "prompt": "Explain how semantic caching works",
            "similarity_threshold": 0.80,
            "cache_enabled": True,
        },
    )
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "CACHE_HIT"
    assert d2["tokens_saved"] > 0
    assert d2["latency_ms"] < 50.0

    r3 = client.post(
        "/api/v1/query",
        json={"prompt": "What is semantic caching?", "similarity_threshold": 0.85, "cache_enabled": False},
    )
    assert r3.status_code == 200
    assert r3.json()["status"] == "FAST_ROUTE"

    r4 = client.post(
        "/api/v1/query",
        json={
            "prompt": "Write a concise Python quicksort function",
            "similarity_threshold": 0.88,
            "cache_enabled": False,
            "simulate_provider_error": True,
        },
    )
    assert r4.status_code == 200
    d4 = r4.json()
    assert d4["status"] == "FALLBACK"
    assert d4["fallback_reason"] is not None

    m = client.get("/api/v1/metrics").json()
    assert m["total_requests"] == 4
    assert m["cache_hits"] == 1
    assert m["fallbacks"] == 1


def test_entity_number_negation_and_antonym_guard() -> None:
    # Numbers / HTTP codes
    assert has_entity_or_number_mismatch(
        "Explain HTTP 429 rate limiting", "Explain HTTP 503 rate limiting"
    )[0] is True

    # Named entities
    assert has_entity_or_number_mismatch(
        "What is the capital of France?", "What is the capital of Germany?"
    )[0] is True

    # Negation polarity flip
    neg_mismatch, neg_reason = has_entity_or_number_mismatch(
        "Should I use WAL mode in SQLite?", "Should I not use WAL mode in SQLite?"
    )
    assert neg_mismatch is True
    assert neg_reason == "negation_polarity_mismatch"

    # Antonym flip (e.g. QQP classic false-hit trap: lose vs gain, enable vs disable)
    ant_mismatch, ant_reason = has_entity_or_number_mismatch(
        "How do I lose weight fast?", "How do I gain weight fast?"
    )
    assert ant_mismatch is True
    assert "antonym_mismatch" in (ant_reason or "")

    ant_mismatch2, _ = has_entity_or_number_mismatch(
        "How to enable WAL mode in SQLite?", "How to disable WAL mode in SQLite?"
    )
    assert ant_mismatch2 is True

    # Valid paraphrase passes cleanly
    assert has_entity_or_number_mismatch(
        "What is semantic caching?", "Explain how semantic caching works"
    )[0] is False


def test_context_namespace_isolation_prevents_collision(tmp_settings: Settings) -> None:
    app = create_app(tmp_settings)
    client = TestClient(app)

    # Same user prompt under System Prompt A vs System Prompt B must NOT collide
    r_pirate = client.post(
        "/api/v1/query",
        json={
            "prompt": "What is the CAP theorem?",
            "system_prompt": "Answer strictly in JSON format for a fintech compliance audit.",
            "similarity_threshold": 0.80,
        },
    ).json()
    assert r_pirate["status"] == "FAST_ROUTE"

    r_academic = client.post(
        "/api/v1/query",
        json={
            "prompt": "What is the CAP theorem?",
            "system_prompt": "Explain to a 10-year-old student using analogies.",
            "similarity_threshold": 0.80,
        },
    ).json()
    assert r_academic["status"] == "FAST_ROUTE"
    assert r_pirate["namespace"] != r_academic["namespace"]

    # Repeat under System Prompt A -> hits System Prompt A's partition
    r_pirate_hit = client.post(
        "/api/v1/query",
        json={
            "prompt": "Describe the CAP theorem",
            "system_prompt": "Answer strictly in JSON format for a fintech compliance audit.",
            "similarity_threshold": 0.80,
        },
    ).json()
    assert r_pirate_hit["status"] == "CACHE_HIT"
    assert r_pirate_hit["namespace"] == r_pirate["namespace"]


def test_singleflight_coalesces_concurrent_cache_misses(tmp_settings: Settings) -> None:
    async def _run() -> None:
        app = create_app(tmp_settings)
        call_count = 0

        async def _slow_generate(prompt: str, tier: str, simulate_provider_error: bool = False) -> LLMResult:
            nonlocal call_count
            call_count += 1
            await asyncio.sleep(0.05)
            return LLMResult(
                text="Coalesced response",
                model="llama-3.1-8b-instant",
                provider="groq-sim",
                tokens_prompt=12,
                tokens_completion=20,
            )

        app.state.gateway.generate = AsyncMock(side_effect=_slow_generate)
        endpoint = next(r.endpoint for r in app.routes if getattr(r, "path", "") == "/api/v1/query")

        # Fire 12 identical concurrent cache misses simultaneously
        reqs = [
            endpoint(QueryRequest(prompt="Explain singleflight cache stampede protection", similarity_threshold=0.88))
            for _ in range(12)
        ]
        responses = await asyncio.gather(*reqs)

        assert call_count == 1, f"Expected 1 upstream call, got {call_count}"
        coalesced_count = sum(1 for r in responses if r.coalesced)
        assert coalesced_count == 11

    asyncio.run(_run())


def test_circuit_breaker_half_open_allows_only_single_probe() -> None:
    breaker = CircuitBreaker(failure_threshold=2, recovery_seconds=0.05)
    breaker.record_failure("groq")
    breaker.record_failure("groq")
    assert breaker.state("groq") == "OPEN"
    assert breaker.allow("groq") is False

    import time
    time.sleep(0.06)
    assert breaker.state("groq") == "HALF_OPEN"

    # First concurrent caller after cooldown gets the single HALF_OPEN probe; second is rejected
    assert breaker.allow("groq") is True
    assert breaker.allow("groq") is False

    # Probe succeeds -> circuit closes for all traffic
    breaker.record_success("groq")
    assert breaker.state("groq") == "CLOSED"
    assert breaker.allow("groq") is True


def test_openai_compatible_chat_completions_endpoint(tmp_settings: Settings) -> None:
    app = create_app(tmp_settings)
    client = TestClient(app)

    payload = {
        "model": "auto",
        "messages": [
            {"role": "system", "content": "You are a distributed systems tutor."},
            {"role": "user", "content": "What is semantic caching?"},
        ],
        "similarity_threshold": 0.80,
    }
    r1 = client.post("/v1/chat/completions", json=payload, headers={"X-SemCache-Tenant": "team-alpha"})
    assert r1.status_code == 200
    assert r1.headers["x-semcache-status"] == "FAST_ROUTE"
    body1 = r1.json()
    assert body1["object"] == "chat.completion"
    assert len(body1["choices"][0]["message"]["content"]) > 10

    # Paraphrase with same system prompt & tenant -> CACHE_HIT
    payload["messages"][1]["content"] = "Explain how semantic caching works"
    r2 = client.post("/v1/chat/completions", json=payload, headers={"X-SemCache-Tenant": "team-alpha"})
    assert r2.status_code == 200
    assert r2.headers["x-semcache-status"] == "CACHE_HIT"
    assert r2.json()["semcache"]["tokens_saved"] > 0

    # Same user prompt with DIFFERENT tenant -> isolated miss
    r3 = client.post("/v1/chat/completions", json=payload, headers={"X-SemCache-Tenant": "team-beta"})
    assert r3.status_code == 200
    assert r3.headers["x-semcache-status"] == "FAST_ROUTE"


def test_deprecated_model_remap_and_no_simulated_backup_cache_poisoning(tmp_path: Path) -> None:
    from app.providers import ProviderGateway, _normalize_model_id

    # 1. Retired Groq & Gemini model IDs auto-upgrade even if set in old env vars
    assert _normalize_model_id("llama-3.1-8b-instant", "qwen/qwen3.8-27b") == "qwen/qwen3.8-27b"
    assert _normalize_model_id("llama-3.3-70b-versatile", "openai/gpt-oss-120b") == "openai/gpt-oss-120b"
    assert _normalize_model_id("gemini-2.5-flash", "gemini-3.5-flash-lite") == "gemini-3.5-flash-lite"

    # 2. Degraded simulated-backup responses must NEVER be cached when real keys are configured
    s = Settings(
        sqlite_db_path=str(tmp_path / "no_poison.db"),
        embedding_mode="local",
        groq_api_key="dummy-groq",
        gemini_api_key="",
    )
    app = create_app(s)

    async def _degraded_generate(prompt: str, tier: str, simulate_provider_error: bool = False) -> LLMResult:
        return LLMResult(
            text="[Fast-Tier Response] simulated fallback",
            model="qwen/qwen3.8-27b",
            provider="simulated-backup",
            tokens_prompt=10,
            tokens_completion=10,
            fallback_triggered=True,
            fallback_reason="Upstream outage",
        )

    app.state.gateway.generate = AsyncMock(side_effect=_degraded_generate)
    client = TestClient(app)

    r = client.post("/api/v1/query", json={"prompt": "what is masked attention", "cache_enabled": True})
    assert r.status_code == 200
    assert r.json()["provider"] == "simulated-backup"
    # Verify semantic cache was NOT poisoned with simulated-backup text
    assert app.state.cache.size == 0

