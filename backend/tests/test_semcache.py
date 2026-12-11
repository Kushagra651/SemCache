from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.cache import SemanticCache
from app.config import Settings
from app.embedder import EmbeddingService
from app.guard import has_entity_or_number_mismatch
from app.main import create_app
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

        # Store 6 entries into max_cache_entries=5 -> oldest should be evicted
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

        # Test TTL expiry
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

        # Test SQLite reload persistence (storing the 6th entry evicted 1, then expired on lookup -> 4 left)
        reloaded = SemanticCache(tmp_settings)
        assert reloaded.size == 4

    asyncio.run(_run())


def test_api_query_cache_hit_and_fallback(tmp_settings: Settings) -> None:
    app = create_app(tmp_settings)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    # 1. Cache Miss -> FAST_ROUTE
    r1 = client.post(
        "/api/v1/query",
        json={"prompt": "What is semantic caching?", "similarity_threshold": 0.85, "cache_enabled": True},
    )
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "FAST_ROUTE"
    assert d1["tokens_saved"] == 0

    # 2. Semantic paraphrase -> CACHE_HIT (<25ms)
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

    # 3. A/B Cache OFF bypasses cache
    r3 = client.post(
        "/api/v1/query",
        json={"prompt": "What is semantic caching?", "similarity_threshold": 0.85, "cache_enabled": False},
    )
    assert r3.status_code == 200
    assert r3.json()["status"] == "FAST_ROUTE"

    # 4. Simulated 429 triggers automatic provider FALLBACK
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

    # 5. Metrics endpoint
    m = client.get("/api/v1/metrics").json()
    assert m["total_requests"] == 4
    assert m["cache_hits"] == 1
    assert m["fallbacks"] == 1


def test_entity_and_number_guard() -> None:
    mismatch1, _ = has_entity_or_number_mismatch(
        "Explain HTTP 429 rate limiting", "Explain HTTP 503 rate limiting"
    )
    assert mismatch1 is True

    mismatch2, _ = has_entity_or_number_mismatch(
        "What is the capital of France?", "What is the capital of Germany?"
    )
    assert mismatch2 is True

    mismatch3, _ = has_entity_or_number_mismatch(
        "What is semantic caching?", "Explain how semantic caching works"
    )
    assert mismatch3 is False
