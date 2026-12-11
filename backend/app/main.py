from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.cache import SemanticCache
from app.config import Settings, get_settings
from app.embedder import EmbeddingService
from app.observability import ObservabilityStore, RequestStatus
from app.providers import ProviderGateway
from app.router import ComplexityRoutingStrategy


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    similarity_threshold: float = Field(default=0.88, ge=0.50, le=0.99)
    cache_enabled: bool = Field(default=True)
    simulate_provider_error: bool = Field(default=False)


class QueryResponse(BaseModel):
    trace_id: str
    prompt: str
    response: str
    status: RequestStatus
    route: str
    model_used: str
    provider: str
    similarity_score: float
    matched_prompt: str | None = None
    complexity_score: float
    complexity_signals: list[str]
    latency_ms: float
    latency_saved_ms: float
    tokens_prompt: int
    tokens_completion: int
    tokens_saved: int
    estimated_cost_usd: float
    estimated_cost_saved_usd: float
    cache_enabled: bool
    threshold_used: float
    embedding_backend: str
    fallback_reason: str | None = None


class BenchmarkRequest(BaseModel):
    similarity_threshold: float = Field(default=0.88, ge=0.50, le=0.99)
    include_fallback_demo: bool = Field(default=True)


def create_app(settings_override: Settings | None = None) -> FastAPI:
    settings = settings_override or get_settings()

    embedder = EmbeddingService(settings)
    cache = SemanticCache(settings)
    router = ComplexityRoutingStrategy(threshold=settings.complexity_threshold)
    gateway = ProviderGateway(settings)
    obs = ObservabilityStore(settings)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # Warm up ONNX embedder at startup so the first user request doesn't pay cold-start
        if embedder.active_backend == "onnx-bge-small-en-v1.5":
            await embedder.embed("warmup")
        yield
        cache.flush_dirty_hits()

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Semantic Caching & Complexity-Based LLM Router",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Store singletons on app.state for testability
    app.state.settings = settings
    app.state.embedder = embedder
    app.state.cache = cache
    app.state.router = router
    app.state.gateway = gateway
    app.state.obs = obs

    async def execute_query(req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()

        # 1. Embed prompt
        vec, emb_backend = await embedder.embed(req.prompt)

        # 2. Complexity scoring (always computed for observability)
        decision = router.route(req.prompt)

        # 3. Cache-Aside lookup
        similarity = 0.0
        matched_prompt: str | None = None
        if req.cache_enabled:
            lookup = await cache.lookup(
                vec, threshold=req.similarity_threshold, query_text=req.prompt
            )
            similarity = lookup.similarity
            matched_prompt = lookup.nearest_prompt
            if lookup.hit and lookup.entry is not None:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                trace = obs.create_trace(
                    prompt=req.prompt,
                    status="CACHE_HIT",
                    route="CACHE",
                    model_used=lookup.entry.model,
                    provider="semcache",
                    similarity_score=similarity,
                    complexity_score=decision.complexity_score,
                    complexity_signals=decision.signals,
                    latency_ms=latency_ms,
                    tokens_prompt=0,
                    tokens_completion=0,
                    tokens_saved=lookup.entry.tokens_used,
                    cache_enabled=True,
                    threshold_used=req.similarity_threshold,
                    embedding_backend=emb_backend,
                    response_text=lookup.entry.response,
                )
                return QueryResponse(
                    trace_id=trace.id,
                    prompt=req.prompt,
                    response=lookup.entry.response,
                    status="CACHE_HIT",
                    route="CACHE",
                    model_used=lookup.entry.model,
                    provider="semcache",
                    similarity_score=similarity,
                    matched_prompt=lookup.entry.prompt,
                    complexity_score=decision.complexity_score,
                    complexity_signals=decision.signals,
                    latency_ms=trace.latency_ms,
                    latency_saved_ms=trace.latency_saved_ms,
                    tokens_prompt=0,
                    tokens_completion=0,
                    tokens_saved=lookup.entry.tokens_used,
                    estimated_cost_usd=trace.estimated_cost_usd,
                    estimated_cost_saved_usd=trace.estimated_cost_saved_usd,
                    cache_enabled=True,
                    threshold_used=req.similarity_threshold,
                    embedding_backend=emb_backend,
                )

        # 4. Cache miss (or cache bypassed): route via Complexity Strategy + Provider Failover
        llm_res = await gateway.generate(
            req.prompt,
            tier=decision.tier,
            simulate_provider_error=req.simulate_provider_error,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        status: RequestStatus
        if llm_res.fallback_triggered:
            status = "FALLBACK"
        elif decision.tier == "COMPLEX":
            status = "HEAVY_ROUTE"
        else:
            status = "FAST_ROUTE"

        total_tokens = llm_res.tokens_prompt + llm_res.tokens_completion

        # 5. Populate cache on miss (even if cache_enabled was false? Only store when cache_enabled is True for clean A/B)
        if req.cache_enabled:
            await cache.store(
                prompt=req.prompt,
                response=llm_res.text,
                model=llm_res.model,
                provider=llm_res.provider,
                route=decision.tier,
                tokens_used=total_tokens,
                embedding=vec,
            )

        trace = obs.create_trace(
            prompt=req.prompt,
            status=status,
            route=decision.tier,
            model_used=llm_res.model,
            provider=llm_res.provider,
            similarity_score=similarity,
            complexity_score=decision.complexity_score,
            complexity_signals=decision.signals,
            latency_ms=latency_ms,
            tokens_prompt=llm_res.tokens_prompt,
            tokens_completion=llm_res.tokens_completion,
            tokens_saved=0,
            cache_enabled=req.cache_enabled,
            threshold_used=req.similarity_threshold,
            embedding_backend=emb_backend,
            response_text=llm_res.text,
            fallback_reason=llm_res.fallback_reason,
        )

        return QueryResponse(
            trace_id=trace.id,
            prompt=req.prompt,
            response=llm_res.text,
            status=status,
            route=decision.tier,
            model_used=llm_res.model,
            provider=llm_res.provider,
            similarity_score=similarity,
            matched_prompt=matched_prompt,
            complexity_score=decision.complexity_score,
            complexity_signals=decision.signals,
            latency_ms=trace.latency_ms,
            latency_saved_ms=trace.latency_saved_ms,
            tokens_prompt=llm_res.tokens_prompt,
            tokens_completion=llm_res.tokens_completion,
            tokens_saved=0,
            estimated_cost_usd=trace.estimated_cost_usd,
            estimated_cost_saved_usd=trace.estimated_cost_saved_usd,
            cache_enabled=req.cache_enabled,
            threshold_used=req.similarity_threshold,
            embedding_backend=emb_backend,
            fallback_reason=llm_res.fallback_reason,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": settings.app_version,
            "embedding_backend": embedder.active_backend,
            "providers": gateway.configured_providers(),
            "cache_entries": cache.size,
        }

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query_endpoint(req: QueryRequest) -> QueryResponse:
        return await execute_query(req)

    @app.post("/api/v1/benchmark")
    async def run_benchmark(req: BenchmarkRequest | None = None) -> dict[str, Any]:
        cfg = req or BenchmarkRequest()
        workload: list[tuple[str, bool]] = [
            # Seed simple & complex queries
            ("What is semantic caching?", False),
            ("What is the CAP theorem?", False),
            ("Explain HTTP 429 rate limiting", False),
            (
                "Architect a distributed rate limiter for 1M RPS with Redis Cluster, "
                "comparing token bucket vs sliding window trade-offs and p99 latency constraints.",
                False,
            ),
            # Paraphrased / repeated queries -> CACHE_HIT
            ("Explain how semantic caching works", False),
            ("What is semantic caching?", False),
            ("Describe the CAP theorem in distributed systems", False),
            # Near-miss query -> should NOT false-hit semantic cache!
            ("What are Redis eviction policies?", False),
            # Complex code/design query -> HEAVY_ROUTE
            (
                "Compare microservices vs monolith architecture for a fintech ledger "
                "handling strict ACID transactions and analyze failure modes.",
                False,
            ),
            # Simulated 429 -> FALLBACK demonstration
            ("Write a concise Python quicksort function", cfg.include_fallback_demo),
            # Paraphrase of complex query -> CACHE_HIT (massive token & latency savings)
            (
                "Compare monolith vs microservices architecture for a fintech ledger "
                "with ACID transactions and failure mode analysis.",
                False,
            ),
        ]

        results = []
        for prompt, sim_err in workload:
            res = await execute_query(
                QueryRequest(
                    prompt=prompt,
                    similarity_threshold=cfg.similarity_threshold,
                    cache_enabled=True,
                    simulate_provider_error=sim_err,
                )
            )
            results.append(res.model_dump())

        return {
            "queries_executed": len(results),
            "results": results,
            "metrics": obs.get_metrics(cache.size),
        }

    @app.get("/api/v1/metrics")
    async def get_metrics() -> dict[str, Any]:
        return obs.get_metrics(cache.size)

    @app.get("/api/v1/traces")
    async def get_traces(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        return {"traces": obs.get_traces(limit=limit)}

    @app.get("/api/v1/cache")
    async def list_cache(limit: int = Query(default=50, ge=1, le=200)) -> dict[str, Any]:
        entries = await cache.list_entries(limit=limit)
        return {"count": len(entries), "entries": entries}

    @app.delete("/api/v1/cache")
    async def clear_cache(reset_metrics: bool = Query(default=False)) -> dict[str, Any]:
        cleared = await cache.clear()
        if reset_metrics:
            obs.clear()
        return {"cleared_entries": cleared, "metrics_reset": reset_metrics}

    return app


app = create_app()
