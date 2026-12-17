from __future__ import annotations

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.cache import SemanticCache, compute_namespace
from app.config import Settings, get_settings
from app.embedder import EmbeddingService
from app.observability import ObservabilityStore, RequestStatus
from app.providers import LLMResult, ProviderGateway
from app.router import ComplexityRoutingStrategy


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    system_prompt: str | None = Field(default=None, max_length=4000)
    tenant_id: str | None = Field(default=None, max_length=128)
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
    guard_rejected_reason: str | None = None
    namespace: str = "default"
    coalesced: bool = False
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


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAIChatRequest(BaseModel):
    model: str = "auto"
    messages: list[ChatMessage] = Field(..., min_length=1)
    similarity_threshold: float = Field(default=0.88, ge=0.50, le=0.99)
    cache_enabled: bool = Field(default=True)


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

    # Singleflight map deduplicating concurrent identical cache-miss bursts
    inflight_misses: dict[str, asyncio.Future[LLMResult]] = {}

    @asynccontextmanager
    async def lifespan(_: FastAPI):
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

    app.state.settings = settings
    app.state.embedder = embedder
    app.state.cache = cache
    app.state.router = router
    app.state.gateway = gateway
    app.state.obs = obs

    async def execute_query(req: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        namespace = compute_namespace(req.system_prompt, req.tenant_id)

        # 1. Embed prompt
        vec, emb_backend = await embedder.embed(req.prompt)

        # 2. Complexity scoring (always computed for observability)
        decision = router.route(req.prompt)

        # 3. Context-scoped Cache-Aside lookup
        similarity = 0.0
        matched_prompt: str | None = None
        guard_rejected_reason: str | None = None
        if req.cache_enabled:
            lookup = await cache.lookup(
                vec,
                threshold=req.similarity_threshold,
                query_text=req.prompt,
                namespace=namespace,
            )
            similarity = lookup.similarity
            matched_prompt = lookup.nearest_prompt
            guard_rejected_reason = lookup.guard_rejected_reason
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
                    namespace=namespace,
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

        # 4. Cache miss: Singleflight deduplication prevents thundering-herd API stampedes
        flight_key = f"{namespace}::{req.prompt.strip().lower()}"
        coalesced = False

        if req.cache_enabled and not req.simulate_provider_error and flight_key in inflight_misses:
            coalesced = True
            llm_res = await inflight_misses[flight_key]
        else:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[LLMResult] | None = None
            if req.cache_enabled and not req.simulate_provider_error:
                fut = loop.create_future()
                inflight_misses[flight_key] = fut

            try:
                full_prompt = (
                    f"{req.system_prompt.strip()}\n\nUser: {req.prompt}"
                    if req.system_prompt and req.system_prompt.strip()
                    else req.prompt
                )
                llm_res = await gateway.generate(
                    full_prompt,
                    tier=decision.tier,
                    simulate_provider_error=req.simulate_provider_error,
                )
                # Never poison persistent semantic cache with degraded simulated-backup text
                if req.cache_enabled and llm_res.provider != "simulated-backup":
                    await cache.store(
                        prompt=req.prompt,
                        response=llm_res.text,
                        model=llm_res.model,
                        provider=llm_res.provider,
                        route=decision.tier,
                        tokens_used=llm_res.tokens_prompt + llm_res.tokens_completion,
                        embedding=vec,
                        namespace=namespace,
                    )
                if fut is not None and not fut.done():
                    fut.set_result(llm_res)
            except Exception as exc:
                if fut is not None and not fut.done():
                    fut.set_exception(exc)
                raise
            finally:
                if fut is not None:
                    inflight_misses.pop(flight_key, None)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        total_tokens = llm_res.tokens_prompt + llm_res.tokens_completion

        if coalesced:
            status: RequestStatus = "CACHE_HIT"
            route_label = "COALESCED"
            tokens_p, tokens_c, tokens_saved = 0, 0, total_tokens
        elif llm_res.fallback_triggered:
            status = "FALLBACK"
            route_label = decision.tier
            tokens_p, tokens_c, tokens_saved = llm_res.tokens_prompt, llm_res.tokens_completion, 0
        elif decision.tier == "COMPLEX":
            status = "HEAVY_ROUTE"
            route_label = decision.tier
            tokens_p, tokens_c, tokens_saved = llm_res.tokens_prompt, llm_res.tokens_completion, 0
        else:
            status = "FAST_ROUTE"
            route_label = decision.tier
            tokens_p, tokens_c, tokens_saved = llm_res.tokens_prompt, llm_res.tokens_completion, 0

        trace = obs.create_trace(
            prompt=req.prompt,
            status=status,
            route=route_label,
            model_used=llm_res.model,
            provider="semcache-coalesced" if coalesced else llm_res.provider,
            similarity_score=1.0 if coalesced else similarity,
            complexity_score=decision.complexity_score,
            complexity_signals=decision.signals,
            latency_ms=latency_ms,
            tokens_prompt=tokens_p,
            tokens_completion=tokens_c,
            tokens_saved=tokens_saved,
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
            route=route_label,
            model_used=llm_res.model,
            provider="semcache-coalesced" if coalesced else llm_res.provider,
            similarity_score=1.0 if coalesced else similarity,
            matched_prompt=req.prompt if coalesced else matched_prompt,
            guard_rejected_reason=guard_rejected_reason,
            namespace=namespace,
            coalesced=coalesced,
            complexity_score=decision.complexity_score,
            complexity_signals=decision.signals,
            latency_ms=trace.latency_ms,
            latency_saved_ms=trace.latency_saved_ms,
            tokens_prompt=tokens_p,
            tokens_completion=tokens_c,
            tokens_saved=tokens_saved,
            estimated_cost_usd=trace.estimated_cost_usd,
            estimated_cost_saved_usd=trace.estimated_cost_saved_usd,
            cache_enabled=req.cache_enabled,
            threshold_used=req.similarity_threshold,
            embedding_backend=emb_backend,
            fallback_reason=llm_res.fallback_reason,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        providers = gateway.configured_providers()
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": settings.app_version,
            "embedding_backend": embedder.active_backend,
            "providers": providers,
            "circuit_states": {p: gateway.breaker.state(p) for p in providers},
            "cache_entries": cache.size,
        }

    @app.post("/api/v1/query", response_model=QueryResponse)
    async def query_endpoint(req: QueryRequest) -> QueryResponse:
        return await execute_query(req)

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(
        req: OpenAIChatRequest,
        response: Response,
        x_semcache_tenant: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Drop-in OpenAI SDK-compatible endpoint isolating system prompts by namespace."""
        sys_parts = [m.content for m in req.messages if m.role == "system"]
        user_parts = [m.content for m in req.messages if m.role == "user"]
        if not user_parts:
            raise HTTPException(status_code=400, detail="At least one user message is required.")

        res = await execute_query(
            QueryRequest(
                prompt=user_parts[-1],
                system_prompt="\n".join(sys_parts) if sys_parts else None,
                tenant_id=x_semcache_tenant,
                similarity_threshold=req.similarity_threshold,
                cache_enabled=req.cache_enabled,
            )
        )
        response.headers["x-semcache-status"] = res.status
        response.headers["x-semcache-similarity"] = str(res.similarity_score)
        response.headers["x-semcache-namespace"] = res.namespace

        return {
            "id": f"chatcmpl-{res.trace_id}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": res.model_used,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": res.response},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": res.tokens_prompt,
                "completion_tokens": res.tokens_completion,
                "total_tokens": res.tokens_prompt + res.tokens_completion,
            },
            "semcache": {
                "status": res.status,
                "route": res.route,
                "similarity_score": res.similarity_score,
                "latency_ms": res.latency_ms,
                "tokens_saved": res.tokens_saved,
                "coalesced": res.coalesced,
            },
        }

    @app.post("/api/v1/benchmark")
    async def run_benchmark(req: BenchmarkRequest | None = None) -> dict[str, Any]:
        cfg = req or BenchmarkRequest()
        workload: list[tuple[str, bool]] = [
            ("What is semantic caching?", False),
            ("What is the CAP theorem?", False),
            ("Explain HTTP 429 rate limiting", False),
            (
                "Architect a distributed rate limiter for 1M RPS with Redis Cluster, "
                "comparing token bucket vs sliding window trade-offs and p99 latency constraints.",
                False,
            ),
            ("Explain how semantic caching works", False),
            ("What is semantic caching?", False),
            ("Describe the CAP theorem in distributed systems", False),
            ("What are Redis eviction policies?", False),
            (
                "Compare microservices vs monolith architecture for a fintech ledger "
                "handling strict ACID transactions and analyze failure modes.",
                False,
            ),
            ("Write a concise Python quicksort function", cfg.include_fallback_demo),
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
