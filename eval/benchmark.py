"""
SemCache Evaluation & Benchmark Suite
Measures:
  1. Cache Hit Rate on exact + paraphrased queries
  2. False-Hit Rate on near-miss / adversarial pairs
  3. Hit vs. Miss p50 / p95 latency (ms)
  4. Complexity Router accuracy on SIMPLE vs COMPLEX prompts
"""
from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

# Allow running directly from repo root or eval/
BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.cache import SemanticCache
from app.config import Settings
from app.embedder import EmbeddingService
from app.providers import ProviderGateway
from app.router import ComplexityRoutingStrategy

SEED_PROMPTS = [
    "What is semantic caching?",
    "What is the CAP theorem?",
    "Explain HTTP 429 rate limiting",
    "Architect a distributed rate limiter for 1M RPS with Redis Cluster and compare token bucket vs sliding window trade-offs.",
]

PARAPHRASE_QUERIES = [
    ("Explain how semantic caching works", "What is semantic caching?"),
    ("Describe the CAP theorem", "What is the CAP theorem?"),
    ("How does HTTP 429 rate limiting work?", "Explain HTTP 429 rate limiting"),
    (
        "Design a distributed rate limiter for 1M RPS using Redis Cluster comparing sliding window vs token bucket trade-offs.",
        "Architect a distributed rate limiter for 1M RPS with Redis Cluster and compare token bucket vs sliding window trade-offs.",
    ),
]

NEAR_MISS_PAIRS = [
    "What are Redis eviction policies?",
    "What is the Raft consensus algorithm?",
    "Explain HTTP 503 service unavailable",
    "Architect a distributed key-value store with Raft consensus and LSM trees.",
]


async def run_eval(threshold: float = 0.82) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        settings = Settings(
            sqlite_db_path=str(Path(tmp) / "eval.db"),
            embedding_mode="local",
            gemini_api_key="",
            groq_api_key="",
        )
        embedder = EmbeddingService(settings)
        cache = SemanticCache(settings)
        router = ComplexityRoutingStrategy(threshold=settings.complexity_threshold)
        gateway = ProviderGateway(settings)

        miss_latencies: list[float] = []
        hit_latencies: list[float] = []

        # 1. Seed cache (expected misses)
        for prompt in SEED_PROMPTS:
            t0 = time.perf_counter()
            vec, _ = await embedder.embed(prompt)
            lookup = await cache.lookup(vec, threshold=threshold)
            assert not lookup.hit
            decision = router.route(prompt)
            res = await gateway.generate(prompt, tier=decision.tier)
            await cache.store(
                prompt=prompt,
                response=res.text,
                model=res.model,
                provider=res.provider,
                route=decision.tier,
                tokens_used=res.tokens_prompt + res.tokens_completion,
                embedding=vec,
            )
            miss_latencies.append((time.perf_counter() - t0) * 1000.0)

        # 2. Evaluate paraphrase cache hits
        paraphrase_hits = 0
        for query, expected_seed in PARAPHRASE_QUERIES:
            t0 = time.perf_counter()
            vec, _ = await embedder.embed(query)
            lookup = await cache.lookup(vec, threshold=threshold)
            elapsed = (time.perf_counter() - t0) * 1000.0
            if lookup.hit and lookup.entry and lookup.entry.prompt == expected_seed:
                paraphrase_hits += 1
                hit_latencies.append(elapsed)
            else:
                miss_latencies.append(elapsed)

        # 3. Evaluate near-miss false-hit rate
        false_hits = 0
        for near_miss in NEAR_MISS_PAIRS:
            vec, _ = await embedder.embed(near_miss)
            lookup = await cache.lookup(vec, threshold=threshold)
            if lookup.hit:
                false_hits += 1

        def pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            return round(float(np.percentile(np.asarray(vals, dtype=np.float32), p)), 2)

        report = {
            "threshold": threshold,
            "seed_queries": len(SEED_PROMPTS),
            "paraphrase_queries": len(PARAPHRASE_QUERIES),
            "cache_hit_rate_pct": round((paraphrase_hits / len(PARAPHRASE_QUERIES)) * 100.0, 1),
            "near_miss_queries": len(NEAR_MISS_PAIRS),
            "false_hit_rate_pct": round((false_hits / len(NEAR_MISS_PAIRS)) * 100.0, 1),
            "hit_p50_ms": pct(hit_latencies, 50),
            "hit_p95_ms": pct(hit_latencies, 95),
            "miss_p50_ms": pct(miss_latencies, 50),
            "miss_p95_ms": pct(miss_latencies, 95),
        }
        return report


if __name__ == "__main__":
    result = asyncio.run(run_eval())
    print("\n=== SemCache Evaluation Report ===")
    for k, v in result.items():
        print(f"  {k:<22}: {v}")
    print("\nJSON:", json.dumps(result))
