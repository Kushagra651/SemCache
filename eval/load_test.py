"""
SemCache Async Concurrency Load Test
Measures QPS (throughput), p50/p95/p99 latency, error rate, and cache hit rate
against a running SemCache FastAPI server.

Usage:
  1. Start backend:
     uvicorn app.main:app --port 8000
  2. Run load test:
     python eval/load_test.py --url http://localhost:8000 --requests 200 --concurrency 20
"""
from __future__ import annotations

import argparse
import asyncio
import random
import time

import httpx
import numpy as np

WORKLOAD_PROMPTS = [
    "What is semantic caching?",
    "Explain how semantic caching works",
    "What is the CAP theorem?",
    "Describe the CAP theorem",
    "Explain HTTP 429 rate limiting",
    "What are Redis eviction policies?",
    "Write a concise Python quicksort function",
    "Architect a distributed rate limiter for 1M RPS with Redis Cluster and compare token bucket vs sliding window trade-offs.",
]


async def worker(
    client: httpx.AsyncClient,
    url: str,
    queue: asyncio.Queue[str],
    latencies_ms: list[float],
    statuses: list[str],
    errors: list[str],
) -> None:
    while True:
        try:
            prompt = queue.get_nowait()
        except asyncio.QueueEmpty:
            return
        t0 = time.perf_counter()
        try:
            resp = await client.post(
                f"{url}/api/v1/query",
                json={
                    "prompt": prompt,
                    "similarity_threshold": 0.85,
                    "cache_enabled": True,
                },
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            if resp.status_code == 200:
                latencies_ms.append(elapsed)
                statuses.append(resp.json().get("status", "UNKNOWN"))
            else:
                errors.append(f"HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(str(exc))
        finally:
            queue.task_done()


async def run_load_test(url: str, total_requests: int, concurrency: int) -> None:
    queue: asyncio.Queue[str] = asyncio.Queue()
    for i in range(total_requests):
        # Mix deterministic seed + random repeats to simulate Zipfian cache workload
        prompt = WORKLOAD_PROMPTS[i % len(WORKLOAD_PROMPTS)] if i < 16 else random.choice(WORKLOAD_PROMPTS)
        queue.put_nowait(prompt)

    latencies_ms: list[float] = []
    statuses: list[str] = []
    errors: list[str] = []

    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(timeout=20.0, limits=limits) as client:
        t_start = time.perf_counter()
        workers = [
            asyncio.create_task(worker(client, url, queue, latencies_ms, statuses, errors))
            for _ in range(concurrency)
        ]
        await asyncio.gather(*workers)
        total_s = time.perf_counter() - t_start

    arr = np.asarray(latencies_ms, dtype=np.float32) if latencies_ms else np.asarray([0.0])
    hits = sum(1 for s in statuses if s == "CACHE_HIT")
    qps = total_requests / total_s if total_s > 0 else 0.0

    print("\n=== SemCache Load Test Report ===")
    print(f"  Target URL      : {url}")
    print(f"  Requests        : {total_requests} (concurrency={concurrency})")
    print(f"  Duration        : {total_s:.2f}s")
    print(f"  Throughput      : {qps:.1f} req/s")
    print(f"  Error Rate      : {(len(errors) / total_requests) * 100:.2f}% ({len(errors)} errors)")
    print(f"  Cache Hit Rate  : {(hits / max(1, len(statuses))) * 100:.1f}%")
    print(f"  p50 Latency     : {float(np.percentile(arr, 50)):.2f} ms")
    print(f"  p95 Latency     : {float(np.percentile(arr, 95)):.2f} ms")
    print(f"  p99 Latency     : {float(np.percentile(arr, 99)):.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SemCache Async Load Test")
    parser.add_argument("--url", default="http://localhost:8000", help="Backend base URL")
    parser.add_argument("--requests", type=int, default=200, help="Total requests to send")
    parser.add_argument("--concurrency", type=int, default=20, help="Concurrent workers")
    args = parser.parse_args()
    asyncio.run(run_load_test(args.url.rstrip("/"), args.requests, args.concurrency))
