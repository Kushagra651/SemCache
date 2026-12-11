"""
SemCache Public-Dataset & Live-API Benchmark (QQP + Threshold Sweep)

Evaluates Cache Hit Rate, False-Hit Rate (with & without Numeric/Entity Guard),
Precision, and Hit vs Miss p50/p95 across similarity thresholds (0.80 -> 0.92).

Usage:
  # Fast ONNX sweep on 200+ HuggingFace QQP pairs:
  python eval/qqp_benchmark.py --hf --limit 200 --cache-only

  # Live evaluation against real Gemini / Groq APIs:
  python eval/qqp_benchmark.py --hf --limit 40 --live --threshold 0.84
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import tempfile
import time
from pathlib import Path

import httpx
import numpy as np

BACKEND_DIR = Path(__file__).resolve().parent.parent / "backend"
sys.path.insert(0, str(BACKEND_DIR))

from app.config import Settings
from app.embedder import EmbeddingService
from app.guard import has_entity_or_number_mismatch
from app.providers import ProviderGateway
from app.router import ComplexityRoutingStrategy

# Representative subset of Quora Question Pairs (QQP): (q1, q2, is_duplicate)
QQP_SAMPLE_PAIRS: list[tuple[str, str, bool]] = [
    ("How can I improve my English speaking skills?", "What is the best way to improve spoken English?", True),
    ("What is the best programming language to learn first?", "Which programming language should a beginner learn first?", True),
    ("How do I lose weight fast?", "What are the fastest ways to lose weight?", True),
    ("Why is the sky blue?", "What makes the sky look blue?", True),
    ("How does a semantic cache work?", "Explain how semantic caching works", True),
    ("What are the differences between SQL and NoSQL?", "How does SQL differ from NoSQL databases?", True),
    ("How do I prepare for a software engineering interview?", "What is the best way to prepare for coding interviews?", True),
    ("What causes inflation in an economy?", "Why does inflation happen?", True),
    ("How can I improve my English speaking skills?", "How can I improve my Spanish writing skills?", False),
    ("What is the best programming language to learn first?", "What is the hardest programming language to learn?", False),
    ("How do I lose weight fast?", "How do I gain muscle mass fast?", False),
    ("Why is the sky blue?", "Why is the ocean salty?", False),
    ("What are the differences between SQL and NoSQL?", "What are the differences between TCP and UDP?", False),
    ("What are Redis eviction policies?", "What is semantic caching?", False),
    ("What is the capital of France?", "What is the capital of Germany?", False),
    ("Explain HTTP 429 rate limiting", "Explain HTTP 503 service unavailable", False),
]


async def fetch_qqp_from_hf(limit: int = 200) -> list[tuple[str, str, bool]]:
    """Fetch live QQP validation rows from HuggingFace Datasets Server (paginated by 100)."""
    pairs: list[tuple[str, str, bool]] = []
    async with httpx.AsyncClient(timeout=15.0) as client:
        offset = 0
        while len(pairs) < limit:
            batch_size = min(100, limit - len(pairs))
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=nyu-mll/glue&config=qqp&split=validation&offset={offset}&length={batch_size}"
            )
            resp = await client.get(url)
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
            if not rows:
                break
            for item in rows:
                r = item.get("row", {})
                q1, q2, label = r.get("question1"), r.get("question2"), r.get("label")
                if q1 and q2 and label in (0, 1):
                    pairs.append((str(q1), str(q2), bool(label == 1)))
            offset += len(rows)
    return pairs[:limit]


async def run_sweep(
    pairs: list[tuple[str, str, bool]],
    thresholds: list[float],
    live: bool,
    cache_only: bool,
) -> list[dict]:
    base = Settings()
    settings = Settings(
        embedding_mode="onnx" if not live else base.embedding_mode,
        gemini_api_key=base.gemini_api_key if live else "",
        groq_api_key=base.groq_api_key if live else "",
    )
    embedder = EmbeddingService(settings)
    router = ComplexityRoutingStrategy(threshold=settings.complexity_threshold)
    gateway = ProviderGateway(settings)
    backend_name = embedder.active_backend

    # Pre-compute embeddings (and optional LLM miss latency) once across all thresholds
    encoded: list[tuple[str, str, bool, float, float, float, bool]] = []
    for q1, q2, is_dup in pairs:
        t0 = time.perf_counter()
        v1, _ = await embedder.embed(q1)
        if not cache_only:
            dec1 = router.route(q1)
            await gateway.generate(q1, tier=dec1.tier)
        miss_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        v2, _ = await embedder.embed(q2)
        hit_ms = (time.perf_counter() - t1) * 1000.0

        sim = float(np.clip(v1 @ v2, 0.0, 1.0))
        guard_reject, _ = has_entity_or_number_mismatch(q2, q1)
        encoded.append((q1, q2, is_dup, sim, hit_ms, miss_ms, guard_reject))

    def pct(vals: list[float], p: float) -> float:
        if not vals:
            return 0.0
        return round(float(np.percentile(np.asarray(vals, dtype=np.float32), p)), 2)

    reports: list[dict] = []
    for th in thresholds:
        tp = fp = tn = fn = 0
        fp_raw = 0
        hit_latencies: list[float] = []
        miss_latencies: list[float] = []

        for _, _, is_dup, sim, hit_ms, miss_ms, guard_reject in encoded:
            miss_latencies.append(miss_ms)
            raw_hit = sim >= th
            guarded_hit = raw_hit and not guard_reject

            if raw_hit and not is_dup:
                fp_raw += 1

            if guarded_hit:
                hit_latencies.append(hit_ms)
                if is_dup:
                    tp += 1
                else:
                    fp += 1
            else:
                if is_dup:
                    fn += 1
                else:
                    tn += 1

        pos = tp + fn
        neg = fp + tn
        hit_rate = round((tp / pos) * 100.0, 1) if pos else 0.0
        false_hit_rate = round((fp / neg) * 100.0, 1) if neg else 0.0
        raw_false_hit_rate = round((fp_raw / neg) * 100.0, 1) if neg else 0.0
        precision = round((tp / (tp + fp)) * 100.0, 1) if (tp + fp) else 0.0

        reports.append(
            {
                "threshold": th,
                "mode": "live" if (live and (base.gemini_api_key or base.groq_api_key)) else "local",
                "embedding_backend": backend_name,
                "pairs": len(pairs),
                "hit_rate_pct": hit_rate,
                "false_hit_rate_pct": false_hit_rate,
                "raw_false_hit_rate_pct": raw_false_hit_rate,
                "precision_pct": precision,
                "hit_p50_ms": pct(hit_latencies, 50),
                "hit_p95_ms": pct(hit_latencies, 95),
                "miss_p50_ms": pct(miss_latencies, 50),
                "miss_p95_ms": pct(miss_latencies, 95),
            }
        )
    return reports


async def main() -> None:
    parser = argparse.ArgumentParser(description="SemCache QQP & Threshold Sweep Benchmark")
    parser.add_argument("--live", action="store_true", help="Use live Gemini/Groq APIs if keys are set")
    parser.add_argument("--hf", action="store_true", help="Fetch QQP validation pairs from HuggingFace")
    parser.add_argument("--limit", type=int, default=200, help="Number of HF QQP pairs to fetch")
    parser.add_argument("--cache-only", action="store_true", help="Skip LLM generation to sweep 1000+ pairs fast")
    parser.add_argument("--threshold", type=float, default=None, help="Single threshold to evaluate")
    args = parser.parse_args()

    pairs = QQP_SAMPLE_PAIRS
    source = "qqp-sample-16"
    if args.hf:
        try:
            hf_pairs = await fetch_qqp_from_hf(limit=args.limit)
            if hf_pairs:
                pairs = hf_pairs
                source = f"hf-qqp-{len(hf_pairs)}"
        except Exception as exc:
            print(f"[warn] HuggingFace fetch failed ({exc}), falling back to QQP_SAMPLE_PAIRS")

    thresholds = [args.threshold] if args.threshold else [0.80, 0.84, 0.88, 0.92]
    reports = await run_sweep(pairs, thresholds, live=args.live, cache_only=args.cache_only)

    print(f"\n=== SemCache QQP Benchmark (dataset={source}, live={args.live}, cache_only={args.cache_only}) ===")
    print(
        f"{'Thresh':>6} | {'HitRate%':>8} | {'FalseHit%':>9} | {'RawFH%':>7} | {'Prec%':>6} | "
        f"{'Hit p50':>8} | {'Miss p95':>8} | {'Backend'}"
    )
    print("-" * 88)
    for rep in reports:
        print(
            f"{rep['threshold']:>6.2f} | {rep['hit_rate_pct']:>7.1f}% | "
            f"{rep['false_hit_rate_pct']:>8.1f}% | {rep['raw_false_hit_rate_pct']:>6.1f}% | "
            f"{rep['precision_pct']:>5.1f}% | {rep['hit_p50_ms']:>6.2f}ms | "
            f"{rep['miss_p95_ms']:>6.2f}ms | {rep['embedding_backend']}"
        )

    print("\nJSON:", json.dumps(reports))


if __name__ == "__main__":
    asyncio.run(main())
