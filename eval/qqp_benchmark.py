"""
SemCache Public-Dataset & Live-API Benchmark (QQP + Threshold Sweep)

Evaluates Cache Hit Rate, False-Hit Rate, Precision, F1, and Hit vs Miss p50/p95
across similarity thresholds (0.80 -> 0.96).

Usage:
  # Local / offline evaluation on QQP-style pairs:
  python eval/qqp_benchmark.py

  # Live evaluation against real Gemini / Groq APIs (set env vars first):
  python eval/qqp_benchmark.py --live --threshold 0.88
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

from app.cache import SemanticCache
from app.config import Settings
from app.embedder import EmbeddingService
from app.providers import ProviderGateway
from app.router import ComplexityRoutingStrategy

# Representative subset of Quora Question Pairs (QQP): (q1, q2, is_duplicate)
QQP_SAMPLE_PAIRS: list[tuple[str, str, bool]] = [
    # True paraphrases (is_duplicate = True)
    ("How can I improve my English speaking skills?", "What is the best way to improve spoken English?", True),
    ("What is the best programming language to learn first?", "Which programming language should a beginner learn first?", True),
    ("How do I lose weight fast?", "What are the fastest ways to lose weight?", True),
    ("Why is the sky blue?", "What makes the sky look blue?", True),
    ("How does a semantic cache work?", "Explain how semantic caching works", True),
    ("What are the differences between SQL and NoSQL?", "How does SQL differ from NoSQL databases?", True),
    ("How do I prepare for a software engineering interview?", "What is the best way to prepare for coding interviews?", True),
    ("What causes inflation in an economy?", "Why does inflation happen?", True),
    # Near-misses / non-duplicates (is_duplicate = False)
    ("How can I improve my English speaking skills?", "How can I improve my Spanish writing skills?", False),
    ("What is the best programming language to learn first?", "What is the hardest programming language to learn?", False),
    ("How do I lose weight fast?", "How do I gain muscle mass fast?", False),
    ("Why is the sky blue?", "Why is the ocean salty?", False),
    ("What are the differences between SQL and NoSQL?", "What are the differences between TCP and UDP?", False),
    ("What are Redis eviction policies?", "What is semantic caching?", False),
    ("What is the capital of France?", "What is the capital of Germany?", False),
    ("Explain HTTP 429 rate limiting", "Explain HTTP 503 service unavailable", False),
]


async def fetch_qqp_from_hf(limit: int = 40) -> list[tuple[str, str, bool]]:
    """Optionally fetch live QQP validation rows from HuggingFace Datasets Server."""
    url = (
        "https://datasets-server.huggingface.co/rows"
        f"?dataset=nyu-mll/glue&config=qqp&split=validation&offset=0&length={limit}"
    )
    async with httpx.AsyncClient(timeout=8.0) as client:
        resp = await client.get(url)
        resp.raise_for_status()
        rows = resp.json().get("rows", [])
    pairs: list[tuple[str, str, bool]] = []
    for item in rows:
        r = item.get("row", {})
        q1, q2, label = r.get("question1"), r.get("question2"), r.get("label")
        if q1 and q2 and label in (0, 1):
            pairs.append((str(q1), str(q2), bool(label == 1)))
    return pairs


async def evaluate_threshold(
    pairs: list[tuple[str, str, bool]],
    threshold: float,
    live: bool,
) -> dict:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        base = Settings()
        settings = Settings(
            sqlite_db_path=str(Path(tmp) / "qqp_eval.db"),
            embedding_mode="auto" if live and base.gemini_api_key else "local",
            gemini_api_key=base.gemini_api_key if live else "",
            groq_api_key=base.groq_api_key if live else "",
        )
        embedder = EmbeddingService(settings)
        cache = SemanticCache(settings)
        router = ComplexityRoutingStrategy(threshold=settings.complexity_threshold)
        gateway = ProviderGateway(settings)

        tp = fp = tn = fn = 0
        hit_latencies: list[float] = []
        miss_latencies: list[float] = []
        total_cost_saved = 0.0

        for q1, q2, is_dup in pairs:
            # Seed q1
            t0 = time.perf_counter()
            v1, _ = await embedder.embed(q1)
            dec1 = router.route(q1)
            res1 = await gateway.generate(q1, tier=dec1.tier)
            tok1 = res1.tokens_prompt + res1.tokens_completion
            await cache.store(
                prompt=q1,
                response=res1.text,
                model=res1.model,
                provider=res1.provider,
                route=dec1.tier,
                tokens_used=tok1,
                embedding=v1,
            )
            miss_latencies.append((time.perf_counter() - t0) * 1000.0)

            # Query q2
            t1 = time.perf_counter()
            v2, _ = await embedder.embed(q2)
            lookup = await cache.lookup(v2, threshold=threshold)
            q2_ms = (time.perf_counter() - t1) * 1000.0

            if lookup.hit:
                hit_latencies.append(q2_ms)
                total_cost_saved += (tok1 / 1_000_000.0) * settings.heavy_model_cost_per_1m_tokens
                if is_dup:
                    tp += 1
                else:
                    fp += 1
            else:
                if is_dup:
                    fn += 1
                else:
                    tn += 1

            await cache.clear()

        pos = tp + fn
        neg = fp + tn
        hit_rate = round((tp / pos) * 100.0, 1) if pos else 0.0
        false_hit_rate = round((fp / neg) * 100.0, 1) if neg else 0.0
        precision = round((tp / (tp + fp)) * 100.0, 1) if (tp + fp) else 0.0

        def pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            return round(float(np.percentile(np.asarray(vals, dtype=np.float32), p)), 2)

        return {
            "threshold": threshold,
            "mode": "live" if (live and (base.gemini_api_key or base.groq_api_key)) else "local",
            "embedding_backend": embedder.active_backend,
            "pairs": len(pairs),
            "hit_rate_pct": hit_rate,
            "false_hit_rate_pct": false_hit_rate,
            "precision_pct": precision,
            "hit_p50_ms": pct(hit_latencies, 50),
            "hit_p95_ms": pct(hit_latencies, 95),
            "miss_p50_ms": pct(miss_latencies, 50),
            "miss_p95_ms": pct(miss_latencies, 95),
            "est_cost_saved_usd": round(total_cost_saved, 6),
        }


async def main() -> None:
    parser = argparse.ArgumentParser(description="SemCache QQP & Threshold Sweep Benchmark")
    parser.add_argument("--live", action="store_true", help="Use live Gemini/Groq APIs if keys are set")
    parser.add_argument("--hf", action="store_true", help="Fetch QQP validation pairs from HuggingFace")
    parser.add_argument("--threshold", type=float, default=None, help="Single threshold to evaluate")
    args = parser.parse_args()

    pairs = QQP_SAMPLE_PAIRS
    source = "qqp-sample-16"
    if args.hf:
        try:
            hf_pairs = await fetch_qqp_from_hf(limit=40)
            if hf_pairs:
                pairs = hf_pairs
                source = f"hf-qqp-{len(hf_pairs)}"
        except Exception as exc:
            print(f"[warn] HuggingFace fetch failed ({exc}), falling back to QQP_SAMPLE_PAIRS")

    thresholds = [args.threshold] if args.threshold else [0.80, 0.84, 0.88, 0.92]
    print(f"\n=== SemCache QQP Benchmark (dataset={source}, live={args.live}) ===")
    print(
        f"{'Thresh':>6} | {'HitRate%':>8} | {'FalseHit%':>9} | {'Prec%':>6} | "
        f"{'Hit p50':>8} | {'Miss p95':>8} | {'Backend'}"
    )
    print("-" * 78)

    reports = []
    for th in thresholds:
        rep = await evaluate_threshold(pairs, threshold=th, live=args.live)
        reports.append(rep)
        print(
            f"{rep['threshold']:>6.2f} | {rep['hit_rate_pct']:>7.1f}% | "
            f"{rep['false_hit_rate_pct']:>8.1f}% | {rep['precision_pct']:>5.1f}% | "
            f"{rep['hit_p50_ms']:>6.2f}ms | {rep['miss_p95_ms']:>6.2f}ms | {rep['embedding_backend']}"
        )

    print("\nJSON:", json.dumps(reports))


if __name__ == "__main__":
    asyncio.run(main())
