from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from app.config import Settings

RequestStatus = Literal["CACHE_HIT", "FAST_ROUTE", "HEAVY_ROUTE", "FALLBACK"]


@dataclass
class RequestTrace:
    id: str
    timestamp: float
    prompt: str
    status: RequestStatus
    route: str
    model_used: str
    provider: str
    similarity_score: float
    complexity_score: float
    complexity_signals: list[str]
    latency_ms: float
    baseline_latency_ms: float
    latency_saved_ms: float
    tokens_prompt: int
    tokens_completion: int
    tokens_saved: int
    estimated_cost_usd: float
    estimated_cost_saved_usd: float
    cache_enabled: bool
    threshold_used: float
    embedding_backend: str
    response_preview: str
    fallback_reason: str | None = None


class ObservabilityStore:
    """Persists request traces in SQLite and computes live KPIs & latency percentiles."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._db_path = Path(settings.sqlite_db_path)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS request_traces (
                    id TEXT PRIMARY KEY,
                    timestamp REAL NOT NULL,
                    prompt TEXT NOT NULL,
                    status TEXT NOT NULL,
                    route TEXT NOT NULL,
                    model_used TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    similarity_score REAL NOT NULL,
                    complexity_score REAL NOT NULL,
                    complexity_signals_json TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    baseline_latency_ms REAL NOT NULL,
                    latency_saved_ms REAL NOT NULL,
                    tokens_prompt INTEGER NOT NULL,
                    tokens_completion INTEGER NOT NULL,
                    tokens_saved INTEGER NOT NULL,
                    estimated_cost_usd REAL NOT NULL,
                    estimated_cost_saved_usd REAL NOT NULL,
                    cache_enabled INTEGER NOT NULL,
                    threshold_used REAL NOT NULL,
                    embedding_backend TEXT NOT NULL,
                    response_preview TEXT NOT NULL,
                    fallback_reason TEXT
                )
                """
            )
            conn.commit()

    def record(self, trace: RequestTrace) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO request_traces (
                    id, timestamp, prompt, status, route, model_used, provider,
                    similarity_score, complexity_score, complexity_signals_json,
                    latency_ms, baseline_latency_ms, latency_saved_ms,
                    tokens_prompt, tokens_completion, tokens_saved,
                    estimated_cost_usd, estimated_cost_saved_usd,
                    cache_enabled, threshold_used, embedding_backend,
                    response_preview, fallback_reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace.id,
                    trace.timestamp,
                    trace.prompt,
                    trace.status,
                    trace.route,
                    trace.model_used,
                    trace.provider,
                    trace.similarity_score,
                    trace.complexity_score,
                    json.dumps(trace.complexity_signals),
                    trace.latency_ms,
                    trace.baseline_latency_ms,
                    trace.latency_saved_ms,
                    trace.tokens_prompt,
                    trace.tokens_completion,
                    trace.tokens_saved,
                    trace.estimated_cost_usd,
                    trace.estimated_cost_saved_usd,
                    1 if trace.cache_enabled else 0,
                    trace.threshold_used,
                    trace.embedding_backend,
                    trace.response_preview,
                    trace.fallback_reason,
                ),
            )
            conn.commit()

    def create_trace(
        self,
        *,
        prompt: str,
        status: RequestStatus,
        route: str,
        model_used: str,
        provider: str,
        similarity_score: float,
        complexity_score: float,
        complexity_signals: list[str],
        latency_ms: float,
        tokens_prompt: int,
        tokens_completion: int,
        tokens_saved: int,
        cache_enabled: bool,
        threshold_used: float,
        embedding_backend: str,
        response_text: str,
        fallback_reason: str | None = None,
    ) -> RequestTrace:
        total_tokens = tokens_prompt + tokens_completion
        baseline_cost = (
            max(total_tokens, tokens_saved) / 1_000_000.0
        ) * self.settings.heavy_model_cost_per_1m_tokens

        if status == "CACHE_HIT":
            actual_cost = 0.0
            cost_saved = (tokens_saved / 1_000_000.0) * self.settings.heavy_model_cost_per_1m_tokens
            baseline_latency = self.settings.baseline_heavy_latency_ms
        elif status == "FAST_ROUTE":
            actual_cost = (total_tokens / 1_000_000.0) * self.settings.fast_model_cost_per_1m_tokens
            cost_saved = max(0.0, baseline_cost - actual_cost)
            baseline_latency = self.settings.baseline_heavy_latency_ms
        else:
            actual_cost = baseline_cost
            cost_saved = 0.0
            baseline_latency = max(latency_ms, self.settings.baseline_heavy_latency_ms)

        latency_saved = max(0.0, round(baseline_latency - latency_ms, 2))
        trace = RequestTrace(
            id=uuid.uuid4().hex[:10],
            timestamp=time.time(),
            prompt=prompt,
            status=status,
            route=route,
            model_used=model_used,
            provider=provider,
            similarity_score=round(similarity_score, 4),
            complexity_score=round(complexity_score, 3),
            complexity_signals=complexity_signals,
            latency_ms=round(latency_ms, 2),
            baseline_latency_ms=round(baseline_latency, 2),
            latency_saved_ms=latency_saved,
            tokens_prompt=tokens_prompt,
            tokens_completion=tokens_completion,
            tokens_saved=tokens_saved,
            estimated_cost_usd=round(actual_cost, 6),
            estimated_cost_saved_usd=round(cost_saved, 6),
            cache_enabled=cache_enabled,
            threshold_used=threshold_used,
            embedding_backend=embedding_backend,
            response_preview=response_text[:220] + ("..." if len(response_text) > 220 else ""),
            fallback_reason=fallback_reason,
        )
        self.record(trace)
        return trace

    def get_traces(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM request_traces ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        out = []
        for r in rows:
            out.append(
                {
                    "id": r["id"],
                    "timestamp": r["timestamp"],
                    "prompt": r["prompt"],
                    "status": r["status"],
                    "route": r["route"],
                    "model_used": r["model_used"],
                    "provider": r["provider"],
                    "similarity_score": r["similarity_score"],
                    "complexity_score": r["complexity_score"],
                    "complexity_signals": json.loads(r["complexity_signals_json"]),
                    "latency_ms": r["latency_ms"],
                    "baseline_latency_ms": r["baseline_latency_ms"],
                    "latency_saved_ms": r["latency_saved_ms"],
                    "tokens_prompt": r["tokens_prompt"],
                    "tokens_completion": r["tokens_completion"],
                    "tokens_saved": r["tokens_saved"],
                    "estimated_cost_usd": r["estimated_cost_usd"],
                    "estimated_cost_saved_usd": r["estimated_cost_saved_usd"],
                    "cache_enabled": bool(r["cache_enabled"]),
                    "threshold_used": r["threshold_used"],
                    "embedding_backend": r["embedding_backend"],
                    "response_preview": r["response_preview"],
                    "fallback_reason": r["fallback_reason"],
                }
            )
        return out

    def get_metrics(self, cache_entries_count: int) -> dict:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM request_traces").fetchall()

        total = len(rows)
        if total == 0:
            return {
                "total_requests": 0,
                "cache_hits": 0,
                "cache_hit_rate": 0.0,
                "fast_routes": 0,
                "heavy_routes": 0,
                "fallbacks": 0,
                "total_latency_saved_ms": 0.0,
                "total_tokens_saved": 0,
                "total_cost_saved_usd": 0.0,
                "avg_hit_latency_ms": 0.0,
                "avg_miss_latency_ms": 0.0,
                "p50_hit_ms": 0.0,
                "p95_hit_ms": 0.0,
                "p50_miss_ms": 0.0,
                "p95_miss_ms": 0.0,
                "cache_entries": cache_entries_count,
            }

        hit_latencies = [float(r["latency_ms"]) for r in rows if r["status"] == "CACHE_HIT"]
        miss_latencies = [float(r["latency_ms"]) for r in rows if r["status"] != "CACHE_HIT"]

        cache_hits = len(hit_latencies)
        fast_routes = sum(1 for r in rows if r["status"] == "FAST_ROUTE")
        heavy_routes = sum(1 for r in rows if r["status"] == "HEAVY_ROUTE")
        fallbacks = sum(1 for r in rows if r["status"] == "FALLBACK")

        def pct(vals: list[float], p: float) -> float:
            if not vals:
                return 0.0
            return round(float(np.percentile(np.asarray(vals, dtype=np.float32), p)), 2)

        return {
            "total_requests": total,
            "cache_hits": cache_hits,
            "cache_hit_rate": round((cache_hits / total) * 100.0, 1),
            "fast_routes": fast_routes,
            "heavy_routes": heavy_routes,
            "fallbacks": fallbacks,
            "total_latency_saved_ms": round(sum(float(r["latency_saved_ms"]) for r in rows), 1),
            "total_tokens_saved": sum(int(r["tokens_saved"]) for r in rows),
            "total_cost_saved_usd": round(sum(float(r["estimated_cost_saved_usd"]) for r in rows), 6),
            "avg_hit_latency_ms": round(sum(hit_latencies) / len(hit_latencies), 2) if hit_latencies else 0.0,
            "avg_miss_latency_ms": round(sum(miss_latencies) / len(miss_latencies), 2) if miss_latencies else 0.0,
            "p50_hit_ms": pct(hit_latencies, 50),
            "p95_hit_ms": pct(hit_latencies, 95),
            "p50_miss_ms": pct(miss_latencies, 50),
            "p95_miss_ms": pct(miss_latencies, 95),
            "cache_entries": cache_entries_count,
        }

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM request_traces")
            conn.commit()
