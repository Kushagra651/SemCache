from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.router import RouteTier


class ProviderTransientError(Exception):
    """Raised on 429 rate-limit, 5xx, or timeout to trigger automatic failover."""


@dataclass
class LLMResult:
    text: str
    model: str
    provider: str
    tokens_prompt: int
    tokens_completion: int
    fallback_triggered: bool = False
    fallback_reason: str | None = None


class CircuitBreaker:
    """Per-provider 3-state circuit breaker: CLOSED -> OPEN after N failures -> single-probe HALF_OPEN after cooldown."""

    def __init__(self, failure_threshold: int = 3, recovery_seconds: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_seconds = recovery_seconds
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}
        self._half_open_in_flight: set[str] = set()

    def state(self, provider: str) -> str:
        opened = self._opened_at.get(provider)
        if opened is None:
            return "CLOSED"
        if provider in self._half_open_in_flight or (time.monotonic() - opened) >= self.recovery_seconds:
            return "HALF_OPEN"
        return "OPEN"

    def allow(self, provider: str) -> bool:
        opened = self._opened_at.get(provider)
        if opened is None:
            return True
        if (time.monotonic() - opened) >= self.recovery_seconds:
            # Atomic single-probe gate: allow only 1 trial request while HALF_OPEN
            if provider in self._half_open_in_flight:
                return False
            self._half_open_in_flight.add(provider)
            return True
        return False

    def record_success(self, provider: str) -> None:
        self._failures[provider] = 0
        self._opened_at.pop(provider, None)
        self._half_open_in_flight.discard(provider)

    def record_failure(self, provider: str) -> None:
        self._half_open_in_flight.discard(provider)
        count = self._failures.get(provider, 0) + 1
        self._failures[provider] = count
        if count >= self.failure_threshold:
            self._opened_at[provider] = time.monotonic()


def _estimate_tokens(text: str) -> int:
    # ~4 chars per token heuristic
    return max(1, (len(text) + 3) // 4)


_SIMULATED_KNOWLEDGE: list[tuple[tuple[str, ...], str]] = [
    (
        ("semantic", "cache"),
        "Semantic caching stores LLM prompt-response pairs indexed by dense vector embeddings rather than exact string keys. "
        "When a new prompt arrives, its embedding is compared via cosine similarity against cached vectors; if similarity exceeds "
        "a configured threshold (e.g., 0.88), the gateway returns the cached completion in <15ms—eliminating upstream token spend and tail latency.",
    ),
    (
        ("cap", "theorem"),
        "The CAP theorem states that a distributed data store can guarantee at most two of three properties simultaneously during a network partition: "
        "Consistency (every read receives the most recent write), Availability (every request receives a non-error response), and Partition Tolerance.",
    ),
    (
        ("http", "429"),
        "HTTP 429 (Too Many Requests) indicates the client has exceeded the upstream API rate limit. Resilient LLM gateways handle 429s by "
        "respecting Retry-After headers, applying exponential backoff with jitter, or failing over to a secondary inference provider.",
    ),
    (
        ("redis", "eviction"),
        "Redis supports several eviction policies when maxmemory is reached, including allkeys-lru, volatile-lru, allkeys-lfu, and noeviction. "
        "For caching workloads, allkeys-lru or allkeys-lfu prevents OOM errors while retaining hot keys.",
    ),
    (
        ("architect", "rate limiter"),
        "To architect a distributed rate limiter for 1M RPS: (1) Place an edge token-bucket/sliding-window counter in Redis Cluster using atomic Lua scripts "
        "to avoid read-modify-write races; (2) Shard keys by tenant_id with consistent hashing; (3) Batch/coalesce local in-memory token leases per gateway pod "
        "to cut Redis round-trips by 90%; (4) Fail-open with local circuit breakers if Redis p99 latency exceeds 5ms.",
    ),
    (
        ("microservice", "monolith"),
        "Monoliths minimize network hops, simplify ACID transactions, and reduce operational overhead—making them ideal for early-stage teams. "
        "Microservices enable independent scaling, fault isolation, and polyglot deployments at the cost of distributed tracing, eventual consistency, and network latency.",
    ),
    (
        ("quicksort", "python"),
        "Here is a concise Python Quicksort implementation:\n\n```python\ndef quicksort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n    middle = [x for x in arr if x == pivot]\n    right = [x for x in arr if x > pivot]\n    return quicksort(left) + middle + quicksort(right)\n```",
    ),
]


class ProviderGateway:
    """
    Executes LLM inference with automatic primary <-> backup provider failover
    on HTTP 429 / 5xx / timeout errors.
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.breaker = CircuitBreaker(failure_threshold=3, recovery_seconds=30.0)

    def configured_providers(self) -> list[str]:
        providers: list[str] = []
        if self.settings.groq_api_key:
            providers.append("groq")
        if self.settings.gemini_api_key:
            providers.append("gemini")
        if not providers:
            providers.append("simulated")
        return providers

    async def generate(
        self,
        prompt: str,
        tier: RouteTier,
        simulate_provider_error: bool = False,
    ) -> LLMResult:
        chain = self._build_provider_chain()
        fallback_reason: str | None = None

        for idx, provider in enumerate(chain):
            if not simulate_provider_error and not self.breaker.allow(provider):
                fallback_reason = f"Circuit OPEN for {provider}"
                continue
            try:
                if simulate_provider_error and idx == 0:
                    raise ProviderTransientError(
                        f"Simulated 429 Too Many Requests from primary provider ({provider})"
                    )
                result = await self._call_provider(provider, prompt, tier)
                self.breaker.record_success(provider)
                if idx > 0:
                    result.fallback_triggered = True
                    result.fallback_reason = fallback_reason
                return result
            except ProviderTransientError as exc:
                if not (simulate_provider_error and idx == 0):
                    self.breaker.record_failure(provider)
                fallback_reason = str(exc)
                continue

        # Final deterministic safety net
        sim = await self._call_simulated(prompt, tier, provider_label="simulated-backup")
        sim.fallback_triggered = True
        sim.fallback_reason = fallback_reason or "All upstream providers unavailable"
        return sim

    def _build_provider_chain(self) -> list[str]:
        chain: list[str] = []
        if self.settings.groq_api_key:
            chain.append("groq")
        if self.settings.gemini_api_key:
            chain.append("gemini")
        if not chain:
            # In demo mode without keys, still demonstrate primary -> backup chain
            return ["groq-sim", "gemini-sim"]
        chain.append("simulated-backup")
        return chain

    async def _call_provider(self, provider: str, prompt: str, tier: RouteTier) -> LLMResult:
        if provider == "groq":
            return await self._call_groq(prompt, tier)
        if provider == "gemini":
            return await self._call_gemini(prompt, tier)
        return await self._call_simulated(prompt, tier, provider_label=provider)

    async def _call_groq(self, prompt: str, tier: RouteTier) -> LLMResult:
        model = "llama-3.3-70b-versatile" if tier == "COMPLEX" else "llama-3.1-8b-instant"
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a concise, accurate senior engineering assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2 if tier == "SIMPLE" else 0.35,
            "max_tokens": 512 if tier == "COMPLEX" else 220,
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Groq network/timeout: {exc}") from exc

        if resp.status_code == 429 or resp.status_code == 404 or resp.status_code >= 500:
            raise ProviderTransientError(f"Groq HTTP {resp.status_code}: {resp.text[:120]}")
        resp.raise_for_status()
        data = resp.json()
        text = data["choices"][0]["message"]["content"].strip()
        usage = data.get("usage", {})
        return LLMResult(
            text=text,
            model=model,
            provider="groq",
            tokens_prompt=int(usage.get("prompt_tokens", _estimate_tokens(prompt))),
            tokens_completion=int(usage.get("completion_tokens", _estimate_tokens(text))),
        )

    async def _call_gemini(self, prompt: str, tier: RouteTier) -> LLMResult:
        model = "gemini-2.5-flash"
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={self.settings.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.2 if tier == "SIMPLE" else 0.35,
                "maxOutputTokens": 512 if tier == "COMPLEX" else 220,
            },
        }
        try:
            async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
                resp = await client.post(url, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Gemini network/timeout: {exc}") from exc

        if resp.status_code == 429 or resp.status_code == 404 or resp.status_code >= 500:
            raise ProviderTransientError(f"Gemini HTTP {resp.status_code}: {resp.text[:120]}")
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        text = ""
        if candidates:
            parts = candidates[0].get("content", {}).get("parts", [])
            text = "".join(p.get("text", "") for p in parts).strip()
        if not text:
            text = "No response text returned by Gemini."
        usage = data.get("usageMetadata", {})
        return LLMResult(
            text=text,
            model=model,
            provider="gemini",
            tokens_prompt=int(usage.get("promptTokenCount", _estimate_tokens(prompt))),
            tokens_completion=int(usage.get("candidatesTokenCount", _estimate_tokens(text))),
        )

    async def _call_simulated(
        self, prompt: str, tier: RouteTier, provider_label: str = "groq-sim"
    ) -> LLMResult:
        # Realistic latency profile for Fast (8B) vs Heavy (70B)
        jitter = (int(hashlib.md5(prompt.encode()).hexdigest()[:4], 16) % 45) / 1000.0
        delay_s = (0.34 + jitter) if tier == "COMPLEX" else (0.09 + jitter * 0.5)
        await asyncio.sleep(delay_s)

        lower = prompt.lower()
        answer = None
        for keywords, response in _SIMULATED_KNOWLEDGE:
            if all(k in lower for k in keywords):
                answer = response
                break

        if answer is None:
            if tier == "COMPLEX":
                answer = (
                    f"[Heavy-Tier Analysis for: \"{prompt[:80]}\"]\n"
                    "1. Architecture & Constraints: Decompose the workload into stateless request handling and bounded stateful storage.\n"
                    "2. Trade-offs: Prioritize p99 latency predictability and graceful degradation (circuit breakers + fallback models) over strict global coordination.\n"
                    "3. Verification: Measure tail latency (p95/p99), error budget burn, and token cost per 1k requests under burst load."
                )
            else:
                answer = (
                    f"[Fast-Tier Response] Concise summary for \"{prompt[:80]}\": "
                    "Processed via low-latency 8B inference path with minimal token overhead."
                )

        if provider_label.startswith("gemini"):
            model = "gemini-2.5-flash"
        else:
            model = "llama-3.3-70b-versatile" if tier == "COMPLEX" else "llama-3.1-8b-instant"

        return LLMResult(
            text=answer,
            model=model,
            provider=provider_label,
            tokens_prompt=_estimate_tokens(prompt),
            tokens_completion=_estimate_tokens(answer),
        )
