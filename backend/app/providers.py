from __future__ import annotations

import asyncio
import hashlib
import re
import time
from dataclasses import dataclass

import httpx

from app.config import Settings
from app.router import RouteTier


class ProviderTransientError(Exception):
    """Raised on 429 rate-limit, 404 retired model, 5xx, or timeout to trigger automatic failover."""


# Known retired upstream model IDs automatically remapped even if set in old deployment env vars
_DEPRECATED_MODEL_REMAP: dict[str, str] = {
    "llama-3.1-8b-instant": "qwen/qwen3.8-27b",
    "llama3-8b-8192": "qwen/qwen3.8-27b",
    "llama-3.3-70b-versatile": "openai/gpt-oss-120b",
    "llama3-70b-8192": "openai/gpt-oss-120b",
    "gemini-1.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.0-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite": "gemini-3.5-flash-lite",
}

_NON_CHAT_MODEL_TOKENS = (
    "whisper",
    "guard",
    "safeguard",
    "orpheus",
    "tts",
    "embed",
    "image",
    "lyria",
    "banana",
    "transcribe",
    "robotics",
    "computer-use",
)


def _normalize_model_id(model_id: str, default: str) -> str:
    cleaned = (model_id or "").strip()
    if not cleaned:
        return default
    return _DEPRECATED_MODEL_REMAP.get(cleaned, cleaned)


def _dedup_chain(candidates: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        if item and item not in seen:
            seen.add(item)
            ordered.append(item)
    return ordered


def _is_chat_text_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(tok in low for tok in _NON_CHAT_MODEL_TOKENS)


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
    Executes LLM inference with:
      1. Automatic in-provider model self-healing on HTTP 404 (retired model IDs + live /models discovery)
      2. Automatic primary <-> backup provider failover on HTTP 429 / 5xx / timeout errors
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.breaker = CircuitBreaker(failure_threshold=3, recovery_seconds=30.0)
        self._retired_models: set[str] = set()
        self._discovered_groq: list[str] = []
        self._discovered_gemini: list[str] = []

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

    def _groq_candidate_models(self, tier: RouteTier) -> list[str]:
        if tier == "COMPLEX":
            primary = _normalize_model_id(self.settings.groq_heavy_model, "openai/gpt-oss-120b")
            base = [primary, "openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
        else:
            primary = _normalize_model_id(self.settings.groq_fast_model, "qwen/qwen3.8-27b")
            base = [primary, "qwen/qwen3.8-27b", "openai/gpt-oss-20b", "openai/gpt-oss-120b"]
        return [m for m in _dedup_chain(base + self._discovered_groq) if m not in self._retired_models]

    def _gemini_candidate_models(self, tier: RouteTier) -> list[str]:
        raw = self.settings.gemini_heavy_model if tier == "COMPLEX" else self.settings.gemini_fast_model
        primary = _normalize_model_id(raw, "gemini-3.5-flash-lite")
        base = [primary, "gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemma-4-31b-it"]
        return [m for m in _dedup_chain(base + self._discovered_gemini) if m not in self._retired_models]

    async def _discover_groq_models(self, client: httpx.AsyncClient, headers: dict[str, str]) -> list[str]:
        if self._discovered_groq:
            return self._discovered_groq
        try:
            resp = await client.get("https://api.groq.com/openai/v1/models", headers=headers)
            if resp.status_code == 200:
                items = resp.json().get("data", [])
                live = [
                    m["id"]
                    for m in items
                    if isinstance(m, dict)
                    and isinstance(m.get("id"), str)
                    and _is_chat_text_model(m["id"])
                    and m["id"] not in self._retired_models
                ]
                self._discovered_groq = live
        except Exception:
            pass
        return self._discovered_groq

    async def _discover_gemini_models(self, client: httpx.AsyncClient) -> list[str]:
        if self._discovered_gemini:
            return self._discovered_gemini
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self.settings.gemini_api_key}"
            resp = await client.get(url)
            if resp.status_code == 200:
                models = resp.json().get("models", [])
                live: list[str] = []
                for m in models:
                    methods = m.get("supportedGenerationMethods", [])
                    name = str(m.get("name", "")).replace("models/", "")
                    if (
                        "generateContent" in methods
                        and name
                        and _is_chat_text_model(name)
                        and name not in self._retired_models
                    ):
                        live.append(name)
                # Prefer low-latency flash-lite models first
                live.sort(key=lambda n: (0 if "flash-lite" in n else 1 if "flash" in n else 2, n))
                self._discovered_gemini = live
        except Exception:
            pass
        return self._discovered_gemini

    async def _call_groq(self, prompt: str, tier: RouteTier) -> LLMResult:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.groq_api_key}",
            "Content-Type": "application/json",
        }
        candidates = self._groq_candidate_models(tier)
        last_error = "No active Groq chat models available"

        try:
            async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
                if not candidates:
                    candidates = await self._discover_groq_models(client, headers)

                tried: set[str] = set()
                idx = 0
                while idx < len(candidates):
                    model = candidates[idx]
                    idx += 1
                    if model in tried:
                        continue
                    tried.add(model)

                    # Reasoning models (gpt-oss-*) consume budget on reasoning tokens; keep non-reasoning <1000 OTPM
                    is_reasoning = "gpt-oss" in model.lower()
                    max_toks = 1024 if is_reasoning else (512 if tier == "COMPLEX" else 300)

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
                        "max_tokens": max_toks,
                    }
                    resp = await client.post(url, headers=headers, json=payload)

                    if resp.status_code in (400, 404):
                        body_low = resp.text.lower()
                        if resp.status_code == 404 or "model" in body_low or "decommissioned" in body_low:
                            self._retired_models.add(model)
                            last_error = f"Groq HTTP {resp.status_code} ({model}): {resp.text[:120]}"
                            if idx >= len(candidates):
                                extra = await self._discover_groq_models(client, headers)
                                for em in extra:
                                    if em not in tried:
                                        candidates.append(em)
                            continue

                    if resp.status_code == 429:
                        # Per-model rate limit (TPM/OTPM): try next Groq model bucket before failing over to Gemini
                        last_error = f"Groq HTTP 429 ({model}): {resp.text[:120]}"
                        if idx < len(candidates):
                            continue
                        raise ProviderTransientError(last_error)

                    if resp.status_code in (401, 403) or resp.status_code >= 500:
                        raise ProviderTransientError(f"Groq HTTP {resp.status_code}: {resp.text[:120]}")

                    resp.raise_for_status()
                    data = resp.json()
                    raw_content = data["choices"][0]["message"].get("content") or ""
                    text = re.sub(r"<think>[\s\S]*?</think>", "", raw_content).strip()
                    if not text:
                        last_error = f"Groq empty completion from {model}"
                        continue

                    usage = data.get("usage", {})
                    return LLMResult(
                        text=text,
                        model=model,
                        provider="groq",
                        tokens_prompt=int(usage.get("prompt_tokens", _estimate_tokens(prompt))),
                        tokens_completion=int(usage.get("completion_tokens", _estimate_tokens(text))),
                    )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Groq network/timeout: {exc}") from exc

        raise ProviderTransientError(last_error)

    async def _call_gemini(self, prompt: str, tier: RouteTier) -> LLMResult:
        candidates = self._gemini_candidate_models(tier)
        last_error = "No active Gemini chat models available"

        try:
            async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
                if not candidates:
                    candidates = await self._discover_gemini_models(client)

                tried: set[str] = set()
                idx = 0
                while idx < len(candidates):
                    model = candidates[idx]
                    idx += 1
                    if model in tried:
                        continue
                    tried.add(model)

                    url = (
                        "https://generativelanguage.googleapis.com/v1beta/models/"
                        f"{model}:generateContent?key={self.settings.gemini_api_key}"
                    )
                    payload = {
                        "contents": [{"parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.2 if tier == "SIMPLE" else 0.35,
                            "maxOutputTokens": 600 if tier == "COMPLEX" else 320,
                        },
                    }
                    resp = await client.post(url, json=payload)

                    if resp.status_code == 404:
                        self._retired_models.add(model)
                        last_error = f"Gemini HTTP 404 ({model}): {resp.text[:120]}"
                        if idx >= len(candidates):
                            extra = await self._discover_gemini_models(client)
                            for em in extra:
                                if em not in tried:
                                    candidates.append(em)
                        continue

                    if resp.status_code == 429:
                        last_error = f"Gemini HTTP 429 ({model}): {resp.text[:120]}"
                        if idx < len(candidates):
                            continue
                        raise ProviderTransientError(last_error)

                    if resp.status_code in (401, 403) or resp.status_code >= 500:
                        raise ProviderTransientError(f"Gemini HTTP {resp.status_code}: {resp.text[:120]}")

                    resp.raise_for_status()
                    data = resp.json()
                    cand_list = data.get("candidates", [])
                    text = ""
                    if cand_list:
                        parts = cand_list[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts).strip()
                    if not text:
                        last_error = f"Gemini empty completion from {model}"
                        continue

                    usage = data.get("usageMetadata", {})
                    return LLMResult(
                        text=text,
                        model=model,
                        provider="gemini",
                        tokens_prompt=int(usage.get("promptTokenCount", _estimate_tokens(prompt))),
                        tokens_completion=int(usage.get("candidatesTokenCount", _estimate_tokens(text))),
                    )
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            raise ProviderTransientError(f"Gemini network/timeout: {exc}") from exc

        raise ProviderTransientError(last_error)

    async def _call_simulated(
        self, prompt: str, tier: RouteTier, provider_label: str = "groq-sim"
    ) -> LLMResult:
        # Realistic latency profile for Fast vs Heavy tier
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
                    "Processed via low-latency fast-tier inference path with minimal token overhead."
                )

        if provider_label.startswith("gemini"):
            model = _normalize_model_id(self.settings.gemini_fast_model, "gemini-3.5-flash-lite")
        else:
            model = (
                _normalize_model_id(self.settings.groq_heavy_model, "openai/gpt-oss-120b")
                if tier == "COMPLEX"
                else _normalize_model_id(self.settings.groq_fast_model, "qwen/qwen3.8-27b")
            )

        return LLMResult(
            text=answer,
            model=model,
            provider=provider_label,
            tokens_prompt=_estimate_tokens(prompt),
            tokens_completion=_estimate_tokens(answer),
        )
