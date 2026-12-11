from __future__ import annotations

import asyncio
import hashlib
import math
import re
from typing import Sequence

import httpx
import numpy as np

from app.config import Settings

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
    "it", "its", "this", "that", "these", "those", "and", "or", "but",
    "do", "does", "did", "can", "could", "would", "should", "will",
    "me", "my", "you", "your", "we", "our", "i", "please", "tell",
    "what", "how", "why", "when", "where", "who", "which",
    "explain", "describe", "clarify", "elaborate", "define",
    "work", "works", "working", "using", "use", "handling",
})

# Lightweight canonicalization so paraphrased prompts map to shared semantic concepts
_SYNONYMS: dict[str, str] = {
    "explain": "describe",
    "elaborate": "describe",
    "clarify": "describe",
    "define": "describe",
    "caching": "cache",
    "cached": "cache",
    "caches": "cache",
    "semantic": "meaning",
    "semantically": "meaning",
    "embeddings": "vector",
    "embedding": "vector",
    "vectors": "vector",
    "similarity": "similar",
    "cosine": "similar",
    "latency": "speed",
    "faster": "speed",
    "fast": "speed",
    "quick": "speed",
    "performance": "speed",
    "routing": "route",
    "router": "route",
    "routed": "route",
    "model": "llm",
    "models": "llm",
    "llms": "llm",
    "cost": "price",
    "spend": "price",
    "savings": "save",
    "reduce": "cut",
    "lower": "cut",
    "decrease": "cut",
    "optimize": "improve",
    "optimization": "improve",
    "works": "work",
    "working": "work",
    "architecture": "design",
    "pattern": "design",
    "fallback": "backup",
    "failover": "backup",
    "timeout": "error",
    "rate": "limit",
    "throttling": "limit",
    "python": "py",
    "sort": "order",
    "sorting": "order",
    "array": "list",
    "arrays": "list",
    "lists": "list",
    "dictionary": "dict",
    "hashmap": "dict",
    "microservices": "microservice",
    "monolith": "monolithic",
    "compare": "versus",
    "difference": "versus",
    "differences": "versus",
    "vs": "versus",
}

_TOKEN_RE = re.compile(r"[a-z0-9_+#]+")


def _normalize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ing"):
        tok = tok[:-3]
    elif len(tok) > 3 and tok.endswith("ed"):
        tok = tok[:-2]
    elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        tok = tok[:-1]
    return _SYNONYMS.get(tok, tok)


def _hash_feature(feature: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little")
    idx = val % dim
    sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
    return idx, sign


class EmbeddingService:
    """
    Generates L2-normalized embeddings using:
      1. In-process ONNX `BAAI/bge-small-en-v1.5` via fastembed (<15ms, 384d) when available
      2. Gemini `gemini-embedding-001` when GEMINI_API_KEY is configured
      3. Zero-dependency `local-hybrid-512` fallback
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.dim = settings.embedding_dim
        self._onnx_model = None
        self._onnx_available = self._check_onnx()

    @staticmethod
    def _check_onnx() -> bool:
        try:
            import fastembed  # noqa: F401
            return True
        except ImportError:
            return False

    def _get_onnx_model(self):
        if self._onnx_model is None:
            from fastembed import TextEmbedding
            self._onnx_model = TextEmbedding(
                model_name="BAAI/bge-small-en-v1.5",
                threads=2,
            )
        return self._onnx_model

    @property
    def active_backend(self) -> str:
        mode = self.settings.embedding_mode.lower()
        if mode == "local":
            return "local-hybrid-512"
        if mode == "gemini" and self.settings.gemini_api_key:
            return "gemini-embedding-001"
        if mode in ("auto", "onnx") and self._onnx_available:
            return "onnx-bge-small-en-v1.5"
        if self.settings.gemini_api_key and mode == "auto":
            return "gemini-embedding-001"
        return "local-hybrid-512"

    async def embed(self, text: str) -> tuple[np.ndarray, str]:
        """Return (normalized float32 vector, backend_used)."""
        backend = self.active_backend
        if backend == "onnx-bge-small-en-v1.5":
            try:
                vec = await asyncio.to_thread(self._embed_onnx_sync, text)
                return vec, "onnx-bge-small-en-v1.5"
            except Exception:
                pass
        if backend == "gemini-embedding-001" or (
            self.settings.gemini_api_key and self.settings.embedding_mode == "auto"
        ):
            try:
                vec = await self._embed_gemini(text)
                return vec, "gemini-embedding-001"
            except Exception:
                pass
        return self.embed_local(text), "local-hybrid-512"

    def _embed_onnx_sync(self, text: str) -> np.ndarray:
        model = self._get_onnx_model()
        vec = np.asarray(next(model.embed([text])), dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    async def _embed_gemini(self, text: str) -> np.ndarray:
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"gemini-embedding-001:embedContent?key={self.settings.gemini_api_key}"
        )
        payload = {
            "model": "models/gemini-embedding-001",
            "content": {"parts": [{"text": text}]},
        }
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
        values: Sequence[float] = data["embedding"]["values"]
        vec = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 0:
            vec /= norm
        return vec

    def embed_local(self, text: str) -> np.ndarray:
        """
        Fast deterministic hybrid semantic embedder in pure NumPy.
        Combines canonicalized unigrams, bigrams, and char n-grams with
        specificity weighting so paraphrases score high while near-misses diverge.
        """
        cleaned = text.lower().strip()
        raw_tokens = _TOKEN_RE.findall(cleaned)
        tokens = [_normalize_token(t) for t in raw_tokens if t not in _STOPWORDS]
        if not tokens:
            tokens = raw_tokens or ["empty"]

        vec = np.zeros(self.dim, dtype=np.float32)
        word_dim = 384
        char_dim = self.dim - word_dim

        # 1. Weighted unigrams (longer/rarer/numeric tokens carry higher weight)
        for tok in tokens:
            weight = 1.6 + min(len(tok), 10) * 0.14
            if any(ch.isdigit() for ch in tok):
                weight *= 1.8  # Differentiate numbers/versions like "v1" vs "v2" or "10" vs "20"
            idx, sign = _hash_feature(f"u:{tok}", word_dim)
            vec[idx] += sign * weight

        # 2. Bigrams for phrase structure (light weight so word-order paraphrases still hit)
        for i in range(len(tokens) - 1):
            bg = f"b:{tokens[i]}_{tokens[i + 1]}"
            idx, sign = _hash_feature(bg, word_dim)
            vec[idx] += sign * 0.45

        # 3. Character 3-grams and 4-grams for morphological robustness
        joined = " ".join(tokens)
        for n in (3, 4):
            if len(joined) >= n:
                for i in range(len(joined) - n + 1):
                    gram = joined[i : i + n]
                    idx, sign = _hash_feature(f"c{n}:{gram}", char_dim)
                    vec[word_dim + idx] += sign * 0.15

        norm = float(np.linalg.norm(vec))
        if norm > 0 and not math.isnan(norm):
            vec /= norm
        else:
            vec[0] = 1.0
        return vec
