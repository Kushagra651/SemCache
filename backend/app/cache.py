from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.config import Settings
from app.guard import has_entity_or_number_mismatch


def compute_namespace(system_prompt: str | None = None, tenant_id: str | None = None) -> str:
    """Partition cache entries by (tenant_id, system_prompt) to prevent cross-context collisions."""
    sys_clean = (system_prompt or "").strip()
    ten_clean = (tenant_id or "").strip()
    if not sys_clean and not ten_clean:
        return "default"
    raw = f"tenant={ten_clean}||system={sys_clean}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass
class CacheEntry:
    id: str
    prompt: str
    response: str
    model: str
    provider: str
    route: str
    tokens_used: int
    embedding: np.ndarray
    created_at: float
    expires_at: float
    last_accessed_at: float
    hit_count: int = 0
    namespace: str = "default"


@dataclass
class CacheLookupResult:
    hit: bool
    similarity: float
    entry: CacheEntry | None = None
    nearest_prompt: str | None = None
    guard_rejected_reason: str | None = None


class SemanticCache:
    """
    Cache-Aside Semantic Cache:
    - Context-scoped namespace isolation (tenant + system prompt hash)
    - In-memory L2-normalized NumPy matrix for <1ms cosine similarity lookup
    - Numeric, entity, negation & antonym false-hit guard
    - SQLite WAL persistence with write-behind hit_count batching
    - TTL expiration + bounded LRU eviction
    """

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()
        self._entries: list[CacheEntry] = []
        self._matrix: np.ndarray | None = None
        self._dirty_hits: dict[str, tuple[int, float]] = {}
        self._db_path = Path(settings.sqlite_db_path)
        self._init_db()
        self._load_from_db()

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
                CREATE TABLE IF NOT EXISTS semantic_cache (
                    id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    model TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    route TEXT NOT NULL,
                    tokens_used INTEGER NOT NULL,
                    embedding_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    last_accessed_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    namespace TEXT NOT NULL DEFAULT 'default'
                )
                """
            )
            cols = {row["name"] for row in conn.execute("PRAGMA table_info(semantic_cache)").fetchall()}
            if "namespace" not in cols:
                conn.execute("ALTER TABLE semantic_cache ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'")
            conn.commit()

    def _load_from_db(self) -> None:
        now = time.time()
        with self._connect() as conn:
            conn.execute("DELETE FROM semantic_cache WHERE expires_at <= ?", (now,))
            # Purge any degraded simulated-backup responses if live cloud API keys are configured
            if self.settings.groq_api_key or self.settings.gemini_api_key:
                conn.execute("DELETE FROM semantic_cache WHERE provider = 'simulated-backup'")
            conn.commit()
            rows = conn.execute(
                "SELECT * FROM semantic_cache ORDER BY last_accessed_at ASC"
            ).fetchall()

        self._entries = []
        for row in rows:
            vec = np.asarray(json.loads(row["embedding_json"]), dtype=np.float32)
            ns = row["namespace"] if "namespace" in row.keys() else "default"
            self._entries.append(
                CacheEntry(
                    id=row["id"],
                    prompt=row["prompt"],
                    response=row["response"],
                    model=row["model"],
                    provider=row["provider"],
                    route=row["route"],
                    tokens_used=int(row["tokens_used"]),
                    embedding=vec,
                    created_at=float(row["created_at"]),
                    expires_at=float(row["expires_at"]),
                    last_accessed_at=float(row["last_accessed_at"]),
                    hit_count=int(row["hit_count"]),
                    namespace=ns,
                )
            )
        self._rebuild_matrix()

    def _rebuild_matrix(self) -> None:
        if not self._entries:
            self._matrix = None
            return
        dims = {e.embedding.shape[0] for e in self._entries}
        if len(dims) == 1:
            self._matrix = np.vstack([e.embedding for e in self._entries]).astype(np.float32)
        else:
            self._matrix = None

    def _purge_expired_unlocked(self, now: float) -> None:
        expired_ids = [e.id for e in self._entries if e.expires_at <= now]
        if not expired_ids:
            return
        self._entries = [e for e in self._entries if e.expires_at > now]
        self._rebuild_matrix()
        with self._connect() as conn:
            conn.executemany(
                "DELETE FROM semantic_cache WHERE id = ?",
                [(eid,) for eid in expired_ids],
            )
            conn.commit()

    def flush_dirty_hits(self) -> None:
        """Write-behind batch flush of hit counts to SQLite outside the lookup hot path."""
        if not self._dirty_hits:
            return
        batch = list(self._dirty_hits.items())
        self._dirty_hits.clear()
        with self._connect() as conn:
            conn.executemany(
                "UPDATE semantic_cache SET hit_count = ?, last_accessed_at = ? WHERE id = ?",
                [(hits, ts, eid) for eid, (hits, ts) in batch],
            )
            conn.commit()

    async def lookup(
        self,
        query_vec: np.ndarray,
        threshold: float,
        query_text: str | None = None,
        namespace: str = "default",
    ) -> CacheLookupResult:
        async with self._lock:
            now = time.time()
            self._purge_expired_unlocked(now)
            if not self._entries:
                return CacheLookupResult(hit=False, similarity=0.0)

            q_dim = query_vec.shape[0]
            compatible_indices = [
                idx
                for idx, e in enumerate(self._entries)
                if e.namespace == namespace and e.embedding.shape[0] == q_dim
            ]
            if not compatible_indices:
                return CacheLookupResult(hit=False, similarity=0.0)

            if self._matrix is not None and self._matrix.shape[1] == q_dim:
                sub_mat = self._matrix[compatible_indices]
            else:
                sub_mat = np.vstack([self._entries[idx].embedding for idx in compatible_indices])

            sims = sub_mat @ query_vec
            rel_idx = int(np.argmax(sims))
            best_sim = max(0.0, min(1.0, float(sims[rel_idx])))
            best_entry = self._entries[compatible_indices[rel_idx]]

            if best_sim >= threshold:
                if query_text:
                    mismatch, reason = has_entity_or_number_mismatch(query_text, best_entry.prompt)
                    if mismatch:
                        return CacheLookupResult(
                            hit=False,
                            similarity=round(best_sim, 4),
                            nearest_prompt=best_entry.prompt,
                            guard_rejected_reason=reason,
                        )

                best_entry.hit_count += 1
                best_entry.last_accessed_at = now
                self._dirty_hits[best_entry.id] = (best_entry.hit_count, now)
                should_flush = len(self._dirty_hits) >= 25
            else:
                return CacheLookupResult(
                    hit=False,
                    similarity=round(best_sim, 4),
                    nearest_prompt=best_entry.prompt,
                )

        if should_flush:
            await asyncio.to_thread(self.flush_dirty_hits)

        return CacheLookupResult(
            hit=True,
            similarity=round(best_sim, 4),
            entry=best_entry,
            nearest_prompt=best_entry.prompt,
        )

    async def store(
        self,
        prompt: str,
        response: str,
        model: str,
        provider: str,
        route: str,
        tokens_used: int,
        embedding: np.ndarray,
        ttl_seconds: int | None = None,
        namespace: str = "default",
    ) -> CacheEntry:
        async with self._lock:
            now = time.time()
            ttl = ttl_seconds if ttl_seconds is not None else self.settings.cache_ttl_seconds
            entry = CacheEntry(
                id=uuid.uuid4().hex[:12],
                prompt=prompt,
                response=response,
                model=model,
                provider=provider,
                route=route,
                tokens_used=tokens_used,
                embedding=embedding.astype(np.float32),
                created_at=now,
                expires_at=now + ttl,
                last_accessed_at=now,
                hit_count=0,
                namespace=namespace,
            )

            evict_id: str | None = None
            if len(self._entries) >= self.settings.max_cache_entries:
                self._entries.sort(key=lambda e: e.last_accessed_at)
                evict = self._entries.pop(0)
                evict_id = evict.id

            self._entries.append(entry)
            if (
                evict_id is None
                and self._matrix is not None
                and self._matrix.shape[1] == entry.embedding.shape[0]
            ):
                self._matrix = np.vstack([self._matrix, entry.embedding[np.newaxis, :]])
            else:
                self._rebuild_matrix()

            await asyncio.to_thread(self._persist_store_sync, entry, evict_id)
            return entry

    def _persist_store_sync(self, entry: CacheEntry, evict_id: str | None) -> None:
        with self._connect() as conn:
            if evict_id is not None:
                conn.execute("DELETE FROM semantic_cache WHERE id = ?", (evict_id,))
            conn.execute(
                """
                INSERT INTO semantic_cache (
                    id, prompt, response, model, provider, route,
                    tokens_used, embedding_json, created_at, expires_at,
                    last_accessed_at, hit_count, namespace
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.id,
                    entry.prompt,
                    entry.response,
                    entry.model,
                    entry.provider,
                    entry.route,
                    entry.tokens_used,
                    json.dumps(entry.embedding.tolist()),
                    entry.created_at,
                    entry.expires_at,
                    entry.last_accessed_at,
                    entry.hit_count,
                    entry.namespace,
                ),
            )
            conn.commit()

    async def clear(self) -> int:
        async with self._lock:
            count = len(self._entries)
            self._entries = []
            self._matrix = None
            self._dirty_hits.clear()
            with self._connect() as conn:
                conn.execute("DELETE FROM semantic_cache")
                conn.commit()
            return count

    async def list_entries(self, limit: int = 50) -> list[dict]:
        async with self._lock:
            now = time.time()
            self._purge_expired_unlocked(now)
            ordered = sorted(self._entries, key=lambda e: e.last_accessed_at, reverse=True)[:limit]
            return [
                {
                    "id": e.id,
                    "prompt": e.prompt,
                    "response_preview": e.response[:160] + ("..." if len(e.response) > 160 else ""),
                    "model": e.model,
                    "provider": e.provider,
                    "route": e.route,
                    "tokens_used": e.tokens_used,
                    "hit_count": e.hit_count,
                    "namespace": e.namespace,
                    "ttl_remaining_s": max(0, int(e.expires_at - now)),
                }
                for e in ordered
            ]

    @property
    def size(self) -> int:
        return len(self._entries)
