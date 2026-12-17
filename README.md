# SemCache — Semantic Caching & Complexity-Based LLM Router

A deployable, full-stack LLM inference gateway that reduces API latency and token spend through **namespace-isolated semantic caching**, **sub-millisecond polarity/entity false-hit guards**, **Singleflight miss coalescing**, **complexity-based model routing**, and **single-probe circuit-breaker failover**.

## Architecture

```
Prompt (+ optional system_prompt / tenant_id)
  │
  ▼
[ Embedder (Local ONNX BGE-small-en-v1.5 / Gemini gemini-embedding-001 / 512d Hash Fallback) ]
  │
  ▼
[ Namespace-Isolated Semantic Cache (In-Memory NumPy Cosine Matrix + Async SQLite WAL) ]
  ├─ Namespace = SHA-256(tenant_id || system_prompt)[:16]  (prevents cross-tenant / prompt bleed)
  ├─ Similarity ≥ Threshold AND Guard Passes (<0.1ms numeric, entity, negation & antonym check)
  │    └──▶ CACHE_HIT (~8 ms p50 on local ONNX, $0 token cost)
  └─ Cache Miss
       │
       ▼
  [ Singleflight Miss Coalescer (in-flight asyncio.Future deduplication) ]
       │
       ▼
  [ Complexity Router (Strategy Pattern) ]
       ├─ SIMPLE  ──▶ Fast Tier  (qwen/qwen3.8-27b / gemini-3.5-flash-lite)
       └─ COMPLEX ──▶ Heavy Tier (openai/gpt-oss-120b / gemini-3.5-flash-lite)
             │
             ▼ (On HTTP 429 / 404 / Timeout / 5xx)
       [ 3-State Circuit Breaker (CLOSED → OPEN → single-probe HALF_OPEN) + Self-Healing Failover ]
```

## Key Engineering Highlights

1. **Sub-0.1 ms Semantic False-Hit Guard (`app/guard.py`)**: Dense embeddings assign high cosine similarity (`>0.90`) to queries that differ only by a number (`Python 3.11` vs `3.12`), named entity (`Redis` vs `Memcached`), negation (`with Docker` vs `without Docker`), or directional antonym (`enable` vs `disable`, `encrypt` vs `decrypt`). SemCache runs a deterministic `<0.1 ms` lexical guard after cosine lookup, cutting QQP false-positive cache hits by **~40%** (from `14.1%` down to `8.5%` at threshold `0.88`).
2. **Context & Tenant Namespace Isolation (`app/cache.py`)**: Cache entries are partitioned by `SHA-256(tenant_id, system_prompt)[:16]` so identical user prompts under different system instructions or tenants never collide, SQLite writes run off the event loop via `asyncio.to_thread`, and degraded `simulated-backup` fallback responses are strictly excluded from being cached so transient upstream outages never poison future lookups.
3. **Singleflight Stampede Protection (`app/main.py`)**: Concurrent identical cache misses attach to a shared in-flight `asyncio.Future` per `(namespace, normalized_prompt)`, issuing **1** upstream LLM call instead of *N* duplicate calls during traffic bursts.
4. **3-State Single-Probe Circuit Breaker & HTTP-404 Model Self-Healing (`app/providers.py`)**: Tracks per-provider failure windows (`CLOSED → OPEN → HALF_OPEN`) allowing only **one** trial probe during recovery, while automatically remapping retired upstream model IDs and querying `/models` if a provider ever decommissions a model ID.
5. **OpenAI SDK Drop-In Compatibility (`POST /v1/chat/completions`)**: Works directly with standard OpenAI clients (`base_url="http://localhost:8000/v1"`), supporting `X-SemCache-Tenant` request headers and returning `x-semcache-status`, `x-semcache-similarity`, and `x-semcache-namespace` diagnostic headers alongside the native `POST /api/v1/query` dashboard API.

## Project Structure

- `backend/` — FastAPI + Pydantic v2 + ONNX/NumPy + SQLite gateway (`10` unit, concurrency & cache-safety tests, Dockerized for Render / HF Spaces)
- `frontend/` — Next.js App Router + TypeScript + Tailwind CSS live telemetry dashboard (Vercel-ready)
- `eval/` — Reproducible HuggingFace QQP threshold sweep (`qqp_benchmark.py`), benchmark (`benchmark.py`), and async concurrency load tester (`load_test.py`)
- `.github/workflows/ci.yml` — Automated backend `pytest` and frontend `tsc --noEmit` CI pipeline

## Quickstart (Local)

### 1. Backend
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```
*(Works out of the box in deterministic simulation mode; set `GROQ_API_KEY` and/or `GEMINI_API_KEY` to hit live APIs.)*

#### Native & OpenAI Drop-In Usage
```bash
# Native telemetry endpoint
curl -X POST http://localhost:8000/api/v1/query \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain HTTP 429 rate limiting.", "similarity_threshold": 0.88}'

# OpenAI SDK-compatible endpoint
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-SemCache-Tenant: acme-prod" \
  -d '{
    "model": "auto",
    "messages": [
      {"role": "system", "content": "Answer concisely."},
      {"role": "user", "content": "Explain HTTP 429 rate limiting."}
    ]
  }'
```

### 2. Frontend
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:3000`.

### 3. Tests, QQP Evaluation & Load Testing
```bash
cd backend
pytest -v                                                    # 10 unit, guard, namespace, singleflight & failover tests
python ../eval/benchmark.py
python ../eval/qqp_benchmark.py --hf --limit 1000 --cache-only # 1,000-pair HF QQP threshold sweep (0.80–0.92)
python ../eval/qqp_benchmark.py --hf --live --threshold 0.84   # Live HF QQP + real Gemini/Groq APIs
python ../eval/load_test.py --requests 200 --concurrency 20    # Throughput & p50/p95/p99 latency
```

## Measured Benchmarks

- **1,000-Pair HuggingFace QQP Threshold Sweep (`hf-qqp-1000`, `onnx-bge-small-en-v1.5` + Polarity/Entity/Number Guard)**:
  *(Note: `Paraphrase Recall (TPR)` measures `TP / (TP + FN)` on true duplicate pairs; `False-Hit Rate (FPR)` measures `FP / (FP + TN)` on non-duplicate pairs.)*
  | Threshold | Paraphrase Recall (TPR) | False-Hit Rate (FPR, Guarded) | Raw False-Hit (No Guard) | Precision | Hit p50 |
  |---:|---:|---:|---:|---:|---:|
  | `0.80` | `69.4%` | `20.5%` | `35.2%` | `62.2%` | `8.01 ms` |
  | `0.84` | `63.9%` | `14.6%` | `24.5%` | `68.1%` | `8.03 ms` |
  | `0.88` | `56.0%` | `8.5%` | `14.1%` | `76.2%` | `8.02 ms` |
  | `0.92` | `41.6%` | `4.2%` | `6.4%` | `82.9%` | `8.05 ms` |
- **Live Gemini API QQP Baseline (`hf-qqp-40`, `gemini-embedding-001`, threshold `0.84`)**:
  - **Hit p50**: `1319.5 ms` vs. **Miss p50**: `3031.8 ms` (~56% reduction over remote embedding; local ONNX reduces hit p50 further to `~8.0 ms`).
- **Async Concurrency Load Test (`200` requests, `concurrency=20`, single uvicorn worker, `onnx-bge-small-en-v1.5`)**:
  - **Throughput**: `68.0 req/s` | **Error Rate**: `0.00%` | **p50 / p95 / p99**: `277.7 ms` / `373.8 ms` / `392.2 ms`

## Known Limitations & Production Trade-offs

1. **Heuristic Lexical Guard vs. Cross-Encoder Verification**: The `<0.1 ms` guard catches numeric, named-entity, negation-polarity, and 16 directional antonym flips (`14.1% → 8.5%` FPR at `0.88`), but subtle semantic shifts without explicit lexical markers still carry a residual false-positive rate unless paired with a stricter threshold (`0.92` → `4.2%` FPR) or a second-stage cross-encoder verifier.
2. **Single-Replica In-Memory State**: The NumPy vector matrix, Singleflight `inflight_misses` map, and `CircuitBreaker` counters live in-process per worker (persisted locally to SQLite WAL). Multi-replica horizontal deployments would externalize vector search and Singleflight leases to Redis / Qdrant / `pgvector`.
3. **Rule-Based Complexity Router & Atomic Non-Streaming JSON**: Complexity classification uses a fast `<1 ms` lexical/structural heuristic rather than a trained router model, and `/api/v1/query` + `/v1/chat/completions` return complete JSON responses rather than SSE token streams so completions can be validated and cached atomically.
4. **Static TTL for Time-Sensitive Prompts**: Fixed TTL (`3600s` default) assumes answers remain valid across the TTL window; real-time queries should pass `cache_enabled: false`.

## Free-Tier Deployment

- **Backend**: Deploy `backend/` using `render.yaml` on Render (Free Web Service, Docker) or Hugging Face Spaces (Docker SDK).
- **Frontend**: Deploy `frontend/` on Vercel with `NEXT_PUBLIC_API_URL` pointing to your deployed backend URL.
